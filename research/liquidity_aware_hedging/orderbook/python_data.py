"""Offline, integrity-checked pandas access to completed displayed-depth data.

Every stream is fully audited when opened, before any batch can be returned.
Iteration rechecks file identities before each batch and the shared FrozenStream
also verifies exact bytes at EOF. Files must remain unchanged while in use.
No broker, HTTP, database, capture, forward-fill, or filesystem write is involved.
"""
from __future__ import annotations

import copy
import ctypes
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import zipfile
import zlib

import pandas as pd

from depth_replay import Book
from . import LabError
from .research_dataset import FrozenStream, audit_stream

ROOT = Path(__file__).resolve().parents[3]
MAX_SESSIONS = 1000
MAX_DAILY_SESSIONS = 30
MAX_BYTES = 8_000_000_000
MAX_EVENTS = 20_000_000
MAX_SESSION_BYTES = 4_000_000_000
MAX_SESSION_EVENTS = 10_000_000
MAX_CHUNK = 100_000
MIN_FREE_BYTES = 2*1024**3
ARTIFACTS = {'json': ('report.json', 8*1024**2), 'html': ('report.html', 8*1024**2),
             'csv': ('metrics.csv', 16*1024**2)}
SESSION_COLUMNS = ['session_id', 'source', 'symbol', 'venue', 'contract_id', 'run_id',
                   'currency', 'contract_route', 'smart_depth', 'native_id', 'started_ms', 'ended_ms',
                   'state', 'requested_rows', 'event_count', 'last_sequence', 'through_id', 'sha256',
                   'first_unix_us', 'last_unix_us', 'first_monotonic_ns', 'last_monotonic_ns',
                   'sequence_gaps', 'clock_status', 'clock_max_divergence_seconds',
                   'clock_wall_regressions', 'clock_monotonic_regressions', 'original_session_json',
                   'clock_qualified', 'raw_watermarks_match', 'daily_checkpoint_verified', 'timing_eligible', 'timing_reason']
IDENTITY_COLUMNS = ['session_id', 'source', 'symbol', 'venue', 'contract_id', 'run_id']
EVENT_COLUMNS = IDENTITY_COLUMNS + ['event_id', 'sequence', 'kind', 'origin', 'received_unix_us',
                                  'received_monotonic_ns', 'operation', 'side', 'position',
                                  'price', 'price_repr', 'size', 'market_maker', 'smart_depth', 'code',
                                  'original_callback_json', 'receipt_time', 'clock_qualified', 'raw_watermarks_match', 'timing_eligible']
CURVE_COLUMNS = IDENTITY_COLUMNS + ['event_id', 'sequence', 'epoch', 'reconstruction_segment',
                                  'received_unix_us', 'received_monotonic_ns', 'receipt_time',
                                  'clock_qualified', 'raw_watermarks_match', 'timing_eligible',
                                  'levels', 'quality', 'usable', 'midpoint', 'spread_bps',
                                  'tightness_bps', 'depth_imbalance', 'visible_depth']
SPATIAL = ['depth', 'mean_distance_bps', 'std_distance_bps', 'q50_distance_bps',
           'q90_distance_bps', 'skewness', 'excess_kurtosis', 'hhi', 'entropy',
           'near_share', 'slope_bps', 'level_count', 'slope_bps_per_1000',
           'linear_slope_bps', 'linear_r2', 'linear_rmse_bps']
CURVE_COLUMNS += [side+'_'+key for side in ('bid', 'ask') for key in SPATIAL]
QUALITY_COLUMNS = ['session_id', 'status', 'reason', 'input_available', 'clock_qualified',
                   'raw_watermarks_match', 'daily_checkpoint_verified', 'timing_eligible']


class DataError(LabError):
    """A controlled source, integrity, privacy, or bound validation failure."""


def _number(value, minimum=0, maximum=10**19):
    if type(value) is int:
        result = value
    elif isinstance(value, str) and re.fullmatch(r'0|[1-9][0-9]{0,18}', value):
        result = int(value)
    else:
        raise DataError('Invalid integer in frozen-data metadata')
    if not minimum <= result <= maximum:
        raise DataError('Frozen-data metadata exceeds its bound')
    return result


def _path(path):
    result = Path(path).expanduser().absolute()
    if '..' in result.parts:
        raise DataError('Parent traversal is not permitted in frozen-data paths')
    for current in (result, *result.parents):
        try:
            if stat.S_ISLNK(current.lstat().st_mode):
                raise DataError('Frozen-data paths must not contain symlinks')
        except FileNotFoundError:
            continue
    return result


def _directory(path):
    path = _path(path)
    try: value = path.lstat()
    except OSError: raise DataError('Frozen-data directory is unavailable') from None
    if not stat.S_ISDIR(value.st_mode) or value.st_uid != os.geteuid() or value.st_mode & 0o077:
        raise DataError('Frozen-data directories must be private and owned by this user')
    return path


def _identity(path):
    path = _path(path)
    try: value = path.lstat()
    except OSError: raise DataError('Frozen-data file is unavailable') from None
    if (not stat.S_ISREG(value.st_mode) or value.st_uid != os.geteuid()
            or value.st_mode & 0o077 or value.st_nlink != 1):
        raise DataError('Frozen data must be private owned regular files without links')
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _zip_identity(path):
    # Downloads are untrusted containers: Windows/DrvFS may expose public mode
    # bits. That does not qualify their contents. Only the new extracted copies
    # must be private, and all payload hashes/audits still precede publication.
    path = _path(path)
    try: value = path.lstat()
    except OSError: raise DataError('Downloaded Python bundle ZIP is unavailable') from None
    if not stat.S_ISREG(value.st_mode) or value.st_uid != os.geteuid() or value.st_nlink != 1:
        raise DataError('Downloaded ZIP must be an owned regular file without links')
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _read(path, limit):
    identity = _identity(path)
    if identity[2] > limit:
        raise DataError('Frozen-data metadata exceeds its byte bound')
    try: fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError: raise DataError('Frozen-data file cannot be opened') from None
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(source.fileno())
        if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != identity:
            raise DataError('Frozen-data file changed while opening')
        raw = source.read(limit+1)
    if len(raw) > limit or _identity(path) != identity:
        raise DataError('Frozen-data file changed or exceeded its bound')
    return raw


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DataError('Duplicate key in frozen-data metadata')
        result[key] = value
    return result


def _json(raw):
    def invalid(_):
        raise DataError('Nonfinite frozen-data metadata')
    try:
        value = json.loads(raw, object_pairs_hook=_object, parse_constant=invalid)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise DataError('Invalid frozen-data JSON') from None
    if not isinstance(value, dict):
        raise DataError('Frozen-data metadata must be an object')
    return value


def _raw_verified(raw, session):
    if not isinstance(raw, dict) or raw.get('available') is not True or raw.get('format') != 'depth-raw-jsonl-v1':
        return False
    if raw.get('watermarks_match') is False:
        return False
    try:
        sequence = _number(session['last_sequence'], 1)
        if _number(raw.get('committed_through_sequence')) != sequence:
            return False
        if 'sqlite_last_sequence' in raw and _number(raw['sqlite_last_sequence']) != sequence:
            return False
    except (DataError, KeyError):
        return False
    return True


@dataclass(frozen=True)
class _Source:
    stream: FrozenStream
    audit: dict
    identity: tuple
    raw_verified: bool
    daily_checkpoint_verified: bool | None
    timing_eligible: bool

    def check(self):
        if _identity(self.stream.path) != self.identity:
            raise DataError('Frozen recording changed after its complete integrity audit')

    @property
    def session(self):
        return self.audit['header']['session']

    @property
    def clock_qualified(self):
        return self.audit['clock']['status'] == 'qualified_receipt_clocks'

    def identity_columns(self):
        return {key: str(self.session.get(key, '')) for key in IDENTITY_COLUMNS}

    def records(self):
        try:
            yield from self.stream.records()
        except (ValueError, OSError, KeyError, TypeError, ArithmeticError):
            raise DataError('Frozen recording failed validation during iteration') from None


def _sources(folder, entries, *, daily=False):
    if not isinstance(entries, list) or len(entries) > MAX_SESSIONS:
        raise DataError('Select at most one thousand bounded frozen recordings')
    result, ids = [], set()
    total_bytes = total_events = 0
    for entry in entries:
        if not isinstance(entry, dict) or entry.get('source') != 'ibkr_tws':
            raise DataError('Only explicitly recorded ibkr_tws sources are supported')
        sid = entry.get('session_id')
        if not isinstance(sid, str) or not re.fullmatch(r'[1-9][0-9]{0,17}', sid) or sid in ids:
            raise DataError('Frozen session IDs must be distinct positive decimal strings')
        if entry.get('kind') != 'depth_stream' or entry.get('file') != 'capture-'+sid+'.jsonl':
            raise DataError('Frozen capture path does not match its session')
        if not isinstance(entry.get('sha256'), str) or not re.fullmatch(r'[a-f0-9]{64}', entry['sha256']):
            raise DataError('Invalid frozen capture hash')
        size = _number(entry.get('bytes'), 1, MAX_SESSION_BYTES)
        events = _number(entry.get('event_count'), 1, MAX_SESSION_EVENTS)
        _number(entry.get('through_id'), 1)
        total_bytes += size; total_events += events
        if total_bytes > MAX_BYTES or total_events > MAX_EVENTS:
            raise DataError('Selected frozen recordings exceed the combined input bound')
        path = folder/entry['file']
        identity = _identity(path)
        if identity[2] != size:
            raise DataError('Frozen capture does not have its declared size')
        stream = FrozenStream(path, copy.deepcopy(entry), sid, 'ibkr_tws')
        try:
            audit = audit_stream(_AuditStream(stream))
        except (ValueError, OSError, KeyError, TypeError, ArithmeticError):
            raise DataError('Complete frozen recording failed its integrity or archive audit') from None
        if _identity(path) != identity:
            raise DataError('Frozen recording changed during its complete audit')
        clock = audit['clock']['status'] == 'qualified_receipt_clocks'
        raw = _raw_verified(entry.get('raw_metadata'), audit['header']['session'])
        times = pd.to_datetime([audit['first_unix_us'], audit['last_unix_us']], unit='us', utc=True, errors='coerce')
        checkpoint = entry.get('daily_checkpoint_verified') is True if daily else None
        timing = clock and raw and checkpoint is not False and not times.isna().any()
        result.append(_Source(stream, audit, identity, raw, checkpoint, bool(timing)))
        ids.add(sid)
    return tuple(result)


class _AuditStream:
    """Check the complete reconstruction schema during the shared byte audit."""
    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, key):
        return getattr(self.stream, key)

    def records(self):
        records = self.stream.records()
        header = next(records)
        yield header
        book = Book(header['session']['requested_rows'])
        for event in records:
            try:
                book.apply(event)
            except (KeyError, ValueError, TypeError, ArithmeticError):
                raise DataError('Frozen update schema cannot be reconstructed') from None
            yield event


def _frame(rows, columns):
    value = pd.DataFrame.from_records(rows, columns=columns)
    for key in ('session_id', 'contract_id', 'run_id', 'event_id', 'sequence',
                'received_unix_us', 'received_monotonic_ns', 'price_repr', 'size',
                'native_id', 'last_sequence', 'through_id', 'started_ms', 'ended_ms',
                'first_unix_us', 'last_unix_us', 'first_monotonic_ns', 'last_monotonic_ns'):
        if key in value:
            value[key] = value[key].astype('string')
    for key in ('clock_qualified', 'raw_watermarks_match', 'timing_eligible', 'usable'):
        if key in value:
            value[key] = value[key].astype('bool')
    if 'daily_checkpoint_verified' in value:
        value['daily_checkpoint_verified'] = value['daily_checkpoint_verified'].astype('boolean')
    if 'receipt_time' in value:
        value['receipt_time'] = pd.to_datetime(value['receipt_time'], utc=True, errors='coerce')
    return value


@dataclass(frozen=True)
class Dataset:
    """A small audit catalog and chunk iterators; never a concatenated archive."""
    report: dict | None
    sessions: pd.DataFrame
    quality: pd.DataFrame
    _sources: tuple[_Source, ...]
    _metadata: dict

    @property
    def audits(self):
        """Recomputed whole-stream audits, copied so callers cannot change gates."""
        return {s.stream.session_id: copy.deepcopy(s.audit) for s in self._sources}

    @property
    def metadata(self):
        """Declared manifest/index and all actual frozen header fields, copied."""
        return {**copy.deepcopy(self._metadata),
                'session_headers': {s.stream.session_id: copy.deepcopy(s.audit['header']) for s in self._sources}}

    def _check(self):
        # All sources were completely audited by the opener. Reject later edits
        # before returning even a first chunk from an otherwise valid session.
        for source in self._sources:
            source.check()

    def iter_events(self, chunksize=10_000):
        """Yield all original events; empty inputs yield one typed empty frame."""
        _chunk(chunksize)
        return self._events(chunksize)

    def _events(self, chunksize):
        self._check()
        rows = []
        yielded = False
        for source in self._sources:
            source.check()
            records = source.records()
            if next(records) != source.audit['header']:
                raise DataError('Frozen recording header changed after audit')
            for event in records:
                row = {**event, **source.identity_columns(), 'clock_qualified': source.clock_qualified,
                       'raw_watermarks_match': source.raw_verified, 'timing_eligible': source.timing_eligible}
                # Preserve every decoded field, including future native metadata
                # that has no dedicated stable DataFrame column yet.
                row['original_callback_json'] = json.dumps(event, ensure_ascii=False, allow_nan=False,
                                                           sort_keys=True, separators=(',', ':'))
                row['receipt_time'] = _timestamp(event['received_unix_us']) if source.timing_eligible else pd.NaT
                rows.append(row)
                if len(rows) == chunksize:
                    self._check(); yielded = True
                    yield _frame(rows, EVENT_COLUMNS)
                    rows = []
        if rows or not yielded:
            self._check()
            yield _frame(rows, EVENT_COLUMNS)

    def iter_curves(self, levels=10, chunksize=10_000, include_unqualified=False):
        """Yield every update in eligible sessions, including unusable book states.

        Explicit unqualified mode retains geometry with NaT times. Epoch and
        reconstruction_segment prevent connecting curves across hidden gaps.
        """
        _chunk(chunksize)
        if type(levels) is not int or not 1 <= levels <= 50 or type(include_unqualified) is not bool:
            raise DataError('Choose one through fifty fixed levels and a boolean clock policy')
        return self._curves(levels, chunksize, include_unqualified)

    def _curves(self, levels, chunksize, include_unqualified):
        # Import trusted repository code only; defining it opens no API or file.
        sys.path.insert(0, str(ROOT/'tools'))
        from daily_research_report import shape_metrics
        self._check()
        rows = []; yielded = False
        for source in self._sources:
            if not source.timing_eligible and not include_unqualified:
                continue
            source.check()
            book = Book(source.session['requested_rows'])
            reconstruction = 0
            records = source.records()
            if next(records) != source.audit['header']:
                raise DataError('Frozen recording header changed after audit')
            for event in records:
                previous = book.sequence
                book.apply(event)
                quality = book.quality()
                if event['kind'] != 'update' or book.sequence != previous+1 or quality != 'two_sided_unverified':
                    reconstruction += 1
                if event['kind'] != 'update':
                    continue
                values = None
                if quality == 'two_sided_unverified':
                    try:
                        values = shape_metrics(book, levels)
                    except (ValueError, ArithmeticError, TypeError):
                        quality = 'unsupported_metric_precision'
                        reconstruction += 1
                    if values is None and quality == 'two_sided_unverified':
                        quality = 'insufficient_distinct_levels'
                        reconstruction += 1
                row = {**source.identity_columns(), 'event_id': event['event_id'], 'sequence': event['sequence'],
                       'epoch': book.epoch, 'reconstruction_segment': reconstruction,
                       'received_unix_us': event['received_unix_us'], 'received_monotonic_ns': event['received_monotonic_ns'],
                       'receipt_time': _timestamp(event['received_unix_us']) if source.timing_eligible else pd.NaT,
                       'clock_qualified': source.clock_qualified, 'raw_watermarks_match': source.raw_verified,
                       'timing_eligible': source.timing_eligible, 'levels': levels, 'quality': quality,
                       'usable': values is not None, **(values or {})}
                rows.append(row)
                if len(rows) == chunksize:
                    self._check(); yielded = True
                    yield _frame(rows, CURVE_COLUMNS)
                    rows = []
        if rows or not yielded:
            self._check()
            yield _frame(rows, CURVE_COLUMNS)


def _timestamp(value):
    return pd.to_datetime(_number(value, 1), unit='us', utc=True, errors='coerce')


def _chunk(value):
    if type(value) is not int or not 1 <= value <= MAX_CHUNK:
        raise DataError('Chunk size must be an integer from one through 100000')


def _dataset(sources=(), report=None, metadata=None):
    rows = []
    by_id = {}
    for source in sources:
        session = source.session
        reason = ('daily_checkpoint_unverified' if source.daily_checkpoint_verified is False
                  else 'clock_audit_failed' if not source.clock_qualified else 'raw_watermarks_unverified' if not source.raw_verified
                  else 'timestamp_outside_pandas_range' if not source.timing_eligible else 'qualified')
        row = {**{k: session.get(k) for k in SESSION_COLUMNS}, **source.identity_columns(),
               'state': session['state'], 'requested_rows': session['requested_rows'],
               'event_count': source.audit['event_count'], 'through_id': str(source.stream.entry['through_id']),
               'sha256': source.stream.entry['sha256'], 'clock_qualified': source.clock_qualified,
               'daily_checkpoint_verified': source.daily_checkpoint_verified,
               'raw_watermarks_match': source.raw_verified, 'timing_eligible': source.timing_eligible, 'timing_reason': reason,
               **{k: source.audit[k] for k in ('first_unix_us', 'last_unix_us', 'first_monotonic_ns', 'last_monotonic_ns', 'sequence_gaps')},
               'clock_status': source.audit['clock']['status'],
               'clock_max_divergence_seconds': source.audit['clock']['max_divergence_seconds'],
               'clock_wall_regressions': source.audit['clock']['wall_regressions'],
               'clock_monotonic_regressions': source.audit['clock']['monotonic_regressions'],
               'original_session_json': json.dumps(session, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))}
        rows.append(row); by_id[session['session_id']] = row
    quality = []
    if report is not None:
        for item in report.get('segments', []):
            sid = item.get('segment', {}).get('session_id')
            observed = by_id.get(str(sid), {})
            reason = ('daily_checkpoint_unverified' if observed.get('daily_checkpoint_verified') is False
                      else item.get('reason'))
            quality.append({'session_id': sid, 'status': item.get('status'), 'reason': reason,
                            'input_available': bool(observed),
                            **{k: observed.get(k, False) for k in ('clock_qualified', 'raw_watermarks_match', 'daily_checkpoint_verified', 'timing_eligible')}})
    else:
        quality = [{'session_id': r['session_id'], 'status': 'verified_frozen_input', 'reason': r['timing_reason'],
                    'input_available': True, **{k: r[k] for k in ('clock_qualified', 'raw_watermarks_match', 'daily_checkpoint_verified', 'timing_eligible')}} for r in rows]
    return Dataset(report, _frame(rows, SESSION_COLUMNS), _frame(quality, QUALITY_COLUMNS), sources, metadata or {})


def open_bundle(path):
    """Open a private bundle directory (or its fixed manifest.json), without writes."""
    path = _path(path)
    folder = _directory(path.parent if path.name == 'manifest.json' else path)
    manifest = _json(_read(folder/'manifest.json', 8*1024**2))
    if type(manifest.get('schema_version')) is not int or manifest['schema_version'] != 1 or manifest.get('kind') != 'orderbook_python_bundle' or manifest.get('source') != 'ibkr_tws':
        raise DataError('Unsupported portable order-book bundle')
    return _dataset(_sources(folder, manifest.get('sessions')), metadata={'bundle_manifest': manifest})


def extract_bundle(zip_path, output):
    """Verify and extract a bounded ZIP into a NEW private directory, atomically.

    Only the fixed manifest/README and manifest-selected capture basenames are
    accepted. All bytes, declared hashes and whole-stream audits are verified
    before publication; existing output paths are never replaced or merged.
    The returned Dataset is the same audited offline view as open_bundle().
    """
    path, target = _path(zip_path), _path(output)
    identity = _zip_identity(path)
    if identity[2] > 8_100_000_000:
        raise DataError('Python bundle ZIP exceeds its compressed byte bound')
    if os.path.lexists(target):
        raise DataError('Choose a new bundle output directory')
    parent = _path(target.parent)
    try: info = parent.lstat()
    except OSError: raise DataError('Bundle output parent is unavailable') from None
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022
            or any((p/'.git').exists() for p in (parent, *parent.parents))):
        raise DataError('Bundle output parent must be owned, outside Git and not publicly writable')
    work = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        with os.fdopen(fd, 'rb') as original:
            opened = os.fstat(original.fileno())
            if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) != identity:
                raise DataError('Python bundle ZIP changed while opening')
            # ZipFile otherwise reads the entire central directory before its
            # public member API can enforce our limits. Its footer parser reads
            # only a bounded ZIP/ZIP64 end record, including the standard comment.
            end = zipfile._EndRecData(original)
            if (end is None or end[zipfile._ECD_SIZE] > 2*1024**2 or
                    end[zipfile._ECD_ENTRIES_TOTAL] > MAX_SESSIONS+2):
                raise DataError('Python bundle ZIP central directory exceeds its bound')
            original.seek(0)
            with zipfile.ZipFile(original, 'r') as archive:
                members = archive.infolist()
                if not 1 <= len(members) <= MAX_SESSIONS+2:
                    raise DataError('Python bundle ZIP has an invalid member count')
                names, total = {}, 0
                for member in members:
                    name = member.filename
                    if name in names or (name not in ('manifest.json', 'README.txt') and
                                         not re.fullmatch(r'capture-[1-9][0-9]{0,17}\.jsonl', name)):
                        raise DataError('Python bundle ZIP contains an unsafe or duplicate path')
                    mode = member.external_attr >> 16
                    if (member.is_dir() or stat.S_IFMT(mode) not in (0, stat.S_IFREG) or member.flag_bits & 1 or
                            member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                        raise DataError('Python bundle ZIP member type is unsupported')
                    limit = 8*1024**2 if name == 'manifest.json' else 65536 if name == 'README.txt' else MAX_SESSION_BYTES
                    if member.file_size > limit or member.file_size < 1:
                        raise DataError('Python bundle ZIP member exceeds its byte bound')
                    total += member.file_size
                    if total > MAX_BYTES:
                        raise DataError('Python bundle ZIP exceeds its uncompressed byte bound')
                    names[name] = member
                if 'manifest.json' not in names:
                    raise DataError('Python bundle ZIP has no manifest')
                manifest = _json(archive.read(names['manifest.json']))
                if (type(manifest.get('schema_version')) is not int or manifest['schema_version'] != 1 or
                        manifest.get('kind') != 'orderbook_python_bundle' or manifest.get('source') != 'ibkr_tws'):
                    raise DataError('Unsupported portable order-book bundle')
                entries = manifest.get('sessions')
                if not isinstance(entries, list) or len(entries) > MAX_SESSIONS:
                    raise DataError('Python bundle ZIP has an invalid recording list')
                expected = {'manifest.json'} | ({'README.txt'} if 'README.txt' in names else set())
                by_name = {}
                for entry in entries:
                    if not isinstance(entry, dict): raise DataError('Python bundle ZIP entry is invalid')
                    sid = entry.get('session_id')
                    if not isinstance(sid, str) or not re.fullmatch(r'[1-9][0-9]{0,17}', sid):
                        raise DataError('Python bundle ZIP session identity is invalid')
                    name = 'capture-'+sid+'.jsonl'
                    if entry.get('file') != name or name in by_name or name not in names:
                        raise DataError('Python bundle ZIP stream path differs from its manifest')
                    if names[name].file_size != _number(entry.get('bytes'), 1, MAX_SESSION_BYTES):
                        raise DataError('Python bundle ZIP stream size differs from its manifest')
                    by_name[name] = entry; expected.add(name)
                if expected != set(names):
                    raise DataError('Python bundle ZIP contains unselected streams')
                if shutil.disk_usage(parent).free < total+MIN_FREE_BYTES:
                    raise DataError('Bundle extraction requires its full size plus two GiB of free space')
                work = Path(tempfile.mkdtemp(prefix='.python-bundle-', dir=parent))
                for name, member in names.items():
                    digest, size = hashlib.sha256(), 0
                    fd = os.open(work/name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
                    with archive.open(member, 'r') as compressed, os.fdopen(fd, 'wb') as saved:
                        for block in iter(lambda: compressed.read(1_048_576), b''):
                            size += len(block)
                            if size > member.file_size:
                                raise DataError('Python bundle ZIP expanded beyond its declared size')
                            if shutil.disk_usage(work).free < MIN_FREE_BYTES+len(block):
                                raise DataError('Bundle extraction stopped to preserve two GiB of free space')
                            digest.update(block); saved.write(block)
                        saved.flush(); os.fsync(saved.fileno())
                    if size != member.file_size or (name in by_name and digest.hexdigest() != by_name[name].get('sha256')):
                        raise DataError('Python bundle ZIP stream integrity mismatch')
                open_bundle(work)  # Full byte, identity, terminal and clock audits before publication.
        if _zip_identity(path) != identity:
            raise DataError('Python bundle ZIP changed during extraction')
        _publish_bundle(work, target)
        work = None
        return open_bundle(target)
    except DataError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error, NotImplementedError):
        raise DataError('Python bundle ZIP failed safe extraction or integrity validation') from None
    finally:
        if work is not None:
            shutil.rmtree(work)  # Only this invocation's newly created private scratch directory.


def _publish_bundle(work, target):
    """Linux atomic no-replace rename also refuses a concurrently created output."""
    parent = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        try: rename = ctypes.CDLL(None, use_errno=True).renameat2
        except AttributeError: raise DataError('Atomic bundle publication is unavailable') from None
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(parent, os.fsencode(work.name), parent, os.fsencode(target.name), 1) != 0:
            raise DataError('Bundle output already exists or atomic publication was refused')
        os.fsync(parent)
    finally:
        os.close(parent)


def open_daily_report(session_date, data_dir=None):
    """Open the date-owned immutable report version; absent days return no rows."""
    try:
        parsed = date.fromisoformat(session_date)
    except (TypeError, ValueError):
        raise DataError('Choose a valid ISO session date') from None
    if parsed.isoformat() != session_date:
        raise DataError('Choose a valid ISO session date')
    base = _path(data_dir if data_dir is not None else Path.home()/'.local/share/derivative-lab')
    index_path = base/'daily-research-reports'/session_date/'index.json'
    _path(index_path)
    try:
        index_path.lstat()
    except FileNotFoundError:
        return _dataset()
    _directory(base); _directory(index_path.parent.parent); _directory(index_path.parent)
    index = _json(_read(index_path, 262144))
    rid = index.get('report_id')
    if (type(index.get('schema_version')) is not int or index['schema_version'] != 1 or index.get('session_date') != session_date
            or not isinstance(rid, str) or not re.fullmatch(r'[a-f0-9]{64}', rid)
            or not isinstance(index.get('collection_id'), str) or not re.fullmatch(r'[a-f0-9]{32}', index['collection_id'])):
        raise DataError('Daily report index identity is invalid')
    folder = _directory(index_path.parent/rid)
    manifest = _json(_read(folder/'manifest.json', 262144))
    if manifest != index:
        raise DataError('Daily report manifest differs from its date-owned index')
    raw_report = None
    if not isinstance(manifest.get('artifacts'), dict):
        raise DataError('Daily report artifact metadata is invalid')
    for key, (filename, limit) in ARTIFACTS.items():
        entry = manifest.get('artifacts', {}).get(key, {})
        if not isinstance(entry, dict) or entry.get('file') != filename or not isinstance(entry.get('sha256'), str) or not re.fullmatch(r'[a-f0-9]{64}', entry['sha256']):
            raise DataError('Daily report artifact metadata is invalid')
        raw = _read(folder/filename, limit)
        if len(raw) != _number(entry.get('bytes'), 1, limit) or hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise DataError('Daily report artifact integrity mismatch')
        if key == 'json': raw_report = raw
    report = _json(raw_report)
    if (type(report.get('schema_version')) is not int or report['schema_version'] != 1 or report.get('kind') != 'daily_displayed_depth_research'
            or report.get('source') != 'ibkr_tws' or report.get('synthetic') is not False
            or any(report.get(k) != index[k] for k in ('session_date', 'collection_id', 'report_id'))):
        raise DataError('Daily report source or identity differs from its index')
    fingerprint = report.get('input_fingerprint')
    if not isinstance(fingerprint, dict):
        raise DataError('Daily report input fingerprint is missing')
    raw_fingerprint = (json.dumps(fingerprint, sort_keys=True, allow_nan=False, ensure_ascii=False,
                                 separators=(',', ':'))+'\n').encode()
    if hashlib.sha256(raw_fingerprint).hexdigest() != rid:
        raise DataError('Daily report input fingerprint differs from its version')
    entries = []
    required = {'kind', 'file', 'session_id', 'event_count', 'through_id', 'sha256', 'bytes'}
    segments = report.get('segments')
    if not isinstance(segments, list) or len(segments) > MAX_DAILY_SESSIONS:
        raise DataError('Invalid daily report recording list')
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get('segment'), dict):
            raise DataError('Invalid daily report segment metadata')
        entry = segment.get('provenance')
        if not isinstance(entry, dict) or not required.issubset(entry):
            continue  # The report retains excluded/unverified partial inputs.
        if str(segment.get('segment', {}).get('session_id')) != entry['session_id']:
            raise DataError('Daily report segment differs from its frozen input')
        if entry.get('source', 'ibkr_tws') != 'ibkr_tws':
            raise DataError('Daily report frozen input has a different source')
        entries.append({**entry, 'source': 'ibkr_tws', 'raw_metadata': segment.get('raw_metadata'),
                        'daily_checkpoint_verified': (segment['segment'].get('finalized') is True and
                                                      segment.get('checkpoint_verification') == 'verified')})
    return _dataset(_sources(folder, entries, daily=True), report, {'daily_index': index, 'version_manifest': manifest})
