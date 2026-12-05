"""Offline sampled curve analysis of an integrity-checked multi-bundle export.

All streams receive the existing whole-stream byte/schema/clock audit. Every
eligible update is replayed, but geometry is evaluated only at a deterministic
uniform sample of candidate update indices, chosen before quality is observed.
Each retained state is an isolated snapshot: no continuity, OFI, dwell time or
forecasting inference is made between samples. This module has no network,
broker, database or order interface.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import stat
import sys
import tempfile
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np

from depth_replay import Book
from .python_data import DataError, open_bundle
from .book_shape import spatial_statistics
from .descriptive import _levels

ALGORITHM = 'multiday-isolated-update-srs-v1'
NY = ZoneInfo('America/New_York')
ROOT = Path(__file__).resolve().parents[3]
SCOPE = {'symbol': 'SPY', 'venue': 'BATS', 'contract_id': '756733',
         'currency': 'USD', 'source': 'ibkr_tws'}
MAX_STATES = 250_000
MAX_PROFILE_ROWS = 10_000_000
STATE_FIELDS = ['state_id', 'session_id', 'source', 'symbol', 'venue', 'contract_id', 'run_id',
                'session_date', 'recording_date', 'event_id', 'sequence', 'epoch',
                'reconstruction_segment', 'continuity_status', 'sample_gap',
                'received_unix_us', 'received_monotonic_ns', 'receipt_time', 'levels',
                'clock_qualified', 'raw_watermarks_match', 'timing_eligible',
                'candidate_update_count', 'sampled_update_count', 'sampling_probability',
                'sampling_weight', 'quality', 'usable', 'midpoint', 'spread_bps',
                'tightness_bps', 'depth_imbalance', 'visible_depth']
_SIDE_FIELDS = ['depth', 'mean_distance_bps', 'std_distance_bps', 'q50_distance_bps',
                'q90_distance_bps', 'skewness', 'excess_kurtosis', 'hhi', 'entropy',
                'near_share', 'slope_bps', 'level_count', 'slope_bps_per_1000',
                'linear_slope_bps', 'linear_r2', 'linear_rmse_bps']
STATE_FIELDS += [side+'_'+key for side in ('bid', 'ask') for key in _SIDE_FIELDS]
PROFILE_FIELDS = ['state_id', 'side', 'rank', 'distance_bps', 'size_fraction', 'cumulative_fraction']


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & 0o077):
        raise DataError('Inputs and caches must be private owned regular files')
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _read_json(path, limit=8*1024**2):
    identity = _identity(path)
    if identity[2] > limit:
        raise DataError('Analysis metadata exceeds its bound')
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or _identity(path) != identity:
        raise DataError('Analysis metadata changed or is not an object')
    return value


def _inside(base, relative):
    if not isinstance(relative, str):
        raise DataError('Expected a relative export member path')
    raw = Path(relative)
    if raw.is_absolute() or '..' in raw.parts:
        raise DataError('Export members must stay within the selected folder')
    target = base/raw
    if target.is_symlink() or not target.resolve().is_relative_to(base):
        raise DataError('Export member escaped its source folder')
    return target


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _code_hashes():
    files = [Path(__file__), Path(__file__).with_name('offline_shape_metrics.py'),
             ROOT/'research/liquidity_aware_hedging/depth_replay.py']
    files += [Path(__file__).with_name(name) for name in
              ('python_data.py', 'research_dataset.py', 'book_shape.py', 'descriptive.py')]
    return {str(path.relative_to(ROOT)): _sha(path) for path in files}


def discover_export_set(base):
    """Read the frozen catalog cheaply; quality remains declared until build_cache.

    Source file identities are recorded, but this inventory is not a substitute
    for the complete audits performed during cache construction.
    """
    base = Path(base).expanduser().resolve()
    if not base.is_dir():
        raise DataError('Choose an existing completed export-set directory')
    master_path = base/'dataset.json'
    master = _read_json(master_path)
    if (master.get('schema_version') != 1 or master.get('export_complete') is not True
            or master.get('scope') != SCOPE):
        raise DataError('Require a completed direct SPY/BATS ibkr_tws export set')
    members = master.get('bundle_manifests')
    if not isinstance(members, list) or not 1 <= len(members) <= 1000:
        raise DataError('Require one through one thousand bounded bundle manifests')
    rows, bundles, identities, ids = [], [], {}, set()
    identities[str(master_path)] = _identity(master_path)
    for member in members:
        manifest_path = _inside(base, member.get('manifest'))
        manifest = _read_json(manifest_path)
        expected_hash = member.get('manifest_sha256')
        if not isinstance(expected_hash, str) or _sha(manifest_path) != expected_hash:
            raise DataError('Export-set manifest hash mismatch')
        if (manifest.get('kind') != 'orderbook_python_bundle'
                or manifest.get('schema_version') != 1 or manifest.get('source') != 'ibkr_tws'):
            raise DataError('Unsupported bundle in export set')
        identities[str(manifest_path)] = _identity(manifest_path)
        entries = manifest.get('sessions')
        if not isinstance(entries, list) or not entries:
            raise DataError('An export bundle has no recording inventory')
        bundle_events = 0
        for entry in entries:
            sid = entry.get('session_id')
            if not isinstance(sid, str) or not re.fullmatch(r'[1-9][0-9]{0,17}', sid) or sid in ids:
                raise DataError('Recording IDs must be unique decimal strings')
            if entry.get('file') != 'capture-'+sid+'.jsonl':
                raise DataError('Unexpected capture member path')
            path = _inside(manifest_path.parent, entry['file'])
            identity = _identity(path)
            if identity[2] != int(entry['bytes']):
                raise DataError('Frozen stream size differs from its manifest')
            with path.open('rb') as stream:
                line = stream.readline(65537)
            if len(line) > 65536 or not line.endswith(b'\n'):
                raise DataError('Unsupported capture header')
            header = json.loads(line)
            session = header['session']
            if (session.get('session_id') != sid or any(session.get(k) != v for k, v in SCOPE.items())
                    or session.get('smart_depth') != 0):
                raise DataError('A recording does not match the selected direct equity')
            count = int(entry['event_count'])
            if count != int(session['event_count']):
                raise DataError('Recording callback counts differ')
            audit = entry.get('audit', {})
            qualified = audit.get('clock', {}).get('status') == 'qualified_receipt_clocks'
            raw = entry.get('raw_metadata', {}).get('watermarks_match') is True
            row = {key: session.get(key) for key in
                   ('session_id', 'source', 'symbol', 'venue', 'contract_id', 'run_id',
                    'currency', 'state', 'requested_rows', 'started_ms', 'ended_ms')}
            row.update(recording_date=datetime.fromtimestamp(session['started_ms']/1000, NY).date().isoformat(),
                       event_count=count, update_count=int(audit.get('event_counts', {}).get('update', 0)),
                       clock_qualified=qualified, raw_watermarks_match=raw,
                       timing_eligible=qualified and raw,
                       timing_reason='declared_qualified' if qualified and raw else
                       'clock_audit_failed' if not qualified else 'raw_watermarks_unverified',
                       clock_status=audit.get('clock', {}).get('status'),
                       sequence_gaps=audit.get('sequence_gaps'), sha256=entry['sha256'],
                       bundle=str(manifest_path.parent), file=str(path),
                       quality_evidence='manifest_declared_not_yet_reaudited')
            rows.append(row); ids.add(sid); identities[str(path)] = identity
            bundle_events += count
        if bundle_events != int(manifest['totals']['events']):
            raise DataError('Bundle callback total does not reconcile')
        bundles.append(str(manifest_path.parent))
    if len(rows) != master.get('recordings') or sum(r['event_count'] for r in rows) != master.get('callbacks'):
        raise DataError('Export-set totals do not reconcile with every bundle')
    if len(rows) > 1000:
        raise DataError('Export-set session inventory exceeds one thousand')
    fingerprint = _fingerprint({'master_sha256': _sha(master_path),
                                'manifests': members, 'identities': identities})
    return {'base': base, 'sessions': pd.DataFrame(rows), 'bundles': bundles,
            'source_fingerprint': fingerprint, 'input_identities': identities,
            'declared_quality_only': True}


def _selected_indices(session_id, count, cap):
    """Uniform SRS-WOR candidate update indices, independent of geometry."""
    if type(count) is not int or count < 0 or type(cap) is not int or cap < 1:
        raise DataError('Invalid sample population or cap')
    seed = int(hashlib.sha256((ALGORITHM+':'+str(session_id)).encode()).hexdigest(), 16)
    return sorted(random.Random(seed).sample(range(count), min(count, cap)))


def _sample_source(source, levels, sample_per_session, progress=None):
    # Source has already received python_data.open_bundle's complete audit.
    from .offline_shape_metrics import shape_metrics
    source.check()
    count = int(source.audit['event_counts'].get('update', 0))
    chosen = set(_selected_indices(source.stream.session_id, count, sample_per_session))
    k = len(chosen)
    rows, profiles = [], []
    book = Book(source.session['requested_rows'])
    records = source.records()
    if next(records) != source.audit['header']:
        raise DataError('Recording header changed after its audit')
    observed = updates = 0
    for event in records:
        observed += 1
        book.apply(event)
        if event['kind'] != 'update':
            continue
        index = updates
        updates += 1
        if progress and updates % 250_000 == 0:
            progress({'phase': 'replay', 'session_id': source.stream.session_id,
                      'updates_replayed': updates, 'session_updates': count})
        if index not in chosen:
            continue
        quality = book.quality()
        values = None
        if quality == 'two_sided_unverified':
            try:
                values = shape_metrics(book, levels)
            except (ValueError, ArithmeticError, TypeError):
                quality = 'unsupported_metric_precision'
            if values is None and quality == 'two_sided_unverified':
                quality = 'insufficient_distinct_levels'
        timestamp = pd.to_datetime(int(event['received_unix_us']), unit='us', utc=True)
        sid = source.stream.session_id
        state_id = sid+':'+str(event['sequence'])
        row = {**source.identity_columns(), 'state_id': state_id,
               'session_date': timestamp.tz_convert(NY).date().isoformat(),
               'recording_date': datetime.fromtimestamp(source.session['started_ms']/1000, NY).date().isoformat(),
               'event_id': str(event['event_id']), 'sequence': str(event['sequence']),
               'epoch': str(book.epoch), 'reconstruction_segment': str(event['sequence']),
               'continuity_status': 'not_evaluated_between_samples', 'sample_gap': True,
               'received_unix_us': str(event['received_unix_us']),
               'received_monotonic_ns': str(event['received_monotonic_ns']),
               'receipt_time': timestamp.isoformat(), 'levels': levels,
               'clock_qualified': source.clock_qualified, 'raw_watermarks_match': source.raw_verified,
               'timing_eligible': source.timing_eligible, 'candidate_update_count': count,
               'sampled_update_count': k, 'sampling_probability': k/count,
               'sampling_weight': count/k, 'quality': quality, 'usable': values is not None,
               **(values or {})}
        rows.append(row)
        if values is not None:
            for side, entries in [('bid', book.bids), ('ask', book.asks)]:
                selected = _levels(entries)[:levels]
                _, distances, weights = spatial_statistics(selected, values['midpoint'], side == 'bid', 5.)
                cumulative = 0.
                for rank, (distance, weight) in enumerate(zip(distances, weights), 1):
                    cumulative += float(weight)
                    profiles.append({'state_id': state_id, 'side': side, 'rank': rank,
                                     'distance_bps': float(distance), 'size_fraction': float(weight),
                                     'cumulative_fraction': cumulative})
                if len(selected) != levels or abs(cumulative-1.) > 1e-9:
                    raise DataError('Sample spatial profile failed its fixed-depth normalization')
    source.check()
    if observed != int(source.audit['event_count']) or updates != count or len(rows) != k:
        raise DataError('Full replay or candidate sample count did not reconcile')
    return rows, profiles, {'updates_replayed': updates, 'sampled_updates': k,
                            'usable_sampled_states': sum(r['usable'] for r in rows),
                            'sample_quality_counts_json': json.dumps(Counter(r['quality'] for r in rows), sort_keys=True)}


def _write_csv(path, rows, fields):
    with path.open('xb') as raw:
        os.chmod(path, 0o600)
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as compressed:
            import io
            with io.TextIOWrapper(compressed, encoding='utf-8', newline='') as text:
                writer = csv.DictWriter(text, fieldnames=fields, extrasaction='raise')
                writer.writeheader(); writer.writerows(rows)


def _private_json(path, value):
    with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def build_cache(base, cache_dir, *, levels=10, sample_per_session=2000, force=False, progress=None):
    """Audit every stream and replay every eligible update into an immutable cache.

    Existing matching caches are reused after source identities and cache hashes
    are checked. A changed source, algorithm or setting requires a NEW cache path.
    force=True never deletes or overwrites an existing cache.
    """
    if type(levels) is not int or not 1 <= levels <= 50:
        raise DataError('Choose one through fifty distinct levels per side')
    if type(sample_per_session) is not int or not 1 <= sample_per_session <= 10_000:
        raise DataError('Choose a sample cap from one through ten thousand per session')
    catalog = discover_export_set(base)
    target = Path(cache_dir).expanduser().absolute()
    config = {'algorithm': ALGORITHM, 'source_fingerprint': catalog['source_fingerprint'],
              'levels': levels, 'sample_per_session': sample_per_session,
              'code_hashes': _code_hashes(), 'pandas_version': pd.__version__,
              'numpy_version': np.__version__, 'python_version': platform.python_version()}
    fingerprint = _fingerprint(config)
    if target.exists():
        if force:
            raise DataError('Caches are immutable; choose a new cache directory instead of force-overwriting')
        return load_cache(target, expected_fingerprint=fingerprint)
    if target.is_symlink():
        raise DataError('Cache destination cannot be a symlink')
    planned = sum(min(int(n), sample_per_session) for n in catalog['sessions']['update_count'])
    if planned > MAX_STATES or planned*2*levels > MAX_PROFILE_ROWS:
        raise DataError('Requested sample/depth exceeds bounded cache size; reduce the sample cap')
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.'+target.name+'-', dir=target.parent))
    os.chmod(work, 0o700)
    published = False
    try:
        all_states, all_profiles, all_sessions = [], [], []
        done = 0
        for folder in catalog['bundles']:
            if progress:
                progress({'phase': 'audit_bundle', 'bundle': Path(folder).name,
                          'sessions_completed': done, 'sessions_total': len(catalog['sessions'])})
            dataset = open_bundle(folder)
            for source in dataset._sources:
                sid = source.stream.session_id
                frame = dataset.sessions.loc[dataset.sessions['session_id'].eq(sid)]
                session = frame.iloc[0].to_dict()
                session['recording_date'] = datetime.fromtimestamp(source.session['started_ms']/1000, NY).date().isoformat()
                session['event_count'] = int(source.audit['event_count'])
                session['update_count'] = int(source.audit['event_counts'].get('update', 0))
                session['quality_evidence'] = 'whole_stream_reaudited'
                session['updates_replayed'] = session['sampled_updates'] = session['usable_sampled_states'] = 0
                session['sample_quality_counts_json'] = '{}'
                if source.timing_eligible:
                    states, profiles, summary = _sample_source(source, levels, sample_per_session, progress)
                    if (len(all_states)+len(states) > MAX_STATES or
                            len(all_profiles)+len(profiles) > MAX_PROFILE_ROWS):
                        raise DataError('Recomputed sample/depth exceeds bounded cache size; reduce the sample cap')
                    all_states.extend(states); all_profiles.extend(profiles); session.update(summary)
                # Avoid nullable pandas values in manifest serialization/CSV.
                session['daily_checkpoint_verified'] = None
                all_sessions.append(session); done += 1
                if progress:
                    progress({'phase': 'session_complete', 'session_id': sid,
                              'sessions_completed': done, 'sessions_total': len(catalog['sessions']),
                              'sampled_updates': session['sampled_updates'],
                              'usable_sampled_states': session['usable_sampled_states'],
                              'timing_reason': session['timing_reason']})
        if done != len(catalog['sessions']):
            raise DataError('Not every selected recording was audited')
        if discover_export_set(base)['source_fingerprint'] != catalog['source_fingerprint']:
            raise DataError('The selected export set changed during processing')
        _write_csv(work/'states.csv.gz', all_states, STATE_FIELDS)
        _write_csv(work/'profiles.csv.gz', all_profiles, PROFILE_FIELDS)
        session_fields = list(dict.fromkeys(key for row in all_sessions for key in row))
        _write_csv(work/'sessions.csv.gz', all_sessions, session_fields)
        artifacts = {name: {'bytes': (work/name).stat().st_size, 'sha256': _sha(work/name)}
                     for name in ('states.csv.gz', 'profiles.csv.gz', 'sessions.csv.gz')}
        metadata = {'schema_version': 1, 'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'fingerprint': fingerprint, 'config': config,
                    'source_base': str(catalog['base']), 'input_identities': catalog['input_identities'],
                    'artifacts': artifacts, 'recordings_audited': done,
                    'callbacks_verified': sum(s['event_count'] for s in all_sessions),
                    'updates_verified': sum(s['update_count'] for s in all_sessions),
                    'eligible_updates_replayed': sum(s['updates_replayed'] for s in all_sessions),
                    'timing_eligible_recordings': sum(bool(s['timing_eligible']) for s in all_sessions),
                    'sampled_candidate_states': len(all_states),
                    'usable_sampled_states': sum(r['usable'] for r in all_states),
                    'profile_rows': len(all_profiles),
                    'sampling': {'design': 'deterministic_seed_uniform_without_replacement_within_session',
                                 'population': 'all post-update callbacks in each timing-eligible recording',
                                 'selection_precedes_quality': True,
                                 'weight': 'candidate_update_count / sampled_update_count',
                                 'conditional_usable_estimates': 'weighted ratio estimates, not full-population counts or moments'},
                    'continuity': 'Every eligible event applied; each sampled state is conservatively isolated. Segment is its own sequence, not an exact full-series invalid-state counter. sample_gap denotes omitted sampled-between states, not an observed delivery gap.',
                    'limits': ['Local receipt timestamps, not exchange timestamps.',
                               'Geometry remains two_sided_unverified; no validated order flow or forecasts.',
                               'No lines, returns, OFI or dwell inference between sampled snapshots.',
                               'Profiles normalize each side within each state; no raw quantity pooling.']}
        _private_json(work/'cache.json', metadata)
        if target.exists():
            raise DataError('Cache destination appeared during construction; outputs were not overwritten')
        os.rename(work, target); published = True
    finally:
        if not published:
            # Only this function's new, private, bounded staging directory.
            shutil.rmtree(work)
    return load_cache(target, expected_fingerprint=fingerprint)


def load_cache(cache_dir, *, expected_fingerprint=None):
    """Check immutable cache bytes and frozen source identities before loading."""
    folder = Path(cache_dir).expanduser().resolve()
    metadata = _read_json(folder/'cache.json')
    if metadata.get('schema_version') != 1 or metadata.get('status') != 'complete':
        raise DataError('Cache is not completed')
    if expected_fingerprint is not None and metadata.get('fingerprint') != expected_fingerprint:
        raise DataError('Cache source/settings/code differ; choose a new cache directory')
    if metadata.get('config', {}).get('code_hashes') != _code_hashes():
        raise DataError('Analysis implementation changed; choose a new cache directory')
    for path, identity in metadata['input_identities'].items():
        if _identity(Path(path)) != identity:
            raise DataError('A frozen input changed after cache construction')
    frames = {}
    id_fields = ('state_id', 'session_id', 'contract_id', 'run_id', 'event_id', 'sequence',
                 'epoch', 'reconstruction_segment', 'received_unix_us', 'received_monotonic_ns',
                 'last_sequence', 'through_id', 'started_ms', 'ended_ms', 'native_id',
                 'first_unix_us', 'last_unix_us', 'first_monotonic_ns', 'last_monotonic_ns')
    for name in ('states', 'profiles', 'sessions'):
        path = folder/(name+'.csv.gz'); entry = metadata['artifacts'][path.name]
        if _identity(path)[2] != entry['bytes'] or _sha(path) != entry['sha256']:
            raise DataError('Cached analysis artifact integrity mismatch')
        frame = pd.read_csv(path, dtype={key: 'string' for key in id_fields}, keep_default_na=True)
        if 'receipt_time' in frame:
            frame['receipt_time'] = pd.to_datetime(frame['receipt_time'], utc=True, errors='raise')
        for key in ('clock_qualified', 'raw_watermarks_match', 'timing_eligible', 'usable', 'sample_gap'):
            if key in frame and not frame.empty:
                if not frame[key].isin([True, False]).all():
                    raise DataError('Invalid cache eligibility flag')
                frame[key] = frame[key].astype(bool)
        frames[name] = frame
    if len(frames['states']) != metadata['sampled_candidate_states'] or len(frames['profiles']) != metadata['profile_rows']:
        raise DataError('Cached analysis row counts do not reconcile')
    if not frames['states']['state_id'].is_unique:
        raise DataError('Cached state identities are not unique')
    return {**frames, 'metadata': metadata, 'cache_dir': folder}
