"""Lossless daily matrices of discrete sampled books, with explicit local gaps.

This reads already-audited chronological rows. It neither rebuilds raw callbacks
nor repairs clocks, missing books, source geometry or temporal continuity.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import ctypes
from datetime import date
from decimal import Decimal
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pandas as pd

from .combined_timeline import combine_timeline
from .cost_curve_data import _ladder
from .python_data import DataError

VERSION = 'daily-discrete-snapshot-matrix-v1'
BOOL_FIELDS = ['static_usable', 'snapshot_rth_eligible',
    'strict_continuity_from_previous', 'capture_boundary_before',
    'first_snapshot_for_capture', 'same_timestamp_other_capture',
    'overlap_with_other_capture_interval']
NEW_FIELDS = ['daily_row_index', 'previous_daily_grid_id',
    'elapsed_us_from_previous_daily_row', *BOOL_FIELDS,
    'snapshot_timestamp_multiplicity', 'observed_capture_intervals_active']
GAP_FIELDS = ['day', 'category', 'previous_grid_id', 'grid_id',
    'previous_session_id', 'session_id', 'previous_receipt_time', 'receipt_time',
    'elapsed_us', 'previous_static_usable', 'static_usable',
    'clock_qualified', 'raw_watermarks_match', 'timing_eligible',
    'quality', 'timing_reason', 'capture_started_ms_metadata',
    'capture_ended_ms_metadata', 'gap_duration_unknown']


def _day(value):
    try:
        if type(value) is not str or date.fromisoformat(value).isoformat() != value:
            raise ValueError
    except (TypeError, ValueError):
        raise DataError('Catalog dates must remain canonical YYYY-MM-DD strings') from None
    return value


def _bool(value):
    if not isinstance(value, (bool, np.bool_)):
        raise DataError('Catalog qualification flags must remain explicit booleans')
    return bool(value)


def _source_identity(value):
    if value is None:
        return {'status': 'not_supplied', 'identity_verified_by_this_transformation': False}
    if not isinstance(value, dict) or not value:
        raise DataError('Frozen source identity must be a nonempty JSON object')
    try:
        text = json.dumps(value, allow_nan=False, sort_keys=True)
        if len(text.encode()) > 1_000_000:
            raise ValueError
        result = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        raise DataError('Frozen source identity must be bounded finite JSON metadata') from None
    return {'status': 'caller_supplied_frozen_identity',
            'identity_verified_by_this_transformation': False, 'identity': result}


def _catalog(sessions):
    required = {'session_id', 'recording_date', 'clock_qualified',
                'raw_watermarks_match', 'timing_eligible'}
    if (not isinstance(sessions, pd.DataFrame) or not sessions.columns.is_unique
            or not required.issubset(sessions) or len(sessions) > 1000):
        raise DataError('Require the complete bounded recording catalog')
    if sessions.session_id.duplicated().any():
        raise DataError('Catalog recording identities must be unique')
    for row in sessions[list(required)].to_dict('records'):
        if type(row['session_id']) is not str or not re.fullmatch(r'[1-9][0-9]{0,21}', row['session_id']):
            raise DataError('Catalog session IDs must remain exact positive integer strings')
        _day(row['recording_date'])
        flags = [_bool(row[k]) for k in ('clock_qualified', 'raw_watermarks_match', 'timing_eligible')]
        if flags[2] and not all(flags[:2]):
            raise DataError('Catalog timing qualification contradicts clock/raw evidence')
    return sessions.copy(deep=True)


def _receipt_metadata(value):
    # Metadata must be JSON-safe while source frame columns retain their dtype.
    return value.isoformat() if isinstance(value, pd.Timestamp) else str(value)


def _gap_category(previous, current):
    if previous.session_id != current.session_id:
        return 'recording_boundary'
    if not bool(previous.static_usable) or not bool(current.static_usable):
        return 'invalid_observed_snapshot'
    if bool(current.source_epoch_changed):
        return 'epoch_or_reset_boundary'
    if bool(current.source_generation_changed):
        return 'generation_change_between_valid_samples'
    if current.source_previous_grid_id != previous.grid_id:
        return 'other_capture_interleaving'
    return 'original_strict_episode_boundary'


def _field_dictionary(frame, original_columns):
    details = {
        'daily_row_index': 'Zero-based display order within date; not an equal-time spacing claim.',
        'previous_daily_grid_id': 'Previous preserved observed row on this date, including invalid rows.',
        'elapsed_us_from_previous_daily_row': 'Exact receipt-clock endpoint elapsed microseconds; empty for first row. Not outage duration.',
        'static_usable': 'Original valid sampled-book flag, with unchanged clock/raw/timing and exact ordered-ladder checks; includes all recorded hours.',
        'snapshot_rth_eligible': 'Existing analysis_usable flag for 09:30 <= New York clock <16:00; not a new exchange-calendar check.',
        'strict_continuity_from_previous': 'Both adjacent daily rows are usable, from the same capture, and immediately consecutive in its original strict episode. Never promoted at a join.',
        'capture_boundary_before': 'Previous observed row on this date belongs to another capture.',
        'first_snapshot_for_capture': 'This is the first sampled row of its capture; no earlier depth row is invented.',
        'same_timestamp_other_capture': 'Another capture supplies an observed row at this exact timestamp. Both are retained in stable input order.',
        'overlap_with_other_capture_interval': 'Timestamp lies in another capture observed-row min/max interval; does not establish continuous valid overlap.',
        'snapshot_timestamp_multiplicity': 'Number of preserved rows at the exact timestamp on this date.',
        'observed_capture_intervals_active': 'Count of observed capture min/max intervals containing this timestamp, including its own.',
    }
    result = {}
    for field in frame:
        if re.fullmatch(r'(bid|ask)_(price|size)_[0-9]{2}', field):
            description = ('Exact original selected-ladder string token. Missing for every invalid row; '
                           'no carry-forward, zero padding, sorting or decimal normalization. Sizes are feed-reported units.')
        else:
            description = details.get(field, 'Original replay or combined-timeline field preserved without changing its value or meaning.')
        result[field] = {'dtype': str(frame[field].dtype), 'description': description,
                         'original_field': field in original_columns,
                         'source_stage': 'original_chronological_replay' if field in original_columns else 'daily_matrix_or_combined_timeline'}
    return result


def build_daily_snapshot_matrices(frames, sessions, *, levels=10,
                                  step_seconds=1, source_identity=None):
    """Return daily_frames, gap_ledger and full-catalog coverage without filling.

    Input is the original sampled replay, before combined-timeline fields are
    appended. All original fields survive. The complete recording catalog adds
    empty, schema-bearing dates for sessions without trusted timed rows.
    ``source_identity`` records caller-supplied provenance; this pure function
    does not independently reopen or hash original archives.
    """
    if type(levels) is not int or not 2 <= levels <= 50:
        raise DataError('Choose two through fifty original selected levels')
    catalog = _catalog(sessions)
    if (not isinstance(frames, pd.DataFrame) or not frames.columns.is_unique
            or not {'session_id', 'clock_qualified', 'raw_watermarks_match', 'timing_eligible',
                    'ask_ladder_json', 'bid_ladder_json', 'levels'}.issubset(frames)):
        raise DataError('Require original selected-ladder columns and level metadata')
    wide_fields = [f'{side}_{kind}_{i:02d}' for side in ('bid', 'ask')
                   for kind in ('price', 'size') for i in range(1, levels+1)]
    if set(NEW_FIELDS+wide_fields).intersection(frames):
        raise DataError('Input already contains daily-matrix output fields')
    timeline = combine_timeline(frames, step_seconds=step_seconds)
    if not set(frames.session_id).issubset(set(catalog.session_id)):
        raise DataError('A sampled recording is absent from the full catalog')
    by_id = catalog.set_index('session_id')
    for sid, group in frames.groupby('session_id', sort=False):
        source = by_id.loc[sid]
        if not bool(source.timing_eligible):
            raise DataError('Untimed catalog recordings cannot supply trusted sampled timestamps')
        for key in ('clock_qualified', 'raw_watermarks_match', 'timing_eligible'):
            if not group[key].eq(source[key]).all():
                raise DataError('Sampled clock/raw/timing flags contradict their recording catalog')
    combined = timeline['frames']
    wide = {name: [None]*len(combined) for name in wide_fields}
    for index, row in enumerate(combined[['valid','levels','bid_ladder_json','ask_ladder_json']].itertuples(index=False)):
        if not bool(row.valid):
            continue
        if isinstance(row.levels, (bool, np.bool_)) or row.levels != levels:
            raise DataError('A usable snapshot has inconsistent selected-level metadata')
        parsed = {}
        for side in ('bid', 'ask'):
            value = getattr(row, side+'_ladder_json')
            _ladder(value, levels, bid=side=='bid')  # Original exact-decimal quality contract.
            rows = json.loads(value)
            parsed[side] = rows
            for i, (price, size) in enumerate(rows, 1):
                wide[f'{side}_price_{i:02d}'][index] = price
                wide[f'{side}_size_{i:02d}'][index] = size
        if Decimal(parsed['bid'][0][0]) >= Decimal(parsed['ask'][0][0]):
            raise DataError('A usable selected ladder is locked or crossed')
    for name, values in wide.items():
        combined[name] = pd.array(values, dtype='string')
    combined['static_usable'] = combined.valid.astype('boolean')
    combined['snapshot_rth_eligible'] = combined.analysis_usable.astype('boolean')
    daily_frames, ledger, coverage = {}, [], []
    all_days = sorted(set(catalog.recording_date) | set(combined.day))
    for day in all_days:
        daily = combined.loc[combined.day.eq(day)].copy().reset_index(drop=True)
        n = len(daily)
        local_values = {name: [] for name in NEW_FIELDS if name not in ('static_usable','snapshot_rth_eligible')}
        intervals = []
        for _, group in daily.groupby('session_id', sort=False):
            times = group.decision_us.map(int)
            intervals.append((min(times), max(times)))
        starts, ends = sorted(x[0] for x in intervals), sorted(x[1] for x in intervals)
        multiplicity = daily.groupby('decision_us', sort=False).size().to_dict()
        collision = daily.groupby('decision_us', sort=False).session_id.nunique().to_dict()
        previous = None
        for index, row in enumerate(daily.itertuples(index=False)):
            continuous = bool(previous is not None and previous.session_id == row.session_id
                and bool(previous.static_usable) and bool(row.static_usable)
                and row.source_previous_grid_id == previous.grid_id
                and bool(row.source_continuous_from_previous_row))
            stamp = int(row.decision_us)
            active = bisect_right(starts, stamp)-bisect_left(ends, stamp)
            values = dict(daily_row_index=str(index),
                previous_daily_grid_id=previous.grid_id if previous is not None else '',
                elapsed_us_from_previous_daily_row=str(stamp-int(previous.decision_us)) if previous is not None else '',
                strict_continuity_from_previous=continuous,
                capture_boundary_before=bool(previous is not None and previous.session_id != row.session_id),
                first_snapshot_for_capture=row.source_previous_grid_id == '',
                same_timestamp_other_capture=collision[row.decision_us] > 1,
                overlap_with_other_capture_interval=active > 1,
                snapshot_timestamp_multiplicity=int(multiplicity[row.decision_us]),
                observed_capture_intervals_active=active)
            for key, value in values.items():
                local_values[key].append(value)
            if previous is not None and not continuous:
                ledger.append(dict(day=day, category=_gap_category(previous,row),
                    previous_grid_id=previous.grid_id, grid_id=row.grid_id,
                    previous_session_id=previous.session_id, session_id=row.session_id,
                    previous_receipt_time=previous.receipt_time, receipt_time=row.receipt_time,
                    elapsed_us=values['elapsed_us_from_previous_daily_row'],
                    previous_static_usable=bool(previous.static_usable), static_usable=bool(row.static_usable),
                    clock_qualified=bool(row.clock_qualified), raw_watermarks_match=bool(row.raw_watermarks_match),
                    timing_eligible=bool(row.timing_eligible),quality=row.quality,timing_reason='',
                    capture_started_ms_metadata='',capture_ended_ms_metadata='',gap_duration_unknown=True))
            previous = row
        for name, values in local_values.items():
            daily[name] = pd.array(values, dtype='boolean' if name in BOOL_FIELDS else
                'Int64' if name in ('snapshot_timestamp_multiplicity','observed_capture_intervals_active') else 'string')
        daily_frames[day] = daily
        owned = catalog.loc[catalog.recording_date.eq(day)]
        rows_sids = set(daily.session_id)
        no_rows = owned.loc[~owned.session_id.isin(set(combined.session_id))]
        for row in no_rows.to_dict('records'):
            reason = row.get('timing_reason','')
            if pd.isna(reason):reason = ''
            if not reason:
                reason = ('clock_audit_failed' if not row['clock_qualified'] else
                          'raw_watermarks_unverified' if not row['raw_watermarks_match'] else 'no_sampled_rows')
            ledger.append(dict(day=day,category='catalog_recording_without_timed_rows',
                previous_grid_id='',grid_id='',previous_session_id='',session_id=row['session_id'],
                previous_receipt_time='',receipt_time='',elapsed_us='',previous_static_usable=None,
                static_usable=False,clock_qualified=bool(row['clock_qualified']),
                raw_watermarks_match=bool(row['raw_watermarks_match']),timing_eligible=bool(row['timing_eligible']),
                quality='',timing_reason=str(reason),capture_started_ms_metadata=str(row.get('started_ms','')),
                capture_ended_ms_metadata=str(row.get('ended_ms','')),gap_duration_unknown=True))
        coverage.append(dict(day=day,catalog_recordings=len(owned),row_recordings=len(rows_sids),
            catalog_clock_blocked_recordings=int((~owned.clock_qualified).sum()),
            catalog_raw_unverified_recordings=int((~owned.raw_watermarks_match).sum()),
            catalog_timing_eligible_recordings=int(owned.timing_eligible.sum()),
            catalog_recordings_without_timed_rows=len(no_rows),snapshot_rows=n,
            static_usable_rows=int(daily.static_usable.sum()),
            snapshot_rth_eligible_rows=int(daily.snapshot_rth_eligible.sum()),
            invalid_snapshot_rows=int((~daily.static_usable).sum()),
            strict_continuity_links=int(daily.strict_continuity_from_previous.sum()),
            timestamp_collision_rows=int(daily.same_timestamp_other_capture.sum()),
            observed_capture_interval_overlap_rows=int(daily.overlap_with_other_capture_interval.sum()),
            first_snapshot_time=_receipt_metadata(daily.receipt_time.iloc[0]) if n else '',
            last_snapshot_time=_receipt_metadata(daily.receipt_time.iloc[-1]) if n else '',
            coverage_status='timed_rows_present' if n else 'catalog_only_no_trusted_timed_rows',
            source_session_ids_json=json.dumps(owned.session_id.tolist()),
            snapshot_session_ids_json=json.dumps(sorted(rows_sids)),
            quality_counts_json=json.dumps({str(k):int(v) for k,v in daily.quality.value_counts().items()},sort_keys=True)))
    gaps = pd.DataFrame(ledger, columns=GAP_FIELDS)
    for name in GAP_FIELDS:
        gaps[name] = pd.array(gaps[name], dtype='boolean' if name in
            ('previous_static_usable','static_usable','clock_qualified','raw_watermarks_match','timing_eligible','gap_duration_unknown') else 'string')
    counts = pd.DataFrame(coverage)
    schema = next(iter(daily_frames.values())) if daily_frames else combined
    metadata = dict(version=VERSION,kind='daily_discrete_sampled_orderbook_matrices',
        levels=levels,step_seconds=step_seconds,catalog_dates=len(all_days),catalog_recordings=len(catalog),
        snapshot_rows=len(combined),static_usable_rows=int(combined.static_usable.sum()),
        snapshot_rth_eligible_rows=int(combined.snapshot_rth_eligible.sum()),
        snapshot_dates=int(combined.day.nunique()),gap_ledger_rows=len(gaps),
        quantity_unit='feed_reported_not_certified_shares',raw_callbacks_included=False,
        row_basis='Existing sampled replay clock rows; not the complete raw callback archive. Snapshot distributions use sampled-clock weights, not per-update weights.',
        timestamps='Original existing sampled replay receipt timestamps; no new resampling, rounding or interpolation.',
        wide_values='Original selected-ladder string tokens, validated using the existing exact-decimal ladder contract.',
        gap_ledger_scope='Within-date adjacent observed rows lacking original strict continuity, plus untimed catalog recordings. Endpoint elapsed time is not outage duration.',
        day_pooling='Discrete static snapshots may be pooled by date; row adjacency never implies model-path continuity.',
        missing_observations_imputed=False,invalid_rows_removed=False,quality_rules_changed=False,
        original_fields_preserved=True,clock_blocked_recordings_given_timed_rows=False,
        source_identity=_source_identity(source_identity))
    if sum(len(x) for x in daily_frames.values()) != len(frames):
        raise DataError('Daily matrix row counts do not reconcile')
    return dict(daily_frames=daily_frames,gap_ledger=gaps,coverage=counts,sessions=catalog,
                field_dictionary=_field_dictionary(schema, set(frames.columns)),metadata=metadata)


def _publish_new(source, target):
    if os.name == 'nt':
        os.rename(source,target)  # Windows refuses an existing destination.
        return
    library = ctypes.CDLL(None,use_errno=True)
    rename = getattr(library,'renameat2',None)
    if rename is None:
        raise DataError('This platform lacks atomic no-overwrite directory publication')
    rename.argtypes = [ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100,os.fsencode(source),-100,os.fsencode(target),1) != 0:
        code=ctypes.get_errno()
        if code==errno.EEXIST:
            raise DataError('Daily matrix destination already exists')
        raise OSError(code,os.strerror(code))


def write_daily_snapshot_matrices(result, destination):
    """Atomically publish a new CSV.gz/JSON bundle; never overwrite a bundle."""
    if (not isinstance(result,dict) or not {'daily_frames','gap_ledger','coverage',
            'sessions','field_dictionary','metadata'}.issubset(result)
            or result['metadata'].get('version') != VERSION):
        raise DataError('Require a completed daily-matrix transformation')
    target = Path(destination).expanduser().absolute()
    if '..' in target.parts or any(p.is_symlink() for p in (target,*target.parents)):
        raise DataError('Daily matrix destination must not contain symlinks or parent traversal')
    if target.exists():
        raise DataError('Daily matrix destination already exists')
    target.parent.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.'+target.name+'-',dir=target.parent))
    try:
        (work/'snapshots').mkdir(mode=0o700)
        def json_file(relative,value):
            p=work/relative
            p.write_text(json.dumps(value,indent=2,allow_nan=False,sort_keys=True)+'\n');p.chmod(0o600)
        def csv_file(relative,frame):
            p=work/relative
            frame.to_csv(p,index=False,compression={'method':'gzip','mtime':0} if p.suffix=='.gz' else None)
            p.chmod(0o600)
        daily_manifest = {}
        for day,frame in result['daily_frames'].items():
            _day(day)
            csv_file('snapshots/'+day+'.csv.gz',frame)
            selected=result['coverage'].loc[result['coverage'].day.eq(day)]
            if len(selected)!=1:
                raise DataError('Daily coverage identity does not reconcile')
            entry=selected.iloc[0].to_dict()
            json_file('snapshots/'+day+'.metadata.json',entry)
            daily_manifest[day]={'file':'snapshots/'+day+'.csv.gz','metadata':'snapshots/'+day+'.metadata.json','rows':len(frame),'static_usable_rows':int(frame.static_usable.sum()),'snapshot_rth_eligible_rows':int(frame.snapshot_rth_eligible.sum())}
        csv_file('gap_ledger.csv.gz',result['gap_ledger'])
        csv_file('coverage.csv',result['coverage'])
        csv_file('sessions.csv.gz',result['sessions'])
        json_file('field_dictionary.json',result['field_dictionary'])
        json_file('metadata.json',result['metadata'])
        json_file('source_identity.json',result['metadata']['source_identity'])
        artifacts = {}
        for p in sorted(work.rglob('*')):
            if p.is_file():
                with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                artifacts[p.relative_to(work).as_posix()]={'bytes':p.stat().st_size,'sha256':digest}
        manifest={'status':'complete','version':VERSION,'kind':result['metadata']['kind'],
            'snapshot_rows':result['metadata']['snapshot_rows'],'catalog_dates':result['metadata']['catalog_dates'],
            'daily_files':daily_manifest,'artifacts':artifacts,'invalid_rows_removed':False,
            'missing_observations_imputed':False,'quality_rules_changed':False}
        json_file('manifest.json',manifest)
        _publish_new(work,target)
        return target
    except BaseException:
        if work.exists() and work.parent==target.parent and work.name.startswith('.'+target.name+'-'):
            shutil.rmtree(work)
        raise
