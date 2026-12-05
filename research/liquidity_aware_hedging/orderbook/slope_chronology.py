"""Strict offline receipt-clock replay for slope-regime research.

Every selected stream is audited, then every eligible callback is replayed in
sequence. A valid clock row never bridges an invalid intermediate book, reset,
insufficient selected depth, stale side, recording boundary or local-clock jump.
This is displayed-book reconstruction, not an order/fill/impact simulator.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from depth_replay import Book, size_number
from .descriptive import _levels
from .python_data import DataError, open_bundle
from .multiday_analysis import (
    discover_export_set, _sha, _identity, _read_json, _fingerprint,
    _write_csv, _private_json, _code_hashes as _base_code_hashes,
)

ROOT = Path(__file__).resolve().parents[3]
NY = ZoneInfo('America/New_York')
ALGORITHM = 'strict-receipt-clock-slope-v1'
NS = 1_000_000_000
MAX_FRAMES = 1_000_000
MAX_SESSION_FRAMES = 100_000
SIDE_FIELDS = ['depth', 'mean_distance_bps', 'std_distance_bps',
               'q50_distance_bps', 'q90_distance_bps', 'skewness',
               'excess_kurtosis', 'hhi', 'entropy', 'near_share', 'slope_bps',
               'level_count', 'slope_bps_per_1000', 'linear_slope_bps',
               'linear_r2', 'linear_rmse_bps']
SHAPE_FIELDS = ['midpoint', 'spread_bps', 'tightness_bps', 'depth_imbalance',
                'visible_depth'] + [side+'_'+key for side in ('bid', 'ask') for key in SIDE_FIELDS]
FRAME_FIELDS = [
    'grid_id', 'session_id', 'source', 'symbol', 'venue', 'contract_id', 'run_id',
    'recording_date', 'day', 'decision_ns', 'decision_us', 'receipt_time',
    'last_event_id', 'sequence', 'epoch', 'generation', 'episode_id',
    'valid', 'quality', 'clock_qualified', 'raw_watermarks_match',
    'timing_eligible', 'ask_side_age_s', 'bid_side_age_s', 'levels',
    'reference_quantity', *SHAPE_FIELDS,
    'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000',
    'ask_ladder_json', 'bid_ladder_json', 'current_buy_available',
    'current_buy_vwap', 'current_buy_cost_bps',
]
EPISODE_FIELDS = ['session_id', 'day', 'episode_id', 'grid_rows', 'start_ns',
                  'end_ns', 'start_time', 'end_time', 'duration_seconds']
ID_FIELDS = ['grid_id', 'session_id', 'contract_id', 'run_id', 'decision_ns',
             'decision_us', 'last_event_id', 'sequence', 'epoch', 'generation',
             'episode_id', 'start_ns', 'end_ns', 'last_sequence', 'through_id',
             'started_ms', 'ended_ms', 'native_id', 'first_unix_us', 'last_unix_us',
             'first_monotonic_ns', 'last_monotonic_ns']


def code_hashes():
    return {**_base_code_hashes(), str(Path(__file__).relative_to(ROOT)): _sha(Path(__file__))}


def _config(levels, step_seconds, max_side_age_seconds, reference_quantity):
    if type(levels) is not int or not 2 <= levels <= 50:
        raise DataError('Slope chronology requires two through fifty distinct prices per side')
    if type(step_seconds) is not int or not 1 <= step_seconds <= 60:
        raise DataError('Choose a whole clock step from one through sixty seconds')
    for value, name, maximum in [(max_side_age_seconds, 'side age', 60),
                                  (reference_quantity, 'reported quantity', 1e9)]:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value <= maximum):
            raise DataError('Choose a positive finite '+name+' within its bound')
    return dict(levels=levels, step_seconds=step_seconds,
                max_side_age_seconds=float(max_side_age_seconds),
                reference_quantity=float(reference_quantity))


def _enough_distinct(rows, count):
    previous = None
    found = 0
    for row in rows:
        if row['price'] != previous:
            found += 1
            if found >= count:
                return True
            previous = row['price']
    return False


def _ladder(levels):
    return [[repr(float(price)), str(quantity)] for price, quantity in levels]


def _decimal_levels(rows, count):
    """Aggregate adjacent equal prices without rounding original decimal sizes."""
    result = []
    with localcontext() as arithmetic:
        arithmetic.prec = 384
        for row in rows:
            price, quantity = float(row['price']), size_number(row['size'])
            if result and result[-1][0] == price:
                combined = result[-1][1]+quantity
                if combined-result[-1][1] != quantity:
                    raise DataError('Selected size aggregation exceeds exact supported precision')
                result[-1] = (price, combined)
            elif len(result) < count:
                result.append((price, quantity))
            else:
                break
    return result


def _vwap(asks, quantity):
    with localcontext() as arithmetic:
        arithmetic.prec = 384
        remaining = Decimal(str(quantity))
        total = Decimal(0)
        for price, available in asks:
            take = min(remaining, available)
            total += take*Decimal(str(price))
            remaining -= take
            if remaining == 0:
                value = float(total/Decimal(str(quantity)))
                if not math.isfinite(value):
                    raise DataError('Reference book cost exceeds supported precision')
                return value
    return None


def _replay_source(source, *, levels, step_seconds, max_side_age_seconds,
                   reference_quantity, progress=None):
    """One complete audited source -> prefix-only clock rows and exact barriers."""
    if str(ROOT/'tools') not in sys.path:
        sys.path.insert(0, str(ROOT/'tools'))
    from daily_research_report import shape_metrics
    source.check()
    records = source.records()
    if next(records) != source.audit['header']:
        raise DataError('Recording header changed after its whole-stream audit')
    first_ns = int(source.audit['first_monotonic_ns'])
    last_ns = int(source.audit['last_monotonic_ns'])
    step = step_seconds*NS
    first_grid = (first_ns+step-1)//step*step
    frame_count = max(0, (last_ns-first_grid)//step+1)
    if frame_count > MAX_SESSION_FRAMES:
        raise DataError('Recording exceeds the bounded clock grid; increase its step')
    book = Book(source.session['requested_rows'])
    sid = source.stream.session_id
    recording_date = datetime.fromtimestamp(source.session['started_ms']/1000, NY).date().isoformat()
    side_stamps = [None, None]
    previous_ns = previous_us = None
    last_event = None
    generation = episode_counter = observed = updates = 0
    previous_grid_valid = False
    previous_grid_generation = None
    previous_grid_day = None
    event_quality = Counter()
    grid_quality = Counter()
    barriers = Counter()
    rows = []
    pending = next(records, None)

    def apply_event(event):
        nonlocal generation, observed, updates, previous_ns, previous_us, last_event
        stamp = int(event['received_monotonic_ns'])
        wall = int(event['received_unix_us'])
        observed += 1
        updates += event['kind'] == 'update'
        clock_jump = (previous_ns is not None and
                      abs((wall-previous_us)*1000-(stamp-previous_ns)) > NS)
        if clock_jump:
            generation += 1; barriers['local_clock_jump'] += 1
            side_stamps[:] = [None, None]
        if event['kind'] in ('start', 'reset'):
            generation += 1; barriers[event['kind']] += 1
            side_stamps[:] = [None, None]
        book.apply(event)
        # Side age describes the most recently received side callback, not its
        # last usable geometry. Transient crossed/unordered books break episodes
        # below, while their known receipt timestamps remain available. Structural
        # invalidation/reset clears the book and both timestamps.
        if not book.active or not book.valid:
            side_stamps[:] = [None, None]
        elif event['kind'] == 'update' and event.get('side') in (0, 1):
            side_stamps[event['side']] = stamp
        reason = book.quality()
        if reason == 'two_sided_unverified' and (
                not _enough_distinct(book.bids, levels) or
                not _enough_distinct(book.asks, levels)):
            reason = 'insufficient_distinct_levels'
        event_quality[reason] += 1
        if reason != 'two_sided_unverified':
            generation += 1; barriers['invalid_intermediate_state'] += 1
        previous_ns, previous_us, last_event = stamp, wall, event
        if progress and observed % 250_000 == 0:
            progress({'phase': 'chronological_replay', 'session_id': sid,
                      'callbacks_replayed': observed,
                      'session_callbacks': int(source.audit['event_count'])})

    for grid in range(first_grid, last_ns+1, step):
        # Include every event at this time before sampling; never use a future row.
        while pending is not None and int(pending['received_monotonic_ns']) <= grid:
            apply_event(pending)
            pending = next(records, None)
        if last_event is None:
            raise DataError('No prefix observation at the first clock-grid instant')
        wall_us = int(last_event['received_unix_us']) + (grid-int(last_event['received_monotonic_ns']))//1000
        when = pd.to_datetime(wall_us, unit='us', utc=True)
        day = when.tz_convert(NY).date().isoformat()
        reason = book.quality()
        ages = [(grid-stamp)/NS if stamp is not None else None for stamp in side_stamps]
        values = None
        if reason == 'two_sided_unverified':
            if (not _enough_distinct(book.bids, levels) or
                    not _enough_distinct(book.asks, levels)):
                reason = 'insufficient_distinct_levels'
            elif any(age is None or age > max_side_age_seconds for age in ages):
                reason = 'stale_or_missing_side_update'
            else:
                try:
                    values = shape_metrics(book, levels)
                except (ValueError, ArithmeticError, TypeError):
                    reason = 'unsupported_metric_precision'
                if values is None and reason == 'two_sided_unverified':
                    reason = 'insufficient_distinct_levels'
        valid = values is not None
        if valid and (not previous_grid_valid or previous_grid_generation != generation
                      or previous_grid_day != day):
            episode_counter += 1
        episode_id = sid+':'+str(episode_counter) if valid else ''
        row = {**source.identity_columns(), 'grid_id': sid+':'+str(grid),
               'recording_date': recording_date, 'day': day,
               'decision_ns': str(grid), 'decision_us': str(wall_us),
               'receipt_time': when.isoformat(), 'last_event_id': str(last_event['event_id']),
               'sequence': str(book.sequence), 'epoch': str(book.epoch),
               'generation': str(generation), 'episode_id': episode_id,
               'valid': valid, 'quality': reason, 'clock_qualified': source.clock_qualified,
               'raw_watermarks_match': source.raw_verified, 'timing_eligible': source.timing_eligible,
               'ask_side_age_s': ages[0], 'bid_side_age_s': ages[1], 'levels': levels,
               'reference_quantity': reference_quantity, 'ask_ladder_json': '',
               'bid_ladder_json': '', 'current_buy_available': False,
               **(values or {})}
        if valid:
            bids, asks = _decimal_levels(book.bids, levels), _decimal_levels(book.asks, levels)
            row['ask_ladder_json'] = json.dumps(_ladder(asks), separators=(',', ':'))
            row['bid_ladder_json'] = json.dumps(_ladder(bids), separators=(',', ':'))
            row['current_buy_vwap'] = _vwap(asks, reference_quantity)
            row['current_buy_available'] = row['current_buy_vwap'] is not None
            row['current_buy_cost_bps'] = (10000*(row['current_buy_vwap']-values['midpoint'])/values['midpoint']
                                          if row['current_buy_available'] else None)
            for side in ('bid', 'ask'):
                beta = values.get(side+'_linear_slope_bps')
                row[side+'_slope_quantity_bps_per_1000'] = (
                    beta/values[side+'_depth']*1000 if beta is not None else None)
        rows.append(row); grid_quality[reason] += 1
        previous_grid_valid, previous_grid_generation, previous_grid_day = valid, generation, day
    # Terminal callbacks can fall after the final grid. They still must be applied
    # and reconciled; no quote is created after the recording's terminal boundary.
    while pending is not None:
        apply_event(pending)
        pending = next(records, None)
    source.check()
    if observed != int(source.audit['event_count']) or updates != int(source.audit['event_counts'].get('update', 0)):
        raise DataError('Chronological replay did not consume every audited callback')
    if len(rows) != frame_count:
        raise DataError('Chronological grid count did not reconcile')
    summary = {'callbacks_replayed': observed, 'updates_replayed': updates,
               'grid_rows': len(rows), 'valid_grid_rows': sum(r['valid'] for r in rows),
               'event_quality_counts_json': json.dumps(event_quality, sort_keys=True),
               'grid_quality_counts_json': json.dumps(grid_quality, sort_keys=True),
               'barrier_counts_json': json.dumps(barriers, sort_keys=True)}
    return rows, summary


def episode_table(frames, step_seconds=1):
    """Exact valid clock runs; duration is elapsed first-to-last grid time."""
    if frames.empty:
        return pd.DataFrame(columns=EPISODE_FIELDS)
    rows = []
    for (sid, day, episode), group in frames.loc[frames['valid']].groupby(
            ['session_id', 'day', 'episode_id'], sort=False, observed=True):
        times = group['decision_ns'].map(int).to_numpy()
        if len(times) > 1 and not np.all(np.diff(times) == step_seconds*NS):
            raise DataError('A claimed continuous episode contains a clock gap')
        rows.append(dict(session_id=str(sid), day=str(day), episode_id=str(episode),
                         grid_rows=len(group), start_ns=str(times[0]), end_ns=str(times[-1]),
                         start_time=str(group.iloc[0]['receipt_time']),
                         end_time=str(group.iloc[-1]['receipt_time']),
                         duration_seconds=(int(times[-1])-int(times[0]))/NS))
    return pd.DataFrame(rows, columns=EPISODE_FIELDS)


def build_chronological_cache(base, cache_dir, *, levels=10, step_seconds=1,
                              max_side_age_seconds=5., reference_quantity=100.,
                              progress=None):
    """Audit all selected sources, replay every eligible callback, publish once."""
    settings = _config(levels, step_seconds, max_side_age_seconds, reference_quantity)
    catalog = discover_export_set(base)
    config = {**settings, 'algorithm': ALGORITHM,
              'source_fingerprint': catalog['source_fingerprint'],
              'code_hashes': code_hashes(), 'python_version': platform.python_version(),
              'pandas_version': pd.__version__, 'numpy_version': np.__version__}
    fingerprint = _fingerprint(config)
    target = Path(cache_dir).expanduser().absolute()
    if target.exists():
        return load_chronological_cache(target, expected_fingerprint=fingerprint)
    if target.is_symlink():
        raise DataError('Chronological cache destination cannot be a symlink')
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < 5*1024**3:
        raise DataError('Chronological research requires at least five GiB of output headroom')
    work = Path(tempfile.mkdtemp(prefix='.'+target.name+'-', dir=target.parent))
    os.chmod(work, 0o700)
    published = False
    try:
        all_frames, all_sessions = [], []
        done = 0
        for folder in catalog['bundles']:
            if progress:
                progress({'phase': 'audit_bundle', 'bundle': Path(folder).name,
                          'sessions_completed': done, 'sessions_total': len(catalog['sessions'])})
            dataset = open_bundle(folder)
            for source in dataset._sources:
                sid = source.stream.session_id
                session = dataset.sessions.loc[dataset.sessions['session_id'].eq(sid)].iloc[0].to_dict()
                session.update(recording_date=datetime.fromtimestamp(source.session['started_ms']/1000, NY).date().isoformat(),
                               event_count=int(source.audit['event_count']),
                               update_count=int(source.audit['event_counts'].get('update', 0)),
                               daily_checkpoint_verified=None, callbacks_replayed=0, updates_replayed=0,
                               grid_rows=0, valid_grid_rows=0, event_quality_counts_json='{}',
                               grid_quality_counts_json='{}', barrier_counts_json='{}',
                               quality_evidence='whole_stream_reaudited')
                if source.timing_eligible:
                    frames, summary = _replay_source(source, **settings, progress=progress)
                    if len(all_frames)+len(frames) > MAX_FRAMES:
                        raise DataError('Chronological grid exceeds one million rows; increase step')
                    all_frames.extend(frames); session.update(summary)
                all_sessions.append(session); done += 1
                if progress:
                    progress({'phase': 'session_complete', 'session_id': sid,
                              'sessions_completed': done, 'sessions_total': len(catalog['sessions']),
                              'grid_rows': session['grid_rows'], 'valid_grid_rows': session['valid_grid_rows'],
                              'timing_reason': session['timing_reason']})
        if done != len(catalog['sessions']):
            raise DataError('Not every selected source received its audit')
        if discover_export_set(base)['source_fingerprint'] != catalog['source_fingerprint']:
            raise DataError('Frozen inputs changed during chronological replay')
        frame = pd.DataFrame(all_frames, columns=FRAME_FIELDS)
        episodes = episode_table(frame, step_seconds)
        _write_csv(work/'frames.csv.gz', all_frames, FRAME_FIELDS)
        fields = list(dict.fromkeys(key for row in all_sessions for key in row))
        _write_csv(work/'sessions.csv.gz', all_sessions, fields)
        _write_csv(work/'episodes.csv.gz', episodes.to_dict('records'), EPISODE_FIELDS)
        artifacts = {name: {'bytes': (work/name).stat().st_size, 'sha256': _sha(work/name)}
                     for name in ('frames.csv.gz', 'sessions.csv.gz', 'episodes.csv.gz')}
        metadata = dict(schema_version=1, status='complete',
                        created_utc=datetime.now(timezone.utc).isoformat(),
                        fingerprint=fingerprint, config=config, artifacts=artifacts,
                        source_base=str(catalog['base']), input_identities=catalog['input_identities'],
                        recordings_audited=done,
                        callbacks_verified=sum(s['event_count'] for s in all_sessions),
                        updates_verified=sum(s['update_count'] for s in all_sessions),
                        eligible_callbacks_replayed=sum(s['callbacks_replayed'] for s in all_sessions),
                        eligible_updates_replayed=sum(s['updates_replayed'] for s in all_sessions),
                        timing_eligible_recordings=sum(bool(s['timing_eligible']) for s in all_sessions),
                        grid_rows=len(frame), valid_grid_rows=int(frame['valid'].sum()) if len(frame) else 0,
                        continuous_episodes=len(episodes),
                        continuity='Every callback is applied; every intermediate book and selected distinct-depth state is checked. Resets, invalid states, local-clock jumps, stale or missing side updates, invalid grid rows, recording boundaries and date changes break episodes.',
                        clock_basis='Local callback receipt clocks, not exchange timestamps; side age is last side callback age, not per-price freshness.',
                        quantity_unit='feed_reported_size_units_not_certified_shares_or_USD',
                        reconstruction='two_sided_unverified',
                        broker_contacted=False, source_archives_modified=False,
                        daily_plan_finalization_qualified=False)
        _private_json(work/'cache.json', metadata)
        if target.exists():
            raise DataError('Chronological destination appeared; no existing cache was overwritten')
        os.rename(work, target); published = True
    finally:
        if not published:
            # Only this function's newly created private staging directory.
            shutil.rmtree(work)
    return load_chronological_cache(target, expected_fingerprint=fingerprint)


def load_chronological_cache(cache_dir, *, expected_fingerprint=None):
    folder = Path(cache_dir).expanduser().resolve()
    metadata = _read_json(folder/'cache.json')
    if metadata.get('schema_version') != 1 or metadata.get('status') != 'complete':
        raise DataError('Chronological cache is incomplete')
    if expected_fingerprint is not None and metadata.get('fingerprint') != expected_fingerprint:
        raise DataError('Chronological source/settings differ; use a new cache path')
    if metadata.get('config', {}).get('code_hashes') != code_hashes():
        raise DataError('Chronological implementation changed; use a new cache path')
    for path, identity in metadata['input_identities'].items():
        if _identity(Path(path)) != identity:
            raise DataError('Frozen chronological input identity changed')
    tables = {}
    for name in ('frames', 'sessions', 'episodes'):
        path = folder/(name+'.csv.gz'); artifact = metadata['artifacts'][path.name]
        if _identity(path)[2] != artifact['bytes'] or _sha(path) != artifact['sha256']:
            raise DataError('Chronological cache artifact integrity mismatch')
        table = pd.read_csv(path, dtype={key: 'string' for key in ID_FIELDS}, keep_default_na=True)
        if 'receipt_time' in table:
            table['receipt_time'] = pd.to_datetime(table['receipt_time'], format='ISO8601', utc=True, errors='raise')
        for key in ('valid', 'clock_qualified', 'raw_watermarks_match', 'timing_eligible', 'current_buy_available'):
            if key in table and not table.empty:
                if not table[key].isin([True, False]).all():
                    raise DataError('Invalid cached chronology eligibility flag')
                table[key] = table[key].astype(bool)
        tables[name] = table
    if (len(tables['frames']) != metadata['grid_rows'] or
            len(tables['sessions']) != metadata['recordings_audited'] or
            len(tables['episodes']) != metadata['continuous_episodes']):
        raise DataError('Chronological artifact row counts do not reconcile')
    if not tables['frames']['grid_id'].is_unique:
        raise DataError('Chronological clock row IDs are not unique')
    return {**tables, 'metadata': metadata, 'cache_dir': folder}
