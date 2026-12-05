"""Combine audited clock rows without erasing invalid states or continuity breaks.

This is a pure transformation of the existing one-second derived replay, not a
raw callback export, clock repair, quote interpolator or broker client.
"""
from __future__ import annotations

from datetime import date
import re

import numpy as np
import pandas as pd

from .python_data import DataError

EXTRA_FIELDS = [
    'timeline_index', 'receipt_time_ny', 'previous_timeline_grid_id',
    'wall_elapsed_us_from_previous_row', 'recording_boundary_before',
    'date_boundary_before', 'source_previous_grid_id', 'source_grid_step_ns',
    'source_generation_changed', 'source_epoch_changed',
    'source_continuous_from_previous_row', 'in_regular_hours',
    'analysis_selected', 'analysis_usable', 'analysis_run_id',
    'analysis_run_start', 'analysis_break_before_valid',
    'analysis_break_category', 'analysis_previous_valid_grid_id',
    'analysis_invalid_grid_rows_since_previous_valid',
    'analysis_elapsed_us_since_previous_valid',
]
BREAK_FIELDS = [
    'previous_grid_id', 'grid_id', 'previous_session_id', 'session_id',
    'previous_day', 'day', 'previous_receipt_time', 'receipt_time',
    'previous_episode_id', 'episode_id', 'category', 'elapsed_us',
    'invalid_grid_rows', 'epoch_changed', 'generation_changed',
    'gap_duration_unknown',
]
CATEGORIES = [
    'date_boundary', 'recording_boundary', 'invalid_sample_block',
    'epoch_or_reset_boundary', 'generation_change_between_valid_samples',
]
DAILY_FIELDS = [
    'day', 'full_rows', 'full_valid_rows', 'full_invalid_rows',
    'full_recordings', 'full_valid_recordings', 'full_runs',
    'analysis_rows', 'analysis_valid_rows', 'analysis_invalid_rows',
    'analysis_recordings', 'analysis_valid_recordings', 'analysis_runs',
] + [field for scope in ('full', 'analysis')
     for field in [scope+'_breaks', *[scope+'_'+category for category in CATEGORIES]]]
BOOL_EXTRAS = {
    'recording_boundary_before', 'date_boundary_before',
    'source_generation_changed', 'source_epoch_changed',
    'source_continuous_from_previous_row', 'in_regular_hours',
    'analysis_selected', 'analysis_usable', 'analysis_run_start',
    'analysis_break_before_valid',
}


def _minutes(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{2}:[0-9]{2}', value):
        raise DataError('Use a canonical HH:MM New York clock time')
    hour, minute = map(int, value.split(':'))
    if hour > 23 or minute > 59:
        raise DataError('Invalid New York clock time')
    return 60*hour+minute


def _counter(value):
    # Counters remain source strings, including values beyond float precision.
    if not isinstance(value, str) or not re.fullmatch(r'0|[1-9][0-9]{0,21}', value):
        raise DataError('Replay counters must remain exact canonical integer strings')
    return int(value)


def _dates(values):
    if values is None:
        return None
    if type(values) is not tuple or not 1 <= len(values) <= 1000:
        raise DataError('Selected dates must be a nonempty immutable tuple')
    try:
        if (any(type(x) is not str or date.fromisoformat(x).isoformat() != x for x in values)
                or len(set(values)) != len(values)):
            raise ValueError
    except (ValueError, TypeError):
        raise DataError('Selected dates must be distinct canonical YYYY-MM-DD dates') from None
    return set(values)


def _break(previous, current):
    """Compare usable endpoints; elapsed receipt time is never outage duration."""
    same_recording = previous['sid'] == current['sid']
    same_day = previous['day'] == current['day']
    invalid = (current['invalid_count']-previous['invalid_count']
               if same_recording and same_day else None)
    epoch = current['epoch'] != previous['epoch'] if same_recording else None
    generation = current['generation'] != previous['generation'] if same_recording else None
    if not same_day:
        category = 'date_boundary'
    elif not same_recording:
        category = 'recording_boundary'
    elif invalid:
        category = 'invalid_sample_block'
    elif epoch:
        category = 'epoch_or_reset_boundary'
    elif generation:
        category = 'generation_change_between_valid_samples'
    elif current['episode'] != previous['episode']:
        # An explicit conservative source boundary is not silently removed.
        category = 'epoch_or_reset_boundary'
    elif current['ns']-previous['ns'] != current['step_ns']:
        raise DataError('Usable endpoints skip an unexplained source grid interval')
    else:
        category = None
    return category, invalid, epoch, generation


def _break_record(previous, current, detail):
    category, invalid, epoch, generation = detail
    return dict(previous_grid_id=previous['grid_id'], grid_id=current['grid_id'],
        previous_session_id=previous['sid'], session_id=current['sid'],
        previous_day=previous['day'], day=current['day'],
        previous_receipt_time=previous['stamp'].isoformat(),
        receipt_time=current['stamp'].isoformat(),
        previous_episode_id=previous['episode'], episode_id=current['episode'],
        category=category, elapsed_us=str(current['us']-previous['us']),
        invalid_grid_rows=invalid, epoch_changed=epoch, generation_changed=generation,
        gap_duration_unknown=True)


def _break_table(rows):
    table = pd.DataFrame(rows, columns=BREAK_FIELDS)
    for field in BREAK_FIELDS:
        if field == 'invalid_grid_rows':
            table[field] = pd.array(table[field], dtype='Int64')
        elif field in {'epoch_changed', 'generation_changed', 'gap_duration_unknown'}:
            table[field] = pd.array(table[field], dtype='boolean')
        else:
            table[field] = table[field].astype('string')
    return table


def combine_timeline(frames, *, step_seconds=1, selected_dates=None,
                     start_time_ny='09:30', end_time_ny='16:00'):
    """Return all original rows/fields plus honest full and selected join tables.

    Original columns and their dtypes survive a stable wall-time ordering. Exact
    per-recording monotonic grids are validated BEFORE ordering or selection.
    ``in_regular_hours`` denotes the configured clock window, not an exchange
    calendar test. Invalid/off-hours rows are never filled, filtered or repaired.
    """
    if type(step_seconds) is not int or not 1 <= step_seconds <= 60:
        raise DataError('Choose a whole replay step from one through sixty seconds')
    start, end, days = _minutes(start_time_ny), _minutes(end_time_ny), _dates(selected_dates)
    if start >= end:
        raise DataError('Selected clock window must not cross midnight')
    fields = ['grid_id', 'session_id', 'day', 'episode_id', 'decision_ns',
              'decision_us', 'receipt_time', 'valid', 'quality', 'generation',
              'epoch', 'clock_qualified', 'raw_watermarks_match', 'timing_eligible']
    if (not isinstance(frames, pd.DataFrame) or not frames.columns.is_unique
            or not set(fields).issubset(frames) or len(frames) > 1_000_000):
        raise DataError('Require a bounded complete chronological replay table')
    if set(EXTRA_FIELDS).intersection(frames):
        raise DataError('Input already has combined-timeline fields')
    if frames['grid_id'].duplicated().any():
        raise DataError('Original grid identities must be unique')
    stamps = pd.to_datetime(frames['receipt_time'], format='ISO8601', utc=True, errors='coerce')
    if stamps.isna().any():
        raise DataError('Replay receipt times must remain valid UTC timestamps')
    local = stamps.dt.tz_convert('America/New_York')
    original = frames[fields].copy()
    original['receipt_time'] = stamps
    previous_source, seen_episodes, records = {}, {}, []
    step_ns = step_seconds*1_000_000_000
    for index, values in enumerate(original.itertuples(index=False, name=None)):
        value = dict(zip(fields, values))
        for name in ('grid_id', 'session_id', 'day'):
            if not isinstance(value[name], str) or not value[name]:
                raise DataError('Replay identifiers and dates must remain source strings')
        for name in ('valid', 'clock_qualified', 'raw_watermarks_match', 'timing_eligible'):
            if not isinstance(value[name], (bool, np.bool_)):
                raise DataError('Replay qualification flags must be explicit booleans')
        ns, us = _counter(value['decision_ns']), _counter(value['decision_us'])
        generation, epoch = _counter(value['generation']), _counter(value['epoch'])
        stamp = value['receipt_time']
        if stamp.value % 1000 or stamp.value//1000 != us:
            raise DataError('UTC receipt time disagrees with exact decision microseconds')
        if local.iloc[index].strftime('%Y-%m-%d') != value['day']:
            raise DataError('Replay day disagrees with its New York receipt date')
        valid = bool(value['valid'])
        if valid and (value['quality'] != 'two_sided_unverified'
                      or not all(value[k] for k in ('clock_qualified', 'raw_watermarks_match', 'timing_eligible'))):
            raise DataError('Valid replay rows contradict required book/clock/raw qualification')
        episode = value['episode_id']
        if valid and (not isinstance(episode, str) or not episode):
            raise DataError('Usable replay rows require an original episode identity')
        sid, day = value['session_id'], value['day']
        prior = previous_source.get(sid)
        if prior is not None and ns-prior['ns'] != step_ns:
            raise DataError('Original recording has a missing, reversed or nonuniform grid row')
        if prior is not None and us < prior['us']:
            raise DataError('Wall-time ordering would reverse original recording rows')
        continuous = bool(prior is not None and prior['valid'] and valid
                          and prior['day'] == day and prior['episode'] == episode
                          and prior['generation'] == generation and prior['epoch'] == epoch)
        if valid:
            owner = (sid, day, generation, epoch)
            if episode in seen_episodes and (seen_episodes[episode] != owner or not continuous):
                raise DataError('Original episode falsely bridges a source quality/context break')
            seen_episodes[episode] = owner
        minute = local.iloc[index].hour*60+local.iloc[index].minute
        in_window = start <= minute < end
        row = dict(index=index, grid_id=value['grid_id'], sid=sid, day=day,
                   episode=episode if valid else '', ns=ns, us=us, stamp=stamp,
                   generation=generation, epoch=epoch, valid=valid, step_ns=step_ns,
                   invalid_count=(prior['invalid_count'] if prior else 0)+int(not valid),
                   selected=bool(in_window and (days is None or day in days)),
                   in_window=bool(in_window), local=local.iloc[index].isoformat(),
                   source_previous_grid_id=prior['grid_id'] if prior else '',
                   source_grid_step_ns=str(ns-prior['ns']) if prior else '',
                   source_generation_changed=bool(prior and prior['generation'] != generation),
                   source_epoch_changed=bool(prior and prior['epoch'] != epoch),
                   source_continuous_from_previous_row=continuous)
        records.append(row); previous_source[sid] = row
    records.sort(key=lambda row: row['us'])  # Python stable sort preserves ties.
    extras, selected_breaks, full_breaks, full_starts = [], [], [], []
    previous_global = previous_valid = previous_selected = None
    full_runs = analysis_runs = 0
    for index, row in enumerate(records):
        extra = dict(timeline_index=str(index), receipt_time_ny=row['local'],
            previous_timeline_grid_id=previous_global['grid_id'] if previous_global else '',
            wall_elapsed_us_from_previous_row=str(row['us']-previous_global['us']) if previous_global else '',
            recording_boundary_before=bool(previous_global and previous_global['sid'] != row['sid']),
            date_boundary_before=bool(previous_global and previous_global['day'] != row['day']),
            **{key:row[key] for key in ('source_previous_grid_id', 'source_grid_step_ns',
              'source_generation_changed', 'source_epoch_changed', 'source_continuous_from_previous_row')},
            in_regular_hours=row['in_window'], analysis_selected=row['selected'],
            analysis_usable=bool(row['selected'] and row['valid']), analysis_run_id='',
            analysis_run_start=False, analysis_break_before_valid=False,
            analysis_break_category='unusable' if row['selected'] else 'outside_selection',
            analysis_previous_valid_grid_id='', analysis_invalid_grid_rows_since_previous_valid=None,
            analysis_elapsed_us_since_previous_valid='')
        full_start = False
        if row['valid']:
            detail = _break(previous_valid, row) if previous_valid else None
            full_start = previous_valid is None or detail[0] is not None
            full_runs += int(full_start)
            if detail and detail[0]:
                full_breaks.append(_break_record(previous_valid, row, detail))
            previous_valid = row
        if extra['analysis_usable']:
            detail = _break(previous_selected, row) if previous_selected else None
            is_break = detail is not None and detail[0] is not None
            is_start = previous_selected is None or is_break
            analysis_runs += int(is_start)
            extra.update(analysis_run_id='analysis-run-'+str(analysis_runs),
                analysis_run_start=bool(is_start), analysis_break_before_valid=bool(is_break),
                analysis_break_category=(detail[0] or 'none') if detail else 'first_usable_observation',
                analysis_previous_valid_grid_id=previous_selected['grid_id'] if previous_selected else '',
                analysis_invalid_grid_rows_since_previous_valid=detail[1] if detail else None,
                analysis_elapsed_us_since_previous_valid=str(row['us']-previous_selected['us']) if previous_selected else '')
            if is_break:
                selected_breaks.append(_break_record(previous_selected, row, detail))
            previous_selected = row
        extras.append(extra); full_starts.append(full_start); previous_global = row
    combined = frames.iloc[[r['index'] for r in records]].copy().reset_index(drop=True)
    for field in EXTRA_FIELDS:
        values = [row[field] for row in extras]
        combined[field] = pd.array(values, dtype=('boolean' if field in BOOL_EXTRAS
            else 'Int64' if field == 'analysis_invalid_grid_rows_since_previous_valid' else 'string'))
    selected_table, full_table = _break_table(selected_breaks), _break_table(full_breaks)
    daily = []
    for day, group in combined.groupby('day', sort=True):
        selected = group.loc[group.analysis_selected]
        usable = group.loc[group.analysis_usable]
        full_valid = group.loc[group.valid]
        starts = sum(full_starts[i] for i in group.index)
        row = dict(day=day, full_rows=len(group), full_valid_rows=len(full_valid),
            full_invalid_rows=len(group)-len(full_valid), full_recordings=group.session_id.nunique(),
            full_valid_recordings=full_valid.session_id.nunique(), full_runs=starts,
            analysis_rows=len(selected), analysis_valid_rows=len(usable),
            analysis_invalid_rows=len(selected)-len(usable),
            analysis_recordings=selected.session_id.nunique(),
            analysis_valid_recordings=usable.session_id.nunique(),
            analysis_runs=int(group.analysis_run_start.sum()))
        for scope, table in [('full', full_table), ('analysis', selected_table)]:
            counts = table.loc[table.day.eq(day), 'category'].value_counts()
            row[scope+'_breaks'] = int(counts.sum())
            for category in CATEGORIES:
                row[scope+'_'+category] = int(counts.get(category, 0))
        daily.append(row)
    selected = combined.loc[combined.analysis_selected]
    valid = combined.loc[combined.valid]
    usable = combined.loc[combined.analysis_usable]
    summary = dict(schema_version=1, kind='combined_sampled_orderbook_timeline',
        step_seconds=step_seconds, start_time_ny=start_time_ny, end_time_ny=end_time_ny,
        selected_dates=list(selected_dates) if selected_dates is not None else None,
        full_rows=len(combined), full_valid_rows=len(valid), full_invalid_rows=len(combined)-len(valid),
        full_recordings=combined.session_id.nunique(), full_dates=combined.day.nunique(),
        full_valid_recordings=valid.session_id.nunique(), full_valid_dates=valid.day.nunique(),
        full_runs=full_runs, full_breaks=len(full_table),
        analysis_rows=len(selected), analysis_valid_rows=len(usable),
        analysis_invalid_rows=len(selected)-len(usable), analysis_recordings=selected.session_id.nunique(),
        analysis_dates=selected.day.nunique(), analysis_valid_recordings=usable.session_id.nunique(),
        analysis_valid_dates=usable.day.nunique(), analysis_runs=analysis_runs,
        analysis_breaks=len(selected_table),
        full_break_categories={c:int(full_table.category.eq(c).sum()) for c in CATEGORIES},
        analysis_break_categories={c:int(selected_table.category.eq(c).sum()) for c in CATEGORIES},
        first_usable_is_a_break=False, missing_observations_interpolated=False,
        invalid_rows_removed=False, source_quality_rules_changed=False,
        count_basis='Joins between valid sampled observations; not raw callback gaps, network outages or missing seconds.',
        elapsed_time_basis='Local receipt time between endpoints; actual gap duration is unknown.',
        raw_callbacks_included=False)
    if len(combined) != len(frames) or full_runs != len(full_table)+bool(len(valid)) or analysis_runs != len(selected_table)+bool(len(usable)):
        raise DataError('Combined timeline counts do not reconcile')
    return dict(frames=combined, breaks=selected_table, full_breaks=full_table,
                daily_summary=pd.DataFrame(daily, columns=DAILY_FIELDS), summary=summary)
