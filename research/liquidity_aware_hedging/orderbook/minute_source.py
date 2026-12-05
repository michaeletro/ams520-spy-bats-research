"""Timing-only canonical capture routing for offline minute-deadline studies.

This helper neither fits models nor executes purchasing policies.  It retains
the original sampled rows, including invalid states, and never fills a gap.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json

import numpy as np
import pandas as pd

from .python_data import DataError
from .daily_gap_purchasing import _capacity as _original_start_capacity
from .slope_strategy import StrategyError

VERSION = "minute-canonical-source-v1"
NS = 1_000_000_000
_CONTEXT = ("day", "source", "symbol", "venue", "contract_id", "run_id", "epoch")
_FLAGS = ("clock_qualified", "raw_watermarks_match", "timing_eligible")
_POINT_FLAGS = ("valid", "static_usable", "snapshot_rth_eligible") + _FLAGS
_INSTRUMENT = {"source": "ibkr_tws", "symbol": "SPY", "venue": "BATS", "contract_id": "756733"}


def _text(value):
    return "" if value is None or value is pd.NA else str(value)


def _bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value == "True":
        return True
    if value == "False":
        return False
    raise DataError("Source qualification flags must be explicit booleans")


def minute_clock_key(row):
    return tuple(_text(row.get(k)) for k in _CONTEXT)


def minute_point_qualified(row):
    """The unchanged sampled-state gate; this does not establish a fill edge."""
    try:
        return (all(_bool(row.get(k)) for k in _POINT_FLAGS)
            and _text(row.get("quality")) == "two_sided_unverified"
            and all(_text(row.get(k)) == value for k, value in _INSTRUMENT.items()))
    except (DataError, TypeError):
        return False


def minute_current_depth(row):
    """Exact feed-reported ask units, with no extrapolation beyond saved depth."""
    try:
        ladder = json.loads(row["ask_ladder_json"])
        if not isinstance(ladder, list) or not ladder:
            raise DataError("A qualified current ladder is required")
        depth = Fraction(0)
        for item in ladder:
            if not isinstance(item, list) or len(item) != 2:
                raise DataError("Current ladder entries must retain price and size")
            price, size = (Decimal(_text(x)) for x in item)
            if not price.is_finite() or not size.is_finite() or price <= 0 or size < 0:
                raise DataError("Current ladder values are not finite and nonnegative")
            depth += Fraction(size)
        return depth
    except (KeyError, ValueError, InvalidOperation, TypeError) as exc:
        raise DataError("Malformed current source ladder") from exc


def _integer(value, name, *, optional=False):
    value = _text(value)
    if not value and optional:
        return None
    try:
        answer = int(value)
    except (ValueError, TypeError) as exc:
        raise DataError("An exact original integer clock is required: " + name) from exc
    if str(answer) != value:
        raise DataError("Clock metadata must retain exact integer text: " + name)
    return answer


def _capture_descriptor(metadata, rows):
    observed_us = [int(row["decision_us"]) for row in rows]
    native_ns = [int(row["decision_ns"]) for row in rows]
    start = _integer(metadata.get("started_ms"), "started_ms", optional=True)
    end = _integer(metadata.get("ended_ms"), "ended_ms", optional=True)
    start = start * 1000 if start is not None else (min(observed_us) if rows else None)
    end = end * 1000 if end is not None else (max(observed_us) if rows else start)
    if start is None or end is None or end < start:
        raise DataError("A capture needs a nondecreasing original lifecycle interval")
    day = _text(rows[0]["day"] if rows else metadata.get("recording_date"))
    descriptor = {key: _text(metadata.get(key)) for key in
        ("session_id", "source", "symbol", "venue", "contract_id", "run_id")}
    descriptor.update(day=day, epoch=_text(rows[0]["epoch"]) if rows else "",
        recorded_start_us=str(start), recorded_end_us=str(end),
        lock_start_us=str(min([start] + observed_us)),
        lock_end_us=str(max([end] + observed_us)),
        first_observed_us=str(min(observed_us)) if rows else "",
        last_observed_us=str(max(observed_us)) if rows else "",
        first_native_ns=str(min(native_ns)) if rows else "",
        last_native_ns=str(max(native_ns)) if rows else "",
        recorded_first_native_ns=_text(metadata.get("first_monotonic_ns")),
        recorded_last_native_ns=_text(metadata.get("last_monotonic_ns")),
        original_rows=len(rows), epoch_values=sorted({_text(r["epoch"]) for r in rows}))
    for flag in _FLAGS:
        descriptor[flag] = _bool(metadata.get(flag))
    descriptor["whole_clock_raw_qualified"] = (all(descriptor[k] for k in _FLAGS)
        and all(_bool(row[k]) for row in rows for k in _FLAGS)
        and len(descriptor["epoch_values"]) <= 1)
    for row in rows:
        if any(_text(row.get(key)) != descriptor[key] for key in _INSTRUMENT | {"session_id": "", "run_id": ""}):
            raise DataError("Capture metadata and original source identity disagree")
    return descriptor


def build_minute_source_cohort(daily_frames, *, sessions, quantity=250,
        max_programs_per_day=200, anchor_deadline_seconds=1800):
    """Return one causal timing-only route and one shared max-deadline cohort.

    A capture locks the route at its catalogued start until its recorded end.
    Every overlapping alternative capture is excluded in full without looking
    at its book, quality, capacity, model availability or future completion.
    Starts use only the current qualified ladder and a fixed max-deadline
    reservation.  Shorter deadlines and both operational modes use these same
    starts.  No endpoint or future fill is required for inclusion.
    """
    for value, name in ((max_programs_per_day, "max_programs_per_day"),
            (anchor_deadline_seconds, "anchor_deadline_seconds")):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise DataError(name + " must be a positive integer")
    try:
        q = Fraction(Decimal(str(quantity)))
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise DataError("The current-only capacity target must be finite") from exc
    if q <= 0:
        raise DataError("The current-only capacity target must be positive")
    required = set(_CONTEXT) | set(_POINT_FLAGS) | {"session_id", "grid_id", "decision_ns", "decision_us", "quality", "ask_ladder_json"}
    if not required.issubset(daily_frames.columns) or not daily_frames.grid_id.is_unique:
        raise DataError("Original rows need unique identities, clocks and qualification fields")
    if sessions.session_id.astype(str).duplicated().any():
        raise DataError("Capture catalog identifiers must be unique")
    grouped = {_text(sid): one.to_dict("records") for sid, one in daily_frames.groupby("session_id", sort=False)}
    catalog = {_text(row["session_id"]): row for row in sessions.to_dict("records")}
    if not set(grouped).issubset(catalog):
        raise DataError("Every original row needs its lifecycle capture catalog entry")
    captures = []
    for sid, metadata in catalog.items():
        rows = grouped.get(sid, [])
        descriptor = _capture_descriptor(metadata, rows)
        captures.append((descriptor, rows))
    daily = {}; route_events = []; capture_route = []
    for day in sorted({d["day"] for d, _ in captures}):
        kept = []; locked_end = -1; locked_sid = ""
        ordered = sorted(((d, rows) for d, rows in captures if d["day"] == day),
            key=lambda pair: (int(pair[0]["lock_start_us"]), pair[0]["session_id"]))
        for descriptor, rows in ordered:
            keep = int(descriptor["lock_start_us"]) > locked_end
            descriptor.update(route_kept=keep,
                overlap_with_locked_session_id="" if keep else locked_sid,
                routing_reason="earliest_started_capture_locked_until_recorded_end" if keep
                    else "whole_overlapping_capture_excluded_without_quality_selection")
            capture_route.append(descriptor)
            route_events.append({key: descriptor[key] for key in ("day", "session_id", "route_kept",
                "routing_reason", "overlap_with_locked_session_id", "original_rows", "lock_start_us", "lock_end_us")})
            if keep:
                # Rows stay in their original capture order, including invalid states.
                kept.extend(rows); locked_end = int(descriptor["lock_end_us"]); locked_sid = descriptor["session_id"]
        daily[day] = kept
    encoded = json.dumps(capture_route, sort_keys=True, separators=(",", ":")).encode()
    route_id = hashlib.sha256(encoded).hexdigest()
    programs = []; candidates = []
    for day, rows in daily.items():
        next_wall = -1; next_native = {}; count = 0
        for index, row in enumerate(rows):
            if not minute_point_qualified(row):
                continue
            try:
                # The original parser enforces ten ordered, distinct levels;
                # a large but malformed or shortened ladder cannot start.
                if not _original_start_capacity(row, quantity):
                    continue
            except (DataError, StrategyError):
                continue
            wall = _integer(row["decision_us"], "decision_us")
            native = _integer(row["decision_ns"], "decision_ns")
            key = minute_clock_key(row)
            reason = ("reserved_max_deadline_interval" if wall < next_wall or native < next_native.get(key, -1)
                else "daily_start_cap" if count >= max_programs_per_day else "current_only_capacity_fixed_timing")
            selected = reason == "current_only_capacity_fixed_timing"
            metadata = dict(day=day, start_grid_id=_text(row["grid_id"]), source_session_id=_text(row["session_id"]),
                run_id=_text(row["run_id"]), epoch=_text(row["epoch"]), start_us=str(wall), start_ns=str(native),
                canonical_start_index=index, anchor_deadline_seconds=anchor_deadline_seconds,
                selected=selected, selection_reason=reason, route_id=route_id)
            candidates.append(metadata.copy())
            if not selected:
                continue
            next_wall = wall + (anchor_deadline_seconds + 1) * 1_000_000
            next_native[key] = native + (anchor_deadline_seconds + 1) * NS
            end_native = native + anchor_deadline_seconds * NS
            window = []
            for following in rows[index:]:
                if minute_clock_key(following) != key:
                    window.append(following)  # Explicit foreign-clock halt sentinel.
                    break
                if int(following["decision_ns"]) > end_native:
                    break
                window.append(following)
            metadata.update(program_id=f"{day}:minute-anchor-{count}",
                canonical_end_index=index + len(window) - 1,
                component_history_start_us=str(wall - 10_000_000),
                component_end_us=str(max(wall + anchor_deadline_seconds * 1_000_000,
                    *(int(r["decision_us"]) for r in window))))
            programs.append({"metadata": metadata, "rows": window,
                "capture_route": [d.copy() for d in capture_route if d["day"] == day and d["route_kept"]]})
            count += 1
    parameters = dict(version=VERSION, quantity_current_only=str(quantity),
        max_programs_per_day=max_programs_per_day, anchor_deadline_seconds=anchor_deadline_seconds,
        reservation_spacing_seconds=anchor_deadline_seconds + 1,
        routing="earliest_catalog_capture_lifecycle_lock_entire_overlap_excluded",
        inclusion="current_qualified_full_ladder_only_no_future_endpoints_or_policy_results",
        capture_route_id=route_id, catalog_sessions=len(catalog), original_rows=len(daily_frames),
        canonical_rows=sum(map(len, daily.values())), excluded_overlap_captures=sum(not d["route_kept"] for d in capture_route),
        excluded_overlap_rows=sum(d["original_rows"] for d in capture_route if not d["route_kept"]),
        selected_programs=len(programs), selected_counts_by_day=dict(Counter(p["metadata"]["day"] for p in programs)),
        quality_rules_changed=False, missing_observations_imputed=False, original_rows_modified=False,
        model_or_policy_outcomes_used_for_selection=False,
        limitation="One recording-lock/start phase and one max-deadline-spaced cohort; not the old 682-start cohort or an exhaustive overlapping schedule.")
    return dict(programs=programs, candidates=candidates, route_events=route_events,
        capture_route=capture_route, parameters=parameters)
