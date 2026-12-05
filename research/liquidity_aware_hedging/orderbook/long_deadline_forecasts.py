"""Sealed, batched predictions of unchanged causal ten-second cost models.

This module neither fits models nor selects purchasing outcomes. Float64 arrays
are written in bounded batches and opened read-only; source points and release
availability are retained even when no forecast is available.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pandas as pd

from .python_data import DataError
from . import zero_price_purchasing as zero
from .cost_curve_models import _physical

VERSION = 'sealed-long-deadline-ten-second-forecasts-v1'
TRACKS = ('strict_history', 'discrete_snapshot')
ARMS = tuple(zero.FEATURE_ARMS)
KINDS = ('powerE', 'flexE')
IDENTITY = ('grid_id', 'session_id', 'decision_us')
EXTRA_IDENTITY = ('decision_ns', 'source', 'symbol', 'venue', 'contract_id',
                  'run_id', 'epoch', 'day', 'generation', 'episode_id')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _hash(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise DataError('Require a pinned SHA-256 identity')
    return value


def _clock(value):
    if not isinstance(value, str) or not re.fullmatch(r'0|[1-9][0-9]{0,21}', value):
        raise DataError('Current forecast identity requires original exact clock strings')
    return int(value)


def _identity(row):
    if any(name not in row for name in IDENTITY):
        raise DataError('Current forecast point lacks its source identity')
    _clock(row['decision_us'])
    if 'decision_ns' in row:
        _clock(row['decision_ns'])
    return {name: str(row[name]) for name in (*IDENTITY, *EXTRA_IDENTITY) if name in row}


def _releases(value):
    if isinstance(value, dict) and 'metadata' in value:
        values = [value]
    elif isinstance(value, dict):
        values = list(value.values())
    else:
        values = list(value)
    ordered = sorted(values, key=lambda f: (int(f['metadata']['release_decision_us']),
                                           f['metadata']['release_id']))
    names = [f['metadata']['release_id'] for f in ordered]
    if len(names) != len(set(names)):
        raise DataError('Frozen model release identifiers must be distinct')
    for fitted in ordered:
        if fitted['forecast_seconds'] != 10:
            raise DataError('Only the original ten-second forecast models are supported')
    return ordered


def release_gate(data, fitted_releases, row, *, track, quantity):
    """The original provider's current-only release and feature-history rules."""
    identity = _identity(row)
    decision = int(identity['decision_us'])
    candidates = [f for f in fitted_releases
                  if int(f['metadata']['release_decision_us']) <= decision
                  and int(f['metadata']['virtual_fit_finished_us']) < decision]
    gid = identity['grid_id']
    feature = data['_features'].loc[gid] if gid in data['_features'].index else None
    if isinstance(feature, pd.DataFrame):
        raise DataError('Prepared current feature identities are duplicated')
    if feature is None:
        return None, None, dict(available=False, model_available=bool(candidates),
            feature_available=False, reason='required_history_unavailable',
            evaluation_role='model_available_feature_fallback' if candidates else 'pre_model_warmup',
            release_id=candidates[-1]['metadata']['release_id'] if candidates else '')
    if int(feature.decision_us) != decision or str(feature.session_id) != identity['session_id']:
        raise DataError('Forecast identity disagrees with current source feature')
    history = int(feature.feature_start_us)
    eligible = [f for f in candidates if int(f['metadata']['availability_label_us']) < history
                and int(f['metadata']['virtual_fit_finished_us']) < history]
    if not eligible:
        return None, feature, dict(available=False, model_available=bool(candidates),
            feature_available=True, reason='model_not_available_before_entire_history',
            evaluation_role='model_available_feature_fallback' if candidates else 'pre_model_warmup',
            release_id=candidates[-1]['metadata']['release_id'] if candidates else '')
    fitted = eligible[-1]
    if float(fitted['quantity']) != float(quantity):
        raise DataError('Frozen release quantity disagrees with the requested target')
    meta = fitted['metadata']
    calibration = meta.get('slope_regime_calibration', {})
    slope = float(feature.ask_slope_quantity_bps_per_1000)
    regime = ('low' if slope <= calibration['low_cut'] else
              'high' if slope >= calibration['high_cut'] else 'middle') \
        if calibration.get('status') == 'qualified' else 'unclassified'
    result = dict(available=True, model_available=True, feature_available=True,
        evaluation_role='common_qualified_model',
        reason='qualified_current_features_and_released_common_models',
        feature_start_us=str(history), availability_label_us=meta['availability_label_us'],
        virtual_fit_finished_us=meta['virtual_fit_finished_us'],
        release_decision_us=meta['release_decision_us'], release_id=meta['release_id'],
        track=track, quantity=float(quantity),
        strict_history_eligible=bool(feature.get('strict_history_eligible', track == 'strict_history')),
        slope_regime=regime)
    return fitted, feature, result


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_forecast_cache(data_by_track_quantity, fitted_releases, current_rows, output, *,
                         protocol_sha256, source_identity=None, batch_size=256, progress=None):
    """Save one target's two-track predictions without holding all curves in RAM.

    ``current_rows`` must include every potential original decision point in the
    source-only shared cohort. No future quality/outcome filter is applied here.
    At most 512 origins and 107,520 origin/horizon/size nodes are predicted per
    batch, below the unchanged original one-million-node prediction guard.
    """
    _hash(protocol_sha256)
    if type(batch_size) is not int or not 1 <= batch_size <= 512:
        raise DataError('Bound forecast prediction batches at 512 current points')
    if not data_by_track_quantity:
        raise DataError('Require prepared source features')
    keys = list(data_by_track_quantity)
    quantities = {float(key[1]) for key in keys}
    if len(quantities) != 1 or any(k[0] not in TRACKS for k in keys):
        raise DataError('A frozen forecast cache holds one quantity and known tracks')
    quantity = quantities.pop()
    rows = current_rows.to_dict('records') if isinstance(current_rows, pd.DataFrame) else list(current_rows)
    points = {}
    for row in rows:
        identity = _identity(row)
        gid = identity['grid_id']
        if gid in points and points[gid] != identity:
            raise DataError('A potential source grid identity collides')
        points.setdefault(gid, identity)
    if not points:
        raise DataError('Require at least one potential source point')
    target = Path(output).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError('Forecast cache output must be new')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + target.name + '-', dir=target.parent))
    summaries = {}
    try:
        for key in sorted(keys):
            track = key[0]
            if progress is not None:
                progress(dict(phase='track_gate_started', track=track))
            data = data_by_track_quantity[key]
            if data['_features'].index.has_duplicates:
                raise DataError('Prepared current feature identities are duplicated')
            releases = _releases(fitted_releases.get(key, []))
            groups = defaultdict(list)
            records = []
            available = 0
            for identity in points.values():
                fitted, feature, response = release_gate(data, releases, identity,
                                                         track=track, quantity=quantity)
                record = dict(identity=identity, response=response, surface_index=-1)
                if fitted is not None:
                    record['surface_index'] = available
                    groups[response['release_id']].append((available, identity['grid_id']))
                    available += 1
                records.append(record)
            folder = temporary / track
            folder.mkdir()
            u = np.asarray(releases[0]['u'] if releases else np.linspace(0, 1, 21), float)
            if u.shape != (21,) or u[0] != 0 or u[-1] != 1 or np.any(np.diff(u) <= 0):
                raise DataError('Original twenty-interval forecast quantity grid changed')
            for fitted in releases:
                if not np.array_equal(np.asarray(fitted['u']), u):
                    raise DataError('Frozen releases disagree on the forecast quantity grid')
            np.save(folder / 'u.npy', u, allow_pickle=False)
            shape = (available, len(ARMS), len(KINDS), 10, len(u))
            surfaces = np.lib.format.open_memmap(folder / 'surfaces.npy', mode='w+',
                                                 dtype=np.float64, shape=shape)
            fitted_by_id = {f['metadata']['release_id']: f for f in releases}
            batches = 0
            for release_id, indices in groups.items():
                fitted = fitted_by_id[release_id]
                for first in range(0, len(indices), batch_size):
                    batch = indices[first:first + batch_size]
                    features = data['_features'].loc[[gid for _, gid in batch]].reset_index(drop=True)
                    prediction = zero.predict_zero_cost_surfaces(fitted, features)
                    if not np.array_equal(prediction['u'], u):
                        raise DataError('Frozen prediction changed its quantity grid')
                    destination = np.asarray([i for i, _ in batch], dtype=np.int64)
                    for a, arm in enumerate(ARMS):
                        for k, kind in enumerate(KINDS):
                            values = np.asarray(prediction['arms'][arm][kind], float)
                            if values.shape != (len(batch), 10, 21) or not np.isfinite(values).all():
                                raise DataError('Frozen cost predictions lost bounded finite shape')
                            _physical(values.reshape(-1, 21), u, np.zeros(len(batch) * 10))
                            surfaces[destination, a, k] = values
                    batches += 1
                    if progress is not None:
                        progress(dict(phase='batch_written', track=track, release_id=release_id,
                                      prediction_batches=batches, release_points_written=first+len(batch),
                                      release_points=len(indices), available_points=available))
            surfaces.flush()
            del surfaces
            with gzip.open(folder / 'points.jsonl.gz', 'wt', encoding='utf-8') as stream:
                for record in records:
                    stream.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
            summaries[track] = dict(points=len(records), available_points=available,
                unavailable_points=len(records) - available, prediction_batches=batches,
                release_available_counts={key: len(values) for key, values in groups.items()},
                array_shape=list(shape), array_dtype='float64')
            if progress is not None:
                progress(dict(phase='track_complete', track=track, **summaries[track]))
        _json(temporary / 'source_identity.json', source_identity or {})
        artifacts = {p.relative_to(temporary).as_posix(): dict(bytes=p.stat().st_size, sha256=sha256(p))
                     for p in sorted(temporary.rglob('*')) if p.is_file()}
        manifest = dict(status='complete_frozen_batched_ten_second_forecasts', version=VERSION,
            protocol_sha256=protocol_sha256, quantity=quantity, batch_size=batch_size,
            potential_source_points=len(points), forecast_seconds=10, arms=list(ARMS), kinds=list(KINDS),
            tracks=summaries, artifacts=artifacts, new_fits=0, policy_outcomes=0,
            horizon_extrapolation=False, original_availability_rules=True,
            original_point_identities=True, read_only_float64_arrays=True)
        _json(temporary / 'manifest.json', manifest)
        for p in temporary.rglob('*'):
            if p.is_file():
                p.chmod(0o600)
        temporary.rename(target)
        return dict(manifest=manifest, manifest_sha256=sha256(target / 'manifest.json'), output=str(target))
    except BaseException:
        if temporary.exists() and temporary.parent == target.parent and temporary.name.startswith('.' + target.name + '-'):
            shutil.rmtree(temporary)
        raise


class FrozenForecastCache:
    """Current-row callback backed by verified read-only forecast arrays."""
    def __init__(self, folder, *, expected_manifest_sha256=None, protocol_sha256=None):
        self.folder = Path(folder).resolve()
        if expected_manifest_sha256 is not None and sha256(self.folder / 'manifest.json') != _hash(expected_manifest_sha256):
            raise DataError('Frozen forecast cache manifest changed')
        self.manifest = json.loads((self.folder / 'manifest.json').read_text())
        m = self.manifest
        if m.get('version') != VERSION or m.get('status') != 'complete_frozen_batched_ten_second_forecasts':
            raise DataError('Unsealed or unsupported frozen forecast cache')
        if protocol_sha256 is not None and m.get('protocol_sha256') != _hash(protocol_sha256):
            raise DataError('Frozen forecast cache protocol differs')
        if m.get('new_fits') != 0 or m.get('policy_outcomes') != 0 or m.get('forecast_seconds') != 10:
            raise DataError('Frozen cache scope differs from reused ten-second models')
        for relative, item in m['artifacts'].items():
            path = self.folder / relative
            if path.is_symlink() or not path.resolve().is_relative_to(self.folder) or path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
                raise DataError('Frozen forecast artifact changed')
        self.quantity = float(m['quantity'])
        self.points = {}
        self.arrays = {}
        self.u = {}
        for track, summary in m['tracks'].items():
            if track not in TRACKS:
                raise DataError('Unknown forecast cache track')
            with gzip.open(self.folder / track / 'points.jsonl.gz', 'rt', encoding='utf-8') as stream:
                points = [json.loads(line) for line in stream]
            lookup = {p['identity']['grid_id']: p for p in points}
            if len(lookup) != len(points) or len(points) != summary['points']:
                raise DataError('Frozen forecast point identities changed')
            array = np.load(self.folder / track / 'surfaces.npy', mmap_mode='r', allow_pickle=False)
            u = np.load(self.folder / track / 'u.npy', mmap_mode='r', allow_pickle=False)
            if list(array.shape) != summary['array_shape'] or array.dtype != np.dtype('float64') or u.shape != (21,):
                raise DataError('Frozen forecast array schema changed')
            if array.flags.writeable or u.flags.writeable:
                raise DataError('Forecast arrays must be read-only')
            self.points[track] = lookup
            self.arrays[track] = array
            self.u[track] = u

    def _record(self, row, *, track, quantity):
        if track not in self.points or float(quantity) != self.quantity:
            return None
        identity = _identity(row)
        record = self.points[track].get(identity['grid_id'])
        if record is None:
            raise DataError('Current source point is outside the sealed potential-point universe')
        if any(name not in identity or identity[name] != value
               for name, value in record['identity'].items()):
            raise DataError('Current source identity differs from the sealed forecast point')
        return record

    def gate(self, row, *, track, quantity):
        """Copy current gate metadata without indexing or materializing curves."""
        record = self._record(row, track=track, quantity=quantity)
        if record is None:
            return dict(available=False, model_available=False, feature_available=False,
                        reason='track_quantity_unavailable', evaluation_role='pre_model_warmup')
        return record['response'].copy()

    def __call__(self, row, *, track, quantity):
        record = self._record(row, track=track, quantity=quantity)
        if record is None:
            return self.gate(row, track=track, quantity=quantity)
        result = record['response'].copy()
        if result['available']:
            i = record['surface_index']
            if not 0 <= i < len(self.arrays[track]):
                raise DataError('Frozen surface index changed')
            result['u'] = self.u[track]
            result['arms'] = {arm: {kind: self.arrays[track][i, a, k]
                                    for k, kind in enumerate(KINDS)} for a, arm in enumerate(ARMS)}
        return result


def forecast_provider(caches):
    """Dispatch quantity-specific sealed caches using the original callback API."""
    values = list(caches.values()) if isinstance(caches, dict) else list(caches)
    lookup = {cache.quantity: cache for cache in values}
    if len(lookup) != len(values):
        raise DataError('Frozen forecast quantities are duplicated')
    def provider(row, *, track, quantity):
        cache = lookup.get(float(quantity))
        if cache is None:
            return dict(available=False, model_available=False, feature_available=False,
                        reason='track_quantity_unavailable', evaluation_role='pre_model_warmup')
        return cache(row, track=track, quantity=quantity)
    return provider
