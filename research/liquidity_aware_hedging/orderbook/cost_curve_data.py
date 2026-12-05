"""Strict current-book data for a displayed-cost approximation study.

This module never estimates causal market impact, future prices or live fills.
Whole recording grids are validated before any selection. Original invalid rows
remain in the audit, while only qualified static snapshots supply cost targets.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
import math

import numpy as np
import pandas as pd

from .combined_timeline import EXTRA_FIELDS, combine_timeline
from .python_data import DataError

VERSION = 'displayed-cost-surface-data-v1'
DEFAULT_FRACTIONS = (0., .001, .0025, .005, .01, .025, .05, .075, .1,
                     .15, .2, .3, .4, .5, .65, .8, 1.)
FEATURE_NAMES = ['spread_bps', 'log_ask_depth', 'log_bid_depth',
    'depth_imbalance', 'ask_linear_slope_bps', 'bid_linear_slope_bps',
    'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000',
    'ask_hhi', 'bid_hhi', 'ask_top_fraction', 'ask_quadratic_curvature_bps']
MAX_TARGET_CELLS = 4_000_000


def _fraction_grid(values):
    try:
        original = np.asarray(values, dtype=object)
        if original.ndim != 1 or any(isinstance(v, (bool, np.bool_)) for v in original):
            raise ValueError
        x = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise DataError('Choose a finite strictly increasing quantity-fraction grid') from None
    if (not 3 <= len(x) <= 65 or not np.isfinite(x).all()
            or x[0] != 0 or x[-1] != 1 or np.any(np.diff(x) <= 0)):
        raise DataError('Quantity fractions must increase from exactly zero to exactly one')
    return x


def _number(value):
    if isinstance(value, (bool, np.bool_)):
        raise DataError('Boolean is not a source metric')
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise DataError('Source metrics must be finite numeric values') from None
    if not math.isfinite(value):
        raise DataError('Source metrics must be finite numeric values')
    return value


def _ladder(value, levels, *, bid=False):
    """Retain original decimal strings; numeric arrays are diagnostics only."""
    try:
        rows = json.loads(value)
        if not isinstance(rows, list) or len(rows) != levels:
            raise ValueError
        prices, quantities = [], []
        previous = None
        with localcontext() as arithmetic:
            arithmetic.prec = 384
            total = Decimal(0)
            for row in rows:
                if (not isinstance(row, list) or len(row) != 2
                        or any(type(v) is not str or not v for v in row)):
                    raise ValueError
                price, quantity = Decimal(row[0]), Decimal(row[1])
                if (not price.is_finite() or not quantity.is_finite()
                        or not 0 < price < Decimal('1e12')
                        or not 0 < quantity < Decimal('1e30')):
                    raise ValueError
                if previous is not None and ((price >= previous) if bid else (price <= previous)):
                    raise ValueError
                previous = price
                combined = total+quantity
                if combined-total != quantity:
                    raise ValueError
                total = combined
                prices.append(float(price)); quantities.append(float(quantity))
    except (TypeError, ValueError, InvalidOperation, ArithmeticError):
        raise DataError('Selected ladders require complete ordered positive exact-decimal rows') from None
    p, q = np.asarray(prices), np.asarray(quantities)
    depth = float(total)
    if not np.isfinite(p).all() or not np.isfinite(q).all() or not math.isfinite(depth):
        raise DataError('Selected ladder exceeds supported numeric precision')
    if np.any(q < 1e-12) or depth <= 0:
        raise DataError('Selected size is below supported analytical precision')
    return p, q, depth


def _close(actual, expected, what):
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise DataError('Stored '+what+' contradicts its selected observed ladder')


def _curvature(distance, mass):
    x = np.cumsum(mass)
    centered = x-float(np.mean(x))
    scale = float(np.max(distance))
    design = np.column_stack((np.ones(len(x)), centered, centered*centered))
    coefficients, _, rank, singular = np.linalg.lstsq(design, distance/scale, rcond=None)
    if rank != 3 or singular[-1] <= 0 or singular[0]/singular[-1] > 1e10:
        raise DataError('Selected ASK curve has unsupported quadratic numerical precision')
    value = 2*float(coefficients[2])*scale
    if not math.isfinite(value):
        raise DataError('Selected ASK curvature is not finite')
    return value


def build_cost_dataset(frames, fractions=DEFAULT_FRACTIONS, selected_dates=None,
                       start_time_ny='09:30', end_time_ny='16:00', expected_levels=10):
    """Validate full input grids, then derive static size-cost targets.

    F(x) is total price concession divided by midpoint times selected ASK depth,
    times 10,000. It is NOT average cost, price impact or an executable quote.
    Original ladder JSON and source identities remain unchanged in ``states``.
    """
    x = _fraction_grid(fractions)
    if type(expected_levels) is not int or not 3 <= expected_levels <= 50:
        raise DataError('Choose three through fifty fixed distinct selected prices')
    if not isinstance(frames, pd.DataFrame):
        raise DataError('Require a complete chronological input table')
    # Recompute selection from original evidence, not previously supplied export
    # masks. This preserves strict grid, episode, book and receipt-clock checks.
    original = frames.drop(columns=[c for c in EXTRA_FIELDS if c in frames]).copy()
    transformed = combine_timeline(original, selected_dates=selected_dates,
        start_time_ny=start_time_ny, end_time_ny=end_time_ny)
    full = transformed['frames']
    required = {'source', 'symbol', 'venue', 'contract_id',
        'ask_ladder_json', 'bid_ladder_json', 'levels', 'midpoint',
        'ask_depth', 'bid_depth', 'spread_bps', 'depth_imbalance', 'ask_hhi', 'bid_hhi',
        'ask_linear_slope_bps', 'bid_linear_slope_bps',
        'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000'}
    if not required.issubset(full):
        raise DataError('Static cost input lacks ladder and compressed-geometry fields')
    for field,value in {'source':'ibkr_tws','symbol':'SPY','venue':'BATS','contract_id':'756733'}.items():
        if not full[field].astype(str).eq(value).all():
            raise DataError('This cost study requires the preserved direct SPY/BATS source scope')
    states = full.loc[full.analysis_usable].copy().reset_index(drop=True)
    if len(states)*len(x) > MAX_TARGET_CELLS:
        raise DataError('Static cost target matrix exceeds its bounded size')
    n, width = len(states), expected_levels
    distances, masses = np.empty((n,width)), np.empty((n,width))
    depth, halfspread, curvature, tops = (np.empty(n) for _ in range(4))
    numeric_fields = [c for c in FEATURE_NAMES if c not in
                      ('log_ask_depth','log_bid_depth','ask_top_fraction','ask_quadratic_curvature_bps')]
    for field in set(numeric_fields+['midpoint','ask_depth','bid_depth']):
        states[field] = states[field].map(_number)
    for i, row in enumerate(states.to_dict('records')):
        if _number(row['levels']) != expected_levels:
            raise DataError('Every selected snapshot must retain the same fixed number of prices')
        asks, aq, ad = _ladder(row['ask_ladder_json'],width)
        bids, bq, bd = _ladder(row['bid_ladder_json'],width,bid=True)
        midpoint = _number(row['midpoint'])
        if midpoint <= 0 or bids[0] >= asks[0]:
            raise DataError('Static cost snapshot is not a positive strictly two-sided book')
        _close(midpoint,(asks[0]+bids[0])/2,'midpoint')
        _close(_number(row['ask_depth']),ad,'ASK depth')
        _close(_number(row['bid_depth']),bd,'BID depth')
        d, m = (asks-midpoint)/midpoint*10000, aq/ad
        if np.any(d <= 0) or np.any(np.diff(d) <= 0) or not np.isclose(m.sum(),1.,rtol=1e-10,atol=1e-12):
            raise DataError('ASK distances or selected mass are inconsistent')
        h = float(d[0])
        _close(_number(row['spread_bps'])/2,h,'half-spread')
        _close(_number(row['depth_imbalance']),(bd-ad)/(bd+ad),'depth imbalance')
        _close(_number(row['ask_hhi']),float(np.sum(m*m)),'ASK concentration')
        _close(_number(row['bid_hhi']),float(np.sum((bq/bd)**2)),'BID concentration')
        distances[i],masses[i],depth[i],halfspread[i] = d,m,ad,h
        tops[i],curvature[i] = float(m[0]),_curvature(d,m)
    states['log_ask_depth'] = np.log(states.ask_depth.to_numpy(dtype=float))
    states['log_bid_depth'] = np.log(states.bid_depth.to_numpy(dtype=float))
    states['ask_top_fraction'],states['ask_quadratic_curvature_bps'] = tops,curvature
    states['cost_state_index'] = np.arange(n,dtype=np.int64)
    if not np.isfinite(states[FEATURE_NAMES].to_numpy(dtype=float)).all():
        raise DataError('Static compressed book features contain unavailable values')
    total = _fraction_costs(distances,masses,np.broadcast_to(x,(n,len(x))))
    excess = np.diff(total,axis=1)/np.diff(x)[None,:]-halfspread[:,None]
    if (np.any(excess < -1e-7) or np.any(np.diff(excess,axis=1) < -1e-7)):
        raise DataError('Observed total costs contradict convex selected-book walking')
    # Negative values within roundoff are exact-zero mathematical concessions;
    # this is not a source-book repair or a promotion of an invalid observation.
    excess = np.maximum(excess,0.)
    selected = full.loc[full.analysis_selected]
    audit = dict(version=VERSION,full_rows=len(full),selected_rows=len(selected),
        eligible_states=n,invalid_selected_rows=int((~selected.valid).sum()),
        unselected_rows=len(full)-len(selected),
        selected_quality_counts={str(k):int(v) for k,v in selected.quality.value_counts().items()},
        selected_dates=list(selected_dates) if selected_dates is not None else None,
        eligible_dates=sorted(states.day.unique().tolist()),levels=expected_levels,
        fractions=x.tolist(),static_only=True,temporal_continuity_qualified=False,
        quality_rules_changed=False,original_input_rows_removed=False,
        source_scope='ibkr_tws_SPY_BATS_conId756733',
        quantity_unit='feed_reported_not_certified_shares',
        monetary_unit='midpoint_times_reported_quantity_research_notional_not_certified_USD',
        target_definition='F(x)=sum_taken_size_fraction_times_ASK_distance_bps; average concession=F(x)/x',
        feature_scope='Current compressed book geometry only; no full target curve, future prices or future costs.',
        max_numeric_zero_roundoff_bps=1e-7)
    return dict(states=states,x=x,total_cost_bps_depth=total,
        marginal_excess_bps=excess,halfspread=halfspread,distances=distances,masses=masses,
        depth=depth,audit=audit,feature_names=list(FEATURE_NAMES))


def _fraction_costs(distances,masses,fractions):
    output = np.zeros(fractions.shape,dtype=float)
    before = np.zeros(len(distances))
    for level in range(distances.shape[1]):
        taken = np.minimum(np.maximum(fractions-before[:,None],0.),masses[:,level,None])
        output += taken*distances[:,level,None]
        before += masses[:,level]
    return output


def exact_costs_at_quantities(dataset, indices, quantities):
    """Return F for fixed reported quantities; beyond visible depth is NaN."""
    raw_indices = np.asarray(indices,dtype=object)
    if (raw_indices.ndim != 1 or any(isinstance(v,(bool,np.bool_))
            or not isinstance(v,(int,np.integer)) for v in raw_indices)):
        raise DataError('Choose exact integer cost-state indices')
    ids = np.asarray(indices,dtype=np.int64)
    if np.any(ids<0) or np.any(ids>=len(dataset['states'])):
        raise DataError('Cost-state index is outside the selected dataset')
    try:
        raw = np.asarray(quantities,dtype=object)
        if any(isinstance(v,(bool,np.bool_)) for v in raw.flat):raise ValueError
        q = np.asarray(quantities,dtype=float)
    except (TypeError,ValueError,OverflowError):
        raise DataError('Reported quantities must be finite nonnegative numbers') from None
    if q.ndim==1:q=np.broadcast_to(q,(len(ids),len(q)))
    if q.ndim!=2 or q.shape[0]!=len(ids) or not np.isfinite(q).all() or np.any(q<0):
        raise DataError('Reported quantity matrix must align with selected states')
    if q.size>MAX_TARGET_CELLS:
        raise DataError('Requested static cost matrix exceeds its bound')
    depth=dataset['depth'][ids]
    fraction=q/depth[:,None]
    answer=_fraction_costs(dataset['distances'][ids],dataset['masses'][ids],fraction)
    answer[q>depth[:,None]]=np.nan
    return answer


def split_dates(states):
    """Whole-date chronological development partitions, never quantity-row splits."""
    if not isinstance(states,pd.DataFrame) or 'day' not in states:
        raise DataError('Cost states require exact observation dates')
    days=sorted(states.day.astype(str).unique().tolist())
    if len(days)<3:
        raise DataError('Cost comparison needs at least three observed dates')
    try:
        if any(date.fromisoformat(d).isoformat()!=d for d in days):raise ValueError
    except ValueError:raise DataError('Cost states need canonical New York dates') from None
    train=max(1,len(days)//2); validation=max(1,(len(days)-train)//2)
    return dict(train=tuple(days[:train]),validation=tuple(days[train:train+validation]),
                test=tuple(days[train+validation:]))


def calibrate_slope_regimes(states, train_dates):
    """Freeze ASK slope terciles using all training feature rows, never targets."""
    if not isinstance(train_dates,(tuple,list)) or not train_dates:
        raise DataError('Pass the nonempty training date partition')
    selected=states.loc[states.day.isin(train_dates),'ask_slope_quantity_bps_per_1000'].map(_number)
    if len(selected)<3 or not set(train_dates).issubset(set(states.day)):
        raise DataError('Training slope calibration lacks its declared feature dates')
    low,high=np.quantile(selected.to_numpy(dtype=float),[1/3,2/3],method='linear')
    if not math.isfinite(low) or not low<high:
        raise DataError('Training ASK slopes cannot define three distinct descriptive regimes')
    return dict(status='training_features_calibrated',variable='ask_slope_quantity_bps_per_1000',
        train_dates=list(train_dates),train_states=len(selected),low_cut=float(low),high_cut=float(high),
        method='equal_training_clock_feature_rows_empirical_linear_terciles',
        latent_regimes_established=False)


def apply_slope_regimes(states, calibration):
    if calibration.get('status')!='training_features_calibrated':
        raise DataError('Use a completed training-only slope calibration')
    values=states[calibration['variable']].map(_number).to_numpy(dtype=float)
    low,high=_number(calibration['low_cut']),_number(calibration['high_cut'])
    if low>=high:raise DataError('Slope regime cutoffs must be distinct and increasing')
    return np.where(values<=low,'low',np.where(values<=high,'middle','high'))


def training_sample_indices(states, train_dates, max_per_day=1000, seed=20261111):
    """Deterministic feature-independent SRS of whole snapshots per TRAIN date."""
    if type(max_per_day) is not int or not 1<=max_per_day<=100000 or type(seed) is not int or seed<0:
        raise DataError('Choose bounded integer training sample settings')
    if not isinstance(train_dates,(tuple,list)) or not train_dates or len(set(train_dates))!=len(train_dates):
        raise DataError('Pass distinct nonempty training dates')
    selected,weights,audit=[],[],[]
    for day in train_dates:
        candidates=np.flatnonzero(states.day.astype(str).to_numpy()==str(day))
        if not len(candidates):raise DataError('A declared training date has no cost states')
        n=len(candidates);k=min(n,max_per_day)
        day_seed=int(hashlib.sha256((str(seed)+'/'+str(day)).encode()).hexdigest()[:16],16)
        chosen=np.sort(np.random.default_rng(day_seed).choice(candidates,size=k,replace=False))
        selected.extend(chosen.tolist());weights.extend([n/k]*k)
        audit.append(dict(day=str(day),population_states=n,sampled_states=k,
            inclusion_probability=k/n,inverse_probability_weight=n/k,seed=seed))
    order=np.argsort(selected,kind='stable')
    return dict(indices=np.asarray(selected,dtype=np.int64)[order],
                weights=np.asarray(weights,dtype=float)[order],audit=audit)
