"""Chronological slope-regime purchasing research, never an order interface.

Whole-date development partitions, prefix-only features, delayed displayed-ask
proxies and explicit unfinished quantities are kept separate. Prices are USD
quotes but sizes remain source-reported units: all cash values below are
RESEARCH NOTIONALS, not independently certified dollars or buying power.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
import json
import math

import numpy as np
import pandas as pd

from . import LabError

VERSION = 'chronological-slope-purchase-development-v1'
NS = 1_000_000_000
BASE_FEATURES = ['current_target_bps', 'spread_bps', 'log_ask_depth',
                 'quantity_to_ask_depth', 'log_return', 'return_sd', 'time_sin', 'time_cos']
SLOPE_FEATURES = BASE_FEATURES + ['ask_slope_quantity_bps_per_1000',
    'bid_slope_quantity_bps_per_1000', 'ask_linear_slope_bps', 'bid_linear_slope_bps',
    'slope_asymmetry']
REGIME_FEATURES = SLOPE_FEATURES + ['slope_regime_low', 'slope_regime_high',
    'ask_slope_low_interaction', 'ask_slope_high_interaction']
POLICIES = ('buy_now', 'twap', 'adaptive_without_slope', 'adaptive_with_slope')


class StrategyError(LabError):
    """Sanitized research input error; never embeds a source payload."""


@dataclass(frozen=True)
class StrategyConfig:
    horizon_seconds: int = 30
    lookback_seconds: int = 10
    deadline_seconds: int = 60
    step_seconds: int = 1
    quantity: float = 100.
    max_child_quantity: float = 25.
    max_depth_fraction: float = .05
    latency_steps: int = 1
    fee_per_child: float = 0.
    adverse_bps: float = 0.
    budget_buffer_bps: float | None = 100.
    start_time_ny: str = '09:30'
    end_time_ny: str = '16:00'
    selected_dates: tuple[str, ...] | None = None
    min_train_rows: int = 30
    min_validation_rows: int = 10
    minimum_holdout_rows: int = 10
    max_episodes_per_day: int = 200
    cvar_alpha: float = .95
    risk_lambdas: tuple = (0., .1, 1.)
    minimum_completion_rate: float = 1.

    def validate(self):
        for name, lo, hi in [('horizon_seconds', 1, 1800), ('lookback_seconds', 2, 1800),
                ('deadline_seconds', 2, 3600), ('step_seconds', 1, 60),
                ('latency_steps', 1, 60), ('min_train_rows', 2, 100000),
                ('min_validation_rows', 1, 100000), ('minimum_holdout_rows', 1, 100000),
                ('max_episodes_per_day', 1, 1000)]:
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise StrategyError('Invalid integer research bound: '+name)
        if (self.horizon_seconds % self.step_seconds or self.lookback_seconds % self.step_seconds
                or self.deadline_seconds % self.step_seconds
                or self.latency_steps*self.step_seconds > self.deadline_seconds
                or self.lookback_seconds//self.step_seconds < 2):
            raise StrategyError('Horizon, history and deadline must fit the configured clock grid')
        for name in ('quantity', 'max_child_quantity'):
            _finite(getattr(self, name), name, positive=True)
        for name in ('fee_per_child', 'adverse_bps'):
            _finite(getattr(self, name), name, nonnegative=True)
        _finite(self.max_depth_fraction, 'max_depth_fraction', positive=True)
        if self.max_depth_fraction > 1:
            raise StrategyError('Visible-depth fraction must not exceed one')
        if self.budget_buffer_bps is not None:
            _finite(self.budget_buffer_bps, 'budget_buffer_bps', nonnegative=True)
        if not 0 < _finite(self.cvar_alpha, 'cvar_alpha') < 1:
            raise StrategyError('Choose a fixed CVaR confidence inside (0,1)')
        if not 1 <= len(self.risk_lambdas) <= 20:
            raise StrategyError('Choose one through twenty risk-aversion settings')
        for value in self.risk_lambdas:
            _finite(value, 'risk lambda', nonnegative=True)
        if not 0 < _finite(self.minimum_completion_rate, 'minimum_completion_rate') <= 1:
            raise StrategyError('Minimum completion rate must lie in (0,1]')
        if _minutes(self.start_time_ny) >= _minutes(self.end_time_ny):
            raise StrategyError('Research clock window must not cross midnight')
        if self.selected_dates is not None:
            if (type(self.selected_dates) is not tuple or not 1 <= len(self.selected_dates) <= 1000
                    or any(type(value) is not str for value in self.selected_dates)):
                raise StrategyError('Selected research dates must be a nonempty tuple of ISO dates')
            try:
                if (len(set(self.selected_dates)) != len(self.selected_dates)
                        or any(date.fromisoformat(value).isoformat() != value for value in self.selected_dates)):
                    raise ValueError
            except ValueError:
                raise StrategyError('Selected research dates must be distinct canonical YYYY-MM-DD dates') from None
        return self


def _finite(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, (bool, np.bool_)):
        raise StrategyError('Invalid numeric research setting: '+name)
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise StrategyError('Invalid numeric research setting: '+name) from error
    if (not math.isfinite(number) or positive and number <= 0
            or nonnegative and number < 0):
        raise StrategyError('Invalid numeric research setting: '+name)
    return number


def _minutes(value):
    try:
        if not isinstance(value, str) or len(value) != 5 or value[2] != ':':
            raise ValueError
        hour, minute = map(int, value.split(':'))
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            raise ValueError
        return hour*60+minute
    except (ValueError, TypeError):
        raise StrategyError('Use a valid HH:MM research clock time') from None


def _true(values):
    return values.astype('string').str.lower().eq('true').fillna(False)


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise StrategyError('Boolean timestamp is not an integer counter')
    text = str(value)
    if not text.isdecimal() or len(text) > 22:
        raise StrategyError('Clock counters must be exact positive integer strings')
    return int(text)


def parse_ask_ladder(value):
    """Decode exact source-size strings; prices are the observed double quotes."""
    try:
        rows = json.loads(value) if isinstance(value, str) else value
        if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
            raise ValueError
        result = []
        last = Decimal(0)
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                raise ValueError
            if isinstance(row[0], (bool, np.bool_)) or isinstance(row[1], (bool, np.bool_)):
                raise ValueError
            p, q = Decimal(str(row[0])), Decimal(str(row[1]))
            if not p.is_finite() or not q.is_finite() or p <= last or q <= 0:
                raise ValueError
            result.append((p, q)); last = p
        return result
    except (ValueError, TypeError, InvalidOperation, json.JSONDecodeError):
        raise StrategyError('Require an ordered positive complete selected ASK ladder') from None


def ask_vwap(ladder, quantity):
    """Exact Decimal walking; no partial-result extrapolation for a full request."""
    quantity = Decimal(str(_finite(quantity, 'quantity', positive=True)))
    rows = parse_ask_ladder(ladder)
    remain, notional = quantity, Decimal(0)
    for price, size in rows:
        take = min(remain, size)
        notional += take*price; remain -= take
        if remain == 0:
            return float(notional/quantity)
    return None


def _frame_table(frames, cfg):
    cfg.validate()
    required = {'grid_id', 'session_id', 'day', 'decision_ns', 'decision_us',
                'receipt_time', 'episode_id', 'valid', 'quality', 'ask_ladder_json',
                'timing_eligible', 'clock_qualified', 'raw_watermarks_match',
                'midpoint', 'spread_bps', 'ask_depth', 'bid_depth',
                'ask_linear_slope_bps', 'bid_linear_slope_bps',
                'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000'}
    if not isinstance(frames, pd.DataFrame) or not required.issubset(frames):
        raise StrategyError('Chronological frames lack required fields')
    if len(frames) > 500000:
        raise StrategyError('Chronological frame bound exceeded')
    frame = frames.copy()
    if frame['grid_id'].duplicated().any():
        raise StrategyError('Clock-grid identities must be unique')
    frame['_ns'] = frame['decision_ns'].map(_integer)
    frame['_us'] = frame['decision_us'].map(_integer)
    frame['_valid'] = _true(frame['valid'])
    for flag in ('timing_eligible','clock_qualified','raw_watermarks_match'):
        if (frame['_valid'] & ~_true(frame[flag])).any():
            raise StrategyError('Valid clock rows contradict required clock/raw qualification')
    if (frame['_valid'] & frame['quality'].ne('two_sided_unverified')).any():
        raise StrategyError('Valid clock rows contradict book geometry quality')
    timestamps = pd.to_datetime(frame['receipt_time'], format='ISO8601', utc=True, errors='coerce')
    if timestamps.isna().any():
        raise StrategyError('Chronological receipt timestamps must remain valid ISO times')
    if not (timestamps.astype('int64')//1000).eq(frame['_us']).all():
        raise StrategyError('Receipt timestamps disagree with exact decision microseconds')
    local = timestamps.dt.tz_convert('America/New_York')
    if not local.dt.strftime('%Y-%m-%d').eq(frame['day']).all():
        raise StrategyError('Frame date does not match its actual New York receipt time')
    frame['_minute'] = local.dt.hour*60+local.dt.minute+local.dt.second/60
    in_window = frame['_minute'].ge(_minutes(cfg.start_time_ny)) & frame['_minute'].lt(_minutes(cfg.end_time_ny))
    in_dates = True if cfg.selected_dates is None else frame['day'].isin(cfg.selected_dates)
    frame['_selected'] = in_window & in_dates
    for _, group in frame.groupby('session_id', sort=False):
        times = group['_ns'].to_numpy(dtype=np.int64)
        if len(times)>1 and np.any(np.diff(times) != cfg.step_seconds*NS):
            raise StrategyError('Frames must retain their exact uniform session grid; do not sort or drop gaps')
    return frame


def _runs(frame):
    """Yield genuinely consecutive selected valid rows, never a grouped gap join."""
    pending, key, previous = [], None, None
    for row in frame.to_dict('records'):
        good = (row['_valid'] and row['_selected'] and bool(row['episode_id']))
        current = (row['session_id'], row['episode_id'], row['day']) if good else None
        if not good or current != key:
            if pending:
                yield pending
            pending = []
        if good:
            pending.append(row)
        key, previous = current, row['_ns']
    if pending:
        yield pending


def _current_features(history, cfg):
    row = history[-1]
    numeric = ['midpoint', 'spread_bps', 'ask_depth', 'bid_depth',
        'ask_linear_slope_bps', 'bid_linear_slope_bps',
        'ask_slope_quantity_bps_per_1000', 'bid_slope_quantity_bps_per_1000']
    try:
        values = {k: _finite(row[k], k) for k in numeric}
        if values['midpoint'] <= 0 or values['ask_depth'] <= 0 or values['bid_depth'] <= 0:
            return None, 'invalid_feature_depth_or_midpoint'
        prices = np.asarray([_finite(r['midpoint'], 'midpoint', positive=True) for r in history])
        current_vwap = ask_vwap(row['ask_ladder_json'], cfg.quantity)
        if current_vwap is None:
            return None, 'current_reference_quantity_beyond_depth'
        returns = np.diff(np.log(prices))
        denominator = values['ask_slope_quantity_bps_per_1000']+values['bid_slope_quantity_bps_per_1000']
        if denominator <= 0:
            return None, 'invalid_quantity_slope_sum'
        phase = 2*math.pi*row['_minute']/1440
        values.update(current_target_bps=1e4*(current_vwap/values['midpoint']-1),
            current_buy_vwap=current_vwap, log_ask_depth=math.log(values['ask_depth']),
            quantity_to_ask_depth=cfg.quantity/values['ask_depth'],
            log_return=float(np.log(prices[-1]/prices[-2])),
            return_sd=float(np.std(returns, ddof=0)),time_sin=math.sin(phase),time_cos=math.cos(phase),
            slope_asymmetry=(values['ask_slope_quantity_bps_per_1000']-values['bid_slope_quantity_bps_per_1000'])/denominator)
    except (ValueError, TypeError, ArithmeticError, StrategyError):
        return None, 'nonfinite_or_unsupported_current_features'
    values.update({k: row[k] for k in ('grid_id','session_id','episode_id','day','decision_ns','decision_us','receipt_time')})
    values['feature_start_us'] = str(history[0]['_us'])
    return values, None


def _prepare(frames, cfg):
    frame = _frame_table(frames, cfg)
    L,H = cfg.lookback_seconds//cfg.step_seconds,cfg.horizon_seconds//cfg.step_seconds
    features, examples, episodes, counts = [], [], [], Counter()
    counts['all_clock_rows'] = len(frame)
    counts['invalid_clock_rows'] = int((~frame['_valid']).sum())
    counts['outside_selected_clock_window'] = int((~frame['_selected']).sum())
    for rows in _runs(frame):
        episodes.append(dict(session_id=rows[0]['session_id'],episode_id=rows[0]['episode_id'],day=rows[0]['day'],
            grid_rows=len(rows),duration_seconds=(len(rows)-1)*cfg.step_seconds,
            first_us=str(rows[0]['_us']),last_us=str(rows[-1]['_us'])))
        for k,row in enumerate(rows):
            if k<L:
                counts['lookback_warmup_rows'] += 1; continue
            feature, reason = _current_features(rows[k-L:k+1], cfg)
            if feature is None:
                counts[reason] += 1; continue
            features.append(feature)
            if k+H>=len(rows):
                counts['forecast_right_boundary'] += 1; continue
            future=rows[k+H]
            if future['_ns']-row['_ns'] != cfg.horizon_seconds*NS:
                raise StrategyError('Forecast label does not match its exact horizon')
            future_vwap=ask_vwap(future['ask_ladder_json'],cfg.quantity)
            if future_vwap is None:
                counts['future_reference_quantity_beyond_depth'] += 1; continue
            target=1e4*(future_vwap/feature['midpoint']-1.)
            examples.append(dict(feature,label_us=str(future['_us']),label_ns=str(future['_ns']),
                target_bps=target,waiting_minus_buy_now_bps=target-feature['current_target_bps'],
                future_buy_vwap=future_vwap))
            counts['eligible_forecast_origins'] += 1
    counts['causal_feature_rows'] = len(features)
    counts['continuous_selected_runs'] = len(episodes)
    counts['runs_supporting_forecast_and_history'] = sum(e['duration_seconds']>=cfg.lookback_seconds+cfg.horizon_seconds for e in episodes)
    counts['runs_supporting_policy_deadline_and_history'] = sum(e['duration_seconds']>=cfg.lookback_seconds+cfg.deadline_seconds for e in episodes)
    return frame,pd.DataFrame(features),pd.DataFrame(examples),pd.DataFrame(episodes),dict(counts)


def prepare_examples(frames, config=StrategyConfig()):
    """Prefix-only features and exact-horizon labels, with no cross-episode join."""
    _,_,examples,episodes,counts=_prepare(frames,config)
    return examples,dict(counts,episode_table=episodes.to_dict('records'))


def calibrate_slope_regimes(train):
    """Train-only clock-origin terciles of ASK QUANTITY slope, not tightness."""
    values=train['ask_slope_quantity_bps_per_1000'].to_numpy(float)
    if len(values)<2 or not np.isfinite(values).all():
        raise StrategyError('Insufficient finite training slope observations')
    low,high=map(float,np.quantile(values,[1/3,2/3]))
    if low>=high:
        raise StrategyError('Training slope distribution has no distinct tercile separation')
    return {'variable':'ask_slope_quantity_bps_per_1000','low_cut':low,'high_cut':high,
            'fitting':'training clock origins only; cutoffs frozen before validation/holdout',
            'quantity_unit':'feed-reported units, not independently certified shares'}


def apply_slope_regimes(frame, calibration):
    result=frame.copy();v=result[calibration['variable']].to_numpy(float)
    low,high=calibration['low_cut'],calibration['high_cut']
    if not low<high:raise StrategyError('Slope thresholds must be distinct and ordered')
    result['slope_regime']=np.select([v<=low,v>=high],['low','high'],default='middle')
    result['slope_regime_low']=(v<=low).astype(float)
    result['slope_regime_high']=(v>=high).astype(float)
    result['ask_slope_low_interaction']=v*result['slope_regime_low']
    result['ask_slope_high_interaction']=v*result['slope_regime_high']
    return result


def _partitions(examples,cfg):
    days=sorted(examples.day.unique())
    if len(days)<3:return None,'fewer_than_three_eligible_development_dates'
    ntrain=min(max(1,int(len(days)*.6)),len(days)-2)
    nvalidation=min(max(1,int(math.ceil(len(days)*.2))),len(days)-ntrain-1)
    split=dict(train=days[:ntrain],validation=days[ntrain:ntrain+nvalidation],
               development_holdout=days[ntrain+nvalidation:])
    groups={k:examples[examples.day.isin(v)].copy() for k,v in split.items()}
    if len(groups['train'])<cfg.min_train_rows:return None,'insufficient_training_origins'
    if len(groups['validation'])<cfg.min_validation_rows:return None,'insufficient_validation_origins'
    if len(groups['development_holdout'])<cfg.minimum_holdout_rows:return None,'insufficient_development_holdout_origins'
    for a,b in [('train','validation'),('validation','development_holdout')]:
        if max(groups[a].label_us.map(_integer))>=min(groups[b].feature_start_us.map(_integer)):
            raise StrategyError('Information windows overlap across chronological date partitions')
    return split,None


def _scores(frame,prediction,partition,model):
    out=[];prediction=np.asarray(prediction,float)
    if len(prediction)!=len(frame) or not np.isfinite(prediction).all():
        raise StrategyError('Forecast output is not finite or aligned')
    for day in sorted(frame.day.unique()):
        mask=frame.day.to_numpy()==day;errors=prediction[mask]-frame.target_bps.to_numpy(float)[mask]
        out.append(dict(partition=partition,model=model,day=day,origins=int(mask.sum()),
            mae_bps=float(np.abs(errors).mean()),mse_bps2=float((errors*errors).mean()),
            bias_bps=float(errors.mean())))
    return out


def _fit_models(examples,features,split,penalties):
    # Reuse the project's explicitly train-scaled SVD residual ridge.
    from liquidity_baselines import RidgeResidual
    groups={k:examples[examples.day.isin(v)].copy() for k,v in split.items()}
    # Regime cutoffs use causal TRAIN features, not future-label availability.
    calibration=calibrate_slope_regimes(features[features.day.isin(split['train'])])
    examples=apply_slope_regimes(examples,calibration)
    features=apply_slope_regimes(features,calibration)
    groups={k:examples[examples.day.isin(v)].copy() for k,v in split.items()}
    penalties=tuple(penalties)
    if not 1<=len(penalties)<=20 or len(set(penalties))!=len(penalties):
        raise StrategyError('Choose unique bounded ridge penalty candidates')
    for p in penalties:_finite(p,'ridge penalty',positive=True)
    models={};records={};scores=[];predictions=[]
    for name,columns in [('baseline',BASE_FEATURES),('slope',SLOPE_FEATURES),('slope_regime',REGIME_FEATURES)]:
        candidates=[]
        for penalty in penalties:
            m=RidgeResidual.fit(groups['train'],columns,penalty)
            s=_scores(groups['validation'],m.predict(groups['validation']),'validation',name)
            candidates.append((float(np.mean([r['mse_bps2'] for r in s])),float(penalty),m))
        _,_,model=min(candidates,key=lambda x:(x[0],x[1]));models[name]=model
        records[name]=dict(model.record(),validation_selection='minimum equal-date MSE; no holdout selection',
                           candidates=[{'penalty':p,'validation_macro_mse_bps2':score} for score,p,_ in candidates])
    for partition,group in groups.items():
        p=group[['grid_id','session_id','episode_id','day','decision_ns','decision_us','label_us',
            'target_bps','current_target_bps','waiting_minus_buy_now_bps','slope_regime']].copy()
        p['partition']=partition;p['persistence']=group.current_target_bps.to_numpy(float)
        scores+=_scores(group,p.persistence.to_numpy(),partition,'persistence')
        for name,model in models.items():
            p[name]=model.predict(group);scores+=_scores(group,p[name].to_numpy(),partition,name)
        predictions.append(p)
    return examples,features,models,dict(calibration=calibration,models=records,split=split),pd.DataFrame(scores),pd.concat(predictions,ignore_index=True)


class VisibleLiquidityLedger:
    """Conservative NET-visible-change counterfactual, not an identified fill model.

    Own hypothetical purchases consume available quantity. Subsequent observed
    net increases add quantity and decreases subtract it, floored at zero. An
    unchanged book, or a previously seen price returning to the selected window,
    does not reset consumed capacity. New visible prices start at observed size.
    Gross same-price replenishment and own price impact cannot be identified.
    """
    def __init__(self):
        self.observed={};self.available={};self.active=[]

    def update(self,ladder):
        rows=parse_ask_ladder(ladder);self.active=[]
        for price,size in rows:
            if price in self.observed:
                self.available[price]=min(size,max(Decimal(0),self.available[price]+size-self.observed[price]))
            else:self.available[price]=size
            self.observed[price]=size;self.active.append(price)

    def visible(self):
        return [(price,self.available[price]) for price in self.active if self.available[price]>0]

    def observed_depth(self):
        return sum((self.observed[p] for p in self.active),Decimal(0))

    def available_depth(self):
        return sum((self.available[p] for p in self.active),Decimal(0))

    def consume(self,quantity,cash_available=None,fee=0.,adverse_bps=0.):
        desired=Decimal(str(_finite(quantity,'child quantity',positive=True)))
        fee=Decimal(str(_finite(fee,'fee',nonnegative=True)))
        adverse=Decimal(1)+Decimal(str(_finite(adverse_bps,'adverse bps',nonnegative=True)))/Decimal(10000)
        cash=None if cash_available is None else max(Decimal(0),Decimal(str(cash_available))-fee)
        remain,notional,filled=desired,Decimal(0),Decimal(0)
        used=[]
        for price,size in self.visible():
            effective=price*adverse
            take=min(remain,size)
            if cash is not None:
                take=min(take,max(Decimal(0),(cash-notional)/effective))
            if take<=0:break
            self.available[price]-=take;filled+=take;remain-=take;notional+=take*effective
            used.append([str(price),str(take)])
            if remain==0:break
        charged_fee=fee if filled>0 else Decimal(0)
        return {'quantity':filled,'notional':notional,'fee':charged_fee,
                'total_cash':notional+charged_fee,'levels':used}


def empirical_cvar(values,alpha=.95):
    """Exact equal-weight empirical upper-tail average, including fractional mass."""
    values=np.asarray(values,float)
    if not len(values) or not np.isfinite(values).all() or not 0<alpha<1:
        raise StrategyError('CVaR needs finite losses and fixed confidence in (0,1)')
    descending=np.sort(values)[::-1];mass=len(values)*(1-alpha)
    full=int(math.floor(mass));fraction=mass-full
    total=float(descending[:full].sum())
    if fraction>0:total+=float(descending[min(full,len(values)-1)])*fraction
    return total/mass


def _program_windows(frame,features,cfg):
    """Common retrospective coverage cohort; no arm gets a different opportunity."""
    L,N=cfg.lookback_seconds//cfg.step_seconds,cfg.deadline_seconds//cfg.step_seconds
    feature_ids=set(features.grid_id) if len(features) else set()
    programs=[];counts=Counter();per_day=Counter()
    for rows in _runs(frame):
        k=L
        while k+N<len(rows):
            start=rows[k];day=start['day']
            if per_day[day]>=cfg.max_episodes_per_day:
                counts['program_cap_excluded']+=1;k+=N+1;continue
            if start['grid_id'] not in feature_ids:
                counts['program_start_feature_unavailable']+=1;k+=N+1;continue
            program=rows[k:k+N+1]
            if program[-1]['_ns']-program[0]['_ns']!=cfg.deadline_seconds*NS:
                raise StrategyError('Program deadline is not an exact contiguous clock window')
            programs.append((str(len(programs)+1),program));per_day[day]+=1
            k+=N+1  # No overlapping fill windows; history may overlap only within run.
    return programs,dict(counts,eligible_policy_programs=len(programs))


def simulate_program(rows,policy,cfg,feature_lookup,models,program_id='1',partition='development'):
    """One matched program with current-only decisions and later ASK proxies.

    ``buy_now`` is fastest-feasible under the SAME child/depth caps, rather than
    an otherwise exempt immediate block. One child is outstanding at a time.
    All hypothetical partial remainders cancel at the fill observation.
    """
    cfg.validate()
    if policy not in POLICIES:raise StrategyError('Unknown purchasing policy')
    N=cfg.deadline_seconds//cfg.step_seconds
    if len(rows)!=N+1 or len({(r['session_id'],r['episode_id'],r['day']) for r in rows})!=1:
        raise StrategyError('Programs require one complete continuous source episode')
    times=[int(r.get('_ns',_integer(r['decision_ns']))) for r in rows]
    if any(b-a!=cfg.step_seconds*NS for a,b in zip(times,times[1:])):
        raise StrategyError('Program clock is not contiguous')
    if not all(bool(r.get('_valid',str(r.get('valid')).lower()=='true')) for r in rows):
        raise StrategyError('Invalid book within purchasing program')
    m0=Decimal(str(_finite(rows[0]['midpoint'],'arrival midpoint',positive=True)))
    mT=Decimal(str(_finite(rows[-1]['midpoint'],'terminal midpoint',positive=True)))
    Q=Decimal(str(cfg.quantity));remaining=Q
    budget=None if cfg.budget_buffer_bps is None else Q*m0*(Decimal(1)+Decimal(str(cfg.budget_buffer_bps))/Decimal(10000))
    spent=Decimal(0);principal=Decimal(0);fees=Decimal(0);pending=None
    ledger=VisibleLiquidityLedger();fills=[];reasons=Counter();norders=0
    for i,row in enumerate(rows):
        ledger.update(row['ask_ladder_json'])
        if pending is not None and pending['fill_index']==i:
            cap=min(remaining,Decimal(str(cfg.max_child_quantity)),
                    ledger.observed_depth()*Decimal(str(cfg.max_depth_fraction)),ledger.available_depth(),pending['quantity'])
            if cap>0:
                fill=ledger.consume(float(cap),None if budget is None else budget-spent,
                                    cfg.fee_per_child,cfg.adverse_bps)
            else:fill={'quantity':Decimal(0),'notional':Decimal(0),'fee':Decimal(0),'total_cash':Decimal(0),'levels':[]}
            filled=fill['quantity'];remaining-=filled;spent+=fill['total_cash'];principal+=fill['notional'];fees+=fill['fee']
            if filled<pending['quantity']:reasons['partial_or_unfilled_child_proxy']+=1
            fills.append(dict(program_id=program_id,partition=partition,policy=policy,day=row['day'],
                session_id=row['session_id'],episode_id=row['episode_id'],
                decision_ns=pending['decision_ns'],fill_ns=row['decision_ns'],
                decision_us=pending['decision_us'],fill_us=row['decision_us'],
                decision_grid_id=pending['grid_id'],fill_grid_id=row['grid_id'],
                requested_quantity=float(pending['quantity']),filled_quantity=float(filled),
                unfilled_child_quantity=float(pending['quantity']-filled),remaining_quantity=float(remaining),
                proxy_price=float(fill['notional']/filled) if filled>0 else None,
                research_notional=float(fill['notional']),research_fee=float(fill['fee']),
                cumulative_research_cash=float(spent),future_forecast_bps=pending['forecast'],
                decision_reason=pending['reason'],levels_used_json=json.dumps(fill['levels']),
                execution_basis='delayed_displayed_ask_proxy_not_a_verified_fill'))
            pending=None
        if remaining<=Decimal('1e-10') or pending is not None:continue
        slots=(N-i)//cfg.latency_steps
        if slots<1:continue
        current_cap=min(remaining,Decimal(str(cfg.max_child_quantity)),
            ledger.observed_depth()*Decimal(str(cfg.max_depth_fraction)),ledger.available_depth())
        if current_cap<=0:reasons['no_current_counterfactual_capacity']+=1;continue
        equal_pace=min(current_cap,remaining/Decimal(slots))
        required_now=max(Decimal(0),remaining-Decimal(str(cfg.max_child_quantity))*Decimal(slots-1))
        forecast=None
        if policy=='buy_now':desired=current_cap;reason='fastest_feasible_same_caps'
        elif policy=='twap':desired=equal_pace;reason='remaining_equal_pace'
        else:
            feature=feature_lookup.get(row['grid_id'])
            model=models.get('baseline' if policy=='adaptive_without_slope' else 'slope_regime')
            if feature is None or model is None:
                desired=equal_pace;reason='equal_pace_feature_fallback';reasons[reason]+=1
            else:
                forecast=float(model.predict(pd.DataFrame([feature]))[0])
                # Same rule and reference quantity; only the available features differ.
                if forecast>=feature['current_target_bps']:
                    desired=current_cap;reason='forecast_waiting_not_cheaper'
                else:desired=Decimal(0);reason='forecast_waiting_cheaper'
            if required_now>desired:
                desired=min(current_cap,required_now);reason='deadline_cap_guard'
        desired=min(desired,current_cap)
        if desired<=0:reasons['wait_decision']+=1;continue
        pending=dict(quantity=desired,fill_index=i+cfg.latency_steps,decision_ns=row['decision_ns'],
                     decision_us=row['decision_us'],grid_id=row['grid_id'],reason=reason,forecast=forecast)
        norders+=1
    if budget is not None and spent>budget+Decimal('0.000000001'):
        raise StrategyError('Research cash ledger exceeded its declared cap')
    if remaining<Decimal('-0.000000001') or any(int(f['fill_ns'])<=int(f['decision_ns']) for f in fills):
        raise StrategyError('Proxy execution violated quantity or timing constraints')
    completed=remaining<=max(Decimal('1e-9'),Q*Decimal('1e-10'))
    executed=Q-remaining
    executed_shortfall=principal+fees-executed*m0
    opportunity=remaining*(mT-m0)
    marked=executed_shortfall+opportunity
    result=dict(program_id=program_id,partition=partition,policy=policy,day=rows[0]['day'],
        initial_slope_regime=feature_lookup.get(rows[0]['grid_id'],{}).get('slope_regime','unavailable'),
        session_id=rows[0]['session_id'],episode_id=rows[0]['episode_id'],
        start_us=rows[0]['decision_us'],deadline_us=rows[-1]['decision_us'],
        target_quantity=float(Q),executed_quantity=float(executed),remaining_quantity=float(remaining),
        completion_rate=float(executed/Q),completed=bool(completed),child_proposals=norders,
        proxy_children_with_positive_quantity=sum(f['filled_quantity']>0 for f in fills),
        arrival_midpoint=float(m0),terminal_midpoint=float(mT),
        research_principal=float(principal),research_fees=float(fees),research_cash_spent=float(spent),
        research_cash_budget=None if budget is None else float(budget),
        executed_shortfall_research_notional=float(executed_shortfall),
        unfinished_mark_research_notional=float(opportunity),
        marked_shortfall_research_notional=float(marked),
        shortfall_bps=float(marked/(Q*m0)*Decimal(10000)),
        executed_shortfall_bps=float(executed_shortfall/(Q*m0)*Decimal(10000)),
        status='completed_proxy_program' if completed else 'unfinished_proxy_program',
        reasons_json=json.dumps(reasons,sort_keys=True),budget_constraint_satisfied=True,
        quantity_unit='reported_source_units_not_certified_shares',
        cash_unit='research_notional_source_quantity_times_quoted_price_not_certified_USD')
    return result,fills


def summarize_policies(episodes,cfg):
    """Keep unfinished programs in every summary; completion gates selection."""
    if episodes.empty:return pd.DataFrame(),pd.DataFrame()
    summaries=[]
    for (partition,policy),group in episodes.groupby(['partition','policy'],sort=True):
        losses=group.shortfall_bps.to_numpy(float)
        completion=float(group.completed.mean())
        summaries.append(dict(partition=partition,policy=policy,programs=len(group),
            completed_programs=int(group.completed.sum()),program_completion_rate=completion,
            mean_quantity_completion_rate=float(group.completion_rate.mean()),
            total_remaining_quantity=float(group.remaining_quantity.sum()),
            mean_shortfall_bps=float(losses.mean()),cvar_shortfall_bps=empirical_cvar(losses,cfg.cvar_alpha),
            cvar_alpha=cfg.cvar_alpha,selection_completion_eligible=completion>=cfg.minimum_completion_rate))
    summary=pd.DataFrame(summaries);frontier=[]
    validation=summary[summary.partition.eq('validation') & summary.selection_completion_eligible]
    for risk_lambda in cfg.risk_lambdas:
        selected=None
        if not validation.empty:
            v=validation.assign(objective=validation.mean_shortfall_bps+risk_lambda*validation.cvar_shortfall_bps)
            selected=v.sort_values(['objective','policy'],kind='stable').iloc[0].policy
        for row in summary.to_dict('records'):
            frontier.append(dict(row,risk_lambda=float(risk_lambda),
                objective_bps=float(row['mean_shortfall_bps']+risk_lambda*row['cvar_shortfall_bps']),
                selected_on_validation=bool(row['policy']==selected),
                selection_status='selected_on_validation_only' if selected else 'no_validation_policy_meets_completion_constraint'))
    return summary,pd.DataFrame(frontier)


def summarize_policy_regimes(episodes,cfg):
    """Stratify by the regime already observable when a program begins."""
    if episodes.empty:return pd.DataFrame()
    rows=[]
    for key,group in episodes.groupby(['partition','policy','initial_slope_regime'],sort=True):
        values=group.shortfall_bps.to_numpy(float)
        rows.append(dict(zip(['partition','policy','initial_slope_regime'],key),
            programs=len(group),program_completion_rate=float(group.completed.mean()),
            mean_shortfall_bps=float(values.mean()),cvar_shortfall_bps=empirical_cvar(values,cfg.cvar_alpha),
            total_remaining_quantity=float(group.remaining_quantity.sum()),cvar_alpha=cfg.cvar_alpha))
    return pd.DataFrame(rows)


def run_research(frames,config=StrategyConfig(),penalties=(.0001,.01,.1,1.,10.)):
    """Run a bounded DEVELOPMENT study or preserve an honest quality-only result.

    All existing dates have been explored. The last chronological partition is
    development_holdout, not a genuinely untouched final test. Newly collected
    dates are required for a prospective final test after specifications freeze.
    """
    config.validate()
    frame,features,examples,episode_table,eligibility=_prepare(frames,config)
    result=dict(status='quality_only',forecast_status='not_evaluated',policy_status='not_evaluated',
        eligibility=eligibility,examples=examples,features=features,continuous_episodes=episode_table,
        forecast_metrics=pd.DataFrame(),predictions=pd.DataFrame(),models={},regime_summary=pd.DataFrame(),
        policy_episodes=pd.DataFrame(),policy_fills=pd.DataFrame(),policy_summary=pd.DataFrame(),frontier=pd.DataFrame(),
        policy_regime_summary=pd.DataFrame(),
        parameters=dict(config=asdict(config),version=VERSION,
            target='future full-reference-quantity ASK VWAP relative to decision-time midpoint, excluding configured execution fees',
            policy_forecast_quantity='fixed reference quantity, not an identified child-size response model',
            regime='training-only terciles of quantity-adjusted ASK slope; separate from tightness',
            weighting='equal eligible clock origins; no SRS/event weights or IID inference',
            chronology='prefix-only observations; every proxy purchase later than its decision',
            cohort='retrospective complete continuous observation-coverage cohort, not a deployable opportunity rate',
            liquidity_model=VisibleLiquidityLedger.__doc__,price_impact='not identified; observed price path is exogenous',
            unfinished_accounting='mark remaining quantity to deadline midpoint; mark is not a fill; completion constraint gates selection',
            budget='research notional cap, not certified cash, buying power or share-unit feasibility',
            quantity_granularity='continuous source-unit research relaxation; exchange order-lot/routing rules not modeled',
            final_test='all current dates development only; newly collected dates reserved',
            optimizer='finite predeclared policy comparison, never global market optimality',orders_submitted=False))
    programs,program_counts=_program_windows(frame,features,config)
    result['eligibility'].update(program_counts)
    if examples.empty:
        result['forecast_status']='no_eligible_exact_horizon_origins'
        result['policy_status']='no_eligible_matched_programs' if not programs else 'models_unavailable_for_matched_comparison'
        return result
    split,reason=_partitions(examples,config)
    if reason:
        result['forecast_status']=reason
        result['policy_status']='no_eligible_matched_programs' if not programs else 'models_unavailable_for_matched_comparison'
        return result
    try:
        examples,features,models,records,scores,predictions=_fit_models(examples,features,split,penalties)
    except StrategyError as error:
        if str(error)!='Training slope distribution has no distinct tercile separation':raise
        result['forecast_status']='training_slope_regimes_not_identified'
        result['policy_status']='slope_model_unavailable';return result
    result.update(status='completed_development_research',forecast_status='fitted_and_development_evaluated',
        examples=examples,features=features,models=records,forecast_metrics=scores,predictions=predictions)
    result['regime_summary']=examples.groupby(['day','slope_regime'],observed=True).agg(
        origins=('grid_id','size'),mean_target_bps=('target_bps','mean'),
        mean_waiting_minus_buy_now_bps=('waiting_minus_buy_now_bps','mean')).reset_index()
    if not programs:
        result['policy_status']='no_eligible_matched_programs';return result
    feature_lookup={row['grid_id']:row for row in features.to_dict('records')}
    partition_by_day={day:part for part,days in split.items() for day in days}
    episode_results=[];fills=[]
    for program_id,rows in programs:
        partition=partition_by_day.get(rows[0]['day'])
        if partition is None:continue
        for policy in POLICIES:
            e,f=simulate_program(rows,policy,config,feature_lookup,models,program_id,partition)
            episode_results.append(e);fills.extend(f)
    episode_results=pd.DataFrame(episode_results)
    summary,frontier=summarize_policies(episode_results,config)
    result.update(policy_status='matched_development_proxies_evaluated' if len(episode_results) else 'no_eligible_matched_programs',
        policy_episodes=episode_results,policy_fills=pd.DataFrame(fills),policy_summary=summary,frontier=frontier,
        policy_regime_summary=summarize_policy_regimes(episode_results,config))
    return result
