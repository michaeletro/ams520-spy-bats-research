"""Matched static displayed-cost benchmarks and constrained machine learning.

The target is a CURRENT visible-book approximation, not identified causal market
impact or a future-fill promise. Responses and preprocessing use training dates;
candidate selection uses later validation dates, never development-test labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
import threadpoolctl
from threadpoolctl import threadpool_limits

from . import LabError

VERSION = 'static-state-cost-curve-benchmarks-v1'
MODEL_NAMES = ('spread_only', 'linear_marginal', 'square_root', 'fitted_power',
    'global_convex_hinge', 'state_convex_hinge', 'state_power_ml',
    'monotone_boosted_marginal')
MAX_STATES = 250_000
MAX_TRAIN_STATES = 20_000
MAX_GRID = 100
MAX_PREDICT_GRID = 512
MAX_PREDICT_CELLS = 50_000_000  # Across all model arrays, not per model.


class CostModelError(LabError):
    """A controlled model/input rejection with no private input payload."""


@dataclass(frozen=True)
class CostModelConfig:
    power_grid: tuple = (1.1, 1.25, 1.5, 1.75, 2., 2.5, 3.)
    hinge_knots: tuple = (0., .025, .1, .25, .5, .75)
    hinge_ridge_grid: tuple = (.001, .1, 1.)
    boosting_candidates: tuple = ((80, 7, 1.), (120, 15, 5.))
    min_train_states: int = 20
    min_validation_states: int = 10
    min_samples_leaf: int = 20
    seed: int = 20261111
    threads: int = 2

    def validate(self):
        for key, lo, hi in [('min_train_states', 2, MAX_TRAIN_STATES),
                ('min_validation_states', 1, MAX_STATES), ('min_samples_leaf', 2, 1000),
                ('seed', 0, 2**32-1), ('threads', 1, 8)]:
            value = getattr(self, key)
            if type(value) is not int or not lo <= value <= hi:
                raise CostModelError('Invalid bounded model setting: '+key)
        for key, lo, hi in [('power_grid', 1., 4.), ('hinge_knots', 0., .999999),
                            ('hinge_ridge_grid', 1e-6, 100.)]:
            values = getattr(self, key)
            if (type(values) is not tuple or not 1 <= len(values) <= 20
                    or any(isinstance(v, (str, bool, np.bool_)) for v in values)):
                raise CostModelError('Model grids must be bounded numeric tuples')
            try: numeric = [float(v) for v in values]
            except (TypeError, ValueError): raise CostModelError('Invalid model grid') from None
            if (not all(math.isfinite(v) and lo <= v <= hi for v in numeric)
                    or len(set(numeric)) != len(numeric)):
                raise CostModelError('Model grid contains invalid or duplicated values')
            if key == 'hinge_knots' and (numeric != sorted(numeric) or numeric[0] != 0.):
                raise CostModelError('Hinge knots must increase from zero within observed capacity')
        if type(self.boosting_candidates) is not tuple or not 1 <= len(self.boosting_candidates) <= 8:
            raise CostModelError('Choose a bounded immutable boosting candidate grid')
        for candidate in self.boosting_candidates:
            if (type(candidate) is not tuple or len(candidate) != 3
                    or type(candidate[0]) is not int or not 1 <= candidate[0] <= 300
                    or type(candidate[1]) is not int or not 2 <= candidate[1] <= 63
                    or isinstance(candidate[2], (str, bool, np.bool_))
                    or not math.isfinite(float(candidate[2])) or not 0 <= candidate[2] <= 100):
                raise CostModelError('Invalid boosting candidate')
        return self


def _grid(value, maximum=MAX_GRID):
    try: x = np.asarray(value, dtype=float)
    except (TypeError, ValueError): raise CostModelError('Invalid size grid') from None
    if (x.ndim != 1 or not 2 <= len(x) <= maximum or not np.isfinite(x).all()
            or x[0] != 0 or x[-1] > 1 or np.any(np.diff(x) < 1e-12)):
        raise CostModelError('Size grid must increase strictly from zero within observed capacity')
    return x


def _indices(values, n, name):
    original = np.asarray(values)
    if original.ndim != 1 or not len(original) or original.dtype.kind not in 'iu':
        raise CostModelError('Require exact nonempty integer '+name+' indices')
    result = original.astype(np.int64)
    if len(np.unique(result)) != len(result) or np.any(result < 0) or np.any(result >= n):
        raise CostModelError('Invalid or duplicated '+name+' indices')
    return result


def _numeric(states, names):
    if (not isinstance(states, pd.DataFrame) or len(states) > MAX_STATES
            or not set(names).issubset(states)):
        raise CostModelError('States lack the frozen current-book features')
    try:
        if any(states[name].map(lambda v:isinstance(v,(bool,np.bool_))).any() for name in names):
            raise ValueError
        result = states[list(names)].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
    except (TypeError, ValueError): raise CostModelError('Current-book features must be finite numeric values') from None
    if not np.isfinite(result).all():
        raise CostModelError('Current-book features must remain finite; no imputation')
    return result


def _day_weights(days):
    values = pd.Series(np.asarray(days, dtype=str))
    counts = values.value_counts()
    weights = values.map(lambda day:1./counts[day]).to_numpy(dtype=float)
    return weights/weights.mean()  # Equal date mass; mean row weight one.


def curve_score(truth, prediction, x, days):
    """RMSE in average-concession bps; each date has equal total weight."""
    x = _grid(x)
    truth, prediction = np.asarray(truth,float), np.asarray(prediction,float)
    if (truth.ndim != 2 or truth.shape != prediction.shape or truth.shape[1] != len(x)
            or not len(truth) or len(days) != len(truth)
            or not np.isfinite(truth).all() or not np.isfinite(prediction).all()):
        raise CostModelError('Invalid matched curve scoring arrays')
    squared = np.mean(((truth[:,1:]-prediction[:,1:])/x[None,1:])**2,axis=1)
    absolute = np.mean(np.abs((truth[:,1:]-prediction[:,1:])/x[None,1:]),axis=1)
    table = pd.DataFrame({'day':np.asarray(days,dtype=str),'squared':squared,'absolute':absolute})
    return dict(rmse_bps=float(np.sqrt(table.groupby('day').squared.mean().mean())),
                mae_bps=float(table.groupby('day').absolute.mean().mean()),
                snapshots=len(truth), dates=table.day.nunique())


def _calibrate(states, train):
    variable = 'ask_slope_quantity_bps_per_1000'
    slope = _numeric(states.iloc[train], [variable])[:,0]
    low, high = np.quantile(slope,[1/3,2/3],method='linear')
    if low >= high:
        raise CostModelError('Training slope regimes are degenerate')
    return dict(variable=variable,low_cut=float(low),high_cut=float(high),
        train_dates=sorted(states.iloc[train].day.astype(str).unique()),train_states=len(train),
        method='all_training_feature_states_linear_terciles_only')


def _regimes(states, calibration):
    slope = _numeric(states,[calibration['variable']])[:,0]
    return np.where(slope<=calibration['low_cut'],'low',
                    np.where(slope<=calibration['high_cut'],'middle','high'))


def _feature_matrix(states, preprocessing, calibration, *, phi=False):
    raw = _numeric(states,preprocessing['feature_names'])
    lo, span = preprocessing['minimum'],preprocessing['span']
    # Clip in original feature units first. A constant TRAIN feature has span
    # one only for safe division; it must still remain fixed at its TRAIN value.
    clipped = np.clip(raw,lo,preprocessing['maximum'])
    scaled = np.clip((clipped-lo)/span,0.,1.)
    labels = _regimes(states,calibration)
    onehot = np.column_stack([labels==label for label in ('low','middle','high')]).astype(float)
    if phi:
        return np.column_stack([np.ones(len(states)),scaled,1-scaled,onehot])
    return np.column_stack([scaled,onehot])


def _physical(curves, x, halfspread):
    curves = np.asarray(curves,dtype=float)
    if curves.shape != (len(halfspread),len(x)) or not np.isfinite(curves).all():
        raise CostModelError('Predicted cost curves are missing or non-finite')
    if not np.all(curves[:,0] == 0.):
        raise CostModelError('Predicted total cost must be exactly zero at size zero')
    floor = np.asarray(halfspread)[:,None]*x[None,:]
    tolerance = 1e-8*(1+np.max(np.abs(curves),axis=1))[:,None]
    slopes = np.diff(curves,axis=1)/np.diff(x)[None,:]
    if (np.any(curves < floor-tolerance) or np.any(slopes < -tolerance)
            or np.any(np.diff(slopes,axis=1) < -1e-7*(1+np.max(np.abs(slopes),axis=1))[:,None])):
        raise CostModelError('Predicted total cost violates spread floor, monotonicity or convexity')
    return curves


def _amplitude(residual, x, exponent, weights):
    basis = x**exponent
    denominator = float(np.dot(basis,basis))
    per_state = np.maximum(0.,residual@basis/denominator)
    return float(np.average(per_state,weights=weights)),per_state


def _hinge_fit(phi, residual, x, knots, weights, ridge):
    """Weighted ridge-NNLS via an equivalent bounded Gram/Cholesky problem.

    The separable state×size design is never expanded into a huge dense matrix.
    Ridge makes the scaled Gram strictly positive definite before Cholesky.
    """
    hinge = np.maximum(x[:,None]-knots[None,:],0.)
    w = weights/weights.sum()
    gram = np.kron(phi.T@(w[:,None]*phi),hinge.T@hinge)/len(x)
    rhs = (phi.T@(w[:,None]*residual)@hinge).ravel()/len(x)
    scale = np.sqrt(np.maximum(0.,np.diag(gram)))
    use = scale>1e-12
    if not use.any(): raise CostModelError('Hinge design has no supported columns')
    small = gram[np.ix_(use,use)]/np.outer(scale[use],scale[use])
    small = (small+small.T)/2+ridge*np.eye(int(use.sum()))
    try:
        lower = cholesky(small,lower=True,check_finite=True)
        response = solve_triangular(lower,rhs[use]/scale[use],lower=True)
        coef, _ = nnls(lower.T,response,maxiter=max(1000,20*int(use.sum())))
    except (ValueError,RuntimeError,np.linalg.LinAlgError):
        raise CostModelError('Constrained hinge fit failed convergence') from None
    full = np.zeros(len(scale));full[use]=coef/scale[use]
    if not np.isfinite(full).all() or (full<0).any():
        raise CostModelError('Constrained hinge coefficients are invalid')
    return full.reshape(phi.shape[1],len(knots))


def _booster(candidate, config, *, monotone=None):
    iterations,leaves,ridge=candidate
    return HistGradientBoostingRegressor(loss='squared_error',max_iter=iterations,
        max_leaf_nodes=leaves,l2_regularization=float(ridge),max_bins=128,
        min_samples_leaf=config.min_samples_leaf,early_stopping=False,
        monotonic_cst=monotone,random_state=config.seed)


def _predict_one(model, fitted, states, x):
    h = _numeric(states,['spread_bps'])[:,0]/2
    floor = h[:,None]*x[None,:]
    kind=model['kind']
    if kind=='spread':return floor
    if kind=='power':return floor+model['amplitude']*x[None,:]**model['exponent']
    if kind in ('global_hinge','state_hinge'):
        phi=(np.ones((len(states),1)) if kind=='global_hinge' else
             _feature_matrix(states,fitted['preprocessing'],fitted['calibration'],phi=True))
        amplitude=phi@model['coefficients']
        return floor+amplitude@np.maximum(x[:,None]-model['knots'][None,:],0.).T
    z=_feature_matrix(states,fitted['preprocessing'],fitted['calibration'])
    if kind=='state_power':
        amplitude=np.maximum(0.,np.expm1(model['estimator'].predict(z)))
        return floor+amplitude[:,None]*x[None,:]**model['exponent']
    if kind=='monotone_marginal':
        base=fitted['x'];mid=(base[:-1]+base[1:])/2;result=[]
        for start in range(0,len(states),2000):
            part=z[start:start+2000]
            features=np.column_stack([np.tile(mid,len(part)),np.repeat(part,len(mid),axis=0)])
            g=np.maximum(0.,np.expm1(model['estimator'].predict(features))).reshape(len(part),len(mid))
            # Check native monotonic constraints before integrating, not after
            # sorting/projection that could hide an unconstrained predictor.
            if (np.diff(g,axis=1)<-1e-8*(1+np.max(g,axis=1))[:,None]).any():
                raise CostModelError('Boosted marginal prediction lost its size constraint')
            residual=np.column_stack([np.zeros(len(part)),np.cumsum(g*np.diff(base)[None,:],axis=1)])
            if np.array_equal(x,base):result.append(residual)
            else:result.append(np.vstack([np.interp(x,base,row) for row in residual]))
        residual=np.vstack(result) if result else np.empty((0,len(x)))
        return floor+residual
    raise CostModelError('Unknown fitted model kind')


def predict_cost_curves(fitted, states, x=None):
    """Predict constrained CURRENT cost curves only inside recorded capacity."""
    grid=_grid(fitted['x'] if x is None else x,MAX_PREDICT_GRID)
    if len(states)*len(grid)*len(fitted['models'])>MAX_PREDICT_CELLS:
        raise CostModelError('Predicted model/grid arrays exceed the bounded output size')
    if grid[-1]>fitted['x'][-1]:
        raise CostModelError('Prediction size extends past the fitted observed-capacity domain')
    h=_numeric(states,['spread_bps'])[:,0]/2
    if (h<0).any(): raise CostModelError('Spread floor cannot be negative')
    if not len(states):return {name:np.empty((0,len(grid))) for name in fitted['models']}
    with threadpool_limits(limits=fitted['config'].threads):
        return {name:_physical(_predict_one(model,fitted,states,grid),grid,h)
                for name,model in fitted['models'].items()}


def prediction_diagnostics(fitted, states):
    raw=_numeric(states,fitted['feature_names']);p=fitted['preprocessing']
    outside=(raw<p['minimum'][None,:])|(raw>p['maximum'][None,:])
    return pd.DataFrame(dict(feature_outside_training_range=outside.any(axis=1),
        feature_values_clipped=outside.sum(axis=1),
        slope_regime=_regimes(states,fitted['calibration'])),index=states.index)


def fit_cost_models(data, train_indices, validation_indices, training_sample_indices=None, *, config=None):
    """Fit eight matched families, selecting candidates on validation dates only.

    All training dates contribute equal loss mass. If training states are sampled,
    each sampled state receives 1/k_date weighting; samples must be independent
    whole states, not independently sampled size points. Validation and test
    labels never enter preprocessing or coefficient/estimator fitting.
    """
    config=(config or CostModelConfig()).validate()
    if not isinstance(data,dict) or not isinstance(data.get('states'),pd.DataFrame):
        raise CostModelError('Require the audited static cost dataset')
    states=data['states'];n=len(states)
    if not 1 <= n <= MAX_STATES or not {'day','spread_bps'}.issubset(states):
        raise CostModelError('Require bounded dated current-book states')
    train=_indices(train_indices,n,'training');validation=_indices(validation_indices,n,'validation')
    sample=_indices(train if training_sample_indices is None else training_sample_indices,n,'sampled training')
    if (len(train)<config.min_train_states or len(sample)<config.min_train_states
            or len(sample)>MAX_TRAIN_STATES or len(validation)<config.min_validation_states):
        raise CostModelError('Too few training/validation states or too many fitting states')
    if not set(sample).issubset(set(train)) or set(train).intersection(validation):
        raise CostModelError('Training samples and validation indices overlap or escape training')
    train_days=sorted(states.iloc[train].day.astype(str).unique())
    val_days=sorted(states.iloc[validation].day.astype(str).unique())
    if (not train_days or not val_days or max(train_days)>=min(val_days)
            or set(train_days).intersection(val_days)):
        raise CostModelError('Training dates must strictly precede distinct validation dates')
    # No subset of a day may quietly train while another subset validates.
    if set(states.index[states.day.astype(str).isin(train_days)]) != set(states.index[train]):
        raise CostModelError('Training indices must include complete training dates before sampling')
    if set(states.index[states.day.astype(str).isin(val_days)]) != set(states.index[validation]):
        raise CostModelError('Validation indices must include complete validation dates')
    names=tuple(data.get('feature_names',()))
    if (not names or len(names)>40 or len(set(names))!=len(names)
            or any(any(word in name.lower() for word in ('ladder','target','cost','future')) for name in names)):
        raise CostModelError('Use only frozen compressed current-book features, not target curves')
    raw=_numeric(states,names)
    x=_grid(data['x']);truth=np.asarray(data['total_cost_bps_depth'],float)
    h=_numeric(states,['spread_bps'])[:,0]/2
    if truth.shape!=(n,len(x)) or not np.isfinite(truth).all():
        raise CostModelError('Static target curves must be complete and finite')
    _physical(truth,x,h)
    marginal=np.asarray(data['marginal_excess_bps'],float)
    expected=np.diff(truth,axis=1)/np.diff(x)[None,:]-h[:,None]
    if (marginal.shape!=(n,len(x)-1) or not np.isfinite(marginal).all()
            or not np.allclose(marginal,expected,rtol=1e-9,atol=1e-7)
            or np.any(marginal < -1e-7)):
        raise CostModelError('Marginal targets contradict total-cost curves or spread')
    calibration=_calibrate(states,train)
    labels=_regimes(states,calibration)
    if 'slope_regime' in states and not states.slope_regime.astype(str).eq(labels).all():
        raise CostModelError('Supplied slope labels disagree with training-only calibration')
    lo=raw[train].min(axis=0);hi=raw[train].max(axis=0)
    preprocessing=dict(feature_names=list(names),minimum=lo,maximum=hi,span=np.where(hi-lo>1e-12,hi-lo,1.))
    fitted=dict(models={},metadata={},feature_names=list(names),x=x.copy(),
        preprocessing=preprocessing,calibration=calibration,config=config)
    fitting=states.iloc[sample];checking=states.iloc[validation]
    weights=_day_weights(fitting.day)
    residual=np.maximum(0.,truth[sample]-h[sample,None]*x[None,:])
    z=_feature_matrix(fitting,preprocessing,calibration)
    phi=_feature_matrix(fitting,preprocessing,calibration,phi=True)
    scores=[];selected_metadata={}

    def evaluate(family,candidate,model,details):
        try:
            with threadpool_limits(limits=config.threads):
                predicted=_physical(_predict_one(model,fitted,checking,x),x,h[validation])
            metric=curve_score(truth[validation],predicted,x,checking.day)
            row=dict(model=family,candidate=candidate,status='converged',
                     validation_rmse_bps=metric['rmse_bps'],validation_mae_bps=metric['mae_bps'],
                     validation_states=metric['snapshots'],validation_dates=metric['dates'],error='',selected=False)
            scores.append(row)
            return (metric['rmse_bps'],model,details,len(scores)-1)
        except (CostModelError,ValueError,RuntimeError,FloatingPointError):
            scores.append(dict(model=family,candidate=candidate,status='failed',validation_rmse_bps=None,
                validation_mae_bps=None,validation_states=len(validation),validation_dates=len(val_days),
                error='candidate_prediction_or_constraint_failure',selected=False))
            return None

    def choose(family,candidates):
        good=[value for value in candidates if value is not None]
        if not good:raise CostModelError('No converged candidate for '+family)
        best=min(good,key=lambda value:(value[0],value[3]))
        fitted['models'][family]=best[1];selected_metadata[family]=best[2]
        scores[best[3]]['selected']=True

    # Fixed-form baselines fit only their nonnegative training amplitude.
    with threadpool_limits(limits=config.threads):
        choose('spread_only',[evaluate('spread_only','no_fitted_parameters',{'kind':'spread'},dict(kind='observed_halfspread_only'))])
        for name,exponent in [('linear_marginal',2.),('square_root',1.5)]:
            amplitude,_=_amplitude(residual,x,exponent,weights)
            model=dict(kind='power',exponent=exponent,amplitude=amplitude)
            choose(name,[evaluate(name,'fixed_exponent',model,
                dict(exponent=exponent,amplitude=amplitude,target='total_normalized_cost'))])
        candidates=[]
        for exponent in config.power_grid:
            amplitude,_=_amplitude(residual,x,float(exponent),weights)
            model=dict(kind='power',exponent=float(exponent),amplitude=amplitude)
            candidates.append(evaluate('fitted_power','p='+str(exponent),model,
                dict(exponent=float(exponent),amplitude=amplitude)))
        choose('fitted_power',candidates)

        knots=np.asarray(config.hinge_knots,float)
        for family,design in [('global_convex_hinge',np.ones((len(fitting),1))),('state_convex_hinge',phi)]:
            candidates=[]
            for ridge in config.hinge_ridge_grid:
                try:
                    coefficients=_hinge_fit(design,residual,x,knots,weights,float(ridge))
                    model=dict(kind='global_hinge' if family.startswith('global') else 'state_hinge',
                        knots=knots.copy(),coefficients=coefficients)
                    details=dict(ridge=float(ridge),knots=knots.tolist(),
                        coefficients=coefficients.tolist(),fit='day_balanced_regularized_nonnegative_least_squares',
                        convexity='nonnegative_hinges_of_TOTAL_cost_not_of_marginal_cost')
                    candidates.append(evaluate(family,'ridge='+str(ridge),model,details))
                except (CostModelError,ValueError,RuntimeError,np.linalg.LinAlgError):
                    scores.append(dict(model=family,candidate='ridge='+str(ridge),status='failed',
                        validation_rmse_bps=None,validation_mae_bps=None,validation_states=len(validation),
                        validation_dates=len(val_days),error='constrained_fit_did_not_converge',selected=False))
                    candidates.append(None)
            choose(family,candidates)

        candidates=[]
        for exponent in config.power_grid:
            _,amplitude=_amplitude(residual,x,float(exponent),weights)
            for settings in config.boosting_candidates:
                estimator=_booster(settings,config)
                estimator.fit(z,np.log1p(amplitude),sample_weight=weights)
                model=dict(kind='state_power',exponent=float(exponent),estimator=estimator)
                candidates.append(evaluate('state_power_ml','p='+str(exponent)+';boost='+str(settings),model,
                    dict(exponent=float(exponent),boosting=list(settings),
                         response='log1p_training_state_least_squares_power_amplitude',
                         early_stopping=False,fit_states=len(fitting))))
        choose('state_power_ml',candidates)

        mid=(x[:-1]+x[1:])/2
        train_features=np.column_stack([np.tile(mid,len(fitting)),np.repeat(z,len(mid),axis=0)])
        y=np.log1p(np.maximum(0.,marginal[sample])).ravel()
        monotone=[1]+[0]*z.shape[1]
        candidates=[]
        for settings in config.boosting_candidates:
            estimator=_booster(settings,config,monotone=monotone)
            estimator.fit(train_features,y,sample_weight=np.repeat(weights,len(mid)))
            model=dict(kind='monotone_marginal',estimator=estimator)
            candidates.append(evaluate('monotone_boosted_marginal','boost='+str(settings),model,
                dict(boosting=list(settings),response='log1p_interval_average_excess_marginal_cost_bps',
                    monotonic_cst=monotone,early_stopping=False,fit_states=len(fitting),fit_rows=len(y),
                    integration='nonnegative_native_monotone_marginal_predictions_then_fixed_grid_integration',
                    negative_expm1_floor=0.,posthoc_sorting_or_projection=False)))
        choose('monotone_boosted_marginal',candidates)

    if tuple(fitted['models'])!=MODEL_NAMES:
        raise CostModelError('Not every required model family completed')
    sample_days=pd.Series(fitting.day.astype(str)).value_counts().sort_index()
    fitted['candidate_scores']=pd.DataFrame(scores)
    fitted['metadata']=dict(version=VERSION,config=asdict(config),model_names=list(MODEL_NAMES),
        selected_models=selected_metadata,feature_names=list(names),
        preprocessing=dict(feature_names=list(names),minimum=lo.tolist(),maximum=hi.tolist(),
            span=preprocessing['span'].tolist(),fitted_on='all_training_features_only',
            out_of_range_policy='clip_to_training_feature_bounds_and_report_diagnostics'),
        regime_calibration=calibration,training_dates=train_days,validation_dates=val_days,
        train_population_states=len(train),fitting_states=len(sample),validation_states=len(validation),
        sampled_states_per_date={str(k):int(v) for k,v in sample_days.items()},
        fitting_weight='equal_date_mass_then_equal_sampled_state_mass_within_date',
        validation_selection_loss='sqrt(mean_by_date(mean_by_snapshot(mean_positive_sizes(average_concession_bps_error_squared))))',
        x=x.tolist(),knots_frozen_before_test=True,early_stopping=False,validation_labels_used_for_fitting=False,
        test_labels_used_for_fitting_or_selection=False,refit_after_validation=False,
        response_scope='static_current_displayed_cost_approximation_not_causal_impact_or_future_forecast',
        quantity_domain='fraction_of_selected_visible_ASK_depth_0_through_1_no_extrapolation',
        features_scope='current_compressed_book_statistics_not_full_target_ladder_or_size_cost_labels',
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
            scipy=scipy.__version__,sklearn=sklearn.__version__,threadpoolctl=threadpoolctl.__version__))
    return fitted
