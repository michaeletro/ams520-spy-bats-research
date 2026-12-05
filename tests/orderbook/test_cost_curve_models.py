"""Synthetic mathematical/causality fixtures, never empirical market evidence."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.cost_curve_models import (CostModelConfig,CostModelError,MODEL_NAMES,
    fit_cost_models,predict_cost_curves,prediction_diagnostics,curve_score,
    _day_weights,_hinge_fit,_feature_matrix)


def fixture(power=None):
    x=np.array([0.,.001,.01,.05,.1,.25,.5,.75,1.])
    rows=[];curves=[]
    for day in ('2026-10-01','2026-10-02','2026-10-05'):
        for i in range(24):
            z=i/23
            h=.1+.1*z
            rows.append(dict(day=day,grid_id='synthetic-'+str(len(rows)),
                spread_bps=2*h,ask_slope_quantity_bps_per_1000=.1+4*z,
                ask_hhi=.1+.2*z))
            walk=((.2+2*z)*np.maximum(x-.1,0)+(.5+2*(1-z))*np.maximum(x-.5,0)
                  if power is None else .7*x**power)
            curves.append(h*x+walk)
    states=pd.DataFrame(rows);truth=np.array(curves);half=states.spread_bps.to_numpy()/2
    marginal=np.diff(truth,axis=1)/np.diff(x)[None,:]-half[:,None]
    return dict(states=states,x=x,total_cost_bps_depth=truth,
        marginal_excess_bps=marginal,halfspread=half,
        feature_names=['spread_bps','ask_slope_quantity_bps_per_1000','ask_hhi'])


CFG=CostModelConfig(power_grid=(1.5,2.),hinge_knots=(0.,.1,.5),hinge_ridge_grid=(.01,),
    boosting_candidates=((8,5,1.),),min_train_states=8,min_validation_states=4,min_samples_leaf=2)
TRAIN=np.arange(24);VALID=np.arange(24,48);TEST=np.arange(48,72)


class CostModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=fixture();cls.fitted=fit_cost_models(cls.data,TRAIN,VALID,config=CFG)

    def test_eight_families_use_matched_static_targets_and_constrained_predictions(self):
        d=self.data;p=predict_cost_curves(self.fitted,d['states'].iloc[TEST])
        self.assertEqual(tuple(p),MODEL_NAMES)
        for name,y in p.items():
            self.assertEqual(y.shape,(24,len(d['x'])),name)
            self.assertTrue(np.array_equal(y[:,0],np.zeros(24)))
            self.assertTrue((y>=d['halfspread'][TEST,None]*d['x'][None,:]-1e-10).all())
            marginal=np.diff(y,axis=1)/np.diff(d['x'])[None,:]
            self.assertGreaterEqual(np.diff(marginal,axis=1).min(),-1e-7,name)
        self.assertTrue(self.fitted['candidate_scores'].groupby('model').selected.sum().eq(1).all())
        self.assertFalse(self.fitted['metadata']['test_labels_used_for_fitting_or_selection'])

    def test_known_quadratic_total_cost_selects_matching_power_not_square_root(self):
        data=fixture(power=2.)
        fitted=fit_cost_models(data,TRAIN,VALID,config=CFG)
        self.assertEqual(fitted['models']['fitted_power']['exponent'],2.)
        self.assertAlmostEqual(fitted['models']['fitted_power']['amplitude'],.7,places=12)
        p=predict_cost_curves(fitted,data['states'].iloc[TEST])
        self.assertLess(np.abs(p['fitted_power']-data['total_cost_bps_depth'][TEST]).max(),1e-12)

    def test_future_target_changes_do_not_enter_fit_or_validation_selection(self):
        d=fixture();altered={**d}
        altered['total_cost_bps_depth']=d['total_cost_bps_depth'].copy()
        h=d['halfspread'][TEST,None]*d['x'][None,:]
        altered['total_cost_bps_depth'][TEST]=h+10*(d['total_cost_bps_depth'][TEST]-h)
        altered['marginal_excess_bps']=np.diff(altered['total_cost_bps_depth'],axis=1)/np.diff(d['x'])[None,:]-d['halfspread'][:,None]
        newer=fit_cost_models(altered,TRAIN,VALID,config=CFG)
        p=predict_cost_curves(self.fitted,d['states'].iloc[TEST]);q=predict_cost_curves(newer,d['states'].iloc[TEST])
        for name in p:np.testing.assert_allclose(p[name],q[name],rtol=0,atol=1e-12)
        self.assertEqual(self.fitted['metadata']['selected_models'],newer['metadata']['selected_models'])

    def test_preprocessing_and_regime_cuts_are_training_only(self):
        d=fixture();d['states']=d['states'].copy();d['states'].loc[TEST,'ask_hhi']=1000.
        fitted=fit_cost_models(d,TRAIN,VALID,config=CFG)
        self.assertEqual(fitted['metadata']['preprocessing'],self.fitted['metadata']['preprocessing'])
        self.assertEqual(fitted['calibration'],self.fitted['calibration'])
        diag=prediction_diagnostics(fitted,d['states'].iloc[TEST])
        self.assertTrue(diag.feature_outside_training_range.all())
        self.assertTrue(diag.feature_values_clipped.ge(1).all())

    def test_constant_training_feature_cannot_extrapolate_after_safe_division(self):
        data=fixture();data['states']['constant_feature']=1.
        data['feature_names']=[*data['feature_names'],'constant_feature']
        data['states'].loc[TEST,'constant_feature']=1.5
        fitted=fit_cost_models(data,TRAIN,VALID,config=CFG)
        z=_feature_matrix(data['states'].iloc[TEST],fitted['preprocessing'],fitted['calibration'])
        self.assertTrue(np.array_equal(z[:,3],np.zeros(len(TEST))))
        self.assertTrue(prediction_diagnostics(fitted,data['states'].iloc[TEST]).feature_outside_training_range.all())

    def test_training_sample_is_whole_states_and_equal_date_weighting_is_explicit(self):
        # Two entire training dates, one validation date; unequal sample counts
        # cannot give one date greater loss mass merely through row count.
        d=fixture();d['states']['day']=np.repeat(['2026-10-01','2026-10-02','2026-10-05'],24)
        sample=np.r_[np.arange(8),np.arange(24,40)]
        fitted=fit_cost_models(d,np.arange(48),TEST,sample,config=CFG)
        self.assertEqual(fitted['metadata']['fitting_states'],24)
        w=_day_weights(['a']*8+['b']*16)
        self.assertAlmostEqual(w[:8].sum(),w[8:].sum())
        self.assertEqual(fitted['metadata']['sampled_states_per_date'],{'2026-10-01':8,'2026-10-02':16})

    def test_invalid_date_splits_samples_and_partial_dates_are_refused(self):
        for train,val,sample in [(TRAIN,np.r_[23,VALID],None),
                                 (np.arange(23),VALID,None),
                                 (VALID,TRAIN,None),
                                 (TRAIN,VALID,np.r_[TRAIN[:10],24])]:
            with self.subTest(train=list(train[:2]),val=list(val[:2])):
                with self.assertRaises(CostModelError):fit_cost_models(fixture(),train,val,sample,config=CFG)

    def test_target_curvature_or_marginal_inconsistency_is_not_repaired(self):
        d=fixture();d['total_cost_bps_depth']=d['total_cost_bps_depth'].copy()
        d['total_cost_bps_depth'][0,-1]=0
        with self.assertRaises(CostModelError):fit_cost_models(d,TRAIN,VALID,config=CFG)
        d=fixture();d['marginal_excess_bps']=d['marginal_excess_bps'].copy();d['marginal_excess_bps'][0,-1]+=1
        with self.assertRaises(CostModelError):fit_cost_models(d,TRAIN,VALID,config=CFG)

    def test_outside_capacity_bad_features_or_supplied_regime_mismatch_fail(self):
        for grid in ([0,.5,1.01],[0,.5,.5],[.1,.5,1],[0,float('nan'),1]):
            with self.subTest(grid=grid),self.assertRaises(CostModelError):
                predict_cost_curves(self.fitted,self.data['states'].iloc[TEST],grid)
        bad=self.data['states'].iloc[TEST].copy();bad.iloc[0,bad.columns.get_loc('ask_hhi')]=np.nan
        with self.assertRaises(CostModelError):predict_cost_curves(self.fitted,bad)
        d=fixture();d['states']['slope_regime']='high'
        with self.assertRaises(CostModelError):fit_cost_models(d,TRAIN,VALID,config=CFG)

    def test_machine_learning_uses_native_constraints_without_random_early_stop(self):
        marginal=self.fitted['models']['monotone_boosted_marginal']['estimator']
        power=self.fitted['models']['state_power_ml']['estimator']
        self.assertIs(marginal.early_stopping,False);self.assertIs(power.early_stopping,False)
        self.assertEqual(marginal.monotonic_cst[0],1)
        self.assertTrue(all(v==0 for v in marginal.monotonic_cst[1:]))
        self.assertFalse(self.fitted['metadata']['selected_models']['monotone_boosted_marginal']['posthoc_sorting_or_projection'])

    def test_prediction_does_not_mutate_states_and_handles_empty_frames(self):
        before=self.data['states'].copy(deep=True)
        predict_cost_curves(self.fitted,self.data['states'])
        pd.testing.assert_frame_equal(before,self.data['states'])
        p=predict_cost_curves(self.fitted,self.data['states'].iloc[:0])
        self.assertTrue(all(a.shape==(0,len(self.data['x'])) for a in p.values()))

    def test_dense_decision_grid_keeps_training_bound_and_convexity(self):
        x=np.unique(np.round(np.r_[np.linspace(0.,1.,201),self.data['x']],12))
        predicted=predict_cost_curves(self.fitted,self.data['states'].iloc[TEST],x)
        for value in predicted.values():
            self.assertEqual(value.shape,(24,len(x)))
            slopes=np.diff(value,axis=1)/np.diff(x)[None,:]
            self.assertGreaterEqual(np.diff(slopes,axis=1).min(),-1e-7)
        with self.assertRaises(CostModelError):
            predict_cost_curves(self.fitted,self.data['states'].iloc[TEST],[0.,.1,.1+1e-16,1.])

    def test_compressed_hinge_problem_matches_dense_weighted_nnls(self):
        x=np.array([0.,.1,.3,.7,1.]);knots=np.array([0.,.2,.6])
        phi=np.array([[1.,.2],[1.,.7],[1.,1.]])
        y=np.array([[0.,.1,.2,.9,1.5],[0.,.2,.4,1.,2.],[0.,.15,.3,.8,2.3]])
        weights=np.array([1.,2.,3.]);ridge=.1
        coefficient=_hinge_fit(phi,y,x,knots,weights,ridge)
        h=np.maximum(x[:,None]-knots,0)
        design=np.einsum('ip,jk->ijpk',phi,h).reshape(len(phi)*len(x),-1)
        rowweight=np.repeat(weights/weights.sum()/len(x),len(x))
        a=design*np.sqrt(rowweight[:,None]);b=y.ravel()*np.sqrt(rowweight)
        scale=np.sqrt((a*a).sum(axis=0))
        dense,_=nnls(np.vstack([a/scale,np.sqrt(ridge)*np.eye(len(scale))]),
                     np.r_[b,np.zeros(len(scale))])
        np.testing.assert_allclose(coefficient.ravel(),dense/scale,rtol=1e-8,atol=1e-9)

    def test_scoring_weights_dates_not_number_of_snapshots(self):
        x=np.array([0.,.5,1.]);truth=np.zeros((11,3));pred=np.zeros_like(truth)
        pred[-1]=x*2
        result=curve_score(truth,pred,x,['a']*10+['b'])
        self.assertAlmostEqual(result['rmse_bps'],np.sqrt(2))
        self.assertAlmostEqual(result['mae_bps'],1.)

    def test_invalid_configuration_is_rejected(self):
        for cfg in (replace(CFG,power_grid=(.5,)),replace(CFG,hinge_ridge_grid=(0.,)),
                    replace(CFG,hinge_knots=(.1,.5)),replace(CFG,threads=True),
                    replace(CFG,boosting_candidates=((100,5,'1'),))):
            with self.subTest(cfg=cfg),self.assertRaises(CostModelError):cfg.validate()


if __name__=='__main__':unittest.main()
