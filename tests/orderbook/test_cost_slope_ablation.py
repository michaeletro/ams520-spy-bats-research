"""Synthetic feature-leakage/capacity tests; no empirical trading evidence."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools')]
from orderbook.cost_curve_data import FEATURE_NAMES, _fraction_costs
from orderbook.cost_curve_models import CostModelConfig, CostModelError
from orderbook.cost_slope_ablation import (AblationConfig, SLOPES, feature_arms,
    ablation_features,fit_slope_ablation_models,predict_ablation_curves,
    fixed_quantity_comparison,paired_date_deltas,run_slope_ablation)
from orderbook.python_data import DataError


def fixture():
    dates=('2026-10-01','2026-10-02','2026-10-05','2026-10-06')
    rows=[];distance=[]
    for day in dates:
        for i in range(24):
            amplitude=.2+2*i/23
            rows.append(dict(day=day,grid_id=str(2**53+len(rows)+1),session_id=str(len(rows)//24+1),
                slope_regime='low' if i<8 else 'middle' if i<16 else 'high',
                midpoint=100.,spread_bps=.2,ask_depth=1000.,bid_depth=1000.,
                log_ask_depth=np.log(1000),log_bid_depth=np.log(1000),depth_imbalance=0.,
                ask_linear_slope_bps=amplitude/.9,bid_linear_slope_bps=amplitude/.9,
                ask_slope_quantity_bps_per_1000=amplitude/.9,
                bid_slope_quantity_bps_per_1000=amplitude/.9,
                ask_hhi=.1,bid_hhi=.1,ask_top_fraction=.1,ask_quadratic_curvature_bps=0.))
            distance.append(.1+amplitude*np.linspace(0,1,10))
    states=pd.DataFrame(rows);distances=np.array(distance);masses=np.full_like(distances,.1)
    x=np.array([0.,.05,.1,.25,.5,.75,1.])
    truth=_fraction_costs(distances,masses,np.broadcast_to(x,(len(states),len(x))))
    return dict(states=states,x=x,total_cost_bps_depth=truth,
        marginal_excess_bps=np.diff(truth,axis=1)/np.diff(x)[None,:]-.1,
        halfspread=np.full(len(states),.1),depth=np.full(len(states),1000.),
        distances=distances,masses=masses,audit={'synthetic_fixture':True})


TRAIN=np.arange(48);VALID=np.arange(48,72);TEST=np.arange(72,96)
CFG=CostModelConfig(power_grid=(2.,),boosting_candidates=((25,7,.1),),
    min_train_states=8,min_validation_states=4,min_samples_leaf=2)


class SlopeAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=fixture()
        cls.fitted=fit_slope_ablation_models(cls.data,TRAIN,VALID,model_config=CFG)

    def test_nested_feature_sets_keep_original_order_and_exact_predictor_contract(self):
        arms=feature_arms()
        self.assertEqual(len(arms),7)
        counts={'spread_depth':4,'concentration':7,'continuous_slopes':11,
                'geometry_without_slopes':8,'full_geometry':12,'full_regime':15,'concentration_regime':10}
        for arm,definition in arms.items():
            self.assertEqual(definition['feature_names'],[x for x in FEATURE_NAMES if x in definition['feature_names']])
            matrix=ablation_features(self.fitted,self.data['states'].iloc[TEST],arm)
            self.assertEqual(matrix.shape[1],counts[arm])
        for arm in ('spread_depth','concentration','geometry_without_slopes'):
            self.assertFalse(arms[arm]['include_regimes'])
            self.assertFalse(set(arms[arm]['required_source_columns']).intersection(SLOPES))
            self.assertFalse(any('regime' in col or 'slope' in col for col in arms[arm]['predictor_columns']))

    def test_no_slope_predictions_do_not_read_direct_slopes_or_regime_labels(self):
        states=self.data['states'].iloc[TEST].copy()
        wanted=[arm+'__'+family for arm in ('spread_depth','concentration','geometry_without_slopes')
                for family in ('state_power','monotone_marginal')]
        baseline=predict_ablation_curves(self.fitted,states,models=wanted)
        altered=states.copy()
        for name in SLOPES:altered[name]=10000-altered[name]
        altered['slope_regime']='injected_nonpredictor_text'
        changed=predict_ablation_curves(self.fitted,altered,models=wanted)
        dropped=predict_ablation_curves(self.fitted,altered.drop(columns=list(SLOPES)),models=wanted)
        for name in wanted:
            np.testing.assert_array_equal(baseline[name],changed[name])
            np.testing.assert_array_equal(baseline[name],dropped[name])
        # The fixture is informative: full trees really respond to slopes.
        full=predict_ablation_curves(self.fitted,states,models=['full_geometry__state_power'])
        self.assertGreater(np.ptp(full['full_geometry__state_power'][:,-1]),.5)

    def test_categorical_only_arm_reads_declared_regime_but_not_other_slope_columns(self):
        states=self.data['states'].iloc[TEST].copy()
        arm='concentration_regime'
        matrix=ablation_features(self.fitted,states,arm)
        self.assertTrue(np.all(matrix[:,-3:].sum(axis=1)==1))
        changed=states.copy();changed['bid_linear_slope_bps']=9999.;changed['ask_linear_slope_bps']=9999.
        np.testing.assert_array_equal(matrix,ablation_features(self.fitted,changed,arm))
        changed['ask_slope_quantity_bps_per_1000']=9999.
        self.assertFalse(np.array_equal(matrix,ablation_features(self.fitted,changed,arm)))

    def test_shared_selected_capacities_and_exponent_are_identical_across_arms(self):
        cfg=replace(CFG,power_grid=(1.5,2.),boosting_candidates=((5,3,1.),(20,7,.1)))
        fitted=fit_slope_ablation_models(self.data,TRAIN,VALID,model_config=cfg)
        scores=fitted['candidate_scores']
        for family in ('state_power','monotone_marginal'):
            subset=scores.loc[scores.family.eq(family)]
            chosen=subset.loc[subset.selected]
            self.assertEqual(len(chosen),7)
            self.assertEqual(chosen.candidate.nunique(),1)
            expected=subset.groupby('candidate').validation_mse_bps.mean().min()
            self.assertAlmostEqual(chosen.shared_validation_mse_bps.iloc[0],expected)
            params=[fitted['models'][arm+'__'+family]['estimator'].get_params() for arm in feature_arms()]
            for key in ('max_iter','max_leaf_nodes','l2_regularization','early_stopping'):
                self.assertEqual(len({p[key] for p in params}),1)
            if family=='state_power':
                self.assertEqual(len({fitted['models'][arm+'__'+family]['exponent'] for arm in feature_arms()}),1)

    def test_test_labels_do_not_enter_training_or_common_capacity_selection(self):
        changed=fixture();changed['total_cost_bps_depth'][TEST]*=3
        h=changed['states'].spread_bps.to_numpy()/2
        changed['marginal_excess_bps']=np.diff(changed['total_cost_bps_depth'],axis=1)/np.diff(changed['x'])[None,:]-h[:,None]
        fitted=fit_slope_ablation_models(changed,TRAIN,VALID,model_config=CFG)
        self.assertEqual(fitted['metadata']['selected_common_candidates'],self.fitted['metadata']['selected_common_candidates'])
        left=predict_ablation_curves(self.fitted,self.data['states'].iloc[TEST])
        right=predict_ablation_curves(fitted,self.data['states'].iloc[TEST])
        for name in left:np.testing.assert_allclose(left[name],right[name],rtol=0,atol=1e-12)

    def test_all_training_features_define_scaling_and_future_values_cannot_change_it(self):
        changed=fixture();changed['states'].loc[TEST,'ask_hhi']=999.
        fitted=fit_slope_ablation_models(changed,TRAIN,VALID,model_config=CFG)
        self.assertEqual(fitted['metadata']['preprocessing_by_arm'],self.fitted['metadata']['preprocessing_by_arm'])
        self.assertEqual(fitted['calibration'],self.fitted['calibration'])
        matrix=ablation_features(fitted,changed['states'].iloc[TEST],'concentration')
        self.assertTrue(np.array_equal(matrix[:,4],np.zeros(len(TEST))))

    def test_partial_or_nonchronological_dates_and_oversized_candidates_are_refused(self):
        for train,validation in [(TRAIN[:-1],VALID),(VALID,TRAIN),(TRAIN,np.r_[VALID,TRAIN[:1]])]:
            with self.subTest(train=len(train)),self.assertRaises(CostModelError):
                fit_slope_ablation_models(self.data,train,validation,model_config=CFG)
        oversized=replace(CFG,power_grid=(1.1,1.25,1.5,1.75,2.,2.5,3.),
            boosting_candidates=((1,2,0.),(2,2,0.),(3,2,0.),(4,2,0.)))
        with self.assertRaisesRegex(CostModelError,'candidate fits'):
            fit_slope_ablation_models(self.data,TRAIN,VALID,model_config=oversized)

    def test_same_serialized_bundle_reproduces_all_eighteen_models(self):
        restored=pickle.loads(pickle.dumps(self.fitted))
        states=self.data['states'].iloc[TEST]
        left=predict_ablation_curves(self.fitted,states);right=predict_ablation_curves(restored,states)
        self.assertEqual(len(left),18)
        for name in left:np.testing.assert_array_equal(left[name],right[name])

    def test_date_balanced_paired_errors_are_not_snapshot_weighted(self):
        states=pd.DataFrame(dict(day=['a','a','b']))
        x=np.array([0.,.5,1.]);truth=np.zeros((3,3))
        predictions={name:np.array([1.,1.,3.])[:,None]*x for name in self.fitted['models']}
        for family in ('state_power','monotone_marginal'):
            predictions['continuous_slopes__'+family]=np.full((3,1),.5)*x
        paired=paired_date_deltas(states,x,truth,predictions)
        row=paired.loc[paired.contrast.eq('continuous_slopes_added')&paired.day.eq('all')].iloc[0]
        self.assertAlmostEqual(row.mse_baseline,5.)
        self.assertAlmostEqual(row.mse_enhanced,.25)
        self.assertAlmostEqual(row.delta_mse,-4.75)

    def test_fixed_quantity_normalization_is_direct_and_unsupported_rows_remain(self):
        data=fixture();ids=TEST[:2]
        data['depth'][ids]=[100.,1000.]
        data['states'].loc[ids,'ask_depth']=[100.,1000.]
        # A direct quadratic query at .05 must not be interpolated between the
        # much wider fitted fraction nodes: avg=h+A*x exactly.
        fitted={**self.fitted,'models':{'known':dict(kind='power',exponent=2.,amplitude=.5)}}
        table,metrics,coverage=fixed_quantity_comparison(data,ids,fitted,(50.,500.,2000.))
        self.assertEqual(len(table),6)
        self.assertEqual(table.supported.tolist(),[True,False,False,True,True,False])
        self.assertAlmostEqual(table.loc[table.session_id.eq('4')&table.visible_ask_depth.eq(1000.)&table.reported_quantity.eq(50.),'known_average_cost_bps'].iloc[0],.125)
        self.assertTrue(table.loc[~table.supported,'known_average_cost_bps'].isna().all())
        self.assertTrue(table.loc[~table.supported,'true_average_cost_bps'].isna().all())
        eligible=table.loc[table.supported]
        np.testing.assert_allclose(eligible.true_average_cost_bps,
            eligible.visible_ask_depth*eligible.true_total_cost_bps_depth/eligible.reported_quantity)
        none=coverage.loc[coverage.scope.eq('all')&coverage.reported_quantity.eq(2000.)].iloc[0]
        self.assertEqual(none.supported_states,0)
        self.assertTrue(metrics.loc[metrics.reported_quantity.eq(2000.),'rmse_average_cost_bps'].isna().all())

    def test_run_exports_matched_cohorts_and_does_not_claim_execution_savings(self):
        with patch('orderbook.cost_slope_ablation.build_cost_dataset',return_value=fixture()):
            result=run_slope_ablation(pd.DataFrame(),AblationConfig(quantities=(100.,2000.),train_per_day=30),CFG)
        self.assertEqual(len(result['fitted']['models']),18)
        self.assertEqual(result['predictions'].grid_id.nunique(),24)
        self.assertEqual(len(result['fixed_quantity_predictions']),48)
        self.assertFalse(result['parameters']['execution_savings_estimated'])
        self.assertFalse(result['parameters']['source_quality_rules_changed'])
        self.assertFalse(result['parameters']['uninterrupted_temporal_programs_created'])
        self.assertTrue(result['fixed_quantity_coverage'].loc[lambda d:d.reported_quantity.eq(2000.),'supported_states'].eq(0).all())

    def test_fixed_quantity_api_rejects_coerced_indices_and_bad_quantities(self):
        for indices in (np.array([.5]),np.array([0,0]),np.array([-1]),np.array([96])):
            with self.subTest(indices=indices),self.assertRaises(CostModelError):
                fixed_quantity_comparison(self.data,indices,self.fitted,(100.,))
        for quantities in ((True,),(0.,),(float('nan'),),(float('inf'),),('100',),(100.,100.)):
            with self.subTest(quantities=quantities),self.assertRaises(DataError):
                fixed_quantity_comparison(self.data,TEST[:2],self.fitted,quantities)

    def test_fixed_quantity_api_checks_fitted_curve_physics_before_scoring(self):
        for amplitude in (-100000.,float('inf')):
            malformed={**self.fitted,'models':{'bad':dict(kind='power',exponent=2.,amplitude=amplitude)}}
            with self.subTest(amplitude=amplitude),self.assertRaises(CostModelError):
                fixed_quantity_comparison(self.data,TEST[:2],malformed,(100.,))

    def test_configuration_does_not_coerce_strings_or_duplicate_quantities(self):
        for changes in [dict(quantities=[100.]),dict(quantities=('100',)),dict(quantities=(0.,)),
                dict(quantities=(100.,100.)),dict(train_per_day=True),dict(seed=-1)]:
            with self.subTest(changes=changes),self.assertRaises(DataError):AblationConfig(**changes).validate()


if __name__=='__main__':unittest.main()
