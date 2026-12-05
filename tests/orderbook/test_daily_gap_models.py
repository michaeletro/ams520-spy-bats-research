"""Synthetic software fixtures only; never empirical trading evidence."""
from dataclasses import replace
from pathlib import Path
import copy
import sys
import unittest
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'research/liquidity_aware_hedging'),str(ROOT/'tools'),str(Path(__file__).parent)]
from test_portfolio_acquisition import source_fixture
from orderbook import daily_gap_models as m
from orderbook import zero_price_purchasing as z
from orderbook.python_data import DataError
from orderbook.slope_strategy import StrategyError
CFG=m.base.AcquisitionConfig(quantity=200.,risk_bps=(0.,),fee_scenarios=(0.,))
MC=m.base.AcquisitionModelConfig(power_grid=(1.5,2.),boosting_candidates=((5,3,.1),(6,4,1.)),min_samples_leaf=2,threads=1)


class DailyGapModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=source_fixture(seconds=100)
        cls.strict=m.prepare_track_data(cls.source,'strict_history',CFG,MC)
        cls.snapshot=m.prepare_track_data(cls.source,'discrete_snapshot',CFG,MC)
        cls.schedule=m.choose_release_schedule(cls.snapshot)
        cls.release=cls.schedule['releases'][0]
        cls.fitted=m.fit_release(cls.snapshot,cls.release,protocol_sha256='0'*64)
        cls.old_data=z.build_zero_price_dataset(cls.source,CFG,MC)
        cls.old_fit=z.fit_zero_cost_models(cls.old_data,CFG,MC)
        cls.new_fit=m.fit_train_validation_only(cls.old_data,CFG,MC)

    def test_strict_preparation_matches_original_full_source_gates_and_values(self):
        self.assertEqual(set(self.strict['origins'].grid_id),set(self.old_data['origins'].grid_id))
        old=self.old_data['features'].set_index('grid_id')
        new=self.strict['features'].set_index('grid_id').reindex(old.index)
        self.assertEqual(set(new.index),set(old.index))
        columns=list(z.FEATURE_ARMS['slope_changes'])+['zero_price_L_bps']
        np.testing.assert_array_equal(new[columns].to_numpy(float),old[columns].to_numpy(float))
        roles={p:self.old_data['origins'].loc[self.old_data['origins'].partition.eq(p),'grid_id'].tolist()
               for p in ('train','validation','development_holdout')}
        prepared=m._surface_dataset(self.strict,roles)
        np.testing.assert_array_equal(prepared['L'],self.old_data['L'])
        np.testing.assert_array_equal(prepared['E'],self.old_data['E'])
        np.testing.assert_array_equal(prepared['zero_price_L'],self.old_data['zero_price_L'])

    def test_new_train_validation_fit_is_exactly_original_model_math(self):
        self.assertEqual(self.old_fit['metadata']['selected_settings'],self.new_fit['metadata']['selected_settings'])
        probe=self.old_data['features'].iloc[:7]
        one=z.predict_zero_cost_surfaces(self.old_fit,probe)
        two=z.predict_zero_cost_surfaces(self.new_fit,probe)
        for arm in z.FEATURE_ARMS:
            np.testing.assert_array_equal(self.old_fit['arms'][arm]['scaler_mean'],self.new_fit['arms'][arm]['scaler_mean'])
            np.testing.assert_array_equal(self.old_fit['arms'][arm]['scaler_span'],self.new_fit['arms'][arm]['scaler_span'])
            for field in ('L','powerE','flexE'):np.testing.assert_array_equal(one['arms'][arm][field],two['arms'][arm][field])

    def test_future_test_values_even_nonfinite_inputs_are_not_inspected(self):
        altered={key:(value.copy(deep=True) if isinstance(value,pd.DataFrame) else value.copy() if isinstance(value,np.ndarray) else value)
                 for key,value in self.old_data.items()}
        holdout=altered['label_rows'].partition.eq('development_holdout').to_numpy()
        for field in ('L','E','zero_price_L'):altered[field][holdout]=np.nan
        altered['forecast_inputs'].loc[holdout,list(z.FEATURE_ARMS['slope_changes'])]=np.nan
        fitted=m.fit_train_validation_only(altered,CFG,MC)
        self.assertEqual(fitted['metadata']['selected_settings'],self.new_fit['metadata']['selected_settings'])
        one=z.predict_zero_cost_surfaces(fitted,self.old_data['features'].iloc[:3])
        two=z.predict_zero_cost_surfaces(self.new_fit,self.old_data['features'].iloc[:3])
        for arm in z.FEATURE_ARMS:
            for field in ('L','powerE','flexE'):np.testing.assert_array_equal(one['arms'][arm][field],two['arms'][arm][field])

    def test_cold_release_never_requires_ten_future_test_origins(self):
        first=self.release
        self.assertGreaterEqual(first['train_origins'],30)
        self.assertEqual(first['validation_origins'],10)
        self.assertFalse(first['future_test_count_used_for_release'])
        scored=m.make_scoring_dataset(self.snapshot,self.fitted)
        self.assertLess(scored['scoring_gate']['test_origins'],10)
        self.assertEqual(scored['scoring_gate']['status'],'insufficient_test_origins')
        self.assertTrue(self.fitted['metadata']['fit_contract'].startswith('Causal TRAIN/VAL'))

    def test_sampling_only_uses_already_matured_pool_and_preserves_purges(self):
        first=self.release;asof=int(first['release_feature_start_us'])
        truncated=dict(self.snapshot)
        truncated['origin_candidates']=self.snapshot['origin_candidates'].loc[
            self.snapshot['origin_candidates'].label_us.map(int)<asof].copy()
        again=m.choose_release_schedule(truncated)['releases'][0]
        self.assertEqual(first['train_origin_ids'],again['train_origin_ids'])
        self.assertEqual(first['validation_origin_ids'],again['validation_origin_ids'])
        origin=self.snapshot['_origins']
        train=origin.loc[first['train_origin_ids']];val=origin.loc[first['validation_origin_ids']]
        self.assertLess(max(train.label_us.map(int)),min(val.feature_start_us.map(int)))
        self.assertLess(max(val.label_us.map(int)),asof)
        audit=self.schedule['candidate_audit']
        self.assertTrue(audit[audit.release_id.eq(first['release_id'])].label_us.map(int).lt(asof).all())

    def test_midpoint_strata_are_exact_bounded_and_not_endpoint_quantiles(self):
        frame=pd.DataFrame(dict(grid_id=[str(i) for i in range(401)],decision_us=[str(i) for i in range(401)]))
        selected=m.chronological_strata(frame,200)
        expected=((2*np.arange(200)+1)*401)//400
        self.assertEqual(selected.grid_id.map(int).tolist(),expected.tolist())
        self.assertEqual(len(selected),200)
        self.assertEqual(selected.grid_id.nunique(),200)
        with self.assertRaises(DataError):m.chronological_strata(frame,201)

    def test_generation_only_barrier_is_explicit_and_only_snapshot_history_crosses(self):
        source=self.source.copy();sid=source.session_id.eq('1');tail=sid&(source.index>=15)
        source.loc[tail,'generation']='2';source.loc[tail,'episode_id']='1:2'
        strict=m.prepare_track_data(source,'strict_history',CFG,MC)
        snapshot=m.prepare_track_data(source,'discrete_snapshot',CFG,MC)
        gid=source.iloc[18].grid_id
        self.assertNotIn(gid,set(strict['features'].grid_id))
        row=snapshot['_features'].loc[gid]
        self.assertFalse(row.strict_history_eligible)
        self.assertEqual(row.native_generation_barrier_edges_in_history,1)
        for lag in z.DELTA_LAGS:
            previous=source.iloc[18-lag]
            for name in z.ab.REMOVED_SLOPE_FEATURES[:-1]:
                self.assertEqual(row[f'delta_{name}_lag{lag}s'],row[name]-previous[name])
        self.assertFalse(any('barrier' in name for values in z.FEATURE_ARMS.values() for name in values))

    def test_snapshot_never_bridges_epoch_run_or_episode_only_boundary(self):
        for field,value in [('epoch','2'),('run_id','new-run'),('episode_id','1:2')]:
            source=self.source.copy();tail=source.session_id.eq('1')&(source.index>=15)
            source.loc[tail,field]=value
            if field=='epoch':source.loc[tail,'episode_id']='1:2'
            with self.subTest(field=field):
                data=m.prepare_track_data(source,'discrete_snapshot',CFG,MC)
                self.assertNotIn(source.iloc[18].grid_id,set(data['features'].grid_id))

    def test_invalid_sample_and_source_clock_raw_age_gates_are_not_ignored(self):
        source=self.source.copy();source.loc[15,'valid']=False;source.loc[15,'quality']='crossed_book';source.loc[15,'episode_id']=''
        source.loc[source.session_id.eq('1')&(source.index>=16),'episode_id']='1:2'
        data=m.prepare_track_data(source,'discrete_snapshot',CFG,MC)
        self.assertNotIn(source.iloc[18].grid_id,set(data['features'].grid_id))
        for field,value in [('clock_qualified',False),('raw_watermarks_match',False),('source','mock')]:
            changed=self.source.copy();changed.loc[15,field]=value
            with self.subTest(field=field),self.assertRaises((DataError,StrategyError)):
                m.prepare_track_data(changed,'discrete_snapshot',CFG,MC)
        aged=self.source.copy();aged['ask_side_age_s']=0.;aged.loc[15,'ask_side_age_s']=5.01
        with self.assertRaises(DataError):m.prepare_track_data(aged,'discrete_snapshot',CFG,MC)
        with self.assertRaises((DataError,StrategyError)):m.prepare_track_data(self.source.drop(index=15),'discrete_snapshot',CFG,MC)

    def test_zero_price_halfspread_arms_and_no_gap_predictors(self):
        self.assertEqual({a:len(v) for a,v in z.FEATURE_ARMS.items()},dict(no_slopes=14,slopes=19,slope_changes=34))
        probe=self.snapshot['features'].iloc[-4:]
        pred=z.predict_zero_cost_surfaces(self.fitted,probe)
        expected=np.repeat(probe.zero_price_L_bps.to_numpy(float)[:,None],10,axis=1)
        self.assertTrue((expected>0).all());np.testing.assert_array_equal(pred['L'],expected)
        self.assertEqual(self.fitted['metadata']['fitted_price_models'],0)
        self.assertFalse(self.snapshot['gap_diagnostics_are_predictors'])

    def test_provider_requires_virtual_fit_finish_before_entire_current_history(self):
        feature=self.snapshot['features'].iloc[-1];row=self.snapshot['_rows'][feature.grid_id]
        fitted=copy.deepcopy(self.fitted)
        fitted['metadata']['virtual_fit_finished_us']=str(feature.feature_start_us)
        provider=m.forecast_provider({('discrete_snapshot',200.):self.snapshot},{('discrete_snapshot',200.):[fitted]})
        missing=provider(row,track='discrete_snapshot',quantity=200.)
        self.assertFalse(missing['available']);self.assertTrue(missing['model_available'])
        fitted['metadata']['virtual_fit_finished_us']=str(int(feature.feature_start_us)-1)
        provider=m.forecast_provider({('discrete_snapshot',200.):self.snapshot},{('discrete_snapshot',200.):[fitted]})
        available=provider(row,track='discrete_snapshot',quantity=200.)
        self.assertTrue(available['available']);self.assertEqual(set(available['arms']),set(z.FEATURE_ARMS))
        for arm in available['arms'].values():
            for values in arm.values():self.assertEqual(values.shape,(10,21));self.assertFalse(values.flags.writeable)

    def test_missing_history_and_warmup_are_common_fallbacks(self):
        provider=m.forecast_provider({('discrete_snapshot',200.):self.snapshot},{('discrete_snapshot',200.):[self.fitted]})
        first=self.source.iloc[0].to_dict();early=provider(first,track='discrete_snapshot',quantity=200.)
        self.assertFalse(early['available']);self.assertEqual(early['evaluation_role'],'pre_model_warmup')
        later=self.source[self.source.session_id.eq('3')].iloc[0].to_dict()
        late=provider(later,track='discrete_snapshot',quantity=200.)
        self.assertFalse(late['available']);self.assertTrue(late['model_available']);self.assertFalse(late['feature_available'])
        self.assertEqual(late['evaluation_role'],'model_available_feature_fallback')

    def test_fit_requires_protocol_target_and_role_integrity(self):
        with self.assertRaises(DataError):m.fit_release(self.snapshot,self.release,protocol_sha256='unfrozen')
        bad=dict(self.release,quantity=100.)
        with self.assertRaises(DataError):m.fit_release(self.snapshot,bad,protocol_sha256='0'*64)
        bad=dict(self.release,validation_origin_ids=self.release['train_origin_ids'][:10])
        with self.assertRaises(DataError):m.make_release_dataset(self.snapshot,bad)
        self.assertTrue(self.snapshot['labels_lazy'])
        self.assertNotIn('E',self.snapshot)

    def test_virtual_finish_includes_measured_fitting_time_and_train_regimes_only(self):
        meta=self.fitted['metadata'];cutoff=int(meta['availability_label_us'])
        self.assertGreater(int(meta['virtual_fit_finished_us']),cutoff)
        self.assertGreater(meta['fit_elapsed_seconds'],0)
        calibration=meta['slope_regime_calibration']
        values=self.snapshot['_features'].loc[self.release['train_origin_ids'],'ask_slope_quantity_bps_per_1000'].to_numpy(float)
        low,high=np.quantile(values,[1/3,2/3])
        self.assertEqual(calibration['low_cut'],low);self.assertEqual(calibration['high_cut'],high)
        self.assertFalse(calibration['predictor'])

    def test_execution_cohort_cannot_drive_causal_refit_selection(self):
        with self.assertRaises(DataError):
            m.choose_release_schedule(self.snapshot,self.snapshot['features'].iloc[::2])

if __name__=='__main__':unittest.main()
