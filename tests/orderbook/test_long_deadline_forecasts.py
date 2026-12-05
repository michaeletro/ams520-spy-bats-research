"""Synthetic software parity fixtures; no empirical purchasing conclusions."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/liquidity_aware_hedging'), str(ROOT/'tools'), str(Path(__file__).parent)]
from test_portfolio_acquisition import source_fixture
from orderbook import daily_gap_models as models
from orderbook import long_deadline_forecasts as cache
from orderbook.python_data import DataError


class LongDeadlineForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = source_fixture(seconds=100)
        cfg = models.base.AcquisitionConfig(quantity=200., risk_bps=(0.,), fee_scenarios=(0.,))
        mc = models.base.AcquisitionModelConfig(power_grid=(1.5,),
            boosting_candidates=((4,3,.1),), min_samples_leaf=2, threads=1)
        cls.data = {('strict_history',200.): models.prepare_track_data(source,'strict_history',cfg,mc),
                    ('discrete_snapshot',200.): models.prepare_track_data(source,'discrete_snapshot',cfg,mc)}
        snapshot = cls.data[('discrete_snapshot',200.)]
        release = models.choose_release_schedule(snapshot)['releases'][0]
        fitted = models.fit_release(snapshot, release, protocol_sha256='0'*64)
        cls.fitted = {key:[copy.deepcopy(fitted)] for key in cls.data}
        cls.rows = [dict(row) for row in snapshot['_rows'].values()]
        cls.reference = staticmethod(models.forecast_provider(cls.data,cls.fitted))
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)/'cache'
        cls.saved = cache.write_forecast_cache(cls.data,cls.fitted,cls.rows,cls.folder,
            protocol_sha256='1'*64,source_identity={'synthetic_fixture':True},batch_size=7)
        cls.cached = cache.FrozenForecastCache(cls.folder,
            expected_manifest_sha256=cls.saved['manifest_sha256'],protocol_sha256='1'*64)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_batched_metadata_and_curves_match_original_current_provider(self):
        available=unavailable=0
        for track,_ in self.data:
            for row in self.rows:
                old=self.reference(row,track=track,quantity=200.)
                new=self.cached(row,track=track,quantity=200.)
                self.assertEqual({k:v for k,v in old.items() if k not in ('u','arms')},
                                 {k:v for k,v in new.items() if k not in ('u','arms')})
                if old['available']:
                    available+=1
                    np.testing.assert_array_equal(old['u'],new['u'])
                    for arm in cache.ARMS:
                        for kind in cache.KINDS:
                            np.testing.assert_allclose(old['arms'][arm][kind],new['arms'][arm][kind],rtol=1e-13,atol=1e-13)
                else:unavailable+=1
        self.assertGreater(available,0);self.assertGreater(unavailable,0)

    def test_gate_has_original_metadata_without_curve_materialization(self):
        for row in self.rows[::17]:
            old=self.reference(row,track='strict_history',quantity=200.)
            new=self.cached.gate(row,track='strict_history',quantity=200.)
            self.assertEqual({k:v for k,v in old.items() if k not in ('u','arms')},new)
            self.assertNotIn('arms',new)

    def test_returned_arrays_are_read_only_and_metadata_copies_do_not_mutate_cache(self):
        row=next(r for r in self.rows if self.reference(r,track='strict_history',quantity=200.)['available'])
        one=self.cached(row,track='strict_history',quantity=200.)
        with self.assertRaises(ValueError):one['u'][0]=2
        with self.assertRaises(ValueError):one['arms']['slopes']['powerE'][0,0]=2
        one['reason']='changed'
        self.assertNotEqual(self.cached.gate(row,track='strict_history',quantity=200.)['reason'],'changed')

    def test_current_source_identity_mutation_and_outside_universe_fail_closed(self):
        for field in ('session_id','decision_us','decision_ns','run_id','epoch'):
            row=self.rows[-1].copy();row[field]='999999999999999'
            with self.subTest(field=field),self.assertRaises(DataError):
                self.cached(row,track='strict_history',quantity=200.)
        row=self.rows[-1].copy();row['grid_id']='unregistered'
        with self.assertRaises(DataError):self.cached(row,track='strict_history',quantity=200.)

    def test_unregistered_track_quantity_retains_original_unavailable_semantics(self):
        for track,quantity in [('missing',200.),('strict_history',250.)]:
            self.assertEqual(self.reference(self.rows[-1],track=track,quantity=quantity),
                             self.cached(self.rows[-1],track=track,quantity=quantity))
        provider=cache.forecast_provider([self.cached])
        self.assertEqual(provider(self.rows[-1],track='strict_history',quantity=250.)['reason'],'track_quantity_unavailable')

    def test_strict_release_and_fit_history_boundaries_equal_original_gate(self):
        data=self.data[('strict_history',200.)]
        feature=data['features'].iloc[-1];row=data['_rows'][feature.grid_id]
        for field,value in [('availability_label_us',str(feature.feature_start_us)),
                            ('virtual_fit_finished_us',str(feature.feature_start_us)),
                            ('release_decision_us',str(int(row['decision_us'])+1))]:
            fitted=copy.deepcopy(self.fitted[('strict_history',200.)][0]);fitted['metadata'][field]=value
            old=models.forecast_provider({('strict_history',200.):data},{('strict_history',200.):[fitted]})(row,track='strict_history',quantity=200.)
            _,_,new=cache.release_gate(data,[fitted],row,track='strict_history',quantity=200.)
            self.assertEqual(old,new);self.assertFalse(new['available'])

    def test_unavailable_only_cache_preserves_model_and_feature_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'none'
            cache.write_forecast_cache(self.data,{},self.rows[:4],folder,protocol_sha256='1'*64)
            frozen=cache.FrozenForecastCache(folder,protocol_sha256='1'*64)
            old=models.forecast_provider(self.data,{})
            for row in self.rows[:4]:
                self.assertEqual(old(row,track='strict_history',quantity=200.),frozen(row,track='strict_history',quantity=200.))

    def test_prediction_batches_respect_requested_bound_and_original_node_guard(self):
        for track,summary in self.saved['manifest']['tracks'].items():
            expected=sum((n+6)//7 for n in summary['release_available_counts'].values())
            self.assertEqual(summary['prediction_batches'],expected)
            self.assertLessEqual(512*10*21,1_000_000)
        with self.assertRaises(DataError):cache.write_forecast_cache(self.data,self.fitted,self.rows,'unused',protocol_sha256='1'*64,batch_size=513)

    def test_tampered_cache_and_pinned_protocol_are_rejected(self):
        with self.assertRaises(DataError):cache.FrozenForecastCache(self.folder,expected_manifest_sha256='f'*64)
        with self.assertRaises(DataError):cache.FrozenForecastCache(self.folder,protocol_sha256='f'*64)
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            folder=Path(tmp)/'copy';shutil.copytree(self.folder,folder)
            with (folder/'strict_history/u.npy').open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(DataError):cache.FrozenForecastCache(folder)

    def test_duplicate_identity_bad_clock_and_overwrite_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            row=self.rows[0].copy();row['session_id']='different'
            with self.assertRaises(DataError):cache.write_forecast_cache(self.data,self.fitted,[self.rows[0],row],Path(tmp)/'collision',protocol_sha256='1'*64)
            row=self.rows[0].copy();row['decision_us']=float(row['decision_us'])
            with self.assertRaises(DataError):cache.write_forecast_cache(self.data,self.fitted,[row],Path(tmp)/'clock',protocol_sha256='1'*64)
        with self.assertRaises(FileExistsError):cache.write_forecast_cache(self.data,self.fitted,self.rows,self.folder,protocol_sha256='1'*64)

    def test_shuffled_source_points_preserve_prediction_identity_and_no_future_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=self.rows[::13][::-1]
            folder=Path(tmp)/'shuffled'
            cache.write_forecast_cache(self.data,self.fitted,rows,folder,protocol_sha256='1'*64,batch_size=2)
            frozen=cache.FrozenForecastCache(folder)
            for row in rows:
                old=self.reference(row,track='discrete_snapshot',quantity=200.)
                new=frozen(row,track='discrete_snapshot',quantity=200.)
                self.assertEqual(old['available'],new['available'])
                if new['available']:
                    np.testing.assert_allclose(old['arms']['slope_changes']['flexE'],new['arms']['slope_changes']['flexE'],rtol=1e-13,atol=1e-13)


if __name__=='__main__':unittest.main()
