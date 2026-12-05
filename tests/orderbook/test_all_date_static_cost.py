"""Software chronology checks, not empirical market evidence."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/liquidity_aware_hedging'), str(ROOT/'tools'), str(Path(__file__).parent)]
from orderbook.all_date_static_cost import static_date_folds, aggregate_static_metrics, run_static_dataset
from orderbook.cost_curve_models import CostModelConfig
from orderbook.python_data import DataError
from test_cost_slope_ablation import fixture


def dates_with_counts(counts):
    return pd.DataFrame([dict(day=f'2026-10-{i+1:02}', grid_id=f'{i}:{j}')
        for i, n in enumerate(counts) for j in range(n)])


class ExpandingStaticTests(unittest.TestCase):
    def test_whole_date_expansion_uses_only_earlier_train_validation(self):
        states = dates_with_counts([20, 20, 12, 30, 25, 40])
        folds, _ = static_date_folds(states)
        self.assertEqual(len(folds), 3)
        self.assertEqual(folds[0][1], dict(train=('2026-10-01','2026-10-02'),
            validation=('2026-10-03',), test=('2026-10-04',)))
        self.assertEqual(folds[1][1]['train'], ('2026-10-01','2026-10-02','2026-10-03'))
        self.assertEqual(folds[1][1]['validation'], ('2026-10-04',))
        seen = []
        for _, split in folds:
            self.assertLess(max(split['train']), min(split['validation']))
            self.assertLess(max(split['validation']), min(split['test']))
            seen.extend(split['test'])
        self.assertEqual(len(seen), len(set(seen)))

    def test_sparse_dates_are_blocked_without_dropping_or_lowering_minimum(self):
        folds, audit = static_date_folds(dates_with_counts([20,20,4,6,3,8]))
        self.assertEqual(len(folds), 1)
        self.assertEqual(folds[0][1]['validation'], ('2026-10-03','2026-10-04'))
        self.assertEqual(folds[0][1]['test'], ('2026-10-05','2026-10-06'))
        self.assertEqual(audit.iloc[0].test_states, 11)

    def test_trailing_undersized_test_is_audited_and_not_fitted(self):
        folds, audit = static_date_folds(dates_with_counts([20,20,10,10,3]))
        self.assertEqual(len(folds), 1)
        self.assertEqual(audit.iloc[-1].reason, 'insufficient_remaining_test')
        self.assertEqual(audit.iloc[-1].test_states, 3)

    def test_warmup_does_not_shrink_when_data_is_insufficient(self):
        folds, audit = static_date_folds(dates_with_counts([10,10,10]))
        self.assertFalse(folds)
        self.assertEqual(audit.iloc[-1].reason, 'insufficient_validation')
        folds, audit = static_date_folds(dates_with_counts([20]))
        self.assertFalse(folds)
        self.assertEqual(audit.iloc[0].reason, 'insufficient_train')

    def test_duplicate_ids_and_noncanonical_dates_fail(self):
        states = dates_with_counts([20,20,10,10])
        states.loc[1, 'grid_id'] = states.loc[0, 'grid_id']
        with self.assertRaises(DataError): static_date_folds(states)
        states = dates_with_counts([20,20,10,10]); states.loc[0,'day']='10-01-2026'
        with self.assertRaises(DataError): static_date_folds(states)

    def test_pooled_rmse_uses_equal_date_mse_not_average_rmse_or_row_mass(self):
        daily = pd.DataFrame([dict(model='m',date_or_regime='2026-10-01',states=1,size_points=2,
            rmse_average_cost_bps=1.,mae_average_cost_bps=1.,bias_average_cost_bps=1.,rmse_normalized_total_cost=1.),
            dict(model='m',date_or_regime='2026-10-02',states=100,size_points=2,
            rmse_average_cost_bps=3.,mae_average_cost_bps=3.,bias_average_cost_bps=3.,rmse_normalized_total_cost=3.)])
        result=aggregate_static_metrics(daily).iloc[0]
        self.assertAlmostEqual(result.rmse_average_cost_bps,np.sqrt(5))
        self.assertEqual(result.states,101)
        with self.assertRaises(DataError): aggregate_static_metrics(pd.concat([daily,daily.iloc[:1]]))

    def test_real_fit_wrapper_keeps_all_seven_shared_capacity_arms_and_sources(self):
        data=fixture()
        # The real source builder supplies no precomputed regime column.
        data['states'] = data['states'].drop(columns='slope_regime')
        cfg=CostModelConfig(power_grid=(2.,),boosting_candidates=((5,3,1.),), min_samples_leaf=2)
        result=run_static_dataset(data,model_config=cfg)
        self.assertEqual(result['parameters']['test_state_count'],24)
        self.assertEqual(len(result['models']),1)
        fitted=next(iter(result['models'].values()))
        self.assertEqual(len(fitted['feature_arms']),7)
        self.assertEqual(len(result['tables']['metrics_by_date']),18)
        self.assertFalse(result['parameters']['original_quality_rules_changed'])
        self.assertTrue(result['tables']['test_states'].grid_id.is_unique)
        self.assertNotIn('slope_regime', data['states'])
        np.testing.assert_array_equal(data['states'].grid_id,fixture()['states'].grid_id)


if __name__ == '__main__': unittest.main()
