"""Software fixtures only; synthetic inputs are never empirical evidence."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'research/liquidity_aware_hedging'), str(ROOT / 'tools'), str(Path(__file__).parent)]
from test_portfolio_acquisition import source_fixture, program_fixture
from orderbook import portfolio_acquisition as base
from orderbook import zero_price_purchasing as z
from orderbook.python_data import DataError
from orderbook.slope_strategy import StrategyError

CFG = base.AcquisitionConfig(quantity=200., risk_bps=(0.,), fee_scenarios=(0.,))
MC = base.AcquisitionModelConfig(power_grid=(1.5, 2.), boosting_candidates=((5, 3, .1), (6, 4, 1.)),
                                 min_samples_leaf=2, threads=1)


class ZeroPricePurchasingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = source_fixture(seconds=70)
        cls.data = z.build_zero_price_dataset(cls.source, CFG, MC)
        cls.fitted = z.fit_zero_cost_models(cls.data, CFG, MC)
        cls.study = z.run_zero_price_purchasing(cls.source, targets=(200.,), base_config=CFG,
            model_config=MC, recorded_dates=tuple(sorted(set(cls.source.day) | {'2026-10-01'})))

    def test_three_nested_input_contracts_and_no_price_model(self):
        self.assertEqual({name: len(v) for name, v in z.FEATURE_ARMS.items()},
                         dict(no_slopes=14, slopes=19, slope_changes=34))
        self.assertFalse(any('slope' in n or 'regime' in n for n in z.FEATURE_ARMS['no_slopes']))
        self.assertEqual(self.fitted['metadata']['fitted_price_models'], 0)
        self.assertFalse(any('L_model' in model for model in self.fitted['arms'].values()))
        self.assertEqual(len(z.POLICIES), 9)
        self.assertEqual(len(z.CONTRASTS), 14)

    def test_changes_use_original_ten_second_prefix_not_prior_feature_rows(self):
        features = self.data['features']; raw = self.source.set_index('grid_id')
        first = features.iloc[0]
        earliest = self.source[self.source.session_id.eq(first.session_id)].iloc[0]
        self.assertEqual(int(first.decision_ns) - int(earliest.decision_ns), 10_000_000_000)
        self.assertNotIn(earliest.grid_id, set(features.grid_id))
        lookup = {(r.session_id, int(r.decision_ns)): r for r in self.source.itertuples()}
        for lag in z.DELTA_LAGS:
            previous = lookup[(first.session_id, int(first.decision_ns) - lag * 1_000_000_000)]
            for name in z.ab.REMOVED_SLOPE_FEATURES[:-1]:
                self.assertAlmostEqual(first[f'delta_{name}_lag{lag}s'], first[name] - getattr(previous, name))

    def test_zero_expected_movement_retains_current_spread_in_every_arm(self):
        probe = self.data['features'].iloc[:4]
        prediction = z.predict_zero_cost_surfaces(self.fitted, probe, [1, 5, 10])
        expected = np.repeat(probe.zero_price_L_bps.to_numpy(float)[:, None], 3, axis=1)
        self.assertTrue((expected > 0).all())
        np.testing.assert_array_equal(prediction['L'], expected)
        for arm in z.FEATURE_ARMS:
            np.testing.assert_array_equal(prediction['arms'][arm]['L'], expected)

    def test_frozen_no_slope_predictor_ignores_removed_levels_and_changes(self):
        probe = self.data['features'].iloc[:4].copy(); changed = probe.copy()
        for name in set(z.FEATURE_ARMS['slope_changes']) - set(z.FEATURE_ARMS['no_slopes']):
            changed[name] = np.arange(len(changed)) * 1000 + 99.
        one = z.predict_zero_cost_surfaces(self.fitted, probe)['arms']['no_slopes']
        two = z.predict_zero_cost_surfaces(self.fitted, changed)['arms']['no_slopes']
        for name in ('L', 'powerE', 'flexE'): np.testing.assert_array_equal(one[name], two[name])

    def test_training_scalers_and_shared_validation_capacity(self):
        mask = self.data['label_rows'].partition.eq('train').to_numpy()
        for arm, columns in z.FEATURE_ARMS.items():
            model = self.fitted['arms'][arm]
            raw = self.data['forecast_inputs'][list(columns) + ['horizon_seconds']].to_numpy(float)
            raw[:, -1] /= 10
            np.testing.assert_array_equal(model['scaler_mean'], raw[mask].mean(axis=0))
        chosen = self.fitted['candidate_scores'].loc[lambda d: d.selected]
        for family in ('power', 'flex'):
            rows = chosen[chosen.component.eq(family)]
            self.assertEqual(set(rows.arm), set(z.FEATURE_ARMS)); self.assertEqual(rows.candidate.nunique(), 1)
            params = [self.fitted['arms'][arm]['E_models'][family] for arm in z.FEATURE_ARMS]
            self.assertEqual(len({m['exponent'] for m in params}), 1)
            self.assertEqual(len({m['estimator'].get_params()['max_iter'] for m in params}), 1)

    def test_test_labels_cannot_fit_or_select_cost_models(self):
        data = {name: value.copy() if isinstance(value, np.ndarray) else value for name, value in self.data.items()}
        test = self.data['label_rows'].partition.eq('development_holdout').to_numpy()
        data['L'][test] += 1000.; data['E'][test] += 1000. * data['u'] ** 2
        model = z.fit_zero_cost_models(data, CFG, MC)
        self.assertEqual(model['metadata']['selected_settings'], self.fitted['metadata']['selected_settings'])
        probe = self.data['features'].iloc[:5]
        one = z.predict_zero_cost_surfaces(self.fitted, probe); two = z.predict_zero_cost_surfaces(model, probe)
        for arm in z.FEATURE_ARMS:
            for name in ('L', 'powerE', 'flexE'): np.testing.assert_array_equal(one['arms'][arm][name], two['arms'][arm][name])

    def test_protocol_and_quantity_checks_cannot_be_relaxed(self):
        for cfg in [replace(CFG, deadline_seconds=9, forecast_seconds=9), replace(CFG, max_child_quantity=50.),
                    replace(CFG, max_depth_fraction=.1)]:
            with self.subTest(cfg=cfg), self.assertRaises(DataError): z.build_zero_price_dataset(self.source, cfg, MC)
        with self.assertRaises(DataError): z.fit_zero_cost_models(self.data, CFG, replace(MC, min_train_origins=2))
        with self.assertRaises(DataError): z.fit_zero_cost_models(self.data, replace(CFG, quantity=100.), MC)

    def test_original_source_clock_epoch_and_raw_barriers_remain(self):
        for field, value in [('clock_qualified', False), ('raw_watermarks_match', False), ('source', 'synthetic'),
                             ('epoch', '2'), ('generation', '2')]:
            bad = self.source.copy(); bad.loc[15, field] = value
            with self.subTest(field=field), self.assertRaises((DataError, StrategyError)):
                z.build_zero_price_dataset(bad, CFG, MC)

    def test_current_ladder_reference_is_exact_convex_and_quantity_specific(self):
        row = self.source.iloc[15]
        L, E = z.current_surface(row, 200., self.data['u'])
        self.assertAlmostEqual(L, float(row.spread_bps) / 2, places=8)
        self.assertEqual(E[0], 0.)
        self.assertTrue((np.diff(np.diff(E) / np.diff(self.data['u'])) >= -1e-8).all())
        with self.assertRaises(DataError): z.current_surface(row, 1001., self.data['u'])

    def test_waiting_integrals_reconcile_to_known_fill_schedule(self):
        rows, features, _ = program_fixture()
        cfg = replace(CFG, quantity=100.)
        outcome, decisions, fills = base.simulate_acquisition_program(rows, 'fastest_feasible', cfg, features)
        result = z.waiting_exposures(rows, fills, outcome)
        self.assertEqual(result['completion_time_seconds'], 4.)
        self.assertEqual(result['fill_weighted_wait_seconds'], 2.5)
        self.assertEqual(result['unfilled_quantity_seconds'], 250.)
        self.assertEqual(result['unfilled_squared_quantity_seconds'], 18750.)
        self.assertEqual(result['held_quantity_seconds'], 750.)
        self.assertEqual(result['target_wait_area_seconds'], 2.5)

    def test_full_programs_share_nine_policies_and_zero_price_surfaces(self):
        tables = self.study['tables']; programs = tables['programs']
        self.assertEqual(set(programs.policy), set(z.POLICIES))
        self.assertEqual(set(tables['day_coverage'].day), set(self.source.day) | {'2026-10-01'})
        self.assertFalse(self.study['parameters']['original_quality_checks_changed'])
        self.assertTrue(programs.price_forecast_expected_change_bps.eq(0).all())
        self.assertTrue(tables['zero_price_controller_surfaces'].expected_price_change_bps.eq(0).all())
        grouped = programs.groupby(['target_quantity', 'fold_id', 'partition', 'risk_bps', 'fee_per_child', 'program_id'])
        self.assertTrue(grouped.policy.nunique().eq(9).all())
        self.assertTrue(programs.completed.all())
        completed = programs[programs.completed]
        np.testing.assert_allclose(completed.target_wait_area_seconds, completed.fill_weighted_wait_seconds, atol=1e-10)
        np.testing.assert_allclose(programs.unfilled_quantity_seconds + programs.held_quantity_seconds,
                                   programs.target_quantity * 10, atol=1e-10)
        self.assertTrue(programs[['feature_start_ns', 'start_ns', 'deadline_ns']].notna().all().all())


if __name__ == '__main__': unittest.main()
