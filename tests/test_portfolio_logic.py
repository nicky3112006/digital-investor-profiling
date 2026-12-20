import unittest

import numpy as np

from portfolio_logic import (
    calculate_rebalance_plan,
    estimate_rebalance_impact,
    optimize_portfolio_with_returns,
    risk_aversion_from_score,
)


class RiskAversionTests(unittest.TestCase):
    def test_score_maps_to_specification_range(self):
        self.assertEqual(risk_aversion_from_score(0), 10.0)
        self.assertEqual(risk_aversion_from_score(100), 1.0)
        self.assertEqual(risk_aversion_from_score(-20), 10.0)
        self.assertEqual(risk_aversion_from_score(120), 1.0)


class PortfolioOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.mean_returns = np.array([0.04, 0.08, 0.12])
        self.covariance = np.diag([0.02, 0.03, 0.05])
        self.reference = np.array([1 / 3, 1 / 3, 1 / 3])

    def test_solution_obeys_weight_cap_and_turnover_budget(self):
        weights, _, _ = optimize_portfolio_with_returns(
            self.mean_returns,
            65,
            self.covariance,
            max_asset_weight=0.5,
            reference_weights=self.reference,
            turnover_budget=0.4,
        )
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=7)
        self.assertTrue(np.all(weights >= 0))
        self.assertTrue(np.all(weights <= 0.5 + 1e-7))
        self.assertLessEqual(
            float(np.abs(weights - self.reference).sum()), 0.4 + 1e-6
        )

    def test_rejects_infeasible_concentration_cap(self):
        with self.assertRaises(ValueError):
            optimize_portfolio_with_returns(
                self.mean_returns,
                50,
                self.covariance,
                max_asset_weight=0.3,
            )


class RebalanceTests(unittest.TestCase):
    def test_threshold_only_triggers_after_drift_exceeds_band(self):
        current = [0.50, 0.30, 0.20]
        target = [0.45, 0.35, 0.20]
        plan = calculate_rebalance_plan(current, target, "閥值", threshold=0.05)
        self.assertFalse(plan["triggered"])

        target[0] = 0.44
        target[1] = 0.36
        plan = calculate_rebalance_plan(current, target, "閥值", threshold=0.05)
        self.assertTrue(plan["triggered"])

    def test_cash_flow_buys_only_underweight_assets(self):
        plan = calculate_rebalance_plan(
            [0.6, 0.3, 0.1],
            [0.4, 0.4, 0.2],
            "現金流",
            cash_flow=1000,
            portfolio_value=10000,
        )
        self.assertTrue(plan["triggered"])
        self.assertTrue(np.all(plan["recommended"] >= 0))
        self.assertAlmostEqual(float(plan["recommended"].sum()), 1000.0)
        self.assertEqual(float(plan["recommended"][0]), 0.0)

    def test_periodic_rebalance_respects_review_flag(self):
        plan = calculate_rebalance_plan(
            [0.7, 0.3], [0.4, 0.6], "定期", review_due=False
        )
        self.assertFalse(plan["triggered"])
        self.assertTrue(np.all(plan["recommended"] == 0))

    def test_rebalance_impact_estimates_cost_and_risk(self):
        impact = estimate_rebalance_impact(
            [0.6, 0.4],
            [-1000, 1000],
            [0.08, 0.03],
            np.diag([0.04, 0.01]),
            portfolio_value=10000,
            cost_bps=10,
        )
        self.assertAlmostEqual(impact["transaction_cost"], 2.0)
        self.assertAlmostEqual(float(impact["after_weights"].sum()), 1.0)
        self.assertLess(impact["after_volatility"], impact["before_volatility"])


if __name__ == "__main__":
    unittest.main()
