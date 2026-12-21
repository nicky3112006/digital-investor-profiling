import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from market_analysis import (
    buy_and_hold_backtest,
    chronological_split,
    equity_scenario_result,
    historical_worst_window,
    load_excel_market_data,
    market_cap_reference_weights,
)


class MarketAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workbook_path = Path(self.temp_dir.name) / "market.xlsx"
        self.assets = ["Asset A", "Asset B"]
        self.dates = pd.date_range("2020-01-01", periods=100, freq="B")
        with pd.ExcelWriter(self.workbook_path, engine="openpyxl") as writer:
            for index, asset in enumerate(self.assets):
                prices = np.arange(100, 200, dtype=float) + index * 10
                frame = pd.DataFrame({
                    "證券代碼": ["A" if index == 0 else "B"] * len(self.dates),
                    "年月日": self.dates.strftime("%Y%m%d").astype(int),
                    "收盤價(元)": prices,
                    "市值(百萬元)": [1000 * (index + 1)] * len(self.dates),
                    "報酬率％": np.r_[0.0, np.repeat(1.0, len(self.dates) - 1)],
                })
                frame.to_excel(writer, sheet_name=asset, index=False)
            pd.DataFrame({
                "年月日": self.dates.strftime("%Y%m%d").astype(int),
                "無風險利率": [1.0] * len(self.dates),
                "市場風險溢酬": [0.1] * len(self.dates),
            }).to_excel(writer, sheet_name="利率", index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_workbook_schema_and_reports_dates(self):
        prices, market_values, returns, rates, diagnostics = load_excel_market_data(
            self.workbook_path, self.assets
        )
        self.assertEqual(list(prices.columns), self.assets)
        self.assertEqual(list(market_values.columns), self.assets)
        self.assertEqual(returns.iloc[1, 0], 0.01)
        self.assertEqual(len(rates), 100)
        self.assertTrue(diagnostics["date_sets_identical"])
        self.assertTrue(diagnostics["rate_dates_match_assets"])

    def test_missing_market_value_column_is_named_in_error(self):
        broken_path = Path(self.temp_dir.name) / "broken.xlsx"
        with pd.ExcelWriter(broken_path, engine="openpyxl") as writer:
            for asset in self.assets:
                pd.DataFrame({
                    "證券代碼": ["A", "A"],
                    "年月日": [20200101, 20200102],
                    "收盤價(元)": [10, 11],
                    "報酬率％": [0, 10],
                }).to_excel(writer, sheet_name=asset, index=False)
            pd.DataFrame({
                "年月日": [20200101, 20200102],
                "無風險利率": [1, 1],
                "市場風險溢酬": [0, 0],
            }).to_excel(writer, sheet_name="利率", index=False)
        with self.assertRaisesRegex(ValueError, "市值\\(百萬元\\)"):
            load_excel_market_data(broken_path, self.assets)

    def test_chronological_split_keeps_training_before_test(self):
        prices, _, returns, _, _ = load_excel_market_data(
            self.workbook_path, self.assets
        )
        split = chronological_split(prices, returns, train_fraction=0.70)
        self.assertEqual(split["split_index"], 70)
        self.assertLess(split["train_returns"].index.max(), split["test_returns"].index.min())
        self.assertEqual(len(split["train_returns"]), 69)
        self.assertEqual(len(split["test_returns"]), 30)

    def test_market_cap_weights_use_given_date_and_sum_to_one(self):
        _, market_values, _, _, _ = load_excel_market_data(
            self.workbook_path, self.assets
        )
        weights = market_cap_reference_weights(market_values, self.dates[0])
        np.testing.assert_allclose(weights, [1 / 3, 2 / 3])
        self.assertAlmostEqual(float(weights.sum()), 1.0)

    def test_buy_and_hold_metrics_include_cost_and_out_of_sample_dates(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        returns = pd.DataFrame(
            {"Asset A": [0.10, 0.0, 0.0], "Asset B": [0.0, 0.10, 0.0]},
            index=dates,
        )
        metrics, nav, end_weights = buy_and_hold_backtest(
            returns,
            [1.0, 0.0],
            risk_free_daily=pd.Series(0.0, index=dates),
            reference_weights=[0.0, 1.0],
            transaction_cost_bps=10,
        )
        self.assertAlmostEqual(metrics["單邊換手率"], 1.0)
        self.assertAlmostEqual(metrics["估計進場成本"], 0.001)
        self.assertAlmostEqual(nav.iloc[0], 1.0989)
        self.assertGreater(end_weights[0], 0.0)
        self.assertTrue(np.isfinite(metrics["Sharpe Ratio"]))

    def test_stress_scenario_and_historical_window_are_explicit(self):
        pnl, post_weights, contributions = equity_scenario_result(
            [0.25, 0.75], [-0.10, -0.20]
        )
        self.assertAlmostEqual(pnl, -0.175)
        self.assertAlmostEqual(float(contributions.sum()), pnl)
        self.assertAlmostEqual(float(post_weights.sum()), 1.0)

        returns = pd.DataFrame(
            {"Asset A": [0.0, -0.1, -0.1], "Asset B": [0.0, 0.0, -0.2]},
            index=pd.date_range("2024-01-01", periods=3),
        )
        worst = historical_worst_window(returns, [0.5, 0.5], window=2)
        self.assertEqual(worst["start"], returns.index[1])
        self.assertEqual(worst["end"], returns.index[2])
        self.assertLess(worst["cumulative_return"], 0)


if __name__ == "__main__":
    unittest.main()
