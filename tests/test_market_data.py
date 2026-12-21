import unittest
import tempfile

import pandas as pd

from market_data import (
    DEFAULT_TEJ_ASSETS,
    compute_annualized_returns,
    fetch_tej_prices,
    load_prices_csv,
    save_prices_csv,
)


class FakeTejApi:
    class ApiConfig:
        api_key = None
        ignoretz = False

    last_dataset = None
    requested_codes = []
    last_request = None

    @staticmethod
    def get(dataset, **kwargs):
        FakeTejApi.last_dataset = dataset
        FakeTejApi.last_request = kwargs
        code = kwargs["coid"]
        FakeTejApi.requested_codes.append(code)
        if code == "EMPTY":
            return pd.DataFrame()
        if code == "SHORT":
            return pd.DataFrame({
                "mdate": pd.date_range("2024-01-01", periods=2),
                "close_d": [10, 11],
            })
        return pd.DataFrame({
            "mdate": pd.date_range("2024-01-01", periods=4),
            "close_d": [10, 11, 12, 13] if code == "A" else [20, 19, 21, 22],
        })


class MarketDataTests(unittest.TestCase):
    def test_fetch_tej_prices_normalizes_multiple_assets(self):
        prices = fetch_tej_prices(
            "demo-key",
            "2024-01-01",
            "2024-01-04",
            {"Asset A": "A", "Asset B": "B"},
            api_client=FakeTejApi,
        )
        self.assertEqual(list(prices.columns), ["Asset A", "Asset B"])
        self.assertEqual(len(prices), 4)
        self.assertEqual(FakeTejApi.ApiConfig.api_key, "demo-key")
        self.assertEqual(FakeTejApi.last_dataset, "TRAIL/TAPRCD")
        self.assertEqual(
            FakeTejApi.last_request["mdate"],
            {"gte": "2024-01-01", "lte": "2024-01-04"},
        )
        self.assertEqual(
            FakeTejApi.last_request["opts"]["columns"], ["mdate", "close_d"]
        )

    def test_default_six_assets_use_compatible_history_columns(self):
        FakeTejApi.requested_codes = []
        prices = fetch_tej_prices(
            "demo-key",
            "2024-01-01",
            "2024-01-04",
            DEFAULT_TEJ_ASSETS,
            api_client=FakeTejApi,
        )
        self.assertEqual(FakeTejApi.requested_codes, list(DEFAULT_TEJ_ASSETS.values()))
        self.assertEqual(list(prices.columns), list(DEFAULT_TEJ_ASSETS))
        self.assertEqual(len(prices.dropna()), 4)

    def test_incomplete_asset_data_reports_asset_and_reason(self):
        with self.assertRaisesRegex(
            RuntimeError, r"Asset B \(EMPTY\).*API 未回傳資料"
        ):
            fetch_tej_prices(
                "demo-key",
                "2024-01-01",
                "2024-01-04",
                {"Asset A": "A", "Asset B": "EMPTY"},
                api_client=FakeTejApi,
            )

    def test_insufficient_price_history_reports_observation_count(self):
        with self.assertRaisesRegex(
            RuntimeError, r"Asset B \(SHORT\).*有效價格資料不足：2 筆"
        ):
            fetch_tej_prices(
                "demo-key",
                "2024-01-01",
                "2024-01-04",
                {"Asset A": "A", "Asset B": "SHORT"},
                api_client=FakeTejApi,
            )

    def test_missing_api_key_is_an_explicit_failure(self):
        with self.assertRaisesRegex(ValueError, "TEJ_API_KEY"):
            fetch_tej_prices("", "2024-01-01", "2024-01-04", api_client=FakeTejApi)

    def test_computes_annualized_returns_after_date_alignment(self):
        prices = pd.DataFrame({
            "Asset A": [10, 11, 12, 13],
            "Asset B": [20, 19, 21, 22],
        }, index=pd.date_range("2024-01-01", periods=4))
        assets, means, covariance, returns = compute_annualized_returns(prices)
        self.assertEqual(assets, ["Asset A", "Asset B"])
        self.assertEqual(len(returns), 3)
        self.assertEqual(covariance.shape, (2, 2))
        self.assertEqual(len(means), 2)

    def test_saves_and_reloads_prices_as_csv(self):
        prices = pd.DataFrame(
            {"Asset A": [10, 11]},
            index=pd.date_range("2024-01-01", periods=2),
        )
        prices.index.name = "date"
        with tempfile.TemporaryDirectory() as directory:
            path = save_prices_csv(
                prices,
                f"{directory}/prices.csv",
                asset_codes={"Asset A": "A"},
            )
            frame = pd.read_csv(path)
            loaded = load_prices_csv(path)
        pd.testing.assert_frame_equal(loaded, prices, check_freq=False)
        self.assertEqual(list(frame.columns), ["date", "asset", "close_d", "coid", "return"])
        self.assertEqual(frame["coid"].unique().tolist(), ["A"])
        self.assertTrue(pd.isna(frame.loc[0, "return"]))


if __name__ == "__main__":
    unittest.main()
