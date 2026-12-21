"""Validated Excel market data and time-ordered portfolio evaluation helpers."""

from pathlib import Path

import numpy as np
import pandas as pd


ASSET_COLUMNS = {
    "ticker": "證券代碼",
    "date": "年月日",
    "close": "收盤價(元)",
    "market_value": "市值(百萬元)",
    "return": "報酬率％",
}
RATE_COLUMNS = {
    "date": "年月日",
    "risk_free": "無風險利率",
    "market_risk_premium": "市場風險溢酬",
}


def _parse_yyyymmdd(values, sheet_name):
    dates = pd.to_datetime(
        values.astype(str).str.replace(r"\.0$", "", regex=True).str.strip(),
        format="%Y%m%d",
        errors="coerce",
    )
    if dates.isna().any():
        raise ValueError(
            f"工作表「{sheet_name}」日期欄有 {int(dates.isna().sum())} 筆無法解析。"
        )
    return dates


def load_excel_market_data(file_path, expected_assets):
    """Load workbook prices, reported returns, market values, and rate observations."""
    path = Path(file_path)
    with pd.ExcelFile(path, engine="openpyxl") as workbook:
        workbook_sheets = workbook.sheet_names
    missing_sheets = set(expected_assets) - set(workbook_sheets)
    if missing_sheets:
        raise ValueError(f"Excel 缺少資產工作表：{sorted(missing_sheets)}")
    if "利率" not in workbook_sheets:
        raise ValueError("Excel 缺少「利率」工作表（需要無風險利率及市場風險溢酬）。")

    price_series = {}
    market_value_series = {}
    return_series = {}
    sheet_dates = {}
    quality = {}
    asset_types = {}

    for asset in expected_assets:
        frame = pd.read_excel(path, sheet_name=asset, engine="openpyxl")
        missing_columns = set(ASSET_COLUMNS.values()) - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"工作表「{asset}」缺少必要欄位：{sorted(missing_columns)}"
            )

        dates = _parse_yyyymmdd(frame[ASSET_COLUMNS["date"]], asset)
        duplicate_dates = int(dates.duplicated().sum())
        unsorted = not dates.is_monotonic_increasing
        prices = pd.to_numeric(frame[ASSET_COLUMNS["close"]], errors="coerce")
        market_values = pd.to_numeric(
            frame[ASSET_COLUMNS["market_value"]], errors="coerce"
        )
        reported_returns = pd.to_numeric(
            frame[ASSET_COLUMNS["return"]], errors="coerce"
        ) / 100.0
        invalid_prices = int((prices.notna() & (prices <= 0)).sum())
        invalid_market_values = int(
            (market_values.notna() & (market_values <= 0)).sum()
        )
        missing_cells = int(
            pd.DataFrame(
                {"price": prices, "market_value": market_values,
                 "return": reported_returns}
            ).isna().sum().sum()
        )

        normalized = pd.DataFrame({
            "price": prices.to_numpy(),
            "market_value": market_values.to_numpy(),
            "return": reported_returns.to_numpy(),
        }, index=dates).sort_index()
        normalized = normalized[~normalized.index.duplicated(keep="last")]
        if (normalized["price"].dropna() <= 0).any():
            normalized.loc[normalized["price"] <= 0, "price"] = np.nan

        if normalized["price"].dropna().empty:
            raise ValueError(f"工作表「{asset}」沒有有效正價格。")
        price_series[asset] = normalized["price"]
        market_value_series[asset] = normalized["market_value"]
        return_series[asset] = normalized["return"]
        sheet_dates[asset] = set(normalized.index)
        asset_types[asset] = "個股（證券代碼與公司市值欄）"
        quality[asset] = {
            "資料列數": len(frame),
            "日期未排序": unsorted,
            "重複日期": duplicate_dates,
            "缺失數值欄位": missing_cells,
            "非正價格": invalid_prices,
            "非正市值": invalid_market_values,
            "價格日期起始": normalized.index.min(),
            "價格日期結束": normalized.index.max(),
        }

    all_dates = sorted(set.union(*sheet_dates.values()))
    common_dates = sorted(set.intersection(*sheet_dates.values()))
    prices = pd.concat(price_series, axis=1).reindex(all_dates)
    market_values = pd.concat(market_value_series, axis=1).reindex(all_dates)
    reported_returns = pd.concat(return_series, axis=1).reindex(all_dates)
    prices.columns = list(expected_assets)
    market_values.columns = list(expected_assets)
    reported_returns.columns = list(expected_assets)

    rate_frame = pd.read_excel(path, sheet_name="利率", engine="openpyxl")
    missing_rate_columns = set(RATE_COLUMNS.values()) - set(rate_frame.columns)
    if missing_rate_columns:
        raise ValueError(f"工作表「利率」缺少必要欄位：{sorted(missing_rate_columns)}")
    rate_dates = _parse_yyyymmdd(rate_frame[RATE_COLUMNS["date"]], "利率")
    rates = pd.DataFrame({
        "risk_free_rate_pct": pd.to_numeric(
            rate_frame[RATE_COLUMNS["risk_free"]], errors="coerce"
        ).to_numpy(),
        "market_risk_premium_pct": pd.to_numeric(
            rate_frame[RATE_COLUMNS["market_risk_premium"]], errors="coerce"
        ).to_numpy(),
    }, index=rate_dates).sort_index()
    rate_duplicate_dates = int(rates.index.duplicated().sum())
    rates = rates[~rates.index.duplicated(keep="last")]

    close_returns_pct = prices.pct_change(fill_method=None) * 100.0
    reported_returns_pct = reported_returns * 100.0
    return_differences = (close_returns_pct - reported_returns_pct).abs()
    large_close_moves = close_returns_pct.abs() > 20.0
    max_return_difference = (
        float(return_differences.max().max())
        if return_differences.notna().any().any() else np.nan
    )
    diagnostics = {
        "workbook_sheets": workbook_sheets,
        "asset_types": asset_types,
        "asset_quality": quality,
        "missing_aligned_prices": {
            asset: int(prices[asset].isna().sum()) for asset in expected_assets
        },
        "daily_close_moves_over_20pct": {
            asset: int(large_close_moves[asset].sum()) for asset in expected_assets
        },
        "common_date_count": len(common_dates),
        "union_date_count": len(all_dates),
        "date_sets_identical": len(set(map(frozenset, sheet_dates.values()))) == 1,
        "common_start": min(common_dates) if common_dates else None,
        "common_end": max(common_dates) if common_dates else None,
        "rate_duplicate_dates": rate_duplicate_dates,
        "rate_missing_values": int(rates.isna().sum().sum()),
        "rate_dates_match_assets": set(rates.index) == set(all_dates),
        "return_source": "Excel「報酬率％」欄，轉成小數；未以測試集重新估參",
        "max_reported_vs_price_return_difference_pct_points": max_return_difference,
        "adjustment_status": "Excel 未標示收盤價是否為還原權息價格，無法確認除權息調整。",
        "lookahead_status": (
            "模型估計使用時間切分前段；後段僅供樣本外評估。"
            "六檔均為現存股票，來源未含下市股票或點時成分，仍有存續者偏誤風險。"
        ),
    }
    return prices, market_values, reported_returns, rates, diagnostics


def chronological_split(prices, returns, train_fraction=0.70, minimum_test_returns=30):
    """Split by ordered price dates; first test return follows the train cutoff."""
    dates = pd.DatetimeIndex(prices.index).sort_values()
    split_index = int(len(dates) * train_fraction)
    if split_index < 2:
        raise ValueError("歷史價格資料不足，無法建立訓練集與測試集。")
    cutoff = dates[split_index - 1]
    train_returns = returns.loc[(returns.index > dates[0]) & (returns.index <= cutoff)].dropna()
    test_returns = returns.loc[returns.index > cutoff].dropna()
    if len(train_returns) < 60 or len(test_returns) < minimum_test_returns:
        raise ValueError(
            f"資料不足以進行樣本外評估：訓練報酬 {len(train_returns)} 筆、"
            f"測試報酬 {len(test_returns)} 筆（至少 {minimum_test_returns} 筆測試報酬）。"
        )
    return {
        "cutoff": cutoff,
        "train_returns": train_returns,
        "test_returns": test_returns,
        "train_prices": prices.loc[prices.index <= cutoff],
        "test_prices": prices.loc[prices.index > cutoff],
        "train_dates": (train_returns.index.min(), train_returns.index.max()),
        "test_dates": (test_returns.index.min(), test_returns.index.max()),
        "split_index": split_index,
        "total_price_dates": len(dates),
    }


def annualized_return_statistics(returns, trading_days=252):
    values = returns.to_numpy(dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("訓練報酬資料不足或含有無效數值。")
    if np.any(values <= -1):
        raise ValueError("報酬率包含 -100% 或更低的無效值。")
    return (
        returns.mean().to_numpy(dtype=float) * trading_days,
        returns.cov().to_numpy(dtype=float) * trading_days,
    )


def market_cap_reference_weights(market_values, reference_date):
    """Cap-weight the workbook's listed-stock universe on a known reference date."""
    if reference_date not in market_values.index:
        raise ValueError(f"訓練起始日 {reference_date:%Y-%m-%d} 缺少市值資料。")
    values = market_values.loc[reference_date].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("訓練起始日有缺失或非正市值，無法計算示範基準權重。")
    weights = values / values.sum()
    if not np.isclose(weights.sum(), 1.0, atol=1e-12):
        raise ValueError("市值基準權重加總不等於 100%。")
    return weights


def buy_and_hold_backtest(returns, initial_weights, risk_free_daily=None,
                          reference_weights=None, transaction_cost_bps=0.0):
    """Evaluate frozen training weights with buy-and-hold drift and entry cost."""
    asset_returns = returns.to_numpy(dtype=float)
    weights = np.asarray(initial_weights, dtype=float)
    weights = weights / weights.sum()
    if asset_returns.ndim != 2 or asset_returns.shape[1] != len(weights):
        raise ValueError("測試報酬欄位與投資組合權重維度不一致。")
    if not np.isfinite(asset_returns).all():
        raise ValueError("測試報酬含有缺失或無效數值。")

    ref_weights = weights if reference_weights is None else np.asarray(
        reference_weights, dtype=float
    )
    ref_weights = ref_weights / ref_weights.sum()
    one_way_turnover = float(np.abs(weights - ref_weights).sum() / 2.0)
    cost_rate = one_way_turnover * float(transaction_cost_bps) / 10000.0
    if cost_rate >= 1:
        raise ValueError("交易成本假設過高，無法計算回測淨值。")

    daily_portfolio_returns = []
    current_weights = weights.copy()
    for daily in asset_returns:
        portfolio_return = float(current_weights @ daily)
        if portfolio_return <= -1:
            raise ValueError("測試期間投資組合價值歸零或為負。")
        daily_portfolio_returns.append(portfolio_return)
        current_weights = current_weights * (1.0 + daily) / (1.0 + portfolio_return)

    dates = returns.index
    net_returns = np.asarray(daily_portfolio_returns, dtype=float)
    net_returns[0] = (1.0 - cost_rate) * (1.0 + net_returns[0]) - 1.0
    net_values = np.cumprod(1.0 + net_returns)
    nav = pd.Series(net_values, index=dates, name="投資組合淨值")
    complete_nav = pd.concat([pd.Series([1.0]), nav.reset_index(drop=True)], ignore_index=True)
    drawdown = complete_nav / complete_nav.cummax() - 1.0
    annual_return = float(nav.iloc[-1] ** (252.0 / len(net_returns)) - 1.0)
    volatility = float(np.std(net_returns, ddof=1) * np.sqrt(252))
    if risk_free_daily is None:
        rf = np.zeros_like(net_returns)
    else:
        rf_series = risk_free_daily.reindex(dates)
        if rf_series.isna().any():
            raise ValueError("測試期間無風險利率缺少對齊資料，無法計算 Sharpe Ratio。")
        rf = rf_series.to_numpy(dtype=float)
    excess = net_returns - rf
    sharpe = (
        float(np.mean(excess) / np.std(net_returns, ddof=1) * np.sqrt(252))
        if volatility > 1e-12 else 0.0
    )
    metrics = {
        "累積報酬率": float(nav.iloc[-1] - 1.0),
        "年化報酬率": annual_return,
        "年化波動率": volatility,
        "Sharpe Ratio": sharpe,
        "最大回撤": float(drawdown.min()),
        "單邊換手率": one_way_turnover,
        "估計進場成本": cost_rate,
        "測試交易日": len(net_returns),
    }
    return metrics, nav, current_weights


def historical_worst_window(returns, initial_weights, window=20):
    """Find the worst observed rolling buy-and-hold window in supplied data."""
    if len(returns) < window:
        raise ValueError(f"至少需要 {window} 筆報酬才能計算歷史壓力窗口。")
    values = returns.to_numpy(dtype=float)
    weights = np.asarray(initial_weights, dtype=float)
    weights = weights / weights.sum()
    worst = None
    for start in range(len(values) - window + 1):
        current_weights = weights.copy()
        asset_growth = np.ones(values.shape[1], dtype=float)
        portfolio_growth = 1.0
        for daily in values[start:start + window]:
            asset_growth *= 1.0 + daily
            portfolio_return = float(current_weights @ daily)
            portfolio_growth *= 1.0 + portfolio_return
            current_weights = current_weights * (1.0 + daily) / (1.0 + portfolio_return)
        cumulative_return = portfolio_growth - 1.0
        if worst is None or cumulative_return < worst["cumulative_return"]:
            worst = {
                "start": returns.index[start],
                "end": returns.index[start + window - 1],
                "cumulative_return": cumulative_return,
                "asset_returns": asset_growth - 1.0,
            }
    return worst


def equity_scenario_result(weights, shocks):
    """Apply explicitly hypothetical security-level shocks and attribute losses."""
    weights = np.asarray(weights, dtype=float)
    shocks = np.asarray(shocks, dtype=float)
    if weights.shape != shocks.shape:
        raise ValueError("情境衝擊與資產權重數量不一致。")
    portfolio_return = float(weights @ shocks)
    post_shock_values = weights * (1.0 + shocks)
    total_value = float(post_shock_values.sum())
    post_shock_weights = (
        post_shock_values / total_value if total_value > 0 else np.zeros_like(weights)
    )
    contributions = weights * shocks
    return portfolio_return, post_shock_weights, contributions
