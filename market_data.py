from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_TEJ_ASSETS = {
    "鈊象": "3293",
    "大立光": "3008",
    "國泰金": "2882",
    "富邦金": "2881",
    "聯發科": "2454",
    "台積電": "2330",
}
TEJ_PRICE_DATASET = "TRAIL/TAPRCD"
MIN_TEJ_PRICE_OBSERVATIONS = 3


def fetch_tej_prices(
    api_key,
    start_date,
    end_date,
    asset_codes=DEFAULT_TEJ_ASSETS,
    api_client=None,
):
    """Fetch daily closing prices through the TEJ Python API."""
    if not api_key:
        raise ValueError("未設定 TEJ_API_KEY。")
    if api_client is None:
        try:
            import tejapi as api_client
        except ImportError as exc:
            raise RuntimeError("缺少 tejapi 套件。") from exc

    api_client.ApiConfig.api_key = api_key
    api_client.ApiConfig.ignoretz = True
    prices = {}
    errors = []
    for asset, code in asset_codes.items():
        try:
            frame = api_client.get(
                TEJ_PRICE_DATASET,
                paginate=True,
                coid=code,
                mdate={"gte": start_date, "lte": end_date},
                opts={"columns": ["mdate", "close_d"]},
            )
            if frame is None or frame.empty:
                raise ValueError("API 未回傳資料")
            required = {"mdate", "close_d"}
            if not required.issubset(frame.columns):
                raise ValueError("API 回傳欄位不含 mdate / close_d")

            series = pd.DataFrame({
                "date": pd.to_datetime(frame["mdate"], errors="coerce"),
                "price": pd.to_numeric(frame["close_d"], errors="coerce"),
            })
            series = series.dropna(subset=["date", "price"])
            series = series[series["price"] > 0]
            series = series.drop_duplicates("date", keep="last")
            if len(series) < MIN_TEJ_PRICE_OBSERVATIONS:
                raise ValueError(
                    f"有效價格資料不足：{len(series)} 筆"
                    f"（至少需要 {MIN_TEJ_PRICE_OBSERVATIONS} 筆）"
                )
            prices[asset] = series.set_index("date")["price"].sort_index()
        except Exception as exc:
            errors.append(f"{asset} ({code}): {type(exc).__name__}: {exc}")

    if errors:
        raise RuntimeError("TEJ 價格資料不完整；" + "；".join(errors))
    result = pd.concat(prices, axis=1).sort_index()
    result.columns = list(prices)
    common_dates = result.dropna(how="any")
    if len(common_dates) < MIN_TEJ_PRICE_OBSERVATIONS:
        detail = "；".join(
            f"{asset} ({asset_codes[asset]}): {result[asset].notna().sum()} 筆有效資料"
            for asset in result.columns
        )
        raise RuntimeError(
            "TEJ 價格資料不完整；所有資產共同交易日不足 "
            f"{MIN_TEJ_PRICE_OBSERVATIONS} 筆（目前 {len(common_dates)} 筆）。{detail}"
        )
    return result


def load_excel_prices(file_path):
    """Load and align price columns from the project's original workbook."""
    excel = pd.ExcelFile(file_path, engine="openpyxl")
    price_series = {}
    for sheet_name in excel.sheet_names:
        if sheet_name == "利率":
            continue
        sheet = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
        if sheet.empty:
            continue

        date_col = "年月日" if "年月日" in sheet.columns else sheet.columns[0]
        date_text = (
            sheet[date_col].astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )
        dates = pd.to_datetime(date_text, format="%Y%m%d", errors="coerce")
        if dates.isna().all():
            dates = pd.to_datetime(sheet[date_col], errors="coerce")

        def close_column_priority(column):
            name = str(column).lower().replace(" ", "").replace("_", "")
            if (
                "還原收盤" in name
                or "調整收盤" in name
                or "adjustedclose" in name
                or "adjclose" in name
            ):
                return 0
            if "收盤價" in name or name == "收盤" or "close" in name:
                return 1
            return 2

        close_columns = [
            column
            for column in sheet.columns
            if close_column_priority(column) < 2
        ]
        if not close_columns:
            continue
        close_col = sorted(close_columns, key=close_column_priority)[0]
        stock_prices = pd.DataFrame({
            "date": dates,
            "price": pd.to_numeric(sheet[close_col], errors="coerce"),
        })
        stock_prices = stock_prices.dropna(subset=["date", "price"])
        stock_prices = stock_prices[stock_prices["price"] > 0]
        stock_prices = stock_prices.drop_duplicates("date", keep="last")
        stock_prices = stock_prices.set_index("date").sort_index()
        if not stock_prices.empty:
            price_series[sheet_name] = stock_prices["price"]

    if not price_series:
        raise ValueError("找不到 Excel 股票收盤價欄位。")
    prices = pd.concat(price_series, axis=1).sort_index()
    prices.columns = list(price_series)
    return prices


def compute_annualized_returns(prices):
    """Align price observations and calculate annualized mean/covariance."""
    returns = (
        prices.pct_change(fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
        .dropna(axis=0, how="any")
    )
    if len(returns) < 2 or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("有效的多資產報酬資料不足或含有無效數值。")
    mean_returns = returns.mean().to_numpy() * 252
    covariance = returns.cov().to_numpy() * 252
    return list(returns.columns), mean_returns, covariance, returns


def save_prices_csv(prices, destination, asset_codes=None):
    """Persist dated TEJ prices and returns; never persist API credentials."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    codes = asset_codes or DEFAULT_TEJ_ASSETS
    data = (
        prices.rename_axis("date")
        .reset_index()
        .melt(id_vars="date", var_name="asset", value_name="close_d")
        .dropna(subset=["close_d"])
        .sort_values(["asset", "date"])
    )
    data["coid"] = data["asset"].map(codes)
    if data["coid"].isna().any():
        missing_assets = data.loc[data["coid"].isna(), "asset"].drop_duplicates().tolist()
        raise ValueError(f"缺少資產代碼映射：{missing_assets}")
    data["return"] = data.groupby("asset")["close_d"].pct_change()
    data.to_csv(path, index=False)
    return path


def load_prices_csv(source):
    """Read the normalized market-price CSV back into a date-by-asset frame."""
    data = pd.read_csv(source, parse_dates=["date"])
    required = {"date", "asset", "coid", "close_d", "return"}
    if not required.issubset(data.columns):
        raise ValueError(f"CSV 缺少必要欄位：{required - set(data.columns)}")
    asset_order = data["asset"].drop_duplicates().tolist()
    prices = (
        data.pivot(index="date", columns="asset", values="close_d")
        .sort_index()
        .reindex(columns=asset_order)
    )
    prices.columns.name = None
    return prices


def default_tej_dates():
    return "2019-01-01", date.today().isoformat()
