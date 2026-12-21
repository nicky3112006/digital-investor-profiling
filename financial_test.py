import os
import json
import hashlib
import chardet
import numpy as np
import pandas as pd
import scipy.optimize as sco
import plotly.graph_objects as go
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from demo_profiles import (
    PRESET_PROFILES,
    calculate_demo_investable_capital,
)
from market_data import (
    DEFAULT_TEJ_ASSETS,
    TEJ_PRICE_DATASET,
    fetch_tej_prices,
    load_excel_prices,
    load_prices_csv,
    save_prices_csv,
)
from market_analysis import (
    annualized_return_statistics,
    buy_and_hold_backtest,
    chronological_split,
    equity_scenario_result,
    historical_worst_window,
    load_excel_market_data,
    market_cap_reference_weights,
)
from portfolio_logic import (
    calculate_rebalance_plan,
    estimate_rebalance_impact,
    optimize_portfolio_with_returns,
    risk_aversion_from_score,
)

# =========================================================
# 1. 網頁全域風格設定 (FinTech 深色科技質感)
# =========================================================
st.set_page_config(
    page_title="理財機器人：數位投資者輪廓與 MPT 最適資產配置系統",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 注入客製化深色 CSS，徹底擺脫 Streamlit 預設單調外觀
st.markdown("""
<style>
    /* 深色背景與字體 */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    /* 卡片式容器 */
    .card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
    }
    .badge {
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #7dd3fc;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 600;
    }
    /* 美化單選按鈕 */
    div[role="radiogroup"] > label {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        padding: 12px 18px;
        border-radius: 12px;
        margin-bottom: 10px;
        transition: all 0.2s ease;
    }
    div[role="radiogroup"] > label:hover {
        border-color: #06b6d4;
        background-color: #f0f9ff;
    }
    /* 按鈕樣式 */
    .stButton>button {
        background: linear-gradient(135deg, #06b6d4 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 28px;
        font-weight: 600;
        box-shadow: 0 4px 14px 0 rgba(6, 182, 212, 0.3);
        transition: all 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px 0 rgba(6, 182, 212, 0.45);
    }
</style>
""", unsafe_allow_html=True)

TRADING_DAYS = 252
MODEL_VERSION = "1.2.0"


def get_setting(name, default=""):
    """Read deployment settings from environment variables or Streamlit Secrets."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, default)).strip()
    except StreamlitSecretNotFoundError:
        return default


@st.cache_data(ttl=3600, show_spinner=False)
def cached_tej_prices(_api_key, api_cache_id, start_date, end_date, asset_codes):
    return fetch_tej_prices(
        _api_key,
        start_date,
        end_date,
        asset_codes=dict(asset_codes),
    )


def load_excel_analysis_data():
    import glob

    candidates = sorted(glob.glob("*理財機器人投資組合*.xlsx"))
    if not candidates:
        candidates = sorted(glob.glob("*.xlsx"))
    if not candidates:
        raise FileNotFoundError("找不到必要的 Excel 利率/備援資料檔案。")

    file_path = candidates[0]
    return file_path


DATA_SOURCE_LABEL = "Excel 歷史金融資料"
try:
    DATA_SOURCE_FILE = load_excel_analysis_data()
    (
        PRICES,
        MARKET_VALUES,
        ALL_REPORTED_RETURNS,
        MARKET_RATES,
        DATA_QUALITY,
    ) = load_excel_market_data(DATA_SOURCE_FILE, DEFAULT_TEJ_ASSETS)
    ASSET_TYPES = DATA_QUALITY["asset_types"]
    DATA_SPLIT = chronological_split(PRICES, ALL_REPORTED_RETURNS, 0.70)
    ASSETS = list(DEFAULT_TEJ_ASSETS)
    RETURNS_DF = DATA_SPLIT["train_returns"]
    MEAN_RETURNS, COV_MATRIX = annualized_return_statistics(RETURNS_DF)
    NUM_ASSETS = len(ASSETS)
    MARKET_WEIGHT_DATE = PRICES.index.min()
    MARKET_WEIGHTS = market_cap_reference_weights(MARKET_VALUES, MARKET_WEIGHT_DATE)
    TRAIN_RATES = MARKET_RATES.reindex(RETURNS_DF.index)
    TEST_RATES = MARKET_RATES.reindex(DATA_SPLIT["test_returns"].index)
    if TRAIN_RATES.isna().any().any():
        raise ValueError("訓練期間缺少對齊的無風險利率或市場風險溢酬。")
    if TEST_RATES["risk_free_rate_pct"].isna().any():
        raise ValueError("測試期間缺少對齊的無風險利率，無法計算 Sharpe Ratio。")
    RISK_FREE_RATE = float(TRAIN_RATES["risk_free_rate_pct"].mean() / 100.0)
    MARKET_RISK_PREMIUM = float(
        TRAIN_RATES["market_risk_premium_pct"].mean() * TRADING_DAYS / 100.0
    )
    TEST_RISK_FREE_DAILY = TEST_RATES["risk_free_rate_pct"] / 100.0 / TRADING_DAYS
    RATE_SOURCE_FILE = DATA_SOURCE_FILE
    RATE_OBSERVATIONS = len(TRAIN_RATES)
    RATE_START_DATE = TRAIN_RATES.index.min()
    RATE_END_DATE = TRAIN_RATES.index.max()
    DATA_SOURCE_WARNING = ""
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Excel 歷史資料無法載入或不完整：{exc}")
    st.stop()

st.sidebar.caption(f"市場價格資料來源：{DATA_SOURCE_LABEL}")
st.sidebar.caption(f"資料檔：{os.path.basename(DATA_SOURCE_FILE)}")
st.sidebar.caption(f"訓練資料期間：{DATA_SPLIT['train_dates'][0]:%Y/%m/%d} 至 {DATA_SPLIT['train_dates'][1]:%Y/%m/%d}")
st.sidebar.caption(f"樣本外測試期間：{DATA_SPLIT['test_dates'][0]:%Y/%m/%d} 至 {DATA_SPLIT['test_dates'][1]:%Y/%m/%d}")
st.sidebar.caption(f"訓練集年化無風險利率：{RISK_FREE_RATE:.2%}｜市場風險溢酬：{MARKET_RISK_PREMIUM:.2%}")
with st.expander("Excel 資料品質與範圍檢查", expanded=False):
    st.write(
        f"工作表：{', '.join(DATA_QUALITY['workbook_sheets'])}。"
        f"資產類型：{', '.join(f'{name}：{kind}' for name, kind in ASSET_TYPES.items())}。"
        "未發現 ETF 工作表。"
    )
    st.write(
        f"共同交易日期 {DATA_QUALITY['common_date_count']} 筆；"
        f"資產日期集合一致：{'是' if DATA_QUALITY['date_sets_identical'] else '否'}；"
        f"利率日期與資產日期相同：{'是' if DATA_QUALITY['rate_dates_match_assets'] else '否'}。"
    )
    quality_frame = pd.DataFrame.from_dict(
        DATA_QUALITY["asset_quality"], orient="index"
    )
    quality_frame["對齊價格缺失日期"] = pd.Series(
        DATA_QUALITY["missing_aligned_prices"]
    )
    quality_frame["收盤日變動超過 20%"] = pd.Series(
        DATA_QUALITY["daily_close_moves_over_20pct"]
    )
    st.dataframe(quality_frame, use_container_width=True)
    st.caption(DATA_QUALITY["return_source"])
    st.caption(
        "各工作表報酬欄與收盤價計算報酬的最大差異："
        f"{DATA_QUALITY['max_reported_vs_price_return_difference_pct_points']:.4f} "
        "個百分點；回測/估參採 Excel 報酬率欄。"
    )
    st.warning(
        f"{DATA_QUALITY['adjustment_status']} {DATA_QUALITY['lookahead_status']} "
        "利率表提供無風險利率與市場風險溢酬，但沒有可辨識的獨立市場指數報酬序列。"
    )
    if DATA_QUALITY["max_reported_vs_price_return_difference_pct_points"] > 0.01:
        st.warning(
            "Excel「報酬率％」與由收盤價計算的日變動不完全一致；"
            "可能涉及調整方式或欄位定義差異，需由資料提供者確認。"
        )


def port_perf(weights, mean_returns, cov_matrix):
    r = np.dot(weights, mean_returns)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return r, vol
    
# 最小變異數組合 (MVP)
def get_mvp():
    bounds = tuple((0.0, 1.0) for _ in range(NUM_ASSETS))
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    init = np.ones(NUM_ASSETS) / NUM_ASSETS
    res = sco.minimize(lambda w: np.dot(w.T, np.dot(COV_MATRIX, w)), init, method='SLSQP', bounds=bounds, constraints=cons)
    r, vol = port_perf(res.x, MEAN_RETURNS, COV_MATRIX)
    return res.x, r, vol

# 最大夏普組合 (Tangency)
def get_tangency(rf=RISK_FREE_RATE):
    bounds = tuple((0.0, 1.0) for _ in range(NUM_ASSETS))
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    init = np.ones(NUM_ASSETS) / NUM_ASSETS
    def neg_sharpe(w):
        r, vol = port_perf(w, MEAN_RETURNS, COV_MATRIX)
        return -(r - rf) / (vol if vol != 0 else 1e-6)
    res = sco.minimize(neg_sharpe, init, method='SLSQP', bounds=bounds, constraints=cons)
    r, vol = port_perf(res.x, MEAN_RETURNS, COV_MATRIX)
    return res.x, r, vol

# 計算效率前緣曲線
def get_efficient_frontier(points=35):
    _, min_r, _ = get_mvp()
    max_r = np.max(MEAN_RETURNS) * 0.98
    target_rets = np.linspace(min_r, max_r, points)
    vols, rets = [], []
    bounds = tuple((0.0, 1.0) for _ in range(NUM_ASSETS))
    init = np.ones(NUM_ASSETS) / NUM_ASSETS

    for t_ret in target_rets:
        cons = (
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            {'type': 'eq', 'fun': lambda w: np.dot(w, MEAN_RETURNS) - t_ret}
        )
        res = sco.minimize(lambda w: np.dot(w.T, np.dot(COV_MATRIX, w)), init, method='SLSQP', bounds=bounds, constraints=cons)
        if res.success:
            vols.append(np.sqrt(res.fun))
            rets.append(t_ret)
    return vols, rets

# 作業四：Black-Litterman 模型函數
# =========================================================
def calculate_market_prior(mean_returns, cov_matrix, market_weights,
                           market_risk_premium, risk_free_rate=RISK_FREE_RATE):
    """使用 Excel 提供的年化市場風險溢酬估計 δ，並計算隱含均衡報酬 Π。"""
    weights = np.asarray(market_weights, dtype=float)
    weights = weights / weights.sum()
    mu = np.asarray(mean_returns, dtype=float)
    cov = np.asarray(cov_matrix, dtype=float)

    market_return = float(weights @ mu)
    market_variance = float(weights @ cov @ weights)
    if market_variance <= 1e-12:
        raise ValueError("市場投資組合變異數過小，無法估計風險趨避係數。")

    # δ = 市場風險溢酬 / 市場投資組合變異數；兩者均為年化數值。
    raw_delta = float(market_risk_premium) / market_variance
    # δ 必須為正值；若樣本平均市場風險溢酬非正，採用小幅正值下限並揭露。
    delta = max(float(raw_delta), 0.10)
    equilibrium_returns = delta * cov @ weights
    return equilibrium_returns, delta, market_return, market_variance, raw_delta


def build_absolute_views(assets, selected_assets, view_returns, confidences, cov_matrix, tau=0.05):
    """
    建立絕對觀點：
    每一列 P 對應一項資產，Q 為該資產的年化預期報酬。
    Ω 使用信心比例轉換的不確定性近似值；信心越高，Ω 越小。
    """
    if not selected_assets:
        return np.empty((0, len(assets))), np.array([]), np.empty((0, 0))

    p_rows, q_values, omega_values = [], [], []
    cov = np.asarray(cov_matrix, dtype=float)

    for asset in selected_assets:
        idx = assets.index(asset)
        row = np.zeros(len(assets))
        row[idx] = 1.0
        p_rows.append(row)
        q_values.append(float(view_returns[asset]))

        confidence = float(np.clip(confidences[asset], 0.05, 0.95))
        view_variance = float(row @ cov @ row.T)
        # 教學/介面用的信心轉換近似式，不宣稱為唯一標準校準法。
        omega_i = ((1.0 - confidence) / confidence) * tau * max(view_variance, 1e-10)
        omega_values.append(max(omega_i, 1e-10))

    P = np.vstack(p_rows)
    Q = np.asarray(q_values, dtype=float)
    Omega = np.diag(omega_values)
    return P, Q, Omega


def append_relative_bl_view(P, Q, Omega, row, excess_return, confidence, cov_matrix, tau):
    """Append a pairwise relative view and its confidence-scaled variance."""
    row = np.asarray(row, dtype=float)
    old_count = len(Q)
    combined_p = np.zeros((old_count + 1, row.size), dtype=float)
    combined_q = np.zeros(old_count + 1, dtype=float)
    combined_omega = np.zeros((old_count + 1, old_count + 1), dtype=float)
    if old_count:
        combined_p[:old_count] = P
        combined_q[:old_count] = Q
        combined_omega[:old_count, :old_count] = Omega
    combined_p[-1] = row
    combined_q[-1] = float(excess_return)
    view_variance = float(row @ np.asarray(cov_matrix) @ row.T)
    combined_omega[-1, -1] = max(
        ((1.0 - confidence) / confidence) * tau * view_variance,
        1e-10,
    )
    return combined_p, combined_q, combined_omega


def calculate_black_litterman(pi, cov_matrix, P, Q, Omega, tau=0.05):
    """依 BL 後驗報酬公式計算 μ_BL，使用 pseudo-inverse 增加數值穩定性。"""
    pi = np.asarray(pi, dtype=float)
    cov = np.asarray(cov_matrix, dtype=float)

    if P.size == 0:
        return pi.copy()

    tau_cov = tau * cov
    tau_cov_inv = np.linalg.pinv(tau_cov)
    omega_inv = np.linalg.pinv(Omega)

    posterior_precision = tau_cov_inv + P.T @ omega_inv @ P
    posterior_cov = np.linalg.pinv(posterior_precision)
    posterior_mean = posterior_cov @ (
        tau_cov_inv @ pi + P.T @ omega_inv @ Q
    )
    return np.asarray(posterior_mean, dtype=float)

def calculate_portfolio_sharpe(portfolio_return, portfolio_vol, risk_free_rate=RISK_FREE_RATE):
    if portfolio_vol <= 1e-12:
        return 0.0
    return (portfolio_return - risk_free_rate) / portfolio_vol

# 根據問卷分數透過效用函數 (Utility Maximization) 動態求解
def optimize_portfolio_for_user(
    risk_score_norm,
    max_asset_weight=0.35,
    reference_weights=None,
    turnover_budget=2.0,
):
    return optimize_portfolio_with_returns(
        MEAN_RETURNS,
        risk_score_norm,
        COV_MATRIX,
        max_asset_weight=max_asset_weight,
        reference_weights=reference_weights,
        turnover_budget=turnover_budget,
    )


# ---------------------------------------------------------
# [新增] 計算三種代表性基準投資人（保守 15分、穩健 50分、積極 85分）
# ---------------------------------------------------------
def get_three_benchmark_profiles():
    benchmarks = {
        "Conservative (保守型)": 15.0,
        "Moderate (穩健型)": 50.0,
        "Aggressive (積極型)": 85.0
    }
    results = {}
    for name, score in benchmarks.items():
        w, r, vol = optimize_portfolio_for_user(score)
        results[name] = {"weights": w, "ret": r, "vol": vol, "score": score}
    return results
# =========================================================
# 3. 完整 20 題問卷題庫
# =========================================================
QUESTIONS = [
    {"id": "Q1", "zh": "您整體的投資風險態度為何？", "en": "What is your overall investment risk attitude?",
     "options": [("A", "我非常重視本金安全。", 1), ("B", "我偏好承擔少量風險，以追求穩定成長。", 2), ("C", "我能接受一定程度的波動，以追求長期成長。", 3), ("D", "我能接受較大的波動，以追求較高的長期報酬。", 4)]},
    {"id": "Q2", "zh": "您主要的投資目標是什麼？", "en": "What is your primary investment objective?",
     "options": [("A", "保護本金，避免資產減少。", 1), ("B", "追求穩定收益。", 2), ("C", "追求長期資產成長。", 3), ("D", "追求較高的資本增值。", 4)]},
    {"id": "Q3", "zh": "您預計何時需要使用這筆投資資金？", "en": "When do you expect to need this investment money?",
     "options": [("A", "一年內。", 1), ("B", "超過 1 年至 3 年。", 2), ("C", "超過 3 年至 5 年。", 3), ("D", "超過 5 年。", 4)]},
    {"id": "Q4", "zh": "您可以接受投資組合最多損失多少？", "en": "What is the maximum loss you could tolerate?",
     "options": [("A", "無法接受本金損失。", 1), ("B", "超過 0% 至 5%。", 2), ("C", "超過 5% 至 20%。", 3), ("D", "超過 20%。", 4)]},
    {"id": "Q5", "zh": "假設您的投資組合一年內下跌 20%，您會怎麼做？", "en": "If your portfolio fell 20% in one year, what would you do?",
     "options": [("A", "立即賣出，避免進一步損失。", 1), ("B", "賣出部分資產，降低風險。", 2), ("C", "先持有並觀察市場變化。", 3), ("D", "重新評估財務狀況與投資理由，再考慮加碼。", 4)]},
    {"id": "Q6", "zh": "您對投資商品與市場的熟悉程度如何？", "en": "How familiar are you with investment products?",
     "options": [("A", "幾乎不了解，也沒有投資經驗。", 1), ("B", "了解一些基本概念，經驗有限。", 2), ("C", "了解常見投資商品及其風險。", 3), ("D", "熟悉多種投資商品及其風險。", 4)]},
    {"id": "Q7", "zh": "當市場突然大幅下跌時，您通常會有什麼感受？", "en": "How do you feel when the market drops suddenly?",
     "options": [("A", "非常焦慮，難以專注其他事情。", 4), ("B", "有些擔心，會頻繁查看市場。", 3), ("C", "會在意，但仍能正常思考。", 2), ("D", "大致平靜，不會過度受到影響。", 1)]},
    {"id": "Q8", "zh": "當投資出現虧損時，您通常會怎麼想？", "en": "How do you think when an investment is losing money?",
     "options": [("A", "不願意實現虧損，想等到回本再賣。", 4), ("B", "即使原本理由改變，仍傾向繼續持有。", 3), ("C", "重新檢視投資理由與相關資訊。", 2), ("D", "依照事先設定原則評估是否調整或退出。", 1)]},
    {"id": "Q9", "zh": "當朋友或社群推薦熱門標的時，您通常會怎麼做？", "en": "What do you do when hot investments are recommended?",
     "options": [("A", "立即跟進，避免錯過機會。", 4), ("B", "容易受到影響，可能跟著買進。", 3), ("C", "先查證資訊，再決定是否投資。", 2), ("D", "依照自己的目標與研究結果決定。", 1)]},
    {"id": "Q10", "zh": "您對自己理解投資資訊與判斷風險的信心如何？", "en": "How confident are you in understanding investments?",
     "options": [("A", "沒有信心，通常需要他人協助。", 1), ("B", "有一些信心，但仍需要協助。", 2), ("C", "有信心，也知道自己有哪些不足。", 3), ("D", "非常有信心，能獨立判斷。", 4)]},
    {"id": "Q11", "zh": "您認為自己成功挑選出打敗市場標的的機率如何？", "en": "How likely are you to beat the market?",
     "options": [("A", "不確定。", 1), ("B", "偶爾可以。", 2), ("C", "相當有機會。", 3), ("D", "大多時候都可以。", 4)]},
    {"id": "Q12", "zh": "您平常的投資決策習慣為何？", "en": "What is your investment decision habit?",
     "options": [("A", "常因短期消息或情緒改變決定。", 1), ("B", "有時會偏離原本計畫。", 2), ("C", "通常會查證資訊並依照計畫行動。", 3), ("D", "有明確原則，並定期檢視決策。", 4)]},
    {"id": "Q13", "zh": "您每月的個人收入大約是多少？", "en": "Approximate monthly personal income?",
     "options": [("A", "目前沒有個人收入。", 1), ("B", "新臺幣 1–40,000 元。", 2), ("C", "新臺幣 40,001–80,000 元。", 3), ("D", "新臺幣 80,001 元以上。", 4)]},
    {"id": "Q14", "zh": "扣除近期必要支出後，目前有多少資金可用於投資？", "en": "Funds available for investment?",
     "options": [("A", "目前沒有可投資資金。", 1), ("B", "新臺幣 1–50,000 元。", 2), ("C", "新臺幣 50,001–300,000 元。", 3), ("D", "新臺幣 300,000 元以上。", 4)]},
    {"id": "Q15", "zh": "您每月必要生活支出與還款大約是多少？", "en": "Monthly essential expenses & debts?",
     "options": [("A", "新臺幣 0–10,000 元。", 4), ("B", "新臺幣 10,001–25,000 元。", 3), ("C", "新臺幣 25,001–50,000 元。", 2), ("D", "新臺幣 50,000 元以上。", 1)]},
    {"id": "Q16", "zh": "您目前的總負債大約是多少？", "en": "What is your approximate total debt?",
     "options": [("A", "目前沒有負債。", 4), ("B", "新臺幣 1–100,000 元。", 3), ("C", "新臺幣 100,001–500,000 元。", 2), ("D", "新臺幣 500,000 元以上。", 1)]},
    {"id": "Q17", "zh": "如果突然需要支付 30,000 元急用支出，您能如何應付？", "en": "How would you handle sudden 30k NTD expense?",
     "options": [("A", "無法應付，需要額外借貸。", 1), ("B", "可以應付，但需延後其他支出。", 2), ("C", "可以現有資金支付，但資金明顯減少。", 3), ("D", "可輕鬆應付，不影響原本規劃。", 4)]},
    {"id": "Q18", "zh": "您目前的可投資資金，多久之內不需要拿來應急？", "en": "How long can funds remain untouched?",
     "options": [("A", "不到一年。", 1), ("B", "超過 1 年至 3 年。", 2), ("C", "超過 3 年至 5 年。", 3), ("D", "超過 5 年。", 4)]},
    {"id": "Q19", "zh": "這筆資金的主要用途是？", "en": "Primary purpose of this investment?",
     "options": [("A", "緊急預備金", 1), ("B", "買房頭期款", 2), ("C", "子女教育基金", 3), ("D", "退休資產", 4), ("E", "其他", 2)]},
    {"id": "Q20", "zh": "如果身邊朋友投資報酬率比你高很多，你的反應是？", "en": "Reaction if friends get much higher returns?",
     "options": [("A", "保持原有策略，不受影響。", 1), ("B", "考慮調整投資方式。", 2), ("C", "感到焦慮，想追趕報酬。", 3), ("D", "覺得自己投資失敗。", 4)]}
]

def get_preset_answers(profile_id):
    """Convert a complete set of option letters into the questionnaire's original scores."""
    answers_by_id = PRESET_PROFILES[profile_id]["answers"]
    question_ids = {question["id"] for question in QUESTIONS}
    if set(answers_by_id) != question_ids:
        raise ValueError(f"{profile_id} 預設情境的答案必須完整對應所有問卷題目。")

    scores = {}
    for question in QUESTIONS:
        selected_option = answers_by_id[question["id"]]
        option_scores = {
            option[0]: option[2] for option in question["options"]
        }
        if selected_option not in option_scores:
            raise ValueError(
                f"{profile_id} 預設情境在 {question['id']} 使用了無效選項。"
            )
        scores[question["id"]] = option_scores[selected_option]
    return scores


def score_assessment(answers):
    """Use the same questionnaire scoring rules for preset and user-provided answers."""
    risk_raw = sum(answers[f"Q{i}"] for i in range(1, 6))
    risk_norm = round((risk_raw - 5) / 15 * 100, 1)

    if risk_norm <= 33.3:
        investor_type = "保守型投資人 (Conservative)"
    elif risk_norm <= 66.6:
        investor_type = "穩健型投資人 (Moderate)"
    else:
        investor_type = "積極型投資人 (Aggressive)"

    fam_norm = round((answers["Q6"] - 1) / 3 * 100, 1)
    fin_raw = sum(answers[f"Q{i}"] for i in range(13, 19))
    fin_norm = round((fin_raw - 6) / 18 * 100, 1)
    return {
        "risk_norm": risk_norm,
        "investor_type": investor_type,
        "fam_norm": fam_norm,
        "fin_norm": fin_norm,
        "intersection": min(risk_norm, fin_norm, fam_norm),
    }


def render_demo_profile(profile):
    """Render the fictional persona and financial facts as a read-only table."""
    emergency_reserve = profile["monthly_expenses"] * profile["reserve_months"]
    rows = [
        ("姓名與年齡", f"{profile['full_name']}，{profile['age']} 歲"),
        ("身分與職業", f"{profile['identity']}；{profile['occupation']}"),
        ("背景說明", profile["background"]),
        ("收入來源", profile["income_source"]),
        ("每月收入", f"NT$ {profile['monthly_income']:,}"),
        ("每月必要支出", f"NT$ {profile['monthly_expenses']:,}"),
        ("每月可儲蓄金額", f"NT$ {profile['monthly_savings']:,}"),
        ("現有現金儲蓄", f"NT$ {profile['cash_savings']:,}"),
        ("預計投資金額", f"NT$ {profile['planned_investment']:,}"),
        ("投資目標", profile["investment_goal"]),
        ("投資風格", profile["investment_style"]),
        ("投資期限", profile["investment_horizon"]),
        (
            "緊急預備金",
            f"{profile['reserve_months']} 個月，NT$ {emergency_reserve:,}",
        ),
        ("風險承受意願", f"{profile['risk_willingness']}/100"),
        ("流動性需求", profile["liquidity_need"]),
        ("投資經驗", profile["investment_experience"]),
    ]
    st.caption("以下為課堂展示用 DEMO 虛構資料，非真實投資人資料；此資料為唯讀。")
    st.table(pd.DataFrame(rows, columns=["資料項目", "模擬人物資料"]))

# =========================================================
# 4. 狀態初始化
# =========================================================
if "current_q" not in st.session_state:
    st.session_state.current_q = 0
if "answers" not in st.session_state:
    st.session_state.answers = {}
if "submitted" not in st.session_state:
    st.session_state.submitted = False
if "selected_profile" not in st.session_state:
    st.session_state.selected_profile = None

# 標題區
st.title("🤖 理財機器人：數位投資者輪廓 × MPT 資產配置系統")
st.caption("結合 Investor Risk Profiling、行為財務學分析與現代投資組合理論（MPT）動態求解最適權重。")
st.caption(f"市場價格資料來源：{DATA_SOURCE_LABEL}")
if DATA_SOURCE_WARNING:
    st.warning(DATA_SOURCE_WARNING)

# =========================================================
# 5. 問卷翻頁互動介面 (Wizard)
# =========================================================
if not st.session_state.submitted:
    st.subheader("選擇使用方式")
    entry_mode = st.radio(
        "您想如何開始？",
        ["模擬人物分析模式", "自行填寫問卷（真實使用者模式）"],
        horizontal=True,
        key="entry_mode",
    )
    if entry_mode == "模擬人物分析模式":
        st.caption("選擇一位虛構人物；背景、財務及風險資料會自動載入並以唯讀方式呈現。")
        selected_profile_id = st.selectbox(
            "選擇模擬人物",
            options=list(PRESET_PROFILES),
            format_func=lambda profile_id: PRESET_PROFILES[profile_id]["name"],
            key="preset_profile_choice",
        )
        selected_profile = PRESET_PROFILES[selected_profile_id]
        render_demo_profile(selected_profile)
        if st.button(
            "使用此人物進行資產配置分析",
            key="analyze_demo_profile",
            use_container_width=True,
        ):
            st.session_state.answers = get_preset_answers(selected_profile_id)
            st.session_state.selected_profile = selected_profile_id
            st.session_state.submitted = True
            st.rerun()
    else:
        total_q = len(QUESTIONS)
        curr_idx = st.session_state.current_q
        q_data = QUESTIONS[curr_idx]

        st.progress((curr_idx + 1) / total_q)
        st.markdown(f"**進度：第 {curr_idx + 1} 題 / 共 {total_q} 題**")
        st.markdown(f"""
        <div class="card">
            <h3 style="color:#38bdf8; margin-bottom: 4px;">{q_data['id']}. {q_data['zh']}</h3>
            <p style="color:#94a3b8; font-size:14px; margin-bottom: 20px;">{q_data['en']}</p>
        </div>
        """, unsafe_allow_html=True)

        opt_labels = [f"{opt[0]}. {opt[1]}" for opt in q_data["options"]]
        opt_score_map = {f"{opt[0]}. {opt[1]}": opt[2] for opt in q_data["options"]}

        prev_selected_score = st.session_state.answers.get(q_data["id"], None)
        default_idx = None
        if prev_selected_score is not None:
            for idx, opt in enumerate(q_data["options"]):
                if opt[2] == prev_selected_score:
                    default_idx = idx

        choice = st.radio(
            "請選擇符合您的答案：",
            options=opt_labels,
            index=default_idx,
            key=f"radio_{q_data['id']}",
            label_visibility="collapsed"
        )

        col1, col2, col3 = st.columns([1, 4, 1])
        with col1:
            if curr_idx > 0:
                if st.button("⬅ 上一題"):
                    st.session_state.current_q -= 1
                    st.rerun()

        with col3:
            if curr_idx < total_q - 1:
                if st.button("下一題 ➡"):
                    if choice:
                        st.session_state.answers[q_data["id"]] = opt_score_map[choice]
                        st.session_state.current_q += 1
                        st.rerun()
                    else:
                        st.warning("請先選取答案！")
            elif st.button("🚀 提交分析"):
                if choice:
                    st.session_state.answers[q_data["id"]] = opt_score_map[choice]
                    st.session_state.selected_profile = None
                    st.session_state.submitted = True
                    st.rerun()

# =========================================================
# 6. MPT 分析結果儀表板
# =========================================================
else:
    if st.session_state.selected_profile:
        selected_profile_id = st.selectbox(
            "切換模擬人物",
            options=list(PRESET_PROFILES),
            index=list(PRESET_PROFILES).index(st.session_state.selected_profile),
            format_func=lambda profile_id: PRESET_PROFILES[profile_id]["name"],
            key="analysis_profile_selector",
        )
        if selected_profile_id != st.session_state.selected_profile:
            st.session_state.selected_profile = selected_profile_id
            st.session_state.answers = get_preset_answers(selected_profile_id)
            st.session_state.user_weights = {}
            for key in list(st.session_state):
                if key.startswith(("slider_", "current_weight_")):
                    del st.session_state[key]
            for key in (
                "cached_risk_norm",
                "cached_effective_risk_score",
                "cached_issuer_cap",
                "issuer_cap",
                "turnover_budget",
            ):
                st.session_state.pop(key, None)
            st.rerun()

    ans = st.session_state.answers

    assessment = score_assessment(ans)
    risk_norm = assessment["risk_norm"]
    investor_type = assessment["investor_type"]
    fam_norm = assessment["fam_norm"]
    fin_norm = assessment["fin_norm"]
    intersection = assessment["intersection"]

    if st.session_state.selected_profile:
        profile = PRESET_PROFILES[st.session_state.selected_profile]
        st.subheader("模擬人物背景與財務資料")
        st.caption(profile["description"])
        render_demo_profile(profile)
    else:
        st.info("個人化評估結果：此分析依據您填寫的問卷答案計算。")

    if st.session_state.selected_profile:
        profile = PRESET_PROFILES[st.session_state.selected_profile]
        investment_goal = profile["investment_goal"]
        horizon_label = profile["investment_horizon"]
        current_stress_score = profile["risk_willingness"]
        total_capital = profile["cash_savings"]
        monthly_expenses = profile["monthly_expenses"]
        reserve_months = profile["reserve_months"]
        planned_investment = profile["planned_investment"]
    else:
        st.subheader("適合度與投資限制")
        st.caption("問卷分數只是輸入之一；此原型將財務承受力、目標年限與當下風險狀態納入配置分數，並套用單一標的上限及換手率限制。")
        profile_col1, profile_col2 = st.columns(2)
        with profile_col1:
            investment_goal = st.selectbox(
                "投資目標",
                ["退休", "教育基金", "購屋", "其他"],
                key="investment_goal",
            )
            horizon_label = st.selectbox(
                "預計使用資金時間",
                ["1 年內", "1–3 年", "3–5 年", "5–10 年", "10 年以上"],
                index=3,
                key="investment_horizon",
            )
        with profile_col2:
            current_stress_score = st.slider(
                "目前承受市場波動的把握度",
                min_value=0,
                max_value=100,
                value=100,
                step=5,
                help="這是自我回報的風險狀態，不是 LLM/NLP 情緒分析。",
                key="current_stress_score",
            )
            total_capital = st.number_input(
                "預計投入總金額 (TWD)",
                min_value=1000,
                max_value=100000000,
                value=500000,
                step=50000,
                key="investment_capital",
            )
            monthly_expenses = st.number_input(
                "每月必要支出 (TWD)",
                min_value=0,
                max_value=5000000,
                value=30000,
                step=5000,
                key="monthly_expenses",
            )
            reserve_months = st.number_input(
                "預留緊急現金月數",
                min_value=0,
                max_value=24,
                value=6,
                step=1,
                key="reserve_months",
            )
        planned_investment = total_capital

    horizon_score_cap = {
        "1 年內": 20.0,
        "1–3 年": 40.0,
        "3–5 年": 60.0,
        "5–10 年": 80.0,
        "10 年以上": 100.0,
    }[horizon_label]
    liquidity_reserve = float(monthly_expenses * reserve_months)
    available_after_reserve = float(total_capital - liquidity_reserve)
    investable_capital = min(float(planned_investment), available_after_reserve)
    if st.session_state.selected_profile:
        investable_capital = calculate_demo_investable_capital(profile)
    st.info(
        f"目標：{investment_goal}｜流動性預留：NT$ {liquidity_reserve:,.0f}｜"
        f"可投資金額：NT$ {investable_capital:,.0f}"
    )
    if investable_capital <= 0:
        st.error("投入金額須高於流動性預留，才能產生投資配置建議。")
        st.stop()

    default_current_weight = 100.0 / NUM_ASSETS
    with st.expander("目前持有比例與交易限制", expanded=False):
        st.caption("若是新投資組合，保留等權重預設即可。換手率採權重 L1 距離計算；本工具只產生建議，不會下單。")
        current_weight_values = []
        current_weight_columns = st.columns(3)
        for index, asset in enumerate(ASSETS):
            with current_weight_columns[index % 3]:
                current_weight_values.append(
                    st.number_input(
                        f"{asset} 目前權重 (%)",
                        min_value=0.0,
                        max_value=100.0,
                        value=default_current_weight,
                        step=1.0,
                        key=f"current_weight_{index}",
                    )
                )
        current_weight_total = float(sum(current_weight_values))
        if current_weight_total <= 0:
            st.error("目前持有比例總和必須大於 0。")
            st.stop()
        current_weights = np.asarray(current_weight_values, dtype=float) / current_weight_total
        st.caption(f"輸入權重總和 {current_weight_total:.1f}%；系統會正規化為 100%。")
        issuer_cap = st.slider(
            "單一標的權重上限 (%)",
            min_value=int(np.ceil(100 / NUM_ASSETS)),
            max_value=100,
            value=max(int(np.ceil(100 / NUM_ASSETS)), min(35, 100)),
            step=1,
            key="issuer_cap",
        ) / 100.0
        turnover_budget = st.slider(
            "最大換手率預算 (權重 L1 距離)",
            min_value=0.0,
            max_value=2.0,
            value=0.8,
            step=0.1,
            key="turnover_budget",
        )
    minimum_turnover_for_cap = 2.0 * float(
        np.maximum(current_weights - issuer_cap, 0.0).sum()
    )
    if turnover_budget + 1e-9 < minimum_turnover_for_cap:
        st.error(
            f"目前持倉與單一標的上限至少需要 {minimum_turnover_for_cap:.2f} "
            "的權重 L1 換手率，請提高換手率預算或調高標的上限。"
        )
        st.stop()

    effective_risk_score = min(
        risk_norm, fin_norm, horizon_score_cap, float(current_stress_score)
    )
    risk_aversion = risk_aversion_from_score(effective_risk_score)
    st.caption(
        f"模型版本 {MODEL_VERSION}｜有效適合度分數 {effective_risk_score:.1f}/100 "
        f"(意願、財務承受力、年限及當下狀態取較保守值)｜"
        f"風險規避係數 A = {risk_aversion:.2f}"
    )

    # 執行 MPT 數學最佳化
    try:
        opt_weights, opt_r, opt_vol = optimize_portfolio_for_user(
            effective_risk_score,
            max_asset_weight=issuer_cap,
            reference_weights=current_weights,
            turnover_budget=turnover_budget,
        )
        mvp_w, mvp_r, mvp_vol = get_mvp()
        tan_w, tan_r, tan_vol = get_tangency()
        ef_vols, ef_rets = get_efficient_frontier()
    except (RuntimeError, ValueError) as exc:
        st.error(f"投資組合求解失敗，請檢查資產資料與限制條件：{exc}")
        st.stop()

    # =====================================================
    # 作業四：Black-Litterman 個人化投資觀點設定
    # =====================================================
    st.markdown("---")
    st.header("🧭 作業四：Black–Litterman 個人化投資觀點")
    st.caption("投資人只需選擇看法與信心程度；系統會將教學用假設轉換為 Black–Litterman 觀點。")

    BL_TAU = 0.05
    st.caption(
        f"利率資料期間：{RATE_START_DATE:%Y-%m-%d} 至 {RATE_END_DATE:%Y-%m-%d}，"
        f"有效對齊 {RATE_OBSERVATIONS} 個交易日。無風險利率取對齊期間平均年化值；"
        "市場風險溢酬取每日欄位平均後乘以 252 年化。"    
    )

    st.info(
        "Black–Litterman 基準是 Excel 六檔上市個股構成的市值加權 DEMO 參考組合，"
        "不是台灣全市場權重。個股市值以訓練期起始日計算；本工作簿沒有 ETF，"
        "也不將公司市值與基金規模混合。訓練期之後資料不參與基準設定。"
    )
    market_weights = MARKET_WEIGHTS
    with st.expander("檢視 DEMO 基準權重、市值來源與基準日期"):
        st.caption(
            f"市值資料來源：Excel「{DATA_SOURCE_FILE}」各資產工作表的「市值(百萬元)」欄；"
            f"基準日期：{MARKET_WEIGHT_DATE:%Y-%m-%d}。"
        )
        st.dataframe(
            pd.DataFrame({
                "資產": ASSETS,
                "資產種類": [ASSET_TYPES[asset] for asset in ASSETS],
                "基準日市值（百萬元）": MARKET_VALUES.loc[MARKET_WEIGHT_DATE].to_numpy(),
                "六檔個股 DEMO 權重": market_weights,
            }).style.format({
                "基準日市值（百萬元）": "{:,.0f}",
                "六檔個股 DEMO 權重": "{:.2%}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    try:
        pi, bl_delta, market_port_return, market_port_variance, raw_delta = calculate_market_prior(
            MEAN_RETURNS, COV_MATRIX, market_weights,
            MARKET_RISK_PREMIUM, RISK_FREE_RATE
        )
    except Exception as exc:
        st.error(f"市場均衡報酬計算失敗：{exc}")
        st.stop()

    st.markdown("#### ② 你對各標的未來一年的表現有什麼看法？")
    st.caption(
        "選擇「看好／中立／看壞」及信心程度即可。此 DEMO 將看法轉成相對市場均衡報酬 ±3 個百分點；"
        "信心低／中／高分別對應 30%／60%／85%。也可設定一個兩資產相對觀點。"
        "絕對 Q 為先驗報酬加減 3 個百分點；相對 Q 為年化超額報酬 ±3 個百分點。"
        "Omega 使用 τ·PΣPᵀ·(1-c)/c。所有量化幅度均為教學假設，不是預測或投資建議。"
    )
    sentiment_options = ["沒有看法", "看好", "中立", "看壞"]
    confidence_options = ["低", "中", "高"]
    sentiment_delta = {"看好": 0.03, "中立": 0.0, "看壞": -0.03}
    confidence_map = {"低": 0.30, "中": 0.60, "高": 0.85}
    selected_view_assets = []
    user_view_returns = {}
    user_confidences = {}
    view_columns = st.columns(3)
    for idx, asset in enumerate(ASSETS):
        with view_columns[idx % 3]:
            st.markdown(f"**{asset}**")
            sentiment = st.selectbox(
                f"{asset} 的看法",
                sentiment_options,
                key=f"bl_sentiment_{idx}",
            )
            confidence = st.selectbox(
                f"{asset} 的信心程度",
                confidence_options,
                index=1,
                key=f"bl_confidence_{idx}",
                disabled=sentiment == "沒有看法",
            )
        if sentiment != "沒有看法":
            selected_view_assets.append(asset)
            user_view_returns[asset] = float(
                pi[idx] + sentiment_delta[sentiment]
            )
            user_confidences[asset] = confidence_map[confidence]
    if not selected_view_assets:
        st.info("目前沒有設定投資觀點，BL 後驗報酬將等於市場均衡報酬。")
    P, Q, Omega = build_absolute_views(
        ASSETS, selected_view_assets, user_view_returns, user_confidences,
        COV_MATRIX, tau=BL_TAU
    )
    view_labels = [f"{asset} 絕對觀點" for asset in selected_view_assets]
    relative_view_row = None
    relative_view_q = None
    with st.expander("新增一項兩資產相對觀點（選填）"):
        add_relative_view = st.checkbox(
            "我認為一項資產會優於／落後另一項資產",
            key="bl_enable_relative_view",
        )
        if add_relative_view:
            relative_columns = st.columns(3)
            outperforming_asset = relative_columns[0].selectbox(
                "比較資產",
                ASSETS,
                key="bl_relative_asset",
            )
            comparator_options = [asset for asset in ASSETS if asset != outperforming_asset]
            compared_asset = relative_columns[1].selectbox(
                "相對標的",
                comparator_options,
                key="bl_relative_comparator",
            )
            relative_direction = relative_columns[2].selectbox(
                "相對看法",
                ["優於", "落後"],
                key="bl_relative_direction",
            )
            relative_confidence_label = st.selectbox(
                "相對觀點信心",
                confidence_options,
                index=1,
                key="bl_relative_confidence",
            )
            relative_row = np.zeros(NUM_ASSETS, dtype=float)
            relative_sign = 1.0 if relative_direction == "優於" else -1.0
            relative_row[ASSETS.index(outperforming_asset)] = relative_sign
            relative_row[ASSETS.index(compared_asset)] = -relative_sign
            relative_q = relative_sign * 0.03
            relative_view_row = relative_row
            relative_view_q = relative_q
            relative_confidence = confidence_map[relative_confidence_label]
            P, Q, Omega = append_relative_bl_view(
                P, Q, Omega, relative_row, relative_q,
                relative_confidence, COV_MATRIX, BL_TAU,
            )
            view_labels.append(
                f"{outperforming_asset} {relative_direction} {compared_asset}"
            )
    if not view_labels:
        st.info("目前沒有設定投資觀點，BL 後驗報酬將等於市場均衡報酬。")
    mu_bl = calculate_black_litterman(pi, COV_MATRIX, P, Q, Omega, tau=BL_TAU)

    # MVO 與 BL 使用相同的風險分數、共變異數矩陣、權重限制及最佳化方法。
    try:
        bl_weights, bl_opt_return, bl_opt_vol = optimize_portfolio_with_returns(
            mu_bl,
            effective_risk_score,
            COV_MATRIX,
            max_asset_weight=issuer_cap,
            reference_weights=current_weights,
            turnover_budget=turnover_budget,
        )
    except (RuntimeError, ValueError) as exc:
        st.error(f"Black–Litterman 投資組合求解失敗：{exc}")
        st.stop()

    with st.expander("③ 檢視 BL 模型參數與計算結果", expanded=False):
        st.write(f"市場投資組合年化報酬（代理）：**{market_port_return:.2%}**")
        st.write(f"市場投資組合年化變異數：**{market_port_variance:.6f}**")
        st.write(f"Excel 年化市場風險溢酬：**{MARKET_RISK_PREMIUM:.2%}**")
        st.write(f"Excel 平均年化無風險利率：**{RISK_FREE_RATE:.2%}**")
        st.write(f"市場風險趨避係數 δ：**{bl_delta:.4f}**")
        if np.isfinite(raw_delta) and raw_delta <= 0:
            st.info("樣本市場超額報酬不為正，程式將 δ 設定為 0.10 的正值下限，以避免負風險趨避係數。")
        st.write(f"先驗不確定性係數 τ：**{BL_TAU:.2f}**")
        st.markdown("**市場均衡報酬 Π 與 BL 後驗報酬 μ_BL（年化）**")
        df_bl_returns = pd.DataFrame({
            "資產": ASSETS,
            "市場均衡報酬 Π (%)": pi * 100,
            "BL 後驗報酬 μ_BL (%)": mu_bl * 100
        })
        st.dataframe(
            df_bl_returns.style.format({
                "市場均衡報酬 Π (%)": "{:.2f}",
                "BL 後驗報酬 μ_BL (%)": "{:.2f}"
            }),
            use_container_width=True, hide_index=True
        )
        if len(view_labels) > 0:
            st.markdown("**投資觀點矩陣 P、觀點報酬 Q 與不確定性矩陣 Ω**")
            st.write("P：")
            st.dataframe(pd.DataFrame(P, columns=ASSETS, index=view_labels), use_container_width=True)
            st.write("Q（年化報酬）：")
            st.dataframe(pd.DataFrame({"觀點": view_labels, "Q (%)": Q * 100}), use_container_width=True, hide_index=True)
            st.write("Ω（觀點不確定性）：")
            st.dataframe(pd.DataFrame(Omega, index=view_labels, columns=view_labels).style.format("{:.6f}"), use_container_width=True)

    # 成果橫幅
    st.markdown(f"""
    <div class="card" style="border-left: 6px solid #06b6d4;">
        <span class="badge">評估結果確認</span>
        <h2 style="color:dark; margin:8px 0;">{investor_type}</h2>
        <p style="color:#ffffff; font-size:14px; margin:0;">
    </div>
    """, unsafe_allow_html=True)

    # 三大指標卡
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("風險偏好 (Attitude)", f"{risk_norm} / 100")
    m2.metric("財務承受力 (Capacity)", f"{fin_norm} / 100")
    m3.metric("投資經驗 (Familiarity)", f"{fam_norm} / 100")
    m4.metric("適性交集邊界", f"{intersection} %")

    # 雷達圖與診斷
    c_left, c_right = st.columns([1, 1])
    with c_left:
        st.subheader("📊 三維度輪廓雷達圖")
        fig_radar = go.Figure(data=go.Scatterpolar(
            r=[risk_norm, fin_norm, fam_norm],
            theta=['風險偏好', '財務承受力', '投資熟悉度'],
            fill='toself',
            fillcolor='rgba(6, 182, 212, 0.25)',
            line=dict(color='#06b6d4', width=2)
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], color="#64748b"),
                angularaxis=dict(color="black"),
                bgcolor="rgba(0,0,0,0)"
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=30, r=30, t=20, b=20)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with c_right:
        st.subheader("🧠 行為財務學偏差診斷")
        insights = []
        if ans.get("Q7", 1) >= 3:
            insights.append("⚠️ **急跌恐慌傾向**：市場劇烈震盪時容易焦慮，建議拉長檢視週期，避免非理性殺跌。")
        if ans.get("Q8", 1) >= 3:
            insights.append("⚠️ **處置效應（損失規避）**：痛恨實現虧損而容易套牢，進場時務必先設立客觀出場原則。")
        if ans.get("Q9", 1) >= 3:
            insights.append("⚠️ **從眾效應（FOMO 心理）**：容易受熱門話題吸引，請確認配置與長期理財目標一致。")
        if not insights:
            insights.append("✅ **心理素質成熟**：具備高度紀律性，能冷靜遵循量化模型進行長期資產配置。")
        for text in insights:
            st.info(text)

    st.divider()
    # ==================================================
    # [新增] 作業目標 3：資產報酬率、共變異數矩陣與投資組合風險展示
    # =====================================================
    with st.expander("📌 查看核心金融數據：資產報酬率、風險、共變異數矩陣與投資組合風險公式", expanded=False):
        st.markdown("#### 1. 個別標的年化預期報酬率與波動度")
        # 計算個別資產年化標準差
        asset_vols = [np.sqrt(COV_MATRIX[i, i]) for i in range(NUM_ASSETS)]
        df_asset_stat = pd.DataFrame({
            "證券標的代碼": ASSETS,
            "年化預期報酬率 (E(R))": [f"{r * 100:.2f} %" for r in MEAN_RETURNS],
            "年化波動度 (標準差 σ)": [f"{v * 100:.2f} %" for v in asset_vols],
            "個別夏普值 (Excel Rf)": [
                f"{(r - RISK_FREE_RATE) / v:.2f}" if v > 1e-12 else "0.00"
                for r, v in zip(MEAN_RETURNS, asset_vols)
            ]
        })
        st.dataframe(df_asset_stat, use_container_width=True, hide_index=True)

        col_cov, col_corr = st.columns(2)
        with col_cov:
            st.markdown("#### 2. 年化共變異數矩陣 (Covariance Matrix, Σ)")
            st.caption("反映不同資產間價格變動的連動程度（單位：年化變異數）。")
            df_cov = pd.DataFrame(COV_MATRIX, index=ASSETS, columns=ASSETS)
            # 格式化呈現小數點後 5 位
            st.dataframe(df_cov.style.format("{:.5f}"), use_container_width=True)

        with col_corr:
            st.markdown("#### 3. 資產相關係數熱力圖 (Correlation Matrix)")
            st.caption("相關係數介於 -1 到 +1 之間，數值越低越能發揮資產配置的分散風險效果。")
            std_diag = np.sqrt(np.diag(COV_MATRIX))
            corr_matrix = COV_MATRIX / np.outer(std_diag, std_diag)
            
            fig_corr = go.Figure(data=go.Heatmap(
                z=corr_matrix,
                x=ASSETS,
                y=ASSETS,
                colorscale="Blues",
                zmin=-1, zmax=1,
                text=np.around(corr_matrix, 2),
                texttemplate="%{text}",
                showscale=True
            ))
            fig_corr.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("#### 4. 投資組合風險與報酬計算數學公式驗證")
        st.latex(r"E(R_p) = \mathbf{w}^T \boldsymbol{\mu} = \sum_{i=1}^N w_i E(R_i)")
        st.latex(r"\sigma_p = \sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}} = \sqrt{\sum_{i=1}^N \sum_{j=1}^N w_i w_j \sigma_{ij}}")
        st.info(fr"""
        **當前最適投資組合數值實證結果：**
        * 投資組合預期年化報酬率 $E(R_p)$：**{opt_r * 100:.2f} %**
        * 投資組合年化波動風險 $\sigma_p$：**{opt_vol * 100:.2f} %**
        * 夏普比率 (Sharpe Ratio, Excel 無風險利率)：**{calculate_portfolio_sharpe(opt_r, opt_vol):.2f}**
        """)
    # =====================================================
    # 功能 1：效率前緣圖與三大組合概念解說
    # =====================================================
    # 動態計算「與問卷邊界完全一致」的波動率切點（徹底消除落點與屬性不一致問題）
    _, _, vol_c_edge = optimize_portfolio_for_user(0.0)      # 最極端保守點 (分數 0)
    _, _, vol_cm_cut = optimize_portfolio_for_user(33.33)    # 保守 / 穩健 分界線 (分數 33.3)
    _, _, vol_ma_cut = optimize_portfolio_for_user(66.66)    # 穩健 / 積極 分界線 (分數 66.6)
    _, _, vol_a_edge = optimize_portfolio_for_user(100.0)    # 最極端積極點 (分數 100)

    # 圖表整體 X 軸範疇
    all_vols = [v * 100 for v in ef_vols] + [mvp_vol * 100, tan_vol * 100, opt_vol * 100]
    x_chart_min = min(all_vols) * 0.95
    x_chart_max = max(all_vols) * 1.05

    # 定義精確的三大風險區間（百分比 %）
    risk_zones = [
        {"name": "保守型", "x0": x_chart_min, "x1": vol_cm_cut * 100, "color": "#10b981", "type_key": "保守型"},
        {"name": "穩健型", "x0": vol_cm_cut * 100, "x1": vol_ma_cut * 100, "color": "#06b6d4", "type_key": "穩健型"},
        {"name": "積極型", "x0": vol_ma_cut * 100, "x1": x_chart_max, "color": "#f43f5e", "type_key": "積極型"}
    ]

    # =====================================================
    # [新] Figure 1. 效率前緣與三種投資人落點標註
    # =====================================================
    benchmarks = get_three_benchmark_profiles()

    fig_ef = go.Figure()

    # 1. 背景分區遮罩（保留你原本設計的高質感分區）
    for rz in risk_zones:
        is_matched = (rz["type_key"] in investor_type)
        bg_color = "rgba(6, 182, 212, 0.18)" if is_matched else "rgba(148, 163, 184, 0.05)"
        fig_ef.add_vrect(
            x0=rz["x0"], x1=rz["x1"],
            fillcolor=bg_color, layer="below",
            line=dict(color=rz["color"] if is_matched else "rgba(148, 163, 184, 0.25)", width=2 if is_matched else 1),
            annotation_text=f"{rz['name']}", annotation_position="top left",
            annotation_font=dict(color=rz["color"] if is_matched else "#94a3b8", size=11)
        )

    # 2. 效率前緣曲線
    fig_ef.add_trace(go.Scatter(
        x=[v * 100 for v in ef_vols], y=[r * 100 for r in ef_rets],
        mode='lines', name='效率前緣 (Efficient Frontier)',
        line=dict(color='#0284c7', width=3.5)
    ))

    # 3. 作業核心要求：標記三大標準投資人類型落點 (Figure 1)
    pts_config = {
        "Conservative (保守型)": {"color": "#10b981", "symbol": "circle", "pos": "top left"},
        "Moderate (穩健型)": {"color": "#06b6d4", "symbol": "square", "pos": "top center"},
        "Aggressive (積極型)": {"color": "#f43f5e", "symbol": "diamond", "pos": "bottom right"}
    }
    for p_name, cfg in pts_config.items():
        data = benchmarks[p_name]
        fig_ef.add_trace(go.Scatter(
            x=[data["vol"] * 100], y=[data["ret"] * 100],
            mode='markers+text', name=p_name,
            marker=dict(color=cfg["color"], size=13, symbol=cfg["symbol"], line=dict(color="#ffffff", width=1.5)),
            text=[p_name.split()[0]], textposition=cfg["pos"],
            textfont=dict(color=cfg["color"], size=12, family="Segoe UI")
        ))

    # 4. MVP 與 Tangency 輔助點
    fig_ef.add_trace(go.Scatter(
        x=[mvp_vol * 100], y=[mvp_r * 100],
        mode='markers', name='MVP (最小變異)',
        marker=dict(color='#64748b', size=9, symbol='x')
    ))

    # 5. 當前填答者專屬落點
    fig_ef.add_trace(go.Scatter(
        x=[opt_vol * 100], y=[opt_r * 100],
        mode='markers+text', name='★ 您的評測落點',
        marker=dict(color='#8b5cf6', size=16, symbol='star', line=dict(color='#ffffff', width=2)),
        text=['★ 您的落點'], textposition='top right',
        textfont=dict(color='#8b5cf6', size=13)
    ))

    fig_ef.update_layout(
        title="<b>Figure 1. Efficient Frontier and Investor-Specific Optimal Portfolios</b>",
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Portfolio Risk / 年化波動率 (σ %)",
        yaxis_title="Expected Return / 年化預期報酬率 (E(R) %)",
        xaxis=dict(range=[x_chart_min, x_chart_max], showgrid=True, gridcolor="#e2e8f0"),
        yaxis=dict(showgrid=True, gridcolor="#e2e8f0"),
        height=480,
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center")
    )
    st.plotly_chart(fig_ef, use_container_width=True)
    st.caption("▲ 圖表已標示作業規定之 Conservative、Moderate、Aggressive 三大標準落點，以及您專屬的最適投資組合點。")
    st.subheader("📈 1. 效率前緣曲線與三大經典組合解析")
    # 概念說明卡片
    st.markdown("""
    <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px; margin-bottom: 20px;">
        <h4 style="margin-top:0; color:#0f172a;">💡 三大經典投資組合是什麼？</h4>
        <ul style="color:#334155; line-height: 1.8; font-size: 14px; margin-bottom: 0;">
            <li><b>♦ 最小變異組合 (MVP, Minimum Variance Portfolio)：</b>全市場<b>波動度最小、風險最低</b>的組合（位於效率前緣最左端）。追求資產抗跌與本金安全，適合無法忍受帳面起伏的保守投資人。</li>
            <li><b>▲ 最高夏普組合 (Tangency Portfolio)：</b>每承擔 1 單位波動風險所換得超額報酬最高的組合（即<b>投資 CP 值最高點</b>）。是現代投資組合理論中資本配置線的切點。</li>
            <li><b>★ 您的最適配置組合 (Optimal Portfolio)：</b>由系統根據您的<b>風險偏好、年齡與資金耐受力</b>，透過二次效用最佳化模型量身算出的落點，追求在您最舒適的心態下獲得最高預期收益。</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # 比較差異簡表
    comp_data = {
        "指標 / 組合": ["最小變異組合 (MVP)", "最高夏普組合 (Tangency)", "您的專屬最適組合 (Optimal)"],
        "核心哲學": ["本金安全第一，波動最小", "報酬風險性價比最高 (CP值最高)", "量身定制，心理拿得最安穩"],
        "波動風險 (σ)": [f"{mvp_vol*100:.1f} % (最低)", f"{tan_vol*100:.1f} % (中高)", f"{opt_vol*100:.1f} % (最適化)"],
        "年化預期報酬": [f"{mvp_r*100:.1f} %", f"{tan_r*100:.1f} %", f"{opt_r*100:.1f} %"],
        "適合族群": ["極度保守、即期退休族", "追求市場長期效率之穩健族", f"當前匹配：{investor_type.split()[0]}"]
    }
    st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)
    # =====================================================
    # [新增] Figure 2. 資產配置橫向堆疊比較圖 (作業必備)
    # =====================================================
    st.markdown("---")
    st.subheader("📊 Figure 2. Optimal Asset Allocation by Investor Profile")
    st.caption("由 Python 二次規劃求解之三種風險屬性（Conservative、Moderate、Aggressive）及當前使用者的最適權重分佈對照圖。")

    palette = ['#0284c7', '#0d9488', '#16a34a', '#ca8a04', '#ea580c', '#e11d48', '#9333ea', '#64748b']
    y_categories = ["Conservative", "Moderate", "Aggressive", "★ Your Profile"]
    fig_alloc = go.Figure()

    for idx, ticker in enumerate(ASSETS):
        x_percentages = [
            round(benchmarks["Conservative (保守型)"]["weights"][idx] * 100, 1),
            round(benchmarks["Moderate (穩健型)"]["weights"][idx] * 100, 1),
            round(benchmarks["Aggressive (積極型)"]["weights"][idx] * 100, 1),
            round(opt_weights[idx] * 100, 1)
        ]
        fig_alloc.add_trace(go.Bar(
            y=y_categories,
            x=x_percentages,
            name=str(ticker),
            orientation='h',
            marker=dict(color=palette[idx % len(palette)]),
            text=[f"{v:.1f}%" if v >= 5 else "" for v in x_percentages],
            textposition='inside',
            insidetextanchor='middle'
        ))

    fig_alloc.update_layout(
        barmode='stack',
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="資產配置權重百分比 (%)", range=[0, 100], showgrid=True, gridcolor="#e2e8f0"),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=20, r=20, t=30, b=30),
        legend=dict(orientation="h", y=-0.3, x=0.5, xanchor="center")
    )
    st.plotly_chart(fig_alloc, use_container_width=True)
    st.markdown("---")

    # =====================================================
    # 作業四：MVO vs Black-Litterman 比較
    # =====================================================
    st.header("📊 MVO 與 Black–Litterman 模型比較")
    st.caption("兩種模型採用相同歷史共變異數矩陣、相同問卷風險趨避係數、相同不放空限制；主要差異為預期報酬來源。")

    mvo_sharpe = calculate_portfolio_sharpe(opt_r, opt_vol, RISK_FREE_RATE)
    bl_sharpe = calculate_portfolio_sharpe(bl_opt_return, bl_opt_vol, RISK_FREE_RATE)

    metric_cols = st.columns(3)
    metric_cols[0].metric("MVO 年化預期報酬", f"{opt_r:.2%}")
    metric_cols[1].metric("BL 年化預期報酬", f"{bl_opt_return:.2%}", f"{(bl_opt_return-opt_r)*100:+.2f} 個百分點")
    metric_cols[2].metric("BL 年化波動率", f"{bl_opt_vol:.2%}", f"{(bl_opt_vol-opt_vol)*100:+.2f} 個百分點")
    comparison_table = pd.DataFrame({
        "績效指標": ["年化預期報酬", "年化波動率", "Sharpe Ratio"],
        "傳統 MVO": [f"{opt_r:.2%}", f"{opt_vol:.2%}", f"{mvo_sharpe:.3f}"],
        "Black–Litterman": [f"{bl_opt_return:.2%}", f"{bl_opt_vol:.2%}", f"{bl_sharpe:.3f}"]
    })
    st.dataframe(comparison_table, use_container_width=True, hide_index=True)

    col_compare1, col_compare2 = st.columns(2)
    with col_compare1:
        fig_weights_compare = go.Figure()
        fig_weights_compare.add_trace(go.Bar(
            x=ASSETS, y=opt_weights * 100, name="傳統 MVO",
            marker_color="#0284c7"
        ))
        fig_weights_compare.add_trace(go.Bar(
            x=ASSETS, y=bl_weights * 100, name="Black–Litterman",
            marker_color="#10b981"
        ))
        fig_weights_compare.update_layout(
            title="MVO vs BL 最適資產權重",
            barmode="group", template="plotly_white",
            yaxis_title="配置權重 (%)", xaxis_title="資產",
            height=390, legend=dict(orientation="h", y=-0.25)
        )
        st.plotly_chart(fig_weights_compare, use_container_width=True)

    with col_compare2:
        fig_returns_compare = go.Figure()
        fig_returns_compare.add_trace(go.Bar(
            x=ASSETS, y=pi * 100, name="市場均衡報酬 Π",
            marker_color="#64748b"
        ))
        fig_returns_compare.add_trace(go.Bar(
            x=ASSETS, y=mu_bl * 100, name="BL 後驗報酬",
            marker_color="#8b5cf6"
        ))
        fig_returns_compare.update_layout(
            title="市場均衡報酬 vs BL 後驗報酬",
            barmode="group", template="plotly_white",
            yaxis_title="年化預期報酬 (%)", xaxis_title="資產",
            height=390, legend=dict(orientation="h", y=-0.25)
        )
        st.plotly_chart(fig_returns_compare, use_container_width=True)

    st.markdown("#### MPT 與 Black-Litterman 樣本外績效比較")
    st.caption(
        f"訓練期：{DATA_SPLIT['train_dates'][0]:%Y/%m/%d} 至 "
        f"{DATA_SPLIT['train_dates'][1]:%Y/%m/%d}；測試期："
        f"{DATA_SPLIT['test_dates'][0]:%Y/%m/%d} 至 "
        f"{DATA_SPLIT['test_dates'][1]:%Y/%m/%d}。"
        "權重只用訓練資料求解；測試期間採買入持有，權重隨市場價格自然漂移，"
        "不以測試報酬重新最佳化。進場交易成本以相對 DEMO 市值基準的單邊換手率估計。"
    )
    transaction_cost_bps = st.number_input(
        "樣本外回測估計單邊交易成本（基點）",
        min_value=0.0,
        max_value=500.0,
        value=10.0,
        step=1.0,
        key="oos_transaction_cost_bps",
    )
    test_returns = DATA_SPLIT["test_returns"]
    backtest_weights = {
        "MPT 最適投資組合": opt_weights,
        "Black-Litterman 最適投資組合": bl_weights,
        "市值加權 DEMO 基準": market_weights,
    }
    backtest_results = {}
    backtest_metrics_rows = []
    backtest_weight_rows = []
    nav_chart = go.Figure()
    for label, weights in backtest_weights.items():
        metrics, nav, ending_weights = buy_and_hold_backtest(
            test_returns,
            weights,
            risk_free_daily=TEST_RISK_FREE_DAILY,
            reference_weights=market_weights,
            transaction_cost_bps=transaction_cost_bps,
        )
        backtest_results[label] = {
            "metrics": metrics,
            "nav": nav,
            "weights": np.asarray(weights),
            "ending_weights": ending_weights,
        }
        backtest_metrics_rows.append({
            "投資組合": label,
            "累積報酬率": metrics["累積報酬率"],
            "年化報酬率": metrics["年化報酬率"],
            "年化波動率": metrics["年化波動率"],
            "Sharpe Ratio": metrics["Sharpe Ratio"],
            "最大回撤": metrics["最大回撤"],
            "單邊換手率": metrics["單邊換手率"],
            "進場成本": metrics["估計進場成本"],
        })
        nav_chart.add_trace(go.Scatter(
            x=nav.index, y=nav.values, mode="lines", name=label
        ))
        for index, asset in enumerate(ASSETS):
            backtest_weight_rows.append({
                "投資組合": label,
                "資產": asset,
                "期初訓練權重": float(weights[index]),
                "測試期末漂移權重": float(ending_weights[index]),
            })
    st.dataframe(
        pd.DataFrame(backtest_metrics_rows).style.format({
            "累積報酬率": "{:.2%}",
            "年化報酬率": "{:.2%}",
            "年化波動率": "{:.2%}",
            "Sharpe Ratio": "{:.3f}",
            "最大回撤": "{:.2%}",
            "單邊換手率": "{:.2%}",
            "進場成本": "{:.3%}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    nav_chart.update_layout(
        title="樣本外買入持有淨值（起始值 1.0，已扣估計進場成本）",
        xaxis_title="日期",
        yaxis_title="淨值",
        template="plotly_white",
        hovermode="x unified",
    )
    st.plotly_chart(nav_chart, use_container_width=True)
    with st.expander("檢視樣本外投資組合權重"):
        st.dataframe(
            pd.DataFrame(backtest_weight_rows).style.format({
                "期初訓練權重": "{:.2%}",
                "測試期末漂移權重": "{:.2%}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### 三個模擬人物：模型計算與樣本外比較")
    st.caption(
        "所有人物使用相同 Excel 訓練/測試期間、六檔市值 DEMO 基準與現有 CVXPY 求解器；"
        "下表人物 BL 欄採無額外觀點的市場先驗，當前選取人物另使用上方輸入的 BL 觀點。"
    )
    horizon_caps = {
        "1 年內": 20.0,
        "1–3 年": 40.0,
        "3–5 年": 60.0,
        "5–10 年": 80.0,
        "10 年以上": 100.0,
    }
    persona_rows = []
    persona_weight_rows = []
    for persona_id, persona in PRESET_PROFILES.items():
        persona_assessment = score_assessment(get_preset_answers(persona_id))
        persona_score = min(
            persona_assessment["risk_norm"],
            persona_assessment["fin_norm"],
            horizon_caps[persona["investment_horizon"]],
            float(persona["risk_willingness"]),
        )
        persona_mpt_weights, _, _ = optimize_portfolio_with_returns(
            MEAN_RETURNS,
            persona_score,
            COV_MATRIX,
            max_asset_weight=issuer_cap,
            reference_weights=market_weights,
            turnover_budget=2.0,
        )
        persona_bl_weights, _, _ = optimize_portfolio_with_returns(
            pi,
            persona_score,
            COV_MATRIX,
            max_asset_weight=issuer_cap,
            reference_weights=market_weights,
            turnover_budget=2.0,
        )
        for model_name, weights in (
            ("MPT", persona_mpt_weights),
            ("Black-Litterman（無額外觀點）", persona_bl_weights),
        ):
            metrics, _, _ = buy_and_hold_backtest(
                test_returns,
                weights,
                risk_free_daily=TEST_RISK_FREE_DAILY,
                reference_weights=market_weights,
                transaction_cost_bps=transaction_cost_bps,
            )
            row = {
                "模擬人物": persona["name"],
                "模型": model_name,
                "有效適合度分數": persona_score,
                "樣本外累積報酬": metrics["累積報酬率"],
                "樣本外年化波動": metrics["年化波動率"],
                "樣本外 Sharpe": metrics["Sharpe Ratio"],
                "樣本外最大回撤": metrics["最大回撤"],
            }
            row.update({
                f"{asset} 權重": float(weights[index])
                for index, asset in enumerate(ASSETS)
            })
            persona_rows.append(row)
            persona_weight_rows.append((persona_id, model_name, weights))
    st.dataframe(
        pd.DataFrame(persona_rows).style.format({
            "有效適合度分數": "{:.1f}",
            "樣本外累積報酬": "{:.2%}",
            "樣本外年化波動": "{:.2%}",
            "樣本外 Sharpe": "{:.3f}",
            "樣本外最大回撤": "{:.2%}",
            **{f"{asset} 權重": "{:.2%}" for asset in ASSETS},
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### 壓力測試（歷史窗口與明確標示的假設情境）")
    st.caption(
        "歷史壓力窗口只從訓練期 Excel 報酬中尋找最差連續 20 個交易日；"
        "情境測試為假設而非預測。六檔皆是個股，因此 -10%/-20%/-30% "
        "是同幅度股票市場代理衝擊，不能代表各公司或產業的真實風險差異。"
    )
    stress_weights = {
        "MPT（目前人物）": opt_weights,
        "Black-Litterman（目前人物）": bl_weights,
        "市值加權 DEMO 基準": market_weights,
    }
    for persona_id, model_name, weights in persona_weight_rows:
        stress_weights[
            f"{PRESET_PROFILES[persona_id]['name']} {model_name}"
        ] = weights
    scenario_rows = []
    contribution_rows = []
    for shock_pct in (-0.10, -0.20, -0.30):
        shock_vector = np.full(NUM_ASSETS, shock_pct, dtype=float)
        for label, weights in stress_weights.items():
            pnl, post_weights, contributions = equity_scenario_result(
                weights, shock_vector
            )
            scenario_rows.append({
                "情境": f"假設所有個股下跌 {abs(shock_pct):.0%}",
                "投資組合": label,
                "投資組合損益": pnl,
                "衝擊後最大資產權重": float(post_weights.max()),
            })
            for index, asset in enumerate(ASSETS):
                contribution_rows.append({
                    "情境": f"假設所有個股下跌 {abs(shock_pct):.0%}",
                    "投資組合": label,
                    "資產": asset,
                    "損失貢獻": float(contributions[index]),
                    "衝擊後權重": float(post_weights[index]),
                })

    volatility_shocks = -2.0 * np.sqrt(np.diag(COV_MATRIX) / TRADING_DAYS)
    for label, weights in stress_weights.items():
        pnl, post_weights, contributions = equity_scenario_result(
            weights, volatility_shocks
        )
        scenario_rows.append({
            "情境": "假設波動率升至訓練期 2 倍後，單日各資產下跌 1 個壓力標準差",
            "投資組合": label,
            "投資組合損益": pnl,
            "衝擊後最大資產權重": float(post_weights.max()),
        })
        for index, asset in enumerate(ASSETS):
            contribution_rows.append({
                "情境": "假設波動率升至訓練期 2 倍後，單日各資產下跌 1 個壓力標準差",
                "投資組合": label,
                "資產": asset,
                "損失貢獻": float(contributions[index]),
                "衝擊後權重": float(post_weights[index]),
            })
    st.dataframe(
        pd.DataFrame(scenario_rows).style.format({
            "投資組合損益": "{:.2%}",
            "衝擊後最大資產權重": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("檢視情境下各標的損失貢獻與衝擊後配置"):
        st.dataframe(
            pd.DataFrame(contribution_rows).style.format({
                "損失貢獻": "{:.2%}",
                "衝擊後權重": "{:.2%}",
            }),
            use_container_width=True,
            hide_index=True,
        )
    historical_stress_rows = []
    historical_contributions = []
    for label, weights in stress_weights.items():
        worst = historical_worst_window(RETURNS_DF, weights, window=20)
        historical_stress_rows.append({
            "投資組合": label,
            "訓練期最差 20 日窗口": (
                f"{worst['start']:%Y/%m/%d} 至 {worst['end']:%Y/%m/%d}"
            ),
            "窗口報酬": worst["cumulative_return"],
        })
        for index, asset in enumerate(ASSETS):
            historical_contributions.append({
                "投資組合": label,
                "最差 20 日窗口": f"{worst['start']:%Y/%m/%d} 至 {worst['end']:%Y/%m/%d}",
                "資產": asset,
                "估計損益貢獻": float(weights[index] * worst["asset_returns"][index]),
            })
    st.dataframe(
        pd.DataFrame(historical_stress_rows).style.format({"窗口報酬": "{:.2%}"}),
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("歷史壓力窗口的標的損益貢獻"):
        st.dataframe(
            pd.DataFrame(historical_contributions).style.format({
                "估計損益貢獻": "{:.2%}",
            }),
            use_container_width=True,
            hide_index=True,
        )
    st.warning(
        "Excel 未提供債券、利率存續期間、產業因子曝險或獨立市場指數回報，"
        "因此不計算利率衝擊損益，也無法聲稱六檔股票構成完整市場基準。"
    )

    st.markdown("#### 信心水準敏感度分析")
    st.caption("固定目前投資觀點 Q 與 DEMO 市值基準，將所有觀點的信心水準統一調整為 30%、60%、90%，觀察 BL 權重如何變化。")
    sensitivity_rows = []
    sensitivity_confidences = [0.30, 0.60, 0.90]
    if view_labels:
        for conf_level in sensitivity_confidences:
            sensitivity_map = {asset: conf_level for asset in selected_view_assets}
            P_s, Q_s, O_s = build_absolute_views(
                ASSETS, selected_view_assets, user_view_returns,
                sensitivity_map, COV_MATRIX, tau=BL_TAU
            )
            if relative_view_row is not None:
                P_s, Q_s, O_s = append_relative_bl_view(
                    P_s, Q_s, O_s, relative_view_row, relative_view_q,
                    conf_level, COV_MATRIX, BL_TAU,
                )
            mu_s = calculate_black_litterman(pi, COV_MATRIX, P_s, Q_s, O_s, tau=BL_TAU)
            w_s, r_s, v_s = optimize_portfolio_with_returns(
                mu_s,
                effective_risk_score,
                COV_MATRIX,
                max_asset_weight=issuer_cap,
                reference_weights=current_weights,
                turnover_budget=turnover_budget,
            )
            row = {
                "觀點信心水準": f"{conf_level:.0%}",
                "組合年化預期報酬": f"{r_s:.2%}",
                "組合年化波動率": f"{v_s:.2%}"
            }
            for i, asset in enumerate(ASSETS):
                row[f"{asset} 權重"] = f"{w_s[i]:.1%}"
            sensitivity_rows.append(row)
        st.dataframe(pd.DataFrame(sensitivity_rows), use_container_width=True, hide_index=True)
    else:
        st.info("請至少選擇一項投資觀點，才能進行信心水準敏感度分析。")

    st.info(
        "解讀提醒：BL 的後驗報酬是模型估計值，不代表未來實際報酬保證。"
        "本版本使用絕對觀點及簡化的信心—Ω 轉換方式；若要進行嚴謹實證研究，"
        "應另外校準觀點不確定性，並使用樣本外回測比較績效。"
    )

    st.markdown("---")
    
    # =====================================================
    # 功能 2：資金與經驗設定
    # =====================================================
    st.subheader("💰 2. 可投資金額配置")
    total_capital = investable_capital
    st.caption(
        f"依前述流動性預留計算，可投資本金為 NT$ {total_capital:,.0f}；"
        "現金預留未納入風險資產權重。"
    )

   # =====================================================
    # 功能 3：互動式配置表與甜甜圈圖（嚴格鎖定 100% 機制 - 防呆修復版）
    # =====================================================
    st.subheader("🥧 3. 最適資產配置權重表與圓餅圖")
    st.caption("投資標的權重上限為 100%；未配置部分會保留為現金，不會自動分配到其他標的。")

    # 股票清單或風險分數改變時，重新初始化配置權重
    saved_weights = st.session_state.get("user_weights", {})
    saved_assets = set(saved_weights.keys())
    current_assets = set(ASSETS)

    if (
        saved_assets != current_assets
        or st.session_state.get("cached_risk_norm") != risk_norm
        or st.session_state.get("cached_effective_risk_score") != effective_risk_score
        or st.session_state.get("cached_issuer_cap") != issuer_cap
    ):
        # 移除舊股票對應的拉桿狀態
        for ticker in saved_assets - current_assets:
            old_slider_key = f"slider_{ticker}"
            if old_slider_key in st.session_state:
                del st.session_state[old_slider_key]

        raw_pct = opt_weights * 100.0
        base_weights = np.floor(raw_pct).astype(int)
        remainder = int(100 - np.sum(base_weights))
        fractions = raw_pct - base_weights
        sorted_indices = np.argsort(-fractions)

        for i in range(remainder):
            base_weights[sorted_indices[i]] += 1

        st.session_state.user_weights = {}
        for i, ticker in enumerate(ASSETS):
            weight = int(base_weights[i])
            st.session_state.user_weights[ticker] = weight
            st.session_state[f"slider_{ticker}"] = weight

        st.session_state.cached_risk_norm = risk_norm
        st.session_state.cached_effective_risk_score = effective_risk_score
        st.session_state.cached_issuer_cap = issuer_cap
    col_sliders, col_chart = st.columns([1, 1])

    with col_sliders:
        st.write("##### 各標的配置比例 (可微調)：")
        current_sum = sum(st.session_state.user_weights.values())

        # 即時狀態與鎖定警示
        if current_sum >= 100:
            st.markdown("""
            <div style="background-color: #fef2f2; border: 1.5px solid #ef4444; border-radius: 10px; padding: 10px 14px; margin-bottom: 14px;">
                <span style="color: #b91c1c; font-weight: 700; font-size: 13.5px;">
                    🔒 目前總權重已達 100%（上限已鎖定）
                </span><br>
                <span style="color: #7f1d1d; font-size: 12.5px;">
                    若欲調高特定標的，請先將其他標的之拉桿調低以釋出可用額度。
                </span>
            </div>
            """, unsafe_allow_html=True)
        else:
            remaining = 100 - current_sum
            st.markdown(f"""
            <div style="background-color: #f0fdf4; border: 1.5px solid #22c55e; border-radius: 10px; padding: 10px 14px; margin-bottom: 14px;">
                <span style="color: #15803d; font-weight: 700; font-size: 13.5px;">
                    ⚡ 目前總權重：{current_sum}%（尚有 {remaining}% 可供分配）
                </span>
            </div>
            """, unsafe_allow_html=True)

        # 動態計算每個拉桿的 max_value，避免 min_value == max_value 錯誤
        for ticker in ASSETS:
            slider_key = f"slider_{ticker}"
            curr_val = st.session_state.user_weights.get(ticker, 0)
            other_sum = sum(
                st.session_state.user_weights.get(t, 0)
                for t in ASSETS
                if t != ticker
            )
            allowed_max = max(curr_val, 100 - other_sum)
            allowed_max = min(
                allowed_max,
                int(np.floor(issuer_cap * 100 + 1e-9)),
            )

            # 情況 A：額度為 0 且無法調高（使用 disabled 鎖定，避免 min == max 報錯）
            if allowed_max <= 0:
                st.slider(
                    f"{ticker} 🔒 (目前為 0%，總額已滿無可用額度)",
                    min_value=0,
                    max_value=100,
                    value=0,
                    disabled=True,
                    key=f"{slider_key}_disabled"
                )
                st.session_state.user_weights[ticker] = 0
            
            # 情況 B：正常可調節（allowed_max >= 1）
            else:
                is_capped = (curr_val == allowed_max and current_sum >= 100)
                tag = " 🔒 (已達上限)" if is_capped else ""

                # 防止 session_state 內部值暫時大於 allowed_max
                if slider_key in st.session_state and st.session_state[slider_key] > allowed_max:
                    st.session_state[slider_key] = int(allowed_max)

                new_val = st.slider(
                    f"{ticker}{tag}",
                    min_value=0,
                    max_value=int(allowed_max),
                    value=int(curr_val),
                    step=1,
                    key=slider_key
                )
                st.session_state.user_weights[ticker] = new_val

    # 彙整即時明細表
    portfolio_rows = []
    for ticker in ASSETS:
        w = st.session_state.user_weights[ticker]
        amount = int(round(total_capital * (w / 100.0)))
        portfolio_rows.append({"證券標的": ticker, "配置權重 (%)": f"{w} %", "配置金額 (TWD)": f"{amount:,} 元", "數值權重": w})
    unallocated_weight = max(0, 100 - sum(st.session_state.user_weights.values()))
    portfolio_rows.append({
        "證券標的": "現金（未配置）",
        "配置權重 (%)": f"{unallocated_weight} %",
        "配置金額 (TWD)": f"{int(round(total_capital * unallocated_weight / 100)):,} 元",
        "數值權重": unallocated_weight,
    })
    df_port = pd.DataFrame(portfolio_rows)

    with col_chart:
        fig_donut = go.Figure(data=[go.Pie(
            labels=df_port["證券標的"],
            values=df_port["數值權重"],
            hole=0.6,
            textinfo="label+percent",
            marker=dict(colors=['#06b6d4', '#3b82f6', '#8b5cf6', '#10b981', '#f59e0b', '#ec4899'])
        )])
        fig_donut.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=340,
            annotations=[dict(text=f"總額<br><b>{int(total_capital/10000)}萬</b>", x=0.5, y=0.5, font_size=15, showarrow=False)]
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.write("##### 資產配置明細清單")
    st.dataframe(df_port[["證券標的", "配置權重 (%)", "配置金額 (TWD)"]], use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("再平衡監控與建議（模擬，不下單）")
    rebalance_method = st.selectbox(
        "觸發方式",
        ["閥值", "定期", "現金流"],
        key="rebalance_method",
    )
    threshold = 0.05
    review_due = True
    cash_flow = 0.0
    cost_bps = st.number_input(
        "估計單邊交易成本 (基點)",
        min_value=0.0,
        max_value=500.0,
        value=10.0,
        step=1.0,
        help="教學假設；買入與賣出均按交易金額估算，不含稅費或市場衝擊。",
        key="rebalance_cost_bps",
    )
    if rebalance_method == "閥值":
        threshold = st.slider(
            "權重偏離容忍值 (%)",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="rebalance_threshold",
        ) / 100.0
    elif rebalance_method == "定期":
        review_due = st.checkbox("本期已到定期檢視日", value=True, key="rebalance_review_due")
    else:
        cash_flow = st.number_input(
            "本次可投入現金流 (TWD)",
            min_value=0,
            max_value=100000000,
            value=0,
            step=10000,
            key="rebalance_cash_flow",
        )

    plan = calculate_rebalance_plan(
        current_weights,
        opt_weights,
        rebalance_method,
        threshold=threshold,
        cash_flow=float(cash_flow),
        review_due=review_due,
        portfolio_value=total_capital,
    )
    if rebalance_method == "現金流":
        trade_values = np.asarray(plan["recommended"], dtype=float)
    else:
        trade_values = np.asarray(plan["recommended"], dtype=float) * total_capital
    try:
        rebalance_impact = estimate_rebalance_impact(
            current_weights,
            trade_values,
            MEAN_RETURNS,
            COV_MATRIX,
            total_capital,
            cost_bps,
        )
    except ValueError as exc:
        st.error(f"無法計算再平衡影響：{exc}")
        st.stop()
    if not plan["triggered"]:
        st.success("目前未達再平衡觸發條件，或沒有可用的新增現金流。")
    elif rebalance_method == "現金流":
        st.info("現金流模式只建議以新增資金補足低配資產，不會因本次建議賣出持倉。")
    else:
        st.warning("已觸發模擬再平衡。實際交易前仍須檢查交易成本、稅務與帳戶限制。")

    rebalance_rows = []
    for index, asset in enumerate(ASSETS):
        suggested = float(plan["recommended"][index])
        if rebalance_method == "現金流":
            action_amount = suggested
            action = "買入" if action_amount > 0 else "不交易"
        else:
            action_amount = suggested * total_capital
            action = "買入" if action_amount > 0 else "賣出" if action_amount < 0 else "不交易"
        rebalance_rows.append({
            "資產": asset,
            "目前權重": f"{current_weights[index]:.1%}",
            "目標權重": f"{opt_weights[index]:.1%}",
            "建議後權重": f"{rebalance_impact['after_weights'][index]:.1%}",
            "偏離": f"{plan['drift'][index]:+.1%}",
            "建議": action,
            "建議金額 (TWD)": f"{abs(action_amount):,.0f}",
        })
    st.dataframe(pd.DataFrame(rebalance_rows), use_container_width=True, hide_index=True)
    impact_cols = st.columns(3)
    impact_cols[0].metric(
        "估計交易成本",
        f"NT$ {rebalance_impact['transaction_cost']:,.0f}",
    )
    impact_cols[1].metric(
        "年化預期報酬變化",
        f"{(rebalance_impact['after_return'] - rebalance_impact['before_return']):+.2%}",
        f"調整後 {rebalance_impact['after_return']:.2%}",
    )
    impact_cols[2].metric(
        "年化波動率變化",
        f"{(rebalance_impact['after_volatility'] - rebalance_impact['before_volatility']):+.2%}",
        f"調整後 {rebalance_impact['after_volatility']:.2%}",
    )
    st.caption(
        "風險／報酬為以歷史年化平均與共變異數計算的示意估計；"
        "交易成本為使用者輸入的教學假設，不代表實際券商費率。"
    )

    with st.expander("數據治理與可追溯性狀態", expanded=False):
        st.write(f"模型版本：**{MODEL_VERSION}**")
        st.write(
            f"樣本期間：**{RETURNS_DF.index.min():%Y-%m-%d} 至 "
            f"{RETURNS_DF.index.max():%Y-%m-%d}**；完整對齊報酬觀測：**{len(RETURNS_DF):,}**"
        )
        quality_rows = []
        for asset in ASSETS:
            series = RETURNS_DF[asset]
            quality_rows.append({
                "資產": asset,
                "有效報酬筆數": int(series.notna().sum()),
                "缺失值": int(series.isna().sum()),
                "非有限值": int((~np.isfinite(series.to_numpy())).sum()),
            })
        st.dataframe(pd.DataFrame(quality_rows), use_container_width=True, hide_index=True)
        st.warning(
            "目前僅檢查輸入檔的日期、價格及報酬數值，並以所有標的共同交易日計算；"
            "來源檔未提供點時修訂記錄、下市標的歷史或存續者完整名單，因此不能宣稱已排除前瞻偏誤或生存者偏誤。"
            "此原型亦未提供持久化稽核紀錄、版本回退或人工覆核工作流。"
        )

    # 重新測驗
    if st.button("🔄 重新開始（選擇使用方式）"):
        st.session_state.submitted = False
        st.session_state.current_q = 0
        st.session_state.answers = {}
        st.session_state.selected_profile = None
        if "user_weights" in st.session_state:
            del st.session_state["user_weights"]
        for ticker in ASSETS:
            if f"slider_{ticker}" in st.session_state:
                del st.session_state[f"slider_{ticker}"]
        st.rerun()
