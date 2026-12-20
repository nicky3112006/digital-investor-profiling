import numpy as np
import cvxpy as cp


def risk_aversion_from_score(score):
    """Map a 0–100 suitability score to the specification's risk aversion range."""
    score = float(np.clip(score, 0.0, 100.0))
    return 1.0 + 9.0 * (1.0 - score / 100.0)


def optimize_portfolio_with_returns(
    mean_returns,
    risk_score_norm,
    cov_matrix,
    max_asset_weight=0.35,
    reference_weights=None,
    turnover_budget=2.0,
):
    """Solve the constrained mean–variance problem as a CVXPY convex program."""
    mean_returns = np.asarray(mean_returns, dtype=float)
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    n_assets = len(mean_returns)
    if n_assets == 0 or cov_matrix.shape != (n_assets, n_assets):
        raise ValueError("報酬與共變異數矩陣維度不一致。")
    if not np.isfinite(mean_returns).all() or not np.isfinite(cov_matrix).all():
        raise ValueError("最佳化輸入含有無效數值。")
    if not np.isfinite(risk_score_norm):
        raise ValueError("適合度分數必須是有效數值。")
    if not np.allclose(cov_matrix, cov_matrix.T, atol=1e-10):
        raise ValueError("共變異數矩陣必須對稱。")
    if np.linalg.eigvalsh(cov_matrix).min() < -1e-8:
        raise ValueError("共變異數矩陣不是半正定矩陣，無法使用凸效用模型。")
    if not 0 < max_asset_weight <= 1 or n_assets * max_asset_weight < 1:
        raise ValueError("單一資產權重上限過低，無法滿足權重總和為 100%。")
    if not np.isfinite(turnover_budget) or turnover_budget < 0:
        raise ValueError("換手率預算不得小於 0。")

    if reference_weights is None:
        reference_weights = np.full(n_assets, 1.0 / n_assets)
    else:
        reference_weights = np.asarray(reference_weights, dtype=float)
        if (
            reference_weights.shape != (n_assets,)
            or not np.isfinite(reference_weights).all()
            or np.any(reference_weights < 0)
            or reference_weights.sum() <= 0
        ):
            raise ValueError("目前持有權重必須是非負且總和大於 0 的有效權重。")
        reference_weights = reference_weights / reference_weights.sum()

    risk_aversion = risk_aversion_from_score(risk_score_norm)

    weights_variable = cp.Variable(n_assets)
    constraints = [
        cp.sum(weights_variable) == 1,
        weights_variable >= 0,
        weights_variable <= max_asset_weight,
        cp.norm1(weights_variable - reference_weights) <= turnover_budget,
    ]
    variance = cp.quad_form(weights_variable, cp.psd_wrap(cov_matrix))
    objective = cp.Maximize(
        mean_returns @ weights_variable - 0.5 * risk_aversion * variance
    )
    problem = cp.Problem(objective, constraints)
    solver_errors = []
    for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
        if solver not in cp.installed_solvers():
            continue
        try:
            problem.solve(solver=solver, warm_start=True)
        except cp.error.SolverError as exc:
            solver_errors.append(f"{solver}: {exc}")
            continue
        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            break
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        details = "; ".join(solver_errors) or f"solver status={problem.status}"
        raise RuntimeError(f"CVXPY 投資組合最佳化失敗：{details}")

    weights = np.asarray(weights_variable.value, dtype=float).reshape(-1)
    if (
        not np.isfinite(weights).all()
        or not np.isclose(weights.sum(), 1.0, atol=1e-6)
        or np.any(weights < -1e-7)
        or np.any(weights > max_asset_weight + 1e-7)
    ):
        raise RuntimeError("最佳化結果違反權重限制。")
    if np.sum(np.abs(weights - reference_weights)) > turnover_budget + 1e-6:
        raise RuntimeError("最佳化結果違反換手率限制。")
    portfolio_return = float(weights @ mean_returns)
    portfolio_vol = float(np.sqrt(max(weights.T @ cov_matrix @ weights, 0.0)))
    return weights, portfolio_return, portfolio_vol


def calculate_rebalance_plan(
    current_weights,
    target_weights,
    trigger,
    threshold=0.05,
    cash_flow=0.0,
    review_due=True,
    portfolio_value=1.0,
):
    """Return a recommendation-only rebalance plan; this never places orders."""
    current_weights = np.asarray(current_weights, dtype=float)
    target_weights = np.asarray(target_weights, dtype=float)
    if (
        current_weights.shape != target_weights.shape
        or current_weights.ndim != 1
        or not np.isfinite(current_weights).all()
        or not np.isfinite(target_weights).all()
        or np.any(current_weights < 0)
        or np.any(target_weights < 0)
        or current_weights.sum() <= 0
        or target_weights.sum() <= 0
    ):
        raise ValueError("目前與目標權重必須是相同維度的有效非負權重。")
    if (
        not np.isfinite(threshold)
        or threshold < 0
        or not np.isfinite(cash_flow)
        or cash_flow < 0
        or not np.isfinite(portfolio_value)
        or portfolio_value < 0
    ):
        raise ValueError("再平衡門檻、現金流與投資組合金額必須是有效非負數值。")
    current_weights = current_weights / current_weights.sum()
    target_weights = target_weights / target_weights.sum()
    drift = target_weights - current_weights

    if trigger == "閥值":
        triggered = bool(np.any(np.abs(drift) > threshold))
        recommended = drift if triggered else np.zeros_like(drift)
    elif trigger == "定期":
        triggered = bool(review_due)
        recommended = drift if triggered else np.zeros_like(drift)
    elif trigger == "現金流":
        target_values = target_weights * (portfolio_value + cash_flow)
        current_values = current_weights * portfolio_value
        deficits = np.maximum(target_values - current_values, 0.0)
        triggered = cash_flow > 0 and deficits.sum() > 0
        recommended = (
            deficits / deficits.sum() * cash_flow
            if triggered and deficits.sum() > 0
            else np.zeros_like(drift)
        )
    else:
        raise ValueError("不支援的再平衡觸發方式。")
    return {
        "triggered": triggered,
        "drift": drift,
        "recommended": recommended,
    }


def estimate_rebalance_impact(
    current_weights,
    trade_values,
    mean_returns,
    covariance,
    portfolio_value,
    cost_bps,
):
    """Estimate one-time transaction cost and annualized portfolio risk/return."""
    current_weights = np.asarray(current_weights, dtype=float)
    trade_values = np.asarray(trade_values, dtype=float)
    mean_returns = np.asarray(mean_returns, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    n_assets = len(current_weights)
    if (
        current_weights.shape != (n_assets,)
        or trade_values.shape != (n_assets,)
        or mean_returns.shape != (n_assets,)
        or covariance.shape != (n_assets, n_assets)
        or not all(
            np.isfinite(values).all()
            for values in (current_weights, trade_values, mean_returns, covariance)
        )
        or np.any(current_weights < 0)
        or current_weights.sum() <= 0
    ):
        raise ValueError("再平衡影響計算輸入維度或數值無效。")
    if (
        not np.isfinite(portfolio_value)
        or portfolio_value <= 0
        or not np.isfinite(cost_bps)
        or cost_bps < 0
    ):
        raise ValueError("投資組合金額必須大於 0，交易成本不得小於 0。")

    current_weights = current_weights / current_weights.sum()
    before_return = float(current_weights @ mean_returns)
    before_volatility = float(
        np.sqrt(max(current_weights @ covariance @ current_weights, 0.0))
    )
    cost = float(np.abs(trade_values).sum() * cost_bps / 10000.0)
    after_values = current_weights * portfolio_value + trade_values
    gross_after_total = float(after_values.sum())
    after_total = gross_after_total - cost
    if (
        gross_after_total <= 0
        or after_total <= 0
        or np.any(after_values < -1e-6)
    ):
        raise ValueError("交易建議會使資產價值為負，無法計算再平衡後風險。")
    after_weights = np.maximum(after_values, 0.0) / gross_after_total
    after_return = float(after_weights @ mean_returns)
    after_volatility = float(
        np.sqrt(max(after_weights @ covariance @ after_weights, 0.0))
    )
    return {
        "transaction_cost": cost,
        "before_return": before_return,
        "after_return": after_return,
        "before_volatility": before_volatility,
        "after_volatility": after_volatility,
        "after_weights": after_weights,
    }
