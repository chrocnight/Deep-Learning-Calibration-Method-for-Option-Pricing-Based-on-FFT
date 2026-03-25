import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from typing import Dict, Tuple, List, Optional


# =============== Shared Utilities ===============


def smooth_curve(series, window: int = 3):
    """Simple moving-average smoothing, consistent with the notebooks."""
    if window <= 1:
        return np.asarray(series, dtype=float)
    series = np.asarray(series, dtype=float)
    if series.size == 0:
        return series
    window = min(window, series.size)
    kernel = np.ones(window) / window
    return np.convolve(series, kernel, mode="same")


def plot_price_trend(
    true_price,
    estimate_price,
    time_index=None,
    begin_plot: int = 0,
    plot_len: int = 300,
    smooth_window: int = 1,
    figsize: tuple = (6, 3.2),
    save_path: Optional[str] = None,
    title: str = "Predicted vs True Option Prices",
):
    """Plot predicted vs true price curves, styled to match convlstm/notebook."""

    true_price = np.asarray(true_price, dtype=float).flatten()
    estimate_price = np.asarray(estimate_price, dtype=float).flatten()

    min_len = min(len(true_price), len(estimate_price))
    true_price = true_price[:min_len]
    estimate_price = estimate_price[:min_len]

    if smooth_window and smooth_window > 1:
        true_smooth = smooth_curve(true_price, smooth_window)
        est_smooth = smooth_curve(estimate_price, smooth_window)
    else:
        true_smooth = true_price
        est_smooth = estimate_price

    if begin_plot < 0 or begin_plot >= len(true_smooth):
        raise ValueError("begin_plot must be within the range of available samples")
    plot_len = min(plot_len, len(true_smooth) - begin_plot)
    end_plot = begin_plot + plot_len

    x_values = np.arange(begin_plot, end_plot)
    true_slice = true_smooth[begin_plot:end_plot]
    est_slice = est_smooth[begin_plot:end_plot]

    # Use a consistent font stack and keep minus signs rendering correctly.
    plt.rcParams.setdefault("font.sans-serif", ["Microsoft YaHei", "SimHei", "Arial"])
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=figsize, dpi=150)

    # Background and grid
    ax.set_facecolor("#f9fafb")
    ax.grid(axis="y", linestyle="--", color="gray", linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)

    # True price curve
    ax.plot(
        x_values,
        true_slice,
        color="#1f2937",
        linewidth=1.8,
        label="True Price",
    )

    # Estimated price curve
    ax.plot(
        x_values,
        est_slice,
        color="#f97316",
        linestyle="--",
        linewidth=2.2,
        label="Estimated Price",
    )

    ax.set_xlabel("Sample Index", fontsize=11, fontfamily="Arial", fontweight="bold")
    ax.set_ylabel("Option Price", fontsize=11, fontfamily="Arial", fontweight="bold")
    ax.set_title(title, fontsize=13, pad=10, fontfamily="Arial", fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Tick label typography
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontfamily("Arial")
        tick_label.set_fontweight("bold")

    legend = ax.legend(
        fontsize=9,
        frameon=True,
        framealpha=0.9,
        facecolor="white",
        edgecolor="#e5e7eb",
        prop={"family": "Arial", "weight": "bold", "size": 9},
    )

    # Use date labels for a subset of ticks (when time_index is provided)
    if time_index is not None:
        time_index = pd.to_datetime(np.asarray(time_index))
        plot_time = time_index[begin_plot:end_plot]
        tick_step = max(1, plot_len // 12)
        tick_positions = x_values[::tick_step]
        tick_dates = [plot_time[i - begin_plot].strftime("%Y/%m/%d") for i in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_dates, rotation=45, ha="right", fontsize=9)

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def print_error_metrics(true_price, estimate_price, header: str = "Test Error Metrics (Price Space)"):
    """Print MSE/RMSE/MAE/MAPE/correlation, consistent with the notebook version."""

    y_true = np.asarray(true_price, dtype=float).flatten()
    y_pred = np.asarray(estimate_price, dtype=float).flatten()

    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    errors = y_pred - y_true
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))

    eps = 1e-8
    mape = float(np.mean(np.abs(errors) / (np.abs(y_true) + eps)) * 100.0)

    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        corr = float("nan")

    print("\n" + "=" * 50)
    print(header)
    print("=" * 50)
    print(f"MSE  : {mse:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"MAE  : {mae:.6f}")
    print(f"MAPE : {mape:.2f}%")
    print(f"Corr : {corr:.4f}")
    print("=" * 50)


def compute_annualized_sharpe_ir(returns: np.ndarray, trading_days_per_year: int = 252) -> float:
    """Compute annualized Sharpe/IR from a return series."""
    returns = np.asarray(returns, dtype=float)
    if returns.size == 0:
        return 0.0
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    if std_ret == 0:
        return 0.0
    ir = mean_ret / std_ret
    return float(np.sqrt(trading_days_per_year) * ir)


def _newey_west_auto_lags(n_obs: int) -> int:
    """Newey-West automatic lag selection (Andrews 1991 style).

    Returns 0 when the series is too short to estimate autocovariances.
    """
    if n_obs is None or n_obs < 3:
        return 0
    lags = int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))
    return max(0, min(lags, n_obs - 1))


def newey_west_mean_tstat(x: np.ndarray, lags: int | None = None) -> dict:
    """Compute Newey-West (HAC) t-stat for the sample mean.

    Uses Bartlett kernel weights and returns a dict with mean, se, t-stat, n, lags.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return {"n": 0, "lags": 0, "mean": float("nan"), "se": float("nan"), "t": float("nan")}
    if n == 1:
        return {"n": 1, "lags": 0, "mean": float(x[0]), "se": float("nan"), "t": float("nan")}

    mean = float(np.mean(x))
    if lags is None:
        lags = _newey_west_auto_lags(n)
    lags = int(max(0, min(lags, n - 1)))

    xc = x - mean
    # gamma_0
    gamma0 = float(np.sum(xc * xc) / n)
    omega = gamma0

    # Bartlett weights w_k = 1 - k/(L+1)
    for k in range(1, lags + 1):
        w = 1.0 - (k / (lags + 1.0))
        gamma_k = float(np.sum(xc[k:] * xc[:-k]) / n)
        omega += 2.0 * w * gamma_k

    # Var(mean) = omega / n
    var_mean = omega / n
    se = float(np.sqrt(var_mean)) if var_mean > 0 else float("nan")
    t = float(mean / se) if se and np.isfinite(se) and se > 0 else float("nan")
    return {"n": n, "lags": lags, "mean": mean, "se": se, "t": t}


def newey_west_sharpe_tstat(
    returns: np.ndarray,
    lags: int | None = None,
    trading_days_per_year: int = 252,
) -> dict:
    """Newey-West style (Lo 2002 HAC) t-stat for Sharpe ratio.

    The t-stat adjusts for autocorrelation using Bartlett weights. We compute the
    *periodic* Sharpe SR = mean/std from the provided return series (ideally daily
    portfolio returns), then annualize it by sqrt(trading_days_per_year).

    Variance approximation (Lo 2002):
        Var(SR) \approx (1/T) * (1 + 0.5*SR^2) * (1 + 2*sum_{k=1..L} w_k * rho_k)
    where rho_k are autocorrelations and w_k are Bartlett weights.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n < 2:
        return {
            "n": n,
            "lags": 0,
            "sharpe": float("nan"),
            "sharpe_ann": float("nan"),
            "t": float("nan"),
        }

    mean = float(np.mean(r))
    std = float(np.std(r))
    if std == 0.0:
        return {
            "n": n,
            "lags": 0,
            "sharpe": 0.0,
            "sharpe_ann": 0.0,
            "t": float("nan"),
        }

    sr = float(mean / std)
    sr_ann = float(np.sqrt(trading_days_per_year) * sr)

    if lags is None:
        lags = _newey_west_auto_lags(n)
    lags = int(max(0, min(lags, n - 1)))

    # Autocorrelation adjustment term: 1 + 2 * sum w_k * rho_k
    adj = 1.0
    rc = r - mean
    denom = float(np.sum(rc * rc))
    if denom > 0.0 and lags > 0:
        for k in range(1, lags + 1):
            w = 1.0 - (k / (lags + 1.0))
            cov = float(np.sum(rc[k:] * rc[:-k]))
            rho = cov / denom
            adj += 2.0 * w * rho

    # Lo (2002) variance for SR
    var_sr = (1.0 / n) * (1.0 + 0.5 * sr * sr) * adj
    se_sr = float(np.sqrt(var_sr)) if var_sr > 0 else float("nan")
    t = float(sr / se_sr) if se_sr and np.isfinite(se_sr) and se_sr > 0 else float("nan")
    return {"n": n, "lags": lags, "sharpe": sr, "sharpe_ann": sr_ann, "t": t}


def compute_newey_west_annual_return_and_sharpe(
    daily_portfolio_returns: np.ndarray,
    lags: int | None = None,
    trading_days_per_year: int = 252,
) -> dict:
    """Compute Annualized Return & Sharpe plus NW-adjusted t-stats.

    Annualized return uses a simple linear annualization: mean(daily) * 252.
    The annualized mean t-stat is identical to the mean t-stat (scaling cancels).
    """
    mean_stats = newey_west_mean_tstat(daily_portfolio_returns, lags=lags)
    sr_stats = newey_west_sharpe_tstat(
        daily_portfolio_returns,
        lags=lags,
        trading_days_per_year=trading_days_per_year,
    )

    ann_return = float(mean_stats["mean"] * trading_days_per_year) if np.isfinite(mean_stats["mean"]) else float("nan")
    return {
        "n": mean_stats["n"],
        "lags": mean_stats["lags"],
        "annualized_return": ann_return,
        "annualized_return_t": mean_stats["t"],
        "sharpe_ann": sr_stats["sharpe_ann"],
        "sharpe_t": sr_stats["t"],
    }


def print_newey_west_table_for_wealth_strategies(
    strategies: list,
    position_frac: float,
    fee_per_trade: float,
    max_loss_per_trade: float,
    max_gain_per_trade: float,
    trading_days_per_year: int = 252,
    lags: int | None = None,
    intra_day_compound: bool = False,
    title_suffix: str = "",
) -> list:
    """Print Newey-West adjusted t-stats for a list of wealth strategies.

    Each element in strategies should be a dict:
        {"name": str, "returns_by_opt": Dict[optID, (returns, dates)]}
    Returns a list of computed stat dicts.
    """
    suffix = f" {title_suffix}" if title_suffix else ""
    print("\n" + "=" * 90)
    print(f"[Newey-West Adjusted t-stats]{suffix} (daily portfolio returns, Bartlett kernel)")
    print("=" * 90)
    print(
        f"{'Strategy':<25} {'Ann.Return':>12} {'t-stat':>10} {'Sharpe':>10} {'t-stat':>10} {'N':>6} {'Lags':>6}"
    )
    print("-" * 90)

    out = []
    for item in strategies:
        name = item.get("name", "")
        returns_by_opt = item.get("returns_by_opt", {})
        all_returns, all_dates = merge_results(returns_by_opt)
        daily_r, _daily_dates = aggregate_daily_portfolio_returns(
            all_returns,
            all_dates,
            position_frac=position_frac,
            fee_per_trade=fee_per_trade,
            max_loss_per_trade=max_loss_per_trade,
            max_gain_per_trade=max_gain_per_trade,
            intra_day_compound=intra_day_compound,
        )
        stats = compute_newey_west_annual_return_and_sharpe(
            daily_r,
            lags=lags,
            trading_days_per_year=trading_days_per_year,
        )
        out.append({"name": name, **stats})
        ann_ret = stats["annualized_return"]
        ann_t = stats["annualized_return_t"]
        sr = stats["sharpe_ann"]
        sr_t = stats["sharpe_t"]
        n_obs = stats["n"]
        used_lags = stats["lags"]
        print(
            f"{name:<25} "
            f"{ann_ret:>12.2%} {ann_t:>10.2f} "
            f"{sr:>10.2f} {sr_t:>10.2f} "
            f"{n_obs:>6d} {used_lags:>6d}"
        )

    print("=" * 90)
    return out


def compute_max_drawdown_from_returns(returns: np.ndarray) -> float:
    """Compute max drawdown from sequential returns.

    Returns a positive fraction; e.g. 0.25 represents -25%.
    """

    returns = np.asarray(returns, dtype=float)
    if returns.size == 0:
        return 0.0

    # Build a normalized wealth curve starting at 1 (independent of initial capital scale).
    wealth = np.cumprod(1.0 + returns)
    if wealth.size == 0:
        return 0.0

    peak = np.maximum.accumulate(wealth)
    # Drawdown is the drop from the running peak (negative values).
    drawdown = wealth / peak - 1.0
    min_dd = float(drawdown.min())
    # Return max drawdown as a positive fraction.
    return -min_dd if min_dd < 0.0 else 0.0


def compute_turnover_stats(returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]], all_dates: np.ndarray):
    """Compute annual turnover and average daily trades from per-option trades."""
    total_trades = sum(len(vals[0]) for vals in returns_by_opt.values()) if returns_by_opt else 0
    all_dates = np.asarray(all_dates)
    if all_dates.size > 0:
        total_days = (pd.to_datetime(all_dates).max() - pd.to_datetime(all_dates).min()).days
        if total_days == 0:
            total_days = 1
    else:
        total_days = 1
    trade_freq = total_trades / total_days
    annual_turnover = total_trades * (252 / total_days)
    return {"annual_turnover": annual_turnover, "trade_freq": trade_freq}


def merge_results(returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]]):
    """Merge per-optID trade returns into a single globally time-ordered series.

    Input: {optID: (returns_array, dates_array)}
    Output: (all_returns, all_dates)
    """

    if not returns_by_opt:
        return np.array([]), np.array([], dtype="datetime64[ns]")

    all_returns_list = []
    all_dates_list = []
    for _, (ret, dt) in returns_by_opt.items():
        ret_arr = np.asarray(ret, dtype=float)
        dt_arr = pd.to_datetime(np.asarray(dt))
        if ret_arr.size == 0 or dt_arr.size == 0:
            continue
        # Ensure equal lengths.
        m = min(ret_arr.size, dt_arr.size)
        all_returns_list.append(ret_arr[:m])
        all_dates_list.append(dt_arr[:m])

    if not all_returns_list:
        return np.array([]), np.array([], dtype="datetime64[ns]")

    all_returns = np.concatenate(all_returns_list)
    all_dates = np.concatenate(all_dates_list)

    # Sort by date to ensure chronological order.
    order = np.argsort(all_dates)
    all_returns = all_returns[order]
    all_dates = all_dates[order]

    return all_returns, all_dates


def compute_portfolio_returns(
    trade_returns: np.ndarray,
    position_frac: float,
    fee_per_trade: float,
    max_loss_per_trade: float,
    max_gain_per_trade: float,
) -> np.ndarray:
    """Convert option-level trade returns to portfolio returns with basic risk controls."""
    trade_returns = np.asarray(trade_returns, dtype=float)
    portfolio_returns = position_frac * trade_returns
    if fee_per_trade is not None and fee_per_trade > 0:
        portfolio_returns = portfolio_returns - fee_per_trade
    portfolio_returns = np.clip(portfolio_returns, -max_loss_per_trade, max_gain_per_trade)
    return portfolio_returns


def aggregate_daily_portfolio_returns(
    trade_returns: np.ndarray,
    trade_dates: np.ndarray,
    position_frac: float,
    fee_per_trade: float,
    max_loss_per_trade: float,
    max_gain_per_trade: float,
    intra_day_compound: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate per-trade portfolio returns into daily portfolio returns."""
    trade_returns = np.asarray(trade_returns)
    trade_dates = np.asarray(trade_dates)
    if trade_returns.size == 0 or trade_dates.size == 0:
        return np.array([]), np.array([], dtype="datetime64[ns]")

    portfolio_returns = compute_portfolio_returns(
        trade_returns,
        position_frac=position_frac,
        fee_per_trade=fee_per_trade,
        max_loss_per_trade=max_loss_per_trade,
        max_gain_per_trade=max_gain_per_trade,
    )
    df = pd.DataFrame({"date": pd.to_datetime(trade_dates), "r": portfolio_returns})
    if intra_day_compound:
        # Treat same-day trades as sequential compounding.
        daily = df.groupby("date")["r"].apply(lambda rs: np.prod(1.0 + rs.values) - 1.0)
    else:
        # Treat same-day trades as independent allocations (no intra-day compounding).
        daily = df.groupby("date")["r"].sum()
    return daily.values, daily.index.values.astype("datetime64[ns]")


def build_wealth_curve(
    trade_returns: np.ndarray,
    trade_dates: np.ndarray,
    position_frac: float,
    fee_per_trade: float,
    max_loss_per_trade: float,
    max_gain_per_trade: float,
    initial_capital: float,
    compound: bool = True,
    intra_day_compound: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a wealth curve from sequential option-level trade returns.

    The `compound` flag controls whether daily returns are fully compounded:
    - True: wealth_t = initial_capital * prod(1 + r_d)
    - False: wealth_t = initial_capital * (1 + sum(r_d)), which can be convenient for
      side-by-side plots with comparable y-axis magnitudes.
    """
    daily_returns, daily_dates = aggregate_daily_portfolio_returns(
        trade_returns,
        trade_dates,
        position_frac=position_frac,
        fee_per_trade=fee_per_trade,
        max_loss_per_trade=max_loss_per_trade,
        max_gain_per_trade=max_gain_per_trade,
        intra_day_compound=intra_day_compound,
    )
    if daily_returns.size == 0:
        return np.array([]), np.array([], dtype="datetime64[ns]")
    if compound:
        wealth = initial_capital * np.cumprod(1.0 + daily_returns)
    else:
        wealth = initial_capital * (1.0 + np.cumsum(daily_returns))
    return wealth, daily_dates


def plot_strategy_cumulative(
    returns: np.ndarray,
    dates: np.ndarray,
    label: str,
    color: str,
    ax,
    cutoff_date: Optional[pd.Timestamp],
    position_frac: float,
    fee_per_trade: float,
    max_loss_per_trade: float,
    max_gain_per_trade: float,
    initial_capital: float,
    intra_day_compound: bool = False,
):
    """Plot cumulative return for a single strategy using its wealth curve."""
    returns = np.asarray(returns)
    dates = np.asarray(dates)
    if returns.size == 0 or dates.size == 0:
        return None
    wealth, wealth_dates = build_wealth_curve(
        returns,
        dates,
        position_frac=position_frac,
        fee_per_trade=fee_per_trade,
        max_loss_per_trade=max_loss_per_trade,
        max_gain_per_trade=max_gain_per_trade,
        initial_capital=initial_capital,
        intra_day_compound=intra_day_compound,
    )
    if wealth.size == 0:
        return None

    cutoff = pd.to_datetime(cutoff_date) if cutoff_date is not None else None
    if cutoff is not None:
        mask = wealth_dates >= cutoff
        if not mask.any():
            return None
        wealth = wealth[mask]
        wealth_dates = wealth_dates[mask]

    cumulative = wealth / initial_capital - 1.0
    smooth_line = pd.Series(cumulative).rolling(window=3, min_periods=1).mean().values
    # Slightly thicker line to visually match the main price plots.
    ax.plot(wealth_dates, smooth_line, label=label, color=color, linewidth=2.6, alpha=0.95)
    return cumulative[-1] if cumulative.size else 0.0


def compute_strategy_stats_wealth(
    returns: np.ndarray,
    returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    all_dates: np.ndarray,
    strategy_name: str,
    position_frac: float,
    fee_per_trade: float,
    max_loss_per_trade: float,
    max_gain_per_trade: float,
):
    """Compute strategy stats on portfolio returns (consistent with wealth-curve risk controls)."""
    returns = np.asarray(returns)
    if returns.size == 0:
        return {
            "name": strategy_name,
            "avg_return": 0.0,
            "num_trades": 0,
            "sharpe_ir": 0.0,
            "mdd": 0.0,
            "fitness": 0.0,
            "turnover": 0.0,
            "trade_freq": 0.0,
        }

    portfolio_returns = compute_portfolio_returns(
        returns,
        position_frac=position_frac,
        fee_per_trade=fee_per_trade,
        max_loss_per_trade=max_loss_per_trade,
        max_gain_per_trade=max_gain_per_trade,
    )
    avg_return = float(np.mean(portfolio_returns))
    num_trades = int(len(portfolio_returns))
    sharpe_ir = compute_annualized_sharpe_ir(portfolio_returns)
    mdd = compute_max_drawdown_from_returns(portfolio_returns)
    turnover_stats = compute_turnover_stats(returns_by_opt, all_dates)
    fitness = compute_fitness(avg_return, sharpe_ir, turnover_stats["annual_turnover"])
    return {
        "name": strategy_name,
        "avg_return": avg_return,
        "num_trades": num_trades,
        "sharpe_ir": sharpe_ir,
        "mdd": mdd,
        "fitness": fitness,
        "turnover": turnover_stats["annual_turnover"],
        "trade_freq": turnover_stats["trade_freq"],
    }


def compute_sharpe_sensitivity_vs_cost_bp(
    returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    position_frac: float,
    max_loss_per_trade: float,
    max_gain_per_trade: float,
    cost_bps: List[float],
    trading_days_per_year: int = 252,
    intra_day_compound: bool = False,
    fee_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Compute annualized Sharpe vs transaction costs (in bp) for one strategy.

    Notes
    -----
    - cost is modeled via `fee_per_trade` inside `compute_portfolio_returns`.
    - We annualize Sharpe on *daily aggregated* portfolio returns so that
      results line up with the Newey-West table convention (daily series).
    - 1 bp = 0.0001 (fraction of capital). This is applied *per trade*.
    """

    all_trade_returns, all_trade_dates = merge_results(returns_by_opt)
    turnover_stats = compute_turnover_stats(returns_by_opt, all_trade_dates)

    rows = []
    fee_multiplier = float(fee_multiplier)
    if not np.isfinite(fee_multiplier) or fee_multiplier <= 0:
        raise ValueError(f"fee_multiplier must be a positive finite number, got {fee_multiplier}")

    for cost_bp in cost_bps:
        fee_per_trade = (float(cost_bp) / 10000.0) * fee_multiplier

        daily_returns, daily_dates = aggregate_daily_portfolio_returns(
            all_trade_returns,
            all_trade_dates,
            position_frac=position_frac,
            fee_per_trade=fee_per_trade,
            max_loss_per_trade=max_loss_per_trade,
            max_gain_per_trade=max_gain_per_trade,
            intra_day_compound=intra_day_compound,
        )

        daily_returns = np.asarray(daily_returns, dtype=float)
        daily_returns = daily_returns[np.isfinite(daily_returns)]

        sharpe = compute_annualized_sharpe_ir(daily_returns, trading_days_per_year=trading_days_per_year)
        ann_return = float(np.mean(daily_returns) * trading_days_per_year) if daily_returns.size else 0.0

        rows.append(
            {
                "cost_bp": float(cost_bp),
                "fee_per_trade": float(fee_per_trade),
                "fee_multiplier": float(fee_multiplier),
                "ann_return": ann_return,
                "sharpe": float(sharpe),
                "n_days": int(np.asarray(daily_dates).size),
                "annual_turnover": float(turnover_stats["annual_turnover"]),
                "daily_trades": float(turnover_stats["trade_freq"]),
                "intra_day_compound": bool(intra_day_compound),
            }
        )

    return pd.DataFrame(rows)


def wealth_strategies_summary_and_plots(
    model_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    momentum_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    model_delta_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    momentum_delta_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    initial_capital: float = 10000.0,
    position_frac: float = 0.005,
    fee_per_trade: float = 0.0001,
    max_loss_per_trade: float = 0.02,
    max_gain_per_trade: float = 0.15,
    cutoff_date: Optional[pd.Timestamp] = None,
    title_suffix: str = "",
    intra_day_compound: bool = False,
):
    """(Improved) Wealth-curve version: four-strategy summary + line plots.

    Inputs are per-option return dictionaries for four strategies:
        {optID: (returns_array, dates_array)}
    This function will:
    - merge into a global time series
    - compute portfolio-level average return / Sharpe / turnover / daily trades
    - print a summary table
    - plot wealth-based cumulative returns for Directional and Delta-Neutral subplots
    """

    # Merge into a global time series
    model_all_returns, model_all_dates = merge_results(model_returns_by_opt)
    momentum_all_returns, momentum_all_dates = merge_results(momentum_returns_by_opt)
    model_delta_all_returns, model_delta_all_dates = merge_results(model_delta_returns_by_opt)
    momentum_delta_all_returns, momentum_delta_all_dates = merge_results(momentum_delta_returns_by_opt)

    # Portfolio-level statistics
    model_stats = compute_strategy_stats_wealth(
        model_all_returns,
        model_returns_by_opt,
        model_all_dates,
        "Model (Directional)",
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
    )
    momentum_stats = compute_strategy_stats_wealth(
        momentum_all_returns,
        momentum_returns_by_opt,
        momentum_all_dates,
        "Momentum (Directional)",
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
    )
    model_delta_stats = compute_strategy_stats_wealth(
        model_delta_all_returns,
        model_delta_returns_by_opt,
        model_delta_all_dates,
        "Model (Delta-Neutral)",
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
    )
    momentum_delta_stats = compute_strategy_stats_wealth(
        momentum_delta_all_returns,
        momentum_delta_returns_by_opt,
        momentum_delta_all_dates,
        "Momentum (Delta-Neutral)",
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
    )

    all_stats = [model_stats, momentum_stats, model_delta_stats, momentum_delta_stats]

    suffix = f" {title_suffix}" if title_suffix else ""
    print("=" * 90)
    print(
        f"[Improved Four Strategies Summary]{suffix} "
        f"(wealth-based, position_frac={position_frac*100:.1f}%, risk-controlled)"
    )
    print("=" * 90)
    print(
        f"{'Strategy':<25} {'Avg Return':>12} {'Trades':>10} "
        f"{'Sharpe(IR)':>14} {'MDD':>10} {'Fitness':>10} {'Turnover':>12} {'Daily Trades':>10}"
    )
    print("-" * 90)
    for stats in all_stats:
        print(
            f"{stats['name']:<25} "
            f"{stats['avg_return']:>12.2%} "
            f"{stats['num_trades']:>10} "
            f"{stats['sharpe_ir']:>14.2f} "
            f"{stats['mdd']:>10.2%} "
            f"{stats['fitness']:>10.4f} "
            f"{stats['turnover']:>12.1f}x "
            f"{stats['trade_freq']:>10.2f}/day",
        )
    print("=" * 90)

    # Wealth-curve line plots
    all_dates_concat = np.concatenate(
        [
            model_all_dates,
            momentum_all_dates,
            model_delta_all_dates,
            momentum_delta_all_dates,
        ]
    )
    if cutoff_date is None and all_dates_concat.size > 0:
        cutoff_date = pd.to_datetime(all_dates_concat).min()

    if all_dates_concat.size == 0:
        print("[Warning] No trades available to plot cumulative wealth curves.")
        return all_stats

    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    fig1.patch.set_facecolor("white")

    # Left: Directional
    ax1 = axes1[0]
    ax1.set_facecolor("#f9fafb")
    ax1.grid(axis="y", linestyle="--", color="gray", linewidth=0.8, alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Trade Date", fontsize=11, fontfamily="Arial", fontweight="bold")
    ax1.set_ylabel("Cumulative Return", fontsize=11, fontfamily="Arial", fontweight="bold")
    ax1.set_title(
        f"Directional Strategies (wealth-based){suffix}",
        fontsize=13,
        fontfamily="Arial",
        fontweight="bold",
        pad=10,
    )

    plot_strategy_cumulative(
        model_all_returns,
        model_all_dates,
        "Model (Directional)",
        "#1f2937",
        ax1,
        cutoff_date,
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
        initial_capital,
        intra_day_compound=intra_day_compound,
    )
    plot_strategy_cumulative(
        momentum_all_returns,
        momentum_all_dates,
        "Momentum (Directional)",
        "#f97316",
        ax1,
        cutoff_date,
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
        initial_capital,
        intra_day_compound=intra_day_compound,
    )
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y/%m/%d"))
    ax1.tick_params(axis="x", rotation=45, colors="#111111")
    ax1.tick_params(axis="y", colors="#111111")
    # Bold Arial tick labels
    for tick_label in ax1.get_xticklabels() + ax1.get_yticklabels():
        tick_label.set_fontfamily("Arial")
        tick_label.set_fontweight("bold")

    legend1 = ax1.legend(
        fontsize=9,
        frameon=True,
        prop={"family": "Arial", "weight": "bold", "size": 9},
    )
    legend1.get_frame().set_facecolor("white")
    legend1.get_frame().set_edgecolor("#d1d5db")
    legend1.get_frame().set_linewidth(0.8)

    # Right: Delta-Neutral
    ax2 = axes1[1]
    ax2.set_facecolor("#f9fafb")
    ax2.grid(axis="y", linestyle="--", color="gray", linewidth=0.8, alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Trade Date", fontsize=11, fontfamily="Arial", fontweight="bold")
    ax2.set_ylabel("Cumulative Return", fontsize=11, fontfamily="Arial", fontweight="bold")
    ax2.set_title(
        f"Delta-Neutral Strategies (wealth-based){suffix}",
        fontsize=13,
        fontfamily="Arial",
        fontweight="bold",
        pad=10,
    )

    plot_strategy_cumulative(
        model_delta_all_returns,
        model_delta_all_dates,
        "Model (Delta-Neutral)",
        "#15803d",
        ax2,
        cutoff_date,
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
        initial_capital,
        intra_day_compound=intra_day_compound,
    )
    plot_strategy_cumulative(
        momentum_delta_all_returns,
        momentum_delta_all_dates,
        "Momentum (Delta-Neutral)",
        "#b91c1c",
        ax2,
        cutoff_date,
        position_frac,
        fee_per_trade,
        max_loss_per_trade,
        max_gain_per_trade,
        initial_capital,
        intra_day_compound=intra_day_compound,
    )
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y/%m/%d"))
    ax2.tick_params(axis="x", rotation=45, colors="#111111")
    ax2.tick_params(axis="y", colors="#111111")
    # Bold Arial tick labels
    for tick_label in ax2.get_xticklabels() + ax2.get_yticklabels():
        tick_label.set_fontfamily("Arial")
        tick_label.set_fontweight("bold")

    legend2 = ax2.legend(
        fontsize=9,
        frameon=True,
        prop={"family": "Arial", "weight": "bold", "size": 9},
    )
    legend2.get_frame().set_facecolor("white")
    legend2.get_frame().set_edgecolor("#d1d5db")
    legend2.get_frame().set_linewidth(0.8)

    plt.tight_layout()
    plt.show()

    return all_stats


# =============== 4. Comprehensive Strategy Evaluation Metrics ===============


def compute_turnover_and_freq(returns_by_opt, all_dates, strategy_name=""):
    """Turnover / frequency stats consistent with convlstm_plots."""
    total_trades = sum(len(vals[0]) for vals in returns_by_opt.values()) if returns_by_opt else 0
    all_dates = np.asarray(all_dates)
    if all_dates.size > 0:
        total_days = (pd.to_datetime(all_dates.max()) - pd.to_datetime(all_dates.min())).days
        if total_days == 0:
            total_days = 1
    else:
        total_days = 1
    trade_freq = total_trades / total_days
    annual_turnover = total_trades * (252 / total_days)
    return {
        "name": strategy_name,
        "total_trades": total_trades,
        "total_days": total_days,
        "trade_freq": trade_freq,
        "annual_turnover": annual_turnover,
    }


def compute_fitness(avg_return: float, sharpe: float, annual_turnover: float) -> float:
    """Fitness = Sharpe * sqrt(abs(Returns) / max(Turnover, 0.125))."""
    min_turnover = 0.125
    safe_turnover = max(annual_turnover, min_turnover)
    return float(sharpe * np.sqrt(abs(avg_return) / safe_turnover))


def compute_complete_stats(returns: np.ndarray, returns_by_opt, all_dates, strategy_name: str):
    """Compute full strategy metrics (Return / Sharpe / Turnover / Fitness)."""
    returns = np.asarray(returns)
    if returns.size == 0:
        return {
            "name": strategy_name,
            "avg_return": 0.0,
            "num_trades": 0,
            "sharpe": 0.0,
            "turnover": 0.0,
            "trade_freq": 0.0,
            "fitness": 0.0,
        }
    avg_return = float(np.mean(returns))
    num_trades = int(len(returns))
    sharpe = compute_annualized_sharpe_ir(returns)
    turnover_stats = compute_turnover_and_freq(returns_by_opt, all_dates)
    fitness = compute_fitness(avg_return, sharpe, turnover_stats["annual_turnover"])
    return {
        "name": strategy_name,
        "avg_return": avg_return,
        "num_trades": num_trades,
        "sharpe": sharpe,
        "turnover": turnover_stats["annual_turnover"],
        "trade_freq": turnover_stats["trade_freq"],
        "fitness": fitness,
    }


def _apply_axis_limits(ax, values, padding: float = 0.15):
    if not values or all(v == 0 for v in values):
        return
    min_val = min(values)
    max_val = max(values)
    span = max_val - min_val
    if span == 0:
        span = abs(max_val) if abs(max_val) > 0 else 1.0
    lower = min_val - span * padding
    upper = max_val + span * padding
    if lower >= 0:
        lower = 0
    ax.set_ylim(lower, upper)


def _force_plain_axis(ax):
    fmt = mticker.ScalarFormatter(useMathText=False)
    fmt.set_scientific(False)
    fmt.set_useOffset(False)
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.get_offset_text().set_visible(False)


def comprehensive_strategy_evaluation(
    model_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    momentum_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    model_delta_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    momentum_delta_returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    title_suffix: str = "",
):
    """Print a comprehensive evaluation table, plot a 1x3 bar chart, and return metrics."""

    model_all_returns, model_all_dates = merge_results(model_returns_by_opt)
    momentum_all_returns, momentum_all_dates = merge_results(momentum_returns_by_opt)
    model_delta_all_returns, model_delta_all_dates = merge_results(model_delta_returns_by_opt)
    momentum_delta_all_returns, momentum_delta_all_dates = merge_results(momentum_delta_returns_by_opt)

    model_directional_stats = compute_complete_stats(
        model_all_returns, model_returns_by_opt, model_all_dates, "Model (Directional)"
    )
    momentum_directional_stats = compute_complete_stats(
        momentum_all_returns, momentum_returns_by_opt, momentum_all_dates, "Momentum (Directional)"
    )
    model_delta_stats_full = compute_complete_stats(
        model_delta_all_returns,
        model_delta_returns_by_opt,
        model_delta_all_dates,
        "Model (Delta-Neutral)",
    )
    momentum_delta_stats_full = compute_complete_stats(
        momentum_delta_all_returns,
        momentum_delta_returns_by_opt,
        momentum_delta_all_dates,
        "Momentum (Delta-Neutral)",
    )

    all_complete_stats = [
        model_directional_stats,
        momentum_directional_stats,
        model_delta_stats_full,
        momentum_delta_stats_full,
    ]

    suffix = f" {title_suffix}" if title_suffix else ""
    print("=" * 100)
    print(f"[Comprehensive Strategy Evaluation]{suffix}")
    print(
        "Formula: Sharpe = sqrt(252) * IR, "
        "Fitness = Sharpe * sqrt(abs(Returns) / max(Turnover, 0.125))"
    )
    print("=" * 100)
    print(
        f"{'Strategy':<25} {'Avg Return':>10} {'Trades':>8} "
        f"{'Sharpe(IR)':>10} {'Turnover':>10} {'Daily':>8} {'Fitness':>10}"
    )
    print("-" * 100)
    for stats in all_complete_stats:
        print(
            f"{stats['name']:<25} {stats['avg_return']:>10.2%} {stats['num_trades']:>8} "
            f"{stats['sharpe']:>10.2f} {stats['turnover']:>10.1f}x "
            f"{stats['trade_freq']:>8.2f} {stats['fitness']:>10.4f}",
        )
    print("=" * 100)

    # 1x3 bar charts
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), dpi=150, constrained_layout=True)

    strategy_names = [s["name"] for s in all_complete_stats]
    base_colors = ["#b32424", "#d96969", "#e5a3a3", "#d3d3d3"]
    hatches = ["", "///", "\\\\", "---"]

    avg_returns_pct = [s["avg_return"] * 100 for s in all_complete_stats]
    sharpes = [s["sharpe"] for s in all_complete_stats]
    fitnesses_pct = [s["fitness"] * 100 for s in all_complete_stats]

    metric_sets = [
        (axes[0], avg_returns_pct, "Average Return (%)", "Average Return Comparison"),
        (axes[1], sharpes, "Annualized Sharpe Ratio", "Sharpe Ratio Comparison"),
        (
            axes[2],
            fitnesses_pct,
            "Fitness (%)",
            f"Comprehensive Evaluation (Fitness){suffix}",
        ),
    ]

    for ax, values, ylabel, title in metric_sets:
        ax.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=1.4, color="#e5e7eb", alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#111111")
        ax.spines["bottom"].set_color("#111111")

        x = np.arange(len(strategy_names))
        bars = []
        for i, (name, val) in enumerate(zip(strategy_names, values)):
            bar = ax.bar(
                x[i],
                val,
                color=base_colors[i % len(base_colors)],
                edgecolor="#7f1d1d" if i == 0 else "#9ca3af",
                linewidth=0.8,
                hatch=hatches[i % len(hatches)],
                width=0.7,
            )
            bars.append(bar[0])

        ax.set_xticks(x)
        ax.set_xticklabels(
            [n.replace("Strategy", "") for n in strategy_names],
            rotation=15,
            ha="right",
            fontsize=9,
        )
        ax.set_ylabel(ylabel, fontsize=11, fontfamily="Arial", fontweight="bold")
        ax.set_title(title, fontsize=13, fontfamily="Arial", fontweight="bold", pad=10)
        ax.axhline(y=0, color="#111111", linestyle="-", linewidth=0.6)

        is_percent = "%" in ylabel
        for bar, val in zip(bars, values):
            height = bar.get_height()
            offset = (max(values) - min(values)) * 0.02 if max(values) != min(values) else 0.02
            label_text = f"{val:.1f}%" if is_percent else f"{val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + offset,
                label_text,
                ha="center",
                va="bottom",
                fontsize=9,
                fontfamily="Arial",
                fontweight="bold",
                color="#111111",
            )

        _apply_axis_limits(ax, values)
        _force_plain_axis(ax)

        for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
            tick_label.set_fontfamily("Arial")
            tick_label.set_fontweight("bold")

    plt.savefig("strategy_fitness_comparison_generic.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Print the best strategy by Fitness
    best_fitness_idx = int(np.argmax([s["fitness"] for s in all_complete_stats]))
    best_strategy = all_complete_stats[best_fitness_idx]
    print("\nBest Strategy (by Fitness):", best_strategy["name"])
    print(f"  Fitness = {best_strategy['fitness']:.4f}")

    return all_complete_stats
