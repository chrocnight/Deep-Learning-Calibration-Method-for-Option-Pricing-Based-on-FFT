# ConvLSTM Strategy Backtest Curves and Summary Metrics

This document corresponds to the strategy backtest part in `convlstm_plots.ipynb` (Part 2.3: wealth-curve-based strategy returns; Part 2.4: overall metrics and charts). It summarizes the plotting logic and key formulas to support paper writing and reproducibility.

---

## 1. Setup and notation

- Initial capital: $W_0 = \text{INITIAL\_CAPITAL} = 10000$ (affects only the scale, not relative returns).
- Position fraction: $p = \text{POSITION\_FRAC} = 0.005$, meaning each trade uses $0.5\%$ of current account wealth.
- Per-trade option-level return:
  - Let the return of the $i$-th option trade be $r_i^{\text{opt}}$, i.e. `trade_returns` in code:
    $$ r_i^{\text{opt}} = \frac{\text{PnL}_i}{\text{entry\_price}_i} $$
- Fee: $f = \text{FEE\_PER\_TRADE} = 0.0001$, a fixed per-trade cost measured as a fraction of account wealth ($0.01\%$).
- Risk-control caps:
  - Max per-trade account loss: $L_{\max} = \text{MAX\_LOSS\_PER\_TRADE} = 0.02$.
  - Max per-trade account gain: $G_{\max} = \text{MAX\_GAIN\_PER\_TRADE} = 0.15$.

The four strategies provide four sets of `trade_returns` and corresponding `trade_dates`:

- `model_all_returns`, `model_all_dates`: model-based directional strategy.
- `momentum_all_returns`, `momentum_all_dates`: momentum directional strategy.
- `model_delta_all_returns`, `model_delta_all_dates`: model-based delta-neutral strategy.
- `momentum_delta_all_returns`, `momentum_delta_all_dates`: momentum delta-neutral strategy.

---

## 2. Option-level returns to account-level returns

Function: `compute_portfolio_returns(trade_returns, position_frac, fee_per_trade)`.

1. Map option-level return to account-level return using position fraction:

$$ r_i^{\text{acct, raw}} = p \cdot r_i^{\text{opt}} $$

2. Subtract the fixed account-level fee:

$$ r_i^{\text{acct, fee}} = r_i^{\text{acct, raw}} - f $$

3. Apply per-trade risk clipping to obtain the final account-level per-trade return:

$$
 r_i^{\text{acct}} = \min\bigl(\max(r_i^{\text{acct, fee}}, -L_{\max}),\, G_{\max}\bigr)
$$

This caps extreme losses/gains at the account level.

---

## 3. Daily aggregation and wealth curve construction

### 3.1 Per-trade returns to daily returns

Function: `aggregate_daily_portfolio_returns(trade_returns, trade_dates, position_frac)`.

- For each trade $(r_i^{\text{opt}}, t_i)$, first compute the account-level per-trade return $r_i^{\text{acct}}$ (Section 2).
- Group trades by date. Let $I_d$ be the set of trade indices that occur on day $d$. Define the daily account return as:

$$
 R_d = \prod_{i \in I_d} (1 + r_i^{\text{acct}}) - 1.
$$

- Implementation uses `groupby("date")` and applies `np.prod(1 + rs) - 1`, producing:
  - `daily_returns`: the vector $\{R_d\}$.
  - `daily_dates`: the corresponding date index $\{d\}$.

### 3.2 Daily returns to wealth curve

Function: `build_wealth_curve(trade_returns, trade_dates, position_frac, initial_capital)`.

- Given $W_0$ and daily returns $\{R_d\}$, the wealth recursion is:

$$
 W_{d_0} = W_0, \quad
 W_{d_{k+1}} = W_{d_k} \cdot (1 + R_{d_{k}}).
$$

- Equivalently (as a cumulative product):

$$
 W_{d_k} = W_0 \cdot \prod_{j \le k} (1 + R_{d_j}).
$$

This curve is treated as the "live-trading" account wealth curve in plots and later statistics.

### 3.3 Cumulative return curves

Function: `plot_strategy_cumulative(returns, dates, label, color, ax, cutoff)`.

1. For a given strategy, call `build_wealth_curve` to get $(W_{d_k})$ and its date index.
2. To reduce the influence of early samples, only use data after `cutoff_date`, i.e. apply the mask $d_k \ge \text{cutoff}$.
3. Define cumulative return as:

$$
 C_{d_k} = \frac{W_{d_k}}{W_0} - 1.
$$

4. For visualization, apply a 3-day rolling mean to $\{C_{d_k}\}$ (display only; does not change true returns):

$$
 	ilde{C}_{d_k} = \text{RollingMean}_{\text{window}=3}(C_{d_k}).
$$

5. Two subplots are drawn:
   - Left: directional strategies (`Model (Directional)` vs `Momentum (Directional)`).
   - Right: delta-neutral strategies (`Model (Delta-Neutral)` vs `Momentum (Delta-Neutral)`).

The y-axis is cumulative return (e.g., $C=1.0$ means +100% cumulative return), and the x-axis is trading date.

---

## 4. Account-level summary statistics (Improved Four Strategies Summary)

Function: `compute_strategy_stats_wealth(returns, returns_by_opt, all_dates, strategy_name)` (printed at the end of Part 2.3).

For a given strategy, start from option-level returns `returns`, compute the account-level per-trade return sequence $\{r_i^{\text{acct}}\}$ via `compute_portfolio_returns`, then compute:

1. Mean per-trade return (includes position fraction, fee, and risk clipping):

$$
 \overline{r}^{\text{acct}} = \frac{1}{N} \sum_{i=1}^{N} r_i^{\text{acct}},
$$

where $N$ is the total number of trades (`num_trades`).

2. Annualized Sharpe / IR (via `compute_annualized_sharpe_ir`):

- Information ratio $IR$:

$$
 IR = \frac{\mathbb{E}[r_i^{\text{acct}}]}{\operatorname{Std}[r_i^{\text{acct}}]}.
$$

- Annualized Sharpe:

$$
 	ext{Sharpe} = \sqrt{252} \cdot IR.
$$

3. Turnover and daily trade frequency:

Computed by `compute_turnover_stats(returns_by_opt, all_dates)`, consistent with Part 2.4:

$$
 	ext{TradeFrequency} = \frac{\text{Number of Trades}}{\text{Days}}, \quad
 	ext{AnnualTurnover} = \text{Number of Trades} \times \frac{252}{\text{Days}}.
$$

The printed table fields include:

- `Avg Return`: $\overline{r}^{\text{acct}}$ (shown as `:.2%`).
- `Trades`: total trades $N$.
- `Sharpe(IR)`: annualized Sharpe.
- `Turnover`: annualized turnover (shown as "x").
- `Daily Trades`: average number of trades per day.

This table reflects the account-level performance under the wealth-curve setup with fees, risk caps, and position sizing.

---

## 5. Overall metrics and Fitness charts (Part 2.4)

Part 2.4 computes a set of "theoretical" performance metrics based on option-level `returns` (i.e. without position fraction and fees), so that comparisons across models or related work use a consistent definition.

### 5.1 Turnover and trade frequency

Function: `compute_turnover_and_freq(returns_by_opt, all_dates, strategy_name)`.

Let:

- $N$: total number of trades for the strategy (sum over all contracts in `returns_by_opt`).
- $D$: number of calendar days covered by the strategy:

$$
 D = \max(\text{all\_dates}) - \min(\text{all\_dates})
$$

measured in days; if $D=0$, force $D=1$.

Then:

$$
 	ext{TradeFrequency} = \frac{N}{D},
$$

$$
 	ext{AnnualTurnover} = N \cdot \frac{252}{D}.
$$

### 5.2 Sharpe and Fitness

Functions: `compute_complete_stats(returns, returns_by_opt, all_dates, strategy_name)` and `compute_fitness`.

1. Mean return (option-level):

$$
 \overline{r} = \frac{1}{N} \sum_{i=1}^{N} r_i,
$$

where $r_i$ is the option-level per-trade return.

2. Annualized Sharpe:

$$
 IR = \frac{\mathbb{E}[r_i]}{\operatorname{Std}[r_i]}, \quad
 	ext{Sharpe} = \sqrt{252} \cdot IR.
$$

3. Fitness:

Let $T = \text{AnnualTurnover}$. To prevent extremely low turnover from making the denominator too small, use a floor $T_0 = 0.125$:

$$
 T_{\text{safe}} = \max(T, T_0).
$$

Define:

$$
 	ext{Fitness} = \text{Sharpe} \cdot \sqrt{\frac{\left|\overline{r}\right|}{T_{\text{safe}}}}.
$$

Interpretation:

- $\overline{r}$ measures average per-trade profitability.
- $\text{Sharpe}$ measures risk-adjusted stability.
- $T_{\text{safe}}$ reflects trading intensity and implied cost pressure.
- The factor $\sqrt{|\overline{r}| / T_{\text{safe}}}$ injects "return quality per unit turnover" into the score, favoring high Sharpe while penalizing excessive trading.

### 5.3 Overall table fields

`compute_complete_stats` returns/prints:

- `Avg Return`: $\overline{r}$ (percentage format).
- `Trades`: total trades $N$.
- `Sharpe`: annualized Sharpe.
- `Turnover`: annual turnover $T$ (shown as "x").
- `Daily`: daily trade frequency (as defined in 5.1).
- `Fitness`: the composite metric defined in 5.2.

### 5.4 Fitness comparison bar charts

The plotting code creates a 1x3 figure to compare the four strategies on:

1. Average return (`Average Return (%)`): plot $\overline{r} \times 100$ in percent.
2. Annualized Sharpe ratio (`Annualized Sharpe Ratio`).
3. Fitness (`Fitness (%)`): plot $\text{Fitness} \times 100$ for readability.

Style notes:

- Consistent colors and hatches are used across the three subplots for easy visual mapping.
- Y-axis limits are adjusted via `apply_axis_limits` to avoid excessive white space.
- `force_plain_axis` disables scientific notation to keep tick labels human-readable.
- Each bar is annotated with its numeric value (returns and Fitness as "x.x%"; Sharpe as a decimal).

---

## 6. Summary: two performance views

In `convlstm_plots.ipynb`, the strategy backtest and evaluation are organized into two layers:

1. **Wealth-curve view (Part 2.3)**:
   - Start from option-level returns, map to account-level per-trade returns via position sizing, fees, and risk clipping.
   - Aggregate daily and build the wealth curve $W_t$, then plot cumulative return curves for the four strategies.
   - Compute mean return, Sharpe, and turnover based on account-level returns, reflecting a more implementable "live trading" performance.

2. **Theoretical metrics view (Part 2.4)**:
   - Compute Sharpe, turnover, and Fitness on option-level returns (ignoring position sizing and fees).
   - Present a standardized risk-return-turnover comparison via a table and 1x3 bar charts.

Together, these two views form the results presentation framework for ConvLSTM strategies: a wealth-curve/account-level view close to live trading, and a standardized metrics view for cross-model comparison.