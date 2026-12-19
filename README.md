# NSE Equity Return Forecasting & Volatility Modelling

A leakage-safe empirical study on **1.44M NSE cash-equity bhavcopy observations** (`1,711` symbols, Apr 2021 – Apr 2025): forensic ablation of two silent look-ahead leaks, 5-fold purged expanding walk-forward cross-sectional return benchmarks, causal `ARIMA(1,0,1) + XGBoost` residual forecasting, and `GARCH(1,1)-t` conditional volatility modelling.

---

## 1. Panel hygiene & predictors

- **Raw NSE bhavcopy:** `1,439,710` rows across `1,711` EQ symbols (`2021-04-05` to `2025-04-29`).
- **Full leak-free ISO panel:** `1,370,465` stock-days (`1,703` symbols) after strict `%Y-%m-%d` parsing, Excel-error / `inf` cleanup, `(SYMBOL, DATE1)` deduplication, penny-stock (`< ₹5`) and corporate-action jump filtering.
- **Liquid screened panel (turnover ≥ ₹25L/day & close ≥ ₹10):** `1,182,887` stock-days across `1,688` symbols.
- **11 scale-invariant predictors (zero raw price levels):** `ClOP_per`, `Wick_Percentage`, `HiLo_Percentage`, `delivery_vol_ratio`, `volatility_score`, `ATR_ratio`, `rolling_skew`, `rolling_vol`, `BB_width_pct`, `volume_zscore`, `NR7`.

---

## 2. Forensic two-leaks ablation

An early prototype reported an implausible out-of-sample $R^2$ of `+0.39` on 5-day equity returns. Rather than shipping a phantom result, `nse_equity_pipeline.py` isolates both bugs explicitly:

| Pipeline version | OOS R² | Dir Acc | Root cause |
|:---|---:|---:|:---|
| `leak_1_raw_price_level_and_random_split` | `+0.01140` | 51.55% | Raw OHLCV levels + rupee-diff target + random split leaks stock price scale and concurrent cross-sectional days |
| `leak_2_dayfirst_date_inversion_and_overlap` | **`+0.39240`** | **70.57%** | Passing `dayfirst=True` on ISO `YYYY-MM-DD` strings silently dropped days 13–31 (`1.44M → 503.7K` rows) and transposed month↔day on days 1–12, reversing time inside rolling windows |
| **`clean_iso_purged_chronological`** | **`-0.01028`** | **47.46%** | Strict ISO parsing, scale-invariant features, train-only winsorisation, and a 5-trading-day embargo eliminate both leaks; single-split OOS R² collapses to honest near-zero efficient-market territory |

---

## 3. 5-fold purged expanding walk-forward benchmark

Strict chronological expanding folds with a **5-trading-day purge embargo** (matching the 5-day forward return horizon) and inside-fold winsorisation + median imputation only (`1.18M` liquid stock-days):

| Model | Pooled OOS R² | RMSE | MAE | Dir Acc | Mean Daily Rank IC | Ann. IC-IR |
|:---|---:|---:|---:|---:|---:|---:|
| `mean_baseline` | -0.00085 | 0.04157 | 0.02896 | 50.24% | +0.00000 | +0.000 |
| **`linear_ridge`** | +0.00079 | 0.04154 | 0.02899 | 50.45% | **`+0.02670`** | **`+5.379`** |
| `random_forest` | +0.00360 | 0.04148 | 0.02891 | 50.67% | +0.01744 | +3.159 |
| **`xgboost`** | **`+0.00501`** | **0.04145** | **0.02889** | **50.71%** | +0.01861 | +3.338 |

---

## 4. Causal `ARIMA(1,0,1) + XGBoost` residuals (326 OOS trading days)

Daily NSE equal-weighted return prediction with strictly lagged features ($X_{t-1} \to r_t$) and causal expanding `ARIMA(1,0,1)` fitted strictly on $r_{0..t-1}$:

| Model | OOS R² | RMSE (%) | MAE (%) | Dir Acc |
|:---|---:|---:|---:|---:|
| `mean_baseline` | -0.00087 | 1.3729 | 1.0103 | 60.12% |
| `arima_1_0_1` | +0.01588 | 1.3613 | 0.9823 | 61.35% |
| `arima_plus_xgb_residuals` | **`+0.05888`** | 1.3313 | 0.9835 | 59.20% |
| `xgboost_direct_lag1` | **`+0.06035`** | **1.3302** | 0.9868 | 58.90% |

---

## 5. Causal walk-forward `GARCH(1,1)-t` conditional volatility

Returns are noisy; conditional variance is strongly persistent. Expanding walk-forward `GARCH(1,1)` with Student-*t* innovations ($\omega=0.1677$, $\alpha_1=0.3150$, $\beta_1=0.6021$, persistence $\alpha+\beta=0.9171$, fat-tail $\nu=4.9$):

| Volatility model | QLIKE Loss (↓) | Vol RMSE (%) | Spearman Corr (↑) | High-Vol Regime AUC (↑) |
|:---|---:|---:|---:|---:|
| `persistence_prev_day_r2` | 246.0482 | 1.0193 | +0.2273 | 0.6429 |
| `rolling_20d_vol` | 0.7647 | 0.7166 | +0.1723 | 0.5982 |
| `ewma_riskmetrics_094` | 0.6591 | **0.6755** | +0.1912 | 0.6068 |
| **`garch_1_1_student_t`** | **`0.6397`** | 0.7043 | **`+0.3176`** | **`0.6688`** |

![NSE return & volatility diagnostics](results/nse_diagnostics.png)

Full numerical output is archived in [`results/NSE_REPORT.md`](results/NSE_REPORT.md) and [`results/nse_results.json`](results/nse_results.json).

---

## Running it

```bash
pip install -r requirements.txt
python nse_equity_pipeline.py path/to/merged_cash_stocks.csv
```

Outputs regenerate `results/NSE_REPORT.md`, `results/nse_results.json`, and `results/nse_diagnostics.png`.

### Scope & limitations

- **Research / signal study only (no transaction-cost PnL claim):** Reported Rank IC and OOS $R^2$ are gross statistical predictability metrics before brokerage, STT, bid-ask spread, and impact costs; real-world alpha on daily cross-sectional turnover requires explicit execution simulation.
- **Data:** Constructed from public NSE daily equity bhavcopy archives (`SYMBOL`, `SERIES`, `DATE1`, OHLCV, delivery volume). Raw CSVs are excluded from git due to file size.
