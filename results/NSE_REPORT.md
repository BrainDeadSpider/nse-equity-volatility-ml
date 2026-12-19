# NSE Equity Return Forecasting & Volatility Modelling — Verified Quant Report

## 1. Panel Hygiene & Critical Data Audit
- **Raw Bhavcopy CSV:** `1,439,710` rows across `1,711` NSE EQ symbols (`2021-04-05` to `2025-04-29`).
- **Full Leak-Free ISO Panel:** `1,370,465` stock-day observations across `1,703` symbols (`11` scale-invariant predictors, zero raw price levels).
- **Liquid Screened Panel (Turnover >= ₹25L/day & Price >= ₹10):** `1,182,887` stock-day observations across `1,688` symbols.
- **Legacy `dayfirst=True` Audit:** Legacy script parsed ISO `YYYY-MM-DD` strings with `dayfirst=True`, dropping days 13–31 (`1.44M -> 503,711` rows) AND transposing month↔day on days 1–12 — a severe time-inversion leak caught & quantified below!

## 2. Two-Leaks Ablation (Why Naive Out-of-Sample R² Was Inflated)
| Pipeline Version | OOS R² | Dir Acc | Diagnosis |
| :--- | ---: | ---: | :--- |
| `leak_1_raw_price_level_and_random_split` | +0.01140 | 0.5155 | Raw price levels + rupee-diff target + random split leaks stock price magnitude and concurrent market days. |
| `leak_2_dayfirst_date_inversion_and_overlap` | +0.39240 | 0.7057 | Passing dayfirst=True on ISO YYYY-MM-DD strings transposed month<->day on days 1-12 and dropped days 13-31 (1.44M -> 504K rows), reversing time inside rolling windows and creating phantom R²=+0.39! |
| `clean_iso_purged_chronological` | -0.01028 | 0.4746 | Strict ISO parsing, scale-invariant predictors, train-only winsorisation, and 5-trading-day purge gap eliminate both leaks; OOS R² collapses to honest near-zero efficient-market territory. |

## 3. 5-Fold Purged Expanding Walk-Forward Benchmark (5-Trading-Day Embargo, Strict ISO)
| Model | Pooled OOS R² | RMSE | MAE | Dir Acc | Mean Daily Rank IC | Ann. IC-IR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mean_baseline` | -0.00085 | 0.04157 | 0.02896 | 0.5024 | +0.00000 | +0.000 |
| `linear_ridge` | +0.00079 | 0.04154 | 0.02899 | 0.5045 | +0.02670 | +5.379 |
| `random_forest` | +0.00360 | 0.04148 | 0.02891 | 0.5067 | +0.01744 | +3.159 |
| `xgboost` | +0.00501 | 0.04145 | 0.02889 | 0.5071 | +0.01861 | +3.338 |

## 4. Strictly Causal Walk-Forward ARIMA(1,0,1) + XGBoost-on-Residuals (326 OOS Days, Lag-1 Features)
| Model | OOS R² | RMSE (%) | MAE (%) | Dir Acc |
| :--- | ---: | ---: | ---: | ---: |
| `mean_baseline` | -0.00087 | 1.3729 | 1.0103 | 0.6012 |
| `arima_1_0_1` | +0.01588 | 1.3613 | 0.9823 | 0.6135 |
| `xgboost_direct_lag1` | +0.06035 | 1.3302 | 0.9868 | 0.5890 |
| `arima_plus_xgb_residuals` | +0.05888 | 1.3313 | 0.9835 | 0.5920 |

## 5. Strictly Causal Walk-Forward GARCH(1,1) Conditional Volatility (Student-t)
- **Fitted parameters (train):** `omega=0.16771`, `alpha_1=0.315`, `beta_1=0.6021`, **persistence `alpha+beta = 0.9171`**, fat-tail Student-t `nu = 4.9`.

| Volatility Model | QLIKE Loss (↓ better) | Vol RMSE (%) | Spearman Corr (↑) | High-Vol Regime AUC (↑) |
| :--- | ---: | ---: | ---: | ---: |
| `persistence_prev_day_r2` | 246.0482 | 1.0193 | +0.2273 | 0.6429 |
| `rolling_20d_vol` | 0.7647 | 0.7166 | +0.1723 | 0.5982 |
| `ewma_riskmetrics_094` | 0.6591 | 0.6755 | +0.1912 | 0.6068 |
| `garch_1_1_student_t` | 0.6397 | 0.7043 | +0.3176 | 0.6688 |
