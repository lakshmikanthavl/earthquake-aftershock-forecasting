# Earthquake Aftershock Forecasting

This college engineering project forecasts where M4.0+ aftershocks are likely to occur during the 30 days following a major earthquake, using a fixed dataset of 118 earthquakes.

---

## 1. Project Problem & Approach

After a large earthquake, secondary tremors (aftershocks) can continue for weeks across the surrounding region. An earlier prototype for this project trained a neural network on a 118-earthquake catalog and reported an average ROC-AUC of `0.8806`. However, when we audited the prototype, we found several methodology issues:

1. **Future-strike leakage:** Fault strike was estimated from the 30-day *future* aftershock cloud and fed into the input features.
2. **Selection bias:** Only mainshocks with at least 20 recorded M4.0+ aftershocks were included (`12` `M7.0+` candidates with `2–18` aftershocks were dropped).
3. **Uncalibrated outputs & overwritten data:** The training script downsampled negative cells (`1:3`) without calibrating the output probabilities, compared against a signed stress score (`[-2, 2]`), and overwrote `data/processed/*.csv` with prediction columns.
4. **Non-chronological splits:** Events were only evaluated with 5-fold `GroupKFold`, without testing whether past earthquakes can predict future ones.

Our goal was to fix these issues using the **exact same 118 earthquakes**, without downloading new events, inventing missing parameters (such as depth or fault-plane angles), or modifying the original prototype files (`app.py`, `data/`, `README 2.md`).

---

## 2. Implementation Workflow (In Order)

1. **Data Preservation & Validation (`src/prepare_data.py`):** Copied `data/events.csv` and the 118 selected `data/raw/*.csv` files into `data_v2/raw/` with SHA-256 checksums, logged the 12 excluded `<20`-aftershock candidate files, and checked timestamps, mainshock duplicates (`0` found), and magnitudes (`4.00–8.20`).
2. **Preprocessing & $T_0$-Only Feature Extraction (`src/features_t0.py`):** Built a $40 \times 40$ spatial grid (`1,600` cells) around each epicenter using only information known at the mainshock time ($T_0$). Future 30-day aftershocks (`0 < dt <= 30` days) were used only to generate ground-truth `aftershock_count` and binary `label` columns.
3. **Validation Splits (`src/splits.py`):** Split the 118 events chronologically into `89` training events (`2000-03-28` to `2016-12-08`) and `29` test events (`2016-12-17` to `2024-01-01`), with zero earthquake overlap. We also kept a 5-fold event-grouped cross-validation across all 118 events as a secondary check.
4. **Model Training & Calibration (`src/baselines.py`, `src/train_ml.py`):** Trained three models on the 89 training events: an Isotropic Radial Baseline, an ETAS-Inspired Spatial Benchmark, and an L2-regularized logistic regression classifier calibrated with 3-fold out-of-fold Platt scaling (which maps raw model scores onto calibrated probabilities in `(0, 1)`).
5. **Evaluation & Serialization (`src/evaluate.py`, `src/export_model.py`):** Evaluated all three models on the same 29 held-out events (`46,400` cells) using PR-AUC (a ranking metric suited for rare positive cells), ROC-AUC, Brier score, Log Loss, and spatial Hit@5%/10%/20%. Saved the fitted ML model to `data_v2/models/ml_calibrated_chrono.json`.
6. **Dashboard (`src/dashboard_service.py`, `src/app_v2.py`):** Built a 5-tab Streamlit dashboard to explore all 118 earthquakes, inspect $40 \times 40$ probability heatmaps, compare model metrics, and view project limitations.

---

## 3. Dataset Summary

| Attribute | Value |
|---|---|
| Candidate Query Threshold | `M7.0+` (`MIN_MAINSHOCK_MAG = 7.0`, `2000-01-01` to `2024-12-31`, USGS) |
| Selected Earthquakes | **118** unique events (`2000-03-28` to `2024-01-01`) |
| Realized Mainshock Magnitudes | **M7.5 – M9.1** (all 118 selected events have `mag >= 7.5`) |
| Excluded Candidates | **12** `M7.0+` raw files in `data/raw/` (`2–18` aftershocks) excluded by `MIN_AFTERSHOCKS = 20` |
| Target Window & Threshold | `(T0, T0 + 30 days]`, `M4.0+` aftershocks (`37,289` raw rows; observed `4.00–8.20`) |
| Spatial Grid | `40 × 40 = 1,600` cells per event (`188,800` total cells) over `[-E, E] × [-E, E]` km |
| Grid Coverage | **`35,555 / 37,289` (`95.35%`)** inside grid; **`1,734` (`4.65%`)** outside grid |
| Positive Cell Prevalence | **`9,905 / 188,800` (`5.2463%`)** (`13–658` positive cells/event, median `68.0`) |

---

## 4. Original Prototype vs. Improved Version

| Aspect | Original Prototype (`app.py`, `features.py`, `train.py`) | Improved Version (`src/`, `data_v2/`) |
|---|---|---|
| Fault Strike | Estimated from future 30-day aftershocks (leakage) | Removed; uses $T_0$-available isotropic geometry |
| Processed Data | Overwritten by `train.py` with `x, y, label, nn, base` | Kept separate in `data_v2/processed/` |
| Validation Split | 5-fold `GroupKFold` only | Primary chronological (`89` train / `29` test) + 5-fold grouped CV |
| Class Imbalance & Calibration | `1:3` downsampled training, uncalibrated MLP | Class-weighted training + 3-fold event-grouped OOF Platt scaling |
| Baseline Score | Raw signed score `base` in `[-2, 2]` (not a probability) | Valid probabilities in `(0, 1)` for all 3 models |
| Evaluation Metrics | ROC-AUC only | PR-AUC, ROC-AUC, Brier, Log Loss, Hit@5%/10%/20%, 95% CIs |
| Model Persistence | Weights not saved | Saved to `data_v2/models/ml_calibrated_chrono.json` |

---

## 5. The 20 $T_0$-Only Model Features

For each grid cell, we compute **14 base features** (`BASE_T0_COLS`) and **6 interaction features** (`INTERACTION_FEATURE_NAMES`) using only mainshock parameters known at $T_0$. Here, $L = 10^{-2.44 + 0.59 M}$ is an empirical Wells & Coppersmith (1994) rupture-length estimate (not a measured fault trace), and $E = \max(80.0, 2.0 \cdot L)$ is the grid half-width in km. Event IDs, cell indices, `aftershock_count`, and `label` are excluded from model inputs.

1. `x`, `y`: Grid cell center East and North offsets from the epicenter (km).
2. `r_km`: Radial distance $\sqrt{x^2 + y^2}$ (km).
3. `r_norm`: Normalized radial distance $r_{\text{km}} / (L / 2)$.
4. `log_r_norm`: Softened log-distance $0.5 \ln(r_{\text{norm}}^2 + 0.15)$.
5. `inv_r2`: Inverse squared distance $(r_{\text{norm}}^2 + 0.15)^{-1}$.
6. `inv_r3`: Inverse cubed distance $(r_{\text{norm}}^2 + 0.15)^{-1.5}$.
7. `mag`: Mainshock magnitude $M$.
8. `length_km`: Empirical rupture-length estimate $L$ (km).
9. `extent_km`: Grid half-width $E$ (km).
10. `cell_area_km2`: Area of one grid cell $(2E / 40)^2$ ($\text{km}^2$).
11. `lat0`, `lon0`, `abs_lat`: Mainshock latitude, longitude, and $|\text{lat}_0|$.
12. `r_norm_sq`: `r_norm * r_norm`.
13. `log_r_norm_sq`: `log_r_norm * log_r_norm`.
14. `mag_x_log_r_norm`: `mag * log_r_norm`.
15. `mag_x_inv_r2`: `mag * inv_r2`.
16. `abs_lat_x_log_r_norm`: `abs_lat * log_r_norm`.
17. `cell_area_scaled_x_inv_r2`: `(cell_area_km2 / 1000.0) * inv_r2`.

*(Items `x`, `y` and `lat0`, `lon0`, `abs_lat` bring the total to 20 features.)*

---

## 6. Three Forecasting Models

1. **Isotropic Radial Baseline (`radial_baseline`):**
   L2-regularized logistic regression (`l2 = 1.0`, Newton-IRLS) trained on standardized `log_r_norm` and `mag`:
   $$P(Y_{i,c}=1) = \sigma\!\left(w_0 + w_1 \tilde{z}_{\log r} + w_2 \tilde{z}_{M}\right)$$

2. **ETAS-Inspired Spatial Benchmark (`etas_spatial_benchmark`):**
   *Not a full space-time ETAS model* (there is no pre-$T_0$ background rate $\mu$ or time-decay term). It models expected 30-day cell intensity $\lambda_{i,c}$ from magnitude scaling, power-law spatial decay, and scaled cell area $A_{i,c} = \text{cell\_area\_km2} / 1000$:
   $$\lambda_{i,c} = \exp\!\big(\beta_0 + \alpha (M_i - 7.5)\big) \cdot (r_{\text{norm}}^2 + d^2)^{-q} \cdot A_{i,c}, \qquad P(Y_{i,c}=1) = 1 - \exp(-\lambda_{i,c})$$
   Fitted on the 89 training events via Nelder-Mead (`b0=0.4772`, `alpha=-1.9221`, `d2=0.0446`, `q=0.9291`).

3. **Calibrated ML Model (`ml_calibrated`):**
   L2-regularized logistic regression (`l2 = 10.0`) on all 20 standardized $T_0$ features, trained with class-balanced weights (`w_pos = n_neg / n_pos`) via mini-batch Adam (`lr=0.08`, `batch_size=8192`, `epochs=6`, `seed=42`). Raw logits $z$ are calibrated with 3-fold event-grouped out-of-fold Platt scaling fit inside the 89 training events (`a = 0.8250`, `b = -2.8907`):
   $$P(Y_{i,c}=1) = \sigma(a \cdot z_{i,c} + b)$$

---

## 7. Evaluation Results

### Chronological Holdout (29 Test Events, 46,400 Cells, 5.4655% Prevalence)

| Model | Pooled PR-AUC (95% CI) | Pooled ROC-AUC (95% CI) | Pooled Brier (95% CI) | Pooled Log Loss (95% CI) | Event Hit@5% | Event Hit@10% | Event Hit@20% |
|---|---|---|---|---|---:|---:|---:|
| `radial_baseline` | **0.3341** [0.2687, 0.3926] | **0.8497** [0.8115, 0.8815] | **0.04300** [0.03271, 0.05562] | **0.1615** [0.1263, 0.2062] | 53.97% | 68.98% | 81.11% |
| `etas_spatial_benchmark` | 0.3326 [0.2647, 0.3944] | 0.8459 [0.7990, 0.8840] | 0.04368 [0.03312, 0.05674] | 0.1648 [0.1277, 0.2116] | 53.97% | **68.99%** | 81.05% |
| `ml_calibrated` | 0.2988 [0.2256, 0.3725] | 0.8155 [0.7425, 0.8702] | 0.04441 [0.03373, 0.05855] | 0.1699 [0.1314, 0.2241] | **53.98%** | 68.92% | **81.12%** |

*(95% CIs use a 100-resample event-cluster bootstrap. ROC-AUC measures ranking across thresholds, not classification accuracy.)*

### Secondary 5-Fold Event-Grouped CV (All 118 Events, 188,800 Cells)

| Model | Pooled PR-AUC | Pooled ROC-AUC | Pooled Brier | Pooled Log Loss | Event Hit@10% |
|---|---:|---:|---:|---:|---:|
| `radial_baseline` | **0.3329** | **0.8254** | **0.04135** | **0.1595** | **69.75%** |
| `etas_spatial_benchmark` | 0.3309 | 0.8205 | 0.04154 | 0.1608 | **69.75%** |
| `ml_calibrated` | 0.3221 | 0.8133 | 0.04183 | 0.1626 | 69.59% |

**Takeaway:** On the chronological test set, the radial baseline and ETAS-inspired spatial benchmark achieve slightly better pooled PR-AUC and calibration scores than the calibrated ML model (`0.3341` and `0.3326` vs. `0.2988` PR-AUC; `0.04300` and `0.04368` vs. `0.04441` Brier). The extra interaction features did not improve held-out performance in this experiment. Without mainshock depth or fault-plane geometry (`strike`, `dip`, `rake`), most of the available $T_0$ signal comes from radial distance decay and magnitude. All three models capture roughly 69% of in-grid aftershocks within the top 10% highest-probability cells.

---

## 8. System Architecture & Repository Structure

```mermaid
flowchart LR
    A["data/events.csv & data/raw/ (Read-Only)"] --> B["src/prepare_data.py"]
    B --> C["data_v2/raw/ & source_manifest.json"]
    C --> D["src/features_t0.py"]
    D --> E["data_v2/processed/ (118 x 1,600 T0 features + labels)"]
    E --> F["src/splits.py"]
    F --> G["splits_manifest.json (89 Train / 29 Test + 5-Fold CV)"]
    E & G --> H["src/evaluate.py (baselines.py + train_ml.py)"]
    H --> I["data_v2/reports/ (evaluation_report.json, predictions_chrono.csv)"]
    E & G --> J["src/export_model.py"]
    J --> K["data_v2/models/ml_calibrated_chrono.json"]
    E & I & K --> L["src/dashboard_service.py"]
    L --> M["src/app_v2.py (Streamlit Dashboard)"]
```

```text
earthquake-aftershock-forecast/
├── app.py, config.py, data.py, features.py, plots.py, train.py  # Preserved original prototype
├── README 2.md                                                  # Preserved original prototype README
├── data/                                                        # Preserved original dataset (read-only)
├── docs/
│   └── Earthquake_Aftershock_Forecasting_Final_Report.md        # College project final report
├── src/
│   ├── config_v2.py, prepare_data.py, features_t0.py, splits.py # Data prep, T0 features & splits
│   ├── math_utils.py, baselines.py, train_ml.py, evaluate.py    # Models & evaluation
│   ├── export_model.py                                          # JSON model serialization
│   ├── dashboard_service.py                                     # Dashboard backend (stdlib)
│   └── app_v2.py                                                # Streamlit dashboard UI
├── data_v2/
│   ├── raw/, interim/, processed/                               # Isolated working data (118 events)
│   ├── models/                                                  # ml_calibrated_chrono.json & README.md
│   └── reports/                                                 # Validation, split & evaluation reports
├── requirements.txt                                             # UI & prototype dependencies
└── README.md                                                    # Project documentation
```

---

## 9. Installation & Running the Dashboard

- **Pipeline & Backend (`src/prepare_data.py`, `features_t0.py`, `splits.py`, `evaluate.py`, `export_model.py`, `dashboard_service.py`):** Use only Python 3.9.6+ standard library modules.
- **Dashboard UI (`src/app_v2.py`):** Requires `streamlit`, `matplotlib`, and `pandas` from `requirements.txt`.

```bash
pip install -r requirements.txt
streamlit run src/app_v2.py
```

---

## 10. Reproducibility & Testing

- **Model serialization:** [ml_calibrated_chrono.json](file:///Users/lakshmikanthavl/Documents/skill%20lab/earthquake-aftershock-forecast/data_v2/models/ml_calibrated_chrono.json) stores all 21 weights, 20 standardizer means/stds, and Platt parameters, and loads via `load_calibrated_ml()` in [train_ml.py](file:///Users/lakshmikanthavl/Documents/skill%20lab/earthquake-aftershock-forecast/src/train_ml.py). Reconstructed predictions match the in-memory model within `0.000e+00` (`<= 1e-8`) and `predictions_chrono.csv` within `5.000e-07` across all `46,400` test rows.
- **Automated backend tests:** Verified `118` events (`89` train / `29` test), `0` NaN/Inf/out-of-range probabilities across `188,800` cells, `<= 1e-6` prediction consistency (`max_diff_radial = 5.000e-07`, `max_diff_etas = 4.991e-07`, `max_diff_ml = 5.000e-07`), `40 × 40` grid integrity, descending Top-15 ranking, and defensive `get_cell()` error handling.
- **Live UI Verification:** The live Streamlit dashboard (`src/app_v2.py`) launched successfully at `http://localhost:8501/` and was manually tested across all five tabs (*Overview*, *Explorer & Forecast Map*, *Model Comparison*, *Prediction Analysis*, and *Methodology & Limitations*). Backend automated testing passed all seven categories. Fresh-machine installation and reproducibility have not been independently verified.

---

## 11. Limitations & Disclaimer

1. **Selection bias ($\ge 20$ aftershocks):** Excluding 12 `M7.0+` candidates with `< 20` aftershocks means results apply only to productive sequences.
2. **Grid coverage:** Forecasts apply only to `[-E, E] × [-E, E]` (`95.35%` of recorded aftershocks; `4.65%` fall outside).
3. **Missing source parameters:** `depth`, `strike`, `dip`, and `rake` are not in `events.csv` and were not fabricated.
4. **Observation-window uncertainty:** Original USGS query logs were not saved, so full 30-day catalog completeness cannot be independently proven for every event (`44` events have last recorded aftershock `< 29.0` days, lowest `12.292` days for `usp000c2ka`).
5. **ETAS-inspired scope:** Uses a spatial triggering kernel without pre-$T_0$ background seismicity rates.
6. **Disclaimer:** This is a college research prototype for academic study only. It is not an operational earthquake warning or forecasting system and must not be used for emergency decisions.
