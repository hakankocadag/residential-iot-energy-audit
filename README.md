# Residential IoT Energy Prediction and Optimal Sensor Placement

**A Temporal Leakage Audit and SHAP-Based Pruning Study**

Hakan Kocadağ (`1031510122@erciyes.edu.tr`) and Ali Mojarrad (`1031510100@erciyes.edu.tr`)  
Department of Software Engineering, Faculty of Engineering, Erciyes University, Kayseri, Türkiye  
Course: Introduction to Data Science | Instructor: Assistant Professor Rukiye Nur Kaçmaz

---

## Overview

Predicting short-term household appliance electricity use from wireless indoor temperature and humidity sensors can look deceptively accurate under randomly shuffled train/test splits. This repository holds the full reproducible code, dataset, experimental tables, figures, and LaTeX source for our empirical audit of the public **UCI Appliances Energy Prediction dataset (#374)** (19,735 ten-minute records over 137 days in a 280 m² Belgian passive house).

We organize all experiments around four research questions:

1. **RQ1 (Linear Models and Hybrid Trade-Offs):** How much do engineered physics features, a `ln(1 + Wh)` target transform (with and without training-only Duan smearing), and L1 LassoCV improve linear accuracy and noise rejection, and can linear or two-stage Lasso+RF models close the gap with trees?
2. **RQ2 (Temporal Leakage Audit):** Do randomly shuffled splits leak timestamps through adjacent 10-minute rows and interpolated airport weather, causing high-capacity trees to collapse on unseen future weeks and 4-fold expanding-window temporal cross-validation?
3. **RQ3 (Sensor Modality Ablation):** Are the wired lighting sub-meter (`lights`) and external Chievres Airport weather telemetry needed once indoor ZigBee sensors and clock time are available, under both random and chronological splits?
4. **RQ4 (Optimal Room Sensor Pruning):** Can train-only SHAP rankings trim nine wireless sensor nodes down to a compact three-sensor kit without sacrificing accuracy, both randomly and on unseen May data?

---

## Main Empirical Findings

### 1. Random 75/25 Benchmark vs. Out-of-Time Reality (RQ1 & RQ2)

On the shuffled 75/25 benchmark split, **93.57%** of test rows lie within ±10 minutes of a training row (`56.00%` have both immediate neighbors in training), and interpolated airport pressure (`Press_mm_hg`) has lag-1 autocorrelation `r₁ = 0.99996`. A diagnostic Random Forest given only weather and time of day recovers the chronological row index with `R² = 0.9088` on the random split versus `-33.1044` chronologically.

| Model Configuration (Wh Scale, S1 = 62 Features unless noted) | Random R² | Random RMSE (Wh) | Unseen May R² | Unseen May RMSE (Wh) | 4-Fold Temporal CV R² (Mean ± SD) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| GBM unreg. (`xgb`, Paper 33) | 0.560 | 66.11 | -6.747 | 245.49 | - |
| GBM unreg. (`xgb`, S1 62) | 0.556 | 66.40 | -18.810 | 392.58 | -6.507 ± 7.662 |
| P12 XGBoost raw (Eng 64, 1,800 trees, no stop) | 0.593 | **63.62** | -2.197 | 157.71 | - |
| P16 XGBoost log (Eng 64; MAE 28.71 Wh, Duan RMSE 66.42 Wh) | 0.550 | 66.86 | - | - | - |
| Extra Trees deep (S1 62) | **0.623** | 61.22 | -0.626 | 112.45 | -0.182 ± 0.363 |
| Hybrid Lasso+RF (S1 62) | 0.491 | 71.15 | +0.124 | 82.58 | - |
| XGBoost reg. log (S1 62, early stop) | 0.549 | 66.98 | +0.139 | 81.85 | +0.106 ± 0.066 |
| LightGBM reg. log (S1 62, early stop) | 0.557 | 66.39 | +0.149 | 81.38 | +0.102 ± 0.071 |
| LassoCV log (S1 62, inner TSCV) | 0.175 | 90.55 | +0.156 | 81.03 | +0.084 ± 0.066 |
| RidgeCV log (S1 62, inner TSCV) | 0.174 | 90.62 | +0.159 | 80.87 | +0.101 ± 0.062 |
| **Random Forest reg. log (S1 62, depth 8)** | 0.375 | 78.83 | **+0.178** | **79.98** | **+0.141 ± 0.054** |
| *Exploratory:* LightGBM log + 36 ambient `dT/dt`, `dRH/dt` (98 feats) | - | - | **+0.229** | **77.44** | - |
| *Exploratory:* LassoCV log + 36 ambient `dT/dt`, `dRH/dt` (98 feats) | - | - | **+0.195** | **79.14** | - |

*Key takeaways:*
- On the shuffled split, **P12** reaches `63.62 Wh` RMSE (`31.09 Wh` MAE, 5-fold CV `65.46 ± 2.75 Wh`) and **P16** reaches `28.71 Wh` MAE (`24.5%` MAPE; `66.42 Wh` RMSE with training-only Duan smearing).
- On raw Wh, physics features lift linear `R²` from `0.161` (P01) to `0.224` (P09), while `ln(1 + Wh)` + LassoCV (P14) cuts MAE from `52.74` to `42.41 Wh` and drives synthetic noise columns (`rv1`, `rv2`) to exact zero under the restricted `alpha` grid.
- Once temporal leakage is removed, unregularized trees collapse while regularized log-target models converge around `R² ≈ 0.14` to `0.18` in May (`0.08` to `0.14` across 4-fold temporal CV). Adding strictly non-intrusive 10-min and 30-min ambient rate-of-change features (`dT/dt`, `dRH/dt`) raises May LightGBM to `R² = +0.229` in an exploratory test.

### 2. Modality Ablation and Compact Three-Sensor Placement (RQ3 & RQ4)

- **RQ3 (Wired lights and airport weather):** Dropping the wired `lights` sub-meter (`S2` vs. `S1`) costs only `-0.0028` `R²` on the random split (`0.5747 -> 0.5719`) and changes chronological May `R²` by less than `0.01` in every model tested (`+0.1487 -> +0.1549` LightGBM, `+0.1594 -> +0.1667` RidgeCV, `+0.1561 -> +0.1531` LassoCV). Out-of-time, the nine ZigBee nodes (`S3`, which retain exterior node `T6`/`RH_6`: `+0.1399` LGBM, `+0.1550` LassoCV, `+0.1652` RidgeCV) beat airport weather alone (`S4`: `+0.0508`, `+0.0682`, `+0.0860`) by 1.9x to 2.8x.
- **RQ4 (Random split):** Pruning nine nodes to three (`T3` Laundry, `T2` Living, `T8` Teen room 2) saves **66.7%** of wireless room hardware and captures **52.2%** of the incremental indoor-sensor gain above weather plus time (`97.0%` of total weather-included `R²`, of which weather and time alone already provide `93.7%`).
- **RQ4 (Chronological May split):** Using train-only SHAP rankings on the RQ4 feature matrix, the best of the three kits tested, **`(T3, T9, T8)`**, exceeds the matched nine-sensor baseline in May, reaching **`R² = +0.1663`** (`80.54 Wh`, indoor-only LassoCV) and **`+0.1646`** (`80.62 Wh`, LightGBM with weather, evaluated on the LassoCV-ranked kit), compared with `+0.1294` and `+0.0985` for all nine zones. Across both splits and both explainers, **T3 (Laundry Room)** ranks #1.

---

## Repository Structure

```text
residential-iot-energy-audit/
├── data/
│   └── energydata_complete.csv                  # UCI #374 dataset (19,735 x 29, 11.4 MiB)
├── src/
│   ├── 01_data_audit.py                         # Integrity checks, timestamps, skewness
│   ├── 02_eda_visuals.py                        # Diurnal load profile & EDA plots
│   ├── 03_outliers_and_vif.py                   # IQR, Z-score, DBSCAN, LOF, centered VIF
│   ├── 04_autonomous_literature_experiments.py  # RQ1-RQ4 baseline, leakage & random SHAP
│   ├── 05_modular_pipeline_tournament.py        # 24-pipeline grid (P01-P24) & 5-fold CV
│   ├── 06_chronological_cv_and_pruning.py       # Duan smearing, 4-fold TCV, chrono RQ3/RQ4 & dT/dt
│   └── 07_build_paper_figures.py                # Regenerates fig02-fig08 (paper Figs. 2-4, 8-11) at 300 DPI
├── outputs/
│   ├── tables/                                  # All verified CSV result tables (Tables 5-11)
│   ├── summaries/                               # Structured JSON diagnostics and curves
│   └── figures/                                 # Exploratory diagnostic figures (scripts 02-05)
├── paper/
│   ├── main.tex                                 # Final IEEE two-column LaTeX manuscript
│   └── figures/                                 # All 11 paper figures (fig01-fig11) + floor-plan assets
├── run_all.py                                   # End-to-end runner executing scripts 01 through 07
├── requirements.txt                             # Pinned Python 3.13.5 environment
├── CITATION.cff                                 # Machine-readable citation metadata
├── LICENSE                                      # MIT license + third-party data/figure notices
└── README.md
```

---

## Paper-to-File Index

Every empirical table and figure in [`paper/main.tex`](paper/main.tex) maps directly to a reproducible script and saved output file:

| Paper Item | Content | Generating Script | Output Artifact |
| :--- | :--- | :--- | :--- |
| Table 2 & Fig. 2-3 | Dataset audit, 144-slot diurnal curve, log target transform | [`src/01_data_audit.py`](src/01_data_audit.py), [`src/02_eda_visuals.py`](src/02_eda_visuals.py), [`src/07_build_paper_figures.py`](src/07_build_paper_figures.py) | [`outputs/summaries/audit_summary.json`](outputs/summaries/audit_summary.json), [`paper/figures/fig02_diurnal_profile.png`](paper/figures/fig02_diurnal_profile.png), [`paper/figures/fig03_target_distribution.png`](paper/figures/fig03_target_distribution.png) |
| Fig. 4 | Outlier audit & centered VIF multicollinearity (> 10) | [`src/03_outliers_and_vif.py`](src/03_outliers_and_vif.py), [`src/07_build_paper_figures.py`](src/07_build_paper_figures.py) | [`outputs/tables/vif_table.csv`](outputs/tables/vif_table.csv), [`outputs/summaries/outliers_vif_summary.json`](outputs/summaries/outliers_vif_summary.json), [`paper/figures/fig04_vif_multicollinearity.png`](paper/figures/fig04_vif_multicollinearity.png) |
| Tables 5 & 6 | 24-pipeline tournament (P01-P24), 5-fold CV, Duan smearing, Extra Trees & Hybrid Lasso+RF | [`src/05_modular_pipeline_tournament.py`](src/05_modular_pipeline_tournament.py), [`src/06_chronological_cv_and_pruning.py`](src/06_chronological_cv_and_pruning.py) | [`outputs/tables/focused_24_pipeline_leaderboard.csv`](outputs/tables/focused_24_pipeline_leaderboard.csv), [`outputs/tables/kfold_cv_results.csv`](outputs/tables/kfold_cv_results.csv), [`outputs/tables/duan_smearing_summary.csv`](outputs/tables/duan_smearing_summary.csv), [`outputs/tables/extra_and_hybrid_baselines.csv`](outputs/tables/extra_and_hybrid_baselines.csv) |
| Fig. 8 | Identical P12 XGBoost learning curves (random vs. May) | [`src/06_chronological_cv_and_pruning.py`](src/06_chronological_cv_and_pruning.py), [`src/07_build_paper_figures.py`](src/07_build_paper_figures.py) | [`outputs/summaries/dense_learning_curves.json`](outputs/summaries/dense_learning_curves.json), [`paper/figures/fig05_p12_learning_curves.png`](paper/figures/fig05_p12_learning_curves.png) |
| Table 7 & Fig. 9 | Equal-parity S1 (62) audit: random vs. May vs. 4-fold TCV | [`src/06_chronological_cv_and_pruning.py`](src/06_chronological_cv_and_pruning.py), [`src/07_build_paper_figures.py`](src/07_build_paper_figures.py) | [`outputs/tables/table7_equal_parity_may.csv`](outputs/tables/table7_equal_parity_may.csv), [`outputs/tables/table7_temporal_cv_4fold.csv`](outputs/tables/table7_temporal_cv_4fold.csv), [`paper/figures/fig06_chrono_leakage.png`](paper/figures/fig06_chrono_leakage.png) |
| Table 8 | RQ3 modality ablation (random vs. chronological May) | [`src/04_autonomous_literature_experiments.py`](src/04_autonomous_literature_experiments.py), [`src/06_chronological_cv_and_pruning.py`](src/06_chronological_cv_and_pruning.py) | [`outputs/tables/literature_experiment_results.csv`](outputs/tables/literature_experiment_results.csv), [`outputs/tables/table8_chrono_rq3_ablation.csv`](outputs/tables/table8_chrono_rq3_ablation.csv) |
| Tables 9, 10, 11 & Figs. 10-11 | RQ4 SHAP rankings, k = 0..9 sweeps, compact kits & floor plans | [`src/04_autonomous_literature_experiments.py`](src/04_autonomous_literature_experiments.py), [`src/06_chronological_cv_and_pruning.py`](src/06_chronological_cv_and_pruning.py), [`src/07_build_paper_figures.py`](src/07_build_paper_figures.py) | [`outputs/tables/table10_chrono_rq4_sweep.csv`](outputs/tables/table10_chrono_rq4_sweep.csv), [`outputs/tables/table10_chrono_rq4_kits.csv`](outputs/tables/table10_chrono_rq4_kits.csv), [`outputs/tables/table11_shap_room_rankings.csv`](outputs/tables/table11_shap_room_rankings.csv), [`paper/figures/fig07_sensor_pareto.png`](paper/figures/fig07_sensor_pareto.png), [`paper/figures/fig08_floorplans_and_shap.png`](paper/figures/fig08_floorplans_and_shap.png) |
| Section VII.B | Exploratory ambient rate-of-change diagnostic (`dT/dt`, `dRH/dt`) | [`src/06_chronological_cv_and_pruning.py`](src/06_chronological_cv_and_pruning.py) | [`outputs/tables/exploratory_ambient_derivatives_may.csv`](outputs/tables/exploratory_ambient_derivatives_may.csv) |

---

## Reproducing All Results

All published numbers were generated on **Python 3.13.5** with the exact pinned packages in [`requirements.txt`](requirements.txt) (`scikit-learn==1.6.1`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `shap==0.54.1`) and `random_state=42`.

```bash
git clone https://github.com/hakankocadag/residential-iot-energy-audit.git
cd residential-iot-energy-audit
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run all seven stages sequentially (~6-8 minutes on a modern laptop CPU)
python run_all.py
```

To resume from a specific stage (for example, re-running only the chronological audit and paper figures):

```bash
python run_all.py --from 6
```

To compile [`paper/main.tex`](paper/main.tex), upload `paper/main.tex` and `paper/figures/` to Overleaf (standard TeX Live, `pdfLaTeX`).

---

## Limitations

1. **Single building and 4.5-month window:** UCI #374 covers one 280 m² Belgian passive house from January to May 2016; summer cooling loads and other building layouts are untested.
2. **Inter-room collinearity in global SHAP:** Strong inter-room correlation (`r(T9, T7) = 0.945`, `r(T9, T8) = 0.869`) can cause tree and linear explainers to split credit across upstairs bedrooms.
3. **Fixed tree hyperparameters and no formal hypothesis tests:** Tree regularization settings were fixed (with early stopping confined to the internal 85/15 validation tail), and cross-validation scores are reported as mean ± SD without p-value claims.
4. **High-load volatility without electrical sub-metering:** Short-cycle appliance spikes remain difficult to predict cleanly from ambient temperature and humidity alone.
5. **Reused May holdout and interpolated weather:** Because the May block was reused across model, sensor-kit, and derivative-feature comparisons, those results should be read as exploratory rather than a single untouched test. Hourly airport weather was linearly interpolated using the next hourly observation, making the task offline estimation rather than real-time forecasting.

---

## Data, License, and Citation

- **Code:** Released under the [MIT License](LICENSE).
- **Dataset:** UCI Machine Learning Repository #374, L. M. Candanedo (2017), DOI: `10.24432/C5VC8G` (CC BY 4.0).
- **House Photo and Floor Plans:** Adapted for academic illustration from L. M. Candanedo, V. Feldheim, and D. Deramaix, *Energy and Buildings*, vol. 140, pp. 81-97, 2017, DOI: `10.1016/j.enbuild.2017.01.083`.

```bibtex
@misc{kocadag2026iot,
  author       = {Kocada{\u{g}}, Hakan and Mojarrad, Ali},
  title        = {Residential IoT Energy Prediction and Optimal Sensor Placement: A Temporal Leakage Audit and SHAP-Based Pruning Study},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/hakankocadag/residential-iot-energy-audit}}
}
```
