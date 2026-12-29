"""Script 06: Equal-Parity Chronological Audit, 4-Fold Temporal CV, and Train-Only SHAP Pruning.

Reproduces all extended chronological, cross-validation, ablation, retransformation,
sensor-pruning, and exploratory diagnostic results reported in the paper:
  - Exact 1,800-tree P12 XGBoost learning curves (Random 75/25 vs. Chronological May)
    and 1,500-tree unregularized Paper-33 GBM curve, plus 144-slot diurnal & 92-step
    discrete target profiles -> outputs/summaries/dense_learning_curves.json
  - Training-only Duan's smearing estimator on random and chronological log1p models
    -> outputs/tables/duan_smearing_summary.csv
  - Non-lagged Extra Trees and two-stage Hybrid Lasso+RF residual baselines
    -> outputs/tables/extra_and_hybrid_baselines.csv
  - Equal-parity S1 (62-feature) May audit across all regression model families
    -> outputs/tables/table7_equal_parity_may.csv
  - 4-fold expanding-window temporal cross-validation (TimeSeriesSplit) with
    symmetric time-aware inner validation -> outputs/tables/table7_temporal_cv_4fold.csv
  - Leak-free chronological RQ3 modality ablation (S1-S4)
    -> outputs/tables/table8_chrono_rq3_ablation.csv
  - Random train-only TreeSHAP verification, chronological train-only SHAP room
    rankings, k=0..9 chronological pruning sweeps, and 3-sensor kit head-to-head
    comparisons -> outputs/tables/table10_chrono_rq4_sweep.csv,
                   outputs/tables/table10_chrono_rq4_kits.csv,
                   outputs/tables/table11_shap_room_rankings.csv
  - Exploratory diagnostic adding 36 non-intrusive ambient temporal derivatives
    (dT/dt, dRH/dt over 10-min and 30-min lags)
    -> outputs/tables/exploratory_ambient_derivatives_may.csv
  - Full structured JSON summary -> outputs/summaries/chronological_audit_summary.json
"""

from __future__ import annotations

import importlib.util
import json
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
SUMMARIES_DIR = PROJECT_ROOT / "outputs" / "summaries"
RANDOM_STATE = 42


def load_module(name: str, path: Path) -> Any:
    """Import sibling pipeline script dynamically by path."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, R2, and MAPE (%) strictly in physical Wh units."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100.0)
    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
        "MAPE": round(mape, 4),
    }


def safe_expm1(z: np.ndarray) -> np.ndarray:
    """Invert log1p predictions safely with non-negative Wh floor."""
    return np.clip(np.expm1(np.clip(z, -0.999999, 15.0)), 0.0, None)


def duan_predict(
    z_tr_true: np.ndarray,
    z_tr_pred: np.ndarray,
    z_te_pred: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Apply training-only Duan (1983) smearing estimator for log1p targets."""
    smear = float(np.mean(np.exp(np.clip(z_tr_true - z_tr_pred, -10.0, 10.0))))
    y_te_smear = np.clip(smear * np.exp(np.clip(z_te_pred, -0.999999, 15.0)) - 1.0, 0.0, None)
    return y_te_smear, round(smear, 6)


def main() -> None:
    """Run all extended chronological audits and export paper-ready CSV/JSON outputs."""
    t0_all = time.perf_counter()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

    mod04 = load_module("mod04", PROJECT_ROOT / "src" / "04_autonomous_literature_experiments.py")
    mod05 = load_module("mod05", PROJECT_ROOT / "src" / "05_modular_pipeline_tournament.py")

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    feat04, fg04 = mod04.build_feature_dataframe(df)
    feat05, sp05 = mod05.build_feature_spaces(df)

    y_raw = df["Appliances"].to_numpy(dtype=np.float64)
    y_log = np.log1p(y_raw)

    splits = mod04.get_splits(df)
    r_tr, r_te = splits["Random_75_25"]
    c_tr, c_te = splits["Chronological_75_25"]

    cols_p12 = sp05["Engineered_Physical"]  # 64 features
    cols_s1 = fg04["eng_full_clean"]        # 62 features (no rv1/rv2)
    cols_paper = fg04["paper_clean"]        # 33 features (Paper_Clean)

    summary: dict[str, Any] = {
        "environment": {
            "xgboost_version": xgb.__version__,
            "lightgbm_version": lgb.__version__,
            "shap_version": shap.__version__,
            "random_state": RANDOM_STATE,
            "n_rows": int(len(df)),
            "n_train": int(len(r_tr)),
            "n_test": int(len(r_te)),
        },
        "upstairs_room_correlations": {
            "r_T9_T7": round(float(df["T9"].corr(df["T7"])), 6),
            "r_T9_T8": round(float(df["T9"].corr(df["T8"])), 6),
            "r_T7_T8": round(float(df["T7"].corr(df["T8"])), 6),
        },
    }

    # =========================================================================
    # 1. DENSE LEARNING CURVES, 144-SLOT DIURNAL PROFILE & 92-STEP HISTOGRAM
    # =========================================================================
    print("=== 1. DENSE LEARNING CURVES & DIURNAL/HISTOGRAM PROFILES ===")
    X_p12_df = feat05[cols_p12]
    m_p12_rand = mod05.build_estimator("XGBoost", "Raw_Wh")
    m_p12_rand.fit(
        X_p12_df.iloc[r_tr], y_raw[r_tr],
        eval_set=[(X_p12_df.iloc[r_tr], y_raw[r_tr]), (X_p12_df.iloc[r_te], y_raw[r_te])],
        verbose=False,
    )
    ev_r = m_p12_rand.evals_result()
    p12_tr = [round(float(v), 2) for v in ev_r["validation_0"]["rmse"]]
    p12_te = [round(float(v), 2) for v in ev_r["validation_1"]["rmse"]]
    p12_rand_m = compute_metrics(y_raw[r_te], np.clip(m_p12_rand.predict(X_p12_df.iloc[r_te]), 0.0, None))

    m_p12_chr = mod05.build_estimator("XGBoost", "Raw_Wh")
    m_p12_chr.fit(
        X_p12_df.iloc[c_tr], y_raw[c_tr],
        eval_set=[(X_p12_df.iloc[c_tr], y_raw[c_tr]), (X_p12_df.iloc[c_te], y_raw[c_te])],
        verbose=False,
    )
    ev_c = m_p12_chr.evals_result()
    p12_chr_tr = [round(float(v), 2) for v in ev_c["validation_0"]["rmse"]]
    p12_chr_te = [round(float(v), 2) for v in ev_c["validation_1"]["rmse"]]
    p12_chr_m = compute_metrics(y_raw[c_te], np.clip(m_p12_chr.predict(X_p12_df.iloc[c_te]), 0.0, None))
    p12_chr_best_tree = int(np.argmin(p12_chr_te)) + 1
    p12_chr_min_rmse = float(min(p12_chr_te))

    X_paper_df = feat04[cols_paper]
    gbm_unreg_paper = xgb.XGBRegressor(
        n_estimators=1500, max_depth=5, learning_rate=0.05,
        subsample=1.0, colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=0.0,
        min_child_weight=1, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1,
    )
    gbm_unreg_paper.fit(
        X_paper_df.iloc[c_tr], y_raw[c_tr],
        eval_set=[(X_paper_df.iloc[c_tr], y_raw[c_tr]), (X_paper_df.iloc[c_te], y_raw[c_te])],
        verbose=False,
    )
    ev_g = gbm_unreg_paper.evals_result()
    chr_tr = [round(float(v), 2) for v in ev_g["validation_0"]["rmse"]]
    chr_te = [round(float(v), 2) for v in ev_g["validation_1"]["rmse"]]

    df["slot"] = df["date"].dt.hour * 6 + df["date"].dt.minute // 10
    grp = df.groupby("slot")["Appliances"]
    slot_mean = [round(float(x), 1) for x in grp.mean().values]
    slot_med = [round(float(x), 1) for x in grp.median().values]
    slot_ci95 = [round(float(1.96 * s / np.sqrt(c)), 1) for s, c in zip(grp.std(ddof=1).values, grp.count().values)]
    peak_slot = int(np.argmax(slot_mean))
    trough_slot = int(np.argmin(slot_mean))
    vc = df["Appliances"].value_counts().sort_index()
    disc_wh = [[int(k), int(v)] for k, v in vc.items()]

    dense_curves = {
        "p12_tr": p12_tr,
        "p12_te": p12_te,
        "p12_chr_tr": p12_chr_tr,
        "p12_chr_te": p12_chr_te,
        "p12_chr_best_tree": p12_chr_best_tree,
        "p12_chr_min_rmse": p12_chr_min_rmse,
        "chr_tr": chr_tr,
        "chr_te": chr_te,
        "slot_mean": slot_mean,
        "slot_med": slot_med,
        "slot_ci95": slot_ci95,
        "peak_slot": peak_slot,
        "trough_slot": trough_slot,
        "disc_wh": disc_wh,
    }
    (SUMMARIES_DIR / "dense_learning_curves.json").write_text(
        json.dumps(dense_curves, separators=(",", ":")), encoding="utf-8"
    )
    print(f"  P12 Random -> Train {p12_tr[-1]:.2f} Wh, Test {p12_te[-1]:.2f} Wh (R2={p12_rand_m['R2']:.4f})")
    print(f"  P12 Chrono -> Min {p12_chr_min_rmse:.2f} @ tree {p12_chr_best_tree}, Final {p12_chr_te[-1]:.2f} Wh (R2={p12_chr_m['R2']:.4f})")

    # =========================================================================
    # 2. DUAN SMEARING ON RANDOM P14 & P16
    # =========================================================================
    print("\n=== 2. DUAN SMEARING (RANDOM P14 & P16) ===")
    duan_rows: list[dict[str, Any]] = []

    sc14 = StandardScaler()
    X14_tr = sc14.fit_transform(X_p12_df.iloc[r_tr])
    X14_te = sc14.transform(X_p12_df.iloc[r_te])
    m_p14 = mod05.build_estimator("LassoCV", "Log1p_Wh").fit(X14_tr, y_log[r_tr])
    p14_ztr, p14_zte = m_p14.predict(X14_tr), m_p14.predict(X14_te)
    p14_naive = compute_metrics(y_raw[r_te], safe_expm1(p14_zte))
    p14_du_pred, p14_sm = duan_predict(y_log[r_tr], p14_ztr, p14_zte)
    p14_duan = compute_metrics(y_raw[r_te], p14_du_pred)
    duan_rows.append({
        "Split": "Random_75_25", "Model": "P14_LassoCV_Log1p", "Smear_Factor": p14_sm,
        "Naive_RMSE": p14_naive["RMSE"], "Naive_MAE": p14_naive["MAE"], "Naive_R2": p14_naive["R2"],
        "Duan_RMSE": p14_duan["RMSE"], "Duan_MAE": p14_duan["MAE"], "Duan_R2": p14_duan["R2"],
    })

    m_p16 = mod05.build_estimator("XGBoost", "Log1p_Wh").fit(X_p12_df.iloc[r_tr], y_log[r_tr])
    p16_ztr, p16_zte = m_p16.predict(X_p12_df.iloc[r_tr]), m_p16.predict(X_p12_df.iloc[r_te])
    p16_naive = compute_metrics(y_raw[r_te], safe_expm1(p16_zte))
    p16_du_pred, p16_sm = duan_predict(y_log[r_tr], p16_ztr, p16_zte)
    p16_duan = compute_metrics(y_raw[r_te], p16_du_pred)
    duan_rows.append({
        "Split": "Random_75_25", "Model": "P16_XGBoost_Log1p", "Smear_Factor": p16_sm,
        "Naive_RMSE": p16_naive["RMSE"], "Naive_MAE": p16_naive["MAE"], "Naive_R2": p16_naive["R2"],
        "Duan_RMSE": p16_duan["RMSE"], "Duan_MAE": p16_duan["MAE"], "Duan_R2": p16_duan["R2"],
    })
    print(f"  P14: naive RMSE={p14_naive['RMSE']:.2f} -> Duan={p14_duan['RMSE']:.2f} (s={p14_sm:.3f})")
    print(f"  P16: naive RMSE={p16_naive['RMSE']:.2f} -> Duan={p16_duan['RMSE']:.2f} (s={p16_sm:.3f})")

    # =========================================================================
    # 3. EXTRA TREES & TWO-STAGE HYBRID LASSO+RF BASELINES (S1=62)
    # =========================================================================
    print("\n=== 3. EXTRA TREES & HYBRID LASSO+RF BASELINES (S1=62) ===")
    ext_rows: list[dict[str, Any]] = []
    extra_map: dict[str, dict[str, Any]] = {}
    for split_name, (tr_i, te_i) in [("Random_75_25", (r_tr, r_te)), ("Chronological_75_25", (c_tr, c_te))]:
        Xtr_df, Xte_df = feat04[cols_s1].iloc[tr_i], feat04[cols_s1].iloc[te_i]
        ytr, yte = y_raw[tr_i], y_raw[te_i]

        t0 = time.perf_counter()
        et_deep = ExtraTreesRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=1, max_features=0.75,
            n_jobs=-1, random_state=RANDOM_STATE,
        ).fit(Xtr_df, ytr)
        t_et = round(time.perf_counter() - t0, 2)
        m_et_deep = compute_metrics(yte, et_deep.predict(Xte_df))

        et_reg = ExtraTreesRegressor(
            n_estimators=200,
            max_depth=14 if split_name == "Random_75_25" else 8,
            min_samples_leaf=4 if split_name == "Random_75_25" else 25,
            max_features=0.6, n_jobs=-1, random_state=RANDOM_STATE,
        ).fit(Xtr_df, ytr)
        m_et_reg = compute_metrics(yte, et_reg.predict(Xte_df))

        t0 = time.perf_counter()
        sc_h = StandardScaler()
        Xtr_s, Xte_s = sc_h.fit_transform(Xtr_df), sc_h.transform(Xte_df)
        cv_inner = TimeSeriesSplit(n_splits=5) if split_name == "Chronological_75_25" else 5
        las_h = LassoCV(
            alphas=np.logspace(-3, 2, 35), cv=cv_inner, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE
        ).fit(Xtr_s, ytr)
        sel_mask = np.abs(las_h.coef_) > 1e-6
        if sel_mask.sum() < 3:
            sel_mask = np.ones(Xtr_df.shape[1], dtype=bool)
        rf_res = RandomForestRegressor(
            n_estimators=180,
            max_depth=18 if split_name == "Random_75_25" else 6,
            min_samples_leaf=4 if split_name == "Random_75_25" else 30,
            max_features=0.55, n_jobs=-1, random_state=RANDOM_STATE,
        ).fit(Xtr_df.loc[:, sel_mask], ytr - las_h.predict(Xtr_s))
        pred_hyb = np.clip(las_h.predict(Xte_s) + rf_res.predict(Xte_df.loc[:, sel_mask]), 0.0, None)
        t_hyb = round(time.perf_counter() - t0, 2)
        m_hyb = compute_metrics(yte, pred_hyb)

        extra_map[split_name] = {
            "ExtraTrees_Deep": m_et_deep,
            "ExtraTrees_Reg": m_et_reg,
            "Hybrid_LassoRF": m_hyb,
            "Hybrid_ActiveFeats": int(sel_mask.sum()),
            "ExtraTrees_Deep_Time_s": t_et,
            "Hybrid_Time_s": t_hyb,
        }
        for label, m_obj, dt in [
            ("ExtraTrees_Deep", m_et_deep, t_et),
            ("ExtraTrees_Reg", m_et_reg, np.nan),
            ("Hybrid_LassoRF", m_hyb, t_hyb),
        ]:
            ext_rows.append({"Split": split_name, "Model": label, "Fit_Time_s": dt, **m_obj})
        print(f"  {split_name:<20} | ET_Deep R2={m_et_deep['R2']:+.4f} RMSE={m_et_deep['RMSE']:.2f} "
              f"| ET_Reg R2={m_et_reg['R2']:+.4f} | Hybrid R2={m_hyb['R2']:+.4f} RMSE={m_hyb['RMSE']:.2f}")

    pd.DataFrame(ext_rows).to_csv(TABLES_DIR / "extra_and_hybrid_baselines.csv", index=False)

    # =========================================================================
    # 4. EQUAL-PARITY S1 (62) MAY AUDIT (TABLE 7)
    # =========================================================================
    print("\n=== 4. EQUAL-PARITY S1 (62) RANDOM VS. CHRONOLOGICAL MAY AUDIT ===")
    Xtr_r, Xte_r = feat04[cols_s1].iloc[r_tr], feat04[cols_s1].iloc[r_te]
    Xtr_c, Xte_c = feat04[cols_s1].iloc[c_tr], feat04[cols_s1].iloc[c_te]
    ytr_r, yte_r, ytr_rl = y_raw[r_tr], y_raw[r_te], y_log[r_tr]
    ytr_c, yte_c, ytr_cl = y_raw[c_tr], y_raw[c_te], y_log[c_tr]

    r_tr_sub, r_val_sub = train_test_split(np.arange(len(r_tr)), test_size=0.15, random_state=RANDOM_STATE, shuffle=True)
    c_cut = int(len(c_tr) * 0.85)
    c_tr_sub, c_val_sub = np.arange(0, c_cut), np.arange(c_cut, len(c_tr))

    sc_r = StandardScaler()
    Xtr_rs, Xte_rs = sc_r.fit_transform(Xtr_r), sc_r.transform(Xte_r)
    sc_c = StandardScaler()
    Xtr_cs, Xte_cs = sc_c.fit_transform(Xtr_c), sc_c.transform(Xte_c)
    tscv_inner = TimeSeriesSplit(n_splits=5)
    ridge_alphas = np.logspace(-2, 5, 50)

    t7_rows: list[dict[str, Any]] = []

    def add_t7(name: str, feat_desc: str, m_rand: dict[str, float], m_may: dict[str, float]) -> None:
        t7_rows.append({
            "Model": name,
            "Features": feat_desc,
            "Random_R2": m_rand["R2"],
            "Random_RMSE": m_rand["RMSE"],
            "Random_MAE": m_rand["MAE"],
            "May_R2": m_may["R2"],
            "May_RMSE": m_may["RMSE"],
            "May_MAE": m_may["MAE"],
        })

    # Paper 33 unreg GBM (Random + Chrono)
    gbm_p_r = xgb.XGBRegressor(
        n_estimators=1500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0,
        reg_alpha=0.0, reg_lambda=0.0, min_child_weight=1, random_state=RANDOM_STATE, n_jobs=-1,
    ).fit(X_paper_df.iloc[r_tr], ytr_r)
    add_t7(
        "GBM_Unreg_Paper33", "Paper 33",
        compute_metrics(yte_r, gbm_p_r.predict(X_paper_df.iloc[r_te])),
        compute_metrics(yte_c, gbm_unreg_paper.predict(X_paper_df.iloc[c_te])),
    )

    # S1 62 unreg GBM
    gbm_s1_r = xgb.XGBRegressor(
        n_estimators=1500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0,
        reg_alpha=0.0, reg_lambda=0.0, min_child_weight=1, random_state=RANDOM_STATE, n_jobs=-1,
    ).fit(Xtr_r, ytr_r)
    gbm_s1_c = xgb.XGBRegressor(
        n_estimators=1500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0,
        reg_alpha=0.0, reg_lambda=0.0, min_child_weight=1, random_state=RANDOM_STATE, n_jobs=-1,
    ).fit(Xtr_c, ytr_c)
    add_t7(
        "GBM_Unreg_S1_62", "S1 62",
        compute_metrics(yte_r, gbm_s1_r.predict(Xte_r)),
        compute_metrics(yte_c, gbm_s1_c.predict(Xte_c)),
    )

    # P12 XGBoost (Eng 64, no early stop)
    add_t7("P12_XGBoost_NoStop", "Eng 64", p12_rand_m, p12_chr_m)

    # RF unpruned, RF reg raw, RF reg log
    rf_u_r = RandomForestRegressor(n_estimators=300, max_features=0.5, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_r, ytr_r)
    rf_u_c = RandomForestRegressor(n_estimators=300, max_features=0.5, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_c, ytr_c)
    add_t7("RF_Unpruned", "S1 62", compute_metrics(yte_r, rf_u_r.predict(Xte_r)), compute_metrics(yte_c, rf_u_c.predict(Xte_c)))

    add_t7("ExtraTrees_Deep", "S1 62", extra_map["Random_75_25"]["ExtraTrees_Deep"], extra_map["Chronological_75_25"]["ExtraTrees_Deep"])

    rf_rr_r = RandomForestRegressor(n_estimators=300, max_features=0.5, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_r, ytr_r)
    rf_rr_c = RandomForestRegressor(n_estimators=300, max_features=0.5, max_depth=8, min_samples_leaf=25, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_c, ytr_c)
    add_t7("RF_Reg_Raw", "S1 62", compute_metrics(yte_r, rf_rr_r.predict(Xte_r)), compute_metrics(yte_c, rf_rr_c.predict(Xte_c)))

    rf_rl_r = RandomForestRegressor(n_estimators=300, max_features=0.5, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_r, ytr_rl)
    rf_rl_c = RandomForestRegressor(n_estimators=300, max_features=0.5, max_depth=8, min_samples_leaf=25, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_c, ytr_cl)
    add_t7("RF_Reg_Log1p", "S1 62", compute_metrics(yte_r, safe_expm1(rf_rl_r.predict(Xte_r))), compute_metrics(yte_c, safe_expm1(rf_rl_c.predict(Xte_c))))

    add_t7("ExtraTrees_Reg", "S1 62", extra_map["Random_75_25"]["ExtraTrees_Reg"], extra_map["Chronological_75_25"]["ExtraTrees_Reg"])
    add_t7("Hybrid_LassoRF", "S1 62", extra_map["Random_75_25"]["Hybrid_LassoRF"], extra_map["Chronological_75_25"]["Hybrid_LassoRF"])

    # XGBoost & LightGBM reg (raw & log) on S1 62 + Duan smearing on May log models
    xr_r = xgb.XGBRegressor(n_estimators=2500, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, min_child_weight=10, reg_alpha=2.0, reg_lambda=10.0, early_stopping_rounds=60, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
    xr_r.fit(Xtr_r.iloc[r_tr_sub], ytr_r[r_tr_sub], eval_set=[(Xtr_r.iloc[r_val_sub], ytr_r[r_val_sub])], verbose=False)
    xr_c = xgb.XGBRegressor(n_estimators=2500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, min_child_weight=30, reg_alpha=10.0, reg_lambda=50.0, early_stopping_rounds=60, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
    xr_c.fit(Xtr_c.iloc[c_tr_sub], ytr_c[c_tr_sub], eval_set=[(Xtr_c.iloc[c_val_sub], ytr_c[c_val_sub])], verbose=False)
    add_t7("XGBoost_Reg_Raw", "S1 62", compute_metrics(yte_r, np.clip(xr_r.predict(Xte_r), 0.0, None)), compute_metrics(yte_c, np.clip(xr_c.predict(Xte_c), 0.0, None)))

    xl_r = xgb.XGBRegressor(n_estimators=2500, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, min_child_weight=10, reg_alpha=1.0, reg_lambda=5.0, early_stopping_rounds=60, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
    xl_r.fit(Xtr_r.iloc[r_tr_sub], ytr_rl[r_tr_sub], eval_set=[(Xtr_r.iloc[r_val_sub], ytr_rl[r_val_sub])], verbose=False)
    xl_c = xgb.XGBRegressor(n_estimators=2500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, min_child_weight=30, reg_alpha=5.0, reg_lambda=25.0, early_stopping_rounds=60, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
    xl_c.fit(Xtr_c.iloc[c_tr_sub], ytr_cl[c_tr_sub], eval_set=[(Xtr_c.iloc[c_val_sub], ytr_cl[c_val_sub])], verbose=False)
    xl_c_naive = compute_metrics(yte_c, safe_expm1(xl_c.predict(Xte_c)))
    xl_du_pred, xl_sm = duan_predict(ytr_cl, xl_c.predict(Xtr_c), xl_c.predict(Xte_c))
    xl_c_duan = compute_metrics(yte_c, xl_du_pred)
    duan_rows.append({
        "Split": "Chronological_May", "Model": "XGBoost_Reg_Log1p", "Smear_Factor": xl_sm,
        "Naive_RMSE": xl_c_naive["RMSE"], "Naive_MAE": xl_c_naive["MAE"], "Naive_R2": xl_c_naive["R2"],
        "Duan_RMSE": xl_c_duan["RMSE"], "Duan_MAE": xl_c_duan["MAE"], "Duan_R2": xl_c_duan["R2"],
    })
    add_t7("XGBoost_Reg_Log1p", "S1 62", compute_metrics(yte_r, safe_expm1(xl_r.predict(Xte_r))), xl_c_naive)

    lr_r = lgb.LGBMRegressor(n_estimators=2500, num_leaves=45, max_depth=7, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=25, reg_alpha=2.0, reg_lambda=10.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lr_r.fit(Xtr_r.iloc[r_tr_sub], ytr_r[r_tr_sub], eval_set=[(Xtr_r.iloc[r_val_sub], ytr_r[r_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
    lr_c = lgb.LGBMRegressor(n_estimators=2500, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=10.0, reg_lambda=50.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lr_c.fit(Xtr_c.iloc[c_tr_sub], ytr_c[c_tr_sub], eval_set=[(Xtr_c.iloc[c_val_sub], ytr_c[c_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
    add_t7("LightGBM_Reg_Raw", "S1 62", compute_metrics(yte_r, np.clip(lr_r.predict(Xte_r), 0.0, None)), compute_metrics(yte_c, np.clip(lr_c.predict(Xte_c), 0.0, None)))

    ll_r = lgb.LGBMRegressor(n_estimators=2500, num_leaves=45, max_depth=7, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=25, reg_alpha=1.0, reg_lambda=5.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    ll_r.fit(Xtr_r.iloc[r_tr_sub], ytr_rl[r_tr_sub], eval_set=[(Xtr_r.iloc[r_val_sub], ytr_rl[r_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
    ll_c = lgb.LGBMRegressor(n_estimators=2500, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=5.0, reg_lambda=25.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    ll_c.fit(Xtr_c.iloc[c_tr_sub], ytr_cl[c_tr_sub], eval_set=[(Xtr_c.iloc[c_val_sub], ytr_cl[c_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
    ll_c_naive = compute_metrics(yte_c, safe_expm1(ll_c.predict(Xte_c)))
    ll_du_pred, ll_sm = duan_predict(ytr_cl, ll_c.predict(Xtr_c), ll_c.predict(Xte_c))
    ll_c_duan = compute_metrics(yte_c, ll_du_pred)
    duan_rows.append({
        "Split": "Chronological_May", "Model": "LightGBM_Reg_Log1p", "Smear_Factor": ll_sm,
        "Naive_RMSE": ll_c_naive["RMSE"], "Naive_MAE": ll_c_naive["MAE"], "Naive_R2": ll_c_naive["R2"],
        "Duan_RMSE": ll_c_duan["RMSE"], "Duan_MAE": ll_c_duan["MAE"], "Duan_R2": ll_c_duan["R2"],
    })
    add_t7("LightGBM_Reg_Log1p", "S1 62", compute_metrics(yte_r, safe_expm1(ll_r.predict(Xte_r))), ll_c_naive)

    # Linear log models (OLS, RidgeCV TSCV, LassoCV TSCV) on S1 62
    ols_lr = LinearRegression().fit(Xtr_rs, ytr_rl)
    ols_lc = LinearRegression().fit(Xtr_cs, ytr_cl)
    ols_c_naive = compute_metrics(yte_c, safe_expm1(ols_lc.predict(Xte_cs)))
    ols_du_p, ols_sm = duan_predict(ytr_cl, ols_lc.predict(Xtr_cs), ols_lc.predict(Xte_cs))
    ols_c_duan = compute_metrics(yte_c, ols_du_p)
    duan_rows.append({
        "Split": "Chronological_May", "Model": "OLS_Log1p", "Smear_Factor": ols_sm,
        "Naive_RMSE": ols_c_naive["RMSE"], "Naive_MAE": ols_c_naive["MAE"], "Naive_R2": ols_c_naive["R2"],
        "Duan_RMSE": ols_c_duan["RMSE"], "Duan_MAE": ols_c_duan["MAE"], "Duan_R2": ols_c_duan["R2"],
    })
    add_t7("OLS_Log1p", "S1 62", compute_metrics(yte_r, safe_expm1(ols_lr.predict(Xte_rs))), ols_c_naive)

    rdg_lr = RidgeCV(alphas=ridge_alphas, cv=5).fit(Xtr_rs, ytr_rl)
    rdg_lc = RidgeCV(alphas=ridge_alphas, cv=tscv_inner).fit(Xtr_cs, ytr_cl)
    rdg_c_naive = compute_metrics(yte_c, safe_expm1(rdg_lc.predict(Xte_cs)))
    rdg_du_p, rdg_sm = duan_predict(ytr_cl, rdg_lc.predict(Xtr_cs), rdg_lc.predict(Xte_cs))
    rdg_c_duan = compute_metrics(yte_c, rdg_du_p)
    duan_rows.append({
        "Split": "Chronological_May", "Model": "RidgeCV_Log1p", "Smear_Factor": rdg_sm,
        "Naive_RMSE": rdg_c_naive["RMSE"], "Naive_MAE": rdg_c_naive["MAE"], "Naive_R2": rdg_c_naive["R2"],
        "Duan_RMSE": rdg_c_duan["RMSE"], "Duan_MAE": rdg_c_duan["MAE"], "Duan_R2": rdg_c_duan["R2"],
    })
    add_t7("RidgeCV_Log1p", "S1 62", compute_metrics(yte_r, safe_expm1(rdg_lr.predict(Xte_rs))), rdg_c_naive)

    las_lr = LassoCV(alphas=np.logspace(-4, 1, 35), cv=5, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_rs, ytr_rl)
    las_lc = LassoCV(alphas=np.logspace(-4, 1, 35), cv=tscv_inner, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_cs, ytr_cl)
    las_c_naive = compute_metrics(yte_c, safe_expm1(las_lc.predict(Xte_cs)))
    las_du_p, las_sm = duan_predict(ytr_cl, las_lc.predict(Xtr_cs), las_lc.predict(Xte_cs))
    las_c_duan = compute_metrics(yte_c, las_du_p)
    duan_rows.append({
        "Split": "Chronological_May", "Model": "LassoCV_Log1p", "Smear_Factor": las_sm,
        "Naive_RMSE": las_c_naive["RMSE"], "Naive_MAE": las_c_naive["MAE"], "Naive_R2": las_c_naive["R2"],
        "Duan_RMSE": las_c_duan["RMSE"], "Duan_MAE": las_c_duan["MAE"], "Duan_R2": las_c_duan["R2"],
    })
    add_t7("LassoCV_Log1p", "S1 62", compute_metrics(yte_r, safe_expm1(las_lr.predict(Xte_rs))), las_c_naive)

    pd.DataFrame(duan_rows).to_csv(TABLES_DIR / "duan_smearing_summary.csv", index=False)
    t7_df = pd.DataFrame(t7_rows).sort_values("May_R2", ascending=True).reset_index(drop=True)
    t7_df.to_csv(TABLES_DIR / "table7_equal_parity_may.csv", index=False)
    print(t7_df[["Model", "Random_R2", "May_R2", "May_RMSE", "May_MAE"]].to_string(index=False))

    # =========================================================================
    # 5. 4-FOLD EXPANDING-WINDOW TEMPORAL CROSS-VALIDATION (S1=62)
    # =========================================================================
    print("\n=== 5. 4-FOLD EXPANDING-WINDOW TEMPORAL CV ===")
    tscv_outer = TimeSeriesSplit(n_splits=4)
    X_all = feat04[cols_s1]
    tcv_models = [
        "OLS_Log1p", "RidgeCV_Log1p", "LassoCV_Log1p", "RidgeCV_Raw", "LassoCV_Raw",
        "RF_Reg_Raw", "RF_Reg_Log1p", "XGB_Reg_Raw", "XGB_Reg_Log1p",
        "LGBM_Reg_Raw", "LGBM_Reg_Log1p", "GBM_Unreg_Raw", "ExtraTrees_Deep_Raw",
    ]
    tcv_scores: dict[str, list[dict[str, float]]] = {m: [] for m in tcv_models}
    fold_meta: list[dict[str, Any]] = []

    for fold_i, (tr_f, te_f) in enumerate(tscv_outer.split(X_all), start=1):
        fold_meta.append({
            "fold": fold_i,
            "n_train": int(len(tr_f)),
            "n_test": int(len(te_f)),
            "train_range": f"{str(df['date'].iloc[tr_f[0]])[:10]} to {str(df['date'].iloc[tr_f[-1]])[:10]}",
            "test_range": f"{str(df['date'].iloc[te_f[0]])[:10]} to {str(df['date'].iloc[te_f[-1]])[:10]}",
            "test_T_out_mean": round(float(df["T_out"].iloc[te_f].mean()), 2),
        })
        Xtr_f, Xte_f = X_all.iloc[tr_f], X_all.iloc[te_f]
        ytr_f, yte_f = y_raw[tr_f], y_raw[te_f]
        ytr_fl = y_log[tr_f]

        cut_f = int(len(tr_f) * 0.85)
        tr_sub_f, val_sub_f = np.arange(0, cut_f), np.arange(cut_f, len(tr_f))
        sc_f = StandardScaler()
        Xtr_fs, Xte_fs = sc_f.fit_transform(Xtr_f), sc_f.transform(Xte_f)
        inner_ts = TimeSeriesSplit(n_splits=4)

        tcv_scores["OLS_Log1p"].append(compute_metrics(yte_f, safe_expm1(LinearRegression().fit(Xtr_fs, ytr_fl).predict(Xte_fs))))
        tcv_scores["RidgeCV_Log1p"].append(compute_metrics(yte_f, safe_expm1(RidgeCV(alphas=ridge_alphas, cv=inner_ts).fit(Xtr_fs, ytr_fl).predict(Xte_fs))))
        tcv_scores["RidgeCV_Raw"].append(compute_metrics(yte_f, np.clip(RidgeCV(alphas=ridge_alphas, cv=inner_ts).fit(Xtr_fs, ytr_f).predict(Xte_fs), 0.0, None)))
        tcv_scores["LassoCV_Log1p"].append(compute_metrics(yte_f, safe_expm1(LassoCV(alphas=np.logspace(-4, 1, 35), cv=inner_ts, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_fs, ytr_fl).predict(Xte_fs))))
        tcv_scores["LassoCV_Raw"].append(compute_metrics(yte_f, np.clip(LassoCV(alphas=np.logspace(-2, 2, 35), cv=inner_ts, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_fs, ytr_f).predict(Xte_fs), 0.0, None)))

        tcv_scores["RF_Reg_Raw"].append(compute_metrics(yte_f, RandomForestRegressor(n_estimators=200, max_features=0.5, max_depth=8, min_samples_leaf=25, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_f, ytr_f).predict(Xte_f)))
        tcv_scores["RF_Reg_Log1p"].append(compute_metrics(yte_f, safe_expm1(RandomForestRegressor(n_estimators=200, max_features=0.5, max_depth=8, min_samples_leaf=25, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_f, ytr_fl).predict(Xte_f))))

        m_xr = xgb.XGBRegressor(n_estimators=2000, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, min_child_weight=30, reg_alpha=10.0, reg_lambda=50.0, early_stopping_rounds=60, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
        m_xr.fit(Xtr_f.iloc[tr_sub_f], ytr_f[tr_sub_f], eval_set=[(Xtr_f.iloc[val_sub_f], ytr_f[val_sub_f])], verbose=False)
        tcv_scores["XGB_Reg_Raw"].append(compute_metrics(yte_f, np.clip(m_xr.predict(Xte_f), 0.0, None)))

        m_xl = xgb.XGBRegressor(n_estimators=2000, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, min_child_weight=30, reg_alpha=5.0, reg_lambda=25.0, early_stopping_rounds=60, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
        m_xl.fit(Xtr_f.iloc[tr_sub_f], ytr_fl[tr_sub_f], eval_set=[(Xtr_f.iloc[val_sub_f], ytr_fl[val_sub_f])], verbose=False)
        tcv_scores["XGB_Reg_Log1p"].append(compute_metrics(yte_f, safe_expm1(m_xl.predict(Xte_f))))

        m_lr = lgb.LGBMRegressor(n_estimators=2000, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=10.0, reg_lambda=50.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        m_lr.fit(Xtr_f.iloc[tr_sub_f], ytr_f[tr_sub_f], eval_set=[(Xtr_f.iloc[val_sub_f], ytr_f[val_sub_f])], callbacks=[lgb.early_stopping(60, verbose=False)])
        tcv_scores["LGBM_Reg_Raw"].append(compute_metrics(yte_f, np.clip(m_lr.predict(Xte_f), 0.0, None)))

        m_ll = lgb.LGBMRegressor(n_estimators=2000, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=5.0, reg_lambda=25.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        m_ll.fit(Xtr_f.iloc[tr_sub_f], ytr_fl[tr_sub_f], eval_set=[(Xtr_f.iloc[val_sub_f], ytr_fl[val_sub_f])], callbacks=[lgb.early_stopping(60, verbose=False)])
        tcv_scores["LGBM_Reg_Log1p"].append(compute_metrics(yte_f, safe_expm1(m_ll.predict(Xte_f))))

        m_gu = xgb.XGBRegressor(n_estimators=1500, max_depth=5, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=0.0, min_child_weight=1, random_state=RANDOM_STATE, n_jobs=-1).fit(Xtr_f, ytr_f)
        tcv_scores["GBM_Unreg_Raw"].append(compute_metrics(yte_f, m_gu.predict(Xte_f)))

        m_eu = ExtraTreesRegressor(n_estimators=150, max_depth=None, max_features=0.75, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_f, ytr_f)
        tcv_scores["ExtraTrees_Deep_Raw"].append(compute_metrics(yte_f, m_eu.predict(Xte_f)))

    tcv_rows = []
    for m in tcv_models:
        r2s = [d["R2"] for d in tcv_scores[m]]
        rmses = [d["RMSE"] for d in tcv_scores[m]]
        maes = [d["MAE"] for d in tcv_scores[m]]
        row = {
            "Model": m,
            "TCV_R2_Mean": round(float(np.mean(r2s)), 4),
            "TCV_R2_SD": round(float(np.std(r2s, ddof=1)), 4),
            "TCV_RMSE_Mean": round(float(np.mean(rmses)), 2),
            "TCV_RMSE_SD": round(float(np.std(rmses, ddof=1)), 2),
            "TCV_MAE_Mean": round(float(np.mean(maes)), 2),
            "TCV_MAE_SD": round(float(np.std(maes, ddof=1)), 2),
            "Fold1_R2": r2s[0], "Fold2_R2": r2s[1], "Fold3_R2": r2s[2], "Fold4_R2": r2s[3],
        }
        tcv_rows.append(row)
        print(f"  {m:<20} | R2={row['TCV_R2_Mean']:+.4f} +/- {row['TCV_R2_SD']:.4f} | RMSE={row['TCV_RMSE_Mean']:.2f} +/- {row['TCV_RMSE_SD']:.2f}")
    pd.DataFrame(tcv_rows).to_csv(TABLES_DIR / "table7_temporal_cv_4fold.csv", index=False)

    # =========================================================================
    # 6. CHRONOLOGICAL RQ3 MODALITY ABLATION (TABLE 8)
    # =========================================================================
    print("\n=== 6. CHRONOLOGICAL RQ3 MODALITY ABLATION (S1-S4) ===")
    rq3_rows = []
    for sname, fkey in [
        ("S1_Full", "eng_full_clean"),
        ("S2_NoLights", "eng_no_lights"),
        ("S3_IndoorOnly", "eng_wsn_only"),
        ("S4_WeatherOnly", "eng_weather_only"),
    ]:
        scols = fg04[fkey]
        Xtr_s, Xte_s = feat04[scols].iloc[c_tr], feat04[scols].iloc[c_te]
        sc_a = StandardScaler()
        Xtr_ss, Xte_ss = sc_a.fit_transform(Xtr_s), sc_a.transform(Xte_s)

        m_lgb = lgb.LGBMRegressor(n_estimators=2500, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=5.0, reg_lambda=25.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        m_lgb.fit(Xtr_s.iloc[c_tr_sub], ytr_cl[c_tr_sub], eval_set=[(Xtr_s.iloc[c_val_sub], ytr_cl[c_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
        lgb_m = compute_metrics(yte_c, safe_expm1(m_lgb.predict(Xte_s)))

        m_xgb = xgb.XGBRegressor(n_estimators=2500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, min_child_weight=30, reg_alpha=5.0, reg_lambda=25.0, early_stopping_rounds=60, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
        m_xgb.fit(Xtr_s.iloc[c_tr_sub], ytr_cl[c_tr_sub], eval_set=[(Xtr_s.iloc[c_val_sub], ytr_cl[c_val_sub])], verbose=False)
        xgb_m = compute_metrics(yte_c, safe_expm1(m_xgb.predict(Xte_s)))

        m_las = LassoCV(alphas=np.logspace(-4, 1, 35), cv=tscv_inner, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_ss, ytr_cl)
        las_m = compute_metrics(yte_c, safe_expm1(m_las.predict(Xte_ss)))

        m_rdg = RidgeCV(alphas=ridge_alphas, cv=tscv_inner).fit(Xtr_ss, ytr_cl)
        rdg_m = compute_metrics(yte_c, safe_expm1(m_rdg.predict(Xte_ss)))

        rq3_rows.append({
            "Subset": sname, "Features": len(scols),
            "LGBM_Log1p_R2": lgb_m["R2"], "LGBM_Log1p_RMSE": lgb_m["RMSE"], "LGBM_Log1p_MAE": lgb_m["MAE"],
            "XGB_Log1p_R2": xgb_m["R2"], "XGB_Log1p_RMSE": xgb_m["RMSE"],
            "LassoCV_Log1p_R2": las_m["R2"], "LassoCV_Log1p_RMSE": las_m["RMSE"], "LassoCV_Log1p_MAE": las_m["MAE"],
            "RidgeCV_Log1p_R2": rdg_m["R2"], "RidgeCV_Log1p_RMSE": rdg_m["RMSE"],
        })
        print(f"  {sname:<15} ({len(scols):2d}) | LGBM={lgb_m['R2']:+.4f} | Lasso={las_m['R2']:+.4f} | Ridge={rdg_m['R2']:+.4f}")
    pd.DataFrame(rq3_rows).to_csv(TABLES_DIR / "table8_chrono_rq3_ablation.csv", index=False)

    # =========================================================================
    # 7. TRAIN-ONLY SHAP & CHRONOLOGICAL RQ4 SENSOR PRUNING (TABLES 10 & 11)
    # =========================================================================
    print("\n=== 7. TRAIN-ONLY SHAP & CHRONOLOGICAL RQ4 SENSOR PRUNING ===")
    wsn_cols = [f"T{i}" for i in range(1, 10)] + [f"RH_{i}" for i in range(1, 10)]
    weather_cols = fg04["weather_raw"]
    time_cols = fg04["eng_time"]
    base_env_cols = wsn_cols + weather_cols + time_cols  # Exact 42 base features

    # 7a. Random train-only TreeSHAP verification
    xgb_env_r = xgb.XGBRegressor(n_estimators=1800, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=10, reg_alpha=2.0, reg_lambda=10.0, early_stopping_rounds=50, eval_metric="rmse", random_state=RANDOM_STATE, n_jobs=-1)
    xgb_env_r.fit(feat04[base_env_cols].iloc[r_tr].iloc[r_tr_sub], ytr_r[r_tr_sub], eval_set=[(feat04[base_env_cols].iloc[r_tr].iloc[r_val_sub], ytr_r[r_val_sub])], verbose=False)
    contribs_r = xgb_env_r.get_booster().predict(xgb.DMatrix(feat04[base_env_cols].iloc[r_tr]), pred_contribs=True)[:, :-1]
    sh_tr_r = pd.Series(np.mean(np.abs(contribs_r), axis=0), index=base_env_cols)

    # 7b. Chronological train-only LightGBM TreeSHAP & LassoCV LinearSHAP
    Xtr_env_c = feat04[base_env_cols].iloc[c_tr]
    lgb_env_c = lgb.LGBMRegressor(n_estimators=2500, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=5.0, reg_lambda=25.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgb_env_c.fit(Xtr_env_c.iloc[c_tr_sub], ytr_cl[c_tr_sub], eval_set=[(Xtr_env_c.iloc[c_val_sub], ytr_cl[c_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
    sh_c_lgb = pd.Series(np.mean(np.abs(lgb_env_c.predict(Xtr_env_c, pred_contrib=True)[:, :-1]), axis=0), index=base_env_cols)

    sc_ec = StandardScaler()
    Xtr_ec_s = sc_ec.fit_transform(Xtr_env_c)
    las_env_c = LassoCV(alphas=np.logspace(-4, 1, 35), cv=tscv_inner, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_ec_s, ytr_cl)
    sh_c_las = pd.Series(np.mean(np.abs(shap.LinearExplainer(las_env_c, Xtr_ec_s).shap_values(Xtr_ec_s)), axis=0), index=base_env_cols)

    shap_rows = []
    for zid in range(1, 10):
        shap_rows.append({
            "Zone_ID": zid,
            "Node": f"T{zid}",
            "Room": mod04.SENSOR_ZONES[zid]["label"],
            "Rand_TrainOnly_TreeSHAP": float(sh_tr_r[f"T{zid}"] + sh_tr_r[f"RH_{zid}"]),
            "Chrono_TrainOnly_LGBM_SHAP": float(sh_c_lgb[f"T{zid}"] + sh_c_lgb[f"RH_{zid}"]),
            "Chrono_TrainOnly_Lasso_SHAP": float(sh_c_las[f"T{zid}"] + sh_c_las[f"RH_{zid}"]),
        })
    shap_df = pd.DataFrame(shap_rows)
    for col, scol in [
        ("Rand_TrainOnly_TreeSHAP", "Rand_TrainOnly_TreeSHAP_pct"),
        ("Chrono_TrainOnly_LGBM_SHAP", "Chrono_LGBM_Share_pct"),
        ("Chrono_TrainOnly_Lasso_SHAP", "Chrono_Lasso_Share_pct"),
    ]:
        shap_df[scol] = (100.0 * shap_df[col] / shap_df[col].sum()).round(2)
    shap_df = shap_df.sort_values("Rand_TrainOnly_TreeSHAP", ascending=False).reset_index(drop=True)
    shap_df.to_csv(TABLES_DIR / "table11_shap_room_rankings.csv", index=False)

    ord_c_lgb = shap_df.sort_values("Chrono_TrainOnly_LGBM_SHAP", ascending=False)["Zone_ID"].tolist()
    ord_c_las = shap_df.sort_values("Chrono_TrainOnly_Lasso_SHAP", ascending=False)["Zone_ID"].tolist()

    def build_zone_df(zids: list[int], include_weather: bool) -> pd.DataFrame:
        sel_t = [f"T{z}" for z in zids]
        sel_rh = [f"RH_{z}" for z in zids]
        cols = sel_t + sel_rh + time_cols + (weather_cols if include_weather else [])
        sub = feat04[cols].copy()
        if len(zids) >= 2:
            sub["sel_T_mean"] = feat04[sel_t].mean(axis=1)
            sub["sel_T_std"] = feat04[sel_t].std(axis=1)
            sub["sel_RH_mean"] = feat04[sel_rh].mean(axis=1)
            sub["sel_T_range"] = feat04[sel_t].max(axis=1) - feat04[sel_t].min(axis=1)
            sub["sel_RH_range"] = feat04[sel_rh].max(axis=1) - feat04[sel_rh].min(axis=1)
        if include_weather and len(zids) >= 1:
            sub["sel_T_vs_Tout"] = feat04[sel_t[0]] - feat04["T_out"]
            sub["sel_RH_vs_RHout"] = feat04[sel_rh[0]] - feat04["RH_out"]
        return sub

    def eval_chrono_subset(zids: list[int], include_weather: bool) -> dict[str, dict[str, float]]:
        Xsub = build_zone_df(zids, include_weather)
        Xtr_k, Xte_k = Xsub.iloc[c_tr], Xsub.iloc[c_te]
        ml = lgb.LGBMRegressor(n_estimators=2500, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=5.0, reg_lambda=25.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        ml.fit(Xtr_k.iloc[c_tr_sub], ytr_cl[c_tr_sub], eval_set=[(Xtr_k.iloc[c_val_sub], ytr_cl[c_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
        sck = StandardScaler()
        Xtr_ks, Xte_ks = sck.fit_transform(Xtr_k), sck.transform(Xte_k)
        mla = LassoCV(alphas=np.logspace(-4, 1, 35), cv=tscv_inner, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(Xtr_ks, ytr_cl)
        return {
            "LightGBM_Log1p": compute_metrics(yte_c, safe_expm1(ml.predict(Xte_k))),
            "LassoCV_Log1p": compute_metrics(yte_c, safe_expm1(mla.predict(Xte_ks))),
        }

    sweep_rows = []
    for k in range(0, 10):
        zk_lgb = ord_c_lgb[:k]
        zk_las = ord_c_las[:k]
        rw_lgb = eval_chrono_subset(zk_lgb, True)["LightGBM_Log1p"]
        ri_lgb = eval_chrono_subset(zk_lgb, False)["LightGBM_Log1p"]
        rw_las = eval_chrono_subset(zk_las, True)["LassoCV_Log1p"]
        ri_las = eval_chrono_subset(zk_las, False)["LassoCV_Log1p"]
        sweep_rows.append({
            "k": k,
            "LGBM_Zones": "+".join(f"T{z}" for z in zk_lgb) or "None",
            "LGBM_Weather_R2": rw_lgb["R2"], "LGBM_Weather_RMSE": rw_lgb["RMSE"],
            "LGBM_Indoor_R2": ri_lgb["R2"], "LGBM_Indoor_RMSE": ri_lgb["RMSE"],
            "Lasso_Zones": "+".join(f"T{z}" for z in zk_las) or "None",
            "Lasso_Weather_R2": rw_las["R2"], "Lasso_Weather_RMSE": rw_las["RMSE"],
            "Lasso_Indoor_R2": ri_las["R2"], "Lasso_Indoor_RMSE": ri_las["RMSE"],
        })
        print(f"  Chrono k={k} | LGBM(I)={ri_lgb['R2']:+.4f} LGBM(W)={rw_lgb['R2']:+.4f} "
              f"| Lasso(I)={ri_las['R2']:+.4f} Lasso(W)={rw_las['R2']:+.4f}")
    pd.DataFrame(sweep_rows).to_csv(TABLES_DIR / "table10_chrono_rq4_sweep.csv", index=False)

    kit_rows = []
    for kname, zids in [
        ("k0_None", []),
        ("T3_T2_T8", [3, 2, 8]),
        ("T3_T2_T9", [3, 2, 9]),
        ("T3_T9_T8", [3, 9, 8]),
        ("All9", list(range(1, 10))),
    ]:
        rw = eval_chrono_subset(zids, True)
        ri = eval_chrono_subset(zids, False)
        kit_rows.append({
            "Kit": kname,
            "Zones": "+".join(f"T{z}" for z in zids) or "None",
            "HW_Saved_pct": round(100.0 * (9 - len(zids)) / 9.0, 1),
            "Weather_LGBM_R2": rw["LightGBM_Log1p"]["R2"],
            "Weather_LGBM_RMSE": rw["LightGBM_Log1p"]["RMSE"],
            "Weather_Lasso_R2": rw["LassoCV_Log1p"]["R2"],
            "Indoor_LGBM_R2": ri["LightGBM_Log1p"]["R2"],
            "Indoor_Lasso_R2": ri["LassoCV_Log1p"]["R2"],
            "Indoor_Lasso_RMSE": ri["LassoCV_Log1p"]["RMSE"],
        })
    pd.DataFrame(kit_rows).to_csv(TABLES_DIR / "table10_chrono_rq4_kits.csv", index=False)

    # =========================================================================
    # 8. EXPLORATORY DIAGNOSTIC: 36 NON-INTRUSIVE AMBIENT DERIVATIVES (dT/dt, dRH/dt)
    # =========================================================================
    print("\n=== 8. EXPLORATORY AMBIENT TEMPORAL DERIVATIVES (MAY) ===")
    feat_dt = feat04[cols_s1].copy()
    for i in range(1, 10):
        feat_dt[f"dT{i}_10m"] = df[f"T{i}"].diff(1).fillna(0.0)
        feat_dt[f"dRH{i}_10m"] = df[f"RH_{i}"].diff(1).fillna(0.0)
        feat_dt[f"dT{i}_30m"] = df[f"T{i}"].diff(3).fillna(0.0)
        feat_dt[f"dRH{i}_30m"] = df[f"RH_{i}"].diff(3).fillna(0.0)
    Xtr_d, Xte_d = feat_dt.iloc[c_tr], feat_dt.iloc[c_te]

    lgb_d = lgb.LGBMRegressor(n_estimators=2500, num_leaves=15, max_depth=4, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, min_child_samples=60, reg_alpha=5.0, reg_lambda=25.0, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    lgb_d.fit(Xtr_d.iloc[c_tr_sub], ytr_cl[c_tr_sub], eval_set=[(Xtr_d.iloc[c_val_sub], ytr_cl[c_val_sub])], callbacks=[lgb.early_stopping(60, verbose=False)])
    lgb_dm = compute_metrics(yte_c, safe_expm1(lgb_d.predict(Xte_d)))

    sc_d = StandardScaler()
    las_d = LassoCV(alphas=np.logspace(-4, 1, 35), cv=tscv_inner, max_iter=10000, n_jobs=-1, random_state=RANDOM_STATE).fit(sc_d.fit_transform(Xtr_d), ytr_cl)
    las_dm = compute_metrics(yte_c, safe_expm1(las_d.predict(sc_d.transform(Xte_d))))

    deriv_rows = [
        {"Model": "LightGBM_Log1p_WithDerivatives", "Features": feat_dt.shape[1], **lgb_dm},
        {"Model": "LassoCV_Log1p_WithDerivatives", "Features": feat_dt.shape[1], **las_dm},
    ]
    pd.DataFrame(deriv_rows).to_csv(TABLES_DIR / "exploratory_ambient_derivatives_may.csv", index=False)
    print(f"  LGBM + derivatives: R2={lgb_dm['R2']:+.4f} RMSE={lgb_dm['RMSE']:.2f} MAE={lgb_dm['MAE']:.2f}")
    print(f"  Lasso + derivatives: R2={las_dm['R2']:+.4f} RMSE={las_dm['RMSE']:.2f} MAE={las_dm['MAE']:.2f}")

    summary.update({
        "folds_4fold_tcv": fold_meta,
        "duan_smearing": duan_rows,
        "extra_and_hybrid": extra_map,
        "table7_equal_parity_may": t7_rows,
        "table7_temporal_cv_4fold": tcv_rows,
        "table8_chrono_rq3_ablation": rq3_rows,
        "table10_chrono_rq4_kits": kit_rows,
        "exploratory_ambient_derivatives_may": deriv_rows,
        "runtime_sec": round(time.perf_counter() - t0_all, 1),
    })
    (SUMMARIES_DIR / "chronological_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] Script 06 completed in {time.perf_counter() - t0_all:.1f}s.")


if __name__ == "__main__":
    main()
