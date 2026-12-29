"""Script 07: Build Publication-Ready Figures (Figures 2-8) for paper/main.tex.

Regenerates all seven data-driven figures at 300 DPI directly from data/ and
outputs/ without external scratch or HTML dependencies:
  - paper/figures/fig02_diurnal_profile.png
  - paper/figures/fig03_target_distribution.png
  - paper/figures/fig04_vif_multicollinearity.png
  - paper/figures/fig05_p12_learning_curves.png
  - paper/figures/fig06_chrono_leakage.png
  - paper/figures/fig07_sensor_pareto.png
  - paper/figures/fig08_floorplans_and_shap.png
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Patch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
SUMMARIES_DIR = PROJECT_ROOT / "outputs" / "summaries"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
ASSETS_DIR = FIG_DIR / "assets"

NAVY = "#1F4E79"
ORANGE = "#C4581B"
CRIMSON = "#9E2A1B"
SAND = "#C9A276"
MUTED = "#5A6472"
GRID = "#DCE3EA"
DARK = "#1A202C"


def fmt3(val: float, signed: bool = False) -> str:
    """Format 3-decimal figure labels with standard half-up rounding."""
    d = Decimal(str(val)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    s = f"{d:.3f}"
    return f"+{s}" if (signed and d > 0) else s


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean print-ready IEEE axis styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis == "y":
        ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
        ax.xaxis.grid(False)
    elif grid_axis == "x":
        ax.xaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
        ax.yaxis.grid(False)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, filename: str, pad: float = 0.08) -> None:
    """Save 300-DPI PNG figure to paper/figures/."""
    out_path = FIG_DIR / filename
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print(f"[INFO] Saved {out_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    """Generate Figures 2 through 8 from verified CSV and JSON outputs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Cambria", "DejaVu Serif"],
        "font.size": 10.2,
        "axes.edgecolor": "#B8C4D0",
        "axes.linewidth": 0.85,
        "axes.labelcolor": DARK,
        "axes.titlecolor": DARK,
        "xtick.color": MUTED,
        "ytick.color": DARK,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    df = pd.read_csv(DATA_PATH)
    y = df["Appliances"].to_numpy(dtype=float)
    y_log = np.log1p(y)

    dense = json.loads((SUMMARIES_DIR / "dense_learning_curves.json").read_text(encoding="utf-8"))
    vif_df = pd.read_csv(TABLES_DIR / "vif_table.csv")
    lit_df = pd.read_csv(TABLES_DIR / "literature_experiment_results.csv")
    t7_df = pd.read_csv(TABLES_DIR / "table7_equal_parity_may.csv").set_index("Model")
    sw_df = pd.read_csv(TABLES_DIR / "table10_chrono_rq4_sweep.csv")

    # Fig 2: Exact 144-slot diurnal load profile
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    hours_x = np.arange(144) / 6.0
    sm = np.array(dense["slot_mean"])
    sc = np.array(dense["slot_ci95"])
    sd = np.array(dense["slot_med"])
    ax.fill_between(hours_x, np.clip(sm - sc, 0, None), sm + sc, color=ORANGE, alpha=0.16, linewidth=0, label="95% CI", zorder=2)
    ax.axhline(float(y.mean()), color=MUTED, linestyle=":", linewidth=1.2, label="Overall mean (97.7 Wh)", zorder=1)
    ax.plot(hours_x, sd, color=NAVY, linestyle="--", linewidth=1.5, label="10-min median", zorder=3)
    ax.plot(hours_x, sm, color=ORANGE, linewidth=2.0, label="10-min mean", zorder=4)
    px, py_v = dense["peak_slot"] / 6.0, sm[dense["peak_slot"]]
    tx, ty_v = dense["trough_slot"] / 6.0, sm[dense["trough_slot"]]
    ax.scatter([px], [py_v], color=CRIMSON, s=42, zorder=5)
    ax.scatter([tx], [ty_v], color=NAVY, s=42, zorder=5)
    ax.annotate(f"Peak 18:50\n({py_v:.1f} Wh)", xy=(px, py_v), xytext=(px + 1.1, py_v + 4),
                fontsize=8.5, color=CRIMSON, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=CRIMSON, lw=0.8))
    ax.annotate(f"Min 03:20 ({ty_v:.1f} Wh)", xy=(tx, ty_v), xytext=(tx + 0.8, 16),
                fontsize=8.5, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
    ax.set_xlim(-0.4, 24.2)
    ax.set_ylim(0, 255)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 24])
    ax.set_xticklabels(["00:00", "03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "21:00", "24:00"])
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel("Time of Day (144 Exact 10-Minute Intervals)")
    ax.set_ylabel("Appliance Energy (Wh)")
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8.8)
    style_ax(ax, "y")
    save_fig(fig, "fig02_diurnal_profile.png")

    # Fig 3: Discrete 92-value target distribution before vs. after ln(1 + Wh)
    dw_x = np.array([p[0] for p in dense["disc_wh"]])
    dw_c = np.array([p[1] for p in dense["disc_wh"]])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    ax1.bar(dw_x, dw_c, width=8.2, color=SAND, edgecolor="none", zorder=2)
    ax1.axvline(float(np.median(y)), color=NAVY, linestyle="--", linewidth=1.4, label=f"Median ({np.median(y):.0f} Wh)", zorder=3)
    ax1.axvline(float(y.mean()), color=CRIMSON, linestyle="--", linewidth=1.4, label=f"Mean ({y.mean():.1f} Wh)", zorder=3)
    ax1.set_xlim(-35, 1095)
    ax1.set_ylim(0, 4800)
    ax1.set_xticks([0, 250, 500, 750, 1000])
    ax1.set_yticks([0, 1000, 2000, 3000, 4000])
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{int(v/1000)}k"))
    ax1.set_title("Raw Target (Skew 3.39, Q-Q $R^2$ 0.58)", fontsize=10, pad=8)
    ax1.set_xlabel("Appliances (Wh)")
    ax1.set_ylabel("Record Count")
    ax1.legend(loc="upper right", frameon=False, fontsize=8.3)
    style_ax(ax1, "y")

    ax2.bar(np.log1p(dw_x), dw_c, width=0.044, color=ORANGE, edgecolor="none", zorder=2)
    ax2.axvline(float(np.median(y_log)), color=NAVY, linestyle="--", linewidth=1.4, label=f"Median ({np.median(y_log):.2f})", zorder=3)
    ax2.axvline(float(y_log.mean()), color=CRIMSON, linestyle="--", linewidth=1.4, label=f"Mean ({y_log.mean():.2f})", zorder=3)
    ax2.set_xlim(2.25, 7.1)
    ax2.set_ylim(0, 4800)
    ax2.set_xticks([2.5, 3.5, 4.5, 5.5, 6.5])
    ax2.set_yticks([0, 1000, 2000, 3000, 4000])
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{int(v/1000)}k"))
    ax2.set_title("Log1p Target $\\ln(1+\\mathrm{Wh})$ (Skew 1.19, Q-Q $R^2$ 0.90)", fontsize=10, pad=8)
    ax2.set_xlabel("$\\ln(1+\\mathrm{Wh})$")
    ax2.legend(loc="upper right", frameon=False, fontsize=8.3)
    style_ax(ax2, "y")
    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig03_target_distribution.png")

    # Fig 4: Centered VIF > 10 (sized for single-column IEEE layout)
    top_vif = vif_df.dropna(subset=["VIF_Centered"]).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    colors_v = [CRIMSON if v > 40 else (ORANGE if v > 18 else "#1B365D") for v in top_vif["VIF_Centered"]]
    bars = ax.barh(top_vif["Feature"], top_vif["VIF_Centered"], color=colors_v, height=0.68, zorder=3)
    ax.axvline(10.0, color=MUTED, linestyle="--", linewidth=1.15, zorder=4)
    ax.text(13.0, 14.85, "VIF = 10", color=MUTED, fontsize=9.0, va="center", fontweight="bold")
    for b, v in zip(bars, top_vif["VIF_Centered"]):
        ax.text(v + 2.5, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.8, color=DARK)
    ax.set_xlim(0, 174)
    ax.set_ylim(-0.7, 15.6)
    ax.set_xlabel("Centered VIF", fontsize=10)
    ax.tick_params(axis="both", labelsize=9.2)
    style_ax(ax, "x")
    save_fig(fig, "fig04_vif_multicollinearity.png", pad=0.06)

    # Fig 5: Identical P12 XGBoost learning curves (Random vs. Chronological May)
    t_p = np.arange(1, len(dense["p12_tr"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
    ax1.plot(t_p, dense["p12_tr"], color=ORANGE, linewidth=1.8, label=f"Train ({dense['p12_tr'][-1]:.2f} Wh)", zorder=3)
    ax1.plot(t_p, dense["p12_te"], color=NAVY, linewidth=1.8, label=f"Test ({dense['p12_te'][-1]:.2f} Wh)", zorder=4)
    ax1.scatter([1800, 1800], [dense["p12_tr"][-1], dense["p12_te"][-1]], color=[ORANGE, NAVY], s=30, zorder=5)
    ax1.set_xlim(-60, 1850)
    ax1.set_ylim(0, 175)
    ax1.set_xticks([0, 600, 1200, 1800])
    ax1.set_yticks([0, 40, 80, 120, 160])
    ax1.set_title("Random 75/25 Split (P12 XGBoost)", fontsize=10, pad=8)
    ax1.set_xlabel("Boosting Trees")
    ax1.set_ylabel("RMSE (Wh)")
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)
    style_ax(ax1, "y")

    bt = dense["p12_chr_best_tree"]
    bm = dense["p12_chr_min_rmse"]
    ax2.plot(t_p, dense["p12_chr_tr"], color=ORANGE, linewidth=1.8, label=f"Train ({dense['p12_chr_tr'][-1]:.2f} Wh)", zorder=3)
    ax2.plot(t_p, dense["p12_chr_te"], color=NAVY, linewidth=1.8, label=f"Test ({dense['p12_chr_te'][-1]:.2f} Wh)", zorder=4)
    ax2.scatter([1800, 1800], [dense["p12_chr_tr"][-1], dense["p12_chr_te"][-1]], color=[ORANGE, NAVY], s=30, zorder=5)
    ax2.scatter([bt], [bm], color=CRIMSON, s=34, zorder=6)
    ax2.annotate(f"Min {bm:.2f} Wh\n(tree {bt})", xy=(bt, bm), xytext=(280, 72),
                 fontsize=8.2, color=CRIMSON, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9))
    ax2.set_xlim(-60, 1850)
    ax2.set_xticks([0, 600, 1200, 1800])
    ax2.set_title("Chronological Future May Split (P12 XGBoost)", fontsize=10, pad=8)
    ax2.set_xlabel("Boosting Trees")
    ax2.legend(loc="center right", frameon=False, fontsize=8.5)
    style_ax(ax2, "y")
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig05_p12_learning_curves.png")

    # Fig 6: Chronological May shift audit (Unreg GBM + S1=62 Equal-Parity Comparison)
    t_g = np.arange(1, len(dense["chr_tr"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4), gridspec_kw={"width_ratios": [1.05, 1.25]})
    ax1.plot(t_g, dense["chr_tr"], color=ORANGE, linewidth=1.8, label=f"Train Jan-Apr ({dense['chr_tr'][-1]:.2f} Wh)", zorder=3)
    ax1.plot(t_g, dense["chr_te"], color=CRIMSON, linewidth=1.8, label=f"Test May ({dense['chr_te'][-1]:.2f} Wh)", zorder=4)
    ax1.scatter([1500, 1500], [dense["chr_tr"][-1], dense["chr_te"][-1]], color=[ORANGE, CRIMSON], s=28, zorder=5)
    ax1.set_xlim(-50, 1550)
    ax1.set_ylim(0, 268)
    ax1.set_xticks([0, 500, 1000, 1500])
    ax1.set_yticks([0, 50, 100, 150, 200, 250])
    ax1.set_title("(a) Unregularized GBM on May Shift ($R^2 = -6.75$)", fontsize=9.8, pad=8)
    ax1.set_xlabel("Boosting Trees")
    ax1.set_ylabel("RMSE (Wh)")
    ax1.legend(loc="center right", frameon=False, fontsize=8.1)
    style_ax(ax1, "y")

    keys_f = [
        ("ExtraTrees_Deep", "ExtraTrees (deep)"),
        ("XGBoost_Reg_Log1p", "XGBoost (log)"),
        ("LightGBM_Reg_Log1p", "LightGBM (log)"),
        ("LassoCV_Log1p", "LassoCV (log)"),
        ("RidgeCV_Log1p", "RidgeCV (log)"),
        ("RF_Reg_Log1p", "RF reg. (log)"),
    ]
    rand_r2 = [float(t7_df.loc[k, "Random_R2"]) for k, _ in keys_f]
    fut_r2 = [float(t7_df.loc[k, "May_R2"]) for k, _ in keys_f]
    y_pos = np.arange(len(keys_f))
    h_bar = 0.35
    ax2.axvline(0.0, color=DARK, linewidth=0.9, zorder=2)
    ax2.barh(y_pos + h_bar / 2, rand_r2, height=h_bar, color=SAND, zorder=3)
    ax2.barh(y_pos - h_bar / 2, fut_r2, height=h_bar, color=[CRIMSON if v < 0 else NAVY for v in fut_r2], zorder=3)
    for i, (rv, fv) in enumerate(zip(rand_r2, fut_r2)):
        ax2.text(rv + 0.02, i + h_bar / 2, fmt3(rv), va="center", fontsize=7.9, color=MUTED)
        if fv >= 0:
            ax2.text(fv + 0.02, i - h_bar / 2, fmt3(fv, signed=True), va="center", fontsize=8.0, color=NAVY, fontweight="bold")
        else:
            ax2.text(fv - 0.02, i - h_bar / 2, fmt3(fv), va="center", ha="right", fontsize=8.0, color=CRIMSON, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in keys_f], fontsize=8.6)
    ax2.set_xlim(-0.88, 0.78)
    ax2.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    ax2.set_xlabel("Test $R^2$ (Wh Scale, Identical S1 = 62 Features)")
    ax2.set_title("(b) Equal-Parity Comparison: Random vs. Unseen May", fontsize=9.8, pad=8)
    ax2.legend(
        handles=[
            Patch(facecolor=SAND, label="Random 75/25 $R^2$"),
            Patch(facecolor=NAVY, label="Future May $R^2$ ($> 0$)"),
            Patch(facecolor=CRIMSON, label="Future May $R^2$ ($< 0$)"),
        ],
        loc="upper left", frameon=True, facecolor="white", edgecolor="#DCE3EA", fontsize=7.5,
    )
    style_ax(ax2, "x")
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig06_chrono_leakage.png")

    # Fig 7: Dual-panel wireless sensor pruning (Random with k=0 vs. Leak-Free Chronological May)
    exp4 = lit_df[lit_df["Experiment"] == "Exp4_Sensor_Optimization"]
    ks_19 = np.arange(1, 10)
    W_arr = [float(exp4[exp4["Model"] == f"XGBoost_Top{k}_Zones_WithWeather"].iloc[0]["Test_R2"]) for k in ks_19]
    I_arr = [float(exp4[exp4["Model"] == f"XGBoost_Top{k}_Zones_PureWSN"].iloc[0]["Test_R2"]) for k in ks_19]
    k0_w = float(lit_df[(lit_df["Experiment"] == "Exp3_Ablation") & (lit_df["Split"] == "Random_75_25") &
                        (lit_df["Model"] == "XGBoost_Regularized") & (lit_df["Feature_Set"] == "Subset4_Weather_Time_Only")].iloc[0]["Test_R2"])
    ks_09 = np.arange(0, 10)
    W_09 = [k0_w] + W_arr

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.45))
    ax1.axvline(3, color=CRIMSON, linestyle="--", linewidth=1.15, alpha=0.8, zorder=2)
    ax1.axhline(k0_w, color=MUTED, linestyle=":", linewidth=1.0, zorder=1)
    ax1.plot(ks_09, W_09, color=ORANGE, linewidth=1.9, marker="o", markersize=4.8, label=f"Indoor + weather (k=0: {k0_w:.3f}, k=9: {W_arr[-1]:.3f})", zorder=4)
    ax1.plot(ks_19, I_arr, color=NAVY, linewidth=1.7, linestyle="--", marker="s", markersize=4.5, label=f"Indoor ZigBee only (k=9: {I_arr[-1]:.3f})", zorder=3)
    ax1.scatter([3], [W_arr[2]], color=CRIMSON, s=55, zorder=5)
    ax1.scatter([0], [k0_w], color=MUTED, s=46, marker="D", zorder=5)
    ax1.annotate("k=0 weather\n(93.7% base)", xy=(0, k0_w), xytext=(0.15, 0.563),
                 fontsize=7.6, color=MUTED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    ax1.annotate(f"k=3: {W_arr[2]:.3f}\n(97.0% total)", xy=(3, W_arr[2]), xytext=(3.65, 0.485),
                 fontsize=7.9, color=CRIMSON, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85))
    ax1.set_xlim(-0.4, 9.4)
    ax1.set_ylim(0.35, 0.60)
    ax1.set_xticks(ks_09)
    ax1.set_yticks([0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    ax1.set_xlabel("Active Wireless Sensor Zones ($k$, TreeSHAP Order)")
    ax1.set_ylabel("Test $R^2$ (Random 75/25 Split)")
    ax1.set_title("(a) Random Split (Includes $k = 0$ Weather Baseline)", fontsize=9.4, pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DCE3EA", fontsize=7.2)
    style_ax(ax1, "y")

    full_w = W_arr[-1]
    ax1r = ax1.twinx()
    ax1r.set_ylim(0.35 / full_w * 100, 0.60 / full_w * 100)
    pct_ticks = [70, 80, 90, 97, 100]
    ax1r.set_yticks(pct_ticks)
    ax1r.set_yticklabels([f"{p}%" for p in pct_ticks], fontsize=8.0)
    ax1r.set_ylabel("% of Full 9-Sensor Weather $R^2$", color=MUTED, fontsize=8.5)
    for sp in ("top", "left", "bottom"):
        ax1r.spines[sp].set_visible(False)
    ax1r.spines["right"].set_color("#B8C4D0")
    ax1r.tick_params(axis="y", colors=MUTED)
    ax1r.get_yticklabels()[3].set_color(CRIMSON)
    ax1r.get_yticklabels()[3].set_fontweight("bold")

    c_las_i = sw_df["Lasso_Indoor_R2"].to_numpy()
    c_las_w = sw_df["Lasso_Weather_R2"].to_numpy()
    c_lgb_i = sw_df["LGBM_Indoor_R2"].to_numpy()
    c_lgb_w = sw_df["LGBM_Weather_R2"].to_numpy()
    ax2.axvline(3, color=CRIMSON, linestyle="--", linewidth=1.15, alpha=0.8, zorder=2)
    ax2.plot(ks_09, c_las_i, color=NAVY, linewidth=1.9, marker="s", markersize=4.8, label=f"LassoCV log, indoor only (peak k=3: {c_las_i[3]:.3f})", zorder=4)
    ax2.plot(ks_09, c_las_w, color=NAVY, linewidth=1.4, linestyle=":", marker="s", markersize=3.8, alpha=0.75, label=f"LassoCV log + weather (peak k=3: {c_las_w[3]:.3f})", zorder=3)
    ax2.plot(ks_09, c_lgb_i, color=ORANGE, linewidth=1.9, marker="o", markersize=4.8, label=f"LightGBM log, indoor only (peak k=4: {c_lgb_i[4]:.3f})", zorder=4)
    ax2.plot(ks_09, c_lgb_w, color=ORANGE, linewidth=1.4, linestyle=":", marker="o", markersize=3.8, alpha=0.75, label=f"LightGBM log + weather (peak k=4: {c_lgb_w[4]:.3f})", zorder=3)
    ax2.scatter([3], [c_las_i[3]], color=CRIMSON, s=55, zorder=5)
    ax2.annotate(f"k=3 peak\n(+{c_las_i[3]:.3f} vs {c_las_i[9]:.3f} at k=9)", xy=(3, c_las_i[3]), xytext=(3.8, 0.171),
                 fontsize=7.6, color=CRIMSON, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85))
    ax2.set_xlim(-0.4, 9.4)
    ax2.set_ylim(-0.005, 0.208)
    ax2.set_xticks(ks_09)
    ax2.set_yticks([0.00, 0.04, 0.08, 0.12, 0.16, 0.20])
    ax2.set_xlabel("Active Wireless Sensor Zones ($k$, Train-Only SHAP)")
    ax2.set_ylabel("Test $R^2$ (Chronological May Split)")
    ax2.set_title("(b) Leak-Free Chronological May (Pruning Beats $k = 9$)", fontsize=9.4, pad=8)
    ax2.legend(loc="lower center", frameon=True, facecolor="white", edgecolor="#DCE3EA", fontsize=6.9)
    style_ax(ax2, "y")
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig07_sensor_pareto.png")

    # Fig 8: Floor plans with circled top-3 sensors + TreeSHAP vs. LinearSHAP bars
    f1_img = Image.open(ASSETS_DIR / "floor1_ground.jpeg").convert("RGB")
    f2_img = Image.open(ASSETS_DIR / "floor2_upper.jpeg").convert("RGB")
    lit_sum = json.loads((SUMMARIES_DIR / "literature_experiment_summary.json").read_text(encoding="utf-8"))
    z_rank = lit_sum["experiment_4_shap_sensor_placement"]["zone_ranking"]
    short_names = {
        1: "T1 Kitchen", 2: "T2 Living", 3: "T3 Laundry", 4: "T4 Office",
        5: "T5 Bath", 6: "T6 N. Ext", 7: "T7 Ironing", 8: "T8 Teen 2", 9: "T9 Parents",
    }
    rooms_sh = [short_names[int(r["Zone_ID"])] for r in z_rank]
    tree_sh = [float(r["TreeSHAP_Share_pct"]) for r in z_rank]
    lin_sh = [float(r["LinearSHAP_Share_pct"]) for r in z_rank]

    fig = plt.figure(figsize=(7.6, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.18)
    ax_f1 = fig.add_subplot(gs[0, 0])
    ax_f2 = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, :])

    w1, h1 = f1_img.size
    ax_f1.imshow(f1_img)
    for fx, fy in [(0.334, 0.394), (0.70, 0.125)]:
        ax_f1.add_patch(Circle((fx * w1, fy * h1), radius=24, fill=False, edgecolor=ORANGE, linewidth=2.8))
    ax_f1.axis("off")
    ax_f1.set_title("(a) Ground Floor: T3 Laundry (#1), T2 Living (#2)", fontsize=9.2, pad=5)

    w2, h2 = f2_img.size
    ax_f2.imshow(f2_img)
    ax_f2.add_patch(Circle((0.59 * w2, 0.394 * h2), radius=24, fill=False, edgecolor=ORANGE, linewidth=2.8))
    ax_f2.axis("off")
    ax_f2.set_title("(b) Upper Floor: T8 Teen Room 2 (#3)", fontsize=9.2, pad=5)

    x_r = np.arange(len(rooms_sh))
    bw = 0.36
    ax_bar.bar(x_r - bw / 2, tree_sh, width=bw, color=ORANGE, label="TreeSHAP Share (%)", zorder=3)
    ax_bar.bar(x_r + bw / 2, lin_sh, width=bw, color=NAVY, label="LinearSHAP Share (%)", zorder=3)
    ax_bar.set_xticks(x_r)
    ax_bar.set_xticklabels(rooms_sh, fontsize=8.4, rotation=16, ha="right")
    ax_bar.set_ylim(0, 29)
    ax_bar.set_ylabel("Attribution Share (%)")
    ax_bar.set_title("(c) Room-Level Attribution Comparison: TreeSHAP vs. LinearSHAP", fontsize=9.5, pad=6)
    ax_bar.legend(loc="upper right", frameon=False, fontsize=8.4)
    style_ax(ax_bar, "y")
    save_fig(fig, "fig08_floorplans_and_shap.png")
    print("[DONE] All paper figures (fig02-fig08) regenerated cleanly.")


if __name__ == "__main__":
    main()
