"""
Generate Nature Computational Science publication-grade Figures 1-5 (600 DPI PNG + PDF)
directly from canonical GATE 1-4 outputs.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

PROJ = Path(__file__).resolve().parents[1]
GATE12 = PROJ / "results" / "gate1_2"
GATE3A = PROJ / "results" / "gate3a"
GATE3B = PROJ / "results" / "gate3b"
GATE4 = PROJ / "results" / "gate4"

# Unified Okabe-Ito colorblind-safe palette
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_GREEN = "#009E73"
OI_YELLOW = "#F0E442"
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_SLATE = "#334155"
OI_GRAY = "#64748B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="top", ha="left")


def save_fig(fig, stem: str) -> None:
    fig.savefig(GATE4 / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(GATE4 / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def mean_ci95(vals: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return np.nan, 0.0
    m = float(np.mean(arr))
    if n == 1:
        return m, 0.0
    se = float(stats.sem(arr))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return m, t_crit * se


def jitter_x(center: float, n: int, width: float = 0.08, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if n <= 1:
        return np.array([center])
    return center + rng.uniform(-width, width, size=n)


def build_figure_1(qc_df: pd.DataFrame, bench_df: pd.DataFrame, rep12: dict) -> None:
    fig = plt.figure(figsize=(7.08, 3.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.35, 1.15], wspace=0.56)

    # Panel a: Compact PRISMA + 4-stage workflow schematic
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10)
    ax_a.axis("off")
    boxes = [
        (8.0, "PRISMA OOD screen\n33 records -> 5 cohorts", "#F1F5F9", OI_SLATE),
        (5.6, "Stage 1: Cell QC\n225,517 cells retained", "#E0F2FE", OI_BLUE),
        (3.2, "Stage 2: Stratification\nClean 20 | Null 24 | Pt 19", "#ECFDF5", OI_GREEN),
        (0.8, "Stages 3-4: Audit\n63 units: OOD & calib.", "#FFF7ED", OI_VERMILION),
    ]
    for y0, txt, fc, ec in boxes:
        rect = mpatches.FancyBboxPatch(
            (0.25, y0), 9.5, 1.65,
            boxstyle="round,pad=0.14,rounding_size=0.35",
            facecolor=fc, edgecolor=ec, linewidth=0.9,
        )
        ax_a.add_patch(rect)
        ax_a.text(5.0, y0 + 0.825, txt, ha="center", va="center", fontsize=5.8, color="#0F172A")
    for y_top, y_bot in [(8.0, 7.25), (5.6, 4.85), (3.2, 2.45)]:
        ax_a.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top),
                      arrowprops=dict(arrowstyle="-|>", color=OI_SLATE, lw=0.9, shrinkA=0, shrinkB=0))
    ax_a.set_title("Audit workflow", pad=6)
    add_panel_label(ax_a, "a", x=-0.06, y=1.07)

    # Panel b: Horizontal overlay QC bars
    ax_b = fig.add_subplot(gs[0, 1])
    ds_labels_b = {
        "KOLF2.1J_CRISPRi_Chromatin": "KOLF2.1J\n(CRISPRi)",
        "GSE292402": "GSE292402\n(KP4)",
        "GSE165897_HGSOC": "HGSOC\n(Patient)",
        "GSE205506_CRC": "CRC\n(Patient)",
        "Tabula_Sapiens_Healthy": "Tabula\nSapiens",
    }
    qc_p = qc_df.copy().iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(qc_p))
    ax_b.barh(y_pos, qc_p["n_cells_raw"] / 1000.0, height=0.62, color="#CBD5E1", edgecolor=OI_SLATE, linewidth=0.5, label="Raw cells")
    ax_b.barh(y_pos, qc_p["n_cells_final"] / 1000.0, height=0.42, color=OI_BLUE, edgecolor="#0F172A", linewidth=0.5, label="QC + Scrublet passed")
    for i, row in qc_p.iterrows():
        raw_k = row["n_cells_raw"] / 1000.0
        fin_n = int(row["n_cells_final"])
        pct = 100.0 * row["n_cells_final"] / row["n_cells_raw"]
        pct_str = f"{pct:.2f}%" if pct > 99.9 else f"{pct:.1f}%"
        ax_b.text(raw_k + 6.0, i, f"{fin_n:,} ({pct_str})", va="center", ha="left", fontsize=6.0, color="#0F172A")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([ds_labels_b.get(d, d) for d in qc_p["dataset"]], fontsize=6.2)
    ax_b.set_xlim(0, max(qc_p["n_cells_raw"] / 1000.0) * 1.48)
    ax_b.set_xlabel("Cells (thousands)")
    ax_b.set_title("OOD cohort cell retention", pad=6)
    ax_b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, fontsize=5.8)
    add_panel_label(ax_b, "b", x=-0.30, y=1.07)

    # Panel c: Stratification across all 5 cohorts (horizontal stacked bars, zero void)
    ax_c = fig.add_subplot(gs[0, 2])
    gse_clean = int(bench_df[(bench_df["dataset"] == "GSE292402_Drug") & (bench_df["tier"] == "Clean")]["unit_id"].nunique())
    cohorts_c = ["Tabula\nSapiens", "CRC\n(Patient)", "HGSOC\n(Patient)", "GSE292402\n(KP4)", "KOLF2.1J\n(CRISPRi)"]
    clean_v = np.array([0, 0, 0, gse_clean, 16])
    inter_v = np.array([0, 0, 0, 0, 29])
    null_v = np.array([0, 0, 0, 0, 155])
    pt_v = np.array([0, 8, 11, 0, 0])
    hlth_v = np.array([4, 0, 0, 0, 0])  # 4 vital organs

    yc = np.arange(len(cohorts_c))
    h_c = 0.56
    ax_c.barh(yc, clean_v, height=h_c, color=OI_GREEN, edgecolor="#0F172A", linewidth=0.5, label="Clean")
    ax_c.barh(yc, inter_v, left=clean_v, height=h_c, color=OI_ORANGE, edgecolor="#0F172A", linewidth=0.5, label="Intermediate")
    ax_c.barh(yc, null_v, left=clean_v + inter_v, height=h_c, color=OI_VERMILION, edgecolor="#0F172A", linewidth=0.5, label="Weak/Null")
    ax_c.barh(yc, pt_v, left=clean_v + inter_v + null_v, height=h_c, color=OI_BLUE, edgecolor="#0F172A", linewidth=0.5, label="Primary patient")
    ax_c.barh(yc, hlth_v, left=clean_v + inter_v + null_v + pt_v, height=h_c, color=OI_PURPLE, edgecolor="#0F172A", linewidth=0.5, label="Healthy organs")

    ax_c.text(4 + 4, 0, "4 organs (ref)", va="center", ha="left", fontsize=6.1)
    ax_c.text(8 + 4, 1, "8 units", va="center", ha="left", fontsize=6.1)
    ax_c.text(11 + 4, 2, "11 units", va="center", ha="left", fontsize=6.1)
    ax_c.text(gse_clean + 4, 3, f"{gse_clean} (2 T1, 2 T2)", va="center", ha="left", fontsize=6.1)
    ax_c.text(200 + 4, 4, "200 (24/155\nnull sampled)", va="center", ha="left", fontsize=5.9)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(cohorts_c, fontsize=6.5)
    ax_c.set_xlim(0, 325)
    ax_c.set_xlabel("Perturbation units / organs")
    ax_c.set_title("Perturbation stratification", pad=6)
    ax_c.legend(frameon=False, loc="center right", bbox_to_anchor=(1.02, 0.36), fontsize=5.8, handlelength=1.2)
    add_panel_label(ax_c, "c", x=-0.32, y=1.07)

    save_fig(fig, "Figure_1_Study_Workflow_QC")


def build_figure_2(bench_df: pd.DataFrame, t2_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.08, 3.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0], wspace=0.34, hspace=0.38)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])  # Cell lines MSE
    ax_b2 = fig.add_subplot(gs[1, 1])  # Primary patient MSE

    tiers = ["Clean", "Noisy_Null", "Primary_Patient"]
    tier_labels = ["Clean\n(n = 20)", "Weak/Null\n(n = 24)", "Primary patient\n(n = 19)"]

    models_a = [
        ("CellGemma", "CellGemma", OI_VERMILION),
        ("CellGemma_Stage1", "CellGemma Stage-1", OI_ORANGE),
        ("Mean_Global_Prior", "Mean global prior", OI_PURPLE),
        ("Mean_Shift", "Mean shift", OI_BLUE),
        ("Geneformer", "Geneformer", OI_GREEN),
        ("LightGBM", "LightGBM", OI_SKY),
        ("Ridge", "Ridge", OI_SLATE),
        ("Baseline_RegressionToMean", "Regression-to-mean", "#78716C"),
    ]
    n_m = len(models_a)
    offsets = np.linspace(-0.34, 0.34, n_m)

    # Unit weights per tier for summary-only baselines (Table_2)
    tier_weights = {
        "Clean": {"GSE292402_Drug": 4, "KOLF2.1J_CRISPRi": 16},
        "Noisy_Null": {"KOLF2.1J_CRISPRi": 24},
        "Primary_Patient": {"GSE165897_HGSOC": 11, "GSE205506_CRC": 8},
    }

    def weighted_t2(model_key: str, tier_key: str, col: str) -> float:
        sub = t2_df[(t2_df["model"] == model_key) & (t2_df["tier"] == tier_key)]
        w_map = tier_weights[tier_key]
        num, den = 0.0, 0.0
        for _, r in sub.iterrows():
            w = w_map.get(r["dataset"], 1)
            num += w * float(r[col])
            den += w
        return num / den if den > 0 else np.nan

    for idx_m, (m_key, m_lbl, m_col) in enumerate(models_a):
        off = offsets[idx_m]
        for idx_t, t_key in enumerate(tiers):
            xpos = idx_t + off
            sub_u = bench_df[(bench_df["model"] == m_key) & (bench_df["tier"] == t_key)]
            if len(sub_u) > 0:
                vals = sub_u["spearman_r"].dropna().values
                jx = jitter_x(xpos, len(vals), width=0.022, seed=42 + idx_m * 10 + idx_t)
                ax_a.scatter(jx, vals, color=m_col, alpha=0.22, s=7, linewidths=0, zorder=2)
                m_val, ci_val = mean_ci95(vals)
                ax_a.errorbar(xpos, m_val, yerr=ci_val, fmt="o", color=m_col, markersize=3.8,
                              markeredgecolor="#0F172A", markeredgewidth=0.4, elinewidth=1.0, capsize=1.5,
                              label=m_lbl if idx_t == 0 else None, zorder=4)
            else:
                m_val = weighted_t2(m_key, t_key, "spearman_r")
                ax_a.plot(xpos, m_val, marker="D", color=m_col, markersize=4.0,
                          markeredgecolor="#0F172A", markeredgewidth=0.45, linestyle="None",
                          label=m_lbl if idx_t == 0 else None, zorder=5)

    ax_a.axhline(0, color=OI_GRAY, linewidth=0.7, linestyle="--", zorder=1)
    ax_a.set_xticks(np.arange(len(tiers)))
    ax_a.set_xticklabels(tier_labels)
    ax_a.set_ylim(-0.22, 0.48)
    ax_a.set_ylabel("Spearman correlation (r)")
    ax_a.set_title("OOD correlation across quality tiers")
    ax_a.legend(frameon=False, ncol=2, loc="upper left", fontsize=5.8, handletextpad=0.3, columnspacing=0.8)
    add_panel_label(ax_a, "a", x=-0.16, y=1.04)

    # Panel b: Split MSE (top: Cell lines; bottom: Primary patient), excluding Regression-to-mean
    models_b = [m for m in models_a if m[0] != "Baseline_RegressionToMean"]
    offsets_b = np.linspace(-0.32, 0.32, len(models_b))

    for ax_sub, t_subset, t_lbls, ylim_top, ttl in [
        (ax_b1, ["Clean", "Noisy_Null"], ["Clean (n = 20)", "Weak/Null (n = 24)"], 0.0028, "MSE: cell-line cohorts"),
        (ax_b2, ["Primary_Patient"], ["Primary patient (n = 19)"], 0.0145, "MSE: primary patient cohorts"),
    ]:
        for idx_m, (m_key, m_lbl, m_col) in enumerate(models_b):
            off = offsets_b[idx_m]
            for idx_t, t_key in enumerate(t_subset):
                xpos = idx_t + off
                sub_u = bench_df[(bench_df["model"] == m_key) & (bench_df["tier"] == t_key)]
                if len(sub_u) > 0:
                    vals = sub_u["mse"].dropna().values
                    jx = jitter_x(xpos, len(vals), width=0.02, seed=99 + idx_m * 10 + idx_t)
                    ax_sub.scatter(jx, vals, color=m_col, alpha=0.22, s=7, linewidths=0, zorder=2)
                    m_val, ci_val = mean_ci95(vals)
                    ax_sub.errorbar(xpos, m_val, yerr=ci_val, fmt="o", color=m_col, markersize=3.6,
                                    markeredgecolor="#0F172A", markeredgewidth=0.4, elinewidth=1.0, capsize=1.5, zorder=4)
                else:
                    m_val = weighted_t2(m_key, t_key, "mse")
                    ax_sub.plot(xpos, m_val, marker="D", color=m_col, markersize=3.8,
                                markeredgecolor="#0F172A", markeredgewidth=0.45, linestyle="None", zorder=5)
        ax_sub.set_xticks(np.arange(len(t_subset)))
        ax_sub.set_xticklabels(t_lbls)
        ax_sub.set_xlim(-0.55, len(t_subset) - 0.45)
        ax_sub.set_ylim(0, ylim_top)
        ax_sub.set_ylabel("MSE")
        ax_sub.set_title(ttl, fontsize=8.0)

    add_panel_label(ax_b1, "b", x=-0.22, y=1.12)
    save_fig(fig, "Figure_2_OOD_Benchmark_Comparison")


def build_figure_3(u4_df: pd.DataFrame, abl_df: pd.DataFrame, col_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.05))

    # Panel a: KOLF2.1J L2 norm with unit dots + mean +/- 95% CI + -78.4% bracket
    k_clean = u4_df[(u4_df["dataset"] == "KOLF2.1J_CRISPRi") & (u4_df["tier"] == "Clean")]["l2_norm_raw"].values
    k_null_raw = u4_df[(u4_df["dataset"] == "KOLF2.1J_CRISPRi") & (u4_df["tier"] == "Noisy_Null")]["l2_norm_raw"].values
    k_null_cal = u4_df[(u4_df["dataset"] == "KOLF2.1J_CRISPRi") & (u4_df["tier"] == "Noisy_Null")]["l2_norm_cal"].values

    groups_a = [k_clean, k_null_raw, k_null_cal]
    labels_a = ["Clean\n(Uncal., n=16)", "Weak/Null\n(Uncal., n=24)", "Weak/Null\n(Cal., n=24)"]
    cols_a = [OI_BLUE, OI_VERMILION, OI_GREEN]

    for i, (vals, col) in enumerate(zip(groups_a, cols_a)):
        m_v, ci_v = mean_ci95(vals)
        axes[0].bar(i, m_v, width=0.52, color=col, alpha=0.28, edgecolor=col, linewidth=0.8, zorder=1)
        axes[0].scatter(jitter_x(i, len(vals), 0.11, seed=10 + i), vals, color=col, alpha=0.75, s=11, linewidths=0, zorder=3)
        axes[0].errorbar(i, m_v, yerr=ci_v, fmt="none", ecolor="#0F172A", elinewidth=1.1, capsize=2.5, zorder=4)
        axes[0].text(i, m_v + ci_v + 0.08, f"{m_v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    y_br = 2.42
    axes[0].plot([1, 1, 2, 2], [y_br - 0.08, y_br, y_br, y_br - 0.08], color="#0F172A", lw=0.85)
    axes[0].text(1.5, y_br + 0.04, "-78.4%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=OI_GREEN)
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_xticklabels(labels_a, fontsize=6.3)
    axes[0].set_ylim(0, 2.85)
    axes[0].set_ylabel("Predicted L2 norm")
    axes[0].set_title("Spurious null magnitude")
    add_panel_label(axes[0], "a", x=-0.20, y=1.08)

    # Panel b: Prompt ablation across all n=39 active units (both Stage-1 and Stage-2)
    conds = ["Standard", "Masked", "Permuted"]
    cond_cols = [OI_SLATE, OI_ORANGE, OI_PURPLE]
    stages = [("stage1_direction_acc_top100", "Stage-1"), ("direction_acc_top100", "Stage-2")]
    offsets_b = [-0.22, 0.0, 0.22]

    for s_idx, (col_name, s_lbl) in enumerate(stages):
        for c_idx, (cond, c_col) in enumerate(zip(conds, cond_cols)):
            vals = abl_df[abl_df["condition"] == cond][col_name].dropna().values
            xpos = s_idx + offsets_b[c_idx]
            axes[1].scatter(jitter_x(xpos, len(vals), 0.04, seed=30 + s_idx * 10 + c_idx), vals,
                            color=c_col, alpha=0.22, s=8, linewidths=0, zorder=2)
            m_v, ci_v = mean_ci95(vals)
            axes[1].errorbar(xpos, m_v, yerr=ci_v, fmt="o", color=c_col, markersize=4.2,
                             markeredgecolor="#0F172A", markeredgewidth=0.45, elinewidth=1.1, capsize=2.0,
                             label=cond if s_idx == 0 else None, zorder=4)

    axes[1].axhline(50, color=OI_GRAY, linestyle=":", linewidth=0.7)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Stage-1\n(n = 39)", "Stage-2\n(n = 39)"])
    axes[1].set_xlim(-0.5, 1.5)
    axes[1].set_ylim(0, 102)
    axes[1].set_ylabel("Top-100 direction accuracy (%)")
    axes[1].set_title("Prompt ablation (all active units)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=6.0)
    add_panel_label(axes[1], "b", x=-0.20, y=1.08)

    # Panel c: Mode collapse (n=39) separating Cosine vs Jaccard
    g_cos = float(col_df["mean_pairwise_cosine"].iloc[0])
    w_cos = float(col_df["within_dataset_mean_cosine"].iloc[0])
    jac = float(col_df["mean_pairwise_jaccard"].iloc[0])
    ratio = w_cos / g_cos if g_cos > 0 else 0.0

    mc_x = [0, 1, 2.25]
    mc_vals = [g_cos, w_cos, jac]
    mc_cols = [OI_SKY, OI_PURPLE, OI_GRAY]
    mc_lbls = ["Global\ncosine", "Within-dataset\ncosine", "Pairwise\nJaccard"]
    bars_c = axes[2].bar(mc_x, mc_vals, width=0.58, color=mc_cols, edgecolor="#0F172A", linewidth=0.5)
    for x0, v in zip(mc_x, mc_vals):
        axes[2].text(x0, v + 0.003, f"{v:.4f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    axes[2].axvline(1.625, color="#CBD5E1", linestyle="--", linewidth=0.8)
    y_br_c = w_cos + 0.015
    axes[2].plot([0, 0, 1, 1], [y_br_c - 0.004, y_br_c, y_br_c, y_br_c - 0.004], color="#0F172A", lw=0.8)
    axes[2].text(0.5, y_br_c + 0.002, f"{ratio:.2f}x", ha="center", va="bottom", fontsize=6.5, fontweight="bold")

    axes[2].set_xticks(mc_x)
    axes[2].set_xticklabels(mc_lbls, fontsize=6.2)
    axes[2].set_ylim(0, 0.118)
    axes[2].set_ylabel("Similarity index")
    axes[2].set_title("Mode collapse (n = 39)")
    add_panel_label(axes[2], "c", x=-0.20, y=1.08)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "Figure_3_NullHallucination_TextLeakage_ModeCollapse")


def build_figure_4(bench_df: pd.DataFrame, u4_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.05))
    cohorts = ["KOLF2.1J_CRISPRi", "GSE292402_Drug", "GSE165897_HGSOC", "GSE205506_CRC"]
    c_labels = ["KOLF2.1J\n(Clean)", "KP4\n(Clean)", "HGSOC\n(Patient)", "CRC\n(Patient)"]

    # Panel a: Spearman r for CellGemma, Geneformer, Mean shift (mean +/- 95% CI + unit dots)
    models_4a = [("CellGemma", "CellGemma", OI_VERMILION), ("Geneformer", "Geneformer", OI_GREEN), ("Mean_Shift", "Mean shift", OI_BLUE)]
    offs_4a = [-0.22, 0.0, 0.22]
    for idx_m, (m_k, m_l, m_c) in enumerate(models_4a):
        off = offs_4a[idx_m]
        for idx_c, ds_k in enumerate(cohorts):
            vals = bench_df[(bench_df["dataset"] == ds_k) & (bench_df["tier"] != "Noisy_Null") & (bench_df["model"] == m_k)]["spearman_r"].dropna().values
            xpos = idx_c + off
            axes[0].scatter(jitter_x(xpos, len(vals), 0.035, seed=50 + idx_m * 10 + idx_c), vals,
                            color=m_c, alpha=0.25, s=8, linewidths=0, zorder=2)
            m_v, ci_v = mean_ci95(vals)
            axes[0].errorbar(xpos, m_v, yerr=ci_v, fmt="o", color=m_c, markersize=3.8,
                             markeredgecolor="#0F172A", markeredgewidth=0.4, elinewidth=1.0, capsize=1.8,
                             label=m_l if idx_c == 0 else None, zorder=4)

    axes[0].axhline(0, color=OI_GRAY, linewidth=0.7, linestyle="--")
    axes[0].set_xticks(np.arange(len(cohorts)))
    axes[0].set_xticklabels(c_labels, fontsize=6.4)
    axes[0].set_ylim(-0.18, 0.62)
    axes[0].set_ylabel("Spearman correlation (r)")
    axes[0].set_title("Cell-line to patient drop")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6.0)
    add_panel_label(axes[0], "a", x=-0.20, y=1.08)

    # Panel b: Stage-1 conditional sign accuracy vs Stage-2 Top-50 sign inversion (unit dots + mean +/- 95% CI)
    u4_clean = u4_df[u4_df["tier"] != "Noisy_Null"].copy()
    for idx_c, ds_k in enumerate(cohorts):
        sub = u4_clean[u4_clean["dataset"] == ds_k]
        v_acc = sub["conditional_sign_acc_pct"].dropna().values
        v_inv = sub["sign_inversion_pct_raw"].dropna().values
        for off, vals, col, lbl in [
            (-0.18, v_acc, OI_BLUE, "Stage-1 cond. sign acc. (%)"),
            (0.18, v_inv, OI_VERMILION, "Stage-2 Top-50 sign inv. (%)"),
        ]:
            xpos = idx_c + off
            m_v, ci_v = mean_ci95(vals)
            axes[1].bar(xpos, m_v, width=0.33, color=col, alpha=0.28, edgecolor=col, linewidth=0.8,
                        label=lbl if idx_c == 0 else None, zorder=1)
            axes[1].scatter(jitter_x(xpos, len(vals), 0.06, seed=70 + idx_c), vals,
                            color=col, alpha=0.72, s=9, linewidths=0, zorder=3)
            axes[1].errorbar(xpos, m_v, yerr=ci_v, fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.0, zorder=4)

    axes[1].axhline(50, color=OI_GRAY, linewidth=0.7, linestyle=":")
    axes[1].set_xticks(np.arange(len(cohorts)))
    axes[1].set_xticklabels(c_labels, fontsize=6.4)
    axes[1].set_ylim(0, 92)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Sign accuracy & inversion")
    axes[1].legend(frameon=False, loc="upper left", fontsize=5.7)
    add_panel_label(axes[1], "b", x=-0.20, y=1.08)

    # Panel c: Top-50 healthy-organ overlap (raw) with unit dots + mean +/- 95% CI
    for idx_c, ds_k in enumerate(cohorts):
        vals = u4_clean[u4_clean["dataset"] == ds_k]["off_tumor_top50_pct_raw"].dropna().values
        m_v, ci_v = mean_ci95(vals)
        axes[2].bar(idx_c, m_v, width=0.52, color=OI_PURPLE, alpha=0.30, edgecolor=OI_PURPLE, linewidth=0.8, zorder=1)
        axes[2].scatter(jitter_x(idx_c, len(vals), 0.10, seed=90 + idx_c), vals,
                        color=OI_PURPLE, alpha=0.78, s=10, linewidths=0, zorder=3)
        axes[2].errorbar(idx_c, m_v, yerr=ci_v, fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.2, zorder=4)
        axes[2].text(idx_c, m_v + ci_v + 1.8, f"{m_v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    axes[2].set_xticks(np.arange(len(cohorts)))
    axes[2].set_xticklabels(c_labels, fontsize=6.4)
    axes[2].set_ylim(0, 78)
    axes[2].set_ylabel("Top-50 healthy-organ overlap (%)")
    axes[2].set_title("Healthy-organ overlap (raw)")
    add_panel_label(axes[2], "c", x=-0.20, y=1.08)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "Figure_4_Patient_OppositeSign_HealthySafety")


def build_figure_5(t4_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.08, 3.25))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 0.95, 1.15], height_ratios=[1.0, 1.0], wspace=0.45, hspace=0.42)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])  # Patient MSE
    ax_b2 = fig.add_subplot(gs[1, 1])  # Cell line MSE
    ax_c = fig.add_subplot(gs[:, 2])

    order_rows = [
        ("GSE165897_HGSOC", "Primary_Patient", "HGSOC\n(Tumor)"),
        ("GSE205506_CRC", "Primary_Patient", "CRC\n(Tumor)"),
        ("GSE292402_Drug", "Clean", "KP4\n(Clean)"),
        ("KOLF2.1J_CRISPRi", "Clean", "KOLF\n(Clean)"),
        ("KOLF2.1J_CRISPRi", "Noisy_Null", "KOLF\n(Null)"),
    ]
    rows = []
    for ds_k, tr_k, lbl in order_rows:
        m = t4_df[(t4_df["dataset"] == ds_k) & (t4_df["tier"] == tr_k)].iloc[0].to_dict()
        m["lbl"] = lbl
        rows.append(m)
    df5 = pd.DataFrame(rows)
    x5 = np.arange(len(df5))
    w5 = 0.36

    # Panel a: Healthy-organ gene substitution
    ax_a.bar(x5 - w5 / 2, df5["off_tumor_top50_pct_raw"], width=w5, color=OI_VERMILION, edgecolor="#0F172A", linewidth=0.45, label="Uncalibrated")
    ax_a.bar(x5 + w5 / 2, df5["off_tumor_top50_pct_cal"], width=w5, color=OI_GREEN, edgecolor="#0F172A", linewidth=0.45, label="3-Tier calibrated")
    ax_a.text(1 + w5 / 2, float(df5.loc[1, "off_tumor_top50_pct_cal"]) + 2.0, "n=2/8*", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax_a.set_xticks(x5)
    ax_a.set_xticklabels(df5["lbl"], fontsize=5.6)
    ax_a.set_ylim(0, 92)
    ax_a.set_ylabel("Top-50 healthy-organ overlap (%)")
    ax_a.set_title("Healthy-organ gene substitution")
    add_panel_label(ax_a, "a", x=-0.22, y=1.05)

    # Panel b: Split MSE (top: Primary patient; bottom: Cell lines)
    for ax_sub, idxs, ylim_top, ttl in [
        (ax_b1, [0, 1], 0.015, "MSE: primary patient"),
        (ax_b2, [2, 3, 4], 0.0034, "MSE: cell lines"),
    ]:
        sub = df5.iloc[idxs]
        xs = np.arange(len(sub))
        ax_sub.bar(xs - w5 / 2, sub["mse_raw"], width=w5, color=OI_VERMILION, edgecolor="#0F172A", linewidth=0.45)
        ax_sub.bar(xs + w5 / 2, sub["mse_cal"], width=w5, color=OI_GREEN, edgecolor="#0F172A", linewidth=0.45)
        ax_sub.set_xticks(xs)
        ax_sub.set_xticklabels(sub["lbl"], fontsize=5.6)
        ax_sub.set_ylim(0, ylim_top)
        ax_sub.set_ylabel("MSE")
        ax_sub.set_title(ttl, fontsize=7.8)
    add_panel_label(ax_b1, "b", x=-0.28, y=1.14)

    # Panel c: Residual norm shrinkage
    ax_c.bar(x5 - w5 / 2, df5["l2_norm_raw"], width=w5, color=OI_VERMILION, edgecolor="#0F172A", linewidth=0.45)
    ax_c.bar(x5 + w5 / 2, df5["l2_norm_cal"], width=w5, color=OI_GREEN, edgecolor="#0F172A", linewidth=0.45)
    ax_c.plot(1 + w5 / 2, 0.05, marker="v", markersize=4.5, color=OI_GREEN, markeredgecolor="#0F172A", markeredgewidth=0.4)
    ax_c.text(1 + w5 / 2, 0.25, "Abstained (6/8 = 0)", rotation=90, ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=OI_GREEN)
    ax_c.set_xticks(x5)
    ax_c.set_xticklabels(df5["lbl"], fontsize=5.6)
    ax_c.set_ylim(0, 6.6)
    ax_c.set_ylabel("Predicted L2 norm")
    ax_c.set_title("Residual norm shrinkage")
    add_panel_label(ax_c, "c", x=-0.20, y=1.05)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=7.0)
    save_fig(fig, "Figure_5_ThreeTier_Calibration_Effect")


def main() -> None:
    qc_df = pd.read_csv(GATE4 / "Table_1_Dataset_QC_Summary.csv")
    rep12 = json.loads((GATE12 / "gate1_2_report.json").read_text(encoding="utf-8"))
    bench_df = pd.read_csv(GATE3A / "gate3a_benchmark_per_unit.csv")
    t2_df = pd.read_csv(GATE4 / "Table_2_OOD_Model_Benchmark.csv")

    abl_path = GATE4 / "gate3b_text_leakage_ablation.csv"
    if not abl_path.exists():
        abl_path = GATE3B / "gate3b_text_leakage_ablation.csv"
    col_path = GATE4 / "gate3b_mode_collapse.csv"
    if not col_path.exists():
        col_path = GATE3B / "gate3b_mode_collapse.csv"

    abl_df = pd.read_csv(abl_path)
    col_df = pd.read_csv(col_path)
    t4_df = pd.read_csv(GATE4 / "Table_4_PatientSafety_Calibration.csv")
    u4_df = pd.read_csv(GATE4 / "gate4_unit_level_safety_calibration.csv")

    build_figure_1(qc_df, bench_df, rep12)
    build_figure_2(bench_df, t2_df)
    build_figure_3(u4_df, abl_df, col_df)
    build_figure_4(bench_df, u4_df)
    build_figure_5(t4_df)

    print("Generated all 5 Nature Computational Science Figures (600 DPI PNG + PDF).")


if __name__ == "__main__":
    main()
