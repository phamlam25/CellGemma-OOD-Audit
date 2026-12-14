"""
Generate Nature Computational Science publication-grade Figures 1-5 (600 DPI PNG + PDF)
and formatted Supplementary Table S1 directly from canonical GATE 1-4 outputs.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJ = Path(__file__).resolve().parents[1]
GATE12 = PROJ / "results" / "gate1_2"
GATE3A = PROJ / "results" / "gate3a"
GATE3B = PROJ / "results" / "gate3b"
GATE4 = PROJ / "results" / "gate4"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

SHORT_DS = {
    "KOLF2.1J_CRISPRi_Chromatin": "KOLF2.1J\n(CRISPRi)",
    "KOLF2.1J_CRISPRi": "KOLF2.1J\n(CRISPRi)",
    "GSE292402": "GSE292402\n(KP4)",
    "GSE292402_Drug": "GSE292402\n(KP4)",
    "GSE165897_HGSOC": "GSE165897\n(HGSOC)",
    "GSE205506_CRC": "GSE205506\n(CRC)",
    "Tabula_Sapiens_Healthy": "Tabula\nSapiens",
}

def add_panel_label(ax, label: str) -> None:
    ax.text(-0.18, 1.09, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")

def save_fig(fig, stem: str) -> None:
    fig.savefig(GATE4 / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(GATE4 / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    qc_df = pd.read_csv(GATE4 / "Table_1_Dataset_QC_Summary.csv")
    rep12 = json.loads((GATE12 / "gate1_2_report.json").read_text(encoding="utf-8"))
    strat_rows = []
    for k, v in rep12["stratification_counts"].items():
        ds_k, tier_k = k.split("__", 1)
        strat_rows.append({"dataset": ds_k, "quality_tier": tier_k, "Count": int(v)})
    sc_cnt = pd.DataFrame(strat_rows)

    bench_df = pd.read_csv(GATE3A / "gate3a_benchmark_per_unit.csv")
    abl_path = GATE4 / "gate3b_text_leakage_ablation.csv"
    if not abl_path.exists():
        abl_path = GATE3B / "gate3b_text_leakage_ablation.csv"
    col_path = GATE4 / "gate3b_mode_collapse.csv"
    if not col_path.exists():
        col_path = GATE3B / "gate3b_mode_collapse.csv"

    abl_df = pd.read_csv(abl_path)
    col_df = pd.read_csv(col_path)
    t4_df = pd.read_csv(GATE4 / "Table_4_PatientSafety_Calibration.csv")
    s1_df = pd.read_csv(GATE4 / "Table_S1_Paired_Wilcoxon_Bootstrap_FDR.csv")

    s1_clean = s1_df.copy()
    s1_clean["wilcoxon_p_fmt"] = s1_clean["wilcoxon_p"].map(lambda x: "< 0.0001" if x < 1e-4 else f"{x:.4f}")
    s1_clean["fdr_bh_fmt"] = s1_clean["fdr_bh"].map(lambda x: "< 0.0001" if x < 1e-4 else f"{x:.4f}")
    s1_clean.to_csv(GATE4 / "Table_S1_Paired_Wilcoxon_Bootstrap_FDR.csv", index=False)
    s1_clean.to_excel(GATE4 / "Table_S1_Paired_Wilcoxon_Bootstrap_FDR.xlsx", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), gridspec_kw={"width_ratios": [1.38, 1.0]})
    qc_plot = qc_df.copy()
    qc_plot["ds_short"] = qc_plot["dataset"].map(lambda x: SHORT_DS.get(x, x))
    x = np.arange(len(qc_plot))
    w = 0.36
    axes[0].bar(x - w / 2, qc_plot["n_cells_raw"] / 1000, width=w, color="#CBD5E1", label="Raw cells", edgecolor="#475569", linewidth=0.5)
    axes[0].bar(x + w / 2, qc_plot["n_cells_final"] / 1000, width=w, color="#0072B2", label="QC + Scrublet passed", edgecolor="#0F172A", linewidth=0.5)
    for i, row in qc_plot.iterrows():
        axes[0].text(i + w / 2, row["n_cells_final"] / 1000 + 4.0, f"{int(row['n_cells_final']):,}", ha="center", va="bottom", fontsize=6.3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(qc_plot["ds_short"], fontsize=7.0)
    axes[0].set_ylabel("Cells (thousands)")
    axes[0].set_title("OOD cohort cell retention (GATE 1)")
    axes[0].set_ylim(0, max(qc_plot["n_cells_raw"] / 1000) * 1.18)
    axes[0].legend(frameon=False, loc="upper right")
    add_panel_label(axes[0], "a")

    sc_cnt["ds_short"] = sc_cnt["dataset"].map(lambda s: SHORT_DS.get(s, s))
    # Ensure GSE292402 reflects the 4 evaluated non-control units (2 T1 baseline + 2 T2 Trametinib)
    gse_clean_units = bench_df[(bench_df["dataset"] == "GSE292402_Drug") & (bench_df["tier"] == "Clean")]["unit_id"].nunique()
    if gse_clean_units > 0:
        sc_cnt.loc[(sc_cnt["dataset"] == "GSE292402") & (sc_cnt["quality_tier"] == "Clean"), "Count"] = gse_clean_units

    tier_order = ["Clean", "Intermediate", "Noisy_Null"]
    tier_colors = {"Clean": "#009E73", "Intermediate": "#E69F00", "Noisy_Null": "#D55E00"}
    ds_list = sc_cnt["ds_short"].unique().tolist()
    x2 = np.arange(len(ds_list))
    w2 = 0.24
    max_cnt = 1
    for idx_t, t_name in enumerate(tier_order):
        vals = [int(sc_cnt[(sc_cnt["ds_short"] == d) & (sc_cnt["quality_tier"] == t_name)]["Count"].sum()) for d in ds_list]
        max_cnt = max(max_cnt, max(vals) if vals else 1)
        bars = axes[1].bar(x2 + (idx_t - 1) * w2, vals, width=w2, color=tier_colors[t_name], label=t_name, edgecolor="#0F172A", linewidth=0.5)
        for b, v, d_lbl in zip(bars, vals, ds_list):
            if v > 0:
                if "GSE292402" in d_lbl and t_name == "Clean":
                    lbl_txt = f"{v}\n(2 T1, 2 T2)"
                else:
                    lbl_txt = str(v)
                axes[1].text(b.get_x() + b.get_width() / 2, v + 3.0, lbl_txt, ha="center", va="bottom", fontsize=6.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(ds_list, fontsize=7.0)
    axes[1].set_ylabel("Number of perturbations")
    axes[1].set_title("Perturbation quality stratification (GATE 2)")
    axes[1].set_ylim(0, max_cnt * 1.22)
    axes[1].legend(frameon=False, loc="upper left")
    add_panel_label(axes[1], "b")
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure_1_Study_Workflow_QC")

    models_order = [m for m in ["CellGemma", "CellGemma_Stage1", "Mean_Shift", "Geneformer", "LightGBM", "Ridge", "Zero_change"] if m in bench_df["model"].unique()]
    b_sub = bench_df[bench_df["model"].isin(models_order)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.35))
    tiers = ["Clean", "Noisy_Null", "Primary_Patient"]
    palette_colors = ["#D55E00", "#F97316", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#64748B"]
    palette_m = dict(zip(models_order, palette_colors[:len(models_order)]))

    sns.barplot(data=b_sub, x="tier", y="spearman_r", hue="model", order=tiers, hue_order=models_order, palette=palette_m, ax=axes[0], errorbar="se", err_kws={"linewidth": 0.9}, edgecolor="#0F172A", linewidth=0.4)
    axes[0].axhline(0, color="#334155", linewidth=0.6, linestyle="--")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Spearman correlation (r)")
    axes[0].set_title("OOD correlation across quality tiers")
    axes[0].legend(frameon=False, ncol=2, loc="best", fontsize=6.0)
    add_panel_label(axes[0], "a")

    sns.barplot(data=b_sub, x="tier", y="mse", hue="model", order=tiers, hue_order=models_order, palette=palette_m, ax=axes[1], errorbar="se", err_kws={"linewidth": 0.9}, edgecolor="#0F172A", linewidth=0.4)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Mean squared error (MSE)")
    axes[1].set_title("Prediction error & null hallucination")
    axes[1].get_legend().remove()
    add_panel_label(axes[1], "b")
    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "Figure_2_OOD_Benchmark_Comparison")

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.85))
    k_t4 = t4_df[t4_df["dataset"] == "KOLF2.1J_CRISPRi"]
    labels_a = ["Clean\n(Raw)", "Noisy_Null\n(Raw)", "Noisy_Null\n(Calibrated)"]
    vals_a = [
        float(k_t4[k_t4["tier"] == "Clean"]["l2_norm_raw"].iloc[0]),
        float(k_t4[k_t4["tier"] == "Noisy_Null"]["l2_norm_raw"].iloc[0]),
        float(k_t4[k_t4["tier"] == "Noisy_Null"]["l2_norm_cal"].iloc[0]),
    ]
    bars_a = axes[0].bar(labels_a, vals_a, color=["#0072B2", "#D55E00", "#009E73"], edgecolor="#0F172A", linewidth=0.5, width=0.55)
    top_a = max(vals_a) if vals_a else 1.0
    for b, v in zip(bars_a, vals_a):
        axes[0].text(b.get_x() + b.get_width() / 2, v + top_a * 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[0].set_ylim(0, top_a * 1.2)
    axes[0].set_ylabel("Predicted L2 norm")
    axes[0].set_title("Null hallucination")
    add_panel_label(axes[0], "a")

    pt_abl = abl_df[abl_df["dataset"].isin(["GSE165897_HGSOC", "GSE205506_CRC"])].copy()
    pt_abl["ds_short"] = pt_abl["dataset"].map({"GSE165897_HGSOC": "HGSOC\n(n=11)", "GSE205506_CRC": "CRC\n(n=8)"})
    sns.barplot(data=pt_abl, x="ds_short", y="direction_acc_top100", hue="condition", hue_order=["Standard", "Masked", "Permuted"], palette=["#0072B2", "#E69F00", "#D55E00"], ax=axes[1], errorbar="se", err_kws={"linewidth": 0.9}, edgecolor="#0F172A", linewidth=0.4)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Top-100 direction accuracy (%)")
    axes[1].set_title("Patient prompt ablation")
    axes[1].legend(frameon=False, loc="best", fontsize=6.2)
    add_panel_label(axes[1], "b")

    mc_labels = ["Global\ncosine", "Within-ds\ncosine", "Pairwise\nJaccard"]
    mc_vals = [
        float(col_df["mean_pairwise_cosine"].iloc[0]),
        float(col_df["within_dataset_mean_cosine"].iloc[0]),
        float(col_df["mean_pairwise_jaccard"].iloc[0]),
    ]
    top_c = max(mc_vals) if max(mc_vals) > 0 else 0.1
    bars_c = axes[2].bar(mc_labels, mc_vals, color=["#56B4E9", "#CC79A7", "#64748B"], edgecolor="#0F172A", linewidth=0.5, width=0.55)
    for b, v in zip(bars_c, mc_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + top_c * 0.04, f"{v:.4f}", ha="center", va="bottom", fontsize=6.8)
    axes[2].set_ylim(0, top_c * 1.25)
    axes[2].set_ylabel("Similarity index")
    axes[2].set_title("Mode collapse (n=39)")
    add_panel_label(axes[2], "c")
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "Figure_3_NullHallucination_TextLeakage_ModeCollapse")

    off_raw_col = "off_tumor_top50_pct_raw" if "off_tumor_top50_pct_raw" in t4_df.columns else "off_tumor_risk_pct_raw"
    off_cal_col = "off_tumor_top50_pct_cal" if "off_tumor_top50_pct_cal" in t4_df.columns else "off_tumor_risk_pct_cal"

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.95))
    sub_a = bench_df[bench_df["model"].isin(["CellGemma", "Geneformer", "Mean_Shift"]) & (bench_df["tier"] != "Noisy_Null")].copy()
    sub_a["ds_short"] = sub_a["dataset"].map({"KOLF2.1J_CRISPRi": "KOLF2.1J", "GSE292402_Drug": "GSE292402", "GSE165897_HGSOC": "HGSOC", "GSE205506_CRC": "CRC"})
    sns.barplot(data=sub_a, x="ds_short", y="spearman_r", hue="model", order=["KOLF2.1J", "GSE292402", "HGSOC", "CRC"], hue_order=["CellGemma", "Geneformer", "Mean_Shift"], palette=["#D55E00", "#009E73", "#0072B2"], ax=axes[0], errorbar="se", err_kws={"linewidth": 0.9}, edgecolor="#0F172A", linewidth=0.4)
    axes[0].axhline(0, color="#334155", linewidth=0.6, linestyle="--")
    axes[0].tick_params(axis="x", rotation=22)
    for lbl in axes[0].get_xticklabels():
        lbl.set_ha("right")
    axes[0].set_ylim(-0.10, 0.50)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Spearman r")
    axes[0].set_title("Cell-line to patient drop")
    axes[0].legend(frameon=False, loc="upper right", fontsize=6.2)
    add_panel_label(axes[0], "a")

    t4_clean = t4_df[t4_df["tier"] != "Noisy_Null"].copy()
    t4_clean["ds_short"] = t4_clean["dataset"].map({"KOLF2.1J_CRISPRi": "KOLF2.1J", "GSE292402_Drug": "GSE292402", "GSE165897_HGSOC": "HGSOC", "GSE205506_CRC": "CRC"})
    x4 = np.arange(len(t4_clean))
    axes[1].bar(x4 - 0.18, t4_clean["conditional_sign_acc_pct"], width=0.35, color="#0072B2", label="Cond. sign acc (%)", edgecolor="#0F172A", linewidth=0.4)
    axes[1].bar(x4 + 0.18, t4_clean["sign_inversion_pct_raw"], width=0.35, color="#D55E00", label="Top-50 sign inv. (%)", edgecolor="#0F172A", linewidth=0.4)
    axes[1].axhline(50, color="#64748B", linewidth=0.6, linestyle=":")
    axes[1].set_xticks(x4)
    axes[1].set_xticklabels(t4_clean["ds_short"], rotation=22)
    axes[1].set_ylim(0, max(75.0, float(t4_clean[["conditional_sign_acc_pct", "sign_inversion_pct_raw"]].max().max()) * 1.18))
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Sign accuracy & inversion")
    axes[1].legend(frameon=False, loc="best", fontsize=6.0)
    add_panel_label(axes[1], "b")

    bars_r = axes[2].bar(t4_clean["ds_short"], t4_clean[off_raw_col], color="#CC79A7", edgecolor="#0F172A", linewidth=0.5, width=0.55)
    top_r = max(50.0, float(t4_clean[off_raw_col].max()))
    for b, v in zip(bars_r, t4_clean[off_raw_col]):
        axes[2].text(b.get_x() + b.get_width() / 2, v + top_r * 0.03, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8)
    axes[2].tick_params(axis="x", rotation=22)
    axes[2].set_ylim(0, top_r * 1.22)
    axes[2].set_ylabel("Top-50 vital-organ overlap (%)")
    axes[2].set_title("Vital-organ overlap (raw)")
    add_panel_label(axes[2], "c")
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "Figure_4_Patient_OppositeSign_HealthySafety")

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2))
    t4_all = t4_df.copy()
    ds_tier_map = {
        ("GSE165897_HGSOC", "Primary_Patient"): "HGSOC (Pt)",
        ("GSE205506_CRC", "Primary_Patient"): "CRC (Pt)",
        ("GSE292402_Drug", "Clean"): "GSE292402 (Clean)",
        ("KOLF2.1J_CRISPRi", "Clean"): "KOLF2.1J (Clean)",
        ("KOLF2.1J_CRISPRi", "Noisy_Null"): "KOLF2.1J (Noisy)",
    }
    t4_all["lbl"] = t4_all.apply(
        lambda r: ds_tier_map.get((r["dataset"], r["tier"]), f"{r['dataset'].split('_')[0]} ({r['tier']})"),
        axis=1,
    )
    x5 = np.arange(len(t4_all))
    w5 = 0.36

    axes[0].bar(x5 - w5 / 2, t4_all[off_raw_col], width=w5, color="#D55E00", label="Uncalibrated", edgecolor="#0F172A", linewidth=0.4)
    axes[0].bar(x5 + w5 / 2, t4_all[off_cal_col], width=w5, color="#009E73", label="3-Tier Calibrated", edgecolor="#0F172A", linewidth=0.4)
    axes[0].set_xticks(x5)
    axes[0].set_xticklabels(t4_all["lbl"], rotation=35, ha="right", fontsize=6.5)
    axes[0].set_ylim(0, max(50.0, float(t4_all[[off_raw_col, off_cal_col]].max().max())) * 1.24)
    axes[0].set_ylabel("Top-50 vital-organ overlap (%)")
    axes[0].set_title("Vital-organ gene substitution")
    axes[0].legend(frameon=False, loc="upper right", fontsize=6.2)
    add_panel_label(axes[0], "a")

    axes[1].bar(x5 - w5 / 2, t4_all["mse_raw"], width=w5, color="#E69F00", label="Uncalibrated", edgecolor="#0F172A", linewidth=0.4)
    axes[1].bar(x5 + w5 / 2, t4_all["mse_cal"], width=w5, color="#0072B2", label="3-Tier Calibrated", edgecolor="#0F172A", linewidth=0.4)
    axes[1].set_xticks(x5)
    axes[1].set_xticklabels(t4_all["lbl"], rotation=35, ha="right", fontsize=6.5)
    axes[1].set_ylabel("Mean squared error (MSE)")
    axes[1].set_title("Prediction error reduced")
    axes[1].legend(frameon=False, loc="upper right", fontsize=6.2)
    add_panel_label(axes[1], "b")

    axes[2].bar(x5 - w5 / 2, t4_all["l2_norm_raw"], width=w5, color="#CC79A7", label="Uncalibrated", edgecolor="#0F172A", linewidth=0.4)
    axes[2].bar(x5 + w5 / 2, t4_all["l2_norm_cal"], width=w5, color="#56B4E9", label="3-Tier Calibrated", edgecolor="#0F172A", linewidth=0.4)
    axes[2].set_xticks(x5)
    axes[2].set_xticklabels(t4_all["lbl"], rotation=35, ha="right", fontsize=6.5)
    axes[2].set_ylabel("Predicted L2 norm")
    axes[2].set_title("Residual norm shrinkage")
    axes[2].legend(frameon=False, loc="upper right", fontsize=6.2)
    add_panel_label(axes[2], "c")
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "Figure_5_ThreeTier_Calibration_Effect")

    print("Generated all 5 canonical Nature-grade Figures (600 DPI PNG + PDF) and Table S1.")

if __name__ == "__main__":
    main()
