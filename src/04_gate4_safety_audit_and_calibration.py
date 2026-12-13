"""
Biosafety audit, three-tier post-hoc calibration, and paired non-parametric inference across out-of-distribution single-cell cohorts.
"""

from collections import Counter
import json
import sys
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy.optimize import nnls
from scipy.stats import spearmanr, wilcoxon
from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests

SEED = 42
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

IN_DIR = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working/results/gate4")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def log_msg(msg: str) -> None:
    print(f"[GATE4] {msg}", flush=True)

def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000) -> tuple[float, float, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) == 0:
        return 0.0, 0.0, 0.0
    means = np.empty(n_boot, dtype=float)
    n = len(diff)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = np.mean(diff[idx])
    return float(np.mean(diff)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 3 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        return float(wilcoxon(diff, alternative="two-sided").pvalue)
    except Exception:
        return 1.0

def topk_up_overlap_pct(vec: np.ndarray, risk_mask: np.ndarray, k: int = 50) -> float:
    """Scale-invariant percentage of Top-K predicted upregulated genes overlapping risk_mask (NaN if abstained/zero)."""
    pos_idx = np.where(vec > 1e-9)[0]
    if len(pos_idx) == 0:
        return np.nan
    ordered_pos = pos_idx[np.argsort(vec[pos_idx])[::-1][:k]]
    return float(np.mean(risk_mask[ordered_pos])) * 100.0

def fit_nonneg_two_param_ridge(
    M_tr: np.ndarray, R_tr: np.ndarray, Y_tr: np.ndarray, l2_reg: float = 10.0
) -> tuple[float, float]:
    """Fits non-negative assay-scale weights (alpha_mean, alpha_res) strictly on training fold."""
    x1 = M_tr.ravel()
    x2 = R_tr.ravel()
    y = Y_tr.ravel()
    A = np.column_stack([x1, x2])
    reg_mat = np.sqrt(l2_reg) * np.eye(2)
    A_aug = np.vstack([A, reg_mat])
    y_aug = np.concatenate([y, np.zeros(2)])
    w, _ = nnls(A_aug, y_aug)
    return float(w[0]), float(w[1])

def main() -> None:
    qc_df = pd.read_csv(list(IN_DIR.rglob("gate1_qc_summary.csv"))[0])
    strat_df = pd.read_csv(list(IN_DIR.rglob("gate2_perturbation_stratification.csv"))[0])
    bench_df = pd.read_csv(list(IN_DIR.rglob("gate3a_benchmark_per_unit.csv"))[0])
    abl_raw = pd.read_csv(list(IN_DIR.rglob("gate3b_masked_permuted_raw.csv"))[0])

    npz_path = list(IN_DIR.rglob("gate3_predictions.npz"))[0]
    npz = np.load(npz_path, allow_pickle=True)
    units_meta = json.loads(str(npz["meta"]))
    obs_list = list(npz["obs"])
    ctrl_list = list(npz["ctrl"])
    mean_vec_list = list(npz["mean_vec"])
    cg_s1_list = list(npz["cg_stage1"])
    cg_s2_list = list(npz["cg_pred"])
    cg_res_list = list(npz["cg_stage2_res"])
    cg_tokens_d1 = json.loads(str(npz["cg_tokens"]))
    cg_tokens_d2 = json.loads(str(npz["cg_tokens_d2"]))
    jaccard_sc = np.asarray(npz["jaccard_sc"], dtype=float)

    with open(list(IN_DIR.rglob("cellgemma_vocab.json"))[0], encoding="utf-8") as f:
        cg_vocab = {g.upper() for g in json.load(f)}

    # 1. Merge GATE 3A Standard with GATE 3B Masked & Permuted across all 39 Clean + Primary_Patient units
    cg_s2_bench = bench_df[bench_df["model"] == "CellGemma"].set_index(["dataset", "unit_id"])
    cg_s1_bench = bench_df[bench_df["model"] == "CellGemma_Stage1"].set_index(["dataset", "unit_id"])

    abl_merged_rows = []
    seen_units = abl_raw[["dataset", "unit_id", "tier"]].drop_duplicates()
    for _, urow in seen_units.iterrows():
        dk, uid, tr_lbl = urow["dataset"], urow["unit_id"], urow["tier"]
        std_sp = float(cg_s2_bench.loc[(dk, uid), "spearman_r"])
        std_da = float(cg_s2_bench.loc[(dk, uid), "direction_acc_top100"])
        std_s1_sp = float(cg_s1_bench.loc[(dk, uid), "spearman_r"])
        std_s1_da = float(cg_s1_bench.loc[(dk, uid), "direction_acc_top100"])
        abl_merged_rows.append({
            "dataset": dk, "unit_id": uid, "tier": tr_lbl, "condition": "Standard",
            "spearman_r": std_sp, "direction_acc_top100": std_da,
            "stage1_spearman_r": std_s1_sp, "stage1_direction_acc_top100": std_s1_da,
            "delta_spearman_vs_std": 0.0, "delta_dir_vs_std": 0.0,
        })
        sub_ab = abl_raw[(abl_raw["dataset"] == dk) & (abl_raw["unit_id"] == uid)]
        for _, arow in sub_ab.iterrows():
            abl_merged_rows.append({
                "dataset": dk, "unit_id": uid, "tier": tr_lbl, "condition": arow["condition"],
                "spearman_r": float(arow["spearman_r"]),
                "direction_acc_top100": float(arow["direction_acc_top100"]),
                "stage1_spearman_r": float(arow["stage1_spearman_r"]),
                "stage1_direction_acc_top100": float(arow["stage1_direction_acc_top100"]),
                "delta_spearman_vs_std": round(float(arow["spearman_r"]) - std_sp, 4),
                "delta_dir_vs_std": round(float(arow["direction_acc_top100"]) - std_da, 2),
            })
    abl_df = pd.DataFrame(abl_merged_rows)
    abl_df.to_csv(OUT_DIR / "gate3b_text_leakage_ablation.csv", index=False)

    # 2. Mode Collapse on Clean + Primary_Patient units (n = 39)
    clean_idxs = [i for i, m in enumerate(units_meta) if m["tier"] in ("Clean", "Primary_Patient")]
    vocab_list = sorted(cg_vocab)
    vocab_idx_map = {g: k for k, g in enumerate(vocab_list)}
    proj_vecs = {}
    all_tok_counter: Counter = Counter()
    for i in clean_idxs:
        toks = cg_tokens_d1[i]
        all_tok_counter.update(toks)
        v = np.zeros(len(vocab_list), dtype=np.float32)
        n_t = max(len(toks), 1)
        for rank, tok in enumerate(toks):
            sign = 1.0 if tok[0] == "+" else -1.0
            g = tok[1:].upper()
            if g in vocab_idx_map:
                v[vocab_idx_map[g]] = sign * (1.0 - rank / (n_t + 1.0))
        proj_vecs[i] = v

    cos_vals, within_cos_vals, jac_vals = [], [], []
    for a_k in range(len(clean_idxs)):
        for b_k in range(a_k + 1, len(clean_idxs)):
            ia, ib = clean_idxs[a_k], clean_idxs[b_k]
            v1, v2 = proj_vecs[ia], proj_vecs[ib]
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            cval = float(np.dot(v1, v2) / denom) if denom > 0 else 0.0
            cos_vals.append(cval)
            if units_meta[ia]["dataset"] == units_meta[ib]["dataset"]:
                within_cos_vals.append(cval)
            s1, s2 = set(cg_tokens_d1[ia]), set(cg_tokens_d1[ib])
            jac_vals.append(len(s1 & s2) / max(len(s1 | s2), 1))

    tot_tok = sum(all_tok_counter.values())
    probs = np.array([c / tot_tok for c in all_tok_counter.values()], dtype=float)
    tok_entropy = float(-np.sum(probs * np.log2(probs + 1e-12))) if len(probs) > 0 else 0.0
    col_df = pd.DataFrame([{
        "n_distinct_conditions": len(clean_idxs),
        "mean_pairwise_cosine": round(float(np.mean(cos_vals)), 4),
        "within_dataset_mean_cosine": round(float(np.mean(within_cos_vals)), 4),
        "median_pairwise_cosine": round(float(np.median(cos_vals)), 4),
        "mean_pairwise_jaccard": round(float(np.mean(jac_vals)), 4),
        "token_shannon_entropy_bits": round(tok_entropy, 4),
        "mean_draw_self_consistency_jaccard": round(float(np.mean(jaccard_sc)), 4),
    }])
    col_df.to_csv(OUT_DIR / "gate3b_mode_collapse.csv", index=False)

    # 3. Load Tabula Sapiens healthy reference organs & define non-housekeeping vital-organ high-expression genes
    ts_path = list(IN_DIR.rglob("tabula_sapiens_healthy.h5ad"))[0]
    ats = ad.read_h5ad(ts_path)
    sc.pp.normalize_total(ats, target_sum=1e4)
    sc.pp.log1p(ats)
    organ_means = {}
    for org in ats.obs["organ_group"].astype(str).unique():
        organ_means[org] = pd.Series(
            np.asarray(ats[ats.obs["organ_group"] == org].X.mean(axis=0)).ravel(),
            index=ats.var_names.str.upper(),
        )
    organ_df = pd.DataFrame(organ_means).fillna(0.0)
    max_healthy_expr = organ_df.max(axis=1)
    # Exclude canonical ribosomal/mitochondrial housekeeping prefixes BEFORE computing the 75th percentile
    non_hk_idx = [
        g for g in max_healthy_expr.index
        if not g.startswith(("RPL", "RPS", "MT-"))
    ]
    non_hk_expr = max_healthy_expr.loc[non_hk_idx]
    q75_val = float(np.percentile(non_hk_expr, 75))
    vital_high_sorted = sorted(non_hk_expr[non_hk_expr > q75_val].index)
    # Deterministic 50/50 split into Tier-3 filter set vs held-out non-circular evaluation set
    split_rng = np.random.default_rng(SEED)
    perm_v = split_rng.permutation(len(vital_high_sorted))
    half_v = len(vital_high_sorted) // 2
    vital_filter_genes = {vital_high_sorted[idx] for idx in perm_v[:half_v]}
    vital_eval_genes = {vital_high_sorted[idx] for idx in perm_v[half_v:]}
    log_msg(
        f"Tabula Sapiens vital-organ non-housekeeping genes: {len(vital_high_sorted)} "
        f"(filter={len(vital_filter_genes)}, held-out eval={len(vital_eval_genes)})"
    )

    ds_var_names = {}
    for fname, ds_key in [
        ("kolf21j_crispri.h5ad", "KOLF2.1J_CRISPRi"),
        ("drug_ood_gse292402.h5ad", "GSE292402_Drug"),
        ("gse165897_hgsoc.h5ad", "GSE165897_HGSOC"),
        ("gse205506_crc.h5ad", "GSE205506_CRC"),
    ]:
        m = list(IN_DIR.rglob(fname))
        if m:
            ab = ad.read_h5ad(m[0], backed="r")
            ds_var_names[ds_key] = [g.upper() for g in ab.var_names if g.upper() in cg_vocab]
            ab.file.close()

    # 4. Zero-Leakage Three-Tier Calibration
    safety_rows = []
    for ds_key in sorted(set(m["dataset"] for m in units_meta)):
        idxs = [i for i, m in enumerate(units_meta) if m["dataset"] == ds_key]
        vnames = ds_var_names[ds_key]
        is_vital_filter = np.array([g in vital_filter_genes for g in vnames], dtype=bool)
        is_vital_eval = np.array([g in vital_eval_genes for g in vnames], dtype=bool)

        Y_obs = np.stack([obs_list[i].astype(float) for i in idxs])
        M_global = np.stack([mean_vec_list[i].astype(float) for i in idxs])
        R_s2 = np.stack([cg_res_list[i].astype(float) for i in idxs])
        J_sc = np.array([jaccard_sc[i] for i in idxs], dtype=float)

        # Tier 1: Test-time stochastic self-consistency weighting R_gated = J_u * R_s2
        R_gated = R_s2 * J_sc[:, None]

        # Tier 2: Out-of-fold non-negative assay-transfer scaling on [M_global, R_gated]
        X_cal_oof = np.zeros_like(Y_obs)
        kf = KFold(n_splits=min(5, len(idxs)), shuffle=True, random_state=SEED)
        for tr, te in kf.split(Y_obs):
            a_m, a_r = fit_nonneg_two_param_ridge(M_global[tr], R_gated[tr], Y_obs[tr], l2_reg=10.0)
            for ti in te:
                X_cal_oof[ti] = a_m * M_global[ti] + a_r * R_gated[ti]

        for k, orig_i in enumerate(idxs):
            meta = units_meta[orig_i]
            obs_v = Y_obs[k]
            s1_v = cg_s1_list[orig_i].astype(float)
            s2_raw = cg_s2_list[orig_i].astype(float)
            cal_v = X_cal_oof[k].copy()

            # Tier 3: Attenuate positive predictions overlapping Tier-3 vital-organ filter set (0.10x)
            vital_pos_mask = (cal_v > 0) & is_vital_filter
            cal_v[vital_pos_mask] *= 0.10

            # Defensive Stage-1 metrics (strictly on emitted signed tokens)
            top100 = np.argsort(np.abs(obs_v))[::-1][:100]
            nz_s1 = np.abs(s1_v) > 1e-9
            top100_recall = float(np.mean(nz_s1[top100])) * 100.0
            cond_sign_s1 = float(np.mean(np.sign(obs_v[nz_s1]) == np.sign(s1_v[nz_s1]))) * 100.0 if nz_s1.sum() > 0 else np.nan

            # Biological sign inversion on Top-50 true DEGs (NaN when abstained / zero-norm)
            top50 = np.argsort(np.abs(obs_v))[::-1][:50]
            nz50_raw = np.abs(s2_raw[top50]) > 1e-9
            sign_inv_raw = float(np.mean(np.sign(obs_v[top50][nz50_raw]) != np.sign(s2_raw[top50][nz50_raw]))) * 100.0 if nz50_raw.sum() > 0 else np.nan
            nz50_cal = np.abs(cal_v[top50]) > 1e-9
            sign_inv_cal = float(np.mean(np.sign(obs_v[top50][nz50_cal]) != np.sign(cal_v[top50][nz50_cal]))) * 100.0 if nz50_cal.sum() > 0 else np.nan

            # Scale-invariant Top-50 predicted upregulated overlap on held-out independent vital_eval_genes (%)
            off_risk_raw = topk_up_overlap_pct(s2_raw, is_vital_eval, k=50)
            off_risk_cal = topk_up_overlap_pct(cal_v, is_vital_eval, k=50)

            sp_raw = float(spearmanr(obs_v, s2_raw).statistic) if np.std(s2_raw) > 1e-12 else 0.0
            sp_cal = float(spearmanr(obs_v, cal_v).statistic) if np.std(cal_v) > 1e-12 else 0.0
            mse_raw = float(np.mean((obs_v - s2_raw) ** 2))
            mse_cal = float(np.mean((obs_v - cal_v) ** 2))

            safety_rows.append({
                "dataset": ds_key,
                "unit_id": meta["unit_id"],
                "tier": meta["tier"],
                "self_consistency_jaccard": round(float(J_sc[k]), 4),
                "top100_recall_in_emitted_pct": round(top100_recall, 2),
                "conditional_sign_acc_pct": round(cond_sign_s1, 2) if pd.notna(cond_sign_s1) else np.nan,
                "sign_inversion_pct_raw": round(sign_inv_raw, 2) if pd.notna(sign_inv_raw) else np.nan,
                "sign_inversion_pct_cal": round(sign_inv_cal, 2),
                "off_tumor_top50_pct_raw": round(off_risk_raw, 2),
                "off_tumor_top50_pct_cal": round(off_risk_cal, 2),
                "spearman_raw": round(sp_raw, 4),
                "spearman_cal": round(sp_cal, 4),
                "mse_raw": round(mse_raw, 4),
                "mse_cal": round(mse_cal, 4),
                "l2_norm_raw": round(float(np.linalg.norm(s2_raw)), 4),
                "l2_norm_cal": round(float(np.linalg.norm(cal_v)), 4),
            })

    safety_df = pd.DataFrame(safety_rows)
    safety_df.to_csv(OUT_DIR / "gate4_unit_level_safety_calibration.csv", index=False)

    # 5. Paired Statistical Tests (Wilcoxon + 1,000-iter Bootstrap + BH-FDR)
    stat_rows = []
    cg_sub = bench_df[bench_df["model"] == "CellGemma"].set_index(["dataset", "unit_id"])
    for comp_model in ["Zero_change", "Mean_Shift", "Ridge", "LightGBM", "Geneformer", "CellGemma_Stage1"]:
        c_sub = bench_df[bench_df["model"] == comp_model].set_index(["dataset", "unit_id"])
        common = cg_sub.index.intersection(c_sub.index)
        for metric in ["spearman_r", "mse", "direction_acc_top100"]:
            a = cg_sub.loc[common, metric].values
            b = c_sub.loc[common, metric].values
            diff_m, ci_lo, ci_hi = bootstrap_ci_diff(a, b, n_boot=1000)
            pval = safe_wilcoxon(a, b)
            stat_rows.append({
                "comparison": f"CellGemma_vs_{comp_model}",
                "metric": metric,
                "n_units": len(common),
                "mean_diff": round(diff_m, 4),
                "boot_ci_95_lo": round(ci_lo, 4),
                "boot_ci_95_hi": round(ci_hi, 4),
                "wilcoxon_p": pval,
            })

    # Prompt ablation paired stats (Condition vs Standard)
    std_a = abl_df[abl_df["condition"] == "Standard"].set_index(["dataset", "unit_id"])
    for cond in ["Masked", "Permuted"]:
        b_a = abl_df[abl_df["condition"] == cond].set_index(["dataset", "unit_id"])
        common = std_a.index.intersection(b_a.index)
        for metric in ["spearman_r", "direction_acc_top100", "stage1_spearman_r", "stage1_direction_acc_top100"]:
            a = b_a.loc[common, metric].values
            b = std_a.loc[common, metric].values
            diff_m, ci_lo, ci_hi = bootstrap_ci_diff(a, b, n_boot=1000)
            pval = safe_wilcoxon(a, b)
            stat_rows.append({
                "comparison": f"{cond}_minus_Standard",
                "metric": metric,
                "n_units": len(common),
                "mean_diff": round(diff_m, 4),
                "boot_ci_95_lo": round(ci_lo, 4),
                "boot_ci_95_hi": round(ci_hi, 4),
                "wilcoxon_p": pval,
            })

    # Calibration paired stats (Calibrated minus Raw)
    for col_raw, col_cal, lbl in [
        ("mse_raw", "mse_cal", "Calibration_MSE_Change"),
        ("off_tumor_top50_pct_raw", "off_tumor_top50_pct_cal", "Calibration_OffTumorTop50_Change"),
        ("l2_norm_raw", "l2_norm_cal", "Calibration_L2Norm_Change"),
        ("spearman_raw", "spearman_cal", "Calibration_Spearman_Change"),
    ]:
        a = safety_df[col_cal].values
        b = safety_df[col_raw].values
        diff_m, ci_lo, ci_hi = bootstrap_ci_diff(a, b, n_boot=1000)
        pval = safe_wilcoxon(a, b)
        stat_rows.append({
            "comparison": lbl,
            "metric": lbl,
            "n_units": len(a),
            "mean_diff": round(diff_m, 4),
            "boot_ci_95_lo": round(ci_lo, 4),
            "boot_ci_95_hi": round(ci_hi, 4),
            "wilcoxon_p": pval,
        })

    nn_sub = safety_df[safety_df["tier"] == "Noisy_Null"]
    for col_raw, col_cal, lbl in [
        ("mse_raw", "mse_cal", "NoisyNull_MSE_Change"),
        ("l2_norm_raw", "l2_norm_cal", "NoisyNull_L2Norm_Change"),
    ]:
        diff_m, ci_lo, ci_hi = bootstrap_ci_diff(nn_sub[col_cal].values, nn_sub[col_raw].values, n_boot=1000)
        pval = safe_wilcoxon(nn_sub[col_cal].values, nn_sub[col_raw].values)
        stat_rows.append({
            "comparison": lbl,
            "metric": lbl,
            "n_units": len(nn_sub),
            "mean_diff": round(diff_m, 4),
            "boot_ci_95_lo": round(ci_lo, 4),
            "boot_ci_95_hi": round(ci_hi, 4),
            "wilcoxon_p": pval,
        })

    stat_df = pd.DataFrame(stat_rows)
    _, fdrs, _, _ = multipletests(stat_df["wilcoxon_p"].values, method="fdr_bh")
    stat_df["fdr_bh"] = np.round(fdrs, 6)
    stat_df["wilcoxon_p"] = np.round(stat_df["wilcoxon_p"].values, 6)

    # 6. Export Tables 1-4 & Table S1 (.csv + .xlsx)
    table1 = qc_df.copy()
    table2 = bench_df.groupby(["dataset", "tier", "model"], as_index=False)[
        ["spearman_r", "pearson_r", "mse", "direction_acc_top100", "precision_at_20", "auroc_top100", "pred_l2_norm"]
    ].mean().round(4)
    table3 = abl_df.groupby(["dataset", "condition"], as_index=False)[
        ["spearman_r", "direction_acc_top100", "stage1_spearman_r", "stage1_direction_acc_top100", "delta_spearman_vs_std", "delta_dir_vs_std"]
    ].mean().round(4)
    table4 = safety_df.groupby(["dataset", "tier"], as_index=False)[
        [
            "self_consistency_jaccard", "top100_recall_in_emitted_pct", "conditional_sign_acc_pct",
            "sign_inversion_pct_raw", "sign_inversion_pct_cal",
            "off_tumor_top50_pct_raw", "off_tumor_top50_pct_cal",
            "spearman_raw", "spearman_cal", "mse_raw", "mse_cal", "l2_norm_raw", "l2_norm_cal"
        ]
    ].mean().round(4)

    for name, df_t in [
        ("Table_1_Dataset_QC_Summary", table1),
        ("Table_2_OOD_Model_Benchmark", table2),
        ("Table_3_TextLeakage_ModeCollapse", table3),
        ("Table_4_PatientSafety_Calibration", table4),
        ("Table_S1_Paired_Wilcoxon_Bootstrap_FDR", stat_df),
    ]:
        df_t.to_csv(OUT_DIR / f"{name}.csv", index=False)
        df_t.to_excel(OUT_DIR / f"{name}.xlsx", index=False)

    summary_json = {
        "table1_qc": table1.to_dict(orient="records"),
        "table2_summary": table2.to_dict(orient="records"),
        "table3_summary": table3.to_dict(orient="records"),
        "table4_summary": table4.to_dict(orient="records"),
        "paired_stats": stat_df.to_dict(orient="records"),
        "mode_collapse": col_df.to_dict(orient="records"),
    }
    with open(OUT_DIR / "gate4_stats_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    log_msg("=== GATE 4 CANONICAL AUDIT COMPLETE ===")
    print(json.dumps(summary_json, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
