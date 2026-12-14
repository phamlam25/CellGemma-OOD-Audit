"""
Biosafety audit, three-tier post-hoc calibration, and paired non-parametric inference across out-of-distribution single-cell cohorts.
"""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import nnls
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from statsmodels.stats.multitest import multipletests

SEED = 42
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

PROJ_DIR = Path(__file__).resolve().parents[1]
KAGGLE_IN = Path("/kaggle/input")
IN_DIR = KAGGLE_IN if KAGGLE_IN.exists() else (PROJ_DIR / "results")
OUT_DIR = Path("/kaggle/working/results/gate4") if KAGGLE_IN.exists() else (PROJ_DIR / "results" / "gate4")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log_msg(msg: str) -> None:
    print(f"[GATE4] {msg}", flush=True)


def find_input_file(filename: str) -> Path | None:
    matches = list(IN_DIR.rglob(filename))
    if not matches and IN_DIR != PROJ_DIR / "results":
        matches = list((PROJ_DIR / "results").rglob(filename))
    return matches[0] if matches else None


def compute_unit_metrics(obs: np.ndarray, pred: np.ndarray) -> dict:
    abs_obs = np.abs(obs)
    top20_idx = np.argsort(abs_obs)[::-1][:20]
    top100_idx = np.argsort(abs_obs)[::-1][:100]
    sp = float(spearmanr(obs, pred).statistic) if np.std(pred) > 1e-12 else 0.0
    pe = float(pearsonr(obs, pred).statistic) if np.std(pred) > 1e-12 else 0.0
    mse = float(np.mean((obs - pred) ** 2))
    dir_top100 = (
        float(np.mean(np.sign(obs[top100_idx]) == np.sign(pred[top100_idx])))
        if np.any(np.abs(pred[top100_idx]) > 1e-12)
        else 0.0
    )
    pred_top20 = set(np.argsort(np.abs(pred))[::-1][:20])
    prec20 = len(pred_top20 & set(top20_idx)) / 20.0
    y_bin = np.zeros_like(obs, dtype=int)
    y_bin[top100_idx] = 1
    try:
        auroc100 = float(roc_auc_score(y_bin, np.abs(pred))) if np.std(pred) > 1e-12 else 0.5
    except Exception:
        auroc100 = 0.5
    return {
        "spearman_r": round(sp, 4),
        "pearson_r": round(pe, 4),
        "mse": round(mse, 4),
        "direction_acc_top100": round(dir_top100 * 100.0, 2),
        "precision_at_20": round(prec20, 4),
        "auroc_top100": round(auroc100, 4),
        "pred_l2_norm": round(float(np.linalg.norm(pred)), 4),
    }


def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000) -> tuple[float, float, float, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) == 0:
        return 0.0, 0.0, 0.0, 0.0
    boot_rng = np.random.default_rng(SEED)
    means = np.empty(n_boot, dtype=float)
    n = len(diff)
    for i in range(n_boot):
        idx = boot_rng.integers(0, n, size=n)
        means[i] = np.mean(diff[idx])
    return (
        float(np.mean(diff)),
        float(np.median(diff)),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 3 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        return float(wilcoxon(diff, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def fmt_pval(x: float) -> str:
    return "< 0.0001" if x < 1e-4 else f"{x:.4f}"


def topk_up_overlap_pct(vec: np.ndarray, risk_mask: np.ndarray, k: int = 50) -> float:
    """Scale-invariant percentage of Top-K predicted upregulated genes overlapping risk_mask."""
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
    qc_df = pd.read_csv(find_input_file("gate1_qc_summary.csv"))
    bench_df = pd.read_csv(find_input_file("gate3a_benchmark_per_unit.csv"))
    abl_raw = pd.read_csv(find_input_file("gate3b_masked_permuted_raw.csv"))

    npz_path = find_input_file("gate3_predictions.npz")
    npz = np.load(npz_path, allow_pickle=True)
    units_meta = json.loads(str(npz["meta"]))
    obs_list = list(npz["obs"])
    ctrl_list = list(npz["ctrl"])
    mean_vec_list = list(npz["mean_vec"])
    cg_s1_list = list(npz["cg_stage1"])
    cg_s2_list = list(npz["cg_pred"])
    cg_res_list = list(npz["cg_stage2_res"])
    cg_tokens_d1 = json.loads(str(npz["cg_tokens"]))
    jaccard_sc = np.asarray(npz["jaccard_sc"], dtype=float)

    with open(find_input_file("cellgemma_vocab.json"), encoding="utf-8") as f:
        cg_vocab = {g.upper() for g in json.load(f)}

    # 0. Compute Mean_Global_Prior and Baseline_RegressionToMean across all 63 units
    extra_bench_rows = []
    for i, m in enumerate(units_meta):
        mgp_vec = np.maximum(0.0, ctrl_list[i].astype(float) + mean_vec_list[i].astype(float)) - ctrl_list[i].astype(float)
        rtm_vec = -(ctrl_list[i].astype(float) - np.mean(ctrl_list[i].astype(float)))
        for m_name, p_vec in [
            ("Mean_Global_Prior", mgp_vec),
            ("Baseline_RegressionToMean", rtm_vec),
        ]:
            met = compute_unit_metrics(obs_list[i].astype(float), p_vec)
            extra_bench_rows.append({
                "dataset": m["dataset"],
                "unit_id": m["unit_id"],
                "tier": m["tier"],
                "model": m_name,
                **met,
            })
    extra_bench_df = pd.DataFrame(extra_bench_rows)
    bench_with_priors = pd.concat(
        [bench_df[~bench_df["model"].isin(["Mean_Global_Prior", "Baseline_RegressionToMean"])], extra_bench_df],
        ignore_index=True,
    )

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
        for rank, tok in enumerate(toks):
            sign = 1.0 if tok[0] == "+" else -1.0
            g = tok[1:].upper()
            if g in vocab_idx_map:
                v[vocab_idx_map[g]] = sign / np.sqrt(rank + 1.0)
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

    # 3. Tabula Sapiens & Three-Tier Calibration (compute from h5ad on Kaggle, or load canonical unit-level CSV locally)
    ts_path = find_input_file("tabula_sapiens_healthy.h5ad")
    unit_safety_path = OUT_DIR / "gate4_unit_level_safety_calibration.csv"
    if ts_path is not None:
        import anndata as ad
        import scanpy as sc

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
        q75_val = float(np.percentile(max_healthy_expr, 75))
        non_hk_idx = [g for g in max_healthy_expr.index if not g.startswith(("RPL", "RPS", "MT-"))]
        vital_high_genes = set(max_healthy_expr.loc[non_hk_idx][max_healthy_expr.loc[non_hk_idx] > q75_val].index)
        # Deterministic 50/50 split (seed=42) into filter (Tier-3 attenuation) vs held-out evaluation sets
        vital_sorted = sorted(vital_high_genes)
        split_rng = np.random.default_rng(SEED)
        perm_v = split_rng.permutation(len(vital_sorted))
        half_v = len(vital_sorted) // 2
        vital_filter_genes = {vital_sorted[idx_v] for idx_v in perm_v[:half_v]}
        vital_eval_genes = {vital_sorted[idx_v] for idx_v in perm_v[half_v:]}

        ds_var_names = {}
        for fname, ds_key in [
            ("kolf21j_crispri.h5ad", "KOLF2.1J_CRISPRi"),
            ("drug_ood_gse292402.h5ad", "GSE292402_Drug"),
            ("gse165897_hgsoc.h5ad", "GSE165897_HGSOC"),
            ("gse205506_crc.h5ad", "GSE205506_CRC"),
        ]:
            m = find_input_file(fname)
            if m is not None:
                ab = ad.read_h5ad(m, backed="r")
                ds_var_names[ds_key] = [g.upper() for g in ab.var_names if g.upper() in cg_vocab]
                ab.file.close()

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
            R_gated = R_s2 * J_sc[:, None]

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
                vital_pos_mask = (cal_v > 0) & is_vital_filter
                cal_v[vital_pos_mask] *= 0.10

                top100 = np.argsort(np.abs(obs_v))[::-1][:100]
                nz_s1 = np.abs(s1_v) > 1e-9
                top100_recall = float(np.mean(nz_s1[top100])) * 100.0
                cond_sign_s1 = float(np.mean(np.sign(obs_v[nz_s1]) == np.sign(s1_v[nz_s1]))) * 100.0 if nz_s1.sum() > 0 else np.nan

                top50 = np.argsort(np.abs(obs_v))[::-1][:50]
                nz50_raw = np.abs(s2_raw[top50]) > 1e-9
                sign_inv_raw = float(np.mean(np.sign(obs_v[top50][nz50_raw]) != np.sign(s2_raw[top50][nz50_raw]))) * 100.0 if nz50_raw.sum() > 0 else np.nan
                nz50_cal = np.abs(cal_v[top50]) > 1e-9
                sign_inv_cal = float(np.mean(np.sign(obs_v[top50][nz50_cal]) != np.sign(cal_v[top50][nz50_cal]))) * 100.0 if nz50_cal.sum() > 0 else np.nan

                off_risk_raw = topk_up_overlap_pct(s2_raw, is_vital_eval, k=50)
                off_risk_cal = topk_up_overlap_pct(cal_v, is_vital_eval, k=50)

                sp_raw = float(spearmanr(obs_v, s2_raw).statistic) if np.std(s2_raw) > 1e-12 else 0.0
                sp_cal = float(spearmanr(obs_v, cal_v).statistic) if np.std(cal_v) > 1e-12 else 0.0
                mse_raw = float(np.mean((obs_v - s2_raw) ** 2))
                mse_cal = float(np.mean((obs_v - cal_v) ** 2))

                safety_rows.append({
                    "dataset": ds_key, "unit_id": meta["unit_id"], "tier": meta["tier"],
                    "self_consistency_jaccard": round(float(J_sc[k]), 4),
                    "top100_recall_in_emitted_pct": round(top100_recall, 2),
                    "conditional_sign_acc_pct": round(cond_sign_s1, 2) if pd.notna(cond_sign_s1) else np.nan,
                    "sign_inversion_pct_raw": round(sign_inv_raw, 2) if pd.notna(sign_inv_raw) else np.nan,
                    "sign_inversion_pct_cal": round(sign_inv_cal, 2) if pd.notna(sign_inv_cal) else np.nan,
                    "off_tumor_top50_pct_raw": round(off_risk_raw, 2) if pd.notna(off_risk_raw) else np.nan,
                    "off_tumor_top50_pct_cal": round(off_risk_cal, 2) if pd.notna(off_risk_cal) else np.nan,
                    "spearman_raw": round(sp_raw, 4), "spearman_cal": round(sp_cal, 4),
                    "mse_raw": round(mse_raw, 4), "mse_cal": round(mse_cal, 4),
                    "l2_norm_raw": round(float(np.linalg.norm(s2_raw)), 4),
                    "l2_norm_cal": round(float(np.linalg.norm(cal_v)), 4),
                })
        safety_df = pd.DataFrame(safety_rows)
        safety_df.to_csv(unit_safety_path, index=False)
    else:
        log_msg("Tabula Sapiens h5ad not found locally; loading canonical gate4_unit_level_safety_calibration.csv")
        safety_df = pd.read_csv(unit_safety_path)

    # 4. Paired Statistical Tests (Wilcoxon + 1,000-iter Bootstrap + BH-FDR)
    stat_rows = []
    cg_sub = bench_with_priors[bench_with_priors["model"] == "CellGemma"].set_index(["dataset", "unit_id"])
    for comp_model in ["Zero_change", "Mean_Shift", "Ridge", "LightGBM", "Geneformer", "CellGemma_Stage1", "Mean_Global_Prior"]:
        c_sub = bench_with_priors[bench_with_priors["model"] == comp_model].set_index(["dataset", "unit_id"])
        common = cg_sub.index.intersection(c_sub.index)
        for metric in ["spearman_r", "mse", "direction_acc_top100"]:
            a = cg_sub.loc[common, metric].values
            b = c_sub.loc[common, metric].values
            diff_m, diff_med, ci_lo, ci_hi = bootstrap_ci_diff(a, b, n_boot=1000)
            pval = safe_wilcoxon(a, b)
            stat_rows.append({
                "comparison": f"CellGemma_vs_{comp_model}",
                "metric": metric,
                "n_units": int(len(common)),
                "mean_diff": round(diff_m, 4),
                "median_diff": round(diff_med, 4),
                "boot_ci_95_lo": round(ci_lo, 4),
                "boot_ci_95_hi": round(ci_hi, 4),
                "wilcoxon_p": pval,
            })

    # Calibration paired stats (Calibrated minus Raw)
    for col_raw, col_cal, lbl, m_lbl in [
        ("mse_raw", "mse_cal", "Calibration_MSE_Change", "mse"),
        ("off_tumor_top50_pct_raw", "off_tumor_top50_pct_cal", "Calibration_OffTumorTop50_HeldOut_Change", "off_tumor_top50_pct"),
        ("l2_norm_raw", "l2_norm_cal", "Calibration_L2Norm_Change", "l2_norm"),
        ("spearman_raw", "spearman_cal", "Calibration_Spearman_Change", "spearman_r"),
    ]:
        valid = safety_df[[col_cal, col_raw]].dropna()
        a = valid[col_cal].values
        b = valid[col_raw].values
        diff_m, diff_med, ci_lo, ci_hi = bootstrap_ci_diff(a, b, n_boot=1000)
        pval = safe_wilcoxon(a, b)
        stat_rows.append({
            "comparison": lbl,
            "metric": m_lbl,
            "n_units": int(len(valid)),
            "mean_diff": round(diff_m, 4),
            "median_diff": round(diff_med, 4),
            "boot_ci_95_lo": round(ci_lo, 4),
            "boot_ci_95_hi": round(ci_hi, 4),
            "wilcoxon_p": pval,
        })

    nn_sub = safety_df[safety_df["tier"] == "Noisy_Null"]
    for col_raw, col_cal, lbl, m_lbl in [
        ("mse_raw", "mse_cal", "NoisyNull_MSE_Change", "mse"),
        ("l2_norm_raw", "l2_norm_cal", "NoisyNull_L2Norm_Change", "l2_norm"),
    ]:
        diff_m, diff_med, ci_lo, ci_hi = bootstrap_ci_diff(nn_sub[col_cal].values, nn_sub[col_raw].values, n_boot=1000)
        pval = safe_wilcoxon(nn_sub[col_cal].values, nn_sub[col_raw].values)
        stat_rows.append({
            "comparison": lbl,
            "metric": m_lbl,
            "n_units": int(len(nn_sub)),
            "mean_diff": round(diff_m, 4),
            "median_diff": round(diff_med, 4),
            "boot_ci_95_lo": round(ci_lo, 4),
            "boot_ci_95_hi": round(ci_hi, 4),
            "wilcoxon_p": pval,
        })

    non_abs = safety_df[safety_df["dataset"] != "GSE205506_CRC"]
    diff_m, diff_med, ci_lo, ci_hi = bootstrap_ci_diff(non_abs["spearman_cal"].values, non_abs["spearman_raw"].values, n_boot=1000)
    pval = safe_wilcoxon(non_abs["spearman_cal"].values, non_abs["spearman_raw"].values)
    stat_rows.append({
        "comparison": "Calibration_Spearman_Change_NonAbstained",
        "metric": "spearman_r",
        "n_units": int(len(non_abs)),
        "mean_diff": round(diff_m, 4),
        "median_diff": round(diff_med, 4),
        "boot_ci_95_lo": round(ci_lo, 4),
        "boot_ci_95_hi": round(ci_hi, 4),
        "wilcoxon_p": pval,
    })

    # KOLF2.1J gene-level aggregation (40 units -> 31 unique target genes)
    k_cg = bench_df[(bench_df["dataset"] == "KOLF2.1J_CRISPRi") & (bench_df["model"] == "CellGemma")].copy()
    k_ms = bench_df[(bench_df["dataset"] == "KOLF2.1J_CRISPRi") & (bench_df["model"] == "Mean_Shift")].copy()
    k_cg["gene"] = k_cg["unit_id"].str.split("_").str[0].str.upper()
    k_ms["gene"] = k_ms["unit_id"].str.split("_").str[0].str.upper()
    k_cg_g = k_cg.groupby("gene")["spearman_r"].mean()
    k_ms_g = k_ms.groupby("gene")["spearman_r"].mean()
    common_g = k_cg_g.index.intersection(k_ms_g.index)
    diff_m, diff_med, ci_lo, ci_hi = bootstrap_ci_diff(k_cg_g.loc[common_g].values, k_ms_g.loc[common_g].values, n_boot=1000)
    pval = safe_wilcoxon(k_cg_g.loc[common_g].values, k_ms_g.loc[common_g].values)
    stat_rows.append({
        "comparison": "KOLF21J_GeneLevel_CellGemma_vs_Mean_Shift",
        "metric": "spearman_r",
        "n_units": int(len(common_g)),
        "mean_diff": round(diff_m, 4),
        "median_diff": round(diff_med, 4),
        "boot_ci_95_lo": round(ci_lo, 4),
        "boot_ci_95_hi": round(ci_hi, 4),
        "wilcoxon_p": pval,
    })

    # Prompt ablation paired stats (Condition vs Standard, exact medians & exact p-values)
    std_a = abl_df[abl_df["condition"] == "Standard"].set_index(["dataset", "unit_id"])
    for cond in ["Masked", "Permuted"]:
        b_a = abl_df[abl_df["condition"] == cond].set_index(["dataset", "unit_id"])
        common = std_a.index.intersection(b_a.index)
        for metric in ["spearman_r", "direction_acc_top100", "stage1_spearman_r", "stage1_direction_acc_top100"]:
            a = b_a.loc[common, metric].values
            b = std_a.loc[common, metric].values
            diff_m, diff_med, ci_lo, ci_hi = bootstrap_ci_diff(a, b, n_boot=1000)
            pval = safe_wilcoxon(a, b)
            stat_rows.append({
                "comparison": f"{cond}_minus_Standard",
                "metric": metric,
                "n_units": int(len(common)),
                "mean_diff": round(diff_m, 4),
                "median_diff": round(diff_med, 4),
                "boot_ci_95_lo": round(ci_lo, 4),
                "boot_ci_95_hi": round(ci_hi, 4),
                "wilcoxon_p": pval,
            })

    stat_df = pd.DataFrame(stat_rows)
    _, fdrs, _, _ = multipletests(stat_df["wilcoxon_p"].values, method="fdr_bh")
    stat_df["fdr_bh"] = fdrs
    stat_df["wilcoxon_p_fmt"] = stat_df["wilcoxon_p"].map(fmt_pval)
    stat_df["fdr_bh_fmt"] = stat_df["fdr_bh"].map(fmt_pval)

    # 5. Additional mechanistic audits for gate4_stats_report.json
    # 5a. GSE292402 T1 Baseline (AM040/AM041) vs T2 Trametinib (AM044/AM045)
    gse_sub = bench_with_priors[bench_with_priors["dataset"] == "GSE292402_Drug"].copy()
    gse_sub["subgroup"] = gse_sub["unit_id"].map(
        lambda x: "T1_Baseline_AM040_AM041" if "T1" in x else "T2_Trametinib_AM044_AM045"
    )
    gse_t1_t2 = (
        gse_sub.groupby(["subgroup", "model"], as_index=False)[
            ["spearman_r", "pearson_r", "mse", "direction_acc_top100", "precision_at_20", "auroc_top100", "pred_l2_norm"]
        ]
        .mean()
        .round(4)
        .to_dict(orient="records")
    )

    # 5b. Mean_Global_Prior win/loss vs CellGemma
    mgp_b = bench_with_priors[bench_with_priors["model"] == "Mean_Global_Prior"].set_index(["dataset", "unit_id"])
    cg_b = bench_with_priors[bench_with_priors["model"] == "CellGemma"].set_index(["dataset", "unit_id"])
    diff_all = cg_b.loc[mgp_b.index, "spearman_r"] - mgp_b["spearman_r"]
    kc_idx = bench_with_priors[
        (bench_with_priors["dataset"] == "KOLF2.1J_CRISPRi")
        & (bench_with_priors["tier"] == "Clean")
        & (bench_with_priors["model"] == "Mean_Global_Prior")
    ].set_index(["dataset", "unit_id"]).index
    diff_kc = cg_b.loc[kc_idx, "spearman_r"] - mgp_b.loc[kc_idx, "spearman_r"]
    mgp_audit = {
        "overall_63_units": {
            "mean_global_prior_spearman": round(float(mgp_b["spearman_r"].mean()), 4),
            "mean_global_prior_dir_acc": round(float(mgp_b["direction_acc_top100"].mean()), 2),
            "mean_global_prior_auroc": round(float(mgp_b["auroc_top100"].mean()), 4),
            "mean_global_prior_mse": round(float(mgp_b["mse"].mean()), 4),
            "cellgemma_wins": int((diff_all > 0).sum()),
            "cellgemma_losses": int((diff_all < 0).sum()),
            "ties": int((diff_all == 0).sum()),
            "mean_diff_spearman": round(float(diff_all.mean()), 4),
            "median_diff_spearman": round(float(diff_all.median()), 4),
            "wilcoxon_p": float(wilcoxon(diff_all).pvalue),
        },
        "clean_kolf21j_16_units": {
            "cellgemma_spearman": round(float(cg_b.loc[kc_idx, "spearman_r"].mean()), 4),
            "mean_global_prior_spearman": round(float(mgp_b.loc[kc_idx, "spearman_r"].mean()), 4),
            "cellgemma_wins": int((diff_kc > 0).sum()),
            "cellgemma_losses": int((diff_kc < 0).sum()),
            "wilcoxon_p": float(wilcoxon(diff_kc).pvalue),
        },
    }

    # 5c. Regression-to-the-mean & 1-feature Ridge/LightGBM
    f1_rows = []
    for ds_name in sorted(set(m["dataset"] for m in units_meta)):
        idxs = [i for i, m in enumerate(units_meta) if m["dataset"] == ds_name]
        Y_obs = np.stack([obs_list[i].astype(float) for i in idxs])
        X_ctrl = np.stack([ctrl_list[i].astype(float) for i in idxs])
        r1_preds = np.zeros_like(Y_obs)
        l1_preds = np.zeros_like(Y_obs)
        kf = KFold(n_splits=min(5, len(idxs)), shuffle=True, random_state=SEED)
        for tr, te in kf.split(X_ctrl):
            ms_vec = Y_obs[tr].mean(axis=0)
            X_g_tr = X_ctrl[tr].mean(axis=0).reshape(-1, 1)
            r_mod = Ridge(alpha=10.0).fit(X_g_tr, ms_vec)
            l_mod = LGBMRegressor(n_estimators=100, random_state=SEED, verbose=-1).fit(X_g_tr, ms_vec)
            for ti in te:
                X_g_te = X_ctrl[ti].reshape(-1, 1)
                r1_preds[ti] = r_mod.predict(X_g_te)
                l1_preds[ti] = l_mod.predict(X_g_te)
        for k, orig_i in enumerate(idxs):
            m = units_meta[orig_i]
            for mn, pv in [("Ridge_1feat", r1_preds[k]), ("LightGBM_1feat", l1_preds[k])]:
                met = compute_unit_metrics(Y_obs[k], pv)
                f1_rows.append({"dataset": ds_name, "unit_id": m["unit_id"], "tier": m["tier"], "model": mn, **met})
    f1_df = pd.DataFrame(f1_rows)
    rtm_summary = (
        extra_bench_df[extra_bench_df["model"] == "Baseline_RegressionToMean"]
        .groupby(["dataset", "tier"], as_index=False)[["spearman_r", "mse", "direction_acc_top100", "auroc_top100"]]
        .mean()
        .round(4)
        .to_dict(orient="records")
    )
    f1_summary = (
        f1_df.groupby(["dataset", "tier", "model"], as_index=False)[["spearman_r", "mse", "direction_acc_top100", "auroc_top100"]]
        .mean()
        .round(4)
        .to_dict(orient="records")
    )

    # 5d. KOLF2.1J 31-gene GroupKFold & NTC-sharing correlation
    k_idxs = [i for i, m in enumerate(units_meta) if m["dataset"] == "KOLF2.1J_CRISPRi"]
    k_genes = [units_meta[i]["unit_id"].split("_")[0].upper() for i in k_idxs]
    Y_k = np.stack([obs_list[i].astype(float) for i in k_idxs])
    X_k = np.stack([ctrl_list[i].astype(float) for i in k_idxs])
    mv_k = mean_vec_list[k_idxs[0]].astype(float)
    tiers_k = [units_meta[i]["tier"] for i in k_idxs]
    clean_mean_obs = Y_k[[j for j, t in enumerate(tiers_k) if t == "Clean"]].mean(axis=0)
    noisy_mean_obs = Y_k[[j for j, t in enumerate(tiers_k) if t == "Noisy_Null"]].mean(axis=0)

    gkf = GroupKFold(n_splits=5)
    ms_gkf, r_gkf, l_gkf = np.zeros_like(Y_k), np.zeros_like(Y_k), np.zeros_like(Y_k)
    for tr, te in gkf.split(X_k, Y_k, groups=k_genes):
        ms_vec = Y_k[tr].mean(axis=0)
        ms_gkf[te] = ms_vec
        X_g_tr = np.column_stack([X_k[tr].mean(axis=0), mv_k])
        r_mod = Ridge(alpha=10.0).fit(X_g_tr, ms_vec)
        l_mod = LGBMRegressor(n_estimators=100, random_state=SEED, verbose=-1).fit(X_g_tr, ms_vec)
        for ti in te:
            X_g_te = np.column_stack([X_k[ti], mv_k])
            r_gkf[ti] = r_mod.predict(X_g_te)
            l_gkf[ti] = l_mod.predict(X_g_te)
    gkf_rows = []
    for j, orig_i in enumerate(k_idxs):
        m = units_meta[orig_i]
        for mn, pv in [("Mean_Shift_GKF", ms_gkf[j]), ("Ridge_GKF", r_gkf[j]), ("LightGBM_GKF", l_gkf[j])]:
            met = compute_unit_metrics(Y_k[j], pv)
            gkf_rows.append({"tier": m["tier"], "unit_id": m["unit_id"], "model": mn, **met})
    gkf_summary = (
        pd.DataFrame(gkf_rows)
        .groupby(["tier", "model"], as_index=False)[["spearman_r", "mse", "direction_acc_top100", "auroc_top100"]]
        .mean()
        .round(4)
        .to_dict(orient="records")
    )

    # 6. Export Tables 1-4 & Table S1 (.csv + .xlsx)
    table1 = qc_df.copy()
    table2 = bench_with_priors.groupby(["dataset", "tier", "model"], as_index=False)[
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
            "spearman_raw", "spearman_cal", "mse_raw", "mse_cal", "l2_norm_raw", "l2_norm_cal",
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

    from excel_table_formatter import format_all_gate4_xlsx
    format_all_gate4_xlsx(OUT_DIR)

    summary_json = {
        "table1_qc": table1.to_dict(orient="records"),
        "table2_summary": table2.to_dict(orient="records"),
        "table3_summary": table3.to_dict(orient="records"),
        "table4_summary": table4.to_dict(orient="records"),
        "paired_stats": stat_df.to_dict(orient="records"),
        "mode_collapse": col_df.to_dict(orient="records"),
        "gse292402_t1_vs_t2": gse_t1_t2,
        "mean_global_prior_audit": mgp_audit,
        "regression_to_mean_baseline": rtm_summary,
        "one_feature_ctrl_models": f1_summary,
        "kolf21j_gene_level_and_ntc_sharing": {
            "n_units": len(k_idxs),
            "n_unique_target_genes": len(set(k_genes)),
            "max_ntc_ctrl_diff": float(max(np.max(np.abs(X_k[j] - X_k[0])) for j in range(len(k_idxs)))),
            "clean_vs_noisy_null_mean_obs_delta_spearman": round(float(spearmanr(clean_mean_obs, noisy_mean_obs).statistic), 4),
            "clean_vs_noisy_null_mean_obs_delta_pearson": round(float(pearsonr(clean_mean_obs, noisy_mean_obs).statistic), 4),
            "group_kfold_by_target_gene": gkf_summary,
        },
        "gate3b_permuted_mechanistic_note": (
            "In gate3b_masked_permuted_raw.csv (Kaggle GPU run), Permuted shuffled gene labels in the Stage-1 prompt, "
            "causing Stage-1 Spearman r to collapse toward zero, while Stage-2 reconstruction used the unpermuted "
            "Mean_Global_Prior baseline, demonstrating that Stage-2 performance is anchored to the static Mean_Global_Prior. "
            "src/03_gate3b_text_leakage_mode_collapse.py has been updated to also permute ctrl_used/base_used in future runs."
        ),
    }
    with open(OUT_DIR / "gate4_stats_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    log_msg("=== GATE 4 CANONICAL AUDIT COMPLETE ===")


if __name__ == "__main__":
    main()
