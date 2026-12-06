"""
Canonical Single-Cell Quality Control, Scrublet Doublet Removal, HGNC Harmonization,
and Perturbation Signal Stratification Across Five Out-of-Distribution Cohorts (GATE 1 and GATE 2).
"""

import gc
import json
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests
import scanpy as sc
import scrublet as scr
from scipy import sparse

sc.settings.verbosity = 1
SEED = 42
np.random.seed(SEED)

IN_DIR = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
CKPT_DIR = WORK_DIR / "checkpoint_gate1_2"
TMP_DIR = WORK_DIR / "_staging"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

def log_msg(msg: str) -> None:
    print(f"[GATE1-2] {msg}", flush=True)

def download_file(url: str, dest: Path, timeout: int = 600) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log_msg(f"Downloading {dest.name} ...")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest

def load_hgnc_maps() -> tuple[dict[str, str], dict[str, str], set[str]]:
    hgnc_path = TMP_DIR / "hgnc_complete_set.txt"
    url = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
    download_file(url, hgnc_path, timeout=180)
    df = pd.read_csv(hgnc_path, sep="\t", low_memory=False, usecols=[
        "symbol", "ensembl_gene_id", "prev_symbol", "alias_symbol"
    ])
    hgnc_path.unlink(missing_ok=True)
    df = df.dropna(subset=["symbol"]).copy()
    df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
    approved_set = set(df["symbol"])
    ensg_to_sym, alias_to_sym = {}, {}
    for _, row in df.iterrows():
        sym = row["symbol"]
        ensg = row.get("ensembl_gene_id")
        if pd.notna(ensg) and str(ensg).startswith("ENSG"):
            ensg_to_sym[str(ensg).split(".")[0].upper().strip()] = sym
        for col in ("prev_symbol", "alias_symbol"):
            val = row.get(col)
            if pd.notna(val):
                for item in str(val).split("|"):
                    item_u = item.strip().strip('"').upper()
                    if item_u and item_u not in approved_set and item_u not in alias_to_sym:
                        alias_to_sym[item_u] = sym
    return ensg_to_sym, alias_to_sym, approved_set

def standardize_hgnc_var(adata: ad.AnnData, ensg_to_sym, alias_to_sym, approved_set, cellgemma_vocab: set[str]) -> ad.AnnData:
    raw_names = adata.var_names.astype(str).tolist()
    if sum(x.startswith("ENSG") for x in raw_names[:100]) > 50:
        for col in ["feature_name", "gene_symbols", "gene_symbol", "symbol", "gene_short_name", "name"]:
            if col in adata.var.columns:
                cand = adata.var[col].astype(str).tolist()
                if sum(not x.startswith("ENSG") for x in cand[:100]) > 50:
                    raw_names = cand
                    break
    mapped, keep_mask = [], []
    for g in raw_names:
        gu = str(g).strip().upper()
        if gu.startswith("ENSG"):
            sym = ensg_to_sym.get(gu.split(".")[0], "")
        elif gu in approved_set:
            sym = gu
        elif gu in alias_to_sym:
            sym = alias_to_sym[gu]
        else:
            sym = ""
        mapped.append(sym)
        keep_mask.append(bool(sym))

    keep_idx = np.where(keep_mask)[0]
    adata = adata[:, keep_idx].copy()
    adata.var["hgnc_symbol"] = [mapped[i] for i in keep_idx]
    if adata.var["hgnc_symbol"].duplicated().any():
        totals = np.asarray(adata.X.sum(axis=0)).ravel()
        adata.var["_tot"] = totals
        adata.var["_idx"] = np.arange(adata.n_vars)
        best_idx = (
            adata.var.sort_values("_tot", ascending=False)
            .drop_duplicates("hgnc_symbol")["_idx"]
            .sort_values()
            .values
        )
        adata = adata[:, best_idx].copy()
    adata.var_names = adata.var["hgnc_symbol"].astype(str).values
    adata.var_names_make_unique()
    adata.var["in_cellgemma_vocab"] = adata.var_names.isin(cellgemma_vocab)
    for drop_col in ["_tot", "_idx"]:
        if drop_col in adata.var.columns:
            del adata.var[drop_col]
    return adata

def audit_patient_cohorts() -> tuple[pd.DataFrame, dict]:
    pt_rows = []
    pt_summary = {}
    for fname, ds_name in [("gse165897_hgsoc.h5ad", "GSE165897_HGSOC"), ("gse205506_crc.h5ad", "GSE205506_CRC")]:
        matches = list(IN_DIR.rglob(fname))
        if not matches:
            continue
        ad_p = ad.read_h5ad(matches[0], backed="r")
        obs = ad_p.obs.copy()
        ad_p.file.close()
        n_paired = 0
        for pt, sub in obs.groupby("patient_id"):
            tp = sub["timepoint"].astype(str).str.lower()
            n_pre = int((tp.str.contains("pre") | tp.str.contains("naive") | tp.str.contains("before")).sum())
            n_post = int((tp.str.contains("post") | tp.str.contains("after") | tp.str.contains("treat") | tp.str.contains("nact")).sum())
            is_paired = (n_pre > 0) and (n_post > 0)
            if is_paired:
                n_paired += 1
            pt_rows.append({
                "dataset": ds_name,
                "patient_id": str(pt),
                "n_pre": n_pre,
                "n_post": n_post,
                "n_total": int(len(sub)),
                "is_paired_pre_post": is_paired,
                "raw_timepoints": json.dumps(sub["timepoint"].astype(str).value_counts().to_dict()),
            })
        pt_summary[ds_name] = {
            "total_patients": int(obs["patient_id"].nunique()),
            "paired_pre_post_patients": n_paired,
            "total_cells": int(len(obs)),
        }
        log_msg(f"[{ds_name}] Patients: {pt_summary[ds_name]}")
    return pd.DataFrame(pt_rows), pt_summary

def audit_tabula_sapiens() -> tuple[pd.DataFrame, dict]:
    matches = list(IN_DIR.rglob("tabula_sapiens_healthy.h5ad"))
    if not matches:
        return pd.DataFrame(), {}
    ad_ts = ad.read_h5ad(matches[0], backed="r")
    obs = ad_ts.obs.copy()
    ad_ts.file.close()
    organ_counts = obs["organ_group"].astype(str).value_counts().to_dict() if "organ_group" in obs.columns else {}
    tissue_counts = obs["tissue"].astype(str).value_counts().to_dict() if "tissue" in obs.columns else {}
    rows = [{"organ_group": k, "n_cells": int(v)} for k, v in organ_counts.items()]
    log_msg(f"[Tabula_Sapiens_Healthy] Organ counts: {organ_counts}")
    log_msg(f"[Tabula_Sapiens_Healthy] Tissue counts: {tissue_counts}")
    return pd.DataFrame(rows), {"organ_counts": {k: int(v) for k, v in organ_counts.items()}, "tissue_counts": {k: int(v) for k, v in tissue_counts.items()}}

def main() -> None:
    vocab_files = list(IN_DIR.rglob("cellgemma_vocab.json"))
    with open(vocab_files[0], encoding="utf-8") as f:
        cellgemma_vocab = set(json.load(f))

    for h5 in IN_DIR.rglob("*.h5ad"):
        dest = CKPT_DIR / h5.name
        if not dest.exists():
            shutil.copy2(h5, dest)
    shutil.copy2(vocab_files[0], CKPT_DIR / "cellgemma_vocab.json")

    prev_qc = pd.read_csv(list(IN_DIR.rglob("gate1_qc_summary.csv"))[0])
    prev_strat = pd.read_csv(list(IN_DIR.rglob("gate2_perturbation_stratification.csv"))[0])

    pt_df, pt_summary = audit_patient_cohorts()

    ts_df, ts_summary = audit_tabula_sapiens()

    ensg_to_sym, alias_to_sym, approved_set = load_hgnc_maps()
    r = requests.get("https://api.figshare.com/v2/articles/27261219/files", timeout=60)
    r.raise_for_status()
    files = r.json()
    strong_f = next(f for f in files if f["name"] == "KOLF_Chromatin_Modifiers_Strong_Perturbations.h5ad")
    qc_f = next(f for f in files if f["name"] == "KOLF_Chromatin_Modifiers_QC_Filtered.h5ad")

    parts = []
    rng = np.random.default_rng(SEED)
    for tag, f_info, max_perts, min_cells, max_cells in [
        ("Strong", strong_f, 100, 50, 120),
        ("QC_Filtered", qc_f, 100, 30, 80),
    ]:
        local_p = download_file(f_info["download_url"], TMP_DIR / f_info["name"], timeout=600)
        ad_b = ad.read_h5ad(local_p, backed="r")
        obs = ad_b.obs.copy()
        pert_col = next(
            (c for c in ["gene", "target_gene", "perturbation", "gene_target", "target", "guide_identity"] if c in obs.columns),
            obs.columns[0],
        )
        vals = obs[pert_col].astype(str)
        ntc_cands = [v for v in vals.unique() if any(k in v.lower() for k in ["non-target", "nontarget", "ntc", "ctrl", "control", "safe"])]
        ntc_label = ntc_cands[0] if ntc_cands else vals.value_counts().index[0]

        counts = vals.value_counts()
        valid_perts = [p for p, c in counts.items() if p != ntc_label and c >= min_cells]
        if tag == "QC_Filtered" and parts:
            existing = set(parts[0].obs["perturbation_id"].unique())
            valid_perts = [p for p in valid_perts if p not in existing]

        chosen_perts = list(rng.choice(valid_perts, size=min(max_perts, len(valid_perts)), replace=False))
        idx_list = []
        if tag == "Strong" or not parts:
            ntc_idx = np.where(vals == ntc_label)[0]
            if len(ntc_idx) > 3000:
                ntc_idx = rng.choice(ntc_idx, size=3000, replace=False)
            idx_list.append(ntc_idx)

        for p in chosen_perts:
            p_idx = np.where(vals == p)[0]
            if len(p_idx) > max_cells:
                p_idx = rng.choice(p_idx, size=max_cells, replace=False)
            idx_list.append(p_idx)

        sel_idx = np.sort(np.concatenate(idx_list))
        ad_sub = ad_b[sel_idx].to_memory()
        ad_b.file.close()
        local_p.unlink(missing_ok=True)
        ad_sub.obs["perturbation_id"] = np.where(
            ad_sub.obs[pert_col].astype(str) == ntc_label, "NTC", ad_sub.obs[pert_col].astype(str)
        )
        ad_sub.obs["source_file"] = tag
        parts.append(ad_sub)

    adata = ad.concat(parts, join="inner", merge="same")
    adata.obs_names_make_unique()
    del parts
    gc.collect()

    adata = standardize_hgnc_var(adata, ensg_to_sym, alias_to_sym, approved_set, cellgemma_vocab)
    n_raw = int(adata.n_obs)
    if not sparse.issparse(adata.X):
        adata.X = sparse.csr_matrix(adata.X)
    else:
        adata.X = adata.X.tocsr()
    adata.layers["counts"] = adata.X.copy()
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

    qc_mask = (
        (adata.obs["n_genes_by_counts"] >= 200)
        & (adata.obs["n_genes_by_counts"] <= 10000)
        & (adata.obs["pct_counts_mt"] < 15.0)
    )
    adata = adata[qc_mask].copy()
    n_after_qc = int(adata.n_obs)

    doublet_flags = np.zeros(adata.n_obs, dtype=bool)
    for b in adata.obs["source_file"].unique():
        idx = np.where(adata.obs["source_file"].values == b)[0]
        if len(idx) >= 100:
            try:
                scrub = scr.Scrublet(adata.X[idx], expected_doublet_rate=0.06)
                _, preds = scrub.scrub_doublets(verbose=False)
                if preds is not None:
                    doublet_flags[idx] = preds.astype(bool)
            except Exception:
                pass
    n_doublets = int(doublet_flags.sum())
    adata = adata[~doublet_flags].copy()
    n_final = int(adata.n_obs)

    kolf_qc = pd.DataFrame([{
        "dataset": "KOLF2.1J_CRISPRi_Chromatin",
        "n_cells_raw": n_raw,
        "n_cells_after_qc": n_after_qc,
        "n_doublets_removed": n_doublets,
        "n_cells_final": n_final,
        "n_genes_hgnc": int(adata.n_vars),
        "n_genes_in_cellgemma_vocab": int(adata.var["in_cellgemma_vocab"].sum()),
        "median_umi_final": float(np.median(adata.obs["total_counts"])),
        "median_genes_final": float(np.median(adata.obs["n_genes_by_counts"])),
    }])
    log_msg(f"KOLF2.1J (<=10,000 genes) QC: {n_raw} -> {n_after_qc} -> {n_final} (-{n_doublets} doublets)")

    # GATE 2 Stratification on KOLF2.1J
    ad_norm = adata.copy()
    sc.pp.normalize_total(ad_norm, target_sum=1e4)
    sc.pp.log1p(ad_norm)
    expr_frac = np.asarray((ad_norm.X > 0).mean(axis=0)).ravel()
    ad_test = ad_norm[:, expr_frac >= 0.05].copy()
    sc.tl.rank_genes_groups(ad_test, groupby="perturbation_id", reference="NTC", method="wilcoxon", n_genes=ad_test.n_vars)
    rgg = ad_test.uns["rank_genes_groups"]

    ctrl_raw = adata[adata.obs["perturbation_id"] == "NTC"]
    n_ctrl = int(ctrl_raw.n_obs)
    var_upper = {g.upper(): i for i, g in enumerate(adata.var_names)}
    strat_rows = []
    for p in [x for x in adata.obs["perturbation_id"].unique() if x != "NTC"]:
        p_mask = adata.obs["perturbation_id"] == p
        n_cells = int(p_mask.sum())
        med_umi = float(np.median(adata.obs.loc[p_mask, "total_counts"])) if n_cells > 0 else 0.0
        kd_pct = np.nan
        tg = str(p).upper().split("_")[0].split("-")[0]
        if tg in var_upper:
            gi = var_upper[tg]
            cm = float(np.asarray(ctrl_raw.X[:, gi].mean()).ravel()[0])
            pm = float(np.asarray(adata[p_mask].X[:, gi].mean()).ravel()[0])
            if cm > 0:
                kd_pct = (cm - pm) / cm * 100.0
        n_degs = int(np.sum(np.asarray(rgg["pvals_adj"][p], dtype=float) < 0.05)) if p in rgg["pvals_adj"].dtype.names else 0
        if n_cells < 30:
            tier = "Excluded_LowCells"
        elif n_cells >= 50 and med_umi >= 1500 and (pd.notna(kd_pct) and kd_pct >= 50.0) and n_degs >= 20:
            tier = "Clean"
        elif (30 <= n_cells < 50) or (pd.notna(kd_pct) and kd_pct < 20.0) or n_degs < 5:
            tier = "Noisy_Null"
        else:
            tier = "Intermediate"
        strat_rows.append({
            "dataset": "KOLF2.1J_CRISPRi_Chromatin",
            "perturbation_id": p,
            "n_cells": n_cells,
            "n_ctrl_cells": n_ctrl,
            "median_umi": round(med_umi, 1),
            "on_target_kd_pct": round(kd_pct, 2) if pd.notna(kd_pct) else np.nan,
            "n_degs_fdr05": n_degs,
            "quality_tier": tier,
        })

    kolf_strat = pd.DataFrame(strat_rows)
    tier_map = kolf_strat.set_index("perturbation_id")["quality_tier"].to_dict()
    adata.obs["quality_tier"] = adata.obs["perturbation_id"].map(lambda x: "Control" if x == "NTC" else tier_map.get(x, "Unknown"))
    adata.write_h5ad(CKPT_DIR / "kolf21j_crispri.h5ad", compression="gzip")

    all_qc = pd.concat([kolf_qc, prev_qc], ignore_index=True)
    all_strat = pd.concat([kolf_strat, prev_strat], ignore_index=True)
    for out_base in [WORK_DIR, CKPT_DIR]:
        all_qc.to_csv(out_base / "gate1_qc_summary.csv", index=False)
        all_strat.to_csv(out_base / "gate2_perturbation_stratification.csv", index=False)
        pt_df.to_csv(out_base / "gate2_patient_cohort_summary.csv", index=False)
        ts_df.to_csv(out_base / "gate2_tabula_sapiens_organs.csv", index=False)

    strat_counts = all_strat.groupby(["dataset", "quality_tier"]).size().to_dict()
    report = {
        "cellgemma_vocab_size": len(cellgemma_vocab),
        "checkpoint_files": sorted([f"{p.name} ({p.stat().st_size/1e6:.1f} MB)" for p in CKPT_DIR.glob("*")]),
        "qc_summary": all_qc.to_dict(orient="records"),
        "stratification_counts": {f"{k[0]}__{k[1]}": int(v) for k, v in strat_counts.items()},
        "patient_cohort_coverage": pt_summary,
        "tabula_sapiens_coverage": ts_summary,
    }
    with open(WORK_DIR / "gate1_2_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    log_msg("=== PATCHED GATE 1 & GATE 2 COMPLETE ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
