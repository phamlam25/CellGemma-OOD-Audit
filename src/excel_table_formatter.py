"""
Nature Computational Science publication-grade Excel (.xlsx) formatter for Gate 4 tables.
Reads canonical .csv outputs (leaving .csv and .json untouched) and writes styled .xlsx workbooks.
"""

import math
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


COHORT_MAP = {
    "KOLF2.1J_CRISPRi_Chromatin": "KOLF2.1J (CRISPRi)",
    "KOLF2.1J_CRISPRi": "KOLF2.1J (CRISPRi)",
    "GSE292402": "KP4 (GSE292402)",
    "GSE292402_Drug": "KP4 (GSE292402)",
    "GSE165897_HGSOC": "HGSOC (GSE165897)",
    "GSE205506_CRC": "CRC (GSE205506)",
    "Tabula_Sapiens_Healthy": "Tabula Sapiens (Healthy)",
}

COHORT_ORDER = {
    "KOLF2.1J (CRISPRi)": 0,
    "KP4 (GSE292402)": 1,
    "HGSOC (GSE165897)": 2,
    "CRC (GSE205506)": 3,
    "Tabula Sapiens (Healthy)": 4,
}

TIER_MAP = {
    "Clean": "Clean",
    "Noisy_Null": "Weak / null",
    "Primary_Patient": "Primary patient",
}

TIER_ORDER = {"Clean": 0, "Weak / null": 1, "Primary patient": 2}

MODEL_MAP = {
    "CellGemma": "CellGemma (two-stage)",
    "CellGemma_Stage1": "CellGemma (Stage 1)",
    "Mean_Global_Prior": "Mean global prior",
    "Mean_Shift": "Population mean-shift",
    "Geneformer": "Geneformer",
    "LightGBM": "LightGBM",
    "Ridge": "Ridge",
    "Baseline_RegressionToMean": "Regression-to-mean",
    "Zero_change": "Zero-change",
}

MODEL_ORDER = {
    "CellGemma (two-stage)": 0,
    "CellGemma (Stage 1)": 1,
    "Mean global prior": 2,
    "Population mean-shift": 3,
    "Geneformer": 4,
    "LightGBM": 5,
    "Ridge": 6,
    "Regression-to-mean": 7,
    "Zero-change": 8,
}

UNIT_COUNTS = {
    ("KOLF2.1J (CRISPRi)", "Clean"): 16,
    ("KOLF2.1J (CRISPRi)", "Weak / null"): 24,
    ("KP4 (GSE292402)", "Clean"): 4,
    ("HGSOC (GSE165897)", "Primary patient"): 11,
    ("CRC (GSE205506)", "Primary patient"): 8,
}

COHORT_UNIT_TOTALS = {
    "KOLF2.1J (CRISPRi)": 16,
    "KP4 (GSE292402)": 4,
    "HGSOC (GSE165897)": 11,
    "CRC (GSE205506)": 8,
}

COMP_MAP = {
    "CellGemma_vs_Zero_change": "CellGemma vs Zero-change",
    "CellGemma_vs_Mean_Shift": "CellGemma vs Population mean-shift",
    "CellGemma_vs_Ridge": "CellGemma vs Ridge",
    "CellGemma_vs_LightGBM": "CellGemma vs LightGBM",
    "CellGemma_vs_Geneformer": "CellGemma vs Geneformer",
    "CellGemma_vs_CellGemma_Stage1": "CellGemma (two-stage) vs Stage 1",
    "CellGemma_vs_Mean_Global_Prior": "CellGemma vs Mean global prior",
    "Calibration_MSE_Change": "Calibration: MSE change (Cal. minus Raw)",
    "Calibration_OffTumorTop50_HeldOut_Change": "Calibration: Held-out normal-tissue Top-50 overlap (Cal. minus Raw)",
    "Calibration_L2Norm_Change": "Calibration: Predicted L2 norm (Cal. minus Raw)",
    "Calibration_Spearman_Change": "Calibration: Spearman r (Cal. minus Raw)",
    "NoisyNull_MSE_Change": "Weak / null calibration: MSE change (Cal. minus Raw)",
    "NoisyNull_L2Norm_Change": "Weak / null calibration: Predicted L2 norm (Cal. minus Raw)",
    "Calibration_Spearman_Change_NonAbstained": "Calibration (non-abstained): Spearman r (Cal. minus Raw)",
    "KOLF21J_GeneLevel_CellGemma_vs_Mean_Shift": "KOLF2.1J gene-level: CellGemma vs Population mean-shift",
    "Masked_minus_Standard": "Prompt ablation: Masked minus Standard",
    "Permuted_minus_Standard": "Prompt ablation: Permuted minus Standard",
}

METRIC_MAP = {
    "spearman_r": ("Spearman r", "r"),
    "mse": ("MSE", "log1p^2"),
    "direction_acc_top100": ("Top-100 direction accuracy", "pp"),
    "off_tumor_top50_pct": ("Normal-tissue Top-50 overlap", "pp"),
    "l2_norm": ("Predicted L2 norm", "log1p"),
    "stage1_spearman_r": ("Stage-1 Spearman r", "r"),
    "stage1_direction_acc_top100": ("Stage-1 Top-100 direction accuracy", "pp"),
}


def _configure_print_and_heights(ws, col_widths: dict[int, float], start_data_row: int, end_data_row: int, foot_row: int) -> None:
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_LETTER
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    for r_idx in range(start_data_row, end_data_row + 1):
        max_lines = 1
        for c_idx, width in col_widths.items():
            val = ws.cell(row=r_idx, column=c_idx).value
            if val is not None:
                s = str(val)
                eff_w = max(width - 2, 8)
                lines = sum(max(1, math.ceil(len(part) / eff_w)) for part in s.split("\n"))
                max_lines = max(max_lines, lines)
        ws.row_dimensions[r_idx].height = max(18, max_lines * 14 + 4)

    foot_val = ws.cell(row=foot_row, column=1).value
    if foot_val:
        total_w = sum(col_widths.values())
        eff_total_w = max(total_w - 4, 40)
        foot_lines = sum(max(1, math.ceil(len(part) / eff_total_w)) for part in str(foot_val).split("\n"))
        ws.row_dimensions[foot_row].height = max(36, foot_lines * 13 + 8)


def _style_and_write_sheet(
    ws,
    title: str,
    df: pd.DataFrame,
    headers: list[str],
    formats: dict[str, str],
    right_cols: set[str],
    footnote: str,
    row_formats: dict[tuple[int, str], str] | None = None,
) -> None:
    n_cols = len(headers)
    thin = Side(border_style="thin", color="CBD5E1")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

    # Title row (Row 1)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    t_cell = ws.cell(row=1, column=1, value=title)
    t_cell.font = Font(name="Calibri", size=11, bold=True, color="0F172A")
    t_cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 26

    # Header row (Row 2)
    for c_idx, h_txt in enumerate(headers, start=1):
        cell = ws.cell(row=2, column=c_idx, value=h_txt)
        cell.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_cell
    ws.row_dimensions[2].height = 30

    cols = list(df.columns)
    for r_offset, (_, row) in enumerate(df.iterrows()):
        r_idx = 3 + r_offset
        for c_idx, col in enumerate(cols, start=1):
            val = row[col]
            if pd.isna(val):
                val_out = "NA"
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                val_out = float(val) if not isinstance(val, int) else int(val)
            else:
                val_out = str(val)
            cell = ws.cell(row=r_idx, column=c_idx, value=val_out)
            cell.font = Font(name="Calibri", size=10, color="0F172A")
            cell.border = border_cell
            if r_offset % 2 == 1:
                cell.fill = zebra_fill
            fmt = (row_formats or {}).get((r_offset, col), formats.get(col))
            if fmt and isinstance(val_out, (int, float)):
                cell.number_format = fmt
                cell.alignment = Alignment(horizontal="right", vertical="center", wrap_text=True)
            elif col in right_cols or isinstance(val_out, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center", wrap_text=True)
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    foot_row = 3 + len(df) + 1
    ws.merge_cells(start_row=foot_row, start_column=1, end_row=foot_row, end_column=n_cols)
    f_cell = ws.cell(row=foot_row, column=1, value=footnote)
    f_cell.font = Font(name="Calibri", size=9, italic=True, color="334155")
    f_cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

    col_widths: dict[int, float] = {}
    for c_idx, (col, h_txt) in enumerate(zip(cols, headers), start=1):
        h_len = len(h_txt)
        d_lens = [len(str(v)) if not pd.isna(v) else 2 for v in df[col]]
        w = min(max(max([h_len] + d_lens) + 4, 11), 46)
        ws.column_dimensions[get_column_letter(c_idx)].width = w
        col_widths[c_idx] = w

    ws.freeze_panes = "A3"
    _configure_print_and_heights(ws, col_widths, 3, 2 + len(df), foot_row)


def _format_table1(df_raw: pd.DataFrame, out_path: Path) -> None:
    df = df_raw.copy()
    df["dataset"] = df["dataset"].map(lambda x: COHORT_MAP.get(x, x))
    df["_ord"] = df["dataset"].map(lambda x: COHORT_ORDER.get(x, 99))
    df = df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    headers = [
        "Cohort",
        "Raw Cells (n)",
        "QC-Passed Cells (n)",
        "Doublets Removed (n)",
        "Final Cells (n)",
        "HGNC Genes (n)",
        "Genes in CellGemma Vocab (n)",
        "Median UMI / Cell",
        "Median Genes / Cell",
    ]
    formats = {c: "#,##0" for c in df.columns if c != "dataset"}
    footnote = (
        "Notes: Standardized Scanpy quality control (mitochondrial fraction < 15%, Scrublet doublet removal) and official HGNC symbol "
        "harmonization intersected with CellGemma's 20,357-gene vocabulary. Tabula Sapiens (Healthy) comprises normal lung, heart, liver, and kidney reference cells."
    )
    wb = Workbook()
    _style_and_write_sheet(
        wb.active,
        "Table 1. Out-of-distribution (OOD) single-cell cohort quality control, doublet removal, and HGNC alignment.",
        df,
        headers,
        formats,
        set(formats.keys()),
        footnote,
    )
    wb.active.title = "Cohort QC Summary"
    wb.save(out_path)


def _format_table2(df_raw: pd.DataFrame, out_path: Path) -> None:
    df = df_raw.copy()
    df["dataset"] = df["dataset"].map(lambda x: COHORT_MAP.get(x, x))
    df["tier"] = df["tier"].map(lambda x: TIER_MAP.get(x, x))
    df["model"] = df["model"].map(lambda x: MODEL_MAP.get(x, x))
    df.insert(2, "n_units", [UNIT_COUNTS.get((r["dataset"], r["tier"]), 0) for _, r in df.iterrows()])

    df["_c"] = df["dataset"].map(lambda x: COHORT_ORDER.get(x, 99))
    df["_t"] = df["tier"].map(lambda x: TIER_ORDER.get(x, 99))
    df["_m"] = df["model"].map(lambda x: MODEL_ORDER.get(x, 99))
    df = df.sort_values(["_c", "_t", "_m"]).drop(columns=["_c", "_t", "_m"]).reset_index(drop=True)

    headers = [
        "Cohort",
        "Quality Tier",
        "Units (n)",
        "Model / Baseline",
        "Spearman r",
        "Pearson r",
        "MSE (log1p^2)",
        "Top-100 Dir. Acc. (%)",
        "Precision@20",
        "AUROC (Top-100 DEG)",
        "Predicted L2 norm (log1p)",
    ]
    formats = {
        "n_units": "#,##0",
        "spearman_r": "0.0000",
        "pearson_r": "0.0000",
        "mse": "0.0000",
        "direction_acc_top100": "0.00",
        "precision_at_20": "0.0000",
        "auroc_top100": "0.0000",
        "pred_l2_norm": "0.0000",
    }
    footnote = (
        "Notes: Evaluates 63 independent units across KOLF2.1J (CRISPRi: 16 Clean, 24 Weak / null), KP4 (GSE292402: 4 Clean units comprising "
        "2 T1 untreated baseline AM040/AM041 and 2 T2 100 nM Trametinib AM044/AM045), HGSOC (GSE165897: 11 Primary patient), and CRC (GSE205506: 8 Primary patient). "
        "CellGemma (Stage 1) uses 2-draw 1/sqrt(r+1) rank weighting. Mean global prior = max(0, ctrl + mean_vec) - ctrl. "
        "Regression-to-mean = -(ctrl - mean(ctrl)). AUROC (Top-100 DEG) evaluates magnitude-ranking separation against top-100 observed DEGs."
    )
    wb = Workbook()
    _style_and_write_sheet(
        wb.active,
        "Supplementary Table 1. Out-of-distribution perturbation prediction benchmark across 63 evaluation units.",
        df,
        headers,
        formats,
        set(formats.keys()),
        footnote,
    )
    wb.active.title = "OOD Model Benchmark"
    wb.save(out_path)


def _format_table3(df_raw: pd.DataFrame, mode_collapse_df: pd.DataFrame | None, out_path: Path) -> None:
    df = df_raw.copy()
    df["dataset"] = df["dataset"].map(lambda x: COHORT_MAP.get(x, x))
    df.insert(1, "n_units", df["dataset"].map(lambda x: COHORT_UNIT_TOTALS.get(x, 0)))

    cond_order = {"Standard": 0, "Masked": 1, "Permuted": 2}
    df["_c"] = df["dataset"].map(lambda x: COHORT_ORDER.get(x, 99))
    df["_k"] = df["condition"].map(lambda x: cond_order.get(x, 99))
    df = df.sort_values(["_c", "_k"]).drop(columns=["_c", "_k"]).reset_index(drop=True)

    df["delta_spearman_vs_std"] = df.apply(
        lambda r: "—" if r["condition"] == "Standard" else r["delta_spearman_vs_std"], axis=1
    )
    df["delta_dir_vs_std"] = df.apply(
        lambda r: "—" if r["condition"] == "Standard" else r["delta_dir_vs_std"], axis=1
    )

    headers = [
        "Cohort",
        "Units (n)",
        "Prompt Condition",
        "Stage-2 Spearman r",
        "Stage-2 Top-100 Dir. Acc. (%)",
        "Stage-1 Spearman r",
        "Stage-1 Top-100 Dir. Acc. (%)",
        "Stage-2 Delta Spearman r vs Standard",
        "Stage-2 Delta Dir. Acc. (pp)",
    ]
    formats = {
        "n_units": "#,##0",
        "spearman_r": "0.0000",
        "direction_acc_top100": "0.00",
        "stage1_spearman_r": "0.0000",
        "stage1_direction_acc_top100": "0.00",
        "delta_spearman_vs_std": "+0.0000;-0.0000;0.0000",
        "delta_dir_vs_std": "+0.00;-0.00;0.00",
    }
    footnote = (
        "Notes: Standard rows match Supplementary Table 1 (2-draw 1/sqrt(r+1) for Stage 1). In Masked, perturbation text is replaced by "
        "'Perturbation: Masked experimental intervention'. In Permuted, Stage-1 gene symbols are randomly permuted while Stage-2 reconstruction "
        "retains the unpermuted mean global prior baseline, isolating Stage-1 collapse from Stage-2 static-prior anchoring. Reference deltas are marked '—'."
    )
    wb = Workbook()
    _style_and_write_sheet(
        wb.active,
        "Supplementary Table 2. Prompt-masking and gene-label permutation ablations across 39 Clean and Primary patient units.",
        df,
        headers,
        formats,
        set(formats.keys()),
        footnote,
    )
    wb.active.title = "Prompt Ablation"

    if mode_collapse_df is not None and len(mode_collapse_df) > 0:
        mc = mode_collapse_df.copy()
        ws2 = wb.create_sheet("Mode Collapse")
        mc_headers = [
            "Distinct Conditions (n)",
            "Global Mean Pairwise Cosine",
            "Within-Dataset Mean Cosine",
            "Median Pairwise Cosine",
            "Mean Pairwise Jaccard",
            "Token Shannon Entropy (bits)",
            "Mean Draw Self-Consistency (J_u)",
        ]
        mc_formats = {
            "n_distinct_conditions": "#,##0",
            "mean_pairwise_cosine": "0.0000",
            "within_dataset_mean_cosine": "0.0000",
            "median_pairwise_cosine": "0.0000",
            "mean_pairwise_jaccard": "0.0000",
            "token_shannon_entropy_bits": "0.0000",
            "mean_draw_self_consistency_jaccard": "0.0000",
        }
        mc_foot = (
            "Notes: Stage-1 token diversity and stochastic self-consistency (J_u) across all 39 Clean and Primary patient conditions "
            "(2-draw 1/sqrt(r+1) projection in the 20,357-gene CellGemma vocabulary)."
        )
        _style_and_write_sheet(
            ws2,
            "Supplementary Table 2B. Stage-1 token mode-collapse and self-consistency metrics (n = 39).",
            mc,
            mc_headers,
            mc_formats,
            set(mc_formats.keys()),
            mc_foot,
        )

    wb.save(out_path)


def _format_table4(df_raw: pd.DataFrame, out_path: Path) -> None:
    df = df_raw.copy()
    df["dataset"] = df["dataset"].map(lambda x: COHORT_MAP.get(x, x))
    df["tier"] = df["tier"].map(lambda x: TIER_MAP.get(x, x))
    df.insert(2, "n_units", [UNIT_COUNTS.get((r["dataset"], r["tier"]), 0) for _, r in df.iterrows()])

    df["_c"] = df["dataset"].map(lambda x: COHORT_ORDER.get(x, 99))
    df["_t"] = df["tier"].map(lambda x: TIER_ORDER.get(x, 99))
    df = df.sort_values(["_c", "_t"]).drop(columns=["_c", "_t"]).reset_index(drop=True)

    # Flag sparse CRC calibrated cells explicitly
    df["off_tumor_top50_pct_cal"] = df.apply(
        lambda r: "21.82 (n = 2)" if r["dataset"] == "CRC (GSE205506)" else r["off_tumor_top50_pct_cal"], axis=1
    )
    df["sign_inversion_pct_cal"] = df.apply(
        lambda r: "100.00 (n = 1, P25)" if r["dataset"] == "CRC (GSE205506)" else r["sign_inversion_pct_cal"], axis=1
    )

    headers = [
        "Cohort",
        "Quality Tier",
        "Units (n)",
        "Self-Consistency (J_u)",
        "Stage-1 Top-100 Token Recall (%)",
        "Stage-1 Conditional Sign Acc. (%)",
        "Sign Inversion Raw (%)",
        "Sign Inversion Cal. (%)",
        "Normal-Tissue Top-50 Raw (%)",
        "Normal-Tissue Top-50 Cal. (%)",
        "Spearman r Raw",
        "Spearman r Cal.",
        "MSE Raw (log1p^2)",
        "MSE Cal. (log1p^2)",
        "L2 norm Raw (log1p)",
        "L2 norm Cal. (log1p)",
    ]
    formats = {
        "n_units": "#,##0",
        "self_consistency_jaccard": "0.0000",
        "top100_recall_in_emitted_pct": "0.00",
        "conditional_sign_acc_pct": "0.00",
        "sign_inversion_pct_raw": "0.00",
        "sign_inversion_pct_cal": "0.00",
        "off_tumor_top50_pct_raw": "0.00",
        "off_tumor_top50_pct_cal": "0.00",
        "spearman_raw": "0.0000",
        "spearman_cal": "0.0000",
        "mse_raw": "0.0000",
        "mse_cal": "0.0000",
        "l2_norm_raw": "0.0000",
        "l2_norm_cal": "0.0000",
    }
    footnote = (
        "Notes: Tabula Sapiens top-quartile non-housekeeping normal-tissue genes (n = 10,577) are split 50/50 (seed = 42) into a filtering set "
        "(vital_filter_genes, 0.10x Tier-3 attenuation) and a held-out evaluation set (vital_eval_genes, Normal-Tissue Top-50 Raw/Cal %). "
        "In CRC (GSE205506), 6 of 8 patients abstained to zero after Tier-1/Tier-2 calibration; Normal-Tissue Top-50 Cal. (21.82%) is averaged over "
        "n = 2 non-abstained patients (P21 = 13.64%, P25 = 30.00%), and Sign Inversion Cal. (100.00%) reflects n = 1 patient (P25, single residual gene overlapping top-50 DEGs)."
    )
    wb = Workbook()
    _style_and_write_sheet(
        wb.active,
        "Supplementary Table 3. Off-tumor specificity audit and three-tier post-hoc calibration across 63 OOD evaluation units.",
        df,
        headers,
        formats,
        set(formats.keys()),
        footnote,
    )
    wb.active.title = "Calibration & Specificity"
    wb.save(out_path)


def _format_table_s1(df_raw: pd.DataFrame, out_path: Path) -> None:
    df = df_raw.copy()
    df["comparison"] = df["comparison"].map(lambda x: COMP_MAP.get(x, x))
    metric_labels, unit_labels = [], []
    for m in df["metric"]:
        lbl, unt = METRIC_MAP.get(m, (m, ""))
        metric_labels.append(lbl)
        unit_labels.append(unt)
    df["metric"] = metric_labels
    df.insert(2, "units", unit_labels)

    # Keep 2 clean p/FDR columns (Wilcoxon P, BH-FDR) using exact floats
    df = df[["comparison", "metric", "units", "n_units", "mean_diff", "median_diff", "boot_ci_95_lo", "boot_ci_95_hi", "wilcoxon_p", "fdr_bh"]].reset_index(drop=True)

    headers = [
        "Paired Comparison",
        "Metric",
        "Units",
        "Units (n)",
        "Mean Diff.",
        "Median Diff.",
        "Bootstrap 95% CI Low",
        "Bootstrap 95% CI High",
        "Wilcoxon P",
        "BH-FDR",
    ]
    formats = {
        "n_units": "#,##0",
        "mean_diff": "0.0000",
        "median_diff": "0.0000",
        "boot_ci_95_lo": "0.0000",
        "boot_ci_95_hi": "0.0000",
        "wilcoxon_p": "[<0.0001]0.00E+00;0.0000",
        "fdr_bh": "[<0.0001]0.00E+00;0.0000",
    }
    row_formats: dict[tuple[int, str], str] = {}
    for idx, row in df.iterrows():
        u = row["units"]
        if u in ("pp",):
            for c in ("mean_diff", "median_diff", "boot_ci_95_lo", "boot_ci_95_hi"):
                row_formats[(idx, c)] = "0.00"
        elif u == "log1p^2":
            for c in ("mean_diff", "median_diff", "boot_ci_95_lo", "boot_ci_95_hi"):
                row_formats[(idx, c)] = "0.00000"

    footnote = (
        "Notes: Two-sided paired Wilcoxon signed-rank tests with 1,000-iteration unit-level bootstrap 95% confidence intervals (seed = 42) and "
        "Benjamini-Hochberg false discovery rate (BH-FDR) correction across all 37 comparisons. Contrast directions: Model A minus Model B for "
        "benchmark pairs; Calibrated minus Raw for calibration pairs; Ablation minus Standard for prompt ablations. Sample strata: n = 63 (all OOD units), "
        "n = 57 (held-out normal-tissue overlap excluding 6 zero-norm abstained CRC units), n = 55 (non-abstained cohorts excluding 8 CRC units), "
        "n = 39 (Clean + Primary patient units), n = 31 (KOLF2.1J unique target genes), and n = 24 (KOLF2.1J Weak / null units)."
    )
    wb = Workbook()
    _style_and_write_sheet(
        wb.active,
        "Supplementary Table 4. Paired two-sided Wilcoxon signed-rank tests, 1,000-iteration bootstrap 95% CIs, and Benjamini-Hochberg FDR.",
        df,
        headers,
        formats,
        set(formats.keys()) - {"units"},
        footnote,
        row_formats=row_formats,
    )
    wb.active.title = "Paired Statistical Tests"
    wb.save(out_path)


def format_all_gate4_xlsx(gate4_dir: Path) -> None:
    t1 = gate4_dir / "Table_1_Dataset_QC_Summary.csv"
    t2 = gate4_dir / "Table_2_OOD_Model_Benchmark.csv"
    t3 = gate4_dir / "Table_3_TextLeakage_ModeCollapse.csv"
    t4 = gate4_dir / "Table_4_PatientSafety_Calibration.csv"
    ts1 = gate4_dir / "Table_S1_Paired_Wilcoxon_Bootstrap_FDR.csv"
    mc = gate4_dir / "gate3b_mode_collapse.csv"

    if t1.exists():
        _format_table1(pd.read_csv(t1), gate4_dir / "Table_1_Dataset_QC_Summary.xlsx")
    if t2.exists():
        _format_table2(pd.read_csv(t2), gate4_dir / "Table_2_OOD_Model_Benchmark.xlsx")
    if t3.exists():
        mc_df = pd.read_csv(mc) if mc.exists() else None
        _format_table3(pd.read_csv(t3), mc_df, gate4_dir / "Table_3_TextLeakage_ModeCollapse.xlsx")
    if t4.exists():
        _format_table4(pd.read_csv(t4), gate4_dir / "Table_4_PatientSafety_Calibration.xlsx")
    if ts1.exists():
        _format_table_s1(pd.read_csv(ts1), gate4_dir / "Table_S1_Paired_Wilcoxon_Bootstrap_FDR.xlsx")


if __name__ == "__main__":
    proj = Path(__file__).resolve().parents[1]
    format_all_gate4_xlsx(proj / "results" / "gate4")
