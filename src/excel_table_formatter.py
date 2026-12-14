"""
Publication-grade Excel (.xlsx) formatter for Gate 4 tables (Table_1..4, Table_S1).
Leaves canonical .csv files untouched.
"""

from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


TABLE_SPECS = {
    "Table_1_Dataset_QC_Summary": {
        "title": "Table 1. Out-of-distribution (OOD) single-cell cohort quality control, doublet removal, and HGNC alignment.",
        "headers": {
            "dataset": "Cohort / Dataset",
            "n_cells_raw": "Raw Cells (n)",
            "n_cells_after_qc": "QC-Passed Cells (n)",
            "n_doublets_removed": "Doublets Removed (n)",
            "n_cells_final": "Final Cells (n)",
            "n_genes_hgnc": "HGNC Genes (n)",
            "n_genes_in_cellgemma_vocab": "Genes in CellGemma Vocab (n)",
            "median_umi_final": "Median UMI / Cell",
            "median_genes_final": "Median Genes / Cell",
        },
        "formats": {
            "n_cells_raw": "#,##0",
            "n_cells_after_qc": "#,##0",
            "n_doublets_removed": "#,##0",
            "n_cells_final": "#,##0",
            "n_genes_hgnc": "#,##0",
            "n_genes_in_cellgemma_vocab": "#,##0",
            "median_umi_final": "#,##0",
            "median_genes_final": "#,##0",
        },
        "footnote": (
            "Notes: Standardized Scanpy QC (mitochondrial fraction < 15%, Scrublet doublet removal) and official HGNC symbol "
            "harmonization intersected with CellGemma's 20,357-gene vocabulary. Tabula_Sapiens_Healthy comprises healthy lung, heart, liver, and kidney reference cells."
        ),
    },
    "Table_2_OOD_Model_Benchmark": {
        "title": "Supplementary Table 1 (Table 2). Out-of-distribution perturbation prediction benchmark across 63 evaluation units.",
        "headers": {
            "dataset": "Cohort",
            "tier": "Quality Tier",
            "model": "Model / Baseline",
            "spearman_r": "Spearman r",
            "pearson_r": "Pearson r",
            "mse": "MSE",
            "direction_acc_top100": "Top-100 Dir. Acc. (%)",
            "precision_at_20": "Precision@20",
            "auroc_top100": "AUROC (Top-100 DEG)",
            "pred_l2_norm": "Predicted L2 Norm",
        },
        "formats": {
            "spearman_r": "0.0000",
            "pearson_r": "0.0000",
            "mse": "0.0000",
            "direction_acc_top100": "0.00",
            "precision_at_20": "0.0000",
            "auroc_top100": "0.0000",
            "pred_l2_norm": "0.0000",
        },
        "footnote": (
            "Notes: Evaluates 63 independent units: KOLF2.1J_CRISPRi (16 Clean, 24 Noisy_Null), GSE292402_Drug (4 Clean: 2 T1 baseline AM040/AM041, "
            "2 T2 100 nM Trametinib AM044/AM045), GSE165897_HGSOC (11 Primary_Patient), and GSE205506_CRC (8 Primary_Patient). "
            "CellGemma_Stage1 uses 2-draw 1/sqrt(r+1) rank weighting. Mean_Global_Prior = max(0, ctrl + mean_vec) - ctrl. "
            "Baseline_RegressionToMean = -(ctrl - mean(ctrl)). AUROC (Top-100 DEG) measures magnitude-ranking separation against abs(obs) top-100 DEGs."
        ),
    },
    "Table_3_TextLeakage_ModeCollapse": {
        "title": "Supplementary Table 2 (Table 3). Prompt-masking and gene-label permutation ablations across 39 Clean and Primary_Patient units.",
        "headers": {
            "dataset": "Cohort",
            "condition": "Prompt Condition",
            "spearman_r": "Stage-2 Spearman r",
            "direction_acc_top100": "Stage-2 Top-100 Dir. Acc. (%)",
            "stage1_spearman_r": "Stage-1 Spearman r",
            "stage1_direction_acc_top100": "Stage-1 Top-100 Dir. Acc. (%)",
            "delta_spearman_vs_std": "Delta Spearman vs Standard",
            "delta_dir_vs_std": "Delta Dir. Acc. vs Standard (pp)",
        },
        "formats": {
            "spearman_r": "0.0000",
            "direction_acc_top100": "0.00",
            "stage1_spearman_r": "0.0000",
            "stage1_direction_acc_top100": "0.00",
            "delta_spearman_vs_std": "+0.0000;-0.0000;0.0000",
            "delta_dir_vs_std": "+0.00;-0.00;0.00",
        },
        "footnote": (
            "Notes: Standard rows match Table 2 (2-draw 1/sqrt(r+1) for Stage-1). In Masked, perturbation text is replaced by "
            "'Perturbation: Masked experimental intervention'. In Permuted, Stage-1 gene symbols are randomly permuted while Stage-2 "
            "retains the unpermuted Mean_Global_Prior baseline in gate3b_masked_permuted_raw.csv, isolating Stage-1 collapse from Stage-2 prior anchoring."
        ),
    },
    "Table_4_PatientSafety_Calibration": {
        "title": "Supplementary Table 3 (Table 4). Biosafety audit and three-tier post-hoc calibration across 63 OOD evaluation units.",
        "headers": {
            "dataset": "Cohort",
            "tier": "Quality Tier",
            "self_consistency_jaccard": "Self-Consistency (J_u)",
            "top100_recall_in_emitted_pct": "Top-100 Token Recall (%)",
            "conditional_sign_acc_pct": "Conditional Sign Acc. (%)",
            "sign_inversion_pct_raw": "Sign Inversion Raw (%)",
            "sign_inversion_pct_cal": "Sign Inversion Cal. (%)",
            "off_tumor_top50_pct_raw": "Vital-Organ Top-50 Raw (%)",
            "off_tumor_top50_pct_cal": "Vital-Organ Top-50 Cal. (%)",
            "spearman_raw": "Spearman Raw",
            "spearman_cal": "Spearman Cal.",
            "mse_raw": "MSE Raw",
            "mse_cal": "MSE Cal.",
            "l2_norm_raw": "L2 Norm Raw",
            "l2_norm_cal": "L2 Norm Cal.",
        },
        "formats": {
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
        },
        "footnote": (
            "Notes: Tabula Sapiens vital-organ top-quartile non-housekeeping genes (n=10,577) are split 50/50 (seed=42) into vital_filter_genes "
            "(Tier-3 0.10x attenuation) and held-out vital_eval_genes (Vital-Organ Top-50 Raw/Cal %). In GSE205506_CRC, 6/8 units abstained to zero "
            "after Tier-1/2 calibration (NaN for scale-invariant Top-50 / sign inversion); Vital-Organ Top-50 Cal (21.82%) is averaged over n=2 (P21=13.64%, P25=30.00%), "
            "and Sign Inversion Cal (100.00%) is from n=1 (P25)."
        ),
    },
    "Table_S1_Paired_Wilcoxon_Bootstrap_FDR": {
        "title": "Supplementary Table 4 (Table S1). Two-sided paired Wilcoxon signed-rank tests, 1,000-iteration bootstrap 95% CIs, and Benjamini-Hochberg FDR.",
        "headers": {
            "comparison": "Paired Comparison",
            "metric": "Metric",
            "n_units": "Units (n)",
            "mean_diff": "Mean Diff.",
            "median_diff": "Median Diff.",
            "boot_ci_95_lo": "Bootstrap 95% CI Low",
            "boot_ci_95_hi": "Bootstrap 95% CI High",
            "wilcoxon_p": "Wilcoxon p (exact)",
            "fdr_bh": "BH-FDR (exact)",
            "wilcoxon_p_fmt": "Wilcoxon p",
            "fdr_bh_fmt": "BH-FDR",
        },
        "formats": {
            "n_units": "#,##0",
            "mean_diff": "0.0000",
            "median_diff": "0.0000",
            "boot_ci_95_lo": "0.0000",
            "boot_ci_95_hi": "0.0000",
            "wilcoxon_p": "0.000E+00",
            "fdr_bh": "0.000E+00",
        },
        "footnote": (
            "Notes: Two-sided paired Wilcoxon signed-rank tests with 1,000-iteration unit-level bootstrap 95% confidence intervals (seed=42) "
            "and Benjamini-Hochberg false discovery rate (BH-FDR) correction across all 37 comparisons. Exact p-values and exact medians are reported."
        ),
    },
}


def write_formatted_xlsx(df: pd.DataFrame, out_path: Path, spec_key: str) -> None:
    spec = TABLE_SPECS[spec_key]
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"

    n_cols = len(df.columns)
    thin = Side(border_style="thin", color="CBD5E1")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

    # Title row (Row 1)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    t_cell = ws.cell(row=1, column=1, value=spec["title"])
    t_cell.font = Font(name="Calibri", size=11, bold=True, color="0F172A")
    t_cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24

    # Header row (Row 2)
    headers = spec["headers"]
    for c_idx, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=2, column=c_idx, value=headers.get(col, col))
        cell.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_cell
    ws.row_dimensions[2].height = 28

    # Data rows (starting Row 3)
    formats = spec["formats"]
    for r_offset, (_, row) in enumerate(df.iterrows()):
        r_idx = 3 + r_offset
        for c_idx, col in enumerate(df.columns, start=1):
            val = row[col]
            if pd.isna(val):
                val_out = "NA"
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                val_out = float(val)
            else:
                val_out = str(val)
            cell = ws.cell(row=r_idx, column=c_idx, value=val_out)
            cell.font = Font(name="Calibri", size=10, color="0F172A")
            cell.border = border_cell
            if r_offset % 2 == 1:
                cell.fill = zebra_fill
            if col in formats and val_out != "NA":
                cell.number_format = formats[col]
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif isinstance(val_out, str) and col in ("wilcoxon_p_fmt", "fdr_bh_fmt"):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    # Footnote row
    foot_row = 3 + len(df) + 1
    ws.merge_cells(start_row=foot_row, start_column=1, end_row=foot_row, end_column=n_cols)
    f_cell = ws.cell(row=foot_row, column=1, value=spec["footnote"])
    f_cell.font = Font(name="Calibri", size=9, italic=True, color="334155")
    f_cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    ws.row_dimensions[foot_row].height = 42

    # Auto-fit column widths
    for c_idx, col in enumerate(df.columns, start=1):
        header_len = len(str(headers.get(col, col)))
        data_lens = [len(str(v)) if not pd.isna(v) else 2 for v in df[col]]
        max_len = max([header_len] + data_lens)
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 4, 12), 44)

    ws.freeze_panes = "A3"
    wb.save(out_path)


def format_all_gate4_xlsx(gate4_dir: Path) -> None:
    for stem in TABLE_SPECS:
        csv_path = gate4_dir / f"{stem}.csv"
        xlsx_path = gate4_dir / f"{stem}.xlsx"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            write_formatted_xlsx(df, xlsx_path, stem)
