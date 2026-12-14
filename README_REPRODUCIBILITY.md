# Reproducibility and Execution Guide: CellGemma OOD Audit

**Study:** *Mechanistic out-of-distribution audit of static-prior anchoring and post-hoc calibration in CellGemma*  
**Authors:** Pham The Lam (`0009-0003-4031-2690`), Nguyen Dinh Ky (`0009-0005-4148-2338`), Dang Dinh Phuc Duy (`0009-0008-7284-8752`), Nguyen Dang Linh Chi (`0009-0003-4110-9352`), and Pham Cam Phuong (`0000-0002-4342-0959`; Bach Mai Hospital, Hanoi Medical University, and VNU University of Medicine and Pharmacy)  
**Preregistration:** https://osf.io/cp2zt/overview | **Random Seed:** `42`

---

## 1. Pipeline Execution Order (`GATE 1` through `GATE 4`)

Execute the five modular Python scripts in `src/` sequentially in a Python `>= 3.10` environment matching `requirements.txt` (`30 GB RAM` CPU for Gates 1, 2, and 4; `2x Tesla T4` GPU for Gates 3A and 3B), followed by `notebooks/CellGemma_OOD_Audit_Vignette.Rmd` in `R >= 4.4`:

1. **`src/01_gate1_2_qc_hgnc_stratification.py`** (`GATE 1 & GATE 2`)
   - **Inputs:** Public OOD single-cell datasets (`KOLF2.1J`, `GSE292402`, `GSE165897`, `GSE205506`, `Tabula Sapiens`).
   - **Operations:** Preserves raw UMI counts in `layers['counts']`, filters `mt < 15%`, removes doublets via `Scrublet`, harmonizes approved uppercase `HGNC` symbols intersected with `CellGemma`'s `20,357`-gene vocabulary (`n_genes <= 10,000` sensitivity ceiling for deeply sequenced `KOLF2.1J` iPSCs), and stratifies `Clean` versus `Noisy_Null` perturbations (`225,517` clean cells; `63` independent evaluation units).
2. **`src/02_gate3a_ood_benchmark.py`** (`GATE 3A`, GPU)
   - **Operations:** Executes Google DeepMind's official two-stage `CellGemma` inference (`google/cellgemma-e4b` in `bfloat16` + domain-matched Stage-2 `ExpressionDecoder` heads `vcc`, `tahoe`, and `tisch`, `top_genes(k = 1000)` `Source:` and `Mean Global prediction:`, canonical PubChem SMILES + `100 nM` for `Trametinib`, and two independent stochastic draws at `temperature = 0.7`), alongside `CellGemma_Stage1` rank-weighted residuals, `Zero_change`, out-of-fold `Mean_Shift`, out-of-fold `Ridge` (`alpha = 10.0`), out-of-fold `LightGBM` (`100` estimators), and strict-dictionary `Geneformer` (`1,152`-dim zero-leakage baseline embeddings + out-of-fold `Ridge`, `alpha = 1.0`).
3. **`src/03_gate3b_text_leakage_mode_collapse.py`** (`GATE 3B`, GPU)
   - **Operations:** Evaluates unit-specific baseline profiles across all `39` `Clean` and `Primary_Patient` units under `Standard`, `Masked` (`Perturbation: Masked experimental intervention`), and `Permuted` (randomly permuted baseline gene-symbol assignments) prompt conditions; computes global versus within-dataset pairwise cosine similarity, Jaccard overlap, and Shannon entropy.
4. **`src/04_gate4_safety_audit_and_calibration.py`** (`GATE 4`, CPU)
   - **Operations:** Computes stochastic token self-consistency (`J_u`), `top100_recall_in_emitted_pct`, `conditional_sign_acc_pct`, Top-50 biological sign inversion, and held-out Top-50 overlap (`off_tumor_top50_pct`) against a deterministic 50/50 split (`seed = 42`) of non-housekeeping `Tabula Sapiens` top-quartile vital-organ genes (`lung`, `heart`, `liver`, `kidney`, excluding `RPL*`, `RPS*`, `MT-*`) into `vital_filter_genes` (Tier-3 `0.10x` attenuation) and `vital_eval_genes` (evaluation). Validates the zero-leakage three-tier post-hoc calibration pipeline (`Tier 1` `J_u` weighting, `Tier 2` out-of-fold non-negative L2 assay-scale recalibration, `Tier 3` `0.10x` vital-organ attenuation, which causes a `+17.99 pp` gene-substitution shift on `vital_eval_genes`) via two-sided paired Wilcoxon signed-rank tests, `1,000`-iteration unit-level bootstrap `95% CIs`, and Benjamini-Hochberg `FDR < 0.05`.
5. **`src/05_generate_nature_figures_and_tables.py`** (Post-processing, CPU)
   - **Outputs:** `600 DPI` Nature-grade multi-panel `Figure_1` through `Figure_5` (`.png` and `.pdf`) and `Table_1` through `Table_4` + `Table_S1` (`.csv` and formatted `.xlsx` via `src/excel_table_formatter.py`).
6. **`notebooks/CellGemma_OOD_Audit_Vignette.Rmd`** (`R 4.5.0`)
   - **Outputs:** Standalone literate statistical audit vignette.

---

## 2. Numeric Traceability Map (1-to-1 Manuscript Alignment)

| Output File (`results/gate4/`) | Manuscript / Submission Counterpart |
|---|---|
| `Table_1_Dataset_QC_Summary.xlsx` / `.csv` | `Table 1` and `Figure 1` |
| `Table_2_OOD_Model_Benchmark.xlsx` / `.csv` | `Supplementary Table 1` (`Supplementary_Table_1_OOD_Model_Benchmark.xlsx`) and `Figure 2` |
| `Table_3_TextLeakage_ModeCollapse.xlsx` / `.csv` | `Supplementary Table 2` (`Supplementary_Table_2_TextLeakage_ModeCollapse.xlsx`) and `Figure 3` |
| `Table_4_PatientSafety_Calibration.xlsx` / `.csv` | `Supplementary Table 3` (`Supplementary_Table_3_PatientSafety_Calibration.xlsx`), `Figure 4`, and `Figure 5` |
| `Table_S1_Paired_Wilcoxon_Bootstrap_FDR.xlsx` / `.csv` | `Supplementary Table 4` (`Supplementary_Table_4_Paired_Wilcoxon_Bootstrap_FDR.xlsx`) |
| `gate4_stats_report.json` | Exact JSON source for all manuscript effect sizes, `95% CIs`, and `FDR` values |
