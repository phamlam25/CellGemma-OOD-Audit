# Out-of-Distribution Audit and Post-Hoc Calibration of CellGemma (`07_CellGemma_Audit_Benchmark`)

- **Title:** *Out-of-distribution audit and post-hoc calibration of the CellGemma single-cell foundation model*
- **Authors:** Pham The Lam (First & Corresponding Author, ORCID: `0009-0003-4031-2690`, `phamlam252k4@gmail.com`), Nguyen Dinh Ky (ORCID: `0009-0005-4148-2338`, `Dinhky271@gmail.com`), Dang Dinh Phuc Duy (ORCID: `0009-0008-7284-8752`, `phucduy1812005@gmail.com`), Nguyen Dang Linh Chi (ORCID: `0009-0003-4110-9352`, `nguyendanglinhchi1192006@gmail.com`), and Pham Cam Phuong (ORCID: `0000-0002-4342-0959`, `phamcamphuong@gmail.com`; Bach Mai Hospital, Hanoi Medical University, and VNU University of Medicine and Pharmacy)
- **OSF Preregistration:** https://osf.io/cp2zt/overview
- **bioRxiv Preprint:** https://doi.org/10.64898/2026.12.06.771668
- **Main Manuscript:** `01_Manuscript_CellGemma_Audit.docx` | `01_Manuscript_CellGemma_Audit.pdf`
- **Supplementary SAP & SOP:** `Supplementary_Note_1_SAP_and_SOP.pdf` (source: `doc/Supplementary_Note_1_SAP_and_SOP.pdf`)

## Repository Architecture

- `src/`: Canonical, modular Python execution scripts implementing `GATE 1` through `GATE 4`, Nature-grade figure/table synthesis (`01` through `05`), and publication Excel formatting (`excel_table_formatter.py`).
- `notebooks/`: Literate statistical audit vignette (`CellGemma_OOD_Audit_Vignette.Rmd`) rendered with `R 4.5.0`.
- `results/`: Summary audit outputs (`gate3a/`, `gate3b/`, `gate4/`), including `Table_1` through `Table_4`, `Table_S1` (`.csv` and formatted `.xlsx`), `gate4_stats_report.json`, and `600 DPI` multi-panel `Figure_1` through `Figure_5` (`.png` and `.pdf`). Large `.h5ad` intermediate checkpoints remain on Kaggle (`liamed25/cellgemma-audit-gate-1-2-final`) and are excluded via `.gitignore`.
- `doc/`: Preregistered Statistical Analysis Plan (SAP) and Standard Operating Procedure (SOP) (`Supplementary_Note_1_SAP_and_SOP.pdf`) and PRISMA 2020 OOD screening log (`PRISMA_OOD_Search_Log.csv`).

## Environment Setup

```bash
pip install -r requirements.txt
```

## Canonical Pipeline Execution (`GATE 1` to `GATE 4`)

1. **`src/01_gate1_2_qc_hgnc_stratification.py` (`GATE 1 & GATE 2`, CPU 30 GB RAM):**
   - Ingests five public OOD human single-cell cohorts excluded from CellGemma's 10 fine-tuning corpora (`KOLF2.1J` CRISPRi iPSCs, `GSE292402` KP4 pancreatic cancer cells treated with `100 nM` Trametinib, `GSE165897` paired pre/post-chemotherapy HGSOC patients, `GSE205506` paired pre/post-anti-PD-1 dMMR/MSI-H CRC patients, and `Tabula Sapiens` healthy lung, heart, liver, and kidney).
   - Applies standardized Scanpy quality control (`mt < 15%`), Scrublet doublet removal, official HGNC symbol harmonization intersected with CellGemma's `20,357`-gene vocabulary (`225,517` QC-passed cells), and stratifies perturbations into `Clean` versus `Noisy_Null` (`63` independent evaluation units).
2. **`src/02_gate3a_ood_benchmark.py` (`GATE 3A`, 2x Tesla T4 GPU):**
   - Executes Google DeepMind's official two-stage `CellGemma` architecture (`google/cellgemma-e4b` in `bfloat16` paired with domain-matched Stage-2 `ExpressionDecoder` heads `vcc`, `tahoe`, and `tisch`, `top_genes(k = 1000)` `Source:` and `Mean Global prediction:` rankings, canonical PubChem SMILES and `100 nM` concentration metadata, and two independent stochastic draws at `temperature = 0.7`) alongside `CellGemma_Stage1`, `Zero_change`, out-of-fold `Mean_Shift`, `Ridge`, `LightGBM`, and strict-dictionary `Geneformer`.
3. **`src/03_gate3b_text_leakage_mode_collapse.py` (`GATE 3B`, 2x Tesla T4 GPU):**
   - Runs unit-specific `Standard`, `Masked` (`Perturbation: Masked experimental intervention`), and `Permuted` baseline gene-symbol ablations across all `39` `Clean` and `Primary_Patient` units, and quantifies global versus within-dataset pairwise cosine similarity, Jaccard overlap, and token Shannon entropy.
4. **`src/04_gate4_safety_audit_and_calibration.py` (`GATE 4`, CPU):**
   - Quantifies stochastic self-consistency (`J_u`), `top100_recall_in_emitted_pct`, `conditional_sign_acc_pct`, Top-50 biological sign inversion, and Top-50 overlap with non-housekeeping `Tabula Sapiens` vital-organ high-expression genes using a deterministic 50/50 split (`seed = 42`) into `vital_filter_genes` (Tier-3 `0.10x` attenuation) and held-out `vital_eval_genes` (`off_tumor_top50_pct`); validates a zero-leakage three-tier post-hoc calibration pipeline (`Tier 1` test-time self-consistency weighting, `Tier 2` out-of-fold non-negative L2 assay-scale recalibration, and `Tier 3` `0.10x` vital-organ specificity attenuation, which reveals a `+17.99 pp` gene-substitution shift on `vital_eval_genes`) using two-sided paired Wilcoxon signed-rank tests, `1,000`-iteration bootstrap `95% CIs`, and Benjamini-Hochberg `FDR < 0.05`.
5. **`src/05_generate_nature_figures_and_tables.py` (Post-processing, CPU):**
   - Exports publication-ready `Table_1` through `Table_4`, `Table_S1` (`.csv` and `.xlsx`), and `600 DPI` multi-panel `Figure_1` through `Figure_5` (`.png` and `.pdf`).
