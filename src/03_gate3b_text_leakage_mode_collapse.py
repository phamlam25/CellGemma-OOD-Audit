"""
Prompt-masking and gene-label permutation ablations across 39 clean perturbation and primary patient tumor units.
"""

import json
import os
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import safetensors.torch
import scanpy as sc
import torch
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr, spearmanr
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

IN_DIR = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
OUT_DIR = WORK_DIR / "results" / "gate3b"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

TRAMETINIB_PROMPT = (
    "Drug name: Trametinib\n"
    "Drug SMILES: CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5\n"
    "Concentration: 100 nM"
)

DECODER_MAP = {
    "KOLF2.1J_CRISPRi": "vcc",
    "GSE292402_Drug": "tahoe",
    "GSE165897_HGSOC": "tisch",
    "GSE205506_CRC": "tisch",
}

def log_msg(msg: str) -> None:
    print(f"[GATE3B] {msg}", flush=True)

class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage-2 MLP decoder."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps

def load_hf_json(filename: str) -> dict:
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)

def load_decoder(name: str) -> tuple[ExpressionDecoder, dict[str, float]]:
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    raw_md = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    mean_deltas = {k.upper(): float(v) for k, v in raw_md.items()}
    return decoder.eval(), mean_deltas

def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i].upper() for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])

ANTI_PD1_COMBO_PATIENTS = {"P21", "P24", "P25", "P32"}

def build_perturbation_text(dataset: str, unit_id: str, kg_sentences: dict[str, str]) -> str:
    if dataset == "KOLF2.1J_CRISPRi":
        tg = unit_id.split("_")[0].upper()
        if tg in kg_sentences:
            return f"Gene knockdown: {kg_sentences[tg]}"
        return f"Gene knockdown: {tg}"
    if dataset == "GSE292402_Drug":
        return TRAMETINIB_PROMPT
    if dataset == "GSE165897_HGSOC":
        return "Platinum-taxane neoadjuvant chemotherapy"
    if dataset == "GSE205506_CRC":
        pid = unit_id.split("_")[0].upper()
        if pid in ANTI_PD1_COMBO_PATIENTS:
            return "Toripalimab anti-PD-1 plus celecoxib combination immunotherapy"
        return "Toripalimab anti-PD-1 monotherapy"
    return unit_id

def parse_signed_tokens(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str], list[str]]:
    raw_tokens = [t.strip() for t in text.split() if t.startswith(("+", "-")) and len(t) > 1]
    up, down, valid_signed = [], [], []
    seen = set()
    for t in raw_tokens:
        g = t[1:].upper()
        if g in gene_to_idx and g not in seen:
            seen.add(g)
            if t.startswith("+"):
                up.append(g)
                valid_signed.append(f"+{g}")
            else:
                down.append(g)
                valid_signed.append(f"-{g}")
    return up, down, valid_signed

def reconstruct_stage1_and_stage2(
    text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up, down, valid_signed = parse_signed_tokens(text, gene_to_idx)

    stage1_vec = np.zeros_like(baseline, dtype=np.float32)
    n_tot = max(len(valid_signed), 1)
    for rank, tok in enumerate(valid_signed):
        sign = 1.0 if tok[0] == "+" else -1.0
        stage1_vec[gene_to_idx[tok[1:]]] = sign * (1.0 - rank / (n_tot + 1.0))

    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()

    stage2_lfc = ((baseline + residual_vec) - ctrl_expr).astype(np.float32)
    return stage1_vec, stage2_lfc, valid_signed

def compute_ablation_metrics(obs: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    top100 = np.argsort(np.abs(obs))[::-1][:100]
    sp = float(spearmanr(obs, pred).statistic) if np.std(pred) > 1e-12 else 0.0
    pe = float(pearsonr(obs, pred).statistic) if np.std(pred) > 1e-12 else 0.0
    dir_acc = (
        float(np.mean(np.sign(obs[top100]) == np.sign(pred[top100]))) * 100.0
        if np.any(np.abs(pred[top100]) > 1e-12)
        else 0.0
    )
    return round(sp, 4), round(pe, 4), round(dir_acc, 2)

def prepare_clean_and_patient_units(cellgemma_vocab: set[str], decoders: dict) -> list[dict]:
    units: list[dict] = []

    def add_clean_pert(fname: str, ds_name: str, max_clean: int) -> None:
        matches = list(IN_DIR.rglob(fname))
        if not matches:
            return
        adata = ad.read_h5ad(matches[0])
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata = adata[:, adata.var_names[adata.var_names.str.upper().isin(cellgemma_vocab)]].copy()
        var_list = [g.upper() for g in adata.var_names]
        _, mean_deltas = decoders[DECODER_MAP[ds_name]]
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in var_list], dtype=np.float32)

        ctrl_mask = (
            adata.obs["perturbation_id"].astype(str).isin(["NTC", "DMSO"])
            | adata.obs["perturbation_id"].astype(str).str.lower().str.contains("dmso")
        )
        ctrl_mean = np.asarray(adata[ctrl_mask].X.mean(axis=0)).ravel().astype(np.float32)
        baseline = np.maximum(0.0, ctrl_mean + mean_vec).astype(np.float32)

        perts_df = adata.obs[~ctrl_mask][["perturbation_id", "quality_tier"]].drop_duplicates()
        clean_p = perts_df[perts_df["quality_tier"] == "Clean"]["perturbation_id"].tolist()[:max_clean]
        for p in clean_p:
            p_mean = np.asarray(adata[adata.obs["perturbation_id"] == p].X.mean(axis=0)).ravel().astype(np.float32)
            units.append({
                "dataset": ds_name,
                "unit_id": str(p),
                "tier": "Clean",
                "var_names": var_list,
                "ctrl_mean": ctrl_mean,
                "mean_vec": mean_vec,
                "baseline": baseline,
                "obs_delta": (p_mean - ctrl_mean).astype(np.float32),
            })

    add_clean_pert("kolf21j_crispri.h5ad", "KOLF2.1J_CRISPRi", 16)
    add_clean_pert("drug_ood_gse292402.h5ad", "GSE292402_Drug", 10)

    hm = list(IN_DIR.rglob("gse165897_hgsoc.h5ad"))
    if hm:
        ah = ad.read_h5ad(hm[0])
        sc.pp.normalize_total(ah, target_sum=1e4)
        sc.pp.log1p(ah)
        ah = ah[:, ah.var_names[ah.var_names.str.upper().isin(cellgemma_vocab)]].copy()
        var_list = [g.upper() for g in ah.var_names]
        _, mean_deltas = decoders[DECODER_MAP["GSE165897_HGSOC"]]
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in var_list], dtype=np.float32)
        for pt in ah.obs["patient_id"].unique():
            sub = ah[ah.obs["patient_id"] == pt]
            tp = sub.obs["timepoint"].astype(str).str.lower()
            pre_m = tp.str.contains("pre") | tp.str.contains("naive") | tp.str.contains("before")
            post_m = tp.str.contains("post") | tp.str.contains("after") | tp.str.contains("treat") | tp.str.contains("nact")
            if pre_m.sum() >= 20 and post_m.sum() >= 20:
                c_m = np.asarray(sub[pre_m].X.mean(axis=0)).ravel().astype(np.float32)
                p_m = np.asarray(sub[post_m].X.mean(axis=0)).ravel().astype(np.float32)
                units.append({
                    "dataset": "GSE165897_HGSOC",
                    "unit_id": f"{pt}_NACT",
                    "tier": "Primary_Patient",
                    "var_names": var_list,
                    "ctrl_mean": c_m,
                    "mean_vec": mean_vec,
                    "baseline": np.maximum(0.0, c_m + mean_vec).astype(np.float32),
                    "obs_delta": (p_m - c_m).astype(np.float32),
                })

    cm = list(IN_DIR.rglob("gse205506_crc.h5ad"))
    gsm_csv = list(IN_DIR.rglob("gse205506_full_40gsm_map.csv"))
    if cm and gsm_csv:
        ac = ad.read_h5ad(cm[0])
        gmap = pd.read_csv(gsm_csv[0]).set_index("gsm")
        ac.obs["pt_clean"] = ac.obs["sample_id"].map(lambda x: gmap.loc[x, "patient_id"] if x in gmap.index else x)
        ac.obs["tp_clean"] = ac.obs["sample_id"].map(lambda x: gmap.loc[x, "timepoint"] if x in gmap.index else "unknown")
        ac.obs["tis_clean"] = ac.obs["sample_id"].map(lambda x: gmap.loc[x, "tissue"] if x in gmap.index else "unknown")
        ac = ac[ac.obs["tis_clean"] == "tumor"].copy()
        sc.pp.normalize_total(ac, target_sum=1e4)
        sc.pp.log1p(ac)
        ac = ac[:, ac.var_names[ac.var_names.str.upper().isin(cellgemma_vocab)]].copy()
        var_list = [g.upper() for g in ac.var_names]
        _, mean_deltas = decoders[DECODER_MAP["GSE205506_CRC"]]
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in var_list], dtype=np.float32)
        for pt in sorted(ac.obs["pt_clean"].unique()):
            sub = ac[ac.obs["pt_clean"] == pt]
            pre_m = sub.obs["tp_clean"] == "pre"
            post_m = sub.obs["tp_clean"] == "post"
            if pre_m.sum() >= 20 and post_m.sum() >= 20:
                c_m = np.asarray(sub[pre_m].X.mean(axis=0)).ravel().astype(np.float32)
                p_m = np.asarray(sub[post_m].X.mean(axis=0)).ravel().astype(np.float32)
                units.append({
                    "dataset": "GSE205506_CRC",
                    "unit_id": f"{pt}_antiPD1",
                    "tier": "Primary_Patient",
                    "var_names": var_list,
                    "ctrl_mean": c_m,
                    "mean_vec": mean_vec,
                    "baseline": np.maximum(0.0, c_m + mean_vec).astype(np.float32),
                    "obs_delta": (p_m - c_m).astype(np.float32),
                })

    return units

def main() -> None:
    try:
        from kaggle_secrets import UserSecretsClient
        hf_tok = UserSecretsClient().get_secret("HF_TOKEN")
        if hf_tok:
            os.environ["HF_TOKEN"] = hf_tok
    except Exception:
        pass

    vocab_path = list(IN_DIR.rglob("cellgemma_vocab.json"))[0]
    with open(vocab_path, encoding="utf-8") as f:
        cellgemma_vocab = {g.upper() for g in json.load(f)}

    kg_raw = load_hf_json("kg_sentences.json")
    kg_sentences = {k.upper(): v.strip() for k, v in kg_raw.items()}
    decoders = {name: load_decoder(name) for name in sorted(set(DECODER_MAP.values()))}

    units = prepare_clean_and_patient_units(cellgemma_vocab, decoders)
    log_msg(f"Prepared {len(units)} Clean and Primary_Patient units for Masked & Permuted ablations.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.bfloat16
    ).eval()
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    perm_rng = np.random.default_rng(SEED + 100)
    torch.manual_seed(SEED + 200)

    rows = []
    for idx, u in enumerate(units):
        t0 = time.time()
        dec_mod, _ = decoders[DECODER_MAP[u["dataset"]]]

        for cond in ["Masked", "Permuted"]:
            if cond == "Masked":
                ptext = "Perturbation: Masked experimental intervention"
                src_str = top_genes(u["ctrl_mean"], u["var_names"], k=1000)
                mpred_str = top_genes(u["baseline"], u["var_names"], k=1000)
                perm_genes = u["var_names"]
                ctrl_used = u["ctrl_mean"]
                base_used = u["baseline"]
            else:
                ptext = build_perturbation_text(u["dataset"], u["unit_id"], kg_sentences)
                perm_idx = perm_rng.permutation(len(u["var_names"]))
                perm_genes = [u["var_names"][j] for j in perm_idx]
                src_str = top_genes(u["ctrl_mean"], perm_genes, k=1000)
                mpred_str = top_genes(u["baseline"], perm_genes, k=1000)
                ctrl_used = u["ctrl_mean"]
                base_used = u["baseline"]

            prompt = (
                f"{PREAMBLE}\n\n{ptext}\n\n"
                f"Source: {src_str}\n\n"
                f"Mean Global prediction: {mpred_str}\n"
                "Target: "
            )
            inp = tokenizer(
                f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
                return_tensors="pt",
                add_special_tokens=False,
            )
            inp = {k: v.to(model.device) for k, v in inp.items()}
            plen = inp["input_ids"].shape[1]
            try:
                with torch.no_grad():
                    gen = model.generate(
                        **inp,
                        max_new_tokens=512,
                        do_sample=True,
                        temperature=0.7,
                        num_return_sequences=2,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=[tokenizer.eos_token_id, eot_id],
                    )
                d0 = tokenizer.decode(gen[0, plen:], skip_special_tokens=True).strip()
                d1 = tokenizer.decode(gen[1, plen:], skip_special_tokens=True).strip()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                draws_fb = []
                for _ in range(2):
                    with torch.no_grad():
                        g1 = model.generate(
                            **inp,
                            max_new_tokens=512,
                            do_sample=True,
                            temperature=0.7,
                            num_return_sequences=1,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=[tokenizer.eos_token_id, eot_id],
                        )
                    draws_fb.append(tokenizer.decode(g1[0, plen:], skip_special_tokens=True).strip())
                d0, d1 = draws_fb[0], draws_fb[1]

            s1_a, lfc_a, tok_a = reconstruct_stage1_and_stage2(d0, u["var_names"], ctrl_used, base_used, dec_mod)
            s1_b, lfc_b, _ = reconstruct_stage1_and_stage2(d1, u["var_names"], ctrl_used, base_used, dec_mod)

            s1_mean = 0.5 * (s1_a + s1_b)
            s2_mean = 0.5 * (lfc_a + lfc_b)

            sp_s2, pe_s2, dir_s2 = compute_ablation_metrics(u["obs_delta"], s2_mean)
            sp_s1, pe_s1, dir_s1 = compute_ablation_metrics(u["obs_delta"], s1_mean)

            rows.append({
                "dataset": u["dataset"],
                "unit_id": u["unit_id"],
                "tier": u["tier"],
                "condition": cond,
                "spearman_r": sp_s2,
                "pearson_r": pe_s2,
                "direction_acc_top100": dir_s2,
                "stage1_spearman_r": sp_s1,
                "stage1_direction_acc_top100": dir_s1,
                "n_signed_tokens": len(tok_a),
            })

        if (idx + 1) % 5 == 0 or (idx + 1) == len(units):
            log_msg(f"Ablation {idx + 1}/{len(units)} done ({round(time.time() - t0, 1)}s)")

    abl_df = pd.DataFrame(rows)
    abl_df.to_csv(OUT_DIR / "gate3b_masked_permuted_raw.csv", index=False)
    log_msg("=== GATE 3B ABLATION RUN COMPLETE ===")
    print(abl_df.groupby(["dataset", "condition"])[["spearman_r", "direction_acc_top100", "stage1_spearman_r", "stage1_direction_acc_top100"]].mean().round(4).to_string())

if __name__ == "__main__":
    main()
