"""
Out-of-distribution evaluation of two-stage CellGemma and comparator models across 63 single-cell perturbation and patient tumor units.
"""

import json
import os
import pickle
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import safetensors.torch
import scanpy as sc
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from lightgbm import LGBMRegressor
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from torch import nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

IN_DIR = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
OUT_DIR = WORK_DIR / "results" / "gate3a"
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
    print(f"[GATE3A] {msg}", flush=True)

class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage-2 MLP decoder mapping ranked Stage-1 tokens to continuous deltas."""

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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up, down, valid_signed = parse_signed_tokens(text, gene_to_idx)

    # Stage-1 rank-weighted residual vector (strictly on emitted residual tokens)
    stage1_vec = np.zeros_like(baseline, dtype=np.float32)
    n_tot = max(len(valid_signed), 1)
    for rank, tok in enumerate(valid_signed):
        sign = 1.0 if tok[0] == "+" else -1.0
        g = tok[1:]
        stage1_vec[gene_to_idx[g]] = sign * (1.0 - rank / (n_tot + 1.0))

    # Official Stage-2 ExpressionDecoder reconstruction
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

    predicted_expr = baseline + residual_vec
    stage2_lfc = (predicted_expr - ctrl_expr).astype(np.float32)
    return stage1_vec, residual_vec.astype(np.float32), stage2_lfc, valid_signed

def compute_metrics(obs: np.ndarray, pred: np.ndarray) -> dict:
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
    if np.all(np.abs(pred) <= 1e-12):
        prec20 = 0.0
    else:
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

def prepare_eval_units(cellgemma_vocab: set[str], decoders: dict) -> list[dict]:
    eval_units: list[dict] = []
    local_rng = np.random.default_rng(SEED)

    def add_pert_cohort(fname: str, ds_name: str, max_clean: int, max_noisy: int) -> None:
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
        noisy_p = perts_df[perts_df["quality_tier"] == "Noisy_Null"]["perturbation_id"].tolist()
        if len(noisy_p) > max_noisy:
            noisy_p = list(local_rng.choice(noisy_p, size=max_noisy, replace=False))

        for tier_lbl, plist in [("Clean", clean_p), ("Noisy_Null", noisy_p)]:
            for p in plist:
                p_mean = np.asarray(adata[adata.obs["perturbation_id"] == p].X.mean(axis=0)).ravel().astype(np.float32)
                eval_units.append({
                    "global_idx": len(eval_units),
                    "dataset": ds_name,
                    "unit_id": str(p),
                    "tier": tier_lbl,
                    "var_names": var_list,
                    "ctrl_mean": ctrl_mean,
                    "mean_vec": mean_vec,
                    "baseline": baseline,
                    "obs_delta": (p_mean - ctrl_mean).astype(np.float32),
                })
        log_msg(f"Prepared {ds_name}: {len(clean_p)} Clean, {len(noisy_p)} Noisy_Null")

    add_pert_cohort("kolf21j_crispri.h5ad", "KOLF2.1J_CRISPRi", 16, 24)
    add_pert_cohort("drug_ood_gse292402.h5ad", "GSE292402_Drug", 10, 0)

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
                eval_units.append({
                    "global_idx": len(eval_units),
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
                eval_units.append({
                    "global_idx": len(eval_units),
                    "dataset": "GSE205506_CRC",
                    "unit_id": f"{pt}_antiPD1",
                    "tier": "Primary_Patient",
                    "var_names": var_list,
                    "ctrl_mean": c_m,
                    "mean_vec": mean_vec,
                    "baseline": np.maximum(0.0, c_m + mean_vec).astype(np.float32),
                    "obs_delta": (p_m - c_m).astype(np.float32),
                })

    return eval_units

def generate_batch_texts(
    model,
    tokenizer,
    prompts: list[str],
    eot_id: int,
    max_new_tokens: int = 512,
    do_sample: bool = True,
    temperature: float = 0.7,
    num_return_sequences: int = 2,
) -> list[list[str]]:
    """Generates num_return_sequences outputs per prompt; uses batching when supported."""
    formatted = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
    all_out: list[list[str]] = []

    for txt_p in formatted:
        inp = tokenizer(txt_p, return_tensors="pt", add_special_tokens=False)
        inp = {k: v.to(model.device) for k, v in inp.items()}
        prompt_len = inp["input_ids"].shape[1]
        try:
            with torch.no_grad():
                gen = model.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    num_return_sequences=num_return_sequences if do_sample else 1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
            seqs = [tokenizer.decode(gen[k, prompt_len:], skip_special_tokens=True).strip() for k in range(gen.shape[0])]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            seqs = []
            n_seq = num_return_sequences if do_sample else 1
            for _ in range(n_seq):
                with torch.no_grad():
                    g1 = model.generate(
                        **inp,
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        temperature=temperature if do_sample else None,
                        num_return_sequences=1,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=[tokenizer.eos_token_id, eot_id],
                    )
                seqs.append(tokenizer.decode(g1[0, prompt_len:], skip_special_tokens=True).strip())
        all_out.append(seqs)
    return all_out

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
    log_msg(f"Loaded official Stage-2 ExpressionDecoders: {list(decoders.keys())}")

    eval_units = prepare_eval_units(cellgemma_vocab, decoders)
    log_msg(f"Total independent evaluation units prepared: {len(eval_units)}")

    # 1. Geneformer embeddings with HGNC -> Ensembl mapping and strict dictionary filtering
    gf_model = AutoModel.from_pretrained("ctheodoris/Geneformer").to("cuda:0").eval()
    gf_vocab_size = int(gf_model.config.vocab_size)
    max_seq = int(getattr(gf_model.config, "max_position_embeddings", 2048))

    gf_files = list_repo_files("ctheodoris/Geneformer")
    tok_candidates = [f for f in gf_files if "token_dictionary" in f and f.endswith(".pkl")]
    gf_dict = None
    for tok_pkl in tok_candidates:
        with open(hf_hub_download("ctheodoris/Geneformer", tok_pkl), "rb") as f:
            cand = pickle.load(f)
        if len(cand) == gf_vocab_size or max(int(v) for v in cand.values()) < gf_vocab_size:
            gf_dict = cand
            log_msg(f"Selected Geneformer token dictionary: {tok_pkl} (len={len(cand)}, vocab_size={gf_vocab_size})")
            break
    if gf_dict is None:
        with open(hf_hub_download("ctheodoris/Geneformer", tok_candidates[0]), "rb") as f:
            cand = pickle.load(f)
        gf_dict = {k: int(v) for k, v in cand.items() if int(v) < gf_vocab_size}
        log_msg(f"Filtered Geneformer token dictionary {tok_candidates[0]} to vocab_size={gf_vocab_size} (kept={len(gf_dict)})")

    all_hgnc = sorted({g.upper() for u in eval_units for g in u["var_names"]})
    hgnc_to_ens = {}
    has_ensembl = any(str(k).startswith("ENSG") for k in list(gf_dict.keys())[:50])
    if not has_ensembl:
        hgnc_to_ens = {g: g for g in all_hgnc if g in gf_dict}
    else:
        import urllib.request
        # Use mygene.info batch query for fast, deterministic HGNC -> Ensembl Gene ID mapping
        for start in range(0, len(all_hgnc), 1000):
            chunk = all_hgnc[start:start + 1000]
            payload = json.dumps({"q": chunk, "scopes": "symbol", "species": "human", "fields": "ensembl.gene"}).encode("utf-8")
            req = urllib.request.Request(
                "https://mygene.info/v3/query",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                hits = json.loads(resp.read().decode("utf-8"))
            for h in hits:
                q = str(h.get("query", "")).upper()
                ens = h.get("ensembl")
                if not ens or q in hgnc_to_ens:
                    continue
                ens_list = ens if isinstance(ens, list) else [ens]
                for item in ens_list:
                    gid = item.get("gene") if isinstance(item, dict) else None
                    if gid and gid in gf_dict:
                        hgnc_to_ens[q] = gid
                        break
    if len(hgnc_to_ens) < 5000:
        raise RuntimeError(f"HGNC->Ensembl mapping matched only {len(hgnc_to_ens)} genes in Geneformer dictionary.")
    log_msg(f"Mapped {len(hgnc_to_ens)} / {len(all_hgnc)} HGNC genes to Geneformer Ensembl tokens.")

    gf_embs = {}
    unit_ctrl_for_gf = {}
    for u in eval_units:
        vlist = u["var_names"]
        c_vec = u["ctrl_mean"].copy()
        if u["dataset"] == "KOLF2.1J_CRISPRi":
            tg = u["unit_id"].split("_")[0].upper()
            if tg in vlist:
                c_vec[vlist.index(tg)] = 0.0
        unit_ctrl_for_gf[u["global_idx"]] = c_vec
        ranked_all = [vlist[k] for k in np.argsort(c_vec)[::-1] if c_vec[k] > 0]
        valid_ids = [int(gf_dict[hgnc_to_ens[g]]) for g in ranked_all if g in hgnc_to_ens][:max_seq]
        if len(valid_ids) < 100:
            raise RuntimeError(f"Unit {u['unit_id']} matched only {len(valid_ids)} Geneformer tokens.")
        t_in = torch.tensor([valid_ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            emb = gf_model(input_ids=t_in).last_hidden_state.mean(dim=1).cpu().numpy().ravel()
        gf_embs[u["global_idx"]] = emb

    del gf_model
    torch.cuda.empty_cache()
    log_msg("Extracted strict-vocabulary Geneformer (1152-dim) embeddings.")

    # 2. Out-of-fold Comparator Benchmarks (Zero_change, Mean_Shift, Ridge, LightGBM, Geneformer)
    bench_rows = []
    for ds_name in sorted(set(u["dataset"] for u in eval_units)):
        ds_u = [u for u in eval_units if u["dataset"] == ds_name]
        n_u = len(ds_u)
        n_genes = len(ds_u[0]["var_names"])
        Y_obs = np.stack([u["obs_delta"] for u in ds_u])
        X_ctrl = np.stack([u["ctrl_mean"] for u in ds_u])
        E_gf = np.stack([gf_embs[u["global_idx"]] for u in ds_u])
        mean_vec = ds_u[0]["mean_vec"]

        ms_preds = np.zeros_like(Y_obs)
        ridge_preds = np.zeros_like(Y_obs)
        lgbm_preds = np.zeros_like(Y_obs)
        gf_preds = np.zeros_like(Y_obs)

        kf = KFold(n_splits=min(5, n_u), shuffle=True, random_state=SEED)
        for tr, te in kf.split(X_ctrl):
            ms_vec = Y_obs[tr].mean(axis=0)
            ms_preds[te] = ms_vec

            # Zero-leakage Ridge and LightGBM fit strictly on baseline expression (no CellGemma mean_delta_global)
            X_g_tr = X_ctrl[tr].mean(axis=0, keepdims=True).T
            r_mod = Ridge(alpha=10.0).fit(X_g_tr, ms_vec)
            l_mod = LGBMRegressor(n_estimators=100, random_state=SEED, verbose=-1).fit(X_g_tr, ms_vec)
            gf_mod = Ridge(alpha=1.0).fit(E_gf[tr], Y_obs[tr])

            for ti in te:
                X_g_te = X_ctrl[ti:ti + 1].T
                ridge_preds[ti] = r_mod.predict(X_g_te)
                lgbm_preds[ti] = l_mod.predict(X_g_te)
                gf_preds[ti] = gf_mod.predict(E_gf[ti:ti + 1]).ravel()

        for i, u in enumerate(ds_u):
            for m_name, p_vec in [
                ("Zero_change", np.zeros(n_genes, dtype=np.float32)),
                ("Mean_Shift", ms_preds[i]),
                ("Ridge", ridge_preds[i]),
                ("LightGBM", lgbm_preds[i]),
                ("Geneformer", gf_preds[i]),
            ]:
                met = compute_metrics(u["obs_delta"], p_vec)
                bench_rows.append({
                    "dataset": ds_name,
                    "unit_id": u["unit_id"],
                    "tier": u["tier"],
                    "model": m_name,
                    **met,
                })

    # 3. Official Two-Stage CellGemma Inference (2 stochastic draws at temperature=0.7)
    log_msg("Loading google/cellgemma-e4b across 2x Tesla T4 GPUs...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.bfloat16
    ).eval()
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    torch.manual_seed(SEED)
    saved_meta = []
    saved_obs, saved_ctrl, saved_mean_vec = [], [], []
    saved_s1_pred, saved_s2_pred, saved_s2_res = [], [], []
    saved_tokens_d1, saved_tokens_d2, saved_jaccard_sc = [], [], []

    for idx, u in enumerate(eval_units):
        t0 = time.time()
        ptext = build_perturbation_text(u["dataset"], u["unit_id"], kg_sentences)
        src_str = top_genes(u["ctrl_mean"], u["var_names"], k=1000)
        mpred_str = top_genes(u["baseline"], u["var_names"], k=1000)
        prompt = (
            f"{PREAMBLE}\n\n{ptext}\n\n"
            f"Source: {src_str}\n\n"
            f"Mean Global prediction: {mpred_str}\n"
            "Target: "
        )

        draws = generate_batch_texts(
            model, tokenizer, [prompt], eot_id=eot_id,
            max_new_tokens=512, do_sample=True, temperature=0.7, num_return_sequences=2
        )[0]

        dec_mod, _ = decoders[DECODER_MAP[u["dataset"]]]
        s1_a, res_a, lfc_a, tok_a = reconstruct_stage1_and_stage2(
            draws[0], u["var_names"], u["ctrl_mean"], u["baseline"], dec_mod
        )
        s1_b, res_b, lfc_b, tok_b = reconstruct_stage1_and_stage2(
            draws[1], u["var_names"], u["ctrl_mean"], u["baseline"], dec_mod
        )

        set_a, set_b = set(tok_a), set(tok_b)
        jaccard_sc = len(set_a & set_b) / max(len(set_a | set_b), 1) if (set_a or set_b) else 0.0

        s1_mean = 0.5 * (s1_a + s1_b)
        s2_lfc_mean = 0.5 * (lfc_a + lfc_b)
        s2_res_mean = 0.5 * (res_a + res_b)

        met_s1 = compute_metrics(u["obs_delta"], s1_mean)
        met_s1["n_signed_tokens"] = round(0.5 * (len(tok_a) + len(tok_b)), 1)
        met_s1["self_consistency_jaccard"] = round(float(jaccard_sc), 4)
        bench_rows.append({
            "dataset": u["dataset"], "unit_id": u["unit_id"], "tier": u["tier"],
            "model": "CellGemma_Stage1", **met_s1
        })

        met_s2 = compute_metrics(u["obs_delta"], s2_lfc_mean)
        met_s2["n_signed_tokens"] = len(tok_a)
        met_s2["self_consistency_jaccard"] = round(float(jaccard_sc), 4)
        bench_rows.append({
            "dataset": u["dataset"], "unit_id": u["unit_id"], "tier": u["tier"],
            "model": "CellGemma", **met_s2
        })

        saved_meta.append({
            "dataset": u["dataset"],
            "unit_id": u["unit_id"],
            "tier": u["tier"],
            "decoder": DECODER_MAP[u["dataset"]],
            "self_consistency_jaccard": round(float(jaccard_sc), 4),
        })
        saved_obs.append(u["obs_delta"])
        saved_ctrl.append(u["ctrl_mean"])
        saved_mean_vec.append(u["mean_vec"])
        saved_s1_pred.append(s1_a)
        saved_s2_pred.append(s2_lfc_mean)
        saved_s2_res.append(s2_res_mean)
        saved_tokens_d1.append(tok_a)
        saved_tokens_d2.append(tok_b)
        saved_jaccard_sc.append(float(jaccard_sc))

        if (idx + 1) % 5 == 0 or (idx + 1) == len(eval_units):
            log_msg(
                f"CellGemma: {idx + 1}/{len(eval_units)} done "
                f"({round(time.time() - t0, 1)}s | tok={len(tok_a)} | SC_Jaccard={jaccard_sc:.3f})"
            )

    bench_df = pd.DataFrame(bench_rows)
    summary_df = bench_df.groupby(["dataset", "tier", "model"], as_index=False)[
        ["spearman_r", "pearson_r", "mse", "direction_acc_top100", "precision_at_20", "auroc_top100", "pred_l2_norm"]
    ].mean().round(4)

    bench_df.to_csv(OUT_DIR / "gate3a_benchmark_per_unit.csv", index=False)
    bench_df.to_csv(OUT_DIR / "gate3a_benchmark_per_perturbation.csv", index=False)
    summary_df.to_csv(OUT_DIR / "gate3a_summary_by_dataset.csv", index=False)
    summary_df.to_csv(OUT_DIR / "gate3a_summary_by_model.csv", index=False)

    np.savez_compressed(
        OUT_DIR / "gate3_predictions.npz",
        meta=json.dumps(saved_meta),
        obs=np.array(saved_obs, dtype=object),
        ctrl=np.array(saved_ctrl, dtype=object),
        mean_vec=np.array(saved_mean_vec, dtype=object),
        cg_stage1=np.array(saved_s1_pred, dtype=object),
        cg_pred=np.array(saved_s2_pred, dtype=object),
        cg_stage2_res=np.array(saved_s2_res, dtype=object),
        cg_tokens=json.dumps(saved_tokens_d1),
        cg_tokens_d2=json.dumps(saved_tokens_d2),
        jaccard_sc=np.array(saved_jaccard_sc, dtype=np.float32),
    )

    rep = {
        "n_units": len(eval_units),
        "models": sorted(bench_df["model"].unique().tolist()),
        "summary_by_dataset": summary_df.to_dict(orient="records"),
    }
    with open(OUT_DIR / "gate3a_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    log_msg("=== GATE 3A CANONICAL BENCHMARK COMPLETE ===")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
