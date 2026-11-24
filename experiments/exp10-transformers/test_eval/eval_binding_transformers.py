"""Test-set evaluation of Nathan's two binding transformers (Experiment 10, multi-task notebook).

Model code copied from experiments/exp10-transformers/tf_binding_multitask_transformer.ipynb (cell 16).
Both checkpoints: d_model=32, 7 encoder layers, full attention (neighbour_attention=False), 29 bp input.
  seqonly              : binding loss only (shape_loss_weight=0 in both stages)
  seqonly_for_first_10 : stage 1 binding only (10 epochs), stage 2 binding + shape (multi-task)
Data: ctcf_dataset.load_sites (same sites/split as every other experiment).
Checkpoints: the two .pth files in experiments/exp10-transformers/ (Nathan's Colab runs).
Usage (from the repo root): python experiments/exp10-transformers/test_eval/eval_binding_transformers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch as T
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO, MODELS, OUT = HERE.parents[2], HERE.parent, HERE / "results"
sys.path.insert(0, str(REPO))
from ctcf_dataset import load_sites, split_of  # noqa: E402

N_BOOT = 1000


# ---------------- model (verbatim from Nathan's notebook) ----------------
class Positional_Encoding(nn.Module):
    def __init__(self, max_len=5000, d_model=256):
        super().__init__()
        self.register_buffer('pe', T.zeros(max_len, d_model))
        self.pe[:, 0::2] = T.sin(T.arange(max_len).unsqueeze(1) / (10000 ** (T.arange(0, d_model, 2) / d_model)))
        self.pe[:, 1::2] = T.cos(T.arange(max_len).unsqueeze(1) / (10000 ** (T.arange(1, d_model, 2) / d_model)))

    def forward(self, x):
        return x + self.pe[:x.size(1)]


class Feed_Forward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))


class Encoder_Module(nn.Module):
    def __init__(self, d_model=256, h=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.multi_head_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=h, batch_first=True)
        self.feed_forward = Feed_Forward(d_model)

    def forward(self, x, attn_mask=None):
        n1 = self.norm1(x)
        x = x + self.multi_head_attention(query=n1, key=n1, value=n1, attn_mask=attn_mask)[0]
        return x + self.feed_forward(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, num_input_embeddings=4, d_model=512, num_stack=7, seq_len=29):
        super().__init__()
        self.input_embedding = nn.Embedding(num_input_embeddings, d_model)
        self.pos_encoding = Positional_Encoding(d_model=d_model)
        self.encoders = nn.ModuleList([Encoder_Module(d_model=d_model) for _ in range(num_stack)])
        self.encoder_final_norm = nn.LayerNorm(d_model)
        self.register_buffer('attention_mask', None)          # full attention
        self.shape_projection = nn.Linear(d_model, 13)
        self.binding_predictor = nn.Sequential(nn.Linear(15 * d_model, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.pos_encoding(self.input_embedding(x))
        for enc in self.encoders:
            h = enc(h, attn_mask=self.attention_mask)
        h = self.encoder_final_norm(h)[:, 7:22, :]
        return torch.sigmoid(self.binding_predictor(h.reshape(h.size(0), -1)))


# ---------------- data ----------------
sites = load_sites(shapes=False)
sites["split"] = split_of(sites["chrom"])
ok = sites["sequence"].str.fullmatch("[ACGT]{29}")
if not ok.all():
    print(f"dropping {(~ok).sum()} sequences that are not 29 bp ACGT")
    sites = sites[ok].reset_index(drop=True)
lut = np.full(256, -1, np.int64)
for i, c in enumerate("ACGT"):
    lut[ord(c)] = i
tokens = torch.from_numpy(lut[np.frombuffer("".join(sites["sequence"]).encode(), np.uint8)].reshape(-1, 29))
print(sites.groupby(["split", "label"]).size().unstack())

# ---------------- predictions ----------------
torch.set_num_threads(4)
names = {"binding_only": "stage2_full_attention_dmodel32_seqonly.pth",
         "binding_shape": "stage2_full_attention_dmodel32_seqonly_for_first_10.pth"}
for name, fname in names.items():
    model = Transformer(d_model=32, num_stack=7, seq_len=29)
    state = torch.load(MODELS / fname, map_location="cpu", weights_only=True)
    state.pop("attention_mask", None)
    print(name, model.load_state_dict(state, strict=True))
    model.eval()
    with torch.no_grad():
        sites[f"prob_{name}"] = torch.cat([model(tokens[i:i + 4096]) for i in range(0, len(tokens), 4096)]
                                          ).squeeze(1).numpy()

OUT.mkdir(parents=True, exist_ok=True)
sites[sites["split"] == "test"][["chrom", "start", "end", "label", "prob_binding_only", "prob_binding_shape"]
                                ].to_csv(OUT / "transformer_test_predictions.csv", index=False)

# ---------------- metrics ----------------
rng = np.random.default_rng(0)
rows = []
for split in ["val", "test"]:
    d = sites[sites["split"] == split]
    y = d["label"].to_numpy()
    for name in names:
        p = d[f"prob_{name}"].to_numpy()
        rows.append({"split": split, "model": name, "n": len(y), "accuracy": accuracy_score(y, p >= 0.5),
                     "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)})
res = pd.DataFrame(rows)

# bootstrap CIs on test (single models) + paired difference
d = sites[sites["split"] == "test"]
y, pa, pb = d["label"].to_numpy(), d["prob_binding_only"].to_numpy(), d["prob_binding_shape"].to_numpy()
boot = {"roc_a": [], "roc_b": [], "pr_a": [], "pr_b": []}
for _ in range(N_BOOT):
    i = rng.integers(0, len(y), len(y))
    boot["roc_a"].append(roc_auc_score(y[i], pa[i])); boot["roc_b"].append(roc_auc_score(y[i], pb[i]))
    boot["pr_a"].append(average_precision_score(y[i], pa[i])); boot["pr_b"].append(average_precision_score(y[i], pb[i]))
boot = {k: np.array(v) for k, v in boot.items()}
ci = lambda v: np.percentile(v, [2.5, 97.5])
for name, k in [("binding_only", "a"), ("binding_shape", "b")]:
    m = (res["split"] == "test") & (res["model"] == name)
    res.loc[m, ["roc_lo", "roc_hi"]] = ci(boot[f"roc_{k}"])
    res.loc[m, ["pr_lo", "pr_hi"]] = ci(boot[f"pr_{k}"])
res.to_csv(OUT / "transformer_test_metrics.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))
d_roc = roc_auc_score(y, pb) - roc_auc_score(y, pa)
d_pr = average_precision_score(y, pb) - average_precision_score(y, pa)
print(f"\nPaired difference (binding+shape - binding only), test:")
print(f"  ROC-AUC {d_roc:+.4f}  95% CI {ci(boot['roc_b'] - boot['roc_a']).round(4)}")
print(f"  PR-AUC  {d_pr:+.4f}  95% CI {ci(boot['pr_b'] - boot['pr_a']).round(4)}")
print(f"  correlation of the two models' test probabilities: {np.corrcoef(pa, pb)[0, 1]:.3f}")
