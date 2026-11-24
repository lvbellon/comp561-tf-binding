"""Test-set version of Nathan's all_log_reg_tests.ipynb: logistic regression on 15 bp sequence
+ Deep DNAshape vs + shapes predicted by his small transformers (transformer_8 / transformer_16).

Same features, scaler and C values as his notebook (C picked by his 5-fold CV on train).
Usage (from the repo root): python experiments/exp10-transformers/test_eval/eval_logreg_predicted_shapes.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch as T
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO, OUT = HERE.parents[2], HERE / "results"
EXP10 = REPO / "experiments" / "exp10-transformers"
sys.path.insert(0, str(REPO))
from ctcf_dataset import load_sites, shape_columns, split_of  # noqa: E402

N_BOOT = 1000
BEST_C = {"seq": 3.16, "seq+deep_dnashape": 31.6, "seq+transformer_8_shapes": 100,
          "seq+transformer_16_shapes": 10, "deep_dnashape": 1, "transformer_8_shapes": 100,
          "transformer_16_shapes": 3.16}


# ---------------- shape-predicting transformer (from Nathan's notebook) ----------------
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


def neighbour_mask(size):
    m = torch.ones((size, size), dtype=torch.bool)
    idx = torch.arange(size)
    m[torch.abs(idx[:, None] - idx[None, :]) <= 1] = False
    return m


class ShapeTransformer(nn.Module):
    def __init__(self, d_model, num_stack=7, seq_len=29):
        super().__init__()
        self.input_embedding = nn.Embedding(4, d_model)
        self.pos_encoding = Positional_Encoding(d_model=d_model)
        self.encoders = nn.ModuleList([Encoder_Module(d_model=d_model) for _ in range(num_stack)])
        self.encoder_final_norm = nn.LayerNorm(d_model)
        self.register_buffer('attention_mask', neighbour_mask(seq_len))
        self.shape_projection = nn.Linear(d_model, 13)

    def run(self, x):
        with torch.no_grad():
            h = self.pos_encoding(self.input_embedding(x))
            for enc in self.encoders:
                h = enc(h, attn_mask=self.attention_mask)
            h = self.encoder_final_norm(h)[:, 7:22, :]
            return self.shape_projection(h).reshape(h.size(0), -1)[:, :189]


# ---------------- data and features ----------------
sites = load_sites(shapes=True)
split = split_of(sites["chrom"])
y = sites["label"].to_numpy()
lut = np.full(256, -1, np.int64)
for i, c in enumerate("ACGT"):
    lut[ord(c)] = i
tok = lut[np.frombuffer("".join(sites["sequence"]).encode(), np.uint8)].reshape(-1, 29)
assert (tok >= 0).all()
onehot15 = np.eye(4, dtype=np.float32)[tok[:, 7:22]].reshape(len(tok), -1)          # 60 features
deep = sites[shape_columns(sites)].to_numpy(np.float32)                              # 189 features
del sites

torch.set_num_threads(4)
pred = {}
for d in (8, 16):
    m = ShapeTransformer(d_model=d)
    m.load_state_dict(torch.load(EXP10 / f"d{d}_transformer.pth", map_location="cpu", weights_only=True))
    m.eval()
    t = torch.from_numpy(tok)
    pred[d] = torch.cat([m.run(t[i:i + 4096]) for i in range(0, len(t), 4096)]).numpy()
    r = np.corrcoef(pred[d][split == "test"].ravel(), deep[split == "test"].ravel())[0, 1]
    print(f"transformer_{d}: correlation with Deep DNAshape on test = {r:.3f}")

X = {"seq": onehot15, "deep_dnashape": deep, "transformer_8_shapes": pred[8],
     "transformer_16_shapes": pred[16]}
for k in ["deep_dnashape", "transformer_8_shapes", "transformer_16_shapes"]:
    X[f"seq+{k}"] = np.hstack([onehot15, X[k]])

# ---------------- fit, predict ----------------
tr, va, te = split == "train", split == "val", split == "test"
P_te, rows = {}, []
for name, C in BEST_C.items():
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[name][tr], y[tr])
    pv, pt = clf.predict_proba(X[name][va])[:, 1], clf.predict_proba(X[name][te])[:, 1]
    P_te[name] = pt
    rows.append({"features": name, "n_features": X[name].shape[1], "C": C,
                 "val_accuracy": accuracy_score(y[va], pv >= 0.5), "val_roc_auc": roc_auc_score(y[va], pv),
                 "test_accuracy": accuracy_score(y[te], pt >= 0.5), "test_roc_auc": roc_auc_score(y[te], pt),
                 "test_pr_auc": average_precision_score(y[te], pt)})
    print(rows[-1])

# ---------------- paired bootstrap on test ----------------
yt = y[te]
rng = np.random.default_rng(0)
B = {k: [] for k in P_te}
for _ in range(N_BOOT):
    i = rng.integers(0, len(yt), len(yt))
    for k, p in P_te.items():
        B[k].append(roc_auc_score(yt[i], p[i]))
B = {k: np.array(v) for k, v in B.items()}
res = pd.DataFrame(rows)
res[["test_roc_lo", "test_roc_hi"]] = [np.percentile(B[k], [2.5, 97.5]) for k in res["features"]]
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / "logreg_transformer_shapes_metrics.csv", index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))

pairs = [("seq+deep_dnashape", "seq"), ("seq+transformer_16_shapes", "seq"), ("seq+transformer_8_shapes", "seq"),
         ("seq+transformer_16_shapes", "seq+deep_dnashape"), ("transformer_16_shapes", "deep_dnashape")]
diff = []
for a, b in pairs:
    dv = B[a] - B[b]
    diff.append({"comparison": f"{a} - {b}",
                 "delta_test_roc_auc": roc_auc_score(yt, P_te[a]) - roc_auc_score(yt, P_te[b]),
                 "ci_lo": np.percentile(dv, 2.5), "ci_hi": np.percentile(dv, 97.5)})
diff = pd.DataFrame(diff)
diff.to_csv(OUT / "logreg_transformer_shapes_paired.csv", index=False)
print(diff.round(4).to_string(index=False))
