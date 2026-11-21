"""Experiment 7: tuned MLP and CNN on sequence vs sequence + shape (and an ensemble later).

Nathan's request: tune MLPs and his CNN (conv1.ipynb) for both tasks, any depth / width,
regularization if needed, NO standardization, and find the best score each can reach.

Protocol (so the test score stays honest):
  - Same sites and split as everything else (ctcf_dataset.py): train / validation chr8, chr9, chrX /
    test chr6, chr7.
  - Random search: the SAME sampled configurations are run on every input, so no input gets
    more tuning than another. Early stopping and model choice use the VALIDATION chromosomes only.
  - The best configuration per (model, input) is retrained with N_SEEDS seeds; the seed average is
    scored on test once. Validation and test predictions are saved per site for the ensemble.

Inputs:
  seq        : 15 bp core one-hot                    (Nathan's "seq")
  seq+shape  : 15 bp core one-hot + 189 shape values  (Nathan's "seq+shape")
  seq29      : 29 bp one-hot (core + flanks). Fair comparison: Deep DNAshape uses the flanks
               to compute the core's shape (Experiment 6)
Models:
  mlp : flattened input, 1-4 hidden layers (Nathan's DynamicClassifier + dropout / weight decay)
  cnn : Nathan's ConvClassifier generalized (1-3 conv layers, kernel, channels, flatten head).
        seq+shape input = 17 channels x 15 positions, exactly as in conv1.ipynb.

Usage (from the repo root):
  python experiments/exp7-tuned-models/tune.py --trials 10      # random search, MLP + CNN (resumable)
  python experiments/exp7-tuned-models/tune.py --optuna 40      # Optuna TPE search, MLP only (resumable)
  python experiments/exp7-tuned-models/tune.py --final          # retrain best of each search, score test once

The random search ran 20 MLP configurations; the CNN random search stopped at 6 of 10 (the machine ran
low on memory; the CNN is ~10x slower on CPU) and is replaced by the CNN Optuna search on Colab
(exp7_optuna_cnn_colab.ipynb, GPU, 30 trials per input), whose seed-averaged predictions --final reads.
The first N configurations are the same for any --trials value (fixed sampling order).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
import ctcf_dataset as ds  # noqa: E402

RESULTS = HERE / "results"
SEARCH_FILE = RESULTS / "search.csv"
OPTUNA_FILE = RESULTS / "optuna_mlp.csv"
OPTUNA_CNN_FILE = RESULTS / "optuna_cnn.csv"      # from exp7_optuna_cnn_colab.ipynb (GPU)
MAX_EPOCHS = 40
PATIENCE = 5
N_SEEDS = 3
N_BOOT = 1000
INPUTS = ["seq", "seq+shape", "seq29"]
MODELS = ["mlp", "cnn"]
torch.set_num_threads(8)


# ---------------------------------------------------------------- data
def one_hot(seqs):
    lut = np.full(256, -1, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    idx = np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
    out = np.zeros(idx.shape + (4,), dtype=np.float32)
    r, c = np.nonzero(idx >= 0)
    out[r, c, idx[r, c]] = 1.0
    return out                                                     # (N, L, 4)


def shape_tensor(shape):
    """(N, 189) position-major -> (N, 13, 15); position 15 has only the 7 base features (as conv1.ipynb)."""
    n = len(shape)
    out = np.zeros((n, 13, 15), dtype=np.float32)
    out[:, :, :14] = shape[:, :182].reshape(n, 14, 13).transpose(0, 2, 1)
    out[:, :7, 14] = shape[:, 182:]
    return out


def load_data():
    df = ds.load_sites(shapes=True)
    cols = ds.shape_columns(df)
    expected = [f"{f}_{p}" for p in range(1, 15) for f in
                ["shear", "stretch", "stagger", "buckle", "prot", "opening", "mgw",
                 "shift", "slide", "rise", "tilt", "roll", "helt"]] + \
               [f"{f}_15" for f in ["shear", "stretch", "stagger", "buckle", "prot", "opening", "mgw"]]
    assert cols == expected, "shape columns are not in the position-major order the CNN expects"
    oh = one_hot(df["sequence"].tolist())                          # (N, 29, 4)
    core = oh[:, ds.FLANK:ds.FLANK + ds.CORE, :]                   # (N, 15, 4)
    shape = df[cols].to_numpy(dtype=np.float32)                    # raw values, no standardization
    # channels-first tensors for the CNN; the MLP flattens them
    X = {"seq": core.transpose(0, 2, 1).copy(),                                         # (N, 4, 15)
         "seq+shape": np.concatenate([core.transpose(0, 2, 1), shape_tensor(shape)], 1),  # (N, 17, 15)
         "seq29": oh.transpose(0, 2, 1).copy()}                                         # (N, 4, 29)
    y = df["label"].to_numpy().astype(np.float32)
    split = ds.split_of(df["chrom"])
    meta = df[["chrom", "start", "end", "strand", "label"]].reset_index(drop=True)
    return X, y, split, meta


# ---------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        layers, d = [nn.Flatten()], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)                              # logits


class CNN(nn.Module):
    def __init__(self, in_ch, length, n_conv, channels, kernel, hidden, dropout):
        super().__init__()
        layers, c = [], in_ch
        for _ in range(n_conv):
            layers += [nn.Conv1d(c, channels, kernel, padding=kernel // 2), nn.ReLU(), nn.Dropout(dropout)]
            c = channels
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels * length, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.conv(x)).squeeze(1)


def sample_config(rng, model):
    cfg = {"lr": float(rng.choice([3e-4, 1e-3, 3e-3])),
           "weight_decay": float(rng.choice([0.0, 1e-5, 1e-4, 1e-3])),
           "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3, 0.5])),
           "batch_size": int(rng.choice([256, 512]))}
    if model == "mlp":
        n = int(rng.integers(1, 5))
        width = int(rng.choice([64, 128, 256, 512, 1024]))
        shrink = bool(rng.random() < 0.5)                          # funnel (halve each layer) or constant
        cfg["hidden"] = [max(16, width // (2 ** i)) if shrink else width for i in range(n)]
    else:
        cfg.update({"n_conv": int(rng.integers(1, 4)), "channels": int(rng.choice([32, 64, 128, 256])),
                    "kernel": int(rng.choice([3, 5, 7, 9])), "hidden": int(rng.choice([32, 64, 128, 256]))})
    return cfg


def build(model, cfg, x_shape):
    ch, length = x_shape[1], x_shape[2]
    if model == "mlp":
        return MLP(ch * length, cfg["hidden"], cfg["dropout"])
    return CNN(ch, length, cfg["n_conv"], cfg["channels"], cfg["kernel"], cfg["hidden"], cfg["dropout"])


# ---------------------------------------------------------------- training
def predict(net, X, bs=4096):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(net(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def train(model, cfg, X, y, tr, va, seed):
    """AdamW + BCE; early stopping on validation ROC-AUC. Returns best net, best epoch, best val AUC."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(model, cfg, X.shape)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    best = (-1.0, 0, None)
    bad = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), cfg["batch_size"]):
            b = order[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(net(torch.from_numpy(Xtr[b])), torch.from_numpy(ytr[b]))
            loss.backward()
            opt.step()
        auc = roc_auc_score(yva, predict(net, Xva))
        if auc > best[0] + 1e-5:
            best, bad = (auc, epoch, {k: v.clone() for k, v in net.state_dict().items()}), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best[2])
    return net, best[1], best[0]


# ---------------------------------------------------------------- search and final
def search(X, y, split, n_trials):
    RESULTS.mkdir(exist_ok=True)
    done = pd.read_csv(SEARCH_FILE) if SEARCH_FILE.exists() else pd.DataFrame()
    tr, va = split == "train", split == "val"
    for model in MODELS:
        rng = np.random.default_rng({"mlp": 1, "cnn": 2}[model])
        configs = [sample_config(rng, model) for _ in range(n_trials)]   # same configs for every input
        for t, cfg in enumerate(configs):
            for inp in INPUTS:
                if len(done) and ((done["model"] == model) & (done["trial"] == t) & (done["input"] == inp)).any():
                    continue
                start = time.time()
                net, epoch, val_auc = train(model, cfg, X[inp], y, tr, va, seed=0)
                p = predict(net, X[inp][va])
                row = {"model": model, "trial": t, "input": inp, "config": json.dumps(cfg),
                       "best_epoch": epoch, "val_roc_auc": val_auc,
                       "val_accuracy": accuracy_score(y[va], p >= 0.5), "seconds": round(time.time() - start)}
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                done.to_csv(SEARCH_FILE, index=False)                    # saved after every run (resumable)
                print(f"{model} trial {t:2d} {inp:10s} val AUC {val_auc:.4f} acc {row['val_accuracy']:.4f} "
                      f"epoch {epoch:2d} ({row['seconds']} s)  {cfg}", flush=True)


def optuna_search(X, y, split, n_trials):
    """Bayesian search (Optuna TPE) for the MLP over the SAME ranges as the random search.
    One study per input, same budget and sampler seed for each, objective = validation ROC-AUC."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    RESULTS.mkdir(exist_ok=True)
    done = pd.read_csv(OPTUNA_FILE) if OPTUNA_FILE.exists() else pd.DataFrame()
    tr, va = split == "train", split == "val"
    for inp in INPUTS:
        prev = done[done["input"] == inp] if len(done) else pd.DataFrame()
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=len(prev)))  # new seed on resume, else repeats
        for _, r in prev.iterrows():                        # resume: replay finished trials
            study.add_trial(optuna.trial.create_trial(params=json.loads(r["params"]),
                                                      distributions=_optuna_space(), value=r["val_roc_auc"]))

        def objective(trial):
            p = {k: (trial.suggest_int(k, d.low, d.high) if hasattr(d, "low")
                     else trial.suggest_categorical(k, d.choices))
                 for k, d in _optuna_space().items()}
            n, width, shrink = p["n_layers"], p["width"], p["shrink"]
            cfg = {"lr": p["lr"], "weight_decay": p["weight_decay"], "dropout": p["dropout"],
                   "batch_size": p["batch_size"],
                   "hidden": [max(16, width // (2 ** i)) if shrink else width for i in range(n)]}
            start = time.time()
            net, epoch, val_auc = train("mlp", cfg, X[inp], y, tr, va, seed=0)
            acc = accuracy_score(y[va], predict(net, X[inp][va]) >= 0.5)
            row = {"model": "mlp", "trial": trial.number, "input": inp, "config": json.dumps(cfg),
                   "params": json.dumps(p), "best_epoch": epoch, "val_roc_auc": val_auc, "val_accuracy": acc,
                   "seconds": round(time.time() - start)}
            nonlocal done
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(OPTUNA_FILE, index=False)
            print(f"optuna mlp {inp:10s} trial {trial.number:2d} val AUC {val_auc:.4f} acc {acc:.4f} "
                  f"epoch {epoch:2d} ({row['seconds']} s)  {cfg}", flush=True)
            return val_auc

        remaining = n_trials - len(prev)
        if remaining > 0:
            study.optimize(objective, n_trials=remaining)


def _optuna_space():
    from optuna.distributions import CategoricalDistribution as Cat, IntDistribution
    return {"n_layers": IntDistribution(1, 4), "width": Cat([64, 128, 256, 512, 1024]),
            "shrink": Cat([True, False]), "lr": Cat([3e-4, 1e-3, 3e-3]),
            "weight_decay": Cat([0.0, 1e-5, 1e-4, 1e-3]), "dropout": Cat([0.0, 0.1, 0.2, 0.3, 0.5]),
            "batch_size": Cat([256, 512])}


def boot_ci(y, p, metric, rng):
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        vals.append(metric(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def final(X, y, split, meta):
    s = pd.read_csv(SEARCH_FILE).assign(search="random")
    # The CNN random search stopped at 6 of 10 configurations (the machine ran low on memory); it is
    # replaced by the CNN Optuna search on Colab (30 trials per input), so it is not retrained here.
    s = s[s["model"] != "cnn"]
    for f in [OPTUNA_FILE, OPTUNA_CNN_FILE]:
        if f.exists():
            s = pd.concat([s, pd.read_csv(f).assign(search="optuna")], ignore_index=True)
    tr, va, te = split == "train", split == "val", split == "test"
    # CNN Optuna search ran on Colab (GPU), which also retrained its best configs with N_SEEDS seeds:
    # use its saved predictions, after checking they are for the same sites in the same order
    colab = {}
    if (RESULTS / "cnn_optuna_predictions_val.csv").exists():
        for part, mask in [("val", va), ("test", te)]:
            c = pd.read_csv(RESULTS / f"cnn_optuna_predictions_{part}.csv")
            ref = meta[mask].reset_index(drop=True)
            assert (c[["chrom", "start", "end", "strand", "label"]].astype(str).to_numpy()
                    == ref[["chrom", "start", "end", "strand", "label"]].astype(str).to_numpy()).all(), \
                f"Colab {part} predictions are not for the same sites"
            colab[part] = c
    rng = np.random.default_rng(0)
    rows, preds = [], {}
    groups = []
    for (search_kind, model, inp), g in s.groupby(["search", "model", "input"]):
        groups.append(f"{model}-{search_kind}")
        best = g.sort_values("val_roc_auc", ascending=False).iloc[0]
        cfg = json.loads(best["config"])
        name = f"{model}-{search_kind}:{inp}"
        cache = RESULTS / "final_cache" / f"{name.replace(':', '_').replace('+', 'plus')}_trial{int(best['trial'])}.npz"
        if colab and name in colab["val"].columns:
            pv, pt = colab["val"][name].to_numpy(), colab["test"][name].to_numpy()
        elif cache.exists():                     # retrained in an earlier (interrupted) run
            c = np.load(cache)
            pv, pt = c["val"], c["test"]
        else:
            pv, pt = [], []
            for seed in range(N_SEEDS):
                net, _, _ = train(model, cfg, X[inp], y, tr, va, seed=seed)
                pv.append(predict(net, X[inp][va]))
                pt.append(predict(net, X[inp][te]))
            pv, pt = np.mean(pv, 0), np.mean(pt, 0)
            cache.parent.mkdir(exist_ok=True)
            np.savez(cache, val=pv, test=pt)
        preds[name] = (pv, pt)
        lo, hi = boot_ci(y[te], pt, roc_auc_score, rng)
        rows.append({"model": f"{model}-{search_kind}", "input": inp, "n_trials": len(g),
                     "trial": int(best["trial"]), "config": best["config"],
                     "val_roc_auc": roc_auc_score(y[va], pv), "val_accuracy": accuracy_score(y[va], pv >= 0.5),
                     "test_roc_auc": roc_auc_score(y[te], pt), "test_roc_auc_lo": lo, "test_roc_auc_hi": hi,
                     "test_pr_auc": average_precision_score(y[te], pt),
                     "test_accuracy": accuracy_score(y[te], pt >= 0.5)})
        print(f"final {name:16s} val acc {rows[-1]['val_accuracy']:.4f}  test AUC {rows[-1]['test_roc_auc']:.4f} "
              f"acc {rows[-1]['test_accuracy']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "final.csv", index=False)

    # per-site predictions for the ensemble (Nathan's transformer can be merged on chrom/start/end/strand)
    for part, mask, k in [("val", va, 0), ("test", te, 1)]:
        out = meta[mask].reset_index(drop=True).copy()
        for name, pr in preds.items():
            out[name] = pr[k]
        out.to_csv(RESULTS / f"predictions_{part}.csv", index=False)

    # paired differences on test: does shape add? (seq+shape - seq, seq+shape - seq29)
    deltas = []
    for model in dict.fromkeys(groups):
        for a, b in [("seq+shape", "seq"), ("seq+shape", "seq29"), ("seq29", "seq")]:
            pa, pb = preds[f"{model}:{a}"][1], preds[f"{model}:{b}"][1]
            yt = y[te]
            d = roc_auc_score(yt, pa) - roc_auc_score(yt, pb)
            vals = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(yt), len(yt))
                vals.append(roc_auc_score(yt[i], pa[i]) - roc_auc_score(yt[i], pb[i]))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            deltas.append({"model": model, "a": a, "b": b, "delta_test_roc_auc": d, "ci_lo": lo, "ci_hi": hi,
                           "delta_test_accuracy": accuracy_score(yt, pa >= .5) - accuracy_score(yt, pb >= .5)})
    pd.DataFrame(deltas).to_csv(RESULTS / "deltas.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).drop(columns="config").round(4).to_string(index=False))
    print(pd.DataFrame(deltas).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--optuna", type=int, default=0, help="Optuna TPE trials per input for the MLP")
    args = ap.parse_args()
    X, y, split, meta = load_data()
    print({k: v.shape for k, v in X.items()}, flush=True)
    if args.final:
        final(X, y, split, meta)
    elif args.optuna:
        optuna_search(X, y, split, args.optuna)
    else:
        search(X, y, split, args.trials)


if __name__ == "__main__":
    main()
