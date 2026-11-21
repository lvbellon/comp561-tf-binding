"""Exp 1, robustness check: a NON-LINEAR probe (small MLP) next to the linear ridge probe.

The main probe (probe.py) is linear on purpose: if a simple model reads shape, the
information is clearly in the embeddings. But "residual shape" in Exp 2 then means
"what a LINEAR probe cannot read". This script asks how much more a non-linear probe
reads, on the same rows, same split, same layers:

  ridge  : RidgeCV, as in probe.py
  mlp    : MLPRegressor, one hidden layer (default 256 units), early stopping
  kmer   : k-mer lookup baseline from probe.py (local sequence only)

If mlp ~ ridge, the linear probe was not the bottleneck and Exp 2's residual is real.
If mlp >> ridge, the embeddings hold more shape than the linear probe shows.

Outputs (experiments/exp1-probing/results/<model_tag>/):
  probe_mlp_vs_ridge.csv   layer, feature, ridge_r2, mlp_r2, kmer_r2

Usage (from the repo root, after embed.py):
  python experiments/exp1-probing/probe_mlp.py --model-tag hyenadna-medium-160k-seqlen-hf --layers 2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe as pr  # noqa: E402  (same rows, split and baselines as the main probe)

ds = pr.ds


def mlp_r2(X, Y, tr, te, hidden, max_rows, seed):
    """MLP probe: standardized X and Y, early stopping on 10% of the training rows."""
    rng = np.random.default_rng(seed)
    tr_idx = np.flatnonzero(tr)
    if len(tr_idx) > max_rows:
        tr_idx = np.sort(rng.choice(tr_idx, max_rows, replace=False))
    xs, ys = StandardScaler().fit(X[tr_idx]), StandardScaler().fit(Y[tr_idx])
    model = MLPRegressor(hidden_layer_sizes=(hidden,), early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=5, max_iter=200, batch_size=512, random_state=seed)
    model.fit(xs.transform(X[tr_idx]), ys.transform(Y[tr_idx]))
    pred = ys.inverse_transform(model.predict(xs.transform(X[te])))
    return r2_score(Y[te], pred, multioutput="raw_values")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", default="hyenadna-medium-160k-seqlen-hf")
    ap.add_argument("--data", type=Path, default=ds.cache_dir(HERE) / "probe_data.npz")
    ap.add_argument("--layers", default="2", help="comma-separated layers, e.g. 1,2 (default: 2, the best ridge layer)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--max-train-rows", type=int, default=300000, help="subsample training rows for speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="default: results/<model_tag>/")
    args = ap.parse_args()

    emb_dir = ds.cache_dir(HERE) / args.model_tag
    info = json.loads((emb_dir / "info.json").read_text())
    d = np.load(args.data)
    n = info["n_sites"]
    windows, context, chrom = list(d["windows"][:n]), int(d["context"]), d["chrom"][:n]
    targets = {False: (d["base"][:n].reshape(-1, len(d["base_names"])), list(d["base_names"])),
               True: (d["step"][:n].reshape(-1, len(d["step_names"])), list(d["step_names"]))}

    test_site = np.isin(chrom, list(pr.TEST_CHROMS))
    train_site = ~test_site & ~np.isin(chrom, list(pr.VAL_CHROMS))
    masks = {False: (pr.expand(train_site, pr.CORE), pr.expand(test_site, pr.CORE)),
             True: (pr.expand(train_site, pr.CORE - 1), pr.expand(test_site, pr.CORE - 1))}
    print(f"{train_site.sum()} train sites, {test_site.sum()} test sites")

    kmer = {}
    for step, (Y, names) in targets.items():
        tr, te = masks[step]
        kmer.update(zip(names, pr.kmer_r2(pr.kmers(windows, context, step), Y, tr, te)))

    rows = []
    for layer in [int(x) for x in args.layers.split(",")]:
        E = np.load(emb_dir / f"layer_{layer:02d}.npy", mmap_mode="r")[:n].astype(np.float32)
        for step, rows_fn in [(False, pr.base_rows), (True, pr.step_rows)]:
            Y, names = targets[step]
            tr, te = masks[step]
            X = rows_fn(E)
            r_ridge = pr.ridge_r2(X, Y, tr, te)
            r_mlp = mlp_r2(X, Y, tr, te, args.hidden, args.max_train_rows, args.seed)
            rows.extend({"layer": layer, "feature": f, "ridge_r2": float(a), "mlp_r2": float(b), "kmer_r2": float(kmer[f])}
                        for f, a, b in zip(names, r_ridge, r_mlp))
            print(f"layer {layer}, {'step' if step else 'base'} features done")

    res = pd.DataFrame(rows)
    res["mlp_minus_ridge"] = res["mlp_r2"] - res["ridge_r2"]
    out = args.out or HERE / "results" / args.model_tag
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "probe_mlp_vs_ridge.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + res.round(3).to_string(index=False))
    print(f"\nSaved to {out / 'probe_mlp_vs_ridge.csv'}")


if __name__ == "__main__":
    main()
