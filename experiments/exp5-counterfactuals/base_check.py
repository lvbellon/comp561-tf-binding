"""Exp 5, follow-up: is "change shear / tilt at motif positions 5-8" really "change the base there"?

For motif positions 5-8 (training sites): base frequency in bound vs unbound sites, mean shear
per base, and how much of the shear value the base alone explains (R^2 of shear ~ base).

Usage (from the repo root):  python experiments/exp5-counterfactuals/base_check.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ctcf_dataset as ds  # noqa: E402

df = ds.load_sites(shapes=True)
d = df[ds.split_of(df["chrom"]) == "train"]
core = d["sequence"].str[ds.FLANK:ds.FLANK + ds.CORE]
rows = []
for pos in [5, 6, 7, 8]:
    base, shear = core.str[pos - 1], d[f"shear_{pos}"]
    r2 = 1 - shear.groupby(base).var().mul(base.value_counts()).sum() / (shear.var() * len(d))
    comp = pd.crosstab(base, d["label"], normalize="columns")
    for b in "ACGT":
        rows.append({"motif_position": pos, "base": b, "share_unbound": comp.loc[b, 0], "share_bound": comp.loc[b, 1],
                     "mean_shear": shear[base == b].mean(), "r2_shear_from_base": r2})
out = pd.DataFrame(rows)
out.to_csv(Path(__file__).resolve().parent / "results" / "base_check.csv", index=False)
print(out.round(3).to_string(index=False))
