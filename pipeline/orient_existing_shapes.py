"""Shortcut: put EXISTING '+' strand shape files in motif orientation, without re-running Deep DNAshape.

Deep DNAshape is exactly strand-symmetric (tested with checks/deepdnashape_strand_test.py:
correlation +-1.0000, max difference 0.0000 for all 13 features). So the shape of a
reverse complement is the forward shape in reverse order, with the sign flipped for
Shear, Buckle, Shift and Tilt. For every '-' site this script:
  - reverse-complements the sequence
  - reverses the order of each shape feature (e.g. mgw_1..mgw_15 -> mgw_15..mgw_1)
  - flips the sign of shear, buckle, shift and tilt

Positives use their Factorbook strand. Negatives get the strand where the CTCF PWM scores
best (same rule as pipeline/negatives/process_reg_regions_for_negatives.py) as a new
'strand' column, so both outputs have the same layout as the new pipeline:
  chrom, start, end, score, strand, sequence, shear_1, stretch_1, ...

Usage (from the repo root):
  python pipeline/orient_existing_shapes.py
Then point baseline/log_reg1_baseline.ipynb at the two *_motif.txt files
(or rename them to pos_data_with_dna_shapes.txt / neg_data_with_dna_shapes.txt).
"""
import argparse
import re

import numpy as np
import pandas as pd

FEATURES = ["shear", "stretch", "stagger", "buckle", "prot", "opening", "mgw",
            "shift", "slide", "rise", "tilt", "roll", "helt"]
SIGN_FLIP = {"shear", "buckle", "shift", "tilt"}
IDX = {c: i for i, c in enumerate("ACGT")}


def reverse_complement(seq):
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def load_pwm(path):
    line = [l for l in open(path) if l.split("\t")[0] == "CTCF"][0].strip().split("\t")
    return np.array([[float(x) for x in b.strip(",").split(",")] for b in line[2:6]])


def best_strand(seq, pwm):
    """'+' or '-': strand where the CTCF PWM scores best on the 15 bp core (sum of probabilities)."""
    core = seq[7:22]
    if any(c not in IDX for c in core):
        return "+"
    fwd = sum(pwm[IDX[c], j] for j, c in enumerate(core))
    rev = sum(pwm[IDX[c], j] for j, c in enumerate(reverse_complement(core)))
    return "+" if fwd >= rev else "-"


def shape_columns(df):
    """{feature: [col_1, ..., col_n]} in position order."""
    cols = {}
    for c in df.columns:
        m = re.fullmatch(r"([a-z]+)_(\d+)", c)
        if m and m.group(1) in FEATURES:
            cols.setdefault(m.group(1), []).append((int(m.group(2)), c))
    missing = set(FEATURES) - set(cols)
    if missing:
        raise ValueError(f"shape columns missing for: {sorted(missing)}")
    return {f: [c for _, c in sorted(v)] for f, v in cols.items()}


def orient(df, minus):
    """Motif orientation for the rows where `minus` is True (in place on a copy)."""
    df = df.copy()
    df.loc[minus, "sequence"] = [reverse_complement(s) for s in df.loc[minus, "sequence"]]
    for feat, cols in shape_columns(df).items():
        vals = df.loc[minus, cols].to_numpy(dtype=float)[:, ::-1]
        if feat in SIGN_FLIP:
            vals = -vals
        df.loc[minus, cols] = vals
    return df


def check_not_oriented(df, pwm, name):
    minus = df["strand"].values == "-"
    sample = df.loc[minus, "sequence"].head(2000)
    if np.mean([best_strand(s, pwm) == "+" for s in sample]) > 0.9:
        raise RuntimeError(f"{name}: the '-' sites already read in motif orientation. "
                           "This file is already oriented; running again would flip them back.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pos", default="ctcf_data/pos_data_with_dna_shapes.txt")
    ap.add_argument("--neg", default="ctcf_data/neg_data_with_dna_shapes.txt")
    ap.add_argument("--pwm", default="orig_data/factorbookMotifPwm.txt")
    ap.add_argument("--pos-out", default="ctcf_data/pos_data_with_dna_shapes_motif.txt")
    ap.add_argument("--neg-out", default="ctcf_data/neg_data_with_dna_shapes_motif.txt")
    args = ap.parse_args()
    pwm = load_pwm(args.pwm)

    pos = pd.read_csv(args.pos, sep="\t")
    pos = pos.rename(columns={pos.columns[5]: "sequence"})          # 'sequence (positive strand)'
    check_not_oriented(pos, pwm, "positives")
    pos = orient(pos, pos["strand"].values == "-")

    neg = pd.read_csv(args.neg, sep="\t")
    if "strand" in neg.columns:
        check_not_oriented(neg, pwm, "negatives")
    else:
        neg.insert(4, "strand", [best_strand(s, pwm) for s in neg["sequence"]])
    neg = orient(neg, neg["strand"].values == "-")

    for df, out, name in [(pos, args.pos_out, "positives"), (neg, args.neg_out, "negatives")]:
        df.to_csv(out, sep="\t", index=False)
        print(f"{name}: {len(df)} rows, {(df['strand'] == '-').sum()} '-' sites flipped -> {out}")


if __name__ == "__main__":
    main()
