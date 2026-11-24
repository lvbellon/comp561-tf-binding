"""Exp 1, step 1: build the probing dataset.

For a random sample of positive and negative sites (from ctcf_dataset.py, so the same
sites as the baseline):
  - extract a LONG context window (core 15 bp +/- CONTEXT bp) from hg19, in motif
    orientation (reverse-complemented for '-' sites), so the language model sees
    real context and not only the 29 bp used by Deep DNAshape;
  - check that the central 29 bp equal the 'sequence' column of the pipeline
    (catches coordinate or orientation bugs);
  - collect the Deep DNAshape targets for the 15 core positions.

Inputs (made by the pipeline, see pipeline/README.md):
  ctcf_data/pos_data_with_dna_shapes.txt, ctcf_data/neg_data_with_dna_shapes.txt,
  ctcf_data/ctcf_binding_7_leadtrail_pos_in_reg_region_mask.txt, orig_data/hg19.2bit
Output:
  experiments/exp1-probing/cache/probe_data.npz

Usage (from the repo root):
  python experiments/exp1-probing/prepare_probe_data.py --n-per-class 5000 --context 100
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402

CORE, FLANK = ds.CORE, ds.FLANK
# Deep DNAshape: base features have one value per base (15 in the core),
# step features one value per base-pair step (14 in the core, step j = between bases j and j+1)
BASE_FEATURES = ["shear", "stretch", "stagger", "buckle", "prot", "opening", "mgw"]
STEP_FEATURES = ["shift", "slide", "rise", "tilt", "roll", "helt"]
reverse_complement = ds.reverse_complement


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=5000)
    ap.add_argument("--context", type=int, default=100, help="bp of context on each side of the 15 bp core")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ds.cache_dir(HERE) / "probe_data.npz")
    args = ap.parse_args()

    from twobitreader import TwoBitFile  # imported here so --help works without it
    genome = TwoBitFile(str(ds.GENOME_FILE))
    rng = np.random.default_rng(args.seed)

    base_cols = [f"{f}_{i}" for i in range(1, CORE + 1) for f in BASE_FEATURES]
    step_cols = [f"{f}_{i}" for i in range(1, CORE) for f in STEP_FEATURES]

    sites = ds.load_sites(shapes=True)
    take = np.concatenate([
        rng.choice(np.flatnonzero(sites["label"].values == lab),
                   size=min(args.n_per_class, int((sites["label"] == lab).sum())), replace=False)
        for lab in (1, 0)])
    df = sites.iloc[np.sort(take)].reset_index(drop=True)

    windows, keep, mismatches = [], [], 0
    c = args.context
    for i, (chrom, start, end, strand, seq29) in enumerate(
            zip(df["chrom"], df["start"], df["end"], df["strand"], df["sequence"])):
        lo, hi = start - c, end + c
        if lo < 0:
            continue
        try:
            w = genome[chrom][lo:hi].upper()
        except KeyError:
            continue
        if len(w) != hi - lo:
            continue
        if strand == "-":
            w = reverse_complement(w)
        if w[c - FLANK:c + CORE + FLANK] != seq29:
            mismatches += 1
            continue
        windows.append(w)
        keep.append(i)

    if mismatches > 0.01 * len(df):
        raise RuntimeError(f"{mismatches} windows do not match the pipeline sequences: "
                           "check coordinates / orientation before probing.")
    df = df.iloc[keep].reset_index(drop=True)

    base = df[base_cols].to_numpy(np.float32).reshape(len(df), CORE, len(BASE_FEATURES))
    step = df[step_cols].to_numpy(np.float32).reshape(len(df), CORE - 1, len(STEP_FEATURES))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, windows=np.array(windows), chrom=df["chrom"].to_numpy(str),
        label=df["label"].to_numpy(np.int8), base=base, step=step,
        base_names=np.array(BASE_FEATURES), step_names=np.array(STEP_FEATURES),
        context=np.int64(c),
    )
    print(f"Saved {len(df)} sites ({df['label'].sum()} positive), window length {len(windows[0])} bp, "
          f"{mismatches} mismatches dropped -> {args.out}")


if __name__ == "__main__":
    main()
