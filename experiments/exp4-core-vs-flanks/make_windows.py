"""Exp 4, step 1: long windows (core +/- FLANK bp) as Deep DNAshape input.

The main pipeline keeps only the 15 bp core. To ask whether shape in the FLANKS
matters, we need shape for core +/- FLANK bp. Deep DNAshape also needs 7 extra bp on
each side, so each window is  7 + FLANK + 15 + FLANK + 7  bp long (129 bp for FLANK = 50).

Sites come from ctcf_dataset.py (same sites as the baseline). Windows are in motif
orientation (reverse-complemented for '-' sites), so "left flank" always means upstream
of the motif. The central 29 bp are checked against the pipeline's 'sequence' column.
Windows containing N are skipped.

Inputs:  ctcf_data/pos_data_with_dna_shapes.txt, ctcf_data/neg_data_with_dna_shapes.txt,
         ctcf_data/ctcf_binding_7_leadtrail_pos_in_reg_region_mask.txt, orig_data/hg19.2bit
Outputs: experiments/exp4-core-vs-flanks/cache/windows.tsv          (chrom, start, end, strand, label, sequence)
         experiments/exp4-core-vs-flanks/cache/deep_dnashape_input.txt  (one sequence per line, same order)

Then run Deep DNAshape on deep_dnashape_input.txt and put its outputs
(shape_output_<Feature>.txt, as in the main pipeline) in
experiments/exp4-core-vs-flanks/cache/shape_data/

Usage (from the repo root):
  python experiments/exp4-core-vs-flanks/make_windows.py --n-per-class 10000 --flank 50
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402

CORE, PAD = 15, 7  # PAD = extra context Deep DNAshape needs on each side
reverse_complement = ds.reverse_complement


def extract(genome, chrom, start, end, strand, flank):
    """Window = PAD + flank + core + flank + PAD, motif orientation. None if unavailable."""
    lo, hi = start - flank - PAD, end + flank + PAD
    if lo < 0:
        return None
    try:
        w = genome[chrom][lo:hi].upper()
    except KeyError:
        return None
    if len(w) != hi - lo:
        return None
    return reverse_complement(w) if strand == "-" else w


def build(df, genome, flank):
    """Returns (kept rows, windows, n_mismatch, n_with_N)."""
    keep, windows, mismatch, with_n = [], [], 0, 0
    c = PAD + flank  # index of the core start inside the window
    for i, (chrom, start, end, strand, seq29) in enumerate(
            zip(df["chrom"], df["start"], df["end"], df["strand"], df["sequence"])):
        w = extract(genome, chrom, int(start), int(end), strand, flank)
        if w is None:
            continue
        if w[c - 7:c + CORE + 7] != seq29:
            mismatch += 1
            continue
        if "N" in w:
            with_n += 1
            continue
        keep.append(i)
        windows.append(w)
    return keep, windows, mismatch, with_n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=10000)
    ap.add_argument("--flank", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=ds.cache_dir(HERE))
    args = ap.parse_args()

    from twobitreader import TwoBitFile
    genome = TwoBitFile(str(ds.GENOME_FILE))
    rng = np.random.default_rng(args.seed)

    sites = ds.load_sites(shapes=False)
    take = np.concatenate([
        rng.choice(np.flatnonzero(sites["label"].values == lab),
                   size=min(args.n_per_class, int((sites["label"] == lab).sum())), replace=False)
        for lab in (1, 0)])
    df = sites.iloc[np.sort(take)].reset_index(drop=True)

    keep, windows, mismatch, with_n = build(df, genome, args.flank)
    if mismatch > 0.01 * len(df):
        raise RuntimeError(f"{mismatch} windows do not match the pipeline sequences: check coordinates/orientation.")
    df = df.iloc[keep].reset_index(drop=True)
    df["sequence"] = windows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df[["chrom", "start", "end", "strand", "label", "sequence"]].to_csv(args.out_dir / "windows.tsv", sep="\t", index=False)
    (args.out_dir / "deep_dnashape_input.txt").write_text("\n".join(windows) + "\n")
    (args.out_dir / "flank.txt").write_text(str(args.flank))
    print(f"{len(df)} windows ({df['label'].sum()} positive) of {len(windows[0])} bp; "
          f"dropped {mismatch} mismatches, {with_n} with N -> {args.out_dir}")
    print(f"Next: run Deep DNAshape on {args.out_dir / 'deep_dnashape_input.txt'} "
          f"and put shape_output_<Feature>.txt files in {args.out_dir / 'shape_data'}")


if __name__ == "__main__":
    main()
