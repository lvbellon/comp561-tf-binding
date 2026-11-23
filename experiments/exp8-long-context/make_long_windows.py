"""Experiment 8, step 1: long sequence windows (core +/- 500 bp) for ALL sites, sequence only.

No Deep DNAshape needed: the question is whether sequence context beyond the 29 bp window explains
binding, i.e. whether the ~0.895 validation-accuracy ceiling of all our models comes from the window.

Same sites, order and split as ctcf_dataset.load_sites() (nothing is dropped, so results pair with
the other experiments). Motif orientation ('-' sites reverse-complemented), so the left flank is always
upstream of the motif. The central 29 bp are checked against the pipeline's 'sequence' column.
Bases are stored as uint8 codes A=0 C=1 G=2 T=3, N (or past a chromosome end) = 4.

Output: colab/exp8/exp8_windows.npz  (git-ignored)
  seq (N, 1015) uint8, y, split, chrom, start, end, strand, flank_max (=500)

Usage (from the repo root):
  python experiments/exp8-long-context/make_long_windows.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402

FLANK_MAX = 500
OUT = ROOT / "colab" / "exp8" / "exp8_windows.npz"
CODE = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate("ACGT"):
    CODE[ord(b)] = i


def main():
    from twobitreader import TwoBitFile
    genome = TwoBitFile(str(ds.GENOME_FILE))
    df = ds.load_sites(shapes=False)
    n, width = len(df), ds.CORE + 2 * FLANK_MAX
    seq = np.full((n, width), 4, dtype=np.uint8)
    chrom_len = genome.sequence_sizes()
    mismatch = 0
    c = FLANK_MAX - ds.FLANK                                   # start of the 29 bp inside the window
    for i, (ch, start, end, strand, s29) in enumerate(zip(df["chrom"], df["start"], df["end"], df["strand"],
                                                          df["sequence"])):
        lo, hi = int(start) - FLANK_MAX, int(end) + FLANK_MAX
        a, b = max(lo, 0), min(hi, chrom_len[ch])
        w = "N" * (a - lo) + genome[ch][a:b].upper() + "N" * (hi - b)
        if strand == "-":
            w = ds.reverse_complement(w)
        if w[c:c + 29] != s29:
            mismatch += 1
        seq[i] = CODE[np.frombuffer(w.encode(), np.uint8)]
        if i % 20000 == 0:
            print(f"  {i}/{n}", flush=True)
    assert mismatch == 0, f"{mismatch} windows do not match the pipeline sequences"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, seq=seq, y=df["label"].to_numpy().astype(np.int8),
                        split=ds.split_of(df["chrom"]), chrom=df["chrom"].to_numpy(),
                        start=df["start"].to_numpy(), end=df["end"].to_numpy(),
                        strand=df["strand"].to_numpy(), flank_max=FLANK_MAX)
    print(f"{n} windows of {width} bp, 0 mismatches with the pipeline sequences; "
          f"{(seq == 4).mean():.4%} N -> {OUT}")


if __name__ == "__main__":
    main()
