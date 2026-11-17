"""Step 3 (new): make the positive set comparable to the negative set.

Input:  positive_strand/ctcf_binding_7_leadtrail_pos.txt   (all CTCF sites, motif orientation)
        data/wgEncodeRegTfbsClusteredV3.GM12878.merged.bed.gz
Output: positive_strand/ctcf_binding_7_leadtrail_pos_filtered.txt

Two filters:
1. Keep only sites whose 15 bp core lies fully inside a GM12878 active regulatory
   region. factorbookMotifPos pools many cell lines (it even has chrY sites, but
   GM12878 is female), while negatives come only from GM12878 regions. Without this
   filter a model can separate the classes by genomic context instead of binding.
2. Remove overlapping positives: greedily keep the highest-scoring site and drop
   any site whose core overlaps an already-kept site. This mirrors how negatives
   are selected in non_binding_samples_ctcf/process2.ipynb.

NOTE: the UNFILTERED _pos file is still used in process2.ipynb to exclude every
known CTCF site from the negatives. Do not change that.
"""
import gzip
from pathlib import Path

import pandas as pd
from intervaltree import IntervalTree

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
INPUT_FILE = HERE / "ctcf_binding_7_leadtrail_pos.txt"
REGIONS_FILE = DATA / "wgEncodeRegTfbsClusteredV3.GM12878.merged.bed.gz"
OUTPUT_FILE = HERE / "ctcf_binding_7_leadtrail_pos_filtered.txt"


def load_regions(path):
    trees = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3 or parts[0].startswith(("track", "browser", "#")):
                continue
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            trees.setdefault(chrom, IntervalTree()).addi(start, end)
    return trees


def inside_region(trees, chrom, start, end):
    tree = trees.get(chrom)
    if tree is None:
        return False
    return any(iv.begin <= start and iv.end >= end for iv in tree.overlap(start, end))


def main():
    df = pd.read_csv(INPUT_FILE, sep="\t")
    n_all = len(df)

    df = df.drop_duplicates(subset=["chrom", "start", "end", "strand"])
    n_unique = len(df)

    regions = load_regions(REGIONS_FILE)
    mask = [inside_region(regions, c, s, e) for c, s, e in zip(df["chrom"], df["start"], df["end"])]
    df = df[mask]
    n_in_regions = len(df)

    # Greedy non-overlap: highest score first
    df = df.sort_values("score", ascending=False)
    kept_trees, keep = {}, []
    for idx, chrom, start, end in zip(df.index, df["chrom"], df["start"], df["end"]):
        tree = kept_trees.setdefault(chrom, IntervalTree())
        if not tree.overlaps(start, end):
            tree.addi(start, end)
            keep.append(idx)
    df = df.loc[keep].sort_values(["chrom", "start"])

    df.to_csv(OUTPUT_FILE, sep="\t", index=False)
    print(f"All CTCF sites:               {n_all}")
    print(f"After removing exact dupes:   {n_unique}")
    print(f"Core inside GM12878 regions:  {n_in_regions}")
    print(f"After removing overlaps:      {len(df)}  -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
