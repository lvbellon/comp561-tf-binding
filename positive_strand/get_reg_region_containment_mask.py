# import pandas as pd
# from intervaltree import IntervalTree

# INPUT_FILE = "ctcf_binding_7_leadtrail_pos.txt"
# REGIONS_FILE = "..\\wgEncodeRegTfbsClusteredV3.GM12878.merged.bed"
# OUTPUT_FILE = "ctcf_binding_7_leadtrail_pos_reg_region_overlap_mask.txt"


# def load_regions(path):
#     trees = {}

#     regions = pd.read_csv(
#         path,
#         sep="\t",
#         header=None,
#         usecols=[0, 1, 2],
#         names=["chrom", "start", "end"]
#     )

#     for _, row in regions.iterrows():
#         chrom = row["chrom"]
#         start = row["start"]
#         end = row["end"]

#         trees.setdefault(chrom, IntervalTree()).addi(start, end)

#     return trees


# def main():
#     df = pd.read_csv(INPUT_FILE, sep="\t")

#     regions = load_regions(REGIONS_FILE)

#     mask = []

#     for chrom, start, end in zip(
#         df["chrom"], df["start"], df["end"]
#     ):
#         tree = regions.get(chrom)

#         if tree is not None and tree.overlaps(start, end):
#             mask.append(1)
#         else:
#             mask.append(0)

#     # Save mask as a single-column file
#     mask_df = pd.DataFrame({"mask": mask})
#     mask_df.to_csv(OUTPUT_FILE, sep="\t", index=False)

#     print(f"Total CTCF sites: {len(df)}")
#     print(f"Sites overlapping GM12878 regions: {sum(mask)}")
#     print(f"Sites not overlapping GM12878 regions: {len(df) - sum(mask)}")
#     print(f"Mask saved to: {OUTPUT_FILE}")


# if __name__ == "__main__":
#     main()



import pandas as pd
from intervaltree import IntervalTree

INPUT_FILE = "ctcf_binding_7_leadtrail_pos.txt"
REGIONS_FILE = "..\\wgEncodeRegTfbsClusteredV3.GM12878.merged.bed"
OUTPUT_FILE = "ctcf_binding_7_leadtrail_pos_in_reg_region_mask.txt"


def load_regions(path):
    trees = {}

    regions = pd.read_csv(
        path,
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["chrom", "start", "end"]
    )

    for _, row in regions.iterrows():
        chrom = row["chrom"]
        start = row["start"]
        end = row["end"]

        trees.setdefault(chrom, IntervalTree()).addi(start, end)

    return trees


def inside_region(trees, chrom, start, end):
    tree = trees.get(chrom)

    if tree is None:
        return 0

    # Check whether at least one regulatory region
    # completely contains the CTCF motif
    return int(any(
        iv.begin <= start and iv.end >= end
        for iv in tree.overlap(start, end)
    ))


def main():
    df = pd.read_csv(INPUT_FILE, sep="\t")

    regions = load_regions(REGIONS_FILE)

    mask = [
        inside_region(regions, chrom, start, end)
        for chrom, start, end in zip(
            df["chrom"], df["start"], df["end"]
        )
    ]

    mask_df = pd.DataFrame({"mask": mask})
    mask_df.to_csv(OUTPUT_FILE, sep="\t", index=False)

    print(f"Total CTCF sites: {len(df)}")
    print(f"Fully inside GM12878 regions: {sum(mask)}")
    print(f"Not fully inside regions: {len(df) - sum(mask)}")
    print(f"Mask saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
