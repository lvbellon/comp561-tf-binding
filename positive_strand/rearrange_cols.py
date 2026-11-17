"""Step 10: reorder shape columns as position-major (all features of position 1,
then all of position 2, ...), with the metadata columns first.

Usage (from the repo root):
    python positive_strand/rearrange_cols.py pos
    python positive_strand/rearrange_cols.py neg

FIX: metadata columns are now found by NAME. The old version assumed exactly 6
metadata columns; negatives had only 5, so 'buckle_1' stayed stuck in front and the
shape columns of positives and negatives were in a different order.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {
    "pos": ("positive_strand/data_with_dna_shapes.txt",
            "positive_strand/rearranged_data_with_dna_shapes.txt"),
    "neg": ("non_binding_samples_ctcf/data_with_dna_shapes.txt",
            "non_binding_samples_ctcf/rearranged_data_with_dna_shapes.txt"),
}

# Defined order of features per position
FEATURE_ORDER = [
    "shear", "stretch", "stagger", "buckle", "prot",
    "opening", "mgw", "shift", "slide", "rise",
    "tilt", "roll", "helt"
]
SHAPE_COL = re.compile(r"^(" + "|".join(FEATURE_ORDER) + r")_(\d+)$", re.IGNORECASE)


def rearrange_genomic_file(input_path, output_path):
    with open(input_path, "r") as infile, open(output_path, "w") as outfile:
        header = infile.readline()
        if not header:
            return
        cols = header.strip().split("\t")

        metadata_cols = [c for c in cols if not SHAPE_COL.match(c)]
        parsed_shapes = {}
        for col in cols:
            m = SHAPE_COL.match(col)
            if m:
                parsed_shapes[(m.group(1).lower(), int(m.group(2)))] = col
        max_index = max(idx for _, idx in parsed_shapes)

        new_shape_cols = [parsed_shapes[(feat, idx)]
                          for idx in range(1, max_index + 1)
                          for feat in FEATURE_ORDER
                          if (feat, idx) in parsed_shapes]
        new_header_cols = metadata_cols + new_shape_cols
        outfile.write("\t".join(new_header_cols) + "\n")

        col_to_idx = {col: i for i, col in enumerate(cols)}
        new_col_indices = [col_to_idx[col] for col in new_header_cols]
        for line in infile:
            if not line.strip():
                continue
            row_cols = line.rstrip("\n").split("\t")
            outfile.write("\t".join(row_cols[i] for i in new_col_indices) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CONFIGS:
        sys.exit(__doc__)
    inp, out = (ROOT / p for p in CONFIGS[sys.argv[1]])
    rearrange_genomic_file(inp, out)
    print(f"Column rearrangement complete! File saved to: {out}")
