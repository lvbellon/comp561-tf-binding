"""Step 7: write one sequence per line, the input format for Deep DNAshape.

Usage (from the repo root):
    python get_dnashape_input.py positive_strand/ctcf_binding_7_leadtrail_pos_filtered.txt positive_strand/deep_dnashape_input.txt
    python get_dnashape_input.py non_binding_samples_ctcf/neg_ctcf_sites_7bp_flanks.txt non_binding_samples_ctcf/deep_dnashape_input.txt

Line i of the output corresponds to row i of the input, which
integrate_shapes_into_df.py relies on.
"""
import sys

import pandas as pd


def main(input_file, output_file):
    df = pd.read_csv(input_file, sep="\t")
    df["sequence"].to_csv(output_file, index=False, header=False)
    print(f"Created {output_file} with {len(df)} sequences ready for Deep DNAshape.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
