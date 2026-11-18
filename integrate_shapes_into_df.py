import os
import pandas as pd
import argparse

# # --- CONFIGURATION ---
# DATA_FILE = "ctcf_binding_7_leadtrail.txt"  # Replace with your main data filename/path
# PREDS_FOLDER = "deep_dna_shape_preds"
# OUTPUT_FILE = "data_with_dna_shapes.txt"

# DATA_FILE = "positive_strand\\ctcf_binding_7_leadtrail_pos.txt"  # Replace with your main data filename/path
# PREDS_FOLDER = "positive_strand\\shape_data"
# OUTPUT_FILE = "positive_strand\\data_with_dna_shapes_redone.txt"

# DATA_FILE = "non_binding_samples_ctcf\\neg_ctcf_sites_7bp_flanks.txt"  # Replace with your main data filename/path
# PREDS_FOLDER = "non_binding_samples_ctcf\\shape_data"
# OUTPUT_FILE = "non_binding_samples_ctcf\\data_with_dna_shapes_redone.txt"


parser = argparse.ArgumentParser()

parser.add_argument("--data", required=True)
parser.add_argument("--preds", required=True)
parser.add_argument("--output", required=True)

args = parser.parse_args()

DATA_FILE = args.data
PREDS_FOLDER = args.preds
OUTPUT_FILE = args.output

shape_configs = [
    ("shape_output_Shear.txt", "shear"),
    ("shape_output_Stretch.txt", "stretch"),
    ("shape_output_Stagger.txt", "stagger"),
    ("shape_output_Buckle.txt", "buckle"),
    ("shape_output_ProT.txt", "prot"),
    ("shape_output_Opening.txt", "opening"),
    ("shape_output_MGW.txt", "mgw"),
    ("shape_output_Shift.txt", "shift"),
    ("shape_output_Slide.txt", "slide"),
    ("shape_output_Rise.txt", "rise"),
    ("shape_output_Tilt.txt", "tilt"),
    ("shape_output_Roll.txt", "roll"),
    ("shape_output_HelT.txt", "helt"),
]

def main():
    print("Loading main data file...")

    df_main = pd.read_csv(DATA_FILE, sep=None, engine='python')

    shape_dfs = {}

    # Process each shape file individually
    for filename, prefix in shape_configs:

        filepath = os.path.join(PREDS_FOLDER, filename)

        print(f"Processing {filename}...")

        rows = []

        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                vals = line.strip().split()

                # Remove 7 values from each flank
                if len(vals) > 14:
                    mid_vals = vals[7:-7]
                else:
                    mid_vals = vals

                rows.append(mid_vals)

        if not rows:
            raise ValueError(f"No data found in {filepath}")

        # Create columns for this shape feature
        num_cols = len(rows[0])

        col_names = [
            f"{prefix}_{j+1}" for j in range(num_cols)
        ]

        shape_dfs[prefix] = pd.DataFrame(rows, columns=col_names)

    print("Checking row counts...")

    # Ensure all shape files have the same number of rows
    for prefix, df_shape in shape_dfs.items():
        if len(df_shape) != len(df_main):
            raise ValueError(
                f"Row count mismatch for {prefix}: "
                f"{len(df_shape)} vs {len(df_main)}"
            )

    print("Interleaving shape columns...")

    # Find the maximum number of columns across all shape features
    max_cols = max(
        len(df.columns) for df in shape_dfs.values()
    )

    interleaved_cols = []

    # Interleave by position, skipping missing columns
    for j in range(max_cols):
        for _, prefix in shape_configs:

            col = f"{prefix}_{j+1}"

            if col in shape_dfs[prefix].columns:
                interleaved_cols.append(shape_dfs[prefix][col])

    # Combine interleaved columns
    df_shapes = pd.concat(interleaved_cols, axis=1)

    print("Constructing final data frame...")

    # Append shape columns after the original genomic data
    df_final = pd.concat([df_main, df_shapes], axis=1)

    print(f"Saving merged data to {OUTPUT_FILE}...")

    df_final.to_csv(OUTPUT_FILE, sep='\t', index=False)

    print("Done! All shape columns successfully added.")


if __name__ == "__main__":
    main()
