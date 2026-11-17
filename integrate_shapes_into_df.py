"""Step 9: add the Deep DNAshape predictions as columns of the site table.

Usage (from the repo root), once per class:
    python integrate_shapes_into_df.py pos
    python integrate_shapes_into_df.py neg
"""
import os
import sys
import pandas as pd
from contextlib import ExitStack

# --- CONFIGURATION: (data file, Deep DNAshape output folder, output file) ---
CONFIGS = {
    "pos": ("positive_strand/ctcf_binding_7_leadtrail_pos_filtered.txt",
            "positive_strand/shape_data",
            "positive_strand/data_with_dna_shapes.txt"),
    "neg": ("non_binding_samples_ctcf/neg_ctcf_sites_7bp_flanks.txt",
            "non_binding_samples_ctcf/shape_data",
            "non_binding_samples_ctcf/data_with_dna_shapes.txt"),
}
if len(sys.argv) != 2 or sys.argv[1] not in CONFIGS:
    sys.exit(__doc__)
DATA_FILE, PREDS_FOLDER, OUTPUT_FILE = CONFIGS[sys.argv[1]]

# List of shape files and their corresponding output prefixes
shape_configs = [
    ("shape_output_Buckle.txt", "buckle"),
    ("shape_output_HelT.txt", "helt"),
    ("shape_output_MGW.txt", "mgw"),
    ("shape_output_Opening.txt", "opening"),
    ("shape_output_ProT.txt", "prot"),
    ("shape_output_Rise.txt", "rise"),
    ("shape_output_Roll.txt", "roll"),
    ("shape_output_Shear.txt", "shear"),
    ("shape_output_Shift.txt", "shift"),
    ("shape_output_Slide.txt", "slide"),
    ("shape_output_Stagger.txt", "stagger"),
    ("shape_output_Stretch.txt", "stretch"),
    ("shape_output_Tilt.txt", "tilt"),
]

def main():
    print("Loading main data file...")
    # Adjust sep='\t' if your file uses spaces or commas (e.g., sep=r'\s+')
    df_main = pd.read_csv(DATA_FILE, sep='\t')
    
    shape_file_paths = [os.path.join(PREDS_FOLDER, f[0]) for f in shape_configs]
    shape_prefixes = [f[1] for f in shape_configs]

    print("Processing shape prediction files line by line...")
    
    # Dictionaries to store processed middle values for each shape
    shape_data = {prefix: [] for prefix in shape_prefixes}

    # Open all 13 shape files simultaneously using ExitStack
    with ExitStack() as stack:
        files = [stack.enter_context(open(path, 'r', encoding='utf-8')) for path in shape_file_paths]
        
        for line_num, lines in enumerate(zip(*files)):
            for i, line in enumerate(lines):
                prefix = shape_prefixes[i]
                # Split whitespace-separated values
                vals = line.strip().split()
                
                # Drop 7 values from each flank (handles 29 -> 15 values, 28 -> 14 values)
                if len(vals) > 14:
                    mid_vals = vals[7 : len(vals) - 7]
                else:
                    mid_vals = vals # Fallback if line is unexpectedly short
                
                shape_data[prefix].append(mid_vals)

    # Row i of every shape file must belong to row i of the data file
    for prefix, rows in shape_data.items():
        if len(rows) != len(df_main):
            raise ValueError(f"{prefix}: {len(rows)} shape rows but {len(df_main)} sites. "
                             "Was Deep DNAshape run on this exact data file?")

    print("Constructing final data frame...")
    
    # Find the insertion index right after the 'sequence' column
    seq_idx = df_main.columns.get_loc('sequence')
    
    # Insert columns shape by shape
    current_insert_idx = seq_idx + 1
    for prefix in shape_prefixes:
        rows = shape_data[prefix]
        num_cols = len(rows[0])
        col_names = [f"{prefix}_{j+1}" for j in range(num_cols)]
        
        df_shape = pd.DataFrame(rows, columns=col_names)
        
        # Insert each column individually into df_main at the correct position
        for col in col_names:
            df_main.insert(current_insert_idx, col, df_shape[col])
            current_insert_idx += 1

    print(f"Saving merged data to {OUTPUT_FILE}...")
    df_main.to_csv(OUTPUT_FILE, sep='\t', index=False)
    print("Done! All shape columns successfully added.")

if __name__ == "__main__":
    main()