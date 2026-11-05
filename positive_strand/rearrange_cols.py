import re

# ==========================================
# CONFIGURATION: Set your file paths here
# ==========================================
INPUT_FILEPATH = "data_with_dna_shapes.txt"   # Replace with your input file path
OUTPUT_FILEPATH = "rearranged_data_with_dna_shapes.txt" # Replace with your desired output file path

INPUT_FILEPATH = "..\\non_binding_samples_ctcf\\data_with_dna_shapes.txt"   # Replace with your input file path
OUTPUT_FILEPATH = "..\\non_binding_samples_ctcf\\rearranged_data_with_dna_shapes.txt" # Replace with your desired output file path

# Defined order of features per index group
FEATURE_ORDER = [
    "shear", "stretch", "stagger", "buckle", "prot", 
    "opening", "mgw", "shift", "slide", "rise", 
    "tilt", "roll", "helt"
]

def rearrange_genomic_file(input_path, output_path):
    with open(input_path, "r") as infile, open(output_path, "w") as outfile:
        header = infile.readline()
        if not header:
            return
        
        cols = header.strip().split("\t")
        
        # Keep the first 6 columns (chrom, start, end, score, strand, sequence) fixed
        metadata_cols = cols[:6]
        shape_cols = cols[6:]
        
        # Parse shape columns into (feature_name_lower, index_int, original_name)
        parsed_shapes = {}
        max_index = 0
        pattern = re.compile(r"^(.+)_(\d+)$")
        
        for col in shape_cols:
            match = pattern.match(col)
            if match:
                feat_name = match.group(1).lower()
                idx = int(match.group(2))
                parsed_shapes[(feat_name, idx)] = col
                if idx > max_index:
                    max_index = idx
        
        # Build the new order of shape columns grouped by index
        new_shape_cols = []
        for idx in range(1, max_index + 1):
            for feat in FEATURE_ORDER:
                # Only include the column if it actually exists for this index in the file
                if (feat, idx) in parsed_shapes:
                    new_shape_cols.append(parsed_shapes[(feat, idx)])
        
        # Combine metadata columns and the newly ordered shape columns
        new_header_cols = metadata_cols + new_shape_cols
        outfile.write("\t".join(new_header_cols) + "\n")
        
        # Map old column names to their original indices for fast row re-indexing
        col_to_idx = {col: i for i, col in enumerate(cols)}
        new_col_indices = [col_to_idx[col] for col in new_header_cols]
        
        # Process data rows
        for line in infile:
            if not line.strip():
                continue
            row_cols = line.strip().split("\t")
            new_row_cols = [row_cols[i] for i in new_col_indices]
            outfile.write("\t".join(new_row_cols) + "\n")

if __name__ == "__main__":
    rearrange_genomic_file(INPUT_FILEPATH, OUTPUT_FILEPATH)
    print(f"Column rearrangement complete! File saved to: {OUTPUT_FILEPATH}")