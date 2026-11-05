# ==========================================
# CONFIGURATION: Set your file paths here
# ==========================================
INPUT_FILEPATH = "..\\ctcf_binding_7_leadtrail.txt"   # Replace with your input file path
OUTPUT_FILEPATH = "ctcf_binding_7_leadtrail_pos.txt" # Replace with your desired output file path


def reverse_complement(seq):
    """Returns the reverse complement of a DNA sequence."""
    complement = str.maketrans("ATCGNatcgn", "TAGCNtagcn")
    return seq.translate(complement)[::-1]


def process_genomic_file(input_path, output_path):
    with open(input_path, "r") as infile, open(output_path, "w") as outfile:
        # Read and write the header line
        header = infile.readline()
        if not header:
            return
        outfile.write(header)

        # Parse column positions dynamically from the header
        header_cols = header.strip().split("\t")
        try:
            strand_idx = header_cols.index("strand")
            seq_idx = header_cols.index("sequence")
        except ValueError as e:
            raise ValueError(f"Could not find 'strand' or 'sequence' columns in the header: {header_cols}") from e

        # Process each data row
        for line in infile:
            if not line.strip():
                continue  # Skip empty lines
            
            cols = line.strip().split("\t")
            strand = cols[strand_idx]
            sequence = cols[seq_idx]

            # If on the negative strand, compute reverse complement and flip strand to positive
            if strand == "-":
                cols[seq_idx] = reverse_complement(sequence)
                cols[strand_idx] = "+"

            outfile.write("\t".join(cols) + "\n")


if __name__ == "__main__":
    process_genomic_file(INPUT_FILEPATH, OUTPUT_FILEPATH)
    print(f"Processing complete! File saved to: {OUTPUT_FILEPATH}")