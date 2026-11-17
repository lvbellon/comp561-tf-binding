"""Step 2: orient every positive site so the motif reads 5'->3' (motif orientation).

Input:  ctcf_binding_7_leadtrail.txt          (genomic orientation, from step 1)
Output: positive_strand/ctcf_binding_7_leadtrail_pos.txt

Sites on the '-' strand are reverse-complemented (including their flanks).
The 'strand' column keeps the ORIGINAL genomic strand, so it is still possible to
map back to the genome; the 'sequence' column is now in motif orientation.

Negatives are oriented the same way in
non_binding_samples_ctcf/get_neg_site_seqs_with-7bp_flanks.py, so both classes match.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT_FILEPATH = HERE.parent / "ctcf_binding_7_leadtrail.txt"
OUTPUT_FILEPATH = HERE / "ctcf_binding_7_leadtrail_pos.txt"


def reverse_complement(seq):
    """Returns the reverse complement of a DNA sequence."""
    complement = str.maketrans("ATCGNatcgn", "TAGCNtagcn")
    return seq.translate(complement)[::-1]


def process_genomic_file(input_path, output_path):
    with open(input_path, "r") as infile, open(output_path, "w") as outfile:
        header = infile.readline()
        if not header:
            return
        outfile.write(header)

        header_cols = header.strip().split("\t")
        strand_idx = header_cols.index("strand")
        seq_idx = header_cols.index("sequence")

        for line in infile:
            if not line.strip():
                continue
            cols = line.strip().split("\t")
            if cols[strand_idx] == "-":
                cols[seq_idx] = reverse_complement(cols[seq_idx])
            outfile.write("\t".join(cols) + "\n")


if __name__ == "__main__":
    process_genomic_file(INPUT_FILEPATH, OUTPUT_FILEPATH)
    print(f"Processing complete! File saved to: {OUTPUT_FILEPATH}")
