# 
# input_file = "ctcf_binding_7_leadtrail.txt"
# pure_seq_file = "deep_dnashape_input.txt"

# input_file = "positive_strand\\ctcf_binding_7_leadtrail_pos.txt"
# pure_seq_file = "positive_strand\\deep_dnashape_input.txt"

# Quick snippet to isolate just the sub-sequences into a pure-string file for Deep DNAshape

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)

args = parser.parse_args()

input_file = args.input
pure_seq_file = args.output

with open(input_file, 'r') as fin, open(pure_seq_file, 'w') as fout:
    header = fin.readline() # skip header
    for line in fin:
        parts = line.strip().split('\t')
        sub_seq = parts[-1]  # The sub_sequence is the last column
        fout.write(sub_seq + "\n")

print(f"Created {pure_seq_file} with pure DNA strings ready for Deep DNAshape.")