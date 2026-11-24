from intervaltree import IntervalTree, Interval
import pandas as pd
import numpy as np
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--motif_pwm", default="orig_data/factorbookMotifPwm.txt")
parser.add_argument("--tf", default="CTCF")
parser.add_argument("--reg_regions", default="ctcf_data/reg_region_seqs.txt")
parser.add_argument("--pos_sites", default="ctcf_data/ctcf_binding_7_leadtrail.txt")
parser.add_argument("--output", default="ctcf_data/negative_ctcf_sites.txt")
parser.add_argument("--target_count", type=int, default=160000)

args = parser.parse_args()

motif_pwm_file = args.motif_pwm
tf_string = args.tf
reg_region_df_path = args.reg_regions
pos_sites_df = args.pos_sites
output_path = args.output
target_count = args.target_count

def get_pwm_for(tf_string):
    with open(motif_pwm_file, 'r') as fin:
        for line in fin:
            if line.split('\t', 1)[0] == tf_string:
                return line.strip()

    return None


def get_pwm(raw_line):
    # 1. Split the line by tabs or whitespace
    parts = raw_line.strip().split("\t")
    motif_name = parts[0]
    motif_len = int(parts[1])
    
    # 2. The next 4 blocks correspond to A, C, G, T probabilities across the 15 positions
    pwm_rows = []
    for block in parts[2:]:
      # Clean up trailing commas and split by comma to get floats
      vals = [float(x) for x in block.strip(",").split(",")]
      if len(vals) == motif_len:
        pwm_rows.append(vals)
    
    # Convert to a NumPy array of shape (4, 15) -> Rows = [A, C, G, T], Cols = Positions 1-15
    pwm_matrix = np.array(pwm_rows)
    
    #print("Parsed PWM Shape:", pwm_matrix.shape)

    #deal with 'N' in data
    neg_inf_row = np.full((1, 15), -1e9)
    pwm_with_n = np.vstack([pwm_matrix, neg_inf_row])

    #Deep DNAshape needs leading and trailing 7bp flanks, we don't want Ns in those flanks
    # 1. Create the left flank: shape (5, 7) with 0s for rows 0-3, and -1e9 for row 4
    left_flank = np.zeros((5, 7))
    left_flank[4, :] = -1e9
    
    # 2. Create the right flank: identical shape and value rules
    right_flank = np.zeros((5, 7))
    right_flank[4, :] = -1e9
    
    # 3. Concatenate horizontally along axis 1: [left_flank, original_pwm, right_flank]
    # 7 + 15 + 7 = 29 columns total
    padded_pwm = np.hstack([left_flank, pwm_with_n, right_flank])
    
    #print("New padded shape:", padded_pwm.shape)  # Should be (5, 29)

    return padded_pwm

pwm = get_pwm(get_pwm_for(tf_string))

one_hot_dict = {'A': 0, 'C': 1, 'G': 2, 'T':3, 'N':4}

reg_region_df = pd.read_csv(reg_region_df_path, sep="\t")





all_results = []

for i in range(len(reg_region_df)):
    row = reg_region_df.iloc[i]
    chrom = row["chrom"]
    start = row["start"]
    seq = row["sequence"]
    
    # 1. Convert sequence to integer indices and build forward one-hot matrix: shape (L, 5)
    int_indices = [one_hot_dict.get(char, 4) for char in seq]
    one_hot_matrix = np.eye(5)[int_indices]

    #fastest way to do strided `np.sum(one_hot_matrix[i:i+29] * pwm), with stride of 1, according to gemini
    # 2. Forward Strand Scores
    scores_fwd = sum(
        np.correlate(one_hot_matrix[:, c], pwm[c, :], mode="valid")
        for c in range(5)
    )
    
    # 3. Reverse Complement Strand Scores
    # Swap columns: A(0)<->T(3), C(1)<->G(2), leave N(4) alone
    rc_one_hot = one_hot_matrix[::-1, [3, 2, 1, 0, 4]]
    
    scores_rev_raw = sum(
        np.correlate(rc_one_hot[:, c], pwm[c, :], mode="valid")
        for c in range(5)
    )
    
    # Align reverse scores so index `j` matches the same genomic window as the forward strand
    scores_rev = scores_rev_raw[::-1]
    
    # 4. Take the MAX between forward and reverse complement scores element-wise
    scores = np.maximum(scores_fwd, scores_rev)

    # Remember WHICH strand scored best, so get_neg_site_seqs_with_7bp_flanks.py can
    # put the negative in motif orientation (same as the positives)
    strands = np.where(scores_fwd >= scores_rev, "+", "-")

    # 5. Vectorized coordinate generation
    n_scores = len(scores)
    starts = start + np.arange(n_scores)
    ends = starts + 15
    
    # 6. Pack into DataFrame
    region_df = pd.DataFrame({
        "chrom": chrom,
        "start": starts,
        "end": ends,
        "score": scores,
        "strand": strands,
    })
    all_results.append(region_df)

# Combine, sort by score descending, and reset index
final_df = pd.concat(all_results, ignore_index=True)
final_df = final_df.sort_values(by="score", ascending=False).reset_index(drop=True)






binding_df = pd.read_csv(pos_sites_df, sep="\t")
chroms = binding_df['chrom']
starts = binding_df['start'].to_numpy()
ends = starts + 15
intervals = np.stack([chroms, starts, ends], axis=1)



# 1. Initialize chromosome-specific interval trees and populate with your positive intervals
chrom_trees = {}

for chrom, start, end in intervals:
    start, end = int(start), int(end)
    if chrom not in chrom_trees:
        chrom_trees[chrom] = IntervalTree()
    chrom_trees[chrom].add(Interval(start, end))

# 2. Greedy selection loop over your sorted final_df
selected_rows = []

for _, row in final_df.iterrows():
    if len(selected_rows) >= target_count:
        break

    chrom = row["chrom"]
    start = int(row["start"])
    end = int(row["end"])

    # Ensure a tree exists for this chromosome (if a new chr pops up)
    if chrom not in chrom_trees:
        chrom_trees[chrom] = IntervalTree()

    # Check for overlaps with positive intervals OR already-selected negative intervals
    if not chrom_trees[chrom].overlaps(start, end):
        # Accept the row
        selected_rows.append(row)

        # Add it to the tree so future intervals cannot overlap with it
        chrom_trees[chrom].add(Interval(start, end))

# 3. Convert back to a clean DataFrame
negative_df = pd.DataFrame(selected_rows).reset_index(drop=True)

print(
    f"Successfully selected {len(negative_df)} non-overlapping negative sites!"
)



negative_df.to_csv(output_path, sep="\t", index=False)