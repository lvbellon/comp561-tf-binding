"""Does motif orientation help logistic regression? And is it leakage?

Sequence-only logistic regression on the 15 bp core, trained three times on the SAME
sites, SAME negatives (top-k per chromosome, as in baseline/log_reg1_baseline.ipynb)
and SAME chromosome split (test chr6, chr7; validation chr8, chr9, chrX):

  1. genome '+' strand        : every site as it is on the genome map
  2. motif orientation        : '-' sites reverse-complemented (positives: Factorbook
                                strand, negatives: best-scoring PWM strand)
  3. one rule for every site  : leakage check. Every site, positive or negative, is
                                flipped if the PWM scores better on the reverse strand.
                                This rule only looks at the DNA letters, never at the
                                label, so it cannot leak the label.

If 2 and 3 give the same accuracy, the gain from orientation is not leakage.
No Deep DNAshape needed (sequence only).

Works with both data versions (it detects which one it gets):
  - old outputs: everything on the genome '+' strand
  - new outputs from this branch: '-' sites already flipped

Usage (from the repo root, after the pipeline steps that make these files):
  python checks/orientation_logreg_test.py
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pos", default="ctcf_data/ctcf_binding_7_leadtrail.txt")
ap.add_argument("--mask", default="ctcf_data/ctcf_binding_7_leadtrail_pos_in_reg_region_mask.txt")
ap.add_argument("--neg", default="ctcf_data/neg_ctcf_sites_7bp_flanks.txt")
ap.add_argument("--pwm", default="orig_data/factorbookMotifPwm.txt")
args = ap.parse_args()

TEST, VAL = ["chr6", "chr7"], ["chr8", "chr9", "chrX"]
IDX = {c: i for i, c in enumerate("ACGT")}


def rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


# CTCF PWM, scored like process_reg_regions_for_negatives.py (sum of probabilities)
line = [l for l in open(args.pwm) if l.split("\t")[0] == "CTCF"][0].strip().split("\t")
M = np.array([[float(x) for x in b.strip(",").split(",")] for b in line[2:6]])


def score(core):
    return sum(M[IDX[c], j] for j, c in enumerate(core))


def best_strand(seq):
    core = seq[7:22]
    return "+" if score(core) >= score(rc(core)) else "-"


def to_genome_strand(df, name):
    """Return sequences on the genome '+' strand, whatever version of the file this is."""
    if "strand" not in df.columns:
        return df["sequence"].tolist()                      # old negatives: genome strand
    minus = df["strand"].values == "-"
    flipped = np.mean([best_strand(s) == "+" for s in df["sequence"].values[minus][:2000]]) > 0.9
    print(f"  {name}: {'already in motif orientation -> undo the flip' if flipped else 'genome + strand'}")
    if not flipped:
        return df["sequence"].tolist()
    return [rc(s) if m else s for s, m in zip(df["sequence"], minus)]


pos = pd.read_csv(args.pos, sep="\t")
pos.columns = ["chrom", "start", "end", "score", "strand", "sequence"]
mask = pd.read_csv(args.mask, sep="\t").iloc[:, 0].values == 1
pos = pos[mask].reset_index(drop=True)
neg = pd.read_csv(args.neg, sep="\t")
neg = neg.rename(columns={neg.columns[-1]: "sequence"})
k = pos["chrom"].value_counts()                             # top-k negatives per chromosome
neg = pd.concat([neg[neg["chrom"] == c].head(n) for c, n in k.items()]).reset_index(drop=True)

print("Reading data:")
pos_seq, neg_seq = to_genome_strand(pos, "positives"), to_genome_strand(neg, "negatives")
seqs = pos_seq + neg_seq
y = np.r_[np.ones(len(pos_seq), int), np.zeros(len(neg_seq), int)]
chrom = np.r_[pos["chrom"].values, neg["chrom"].values]
test, val = np.isin(chrom, TEST), np.isin(chrom, VAL)
train = ~test & ~val

pos_strand = pos["strand"].tolist()
neg_strand = [best_strand(s) for s in neg_seq]
one_rule = [best_strand(s) for s in seqs]
agree = np.mean(np.array(one_rule[:len(pos_seq)]) == np.array(pos_strand))
print(f"  one sequence-only rule picks the same strand as Factorbook for {agree:.1%} of positives")
print(f"  {train.sum()} train, {val.sum()} val, {test.sum()} test sites\n")


def onehot(ss):
    a = np.array([[IDX[c] for c in s[7:22]] for s in ss])
    return np.eye(4)[a].reshape(len(ss), -1)


versions = {
    "1. genome '+' strand": seqs,
    "2. motif orientation": [rc(s) if st == "-" else s for s, st in zip(seqs, pos_strand + neg_strand)],
    "3. one rule for every site": [rc(s) if st == "-" else s for s, st in zip(seqs, one_rule)],
}
print(f"{'orientation':<28} {'val acc':>8} {'test acc':>9} {'test ROC-AUC':>13}")
for name, ss in versions.items():
    X = onehot(ss)
    m = LogisticRegression(max_iter=2000).fit(X[train], y[train])
    pv, pt = m.predict_proba(X[val])[:, 1], m.predict_proba(X[test])[:, 1]
    print(f"{name:<28} {accuracy_score(y[val], pv > .5):>8.3f} {accuracy_score(y[test], pt > .5):>9.3f} "
          f"{roc_auc_score(y[test], pt):>13.3f}")
