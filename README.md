# comp561-tf-binding

COMP 561 project: predicting CTCF binding from DNA shape (GM12878, hg19).

Run the commands in [`readme.txt`](readme.txt) in order, from the repo root.
Inputs go in `orig_data/`, outputs in `ctcf_data/`; neither is in git.

On this branch, all sequences (positives and negatives) are in motif orientation: sites whose CTCF motif is on the '-' strand are reverse-complemented before Deep DNAshape.
