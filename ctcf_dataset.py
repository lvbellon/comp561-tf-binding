"""One shared definition of the dataset, used by the baseline and every experiment.

Same sites as baseline/log_reg1_baseline.ipynb:
  - positives: all CTCF sites fully inside a GM12878 regulatory region (mask = 1)
  - negatives: the top-k scoring PWM look-alikes per chromosome, k = number of
    positives on that chromosome (the negative file is sorted by score)
  - chromosome hold-out: TEST_CHROMS for test, VAL_CHROMS for validation, rest = train

Both classes must be in MOTIF orientation (the pipeline on this branch, or
orient_existing_shapes.py on older '+' strand files). load_sites() checks this.

The 'score' column is never a feature: for positives it is the Factorbook score,
for negatives the PWM score used to pick them, so it would leak the label.

Set the environment variable CTCF_ROOT to use data in another folder
(default: the repo root, i.e. ctcf_data/ and orig_data/ next to this file).
Set CTCF_CACHE to keep the (large) experiment caches in another folder, e.g. outside
OneDrive (default: experiments/<name>/cache/ inside the repo, ignored by git).
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CTCF_ROOT", Path(__file__).resolve().parent))
POS_FILE = ROOT / "ctcf_data" / "pos_data_with_dna_shapes.txt"
NEG_FILE = ROOT / "ctcf_data" / "neg_data_with_dna_shapes.txt"
MASK_FILE = ROOT / "ctcf_data" / "ctcf_binding_7_leadtrail_pos_in_reg_region_mask.txt"
PWM_FILE = ROOT / "orig_data" / "factorbookMotifPwm.txt"
GENOME_FILE = ROOT / "orig_data" / "hg19.2bit"

TEST_CHROMS = {"chr6", "chr7"}
VAL_CHROMS = {"chr8", "chr9", "chrX"}
FLANK, CORE = 7, 15
META = ["chrom", "start", "end", "strand", "sequence"]
SHAPE_COL = re.compile(r"^(shear|stretch|stagger|buckle|prot|opening|mgw|shift|slide|rise|tilt|roll|helt)_\d+$")


def cache_dir(experiment_dir):
    """Cache folder for an experiment: $CTCF_CACHE/<experiment name> if set, else <experiment>/cache."""
    experiment_dir = Path(experiment_dir)
    base = os.environ.get("CTCF_CACHE")
    return Path(base) / experiment_dir.name if base else experiment_dir / "cache"


def reverse_complement(seq):
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def load_pwm(path=PWM_FILE, tf="CTCF"):
    """(4, L) probability matrix, rows A, C, G, T."""
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        if parts[0] == tf:
            return np.array([[float(x) for x in b.strip(",").split(",") if x] for b in parts[2:6]])
    raise ValueError(f"{tf} not found in {path}")


def forward_fraction(seqs, pwm):
    """Fraction of sequences whose 15 bp core matches the PWM better forward than reverse."""
    idx = {c: i for i, c in enumerate("ACGT")}
    n_fwd = n = 0
    for s in seqs:
        core = s[FLANK:FLANK + CORE]
        if any(c not in idx for c in core):
            continue
        fwd = sum(pwm[idx[c], j] for j, c in enumerate(core))
        rev = sum(pwm[idx[c], j] for j, c in enumerate(reverse_complement(core)))
        n_fwd += fwd >= rev
        n += 1
    return n_fwd / max(n, 1)


def shape_columns(df):
    return [c for c in df.columns if SHAPE_COL.match(c)]


def load_sites(shapes=True, check_orientation=True):
    """DataFrame: chrom, start, end, strand, sequence, label (+ the 189 shape columns if shapes=True)."""
    pos_cols = pd.read_csv(POS_FILE, sep="\t", nrows=0).columns.tolist()
    neg_cols = pd.read_csv(NEG_FILE, sep="\t", nrows=0).columns.tolist()
    for name, cols in [("positive", pos_cols), ("negative", neg_cols)]:
        missing = [c for c in META if c not in cols]
        if missing:
            raise ValueError(f"{name} file has no {missing} column(s). These files look like the old "
                             "'+' strand version: run  python pipeline/orient_existing_shapes.py  first.")
    shp = shape_columns(pd.DataFrame(columns=pos_cols))
    if shapes and shp != shape_columns(pd.DataFrame(columns=neg_cols)):
        raise ValueError("positive and negative files have different shape columns")
    use = META + (shp if shapes else [])

    pos = pd.read_csv(POS_FILE, sep="\t", usecols=use)[use]
    mask = pd.read_csv(MASK_FILE, sep="\t").iloc[:, 0].to_numpy() == 1
    if len(mask) != len(pos):
        raise ValueError(f"mask has {len(mask)} rows but the positive file has {len(pos)}")
    pos = pos[mask].reset_index(drop=True)

    neg = pd.read_csv(NEG_FILE, sep="\t", usecols=use)[use]
    k = pos["chrom"].value_counts()
    neg = pd.concat([neg[neg["chrom"] == c].head(n) for c, n in k.items()]).reset_index(drop=True)

    df = pd.concat([pos.copy().assign(label=1), neg.copy().assign(label=0)], ignore_index=True)
    if check_orientation:
        pwm = load_pwm()
        for lab, name in [(1, "positives"), (0, "negatives")]:
            sample = df.loc[df["label"] == lab, "sequence"].sample(min(3000, (df["label"] == lab).sum()),
                                                                    random_state=0)
            frac = forward_fraction(sample, pwm)
            if frac < 0.95:
                raise RuntimeError(f"Only {frac:.0%} of {name} read the motif forward: the data is not in "
                                   "motif orientation. Run  python pipeline/orient_existing_shapes.py  first.")
    return df


def split_of(chrom):
    """'train' / 'val' / 'test' for each chromosome name."""
    chrom = np.asarray(chrom)
    return np.where(np.isin(chrom, list(TEST_CHROMS)), "test",
                    np.where(np.isin(chrom, list(VAL_CHROMS)), "val", "train"))
