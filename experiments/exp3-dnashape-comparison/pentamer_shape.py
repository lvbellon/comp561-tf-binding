"""Pentamer DNAshape (Zhou et al. 2013, the DNAshapeR lookup table) in Python, no R needed.

A re-implementation of DNAshapeR's getShape() for MGW, ProT, Roll and HelT (the 4 classic features,
also used by Mathelier et al. 2016), following its C++ source (TsuPeiChiu/DNAshapeR, src/):
  - query table: QueryTable[] in src/TableCompiler.cpp (Monte Carlo averages per pentamer; a pentamer
    absent from the table is looked up as its reverse complement)
  - base features (MGW = "minor", ProT = "propel"): value at base i = table value of the pentamer
    centred on i; the first and last 2 bases are NA                          (predict_groove_width)
  - step features (Roll = "roll", HelT = "twist"): each pentamer has 2 central steps (1 and 2); step i
    (between bases i and i+1) is the mean of step 1 of the pentamer starting at i-1 and step 2 of the
    pentamer starting at i-2; one pentamer at the second and second-to-last step; the outermost steps
    are NA. A reverse-complement lookup swaps steps 1 and 2                   (predict_step_parameters)
  None of the 4 features changes sign on the reverse strand (only Shear, Buckle, Shift and Tilt do).
Checked against DNAshapeR's own example output (inst/extdata/SingleSeqsample.fa.MGW), see test().

The table is downloaded once from GitHub into the experiment cache (DNAshapeR is GPL; not copied into
this repository).
"""
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
import ctcf_dataset as ds  # noqa: E402

URL = "https://raw.githubusercontent.com/TsuPeiChiu/DNAshapeR/master/src/TableCompiler.cpp"
# column of the average in each table row (after the pentamer); see properties::load_data_from_vector
COLUMNS = {"MGW": [0], "ProT": [6], "Roll": [15, 18], "HelT": [21, 24]}
STEP = {"Roll", "HelT"}
COMP = str.maketrans("ACGT", "TGCA")


def load_table(cache=None):
    """{pentamer: {feature: value or (step1, step2)}} for the 512 ACGT pentamers in the table."""
    cache = Path(cache or ds.cache_dir(HERE)) / "TableCompiler.cpp"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, cache)
    rows = re.findall(r'"([ACGTMQ]{5}) ([^"]+)"', cache.read_text())
    table = {}
    for pent, vals in rows:
        if set(pent) <= set("ACGT"):
            v = [float(x) for x in vals.split()]
            assert len(v) == 90, (pent, len(v))
            table[pent] = {f: [v[c] for c in cols] for f, cols in COLUMNS.items()}
    assert len(table) == 512, len(table)          # 1024 pentamers, each stored once per strand pair
    return table


def lookup(table, pent):
    """(entry, is_reverse_complement)"""
    if pent in table:
        return table[pent], False
    return table[pent.translate(COMP)[::-1]], True


def shape(seq, table, feature):
    """Values per base (base features, len L) or per step (step features, len L-1); NaN where undefined."""
    L = len(seq)
    pents = [lookup(table, seq[j:j + 5]) if set(seq[j:j + 5]) <= set("ACGT") else None for j in range(L - 4)]
    if feature not in STEP:
        out = np.full(L, np.nan)
        for j, p in enumerate(pents):
            if p is not None:
                out[j + 2] = p[0][feature][0]
        return out

    def step_value(p, k):                  # k = 0 (step 1) or 1 (step 2) of a pentamer
        entry, rc = p
        return entry[feature][1 - k if rc else k]

    out = np.full(L - 1, np.nan)
    for i in range(1, L - 2):
        vals = []
        if i - 1 <= len(pents) - 1 and pents[i - 1] is not None:     # pentamer starting at i-1: its step 1
            vals.append(step_value(pents[i - 1], 0))
        if i - 2 >= 0 and pents[i - 2] is not None:                  # pentamer starting at i-2: its step 2
            vals.append(step_value(pents[i - 2], 1))
        if vals:
            out[i] = np.mean(vals)
    return out


def test():
    """DNAshapeR's example: inst/extdata/SingleSeqsample.fa -> SingleSeqsample.fa.MGW (2 decimals)."""
    table = load_table()
    seq = "AAGCGTAAGATCAAGCGTAAGATC"
    expected = [np.nan, np.nan, 4.63, 4.86, 5.32, 6.11, 5.62, 4.93, 3.90, 4.36, 4.77, 5.52, 5.40, 4.94,
                4.63, 4.86, 5.32, 6.11, 5.62, 4.93, 3.90, 4.36, np.nan, np.nan]
    got = shape(seq, table, "MGW")
    assert np.allclose(got, expected, atol=0.006, equal_nan=True), (got, expected)
    # reverse-complement symmetry: MGW reverses; steps reverse (no sign change for Roll / HelT)
    rc = seq.translate(COMP)[::-1]
    for f in ["MGW", "ProT", "Roll", "HelT"]:
        a, b = shape(seq, table, f), shape(rc, table, f)[::-1]
        assert np.allclose(a, b, atol=1e-9, equal_nan=True), f
    print("pentamer_shape: matches DNAshapeR's example output (MGW) and is strand-symmetric")


if __name__ == "__main__":
    test()
