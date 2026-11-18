"""Is Deep DNAshape strand-symmetric? (run in Colab, two cells)

If the shape of a reverse complement is just the forward shape in reverse order
(sometimes with a sign flip), we can put the '-' sites in motif orientation by
reordering the shape values we already have, without re-running Deep DNAshape.

CELL 1 writes test_input.txt (50 sequences + their 50 reverse complements).
Then run your usual Deep DNAshape step on test_input.txt and save the 13 outputs
(shape_output_MGW.txt, shape_output_Roll.txt, ...) in the folder test_shape_data/.
CELL 2 prints one line per feature with the verdict.
"""

# ===================== CELL 1: make the test input =====================
import os
import random

random.seed(0)
SRC = "ctcf_data/pos_deep_dnashape_input.txt"   # change if your file is elsewhere
N = 50


def reverse_complement(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


if os.path.exists(SRC):
    seqs = [l.strip() for l in open(SRC) if l.strip() and "N" not in l]
    seqs = random.sample(seqs, N)                       # real CTCF sites
else:
    seqs = ["".join(random.choice("ACGT") for _ in range(29)) for _ in range(N)]  # random 29 bp
    print("(source file not found: using random sequences)")

with open("test_input.txt", "w") as f:
    f.write("\n".join(seqs + [reverse_complement(s) for s in seqs]) + "\n")
print(f"test_input.txt: {N} sequences + their {N} reverse complements")

# ===== NOW: run your usual Deep DNAshape step on test_input.txt, =====
# ===== and save the 13 output files in the folder test_shape_data/ =====


# ===================== CELL 2: compare forward vs reverse complement =====================
import numpy as np

FOLDER = "test_shape_data"
FEATURES = ["Shear", "Stretch", "Stagger", "Buckle", "ProT", "Opening", "MGW",
            "Shift", "Slide", "Rise", "Tilt", "Roll", "HelT"]


def read(path):
    rows = []
    for line in open(path):
        if line.strip():
            rows.append([float(x) if x not in ("NA", "nan") else np.nan
                         for x in line.replace(",", " ").split()])
    return np.array(rows)


print(f"{'feature':<8} {'values':>6}  {'corr(reversed)':>14} {'corr(-reversed)':>15} {'max diff':>9}  verdict")
for feat in FEATURES:
    v = read(f"{FOLDER}/shape_output_{feat}.txt")
    n = len(v) // 2
    fwd, rc = v[:n], v[n:]
    fwd_rev = fwd[:, ::-1]                    # forward values in reverse order
    ok = ~np.isnan(fwd_rev) & ~np.isnan(rc)
    a, b = fwd_rev[ok], rc[ok]
    c_same, c_flip = np.corrcoef(a, b)[0, 1], np.corrcoef(-a, b)[0, 1]
    if c_same > 0.99:
        verdict, diff = "OK: just reverse", np.abs(a - b).max()
    elif c_flip > 0.99:
        verdict, diff = "OK: reverse AND flip sign", np.abs(-a - b).max()
    else:
        verdict, diff = "NOT symmetric -> needs re-run", np.abs(a - b).max()
    print(f"{feat:<8} {v.shape[1]:>6}  {c_same:>14.4f} {c_flip:>15.4f} {diff:>9.4f}  {verdict}")
