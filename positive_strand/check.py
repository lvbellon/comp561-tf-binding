import pandas as pd

old = pd.read_csv("data_with_dna_shapes.txt", sep="\t", dtype=str)
new = pd.read_csv("rearranged_data_with_dna_shapes.txt", sep="\t", dtype=str)

assert len(old.columns) == len(new.columns), "column count changed"
assert old.shape == new.shape, "shape changed"
pd.testing.assert_frame_equal(old[new.columns], new)
print("Identical values, only column order differs")