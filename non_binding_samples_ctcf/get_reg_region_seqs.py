"""Step 4: extract the sequence of every GM12878 active regulatory region (+7 bp flanks).

Output: non_binding_samples_ctcf/reg_region_seqs.txt  (input for process2.ipynb)
"""
import gzip
from pathlib import Path

from twobitreader import TwoBitFile

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
GENOME_FILE = DATA / "hg19.2bit"
INPUT_FILE = DATA / "wgEncodeRegTfbsClusteredV3.GM12878.merged.bed.gz"
OUTPUT_FILE = HERE / "reg_region_seqs.txt"
FLANK = 7  # Deep DNAshape needs 7 bp of context on each side


def main():
    genome = TwoBitFile(str(GENOME_FILE))
    opener = gzip.open if str(INPUT_FILE).endswith(".gz") else open
    count = total_len = 0
    with opener(INPUT_FILE, "rt") as fin, open(OUTPUT_FILE, "w") as fout:
        fout.write("chrom\tstart\tend\tsequence\n")
        for line in fin:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            fetch_start, fetch_end = start - FLANK, end + FLANK
            if fetch_start < 0:
                continue
            try:
                seq = genome[chrom][fetch_start:fetch_end]
            except KeyError:
                continue
            if len(seq) != fetch_end - fetch_start:
                continue
            total_len += end - start
            fout.write(f"{chrom}\t{start}\t{end}\t{seq.upper()}\n")
            count += 1
            if count % 10000 == 0:
                print(f"Processed {count} rows...")

    print(f"Done! Extracted {count} active regulatory regions into {OUTPUT_FILE}")
    print(f"Total region length (bp): {total_len}")


if __name__ == "__main__":
    main()
