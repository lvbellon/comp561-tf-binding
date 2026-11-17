"""Step 1: extract every CTCF site from factorbookMotifPos with 7 bp flanks.

Output: ctcf_binding_7_leadtrail.txt (repo root)
Columns: chrom, start, end, score, strand, sequence

The sequence is written in GENOMIC (+ strand) orientation. Orienting each
site by its motif strand happens once, in positive_strand/convert_to_pos_strands.py.
(Previously both scripts reverse-complemented '-' sites, which cancelled out.)

The 7 bp flanks are needed by Deep DNAshape, which uses context around each base.
"""
import gzip
from pathlib import Path

from twobitreader import TwoBitFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

GENOME_FILE = DATA / "hg19.2bit"  # https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.2bit
INPUT_FILE = DATA / "factorbookMotifPos.txt.gz"
OUTPUT_FILE = ROOT / "ctcf_binding_7_leadtrail.txt"
TF_NAME = "CTCF"
FLANK = 7


def open_text(path):
    path = Path(path)
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def main():
    genome = TwoBitFile(str(GENOME_FILE))
    count = skipped = 0
    with open_text(INPUT_FILE) as fin, open(OUTPUT_FILE, "w") as fout:
        fout.write("chrom\tstart\tend\tscore\tstrand\tsequence\n")
        for line in fin:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            chrom, start_str, end_str, name, score, strand = parts[1:7]
            if name.upper() != TF_NAME:
                continue

            start, end = int(start_str), int(end_str)
            fetch_start, fetch_end = start - FLANK, end + FLANK
            if fetch_start < 0:
                skipped += 1
                continue
            try:
                # TwoBitFile uses 0-based, half-open coordinates like BED
                seq = genome[chrom][fetch_start:fetch_end]
            except KeyError:
                skipped += 1
                continue
            if len(seq) != fetch_end - fetch_start:  # ran off the chromosome end
                skipped += 1
                continue

            # Lower case (repeats) and upper case are treated the same
            fout.write(f"{chrom}\t{start}\t{end}\t{score}\t{strand}\t{seq.upper()}\n")
            count += 1
            if count % 10000 == 0:
                print(f"Processed {count} rows...")

    print(f"Done! Wrote {count} {TF_NAME} sites to {OUTPUT_FILE} (skipped {skipped}).")


if __name__ == "__main__":
    main()
