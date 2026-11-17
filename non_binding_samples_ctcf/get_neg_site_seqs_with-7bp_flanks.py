"""Step 6: extract negative-site sequences (+7 bp flanks) in MOTIF orientation.

Input:  non_binding_samples_ctcf/negative_ctcf_sites.txt   (from process2.ipynb;
        columns chrom, start, end, score, strand)
Output: non_binding_samples_ctcf/neg_ctcf_sites_7bp_flanks.txt
        columns chrom, start, end, score, strand, sequence  (same layout as positives)

'strand' is the strand on which the CTCF PWM scored best. Windows that scored best
on '-' are reverse-complemented, exactly like '-' positives, so that both classes
have the motif in the same orientation.
"""
from pathlib import Path

from twobitreader import TwoBitFile

HERE = Path(__file__).resolve().parent
GENOME_FILE = HERE.parent / "data" / "hg19.2bit"
INPUT_FILE = HERE / "negative_ctcf_sites.txt"
OUTPUT_FILE = HERE / "neg_ctcf_sites_7bp_flanks.txt"
FLANK = 7


def reverse_complement(seq):
    return seq.translate(str.maketrans("ATCGNatcgn", "TAGCNtagcn"))[::-1]


def main():
    genome = TwoBitFile(str(GENOME_FILE))
    count = 0
    with open(INPUT_FILE, "r") as fin, open(OUTPUT_FILE, "w") as fout:
        header = fin.readline().strip().split("\t")
        if "strand" not in header:
            raise ValueError(
                "negative_ctcf_sites.txt has no 'strand' column. Re-run process2.ipynb "
                "(the fixed version records the best-scoring strand)."
            )
        col = {name: i for i, name in enumerate(header)}
        fout.write("chrom\tstart\tend\tscore\tstrand\tsequence\n")

        for line in fin:
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            chrom = parts[col["chrom"]]
            start, end = int(parts[col["start"]]), int(parts[col["end"]])
            score, strand = parts[col["score"]], parts[col["strand"]]

            try:
                seq = genome[chrom][start - FLANK:end + FLANK].upper()
            except KeyError:
                continue
            if strand == "-":
                seq = reverse_complement(seq)

            fout.write(f"{chrom}\t{start}\t{end}\t{score}\t{strand}\t{seq}\n")
            count += 1
            if count % 10000 == 0:
                print(f"Processed {count} rows...")

    print(f"Done! Extracted {count} negative sites into {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
