import argparse
from twobitreader import TwoBitFile


parser = argparse.ArgumentParser()

parser.add_argument("--genome", default="orig_data\\hg19.2bit")
parser.add_argument("--input", default="orig_data\\factorbookMotifPos.txt")
parser.add_argument("--output", default="ctcf_data\\ctcf_binding_7_leadtrail.txt")

args = parser.parse_args()

genome_path = args.genome
input_file = args.input
output_file = args.output

genome = TwoBitFile(genome_path)

def reverse_complement(seq):
    translat = str.maketrans('ATCGatcgNn', 'TAGCtagcNn')
    return seq.translate(translat)[::-1]

count = 0
with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
    # sequence is in MOTIF orientation: '-' sites are reverse-complemented (below),
    # so the CTCF motif reads the same direction in every row. 'strand' keeps the
    # original genomic strand.
    fout.write("chrom\tstart\tend\tscore\tstrand\tsequence\n")
    
    for line in fin:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        
        chrom, start_str, end_str, name, score, strand = parts[1], parts[2], parts[3], parts[4], parts[5], parts[6]
        
        if name.upper() == 'CTCF':
            orig_start = int(start_str)
            orig_end = int(end_str)
            
            chrom_seq = genome[chrom]
            fetch_start = max(0, orig_start - 7)
            fetch_end = min(len(chrom_seq), orig_end + 7)

            seq = chrom_seq[fetch_start:fetch_end]
                
            # motif orientation: flip sites whose motif is on the '-' strand
            if strand == '-':
                seq = reverse_complement(seq)
            
            seq = seq.upper()
            
            fout.write(f"{chrom}\t{orig_start}\t{orig_end}\t{score}\t{strand}\t{seq}\n")
            count += 1
            
            if count % 1000 == 0:
                print(f"Processed {count} rows...")

print(f"Done! Extracted {count} CTCF entries locally in seconds into {output_file}")