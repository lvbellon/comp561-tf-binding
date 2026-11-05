from twobitreader import TwoBitFile

# Load the local .2bit file (instant and tiny footprint)
genome = TwoBitFile('../hg19.2bit')

input_file = 'negative_ctcf_sites.txt'
output_file = 'neg_ctcf_sites_7bp_flanks.txt'

count = 0
with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
    fout.write("chrom\tstart\tend\tscore\tsequence\n")
    
    for i, line in enumerate(fin):
        if i == 0:
            continue
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        
        chrom, start_str, end_str, score = parts[0], parts[1], parts[2], parts[3]
        
        orig_start = int(start_str)
        orig_end = int(end_str)
        
        fetch_start = orig_start - 7 #leading flank of 7bp for deep DNAshape
        fetch_end = orig_end + 7 #trailing flank of 7bp for deep DNAshape
            
        try:
            # TwoBitFile uses 0-based indexing just like BED format
            seq = genome[chrom][fetch_start:fetch_end]
        except KeyError:
            continue
                    
        seq = seq.upper()
        
        fout.write(f"{chrom}\t{orig_start}\t{orig_end}\t{score}\t{seq}\n")
        count += 1
        
        if count % 1000 == 0:
            print(f"Processed {count} rows...")

print(f"Done! Extracted {count} active regulatory regions locally in seconds into {output_file}")