# import urllib.request
# import json
# import ssl

# input_file = 'factorbookMotifPos.txt'
# output_file = 'ctcf_binding_7_leadtrail.txt'

# def reverse_complement(seq):
#     translat = str.maketrans('ATCGatcgNn', 'TAGCtagcNn')
#     return seq.translate(translat)[::-1]

# # def fetch_ucsc_sequence(chrom, start, end):
# #     """Fetches genomic sequence from UCSC hg19 REST API online."""
# #     url = f"https://api.genome.ucsc.edu/getData/sequence?genome=hg19;chrom={chrom};start={start};end={end}"
# #     try:
# #         req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
# #         with urllib.request.urlopen(req) as response:
# #             data = json.loads(response.read().decode())
# #             return data.get('dna', None)
# #     except Exception as e:
# #         print(f"Error fetching {chrom}:{start}-{end} -> {e}")
# #         return None

# def fetch_ucsc_sequence(chrom, start, end):
#     """Fetches genomic sequence from UCSC hg19 REST API online with bypassed SSL check."""
#     url = f"https://api.genome.ucsc.edu/getData/sequence?genome=hg19;chrom={chrom};start={start};end={end}"
    
#     # Create an unverified SSL context to fix certificate errors
#     context = ssl._create_unverified_context()  # <--- Add this
    
#     try:
#         req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
#         with urllib.request.urlopen(req, context=context) as response:  # <--- Pass context here
#             data = json.loads(response.read().decode())
#             return data.get('dna', None)
#     except Exception as e:
#         print(f"Error fetching {chrom}:{start}-{end} -> {e}")
#         return None

# count = 0
# with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
#     fout.write("chrom\tstart\tend\tscore\tstrand\tsequence\n")
    
#     for line in fin:
#         if not line.strip():
#             continue
#         parts = line.strip().split()
#         if len(parts) < 7:
#             continue
        
#         chrom, start_str, end_str, name, score, strand = parts[1], parts[2], parts[3], parts[4], parts[5], parts[6]
        
#         if name.upper() == 'CTCF':
#             orig_start = int(start_str)
#             orig_end = int(end_str)
            
#             # Add 7 nucleotides to leading and trailing flanks for fetching sequence
#             fetch_start = orig_start - 7
#             fetch_end = orig_end + 7
            
#             # Fetch sequence online using expanded coordinates
#             seq = fetch_ucsc_sequence(chrom, fetch_start, fetch_end)
#             if not seq:
#                 continue
                
#             # Handle negative strand reverse complement
#             if strand == '-':
#                 seq = reverse_complement(seq)
            
#             # Treat repeats (lowercase) and non-repeats (uppercase) the same
#             seq = seq.upper()
            
#             # Save the ORIGINAL start and end values to the file
#             fout.write(f"{chrom}\t{orig_start}\t{orig_end}\t{score}\t{strand}\t{seq}\n")
#             count += 1

#             # Print progress every 50 rows so you know it's running
#             if count % 50 == 0:
#                 print(f"Processed {count} CTCF entries...")

# print(f"Done! Extracted {count} CTCF entries online into {output_file}")





from twobitreader import TwoBitFile

# Load the local .2bit file (instant and tiny footprint)
genome = TwoBitFile('hg19.2bit')

input_file = 'factorbookMotifPos.txt'
output_file = 'ctcf_binding_7_leadtrail.txt'

def reverse_complement(seq):
    translat = str.maketrans('ATCGatcgNn', 'TAGCtagcNn')
    return seq.translate(translat)[::-1]

count = 0
with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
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
            
            fetch_start = orig_start - 7
            fetch_end = orig_end + 7
            
            try:
                # TwoBitFile uses 0-based indexing just like BED format
                seq = genome[chrom][fetch_start:fetch_end]
            except KeyError:
                continue
                
            if strand == '-':
                seq = reverse_complement(seq)
            
            seq = seq.upper()
            
            fout.write(f"{chrom}\t{orig_start}\t{orig_end}\t{score}\t{strand}\t{seq}\n")
            count += 1
            
            if count % 1000 == 0:
                print(f"Processed {count} rows...")

print(f"Done! Extracted {count} CTCF entries locally in seconds into {output_file}")