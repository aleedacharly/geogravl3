# probe_ddk3.py
import numpy as np
import string

PATH = "DDK3"

def find_binary_offset(b):
    # find first non-texty byte → start of binary
    text = set(bytes(string.printable, "ascii"))
    for i, by in enumerate(b):
        if by not in text:
            return i
    return 0

with open(PATH, "rb") as f:
    head = f.read(2048)
    offset = find_binary_offset(head)
    f.seek(offset)
    data = np.fromfile(f, dtype=np.float64)

print(f"Header offset (bytes): {offset}")
print(f"Float64 count after header: {data.size}")

# Try to guess lmax
cands = []
for L in range(10, 721):  # try up to 720
    sq = (L+1)*(L+1)
    tri = (L+1)*(L+2)//2
    if data.size == sq:
        cands.append(("square ( (L+1)^2 )", L))
    if data.size == tri:
        cands.append(("triangular ( (L+1)(L+2)/2 )", L))
    if data.size == tri*tri:
        cands.append(("full conv matrix (tri x tri)", L))
    if data.size == sq*2:
        cands.append(("square x2", L))

print("Candidate (layout, lmax):")
for t in cands[:10]:
    print("  ", t)
