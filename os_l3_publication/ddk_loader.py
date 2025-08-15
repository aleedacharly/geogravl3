# ddk_loader.py
import numpy as np
import re
import string

def _read_header_and_payload(path, header_hint=96):
    with open(path, "rb") as f:
        # Try the hint first
        f.seek(0)
        head = f.read(header_hint)
        # If the hinted header still looks binary, expand and auto-detect
        if any(b not in bytes(string.printable, "ascii") for b in head):
            # fall back: scan more bytes for a clean ASCII header
            f.seek(0)
            head = f.read(4096)
            # find the first non-printable as binary start
            textset = set(bytes(string.printable, "ascii"))
            offset = 0
            for i, by in enumerate(head):
                if by not in textset:
                    offset = i
                    break
        else:
            offset = header_hint
        # read payload
        f.seek(offset)
        payload = np.fromfile(f, dtype=np.float64)
    return head[:offset].decode("latin1", errors="ignore"), offset, payload

def _parse_dims_from_header(text):
    # Try to extract integers that look like sizes (e.g., LMAX, NREC, ROWS/COLS)
    # This is heuristic—adapt if your header shows specific labels.
    # Example matches: "LMAX 60", "rows=1819", "cols=673", etc.
    m = re.findall(r'(LMAX|NMAX|Lmax|nmax|rows|cols|nrec|size)\s*[:=]\s*(\d+)', text)
    dims = {k.lower(): int(v) for k, v in m}
    return dims

def load_ddk_weights(path):
    """
    Load a DDK3 (BINV2.x) binary filter file:
    - Reads ASCII header
    - Reads float64 payload
    - Returns (header_text, payload) for the caller to interpret
    """
    header_text, offset, payload = _read_header_and_payload(path)
    dims = _parse_dims_from_header(header_text)

    return header_text, payload, dims
