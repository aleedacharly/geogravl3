# run_ddk_filter.py
import argparse
import numpy as np
import re
import string
from typing import Tuple, Dict


# ---------- Binary SH coeffs I/O (simple square layout) ----------

def read_bin_coeffs(path: str, lmax: int) -> np.ndarray:
    """Read binary SH coefficients into a (lmax+1, lmax+1) array of float64."""
    size = (lmax + 1) * (lmax + 1)
    data = np.fromfile(path, dtype=np.float64, count=size)
    if data.size != size:
        raise ValueError(f"{path}: expected {size} float64 values for lmax={lmax}, got {data.size}")
    return data.reshape(lmax + 1, lmax + 1)


def write_bin_coeffs(path: str, coeffs: np.ndarray) -> None:
    """Write SH coefficients array back to binary float64."""
    coeffs.astype(np.float64).tofile(path)


# ---------- DDK3 loader (handles ASCII header + binary payload) ----------

def _read_header_and_payload(path: str, header_hint: int = 96) -> Tuple[str, int, np.ndarray]:
    """Return (ascii_header, header_bytes, payload_float64_array)."""
    with open(path, "rb") as f:
        # Try the hint first
        f.seek(0)
        head = f.read(header_hint)
        textset = set(bytes(string.printable, "ascii"))
        if any(b not in textset for b in head):
            # If the hint didn't land exactly at binary start, scan more bytes
            f.seek(0)
            head_scan = f.read(4096)
            offset = 0
            for i, by in enumerate(head_scan):
                if by not in textset:
                    offset = i
                    break
            header = head_scan[:offset].decode("latin1", errors="ignore")
        else:
            offset = header_hint
            header = head.decode("latin1", errors="ignore")
        # Read binary payload as float64
        f.seek(offset)
        payload = np.fromfile(f, dtype=np.float64)
    return header, offset, payload


def _parse_dims_from_header(text: str) -> Dict[str, int]:
    """Heuristically extract integers that look like sizes from ASCII header."""
    pairs = re.findall(r'(LMAX|NMAX|Lmax|nmax|rows|cols|nrec|size)\s*[:=]\s*(\d+)', text)
    return {k.lower(): int(v) for k, v in pairs}


def load_ddk3(path: str) -> Tuple[str, int, np.ndarray, Dict[str, int]]:
    """Load DDK3: returns (header_text, header_bytes, payload_float64, parsed_dims)."""
    header, offset, payload = _read_header_and_payload(path, header_hint=96)
    dims = _parse_dims_from_header(header)
    return header, offset, payload, dims


# ---------- Filtering strategies ----------

def apply_ddk_elementwise(coeffs: np.ndarray, w2d: np.ndarray) -> np.ndarray:
    """Element-wise multiply when weights are a (lmax+1, lmax+1) array."""
    if w2d.shape != coeffs.shape:
        raise ValueError(f"Weight shape {w2d.shape} != coeffs shape {coeffs.shape}")
    return coeffs * w2d


def apply_ddk_per_degree(coeffs: np.ndarray, wdeg: np.ndarray) -> np.ndarray:
    """Multiply degree deg row by wdeg[deg] for m<=deg."""
    lmax = coeffs.shape[0] - 1
    if wdeg.size < lmax + 1:
        raise ValueError(f"Degree-weight vector too short: {wdeg.size} < {lmax+1}")
    out = coeffs.copy()
    for deg in range(lmax + 1):
        out[deg, :deg + 1] *= wdeg[deg]
    return out


def apply_ddk_full_tri_matrix(coeffs: np.ndarray, wfull: np.ndarray) -> np.ndarray:
    """
    Apply full (N x N) matrix in triangular-packed order.
    N = (lmax+1)(lmax+2)/2. Coeffs are mapped (deg,m) with m<=deg into a vector.
    """
    lmax = coeffs.shape[0] - 1
    n_tri = (lmax + 1) * (lmax + 2) // 2
    if wfull.shape != (n_tri, n_tri):
        raise ValueError(f"Full matrix must be ({n_tri},{n_tri}), got {wfull.shape}")
    # pack triangular (deg,m) into vector
    vec = np.empty(n_tri, dtype=np.float64)
    k = 0
    for deg in range(lmax + 1):
        for m in range(deg + 1):
            vec[k] = coeffs[deg, m]
            k += 1
    # filter
    vec_out = wfull @ vec
    # unpack back
    out = np.zeros_like(coeffs)
    k = 0
    for deg in range(lmax + 1):
        for m in range(deg + 1):
            out[deg, m] = vec_out[k]
            k += 1
    # positions m>deg remain zero (same as input convention)
    return out


# ---------- Main runner ----------

def run_ddk_filter(input_bin: str, output_bin: str, ddk3_path: str, lmax: int) -> None:
    # 1) Read input coeffs
    coeffs = read_bin_coeffs(input_bin, lmax)

    # 2) Load DDK3 payload
    header, offset, payload, dims = load_ddk3(ddk3_path)

    # 3) Try common interpretations (in order of likelihood)
    size_sq = (lmax + 1) * (lmax + 1)
    n_tri = (lmax + 1) * (lmax + 2) // 2

    if payload.size == size_sq:
        # Case A: simple 2D weights per (deg,m)
        w2d = payload.reshape(lmax + 1, lmax + 1)
        out = apply_ddk_elementwise(coeffs, w2d)

    elif payload.size >= (lmax + 1):
        # Case B: per-degree weights available (use first lmax+1 values)
        wdeg = payload[: lmax + 1]
        out = apply_ddk_per_degree(coeffs, wdeg)

    elif payload.size == n_tri * n_tri:
        # Case C: full triangular matrix
        wfull = payload.reshape(n_tri, n_tri)
        out = apply_ddk_full_tri_matrix(coeffs, wfull)

    else:
        raise ValueError(
            f"DDK3 payload of length {payload.size} not recognized for lmax={lmax}.\n"
            f"Header (first 200 chars): {header[:200]!r}\n"
            f"Parsed dims: {dims}\n"
            f"Tried sizes: square={size_sq}, degree={lmax+1}, full_tri={n_tri*n_tri}"
        )

    # 4) Write result
    write_bin_coeffs(output_bin, out)


def main():
    parser = argparse.ArgumentParser(description="Apply DDK filter to binary SH coefficients using DDK3 weights.")
    parser.add_argument("--input", required=True, help="Input binary SH coeffs file (float64, shape (lmax+1)^2)")
    parser.add_argument("--output", required=True, help="Output binary file for filtered coeffs")
    parser.add_argument("--ddk", required=True, help="DDK3 binary weights file")
    parser.add_argument("--lmax", type=int, required=True, help="Maximum degree (input coeffs layout)")
    args = parser.parse_args()
    run_ddk_filter(args.input, args.output, args.ddk, args.lmax)


if __name__ == "__main__":
    main()
