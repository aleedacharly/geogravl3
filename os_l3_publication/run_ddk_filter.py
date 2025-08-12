# run_ddk_filter.py
import numpy as np
import argparse

def read_bin_coeffs(filename, lmax):
    """Read binary spherical harmonic coefficients into a 2D array (degree x order)."""
    size = (lmax + 1) * (lmax + 1)
    data = np.fromfile(filename, dtype=np.float64, count=size)
    coeffs = data.reshape((lmax + 1, lmax + 1))
    return coeffs

def write_bin_coeffs(filename, coeffs):
    """Write spherical harmonic coefficients to binary file."""
    coeffs.astype(np.float64).tofile(filename)

def load_ddk_weights(ddk_file, lmax):
    """
    Load DDK weights from binary file.
    Assumes the DDK file contains an (lmax+1) x (lmax+1) array in float64 format.
    """
    size = (lmax + 1) * (lmax + 1)
    data = np.fromfile(ddk_file, dtype=np.float64, count=size)
    weights = data.reshape((lmax + 1, lmax + 1))
    return weights

def run_ddk_filter(input_bin, output_bin, ddk_file, lmax):
    # Read input coefficients
    coeffs = read_bin_coeffs(input_bin, lmax)

    # Load DDK weights
    weights = load_ddk_weights(ddk_file, lmax)

    # Apply DDK filter (element-wise multiplication)
    coeffs *= weights

    # Save filtered coefficients
    write_bin_coeffs(output_bin, coeffs)

def main():
    parser = argparse.ArgumentParser(description="Apply DDK filter to binary SH coefficients")
    parser.add_argument("--input", type=str, required=True, help="Input binary file with SH coefficients")
    parser.add_argument("--output", type=str, required=True, help="Output binary file for filtered coefficients")
    parser.add_argument("--ddk", type=str, required=True, help="DDK binary weight file")
    parser.add_argument("--lmax", type=int, required=True, help="Maximum degree")
    args = parser.parse_args()

    run_ddk_filter(args.input, args.output, args.ddk, args.lmax)

if __name__ == "__main__":
    main()
