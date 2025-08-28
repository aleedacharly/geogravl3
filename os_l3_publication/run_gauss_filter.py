# run_gauss_filter.py
import numpy as np
import argparse
from os_l3_publication.gaussian_filter import filt_gaussian

def read_bin_coeffs(filename, lmax):
    """Read binary spherical harmonic coefficients into a 2D array (degree x order)."""
    # Each coeff stored as float64 (8 bytes), degree m from 0 to l
    size = (lmax + 1) * (lmax + 1)
    data = np.fromfile(filename, dtype=np.float64, count=size)
    coeffs = data.reshape((lmax + 1, lmax + 1))
    return coeffs

def write_bin_coeffs(filename, coeffs):
    """Write spherical harmonic coefficients to binary file."""
    coeffs.astype(np.float64).tofile(filename)

def run_gauss_filter(input_bin, output_bin, lmax, radius_km):
    # Read input coefficients
    coeffs = read_bin_coeffs(input_bin, lmax)

    # Generate Gaussian weights
    gw = filt_gaussian(lmax, radius_km)

    # Apply filter: multiply each degree's coefficients by its weight
    for l in range(lmax + 1):
        coeffs[l, :l+1] *= gw[l]

    # Save filtered coefficients
    write_bin_coeffs(output_bin, coeffs)

def main():
    parser = argparse.ArgumentParser(description="Apply Gaussian filter to binary SH coefficients")
    parser.add_argument("--input", type=str, required=True, help="Input binary file")
    parser.add_argument("--output", type=str, required=True, help="Output binary file")
    parser.add_argument("--lmax", type=int, required=True, help="Maximum degree")
    parser.add_argument("--radius", type=float, required=True, help="Gaussian smoothing radius (km)")
    args = parser.parse_args()

    run_gauss_filter(args.input, args.output, args.lmax, args.radius)

if __name__ == "__main__":
    main()
