# run_gauss_filter.py

import numpy as np
from filters.gaussian import filt_gaussian
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Run Gaussian filter to compute and save spherical harmonic weights."
    )
    parser.add_argument(
        "--lmax", type=int, required=True,
        help="Maximum degree of spherical harmonics (Lmax)"
    )
    parser.add_argument(
        "--radius", type=int, required=True,
        help="Gaussian filter radius in km"
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Path to output file (saved as NumPy .npz format)"
    )
    args = parser.parse_args()

    gw = filt_gaussian(args.lmax, args.radius)
    np.savez(args.output, gw=gw)

if __name__ == "__main__":
    main()
