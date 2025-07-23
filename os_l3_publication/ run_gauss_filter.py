# run_gauss_filter.py

import numpy as np
from filters.gaussian import filt_gaussian
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Generate Gaussian filter weights for spherical harmonics."
    )
    parser.add_argument("--lmax", type=int, required=True, help="Maximum SH degree (Lmax)")
    parser.add_argument("--radius", type=int, required=True, help="Gaussian radius in km")
    parser.add_argument("--output", type=str, required=True, help="Output .npz file path")

    args = parser.parse_args()

    gw = filt_gaussian(args.lmax, args.radius)
    np.savez(args.output, gw=gw)

if __name__ == "__main__":
    main()
