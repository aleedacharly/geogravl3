# run_gauss_filter_weights.py

import numpy as np
from filters.gaussian import filt_gaussian
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Generate Gaussian filter weights and save them to a binary or npz file."
    )
    parser.add_argument("--lmax", type=int, required=True,
                        help="Maximum spherical harmonic degree (Lmax)")
    parser.add_argument("--radius", type=float, required=True,
                        help="Gaussian smoothing radius (km)")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to output file (.npz)")

    args = parser.parse_args()

    gw = filt_gaussian(args.lmax, args.radius)
    np.savez(args.output, gw=gw)
    print(f"Gaussian weights saved to {args.output}")

if __name__ == "__main__":
    main()
