# run_ddk_filter_weights.py

import numpy as np
import argparse
from filters.ddk import filt_ddk

def main():
    parser = argparse.ArgumentParser(
        description="Run DDK filter on spherical harmonic coefficients using binary DDK weights."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input SH coefficients (.npz file with 'KFFin')")
    parser.add_argument("--wfile", type=str, required=True,
                        help="Path to DDK weight binary file (.bin)")
    parser.add_argument("--lmax", type=int, required=True,
                        help="Maximum spherical harmonic degree (Lmax)")
    parser.add_argument("--wmax", type=int, required=True,
                        help="Maximum degree for filtering (usually <= Lmax)")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save filtered coefficients (.npz)")

    args = parser.parse_args()

    # Load input coefficients (assumed saved as npz with 'KFFin')
    data = np.load(args.input)
    KFFin = data["KFFin"]

    # Apply DDK filter
    KFFout = filt_ddk(KFFin, args.lmax, args.wfile, args.wmax)

    # Save filtered coefficients
    np.savez(args.output, KFFout=KFFout)

    print(f"DDK filter applied successfully. Output saved to {args.output}")

if __name__ == "__main__":
    main()
