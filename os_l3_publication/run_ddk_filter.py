# run_ddk_filter.py

import numpy as np
from filters.ddk import load_ddk_weights
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Load and save DDK filter weights from matrix file."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to DDK weight matrix file (.txt or .npz)")
    parser.add_argument("--output", type=str, required=True, help="Path to output .npz file")

    args = parser.parse_args()

    weights = load_ddk_weights(args.input)
    np.savez(args.output, weights=weights)

if __name__ == "__main__":
    main()
