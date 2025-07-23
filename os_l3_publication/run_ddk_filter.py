# run_ddk_filter.py

import numpy as np
from filters.ddk import filt_ddk, filt_ddk_sigma
from filters.io import read_sh_coeffs, write_sh_coeffs, get_num_epochs
import argparse
import os

def main():
    parser = argparse.ArgumentParser(
        description="Run DDK filter on SH coefficients from NetCDF files."
    )
    parser.add_argument("--input", type=str, required=True, help="Input SH NetCDF file")
    parser.add_argument("--varname", type=str, required=True, help="Variable name in input file")
    parser.add_argument("--output", type=str, required=True, help="Output SH NetCDF file")
    parser.add_argument("--degmax", type=int, required=True, help="Maximum degree")
    parser.add_argument("--ddk_matrix", type=str, required=True, help="DDK matrix file (.npz)")
    parser.add_argument("--error", action="store_true", help="Enable error propagation")
    parser.add_argument("--filt_degmax", type=int, default=180, help="Optional filter degree max")

    args = parser.parse_args()

    degmax = args.degmax
    num_epochs = get_num_epochs(args.input)

    for epoch in range(1, num_epochs + 1):
        kffin, time = read_sh_coeffs(args.input, args.varname, degmax, epoch)
        kffout = np.zeros_like(kffin)

        if args.error:
            varname_err = f"{args.varname}_error"
            outname_err = args.output.replace(".nc", "_err.nc")

            kfferr_in, _ = read_sh_coeffs(args.input, varname_err, degmax, epoch)
            kfferr_out = np.zeros_like(kfferr_in)

            kffout, kfferr_out = filt_ddk_sigma(
                kffin, kfferr_in, degmax, args.ddk_matrix, args.filt_degmax
            )

            write_sh_coeffs(args.output, args.varname, degmax, epoch, kffout, time)
            write_sh_coeffs(outname_err, varname_err, degmax, epoch, kfferr_out, time)

        else:
            kffout = filt_ddk(kffin, degmax, args.ddk_matrix, args.filt_degmax)
            write_sh_coeffs(args.output, args.varname, degmax, epoch, kffout, time)

if __name__ == "__main__":
    main()
