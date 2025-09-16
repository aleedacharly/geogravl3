"""CLI driver to deseason a NetCDF grid time series."""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np

try:
    from netCDF4 import Dataset  # type: ignore
except ImportError:  # pragma: no cover
    Dataset = None  # type: ignore[assignment]

from .main_deseason_extrapolate import FitConfig
from .wrappers_grid import apply_grid


__all__ = ["main"]


def _require_netcdf4() -> None:
    """Raise if netCDF4 is not available."""
    if Dataset is None:
        raise RuntimeError(
            "netCDF4 is not available. Install it to use GRID_deseason CLI."
        )


def _read_nc_grid(path: str, var: str, time_var: str = "time") -> Tuple[np.ndarray, np.ndarray]:
    """Read `(time, data)` from a NetCDF file."""
    _require_netcdf4()
    assert Dataset is not None  # for type checkers
    with Dataset(path) as ds:
        data = np.asarray(ds.variables[var][:], dtype=float)  # (T, Y, X)
        t = np.asarray(ds.variables[time_var][:], dtype=float)  # (T,)
    return t, data


def _write_nc_grid(path: str, out: np.ndarray, var_name: str = "deseasoned") -> None:
    """Write a simple NetCDF file with the deseasoned data."""
    _require_netcdf4()
    assert Dataset is not None  # for type checkers
    T, Y, X = out.shape
    with Dataset(path, "w") as ds:
        ds.createDimension("time", T)
        ds.createDimension("y", Y)
        ds.createDimension("x", X)
        v = ds.createVariable(var_name, "f8", ("time", "y", "x"))
        v[:] = out


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    parser = argparse.ArgumentParser(
        description="Remove seasonal signal from a gridded NetCDF time series."
    )
    parser.add_argument("input", help="Input NetCDF file path")
    parser.add_argument("var", help="Variable name shaped as (time, y, x)")
    parser.add_argument("output", help="Output NetCDF file path")
    parser.add_argument("--mode", choices=["remove", "fit", "harmonics"], default="remove")
    parser.add_argument("--no-trend", action="store_true", help="Disable linear trend term")
    parser.add_argument("--no-annual", action="store_true", help="Disable annual harmonic")
    parser.add_argument("--no-semiannual", action="store_true", help="Disable semiannual harmonic")
    parser.add_argument("--start", type=int, default=None, help="Start index for fit window")
    parser.add_argument(
        "--end", type=int, default=None, help="End index for fit window (exclusive)"
    )
    args = parser.parse_args(argv)

    t, grid = _read_nc_grid(args.input, args.var)
    cfg = FitConfig(
        include_mean=True,
        trend=not args.no_trend,
        annual=not args.no_annual,
        semiannual=not args.no_semiannual,
    )
    res = apply_grid(
        t,
        grid,
        components=cfg,
        start_idx=args.start,
        end_idx=args.end,
        mode=args.mode,
    )
    out = res.get("output")
    if isinstance(out, np.ndarray):
        _write_nc_grid(args.output, out)
        return 0

    raise RuntimeError("Unexpected output type; expected numpy.ndarray.")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
