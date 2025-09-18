"""Provide all-in-one time-series deseasoning utilities.

This module fits and removes mean, trend, annual, and semiannual components from 1-D time
series, and applies the same logic to grids and spherical-harmonic (SH) coefficient arrays.
It supports both windowed fits (populate results only inside the fit window) and subset-fit
full-apply behavior (fit on a window and evaluate over the full time axis). A minimal CLI
is included for gridded NetCDF inputs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np

try:  # pragma: no cover
    from netCDF4 import Dataset  # type: ignore
except ImportError:  # pragma: no cover
    Dataset = None  # type: ignore[assignment]

__all__ = [
    "YEAR_DAYS",
    "TWOPI",
    "FitConfig",
    "fit_harmonics",
    "remove_harmonic_components_windowed",
    "deseason_series_windowed",
    "remove_harmonic_components_extrapolate",
    "apply_harmonic_components_grid",
    "apply_sh",
    "main",
]

YEAR_DAYS = 365.2422
TWOPI = 2.0 * np.pi


# -------------------------------
# Config and design matrix helpers
# -------------------------------


@dataclass
class FitConfig:
    """Flags to include or exclude deterministic components."""

    include_mean: bool = True
    trend: bool = True
    annual: bool = True
    semiannual: bool = True


def _num_params(cfg: FitConfig) -> int:
    """Return the number of parameters implied by the configuration."""
    p = 0
    if cfg.include_mean:
        p += 1
    if cfg.trend:
        p += 1
    if cfg.annual:
        p += 2
    if cfg.semiannual:
        p += 2
    return p


def _design_matrix(
    t: np.ndarray,
    cfg: FitConfig,
    *,
    t_center: Optional[float] = None,
) -> np.ndarray:
    """Build the design matrix for the selected components.

    Parameters
    ----------
    t
        Time in days (shape (N,)).
    cfg
        Component selection flags.
    t_center
        Reference time (days) used to center the trend term for numerical conditioning.

    Returns
    -------
    np.ndarray
        Design matrix with shape (N, P), where:
        - N is the number of time samples (len(t)).
        - P is the number of model components included according to `cfg`.
    """
    t = np.asarray(t, dtype=float)
    cols = []

    if cfg.include_mean:
        cols.append(np.ones_like(t))

    if cfg.trend:
        if t_center is None or not np.isfinite(t_center):
            t_center = float(np.nanmean(t))
        cols.append(t - t_center)

    if cfg.annual:
        w1 = TWOPI / YEAR_DAYS
        cols.append(np.cos(w1 * t))
        cols.append(np.sin(w1 * t))

    if cfg.semiannual:
        w2 = TWOPI / (YEAR_DAYS / 2.0)
        cols.append(np.cos(w2 * t))
        cols.append(np.sin(w2 * t))

    if not cols:
        raise ValueError("Design matrix would be empty (no components selected).")

    return np.column_stack(cols)


def _solve_lstsq(
    X: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    C: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve an ordinary, weighted, or generalized least squares problem.

    Parameters
    ----------
    X : np.ndarray
        Design matrix with shape (Nv, P).
    y : np.ndarray
        Observation vector with shape (Nv,).
    w : np.ndarray, optional
        Weights applied to the observations (shape (Nv,)). Interpreted as the
        inverse of the standard deviation for each observation. Mutually
        exclusive with `C`.
    C : np.ndarray, optional
        Full covariance matrix of the observations with shape (Nv, Nv).
        If provided, generalized least squares is solved. Mutually exclusive
        with `w`.

    Returns
    -------
    np.ndarray
        Estimated model parameters with shape (P,).
    """
    if w is not None and C is not None:
        raise ValueError("Provide either weights `w` or covariance `C`, not both.")

    if C is not None:
        # Generalized least squares: solve (X^T C^-1 X) beta = X^T C^-1 y
        Cinv = np.linalg.inv(C)
        Xt_Cinv = X.T @ Cinv
        beta = np.linalg.solve(Xt_Cinv @ X, Xt_Cinv @ y)
    elif w is not None:
        if np.any(~np.isfinite(w)):
            raise ValueError("Weights contain non-finite values after masking.")
        if np.any(w < 0):
            raise ValueError("Weights must be non-negative.")
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    else:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _amplitude_phase_from_beta(
    beta: np.ndarray,
    cfg: FitConfig,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Extract amplitude and phase for present harmonics from the coefficient vector.

    The phase convention is: if the harmonic term is ``A*cos(w t) + B*sin(w t)``, then we
    report ``R = hypot(A, B)`` and ``phi = atan2(-B, A)`` so the term may be written as
    ``R * cos(w t + phi)``.
    """
    amp: Dict[str, float] = {}
    ph: Dict[str, float] = {}

    k = 0
    if cfg.include_mean:
        k += 1
    if cfg.trend:
        k += 1

    if cfg.annual:
        if k + 1 < beta.size:
            A1, B1 = float(beta[k]), float(beta[k + 1])
            amp["annual"] = float(np.hypot(A1, B1))
            ph["annual"] = float(np.arctan2(-B1, A1))
        k += 2

    if cfg.semiannual:
        if k + 1 < beta.size:
            A2, B2 = float(beta[k]), float(beta[k + 1])
            amp["semiannual"] = float(np.hypot(A2, B2))
            ph["semiannual"] = float(np.arctan2(-B2, A2))
        k += 2

    return amp, ph


# -----------------
# Core 1-D routines
# -----------------


def fit_harmonics(
    t: np.ndarray,
    y: np.ndarray,
    cfg: Optional[FitConfig] = None,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Fit mean, trend, and harmonic components by (weighted) least squares.

    Notes
    -----
    * Uses all finite samples (in ``t``, ``y``, and ``weights`` if provided).
    * Requires ``Nv >= P`` parameters; otherwise raises a ``ValueError``.
    * Evaluates the fitted model at all finite ``t`` (NaN elsewhere).

    Returns
    -------
    dict
        Dictionary with the following keys:

        - ``beta`` : np.ndarray
            Estimated model parameters with shape (P,).
        - ``y_fit`` : np.ndarray
            Fitted model evaluated at all finite ``t``.
        - ``y_resid`` : np.ndarray
            Residuals (observations minus fitted model).
        - ``X`` : np.ndarray
            Design matrix used in the fit.
        - ``cfg`` : FitConfig
            Component selection flags.
        - ``mask_valid`` : np.ndarray
            Boolean mask of valid samples.
        - ``amplitude`` : dict
            Amplitudes of harmonic components.
        - ``phase`` : dict
            Phases of harmonic components (radians).
        - ``t_center`` : float
            Reference time (days) used to center the trend term.
    """
    cfg = cfg or FitConfig()
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    mask_valid = np.isfinite(t) & np.isfinite(y)
    w_valid = None
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        mask_valid &= np.isfinite(weights)
        w_valid = weights[mask_valid]

    t_valid = t[mask_valid]
    y_valid = y[mask_valid]

    Nv = t_valid.size
    P = _num_params(cfg)

    if Nv < P:
        raise ValueError(
            f"Insufficient observations: Nv={Nv} < P={P}. "
            "At least as many observations as parameters are required."
        )

    if Nv == 0:
        return {
            "beta": np.array([]),
            "y_fit": np.full_like(y, np.nan, dtype=float),
            "y_resid": np.full_like(y, np.nan, dtype=float),
            "X": np.empty((0, 0)),
            "cfg": cfg,
            "mask_valid": mask_valid,
            "amplitude": {},
            "phase": {},
            "t_center": np.nan,
        }

    t_center = float(np.nanmean(t_valid))
    X = _design_matrix(t_valid, cfg, t_center=t_center)

    beta = _solve_lstsq(X, y_valid, w=w_valid)

    y_fit_valid = X @ beta
    y_resid_valid = y_valid - y_fit_valid

    y_fit = np.full_like(y, np.nan, dtype=float)
    y_resid = np.full_like(y, np.nan, dtype=float)
    y_fit[mask_valid] = y_fit_valid
    y_resid[mask_valid] = y_resid_valid

    amplitude, phase = _amplitude_phase_from_beta(beta, cfg)

    return {
        "beta": beta,
        "y_fit": y_fit,
        "y_resid": y_resid,
        "X": X,
        "cfg": cfg,
        "mask_valid": mask_valid,
        "amplitude": amplitude,
        "phase": phase,
        "t_center": t_center,
    }
    if Nv < P:
        raise ValueError(
            f"Insufficient observations: Nv={Nv} < P={P}. "
            "At least as many observations as parameters are required."
        )

    cfg = cfg or FitConfig()

    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(t) & np.isfinite(y)
    wv = None
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        valid &= np.isfinite(weights)
        wv = weights[valid]

    Nv = int(valid.sum())
    if Nv == 0:
        n = y.size
        return {
            "beta": np.array([]),
            "y_fit": np.full(n, np.nan, float),
            "y_resid": np.full(n, np.nan, float),
            "X": np.empty((0, 0)),
            "cfg": cfg,
            "mask_valid": valid,
            "amplitude": {},
            "phase": {},
            "t_center": np.nan,
        }

    P = _num_params(cfg)
    if Nv < P:
        n = y.size
        return {
            "beta": np.array([]),
            "y_fit": np.full(n, np.nan, float),
            "y_resid": np.full(n, np.nan, float),
            "X": np.empty((0, 0)),
            "cfg": cfg,
            "mask_valid": valid,
            "amplitude": {},
            "phase": {},
            "t_center": float(np.nanmean(t[valid])) if Nv > 0 else np.nan,
        }

    t_center = float(np.nanmean(t[valid]))
    Xfit = _design_matrix(t[valid], cfg, t_center=t_center)
    beta = _solve_lstsq(Xfit, y[valid], wv)

    y_model = np.full_like(y, np.nan, dtype=float)
    fin_t = np.isfinite(t)
    if fin_t.any():
        Xall = _design_matrix(t[fin_t], cfg, t_center=t_center)
        y_model[fin_t] = Xall @ beta

    y_resid = y - y_model
    amp, ph = _amplitude_phase_from_beta(beta, cfg)

    # build dictionary of named coefficients
    coeffs: Dict[str, float] = {}
    k = 0
    if cfg.include_mean:
        coeffs["mean"] = float(beta[k])
        k += 1
    if cfg.trend:
        coeffs["trend"] = float(beta[k])  # slope term
        k += 1
    if cfg.annual:
        coeffs["annual_cos"] = float(beta[k])
        coeffs["annual_sin"] = float(beta[k + 1])
        k += 2
    if cfg.semiannual:
        coeffs["semiannual_cos"] = float(beta[k])
        coeffs["semiannual_sin"] = float(beta[k + 1])
        k += 2

    return {
        "beta": beta,
        "y_fit": y_model,
        "y_resid": y_resid,
        "X": Xfit,
        "cfg": cfg,
        "mask_valid": valid,
        "amplitude": amp,
        "phase": ph,
        "t_center": t_center,
        "coefficients": coeffs,   # <-- new entry
    }


def remove_harmonic_components_windowed(
    t: np.ndarray,
    y: np.ndarray,
    cfg: Optional[FitConfig] = None,
    weights: Optional[np.ndarray] = None,
    mode: str = "remove",
) -> Dict[str, Union[np.ndarray, Dict[str, np.ndarray]]]:
    """Wrap ``fit_harmonics`` and return output based on the selected mode.

    Modes
    -----
    'remove'    → output is ``y - y_fit``.
    'fit'       → output is the fitted signal ``y_fit``.
    'harmonics' → output is ``{'beta', 'amplitude', 'phase'}``.

    Returns
    -------
    dict
        The full result from ``fit_harmonics`` plus an ``'output'`` key as described above.

    Raises
    ------
    ValueError
        If ``mode`` is not one of ``'remove'``, ``'fit'``, or ``'harmonics'``.
    """
    res = fit_harmonics(t, y, cfg=cfg, weights=weights)
    if mode == "remove":
        res["output"] = res["y_resid"]
    elif mode == "fit":
        res["output"] = res["y_fit"]
    elif mode == "harmonics":
        res["output"] = {
            "beta": res["beta"],
            "amplitude": res["amplitude"],
            "phase": res["phase"],
        }
    else:
        raise ValueError("mode must be one of: 'remove', 'fit', 'harmonics'")
    return res


# -----------------------------------
# 1-D windowed vs. subset-fit/full-apply
# -----------------------------------


def deseason_series_windowed(
    times: np.ndarray,
    data: np.ndarray,
    *,
    components: Optional[FitConfig] = None,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    mode: str = "remove",
    weights: Optional[np.ndarray] = None,
) -> Dict[str, Union[np.ndarray, Dict[str, np.ndarray], Tuple[int, int]]]:
    """Fit and remove components only inside the window and leave NaN elsewhere.

    The function fits on the slice ``[start_idx:end_idx]`` and populates outputs only inside
    that window. Values outside the window remain NaN.

    Returns
    -------
    dict
        Keys include ``'y_fit_full'``, ``'y_resid_full'``, ``'output_full'``, and ``'fit_window'``,
        along with the fit results from the window.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(data, dtype=float)
    n = y.size

    s = 0 if start_idx is None else int(start_idx)
    e = n if end_idx is None else int(end_idx)
    if not (0 <= s <= e <= n):
        raise ValueError("Invalid fit window bounds.")

    cfg = components or FitConfig()
    w_sub = None
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != y.shape:
            raise ValueError("weights must match the shape of data for windowed mode.")
        w_sub = weights[s:e]

    sub = remove_harmonic_components_windowed(t[s:e], y[s:e], cfg=cfg, weights=w_sub, mode=mode)

    y_fit_full = np.full(n, np.nan, float)
    y_resid_full = np.full(n, np.nan, float)
    if isinstance(sub.get("y_fit"), np.ndarray):
        y_fit_full[s:e] = sub["y_fit"]
    if isinstance(sub.get("y_resid"), np.ndarray):
        y_resid_full[s:e] = sub["y_resid"]

    if mode == "remove":
        output_full: Union[np.ndarray, Dict[str, np.ndarray]] = y_resid_full
    elif mode == "fit":
        output_full = y_fit_full
    elif mode == "harmonics":
        output_full = sub["output"]
    else:
        raise ValueError("mode must be one of: 'remove', 'fit', 'harmonics'.")

    sub.update(
        {
            "y_fit_full": y_fit_full,
            "y_resid_full": y_resid_full,
            "output_full": output_full,
            "fit_window": (s, e),
        }
    )
    return sub


def remove_harmonic_components_extrapolate(
    times: np.ndarray,
    data: np.ndarray,
    *,
    components: Optional[FitConfig] = None,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    mode: str = "remove",
    weights: Optional[np.ndarray] = None,
) -> Dict[str, Union[np.ndarray, Dict[str, np.ndarray], Tuple[int, int]]]:
    """Fit on a window and then evaluate across the full time span.

    The function fits only on the slice ``[start_idx:end_idx]`` to obtain the coefficients
    and a fixed centering time. It then evaluates the fitted model on the entire time axis.

    Returns
    -------
    dict
        Keys: ``'beta'``, ``'amplitude'``, ``'phase'``, ``'t_center'``, ``'mask_valid_window'``,
        ``'y_fit_full'``, ``'y_resid_full'``, ``'output_full'``, and ``'fit_window'``.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(data, dtype=float)
    n = y.size

    s = 0 if start_idx is None else int(start_idx)
    e = n if end_idx is None else int(end_idx)
    if not (0 <= s <= e <= n):
        raise ValueError("Invalid fit window bounds.")

    cfg = components or FitConfig()
    w_sub = None
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != y.shape:
            raise ValueError(
                "weights must match the shape of data for extrapolate mode (same length as data)."
            )
        w_sub = weights[s:e]

    fit = fit_harmonics(t[s:e], y[s:e], cfg=cfg, weights=w_sub)
    beta = fit["beta"]
    t_center = fit["t_center"]
    mask_valid_window = fit["mask_valid"]

    if beta.size:
        fin_t = np.isfinite(t)
        y_fit_full = np.full(n, np.nan, float)
        X_full = _design_matrix(t[fin_t], cfg, t_center=t_center)
        y_fit_full[fin_t] = X_full @ beta
    else:
        y_fit_full = np.full(n, np.nan, float)

    y_resid_full = y - y_fit_full

    if mode == "remove":
        output_full: Union[np.ndarray, Dict[str, np.ndarray]] = y_resid_full
    elif mode == "fit":
        output_full = y_fit_full
    elif mode == "harmonics":
        amp, ph = fit["amplitude"], fit["phase"]
        output_full = {"beta": beta, "amplitude": amp, "phase": ph}
    else:
        raise ValueError("mode must be one of: 'remove', 'fit', 'harmonics'.")

    return {
        "beta": beta,
        "amplitude": fit["amplitude"],
        "phase": fit["phase"],
        "t_center": t_center,
        "mask_valid_window": mask_valid_window,
        "y_fit_full": y_fit_full,
        "y_resid_full": y_resid_full,
        "output_full": output_full,
        "fit_window": (s, e),
    }


# -------------
# Grid wrapper
# -------------


def apply_harmonic_components_grid(
    times: np.ndarray,
    grid: np.ndarray,
    *,
    components: Optional[FitConfig] = None,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    mode: str = "remove",
    weights: Optional[Union[np.ndarray, float]] = None,
) -> Dict[str, np.ndarray]:
    """Apply subset-fit/full-apply deseasoning independently to each grid cell.

    Parameters
    ----------
    times
        Array with shape (T,).
    grid
        Data array with shape (T, Ny, Nx).
    components, start_idx, end_idx, mode
        Parameters forwarded to ``remove_harmonic_components_extrapolate``.
    weights
        Optional weights of shape (T,) or (T, Ny, Nx). If provided, pass per-cell weights
        to the 1-D fit.

    Returns
    -------
    dict
        ``{'output': ndarray (T, Ny, Nx)}`` with residuals (``'remove'``) or fitted signal
        (``'fit'``). In ``'harmonics'`` mode, returns NaNs (per-cell dicts are not embeddable).
    """
    t = np.asarray(times, dtype=float)
    data = np.asarray(grid, dtype=float)
    if data.ndim != 3:
        raise ValueError("grid must have shape (T, Ny, Nx)")
    T, Ny, Nx = data.shape
    if t.shape[0] != T:
        raise ValueError("times length must match grid.shape[0]")

    cfg = components or FitConfig()
    out = np.full((T, Ny, Nx), np.nan, float)

    def _weights_for_cell(j: int, i: int) -> Optional[np.ndarray]:
        if weights is None:
            return None
        w = np.asarray(weights)
        if w.ndim == 1:
            if w.shape[0] != T:
                raise ValueError("weights 1-D length must match T")
            return w
        if w.shape != data.shape:
            raise ValueError("weights (T, Ny, Nx) must match grid shape")
        return w[:, j, i]

    for j in range(Ny):
        for i in range(Nx):
            ts = data[:, j, i]
            if not np.isfinite(ts).any():
                continue
            w_ts = _weights_for_cell(j, i)
            res = remove_harmonic_components_extrapolate(
                t,
                ts,
                components=cfg,
                start_idx=start_idx,
                end_idx=end_idx,
                mode=mode,
                weights=w_ts,
            )
            r = res["output_full"]
            if isinstance(r, np.ndarray):
                out[:, j, i] = r

    return {"output": out}


# -----------------------------
# Spherical-harmonic wrapper
# -----------------------------


def apply_sh(
    times: np.ndarray,
    C: np.ndarray,
    S: np.ndarray,
    *,
    components: Optional[FitConfig] = None,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    mode: str = "remove",
    triangular: bool = True,
) -> Dict[str, np.ndarray]:
    """Apply subset-fit/full-apply deseasoning to SH coefficients ``C_{lm}(t)`` and ``S_{lm}(t)``.

    Parameters
    ----------
    times
        Array with shape (T,).
    C, S
        Coefficient arrays with shape (T, L+1, L+1).
    triangular
        If True, process only indices with ``m <= l``; otherwise process the full square.

    Returns
    -------
    dict
        ``{'C_out': (T, L+1, L+1), 'S_out': (T, L+1, L+1)}``.
    """
    t = np.asarray(times, dtype=float)
    C = np.asarray(C, dtype=float)
    S = np.asarray(S, dtype=float)

    if C.shape != S.shape or C.ndim != 3:
        raise ValueError("C and S must be (T, L+1, L+1) and have equal shapes.")
    T, Lp1, _ = C.shape
    if t.shape[0] != T:
        raise ValueError("times length must match C.shape[0]")

    cfg = components or FitConfig()
    C_out = np.full_like(C, np.nan, dtype=float)
    S_out = np.full_like(S, np.nan, dtype=float)

    for ell in range(Lp1):
        mmax = ell if triangular else Lp1 - 1
        for m in range(mmax + 1):
            resC = remove_harmonic_components_extrapolate(
                t, C[:, ell, m], components=cfg, start_idx=start_idx, end_idx=end_idx, mode=mode
            )
            resS = remove_harmonic_components_extrapolate(
                t, S[:, ell, m], components=cfg, start_idx=start_idx, end_idx=end_idx, mode=mode
            )
            outC = resC["output_full"]
            outS = resS["output_full"]
            if isinstance(outC, np.ndarray):
                C_out[:, ell, m] = outC
            if isinstance(outS, np.ndarray):
                S_out[:, ell, m] = outS

    return {"C_out": C_out, "S_out": S_out}


# ---------------
# Minimal CLI I/O
# ---------------


def _require_netcdf4() -> None:  # pragma: no cover
    """Raise an error if netCDF4 is not available."""
    if Dataset is None:
        raise RuntimeError("netCDF4 is not available. Install it to use the CLI.")


def _read_nc_grid(  # pragma: no cover
    path: str,
    var: str,
    time_var: str = "time",
) -> Tuple[np.ndarray, np.ndarray]:
    """Read time and data from a NetCDF file, assuming time is already in days."""
    _require_netcdf4()
    assert Dataset is not None
    with Dataset(path) as ds:
        var_obj = ds.variables[var]
        data = np.array(var_obj[:], dtype=float)  # (T, Y, X)
        t = np.array(ds.variables[time_var][:], dtype=float)  # (T,)

        if hasattr(var_obj, "_FillValue"):
            fv = float(var_obj._FillValue)
            data = np.where(np.isclose(data, fv), np.nan, data)
        if hasattr(var_obj, "missing_value"):
            mv = float(var_obj.missing_value)
            data = np.where(np.isclose(data, mv), np.nan, data)
    return t, data


def _write_nc_grid(  # pragma: no cover
    path: str,
    out: np.ndarray,
    var_name: str = "deseasoned",
) -> None:
    """Write a simple NetCDF file with the deseasoned data (no CF metadata copied)."""
    _require_netcdf4()
    assert Dataset is not None
    T, Y, X = out.shape
    with Dataset(path, "w") as ds:
        ds.createDimension("time", T)
        ds.createDimension("y", Y)
        ds.createDimension("x", X)
        v = ds.createVariable(var_name, "f8", ("time", "y", "x"))
        v[:] = out


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover
    """Run the CLI for processing gridded NetCDF time series."""
    parser = argparse.ArgumentParser(description="Deseason a gridded NetCDF time series.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_grid = sub.add_parser("grid", help="Process a (time, y, x) NetCDF variable")
    p_grid.add_argument("input", help="Input NetCDF file path")
    p_grid.add_argument("var", help="Variable name shaped as (time, y, x)")
    p_grid.add_argument("output", help="Output NetCDF file path")
    p_grid.add_argument("--time-var", default="time", help="Name of time variable (default: time)")
    p_grid.add_argument("--mode", choices=["remove", "fit", "harmonics"], default="remove")
    p_grid.add_argument("--no-trend", action="store_true", help="Disable linear trend term")
    p_grid.add_argument("--no-annual", action="store_true", help="Disable annual harmonic")
    p_grid.add_argument("--no-semiannual", action="store_true", help="Disable semiannual harmonic")
    p_grid.add_argument("--start", type=int, default=None, help="Start index (inclusive) for fit window")
    p_grid.add_argument("--end", type=int, default=None, help="End index (exclusive) for fit window")

    args = parser.parse_args(argv)

    if args.cmd == "grid":
        t, grid = _read_nc_grid(args.input, args.var, args.time_var)
        cfg = FitConfig(
            include_mean=True,
            trend=not args.no_trend,
            annual=not args.no_annual,
            semiannual=not args.no_semiannual,
        )
        res = apply_harmonic_components_grid(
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

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
