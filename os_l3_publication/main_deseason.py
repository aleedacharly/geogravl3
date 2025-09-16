"""Utilities to remove seasonal components from a 1D time series."""
from __future__ import annotations

import numpy as _np
from .timeseries_fit import FitConfig as _FitConfig, remove_components as _remove


def deseason_series(
    times: _np.ndarray,
    data: _np.ndarray,
    *,
    components: _FitConfig | None = None,
    start_idx: int | None = None,
    end_idx: int | None = None,
    mode: str = "remove",
    weights: _np.ndarray | None = None,
) -> dict:
    """
    Remove (or return) fitted seasonal components from a time series.

    Parameters
    ----------
    times : np.ndarray
        1D array of time stamps (same length as data).
    data : np.ndarray
        1D array of observations.
    components : FitConfig | None
        Which components to fit (trend/annual/semi-annual, etc.). Defaults to FitConfig().
    start_idx, end_idx : int | None
        Slice of the series to use for fitting; everything outside is filled with NaN.
    mode : {"remove","fit","harmonics"}
        - "remove": residuals in output_full
        - "fit":    fitted signal in output_full
        - "harmonics": pass-through from remove_components (amplitude/phase)
    weights : np.ndarray | None
        Optional weights aligned with the fitting window.

    Returns
    -------
    dict
        Keys: "y_fit", "y_fit_full", "y_resid_full", "output_full", "fit_window", plus items from the underlying fit.
    """
    times = _np.asarray(times)
    y = _np.asarray(data)

    if start_idx is None:
        start_idx = 0
    if end_idx is None:
        end_idx = y.size

    cfg = components if components is not None else _FitConfig()
    sub = _remove(times[start_idx:end_idx], y[start_idx:end_idx], cfg=cfg, weights=weights, mode=mode)

    y_fit_full = _np.full_like(y, _np.nan, dtype=float)
    y_resid_full = _np.full_like(y, _np.nan, dtype=float)

    output_full = sub["output"] if mode == "harmonics" else _np.full_like(y, _np.nan, dtype=float)

    y_fit_full[start_idx:end_idx] = sub["y_fit"]
    y_resid_full[start_idx:end_idx] = y[start_idx:end_idx] - sub["y_fit"]

    if mode == "remove":
        output_full[start_idx:end_idx] = y[start_idx:end_idx] - sub["y_fit"]
    elif mode == "fit":
        output_full[start_idx:end_idx] = sub["y_fit"]

    sub.update(
        {
            "y_fit_full": y_fit_full,
            "y_resid_full": y_resid_full,
            "output_full": output_full,
            "fit_window": (start_idx, end_idx),
        }
    )
    return sub
