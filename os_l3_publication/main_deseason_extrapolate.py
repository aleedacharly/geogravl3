# SPDX-License-Identifier: EUPL-1.2
"""
Subset-fit, then extrapolate deseasoning for a 1D time series.

This module is self-contained (no dependency on timeseries_fit.py). It fits mean, trend,
annual, and semiannual components on a selected window, and applies the fitted model
across the full time span.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Union

import numpy as np

_TWOPI = 2.0 * np.pi

__all__ = [
    "FitConfig",
    "deseason_series_extrapolate",
]


@dataclass
class FitConfig:
    """Configuration flags for the fitted components."""

    include_mean: bool = True
    trend: bool = True
    annual: bool = True
    semiannual: bool = True


def _design_matrix(t: np.ndarray, cfg: FitConfig) -> np.ndarray:
    """
    Build the design matrix for the chosen components.

    Parameters
    ----------
    t : ndarray
        Time in days (float).
    cfg : FitConfig
        Component selection.

    Returns
    -------
    ndarray
        Design matrix of shape (n_samples, n_params).
    """
    tt = np.asarray(t, dtype=float)
    cols = []
    if cfg.include_mean:
        cols.append(np.ones_like(tt))
    if cfg.trend:
        cols.append(tt)
    if cfg.annual:
        w1 = _TWOPI / 365.2422
        cols.extend([np.cos(w1 * tt), np.sin(w1 * tt)])
    if cfg.semiannual:
        w2 = _TWOPI / (365.2422 / 2.0)
        cols.extend([np.cos(w2 * tt), np.sin(w2 * tt)])
    if not cols:
        raise ValueError("No components selected; design matrix would be empty.")
    return np.column_stack(cols)


def _solve_lstsq(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Solve the least-squares problem X @ beta = y.

    Parameters
    ----------
    X : ndarray
        Design matrix with shape (n_samples, n_params).
    y : ndarray
        Target vector with shape (n_samples,).

    Returns
    -------
    ndarray
        Coefficient vector beta with shape (n_params,).
    """
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _fit_window(t: np.ndarray, y: np.ndarray, cfg: FitConfig) -> Dict[str, np.ndarray]:
    """
    Fit the model on the given time series window.

    This requires at least as many finite samples as parameters in the model; otherwise,
    it returns empty coefficients and a NaN-fit.

    Parameters
    ----------
    t : ndarray
        Time values in days for the window.
    y : ndarray
        Series values for the window.
    cfg : FitConfig
        Component selection.

    Returns
    -------
    dict
        Keys:
        - "beta": ndarray of coefficients (possibly empty if under-determined).
        - "y_fit": fitted values on the provided window (NaNs if under-determined).
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(t) & np.isfinite(y)
    if mask.sum() == 0:
        return {"beta": np.array([]), "y_fit": np.full_like(y, np.nan)}

    # Require at least as many points as parameters to avoid silent NaNs later.
    Xw = _design_matrix(t[mask], cfg)
    n_params = Xw.shape[1]
    if mask.sum() < n_params:
        return {"beta": np.array([]), "y_fit": np.full_like(y, np.nan)}

    beta = _solve_lstsq(Xw, y[mask])
    y_fit = _design_matrix(t, cfg) @ beta
    return {"beta": beta, "y_fit": y_fit}


def deseason_series_extrapolate(
    times: np.ndarray,
    data: np.ndarray,
    *,
    components: Optional[FitConfig] = None,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    mode: str = "remove",
) -> Dict[str, Union[np.ndarray, Dict[str, np.ndarray]]]:
    """
    Fit on a sub-window and apply the model across the full series.

    Parameters
    ----------
    times : ndarray
        Time in days with shape (T,). Values should be finite where a fit is desired.
    data : ndarray
        Input series with shape (T,).
    components : FitConfig, optional
        Components to include. Defaults to all True.
    start_idx, end_idx : int, optional
        Python slicing bounds [start_idx:end_idx] for the fitting window. Defaults to the full
        series if omitted.
    mode : {'remove', 'fit', 'harmonics'}
        Output mode:
        - 'remove': return the residual (data minus fitted signal).
        - 'fit'   : return the fitted signal.
        - 'harmonics': return a dict with the coefficient vector under key 'beta'.

    Returns
    -------
    dict
        Keys:
        - "y_fit_full": ndarray, fitted signal across the full series (NaNs if fit failed).
        - "output_full": ndarray or dict, depending on ``mode`` (see above).

    Raises
    ------
    ValueError
        If ``mode`` is not one of the supported values.
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(data, dtype=float)
    cfg = components or FitConfig()
    s = 0 if start_idx is None else int(start_idx)
    e = y.size if end_idx is None else int(end_idx)

    sub = _fit_window(t[s:e], y[s:e], cfg)
    if sub["beta"].size:
        y_fit_full = _design_matrix(t, cfg) @ sub["beta"]
    else:
        y_fit_full = np.full_like(y, np.nan)

    if mode == "remove":
        output_full: Union[np.ndarray, Dict[str, np.ndarray]] = y - y_fit_full
    elif mode == "fit":
        output_full = y_fit_full
    elif mode == "harmonics":
        output_full = {"beta": sub["beta"]}
    else:
        raise ValueError("mode must be one of: 'remove', 'fit', or 'harmonics'.")

    return {"y_fit_full": y_fit_full, "output_full": output_full}
