"""Apply deseasoning independently to each grid cell of a (T, Ny, Nx) array."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .main_deseason_extrapolate import FitConfig, deseason_series_extrapolate


def apply_grid(
    times: np.ndarray,
    grid: np.ndarray,
    *,
    components: Optional[FitConfig] = None,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    mode: str = "remove",
) -> Dict[str, np.ndarray]:
    """
    Deseason each grid cell (time series at fixed ``j, i``).

    Parameters
    ----------
    times
        Array of shape (T,) with time coordinates (numeric; e.g., days since epoch).
    grid
        Data array of shape (T, Ny, Nx) to be deseasoned.
    components
        Harmonic/linear components configuration. If ``None``, a default ``FitConfig()`` is used.
    start_idx
        Optional starting index (inclusive) of the fitting window along the time axis.
    end_idx
        Optional ending index (exclusive) of the fitting window along the time axis.
    mode
        Output mode of the underlying deseasoning routine. Common values:
        ``"remove"`` (input minus seasonal fit), ``"fit"`` (seasonal fit only),
        or ``"harmonics"`` (amplitude/phase dictionary per frequency).

    Returns
    -------
    Dict[str, np.ndarray]
        A dictionary with key ``"output"`` holding an array shaped like ``grid``.
        For cells where the input is entirely non-finite, the output remains ``NaN``.
        If ``mode == "harmonics"``, the per-cell dict result cannot be embedded in a numeric grid,
        so those cells are left as ``NaN`` in the returned array.

    Raises
    ------
    ValueError
        If ``grid`` does not have shape ``(T, Ny, Nx)``.
    """
    t = np.asarray(times, dtype=float)
    data = np.asarray(grid, dtype=float)
    if data.ndim != 3:
        raise ValueError("grid must be (T, Ny, Nx)")

    T, Ny, Nx = data.shape
    cfg = components or FitConfig()

    out = np.full((T, Ny, Nx), np.nan, dtype=float)

    for j in range(Ny):
        for i in range(Nx):
            ts = data[:, j, i]
            if not np.isfinite(ts).any():
                continue

            res = deseason_series_extrapolate(
                t,
                ts,
                components=cfg,
                start_idx=start_idx,
                end_idx=end_idx,
                mode=mode,
            )

            # For 'harmonics' mode, the underlying function may return a dict per cell;
            # we cannot store those into a numeric array. Leave NaNs in that case.
            if not isinstance(res["output_full"], dict):
                out[:, j, i] = res["output_full"]

    return {"output": out}
