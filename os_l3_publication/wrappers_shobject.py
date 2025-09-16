
"""Deseason spherical-harmonic coefficient time series."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .main_deseason_extrapolate import FitConfig, deseason_series_extrapolate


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
    """
    Apply deseasoning to all (l, m) coefficient series.

    Parameters
    ----------
    times : ndarray
        Array of shape (T,).
    C : ndarray
        Coefficient array of shape (T, L+1, L+1).
    S : ndarray
        Coefficient array of shape (T, L+1, L+1).
    components : FitConfig, optional
        Configuration for trend/seasonal components.
    start_idx, end_idx : int, optional
        Index range used to fit the model; series are extrapolated outside.
    mode : str
        One of {'remove', 'fit', 'harmonics'}.
    triangular : bool
        If True, only m <= l are processed; otherwise full (L+1)×(L+1).

    Returns
    -------
    dict
        Dictionary with keys 'C_out', 'S_out', each shaped like inputs.
    """
    t = np.asarray(times, dtype=float)
    C = np.asarray(C, dtype=float)
    S = np.asarray(S, dtype=float)

    if C.shape != S.shape or C.ndim != 3:
        raise ValueError("C and S must be (T, L+1, L+1) and have equal shapes.")

    T, Lp1 = C.shape[:2]  # <-- fix F841 by avoiding an unused third variable
    cfg = components or FitConfig()

    C_out = np.full((T, Lp1, Lp1), np.nan, dtype=float)
    S_out = np.full((T, Lp1, Lp1), np.nan, dtype=float)

    for ell in range(Lp1):  # renamed from 'l' to avoid E741
        mmax = ell if triangular else Lp1 - 1
        for m in range(mmax + 1):
            resC = deseason_series_extrapolate(
                t, C[:, ell, m], components=cfg, start_idx=start_idx, end_idx=end_idx, mode=mode
            )
            resS = deseason_series_extrapolate(
                t, S[:, ell, m], components=cfg, start_idx=start_idx, end_idx=end_idx, mode=mode
            )

            outC = resC.get("output_full")
            outS = resS.get("output_full")

            if isinstance(outC, np.ndarray):
                C_out[:, ell, m] = outC
            if isinstance(outS, np.ndarray):
                S_out[:, ell, m] = outS

    return {"C_out": C_out, "S_out": S_out}
