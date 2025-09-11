
"""
timeseries_fit
==============

Provides functions to fit and remove harmonic, trend, and seasonal
components from time series data.

Main features:
- Mean and linear trend fitting
- Annual, semiannual, and custom harmonic components
- Weighted least squares solver
- Extraction of amplitudes and phases
- Utility for removing fitted components
"""

# os_l3_publication/timeseries_fit.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict
import numpy as np

YEAR_DAYS = 365.2422
TWOPI = 2.0 * np.pi

@dataclass
class FitConfig:
    include_mean: bool = True
    trend: bool = True
    annual: bool = True
    semiannual: bool = True

def _design_matrix(t: np.ndarray, cfg: FitConfig) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    cols = []
    if cfg.include_mean:
        cols.append(np.ones_like(t))
    if cfg.trend:
        cols.append(t - np.nanmean(t))  # center time to improve conditioning
    if cfg.annual:
        w1 = TWOPI / YEAR_DAYS
        cols.append(np.cos(w1 * t))
        cols.append(np.sin(w1 * t))
    if cfg.semiannual:
        w2 = TWOPI / (YEAR_DAYS / 2.0)
        cols.append(np.cos(w2 * t))
        cols.append(np.sin(w2 * t))
    if not cols:
        raise ValueError("Design matrix would be empty.")
    return np.column_stack(cols)

def fit_harmonics(
    t: np.ndarray,
    y: np.ndarray,
    cfg: Optional[FitConfig] = None,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    if cfg is None:
        cfg = FitConfig()

    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        valid &= np.isfinite(weights)
        w = weights[valid]
    else:
        w = None

    if valid.sum() < 3:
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
        }

    Xfit = _design_matrix(t[valid], cfg)
    yfit = y[valid]

    if w is not None:
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(Xfit * sw[:, None], yfit * sw, rcond=None)
    else:
        beta, *_ = np.linalg.lstsq(Xfit, yfit, rcond=None)

    # Evaluate only on valid; keep NaN elsewhere
    y_model = np.full_like(y, np.nan, dtype=float)
    y_model[valid] = _design_matrix(t[valid], cfg) @ beta
    y_resid = y - y_model

    # amplitudes/phases (order: [mean?, trend?, A1,B1, A2,B2])
    k = 0
    amp, ph = {}, {}
    if cfg.include_mean: k += 1
    if cfg.trend: k += 1
    if cfg.annual and k + 1 < beta.size:
        A1, B1 = beta[k], beta[k + 1]
        amp["annual"] = float(np.hypot(A1, B1))
        ph["annual"] = float(np.arctan2(-B1, A1))
        k += 2
    if cfg.semiannual and k + 1 < beta.size:
        A2, B2 = beta[k], beta[k + 1]
        amp["semiannual"] = float(np.hypot(A2, B2))
        ph["semiannual"] = float(np.arctan2(-B2, A2))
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
    }

def remove_components(
    t: np.ndarray,
    y: np.ndarray,
    cfg: Optional[FitConfig] = None,
    weights: Optional[np.ndarray] = None,
    mode: str = "remove",
) -> Dict[str, np.ndarray]:
    res = fit_harmonics(t, y, cfg=cfg, weights=weights)
    if mode == "remove":
        res["output"] = y - res["y_fit"]
    elif mode == "fit":
        res["output"] = res["y_fit"]
    elif mode == "harmonics":
        res["output"] = {"beta": res["beta"], "amplitude": res["amplitude"], "phase": res["phase"]}
    else:
        raise ValueError("mode must be one of: 'remove', 'fit', 'harmonics'")
    return res
