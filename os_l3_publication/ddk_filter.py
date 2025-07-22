import numpy as np

from constants import PPPI

def filt_ddk(KFFIN: np.ndarray, IDEGMAX: int, filt_weights: np.ndarray) -> np.ndarray:
    """
    Applies DDK filter to the Stokes coefficients.

    Parameters:
    - KFFIN: input SH coefficients [l, m, 2]
    - IDEGMAX: maximum degree
    - filt_weights: filter weight matrix of shape [Lmax+1, Lmax+1]

    Returns:
    - KFFOUT: filtered SH coefficients [l, m, 2]
    """
    KFFOUT = np.zeros_like(KFFIN)
    for l in range(IDEGMAX + 1):
        for m in range(IDEGMAX + 1):
            for i in range(2):
                KFFOUT[l, m, i] = np.sum([filt_weights[l, lp] * KFFIN[lp, m, i]
                                          for lp in range(IDEGMAX + 1)])
    return KFFOUT
