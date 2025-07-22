import numpy as np

from constants import PPPI, PPAIERS

def filt_gaussian(Lmax: int, R: int) -> np.ndarray:
    """
    Computes Gaussian weights for spherical harmonics up to degree Lmax
    with a filter radius R (in degrees).

    Parameters:
    - Lmax: maximum degree of SH coefficients
    - R: Gaussian radius in degrees

    Returns:
    - gW: Gaussian weights array of shape (Lmax+1,)
    """
    gW = np.zeros(Lmax + 1, dtype=np.float64)

    if R == 0:
        gW[:] = 1.0 / (2.0 * PPPI)
    else:
        gb = 0.693147181 / (1 - np.cos(R * 1000.0 / PPAIERS))
        gW[0] = 1.0 / (2.0 * PPPI)
        gW[1] = gW[0] * (((1.0 + np.exp(-2.0 * gb)) / (1.0 - np.exp(-2.0 * gb))) - 1.0 / gb)

        for n in range(1, Lmax):
            gW[n + 1] = gW[n - 1] - ((2 * n + 1) / gb) * gW[n]
            if gW[n + 1] < 0:
                gW[n + 1] = 0.0
                break

    return gW
