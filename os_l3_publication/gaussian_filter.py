# filters/gaussian.py
import numpy as np

PPPI = np.pi
PPAIERS = 6371000.0  # Earth radius in meters

def filt_gaussian(Lmax, R):
    """
    Compute Gaussian smoothing weights.

    Parameters
    ----------
    Lmax : int
        Maximum spherical harmonic degree.
    R : float
        Gaussian radius (km).

    Returns
    -------
    gW : np.ndarray
        Gaussian weights for degrees 0..Lmax.
    """
    gW = np.zeros(Lmax + 1)
    if R == 0:
        gW[:] = 1.0 / (2.0 * PPPI)
        return gW

    gb = 0.693147181 / (1 - np.cos(R * 1000.0 / PPAIERS))  # ln(2)
    gW[0] = 1.0 / (2.0 * PPPI)
    gW[1] = (1.0 / (2.0 * PPPI)) * (((1 + np.exp(-2 * gb)) / (1 - np.exp(-2 * gb))) - 1.0 / gb)

    for n in range(1, Lmax):
        gW[n + 1] = gW[n - 1] - ((2 * n + 1) / gb) * gW[n]
        if gW[n + 1] < 0:
            gW[n + 1] = 0.0
            break

    return gW
