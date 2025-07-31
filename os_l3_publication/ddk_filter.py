# filters/ddk.py
import numpy as np
from .ddk_loader import load_ddk_weights

def filt_ddk(KFFin, lmax, wfile, wmax):
    """
    Apply DDK filtering to spherical harmonic coefficients.

    Parameters
    ----------
    KFFin : np.ndarray
        Input coefficients, shape (lmax+1, lmax+1, 2).
    lmax : int
        Maximum spherical harmonic degree.
    wfile : str
        Path to binary DDK weight file.
    wmax : int
        Filtering degree.

    Returns
    -------
    KFFout : np.ndarray
        Filtered coefficients.
    """
    Dmax = min(lmax, wmax)

    # Load weights
    W = load_ddk_weights(wfile, Dmax)

    # Flatten input (packed triangular form)
    coeffs = []
    for i in range(Dmax + 1):
        for j in range(i + 1):
            coeffs.append(KFFin[i, j, :])
    coeffs = np.array(coeffs)

    # Apply convolution (matrix multiplication)
    filtered = W @ coeffs

    # Reshape back
    KFFout = np.zeros_like(KFFin)
    nrec = 0
    for i in range(Dmax + 1):
        for j in range(i + 1):
            KFFout[i, j, :] = filtered[nrec]
            nrec += 1

    return KFFout
