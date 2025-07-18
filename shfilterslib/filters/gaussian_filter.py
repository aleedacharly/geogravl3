import numpy as np

def filt_gaussian(Lmax: int, R: int) -> np.ndarray:
    PPPI = np.pi  # or your constant value
    PPAIERS = 6371.0  # mean Earth radius in km if not already in constants

    gW = np.zeros(Lmax + 1)

    if R == 0:
        gW[:] = 1.0 / (2.0 * PPPI)
    else:
        gb = 0.693147181 / (1 - np.cos(R * 1000.0 / PPAIERS))  # ln(2)
        gW[0] = 1.0 / (2.0 * PPPI)
        gW[1] = (1.0 / (2.0 * PPPI)) * ((1.0 + np.exp(-2.0 * gb)) / (1.0 - np.exp(-2.0 * gb)) - 1.0 / gb)

        for n in range(1, Lmax - 1):
            gW[n + 1] = gW[n - 1] - ((2 * n + 1) / gb) * gW[n]
            if gW[n + 1] < 0:
                gW[n + 1] = 0.0
                break

    return gW
