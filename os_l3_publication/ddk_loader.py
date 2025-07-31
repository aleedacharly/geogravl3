import numpy as np

def load_ddk_weights(filepath, Lmax):
    """
    Load DDK weight matrix from a binary file.

    Parameters
    ----------
    filepath : str
        Path to the binary DDK file.
    Lmax : int
        Maximum spherical harmonic degree.

    Returns
    -------
    W : ndarray
        Weight matrix of shape (N, N), where N = (Lmax+1)(Lmax+2)/2
    """
    # Number of SH coefficients (C and S) packed
    N = (Lmax + 1) * (Lmax + 2) // 2

    # Read the binary file
    W_flat = np.fromfile(filepath, dtype=np.float64)

    # Reshape into square matrix
    W = W_flat.reshape((N, N))

    return W
