# tests/test_ddk_filter.py
import sys
from pathlib import Path
import numpy as np
import pytest

def test__smoke_collects():
    assert True

# Ensure parent of os_l3_publication is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import os_l3_publication.ddk_filter as ddk_mod
except ModuleNotFoundError:
    import ddk_filter as ddk_mod

filt_ddk = ddk_mod.filt_ddk


class TestFiltDDK:
    @staticmethod
    def _triangular_count(n):
        return (n + 1) * (n + 2) // 2

    @staticmethod
    def _make_input_coeffs(lmax):
        K = np.zeros((lmax + 1, lmax + 1, 2), dtype=np.float64)
        for i in range(lmax + 1):
            for j in range(i + 1):
                val = 100 * i + j
                K[i, j, 0] = val
                K[i, j, 1] = -val
        return K

    def test_identity_weights(self, monkeypatch):
        """DDK filter with W=I returns same values within Dmax, zeros beyond."""
        lmax, wmax = 3, 2
        Dmax = min(lmax, wmax)
        ntri = self._triangular_count(Dmax)

        KFFin = self._make_input_coeffs(lmax)
        W = np.eye(ntri, dtype=np.float64)
        captured = {}

        def mock_loader(wfile_arg, Dmax_arg):
            captured["args"] = (wfile_arg, Dmax_arg)
            return W

        monkeypatch.setattr(ddk_mod, "load_ddk_weights", mock_loader)

        out = filt_ddk(KFFin, lmax=lmax, wfile="dummy.bin", wmax=wmax)
        assert captured["args"] == ("dummy.bin", Dmax)

        # Within Dmax
        for i in range(Dmax + 1):
            for j in range(i + 1):
                np.testing.assert_allclose(out[i, j, :], KFFin[i, j, :])

        # Beyond Dmax
        for i in range(Dmax + 1, lmax + 1):
            for j in range(i + 1):
                np.testing.assert_allclose(out[i, j, :], np.zeros(2))

    def test_scaling_weights(self, monkeypatch):
        """DDK filter with W=2I doubles values within Dmax, zeros beyond."""
        lmax, wmax = 4, 3
        Dmax = min(lmax, wmax)
        ntri = self._triangular_count(Dmax)

        KFFin = self._make_input_coeffs(lmax)
        W = 2.0 * np.eye(ntri, dtype=np.float64)

        monkeypatch.setattr(ddk_mod, "load_ddk_weights", lambda *_: W)

        out = filt_ddk(KFFin, lmax=lmax, wfile="ignored.bin", wmax=wmax)

        # Within Dmax
        for i in range(Dmax + 1):
            for j in range(i + 1):
                np.testing.assert_allclose(out[i, j, :], 2.0 * KFFin[i, j, :])

        # Beyond Dmax
        for i in range(Dmax + 1, lmax + 1):
            for j in range(i + 1):
                np.testing.assert_allclose(out[i, j, :], np.zeros(2))

    def test_collection_runs(self):
        """Sanity check: pytest collected this class."""
        assert True
