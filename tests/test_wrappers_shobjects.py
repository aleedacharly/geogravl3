"""Unit tests for os_l3_publication.wrappers_shobject."""

import numpy as np

from os_l3_publication.wrappers_shobject import apply_sh
from os_l3_publication.main_deseason_extrapolate import FitConfig


class TestWrappersSHObject:
    """Tests for wrappers_shobject.apply_sh."""

    @classmethod
    def setup_class(cls):
        """Create reusable fixtures for this test class."""
        cls.T_small = 10
        cls.T = 25
        cls.L = 3
        cls.t = np.arange(cls.T, dtype=float)
        cls.w1 = 2 * np.pi / 365.2422

        C = np.zeros((cls.T, cls.L + 1, cls.L + 1))
        S = np.zeros((cls.T, cls.L + 1, cls.L + 1))
        for l in range(cls.L + 1):
            for m in range(l + 1):
                C[:, l, m] = 0.01 * l + 0.001 * m * cls.t + 1.5 * np.cos(cls.w1 * cls.t)
                S[:, l, m] = -0.5 * np.sin(cls.w1 * cls.t)
        cls.C = C
        cls.S = S

    def test_sh_wrapper_shapes(self):
        """Outputs preserve shapes for typical inputs."""
        res = apply_sh(self.t, self.C, self.S, components=FitConfig(), mode="remove")
        assert res["C_out"].shape == self.C.shape
        assert res["S_out"].shape == self.S.shape

    def test_sh_wrapper_triangular(self):
        """Triangular=True runs and preserves shapes."""
        rng = np.random.default_rng(42)
        T, L = self.T_small, 2
        t = np.arange(T, dtype=float)
        C = rng.random((T, L + 1, L + 1))
        S = rng.random((T, L + 1, L + 1))

        res = apply_sh(t, C, S, components=FitConfig(), mode="fit", triangular=True)
        assert res["C_out"].shape == C.shape
        assert res["S_out"].shape == S.shape

    def test_invalid_shapes_raise(self):
        """Raise ValueError on mismatched C/S shapes."""
        t = np.arange(5, dtype=float)
        C = np.zeros((5, 3, 3))
        S = np.zeros((5, 4, 4))
        try:
            apply_sh(t, C, S)
        except ValueError as exc:
            assert "must be (T, L+1, L+1)" in str(exc)
        else:
            raise AssertionError("ValueError not raised")
