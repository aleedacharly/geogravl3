# tests/test_main_deseaon.py
"""Tests for main_deseason.deseason_series."""
import numpy as _np

from os_l3_publication.main_deseason import deseason_series
from os_l3_publication.timeseries_fit import FitConfig


class TestMainDeseason:
    """Group deseason tests."""

    @classmethod
    def setup_class(cls):
        rng = _np.random.default_rng(42)
        n = 100
        cls.t = _np.arange(n, dtype=float)
        cls.y = (
            2.0
            + 0.1 * cls.t
            + 0.5 * _np.sin(2 * _np.pi * cls.t / 365.25)
            + 0.2 * _np.sin(4 * _np.pi * cls.t / 365.25)
            + rng.normal(0.0, 0.05, size=n)
        )

    def test_subset_nan_outside(self):
        """Fit on [10:80] -> y_fit_full is NaN outside."""
        res = deseason_series(self.t, self.y, components=FitConfig(), start_idx=10, end_idx=80, mode="fit")
        assert _np.all(_np.isnan(res["y_fit_full"][:10]))
        assert _np.all(_np.isnan(res["y_fit_full"][80:]))
