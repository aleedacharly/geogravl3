"""
Unit tests for the timeseries_fit module.

These tests check:
- Recovery of parameters (mean, trend, annual, semiannual harmonics)
  from synthetic time series data with noise and missing values.
- Correct behavior of remove_components in different modes.
"""

import numpy as np
from os_l3_publication.timeseries_fit import (
    FitConfig,
    fit_harmonics,
    remove_components,
    YEAR_DAYS,
)


class TestTimeseriesFit:
    """Class-based tests with class-level setup and helpers."""

    year_days = None  # will be set in setup_class

    @classmethod
    def setup_class(cls):
        """Run once for this test class."""
        cls.year_days = YEAR_DAYS  # stash for easy access

    @classmethod
    def make_synth(cls, n_days=3 * 365, seed=0):
        """Create a synthetic time series with mean, trend, annual & semiannual."""
        rng = np.random.default_rng(seed)
        t = np.arange(n_days, dtype=float)  # days

        # True params
        mean = 2.0
        trend_per_day = 1.0e-3 / cls.year_days  # ~0.001 per year
        A1, B1 = 0.8, -0.4                      # annual cos/sin coeffs
        A2, B2 = 0.2, 0.1                       # semiannual

        w1 = 2 * np.pi / cls.year_days
        w2 = 2 * np.pi / (cls.year_days / 2)

        y_true = (
            mean
            + trend_per_day * (t - t.mean())
            + A1 * np.cos(w1 * t) + B1 * np.sin(w1 * t)
            + A2 * np.cos(w2 * t) + B2 * np.sin(w2 * t)
        )
        y = y_true + 0.05 * rng.standard_normal(t.size)  # noise

        # sprinkle NaNs
        y[10:15] = np.nan
        t[200:205] = np.nan

        return t, y, dict(mean=mean, trend=trend_per_day, A1=A1, B1=B1, A2=A2, B2=B2)

    def test_fit_recovers_parameters_reasonably(self):
        t, y, truth = self.make_synth()
        cfg = FitConfig(include_mean=True, trend=True, annual=True, semiannual=True)
        res = fit_harmonics(t, y, cfg=cfg)

        beta = res["beta"]
        assert beta.size == 6  # [mean, trend, A1, B1, A2, B2]

        # loose tolerances due to noise
        assert abs(beta[0] - truth["mean"]) < 0.1
        assert abs(beta[1] - truth["trend"]) < 2e-6
        assert abs(beta[2] - truth["A1"]) < 0.15
        assert abs(beta[3] - truth["B1"]) < 0.15
        assert abs(beta[4] - truth["A2"]) < 0.15
        assert abs(beta[5] - truth["B2"]) < 0.15

        # basic shape checks and variance reduction
        y_fit = res["y_fit"]
        assert y_fit.shape == y.shape
        finite = np.isfinite(y_fit) & np.isfinite(y)
        assert np.nanstd(y[finite] - y_fit[finite]) < np.nanstd(y[finite])

    def test_remove_mode_shapes_and_nans(self):
        t, y, _ = self.make_synth()
        cfg = FitConfig()
        out = remove_components(t, y, cfg=cfg, mode="remove")

        # shape preserved
        assert out["output"].shape == y.shape
        # invalid (non-finite) inputs remain NaN in output
        invalid = ~(out["mask_valid"])
        assert np.all(np.isnan(out["output"][invalid]))
