# tests/test_main_deseason_extrapolate.py
import numpy as np

from os_l3_publication.main_deseason_extrapolate import (
    FitConfig,
    deseason_series_extrapolate,
)


class TestMainDeseasonExtrapolate:
    """Unit tests for main_deseason_extrapolate.py."""
    
    @classmethod
    def setup_class(cls) -> None:
        """Generate a synthetic time series once for all tests."""
        rng = np.random.default_rng(0)
        t = np.arange(120, dtype=float)
        # mean + trend + annual + semiannual + noise
        y_true = (
            2.0
            + 0.01 * t
            + 0.5 * np.cos(2 * np.pi * t / 365.2422)
            + 0.3 * np.sin(2 * np.pi * t / 365.2422)
            + 0.2 * np.cos(2 * np.pi * t / (365.2422 / 2.0))
            + 0.1 * np.sin(2 * np.pi * t / (365.2422 / 2.0))
        )
        y = y_true + 0.1 * rng.normal(size=t.size)

        cls.t = t
        cls.y = y

    def test_extrapolated_fit_is_full(self) -> None:
        """Check that the extrapolated fit returns finite values."""
        res = deseason_series_extrapolate(
            self.t,
            self.y,
            components=FitConfig(),
            start_idx=10,
            end_idx=80,
            mode="fit",
        )
        assert np.all(np.isfinite(res["y_fit_full"]))

    def test_remove_mode_shape(self) -> None:
        """Check that remove mode preserves shape of the input."""
        res = deseason_series_extrapolate(
            self.t,
            self.y,
            components=FitConfig(),
            mode="remove",
        )
        assert res["output_full"].shape == self.y.shape

    def test_harmonics_mode(self) -> None:
        """Check that harmonics mode returns coefficient dict."""
        res = deseason_series_extrapolate(
            self.t,
            self.y,
            components=FitConfig(),
            mode="harmonics",
        )
        assert isinstance(res["output_full"], dict)
        assert "beta" in res["output_full"]
