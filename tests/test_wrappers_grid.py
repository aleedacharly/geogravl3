"""Tests for wrappers_grid.apply_grid."""

from __future__ import annotations

import numpy as np
import os_l3_publication.wrappers_grid as wrappers_grid


class TestApplyGrid:
    """Tests for apply_grid()."""

    @classmethod
    def setup_class(cls):
        """Create small synthetic inputs shared by tests."""
        T, Ny, Nx = 5, 2, 3
        # Simple ramp over time, repeated over space.
        base = np.arange(T, dtype=float)
        grid = np.stack([base + k for k in range(Ny * Nx)], axis=1).reshape(T, Ny, Nx)

        # Make one column all-NaN to check skip behavior.
        grid[:, 0, 1] = np.nan

        cls.T, cls.Ny, cls.Nx = T, Ny, Nx
        cls.times = np.arange(T, dtype=float)
        cls.grid = grid

    def test_shape_and_nan_propagation(self, monkeypatch):
        """Return grid must preserve shape; all-NaN cell must remain NaN."""
        def fake_deseason(times, series, **_kwargs):
            return {"output_full": np.asarray(series, dtype=float) + 1.0}

        monkeypatch.setattr(wrappers_grid, "deseason_series_extrapolate", fake_deseason, raising=True)

        result = wrappers_grid.apply_grid(
            self.times,
            self.grid,
            components=object(),
            mode="remove",
        )
        out = result["output"]

        assert out.shape == (self.T, self.Ny, self.Nx)

        finite_mask = np.isfinite(self.grid)
        assert np.allclose(out[finite_mask], self.grid[finite_mask] + 1.0)

        assert np.all(np.isnan(out[:, 0, 1]))

    def test_harmonics_mode_leaves_nan(self, monkeypatch):
        """If backend returns dict per cell (harmonics), keep NaNs in numeric grid."""
        def fake_harmonics(times, series, **_kwargs):
            return {"output_full": {"amp": 1.0, "phase": 0.0}}

        monkeypatch.setattr(wrappers_grid, "deseason_series_extrapolate", fake_harmonics, raising=True)

        out = wrappers_grid.apply_grid(self.times, self.grid, components=object(), mode="harmonics")["output"]

        assert np.isnan(out).all()
