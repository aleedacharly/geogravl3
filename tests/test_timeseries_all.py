# tests/test_timeseries_all.py
# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from os_l3_publication import timeseries_all as ts
from os_l3_publication.grid_objects import Grid3DObject


class TestTimeseriesAll:
    """End-to-end tests for os_l3_publication.timeseries_all."""

    @classmethod
    def setup_class(cls) -> None:
        assert ts is not None
        cls.ts = ts

    @staticmethod
    def _make_signal(
        t: np.ndarray,
        *,
        mean: float = 1.5,
        slope: float = 0.01,
        annual_AB: tuple[float, float] = (2.0, -1.0),  # A*cos + B*sin
        semi_AB: tuple[float, float] = (0.5, 0.25),
        noise_std: float = 0.0,
        seed: int = 0,
    ) -> np.ndarray:
        """Synthesize a deterministic+noise series compatible with the model."""
        rng = np.random.default_rng(seed)
        w1 = ts.twopi / ts.year_days
        w2 = ts.twopi / (ts.year_days / 2.0)

        A1, B1 = annual_AB
        A2, B2 = semi_AB

        t0 = float(np.nanmean(t))
        y_det = (
            mean
            + slope * (t - t0)
            + A1 * np.cos(w1 * t)
            + B1 * np.sin(w1 * t)
            + A2 * np.cos(w2 * t)
            + B2 * np.sin(w2 * t)
        )
        if noise_std > 0:
            y_det = y_det + rng.normal(0.0, noise_std, size=t.shape)
        return y_det

    def test_fit_harmonics_recovers_coeffs_without_noise(self) -> None:
        n = 720  # ~2 years
        t = np.arange(n, dtype=float)  # days
        y = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(3.0, -4.0),
            semi_AB=(0.0, 0.0),
            mean=0.0,
            slope=0.0,
        )

        cfg = ts.FitConfig(
            include_mean=True,
            trend=False,
            annual=True,
            semiannual=False,
        )
        res = ts.fit_harmonics(t, y, cfg=cfg)

        # Fitted signal should match exactly (within tight tolerance)
        assert np.nanmax(np.abs(res["y_fit"] - y)) < 1e-8
        # Residuals should be ~0
        assert np.nanmax(np.abs(res["y_resid"])) < 1e-8

        # Check amplitude/phase mapping matches our A*cos + B*sin
        # Here A=3, B=-4 => amplitude = 5, phase = atan2(-B, A) = atan2(4, 3)
        amp = res["amplitude"].get("annual")
        ph = res["phase"].get("annual")
        assert amp is not None and abs(amp - 5.0) < 1e-8
        assert ph is not None and abs(ph - math.atan2(4.0, 3.0)) < 1e-8

    @pytest.mark.parametrize("mode", ["remove", "fit"])
    def test_remove_harmonic_components_windowed_modes(self, mode: str) -> None:
        n = 365
        t = np.arange(n, dtype=float)
        y = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(1.0, 0.0),
            semi_AB=(0.0, 0.0),
            mean=2.0,
            slope=0.1,
        )

        cfg = ts.FitConfig(
            include_mean=True,
            trend=True,
            annual=True,
            semiannual=False,
        )
        res = ts.remove_harmonic_components_windowed(t, y, cfg=cfg, mode=mode)

        if mode == "fit":
            assert np.allclose(res["output"], y, atol=1e-10, equal_nan=True)
        else:
            # 'remove' on a perfectly modeled signal -> residual ~ 0
            assert np.nanmax(np.abs(res["output"])) < 1e-8

        # Identity: y == y_fit + y_resid (on finite indices)
        finite = np.isfinite(t) & np.isfinite(y)
        assert np.allclose(
            res["y_fit"][finite] + res["y_resid"][finite],
            y[finite],
            atol=1e-10,
        )

    def test_windowed_vs_extrapolate_behaviors(self) -> None:
        n = 600
        t = np.arange(n, dtype=float)
        y = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(1.2, -0.7),
            semi_AB=(0.3, 0.1),
            mean=0.5,
            slope=0.02,
        )

        cfg = ts.FitConfig(
            include_mean=True,
            trend=True,
            annual=True,
            semiannual=True,
        )
        start, end = 100, 500  # fit window [100, 500)

        # Windowed: only inside window populated
        wres = ts.deseason_series_windowed(
            t,
            y,
            components=cfg,
            start_idx=start,
            end_idx=end,
            mode="remove",
        )
        assert np.isnan(wres["output_full"][:start]).all()
        assert np.isnan(wres["output_full"][end:]).all()
        # Inside window, perfect model => residuals near 0
        assert np.nanmax(np.abs(wres["output_full"][start:end])) < 1e-8

        # Extrapolate: fit on window, apply over full series
        eres = ts.remove_harmonic_components_extrapolate(
            t,
            y,
            components=cfg,
            start_idx=start,
            end_idx=end,
            mode="remove",
        )
        # Residual should be ~0 everywhere (perfect model)
        assert np.nanmax(np.abs(eres["output_full"])) < 1e-8

        # Sanity: 'fit' mode reconstructs the original series
        eres_fit = ts.remove_harmonic_components_extrapolate(
            t, y, components=cfg, start_idx=start, end_idx=end, mode="fit"
        )
        assert np.allclose(eres_fit["output_full"], y, atol=1e-10, equal_nan=True)

    def test_weighted_equals_unweighted_with_unit_weights(self) -> None:
        n = 365
        t = np.arange(n, dtype=float)
        y = self._make_signal(t, noise_std=0.1, seed=42)

        cfg = ts.FitConfig()
        w = np.ones_like(y)

        res_unw = ts.fit_harmonics(t, y, cfg=cfg, weights=None)
        res_w = ts.fit_harmonics(t, y, cfg=cfg, weights=w)

        # Beta and y_fit should be identical with unit weights
        assert np.allclose(res_unw["beta"], res_w["beta"], atol=1e-12)
        assert np.allclose(
            res_unw["y_fit"], res_w["y_fit"], atol=1e-12, equal_nan=True
        )

    def test_apply_harmonic_components_grid_basic_and_harmonics_behavior(self) -> None:
        T, Ny, Nx = 180, 2, 2
        t = np.arange(T, dtype=float)

        base = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(1.0, -0.5),
            semi_AB=(0.2, 0.1),
            mean=0.0,
            slope=0.0,
        )
        base2 = np.stack([base, base], axis=1)  # (T, 2)
        grid = np.stack([base2, base2], axis=2)  # (T, 2, 2)

        # Introduce a fully-NaN cell
        grid[:, 1, 1] = np.nan

        cfg = ts.FitConfig(
            include_mean=True,
            trend=False,
            annual=True,
            semiannual=True,
        )

        # Build Grid3DObject coords
        dates = (np.datetime64("2000-01-01", "D") + np.arange(T).astype("timedelta64[D]")).astype(
            "datetime64[D]"
        )
        lon = np.arange(Nx, dtype=float)
        lat = np.arange(Ny, dtype=float)
        g3d = Grid3DObject(grid=grid, dates=dates, lon=lon, lat=lat)

        # 'remove' on perfect model -> zeros (except the NaN cell)
        out_remove = ts.apply_harmonic_components_grid(
            g3d, components=cfg, mode="remove"
        )["output"].grid
        assert out_remove.shape == grid.shape
        assert np.nanmax(np.abs(out_remove[:, 0, 0])) < 1e-8
        assert np.isnan(out_remove[:, 1, 1]).all()

        # 'fit' reproduces the data (except NaN cell)
        out_fit = ts.apply_harmonic_components_grid(
            g3d, components=cfg, mode="fit"
        )["output"].grid
        assert np.allclose(
            out_fit[:, 0, 0],
            grid[:, 0, 0],
            atol=1e-10,
            equal_nan=True,
        )

        # 'harmonics' returns NaNs (cannot embed per-cell dicts in numeric array)
        out_harm = ts.apply_harmonic_components_grid(
            g3d, components=cfg, mode="harmonics"
        )["output"].grid
        assert np.isnan(out_harm).all()

    # -----------------------------
    # Spherical-harmonic wrapper
    # -----------------------------

    @dataclass
    class _FakeSHObject:
        """Minimal SH object for testing the API (duck-typed)."""
        C: np.ndarray
        S: np.ndarray
        date: np.datetime64  # or datetime.date in real class

    def test_apply_harmonic_components_sh_triangular_shapes_and_zero_residual(self) -> None:
        # Build a list of SHObjects (one per time) and call the object-based API.
        T, L = 360, 3
        t = np.arange(T, dtype=float)

        # Perfect-model signal over time
        sig = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(0.8, -0.2),
            semi_AB=(0.3, 0.0),
            mean=0.1,
            slope=0.0,
        )

        Lp1 = L + 1
        dates = (np.datetime64("2000-01-01", "D") + np.arange(T).astype("timedelta64[D]")).astype(
            "datetime64[D]"
        )

        # Construct per-time SH objects
        sh_list: list[TestTimeseriesAll._FakeSHObject] = []
        for k in range(T):
            Ck = np.full((Lp1, Lp1), np.nan, float)
            Sk = np.full((Lp1, Lp1), np.nan, float)
            # Fill only triangular (m <= l) with the same perfect-model signal value at time k
            for ell in range(Lp1):
                for m in range(ell + 1):
                    Ck[ell, m] = sig[k]
                    Sk[ell, m] = sig[k]
            sh_list.append(self._FakeSHObject(C=Ck, S=Sk, date=dates[k]))

        cfg = ts.FitConfig(
            include_mean=True,
            trend=False,
            annual=True,
            semiannual=True,
        )

        # Call the new object-based function: same name, but takes a list of SHObjects.
        res = ts.apply_harmonic_components_sh(
            sh_list, components=cfg, mode="remove", triangular=True
        )
        out_list = res["output"]

        # Stack back for assertions
        C_out = np.stack([obj.C for obj in out_list], axis=0)  # (T, L+1, L+1)
        S_out = np.stack([obj.S for obj in out_list], axis=0)

        assert C_out.shape == (T, L + 1, L + 1)
        assert S_out.shape == (T, L + 1, L + 1)

        # For triangular indices, residual should be ~0
        for ell in range(L + 1):
            for m in range(ell + 1):
                assert np.nanmax(np.abs(C_out[:, ell, m])) < 1e-8
                assert np.nanmax(np.abs(S_out[:, ell, m])) < 1e-8

        # For m > l, outputs should remain NaN when triangular=True
        for ell in range(L + 1):
            for m in range(ell + 1, L + 1):
                assert np.isnan(C_out[:, ell, m]).all()
                assert np.isnan(S_out[:, ell, m]).all()

    def test_invalid_grid_shape_raises(self) -> None:
        # With Grid3DObject-only API, constructor validates shape.
        T = 10
        bad_grid = np.zeros((T, 3), dtype=float)  # not (T, Ny, Nx)
        dates = (np.datetime64("2000-01-01", "D") + np.arange(T).astype("timedelta64[D]")).astype(
            "datetime64[D]"
        )
        # lon/lat are arbitrary here; the ndim check should fail first.
        lon = np.arange(3, dtype=float)
        lat = np.arange(1, dtype=float)
        with pytest.raises(ValueError):
            _ = Grid3DObject(grid=bad_grid, dates=dates, lon=lon, lat=lat)

    def test_invalid_window_bounds_raise(self) -> None:
        t = np.arange(100.0, dtype=float)
        y = self._make_signal(t, noise_std=0.0)
        with pytest.raises(ValueError):
            ts.deseason_series_windowed(t, y, start_idx=80, end_idx=50)
        with pytest.raises(ValueError):
            ts.remove_harmonic_components_extrapolate(t, y, start_idx=-1, end_idx=10)
