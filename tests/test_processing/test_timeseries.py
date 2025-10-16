# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from os_l3_publication.processing import timeseries as ts
from os_l3_publication.datamodels.grids import Grid3DObject
from os_l3_publication.datamodels.shc import SHObject
from os_l3_publication.utils.utils import datetime_to_date_float, create_test_logger


class TestTimeseries:
    """End-to-end tests for os_l3_publication.timeseries."""

    @classmethod
    def setup_class(cls) -> None:
        assert ts is not None
        cls.ts = ts
        cls.logger = create_test_logger()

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
        n = 720
        t = np.arange(n, dtype=float)
        y = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(3.0, -4.0),
            semi_AB=(0.0, 0.0),
            mean=0.0,
            slope=0.0,
        )

        cfg = ts.FitConfig(include_mean=True, trend=False, annual=True, semiannual=False)
        res = ts.fit_harmonics(t, y, cfg=cfg)

        assert np.nanmax(np.abs(res["y_fit"] - y)) < 1e-8
        assert np.nanmax(np.abs(res["y_resid"])) < 1e-8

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

        cfg = ts.FitConfig(include_mean=True, trend=True, annual=True, semiannual=False)
        res = ts.remove_harmonic_components_windowed(t, y, cfg=cfg, mode=mode)

        if mode == "fit":
            assert np.allclose(res["output"], y, atol=1e-10, equal_nan=True)
        else:
            assert np.nanmax(np.abs(res["output"])) < 1e-8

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

        cfg = ts.FitConfig(include_mean=True, trend=True, annual=True, semiannual=True)
        start, end = 100, 500

        wres = ts.deseason_series_windowed(t, y, components=cfg, start_idx=start, end_idx=end, mode="remove")
        assert np.isnan(wres["output_full"][:start]).all()
        assert np.isnan(wres["output_full"][end:]).all()
        assert np.nanmax(np.abs(wres["output_full"][start:end])) < 1e-8

        eres = ts.remove_harmonic_components_extrapolate(
            t, y, components=cfg, start_idx=start, end_idx=end, mode="remove"
        )
        assert np.nanmax(np.abs(eres["output_full"])) < 1e-8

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

        assert np.allclose(res_unw["beta"], res_w["beta"], atol=1e-12)
        assert np.allclose(res_unw["y_fit"], res_w["y_fit"], atol=1e-12, equal_nan=True)

    def test_apply_harmonic_components_grid_basic_and_harmonics_behavior(self) -> None:
        T, Ny, Nx = 180, 2, 2

        dates64 = (np.datetime64("2000-01-01", "D") + np.arange(T).astype("timedelta64[D]"))
        dates = np.array([d.astype("M8[D]").astype("O") for d in dates64])
        t_days = datetime_to_date_float(dates)

        base = self._make_signal(
            t_days,
            noise_std=0.0,
            annual_AB=(1.0, -0.5),
            semi_AB=(0.2, 0.1),
            mean=0.0,
            slope=0.0,
        )
        base2 = np.stack([base, base], axis=1)
        grid = np.stack([base2, base2], axis=2)
        grid[:, 1, 1] = np.nan

        cfg = ts.FitConfig(include_mean=True, trend=False, annual=True, semiannual=True)
        g3d = Grid3DObject(grid=grid, dates=dates, lon=np.arange(Nx), lat=np.arange(Ny))

        out_remove = ts.apply_harmonic_components_grid(logger=self.logger,
                                                       grid3d=g3d,
                                                       components=cfg,
                                                       mode="remove")["output"].grid
        assert np.nanmax(np.abs(out_remove[:, 0, 0])) < 1e-8
        assert np.isnan(out_remove[:, 1, 1]).all()

        out_fit = ts.apply_harmonic_components_grid(logger=self.logger,
                                                    grid3d=g3d,
                                                    components=cfg,
                                                    mode="fit")["output"].grid
        assert np.allclose(out_fit[:, 0, 0], grid[:, 0, 0], atol=1e-10, equal_nan=True)

        out_harm = ts.apply_harmonic_components_grid(logger=self.logger,
                                                     grid3d=g3d,
                                                     components=cfg,
                                                     mode="harmonics")["output"].grid
        assert np.isnan(out_harm).all()

    @dataclass
    class _FakeSHObject:
        cnm: np.ndarray
        snm: np.ndarray
        date: object

    def test_apply_harmonic_components_sh_triangular_shapes_and_zero_residual(self) -> None:
        T, L = 360, 3
        Lp1 = L + 1

        dates64 = (np.datetime64("2000-01-01", "D") + np.arange(T).astype("timedelta64[D]"))
        dates = np.array([d.astype("M8[D]").astype("O") for d in dates64])
        t_days = datetime_to_date_float(dates)

        sig = self._make_signal(
            t_days,
            noise_std=0.0,
            annual_AB=(0.8, -0.2),
            semi_AB=(0.3, 0.0),
            mean=0.1,
            slope=0.0,
        )

        sh_list: list[TestTimeseries._FakeSHObject] = []
        for k in range(T):
            Ck = np.full((Lp1, Lp1), np.nan, float)
            Sk = np.full((Lp1, Lp1), np.nan, float)
            for ell in range(Lp1):
                for m in range(ell + 1):
                    Ck[ell, m] = sig[k]
                    Sk[ell, m] = sig[k]
            sh_list.append(self._FakeSHObject(cnm=Ck, snm=Sk, date=dates[k]))

        cfg = ts.FitConfig(include_mean=True, trend=False, annual=True, semiannual=True)
        res = ts.apply_harmonic_components_sh(sh_list, components=cfg, mode="remove", triangular=True)
        out_list = res["output"]

        C_out = np.stack([obj.cnm for obj in out_list], axis=0)
        S_out = np.stack([obj.snm for obj in out_list], axis=0)

        for ell in range(L + 1):
            for m in range(ell + 1):
                assert np.nanmax(np.abs(C_out[:, ell, m])) < 1e-8
                assert np.nanmax(np.abs(S_out[:, ell, m])) < 1e-8

        for ell in range(L + 1):
            for m in range(ell + 1, L + 1):
                assert np.isnan(C_out[:, ell, m]).all()
                assert np.isnan(S_out[:, ell, m]).all()

    # -----------------
    # Tests for remove_mean
    # -----------------

    def test_remove_mean_global(self) -> None:
        t = np.arange(12, dtype=float)
        y = np.arange(12, dtype=float) + 10.0
        res = ts.remove_mean(t, y)
        assert abs(np.nanmean(res["data_demeaned"])) < 1e-12

    def test_remove_mean_windowed(self) -> None:
        t = np.arange(12, dtype=float)
        y = np.arange(12, dtype=float)
        res = ts.remove_mean(t, y, start_idx=0, end_idx=6)
        assert np.allclose(res["data_demeaned"], y - 2.5)

    def test_remove_mean_one_month(self) -> None:
        import datetime as dt
        dates = np.array([dt.date(2020, 5, d + 1) for d in range(31)])
        t = datetime_to_date_float(dates)
        y = np.ones(31) * 5.0
        res = ts.remove_mean(t, y, start_idx=0, end_idx=31)
        assert np.allclose(res["data_demeaned"], 0.0)


class TestRemoveMean:
    def test_remove_mean_basic(self):
        t = np.arange(10.0)
        y = np.arange(10.0) + 5.0
        res = ts.remove_mean(t, y)
        assert np.isclose(res["mean_value"], np.mean(y))
        assert np.allclose(res["data_demeaned"], y - np.mean(y))

    def test_remove_mean_invalid_window(self):
        t = np.arange(5.0)
        y = np.ones(5)
        with pytest.raises(ValueError):
            ts.remove_mean(t, y, start_idx=4, end_idx=2)


class TestRemoveMeanGrid:
    def test_remove_mean_grid_constant_offset(self):
        T, Ny, Nx = 5, 2, 2
        times = np.arange(T, dtype=float)
        dates = np.array([np.datetime64("2000-01-01") + np.timedelta64(int(t), "D") for t in times])
        data = np.ones((T, Ny, Nx)) * 7.0
        grid = Grid3DObject(grid=data, dates=dates, lon=np.arange(Nx), lat=np.arange(Ny))

        res = ts.remove_mean_grid(times, grid)
        mean_vals = res["mean_values"]
        demeaned = res["grid_demeaned"].grid

        assert mean_vals.shape == (Ny, Nx)
        assert np.allclose(mean_vals, 7.0)
        assert np.allclose(demeaned, 0.0)

    def test_remove_mean_grid_varying_values(self):
        T, Ny, Nx = 5, 1, 1
        times = np.arange(T, dtype=float)
        dates = np.array([np.datetime64("2000-01-01") + np.timedelta64(int(t), "D") for t in times])
        data = np.arange(T).reshape(T, Ny, Nx)
        grid = Grid3DObject(grid=data, dates=dates, lon=np.array([0.0]), lat=np.array([0.0]))

        res = ts.remove_mean_grid(times, grid)
        assert np.isclose(res["mean_values"][0, 0], np.mean(np.arange(T)))


class TestRemoveMeanSH:
    def test_remove_mean_sh_constant(self):
        T, lmax = 4, 2
        times = np.arange(T, dtype=float)
        dates = np.array([np.datetime64("2000-01-01") + np.timedelta64(int(t), "D") for t in times])
        C = np.ones((T, lmax + 1, lmax + 1)) * 3.0
        S = np.ones((T, lmax + 1, lmax + 1)) * 3.0
        sh_list = [SHObject(date=dates[k], cnm=C[k], snm=S[k]) for k in range(T)]

        res = ts.remove_mean_sh(times, sh_list)

        mean_vals = res["mean_values"]
        sh_demeaned = res["sh_demeaned"]

        assert mean_vals.shape == (lmax + 1, lmax + 1, 2)
        assert np.allclose(mean_vals, 3.0)
        for obj in sh_demeaned:
            assert np.allclose(obj.cnm, 0.0)
            assert np.allclose(obj.snm, 0.0)

    def test_remove_mean_sh_linear_trend(self):
        T, lmax = 5, 1
        times = np.arange(T, dtype=float)
        dates = np.array([np.datetime64("2000-01-01") + np.timedelta64(int(t), "D") for t in times])
        C = np.zeros((T, lmax + 1, lmax + 1))
        S = np.zeros((T, lmax + 1, lmax + 1))
        for k in range(T):
            C[k, 0, 0] = k + 10.0
        sh_list = [SHObject(date=dates[k], cnm=C[k], snm=S[k]) for k in range(T)]

        res = ts.remove_mean_sh(times, sh_list)
        mean_vals = res["mean_values"]
        sh_demeaned = res["sh_demeaned"]

        assert np.isclose(mean_vals[0, 0, 0], np.mean(np.arange(T) + 10.0))
        for k, obj in enumerate(sh_demeaned):
            expected = (k + 10.0) - mean_vals[0, 0, 0]
            assert np.allclose(obj.cnm[0, 0], expected)

    def test_fit_harmonics_with_quadratic(self):
        n = 500
        t = np.arange(n, dtype=float)
        t0 = float(np.mean(t))
        y = 2.0 + 0.01 * (t - t0) + 0.001 * 0.5 * (t - t0) ** 2  # mean + trend + quadratic
        cfg = ts.FitConfig(include_mean=True, trend=True, quadratic=True, annual=False, semiannual=False)
        res = ts.fit_harmonics(t, y, cfg=cfg)
        coeffs = res["coefficients"]
        assert abs(coeffs["mean"] - 2.0) < 1e-8
        assert abs(coeffs["trend"] - 0.01) < 1e-8
        assert abs(coeffs["quadratic"] - 0.001) < 1e-8
        assert np.nanmax(np.abs(res["y_resid"])) < 1e-8

    def test_fit_harmonics_161day(self):
        n = 322   # two cycles
        t = np.arange(n, dtype=float)
        y = 2.0 * np.cos(2*np.pi*t/161.0) + 3.0 * np.sin(2*np.pi*t/161.0)
        cfg = ts.FitConfig(include_mean=False, trend=False, annual=False, semiannual=False, period161_cos=True,
                           period161_sin=True)
        res = ts.fit_harmonics(t, y, cfg=cfg)

        assert abs(res["coefficients"]["period161_cos"] - 2.0) < 1e-8
        assert abs(res["coefficients"]["period161_sin"] - 3.0) < 1e-8
        assert np.nanmax(np.abs(res["y_resid"])) < 1e-8

    def test_gaussian_filter_series_constant(self):
        t = np.arange(100, dtype=float)
        y = np.ones_like(t) * 5.0
        y_filt = ts.gaussian_filter_series(t, y, sigma=10.0, cutdist=30.0)
        assert np.allclose(y_filt, 5.0)

    def test_gaussian_filter_series_smoothing(self):
        t = np.arange(100, dtype=float)
        y = np.zeros_like(t)
        y[50] = 1.0
        y_filt = ts.gaussian_filter_series(t, y, sigma=5.0, cutdist=15.0)
        assert y_filt[50] < 1.0 and y_filt[50] > 0.0
        assert y_filt.sum() == pytest.approx(1.0)
