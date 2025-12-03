# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `timeseries` module in `geogravL3` package."""

from __future__ import annotations

import math
from dataclasses import dataclass
import pytest
import datetime as dt

import numpy as np

from geogravl3.processing import timeseries as ts
from geogravl3.datamodels.grids import Grid3DObject
from geogravl3.datamodels.shc import SHObject
from geogravl3.processing.timeseries import fit_161d_with_phaseoffset, fit_161d_with_phaseoffset_sh
from geogravl3.utils.utils import create_test_logger, get_constant
from geogravl3.utils.date_utils import datetime_to_date_float


class TestTimeseries:
    """End-to-end tests for geogravl3.timeseries."""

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
        w1 = ts.twopi
        w2 = ts.twopi * 2.0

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

    def test_design_matrix_empty_raises(self) -> None:
        """_Design_matrix should fail if no components are selected."""
        t = np.arange(5, dtype=float)

        cfg = ts.FitConfig(
            include_mean=False,
            trend=False,
            annual=False,
            semiannual=False,
            quadratic=False,
            period161_cos=False,
            period161_sin=False,
        )

        with pytest.raises(ValueError):
            ts._design_matrix(self.logger, t, cfg)

    def test_fit_harmonics_recovers_coeffs_without_noise(self) -> None:
        t = np.arange(2002, 2010, 1 / 12, dtype=float)
        y = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(3.0, -4.0),
            semi_AB=(0.0, 0.0),
            mean=0.0,
            slope=0.0,
        )

        cfg = ts.FitConfig(include_mean=True, trend=False, annual=True, semiannual=False)
        res = ts.fit_harmonics(logger=self.logger, t=t, y=y, cfg=cfg)

        assert np.nanmax(np.abs(res["y_fit"] - y)) < 1e-8
        assert np.nanmax(np.abs(res["y_resid"])) < 1e-8

        amp = res["amplitude"].get("annual")
        ph = res["phase"].get("annual")
        assert amp is not None and abs(amp - 5.0) < 1e-8
        assert ph is not None and abs(ph - math.atan2(4.0, 3.0)) < 1e-8

    @pytest.mark.parametrize("mode", ["remove", "fit"])
    def test_remove_harmonic_components_windowed_modes(self, mode: str) -> None:
        t = np.arange(2002, 2010, 1 / 12, dtype=float)
        y = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(1.0, 0.0),
            semi_AB=(0.0, 0.0),
            mean=2.0,
            slope=0.1,
        )

        cfg = ts.FitConfig(include_mean=True, trend=True, annual=True, semiannual=False)
        res = ts.remove_harmonic_components_windowed(logger=self.logger, t=t, y=y, cfg=cfg, mode=mode)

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

    def test_remove_harmonic_components_windowed_invalid_mode(self) -> None:
        t = np.arange(10.0)
        y = np.ones_like(t)
        cfg = ts.FitConfig()

        # Provide weights so weights.shape is valid inside the invalid-mode error branch
        w = np.ones_like(y)

        with pytest.raises(ValueError):
            ts.remove_harmonic_components_windowed(
                logger=self.logger,
                t=t,
                y=y,
                cfg=cfg,
                mode="not_a_valid_mode",
                weights=w,
            )

    def test_deseason_series_windowed_invalid_mode(self) -> None:
        t = np.arange(10.0)
        y = np.ones_like(t)
        cfg = ts.FitConfig()

        # Provide valid weights so weights.shape exists in the invalid-mode branch
        w = np.ones_like(y)

        with pytest.raises(ValueError):
            ts.deseason_series_windowed(
                logger=self.logger,
                times=t,
                data=y,
                components=cfg,
                start_idx=0,
                end_idx=5,
                mode="invalid_mode",
                weights=w,
            )

    def test_windowed_vs_extrapolate_behaviors(self) -> None:
        t = np.arange(2002, 2010, 1 / 12, dtype=float)
        y = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(1.2, -0.7),
            semi_AB=(0.3, 0.1),
            mean=0.5,
            slope=0.02,
        )

        cfg = ts.FitConfig(include_mean=True, trend=True, annual=True, semiannual=True)
        start, end = 0, 50

        wres = ts.deseason_series_windowed(logger=self.logger, times=t,
                                           data=y, components=cfg, start_idx=start, end_idx=end, mode="remove")
        assert np.isnan(wres["output_full"][:start]).all()
        assert np.isnan(wres["output_full"][end + 1:]).all()
        assert np.nanmax(np.abs(wres["output_full"][start:end])) < 1e-8

        eres = ts.remove_harmonic_components_extrapolate(logger=self.logger,
                                                         times=t, data=y, components=cfg, start_idx=start, end_idx=end,
                                                         mode="remove"
                                                         )
        assert np.nanmax(np.abs(eres["output_full"])) < 1e-8

        eres_fit = ts.remove_harmonic_components_extrapolate(logger=self.logger,
                                                             times=t, data=y, components=cfg, start_idx=start,
                                                             end_idx=end, mode="fit"
                                                             )
        assert np.allclose(eres_fit["output_full"], y, atol=1e-10, equal_nan=True)

    def test_remove_harmonic_components_extrapolate_invalid_mode(self) -> None:
        t = np.arange(10.0)
        y = np.ones_like(t)
        cfg = ts.FitConfig()

        with pytest.raises(ValueError):
            ts.remove_harmonic_components_extrapolate(
                logger=self.logger,
                times=t,
                data=y,
                components=cfg,
                start_idx=0,
                end_idx=5,
                mode="invalid_mode",
            )

    def test_deseason_series_windowed_invalid_bounds(self) -> None:
        t = np.arange(10.0)
        y = np.ones_like(t)

        # invalid because start > end
        with pytest.raises(ValueError):
            ts.deseason_series_windowed(
                logger=self.logger,
                times=t,
                data=y,
                components=ts.FitConfig(),
                start_idx=8,
                end_idx=2,
                mode="remove",
            )

    def test_weighted_equals_unweighted_with_unit_weights(self) -> None:
        t = np.arange(2002, 2010, 1 / 12, dtype=float)
        y = self._make_signal(t, noise_std=0.1, seed=42)

        cfg = ts.FitConfig()
        w = np.ones_like(y)

        res_unw = ts.fit_harmonics(logger=self.logger, t=t, y=y, cfg=cfg, weights=None)
        res_w = ts.fit_harmonics(logger=self.logger, t=t, y=y, cfg=cfg, weights=w)

        assert np.allclose(res_unw["beta"], res_w["beta"], atol=1e-12)
        assert np.allclose(res_unw["y_fit"], res_w["y_fit"], atol=1e-12, equal_nan=True)

    def test_date_to_index_invalid_type_raises(self):
        """_date_to_index must raise ValueError for unsupported types."""
        t = np.array([2000.0, 2001.0, 2002.0])
        # Unsupported type: string
        with pytest.raises(ValueError):
            ts._date_to_index(
                logger=self.logger,
                times=t,
                d="not a date or index"
            )

    def test_solve_lstsq_nonfinite_weights_raises(self) -> None:
        t = np.arange(5.0)
        y = np.linspace(0.0, 1.0, 5)
        X = np.column_stack([np.ones_like(t), t])

        w = np.array([1.0, 1.0, np.nan, 1.0, 1.0])

        with pytest.raises(ValueError):
            ts._solve_lstsq(self.logger, X, y, w=w)

    def test_solve_lstsq_gls_covariance(self) -> None:
        t = np.arange(5.0)
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        X = np.column_stack([np.ones_like(t), t])

        # simple covariance matrix: scalar*identity
        C = np.eye(len(t)) * 0.25

        beta_gls = ts._solve_lstsq(self.logger, X, y, C=C)

        # GLS should match OLS when covariance is proportional to identity
        beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)

        np.testing.assert_allclose(beta_gls, beta_ols, atol=1e-12)

    def test_solve_lstsq_negative_weights_raises(self) -> None:
        t = np.arange(5.0)
        y = np.linspace(0.0, 1.0, 5)
        X = np.column_stack([np.ones_like(t), t])

        w = np.array([1.0, 1.0, -2.0, 1.0, 1.0])  # one negative weight

        with pytest.raises(ValueError):
            ts._solve_lstsq(self.logger, X, y, w=w)

    def test_apply_harmonic_components_grid_basic_and_harmonics_behavior(self) -> None:
        Ny, Nx = 2, 2

        dates = np.array([
            dt.date(year, month, 15)
            for year in range(2000, 2010)
            for month in range(1, 13)
        ])
        t = datetime_to_date_float(dates)

        base = self._make_signal(
            t,
            noise_std=0.0,
            annual_AB=(1.0, -0.5),
            semi_AB=(0.2, 0.1),
            mean=0.0,
            slope=0.0,
        )

        base2 = np.stack([base, base], axis=1)
        grid = np.stack([base2, base2], axis=2)
        grid[:, 1, 1] = np.nan

        cfg = ts.FitConfig(include_mean=False, trend=False, annual=True, semiannual=True)
        g3d = Grid3DObject(logger=self.logger, grid=grid, dates=dates, lon=np.arange(Nx), lat=np.arange(Ny))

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

    def test_apply_harmonic_components_grid_invalid_weight_shapes(self) -> None:
        # Create a simple small grid
        T, Ny, Nx = 5, 2, 2
        dates = np.array([dt.date(2000, 1, 1 + i) for i in range(T)])
        grid = np.ones((T, Ny, Nx))
        g3d = Grid3DObject(logger=self.logger, grid=grid, dates=dates, lon=np.arange(Nx), lat=np.arange(Ny))

        cfg = ts.FitConfig()

        # ---------------------------
        # 1) Wrong 1-D weight length
        # ---------------------------
        w_bad_1d = np.ones(T - 1)  # too short

        with pytest.raises(ValueError):
            ts.apply_harmonic_components_grid(
                logger=self.logger,
                grid3d=g3d,
                components=cfg,
                weights=w_bad_1d,
            )

        # ---------------------------
        # 2) Wrong 3-D weight shape
        # ---------------------------
        w_bad_3d = np.ones((T, Ny + 1, Nx))  # wrong spatial shape

        with pytest.raises(ValueError):
            ts.apply_harmonic_components_grid(
                logger=self.logger,
                grid3d=g3d,
                components=cfg,
                weights=w_bad_3d,
            )

    def test_apply_harmonic_components_grid_invalid_mode(self):
        # Build a simple grid
        T, Ny, Nx = 5, 1, 1
        dates = np.array([dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(T)])
        grid = np.arange(T, dtype=float).reshape(T, Ny, Nx)
        g3d = Grid3DObject(logger=self.logger, grid=grid, dates=dates, lon=np.array([0.0]), lat=np.array([0.0]))
        cfg = ts.FitConfig()

        # Invalid mode that must raise
        with pytest.raises(ValueError):
            ts.apply_harmonic_components_grid(
                logger=self.logger,
                grid3d=g3d,
                components=cfg,
                mode="invalid_mode"
            )

    def test_fit_harmonics_quadratic_only(self):
        t = np.linspace(0, 1, 50)
        t0 = np.mean(t)
        y = 0.5 * (t - t0)**2 * 3.0  # quadratic term only, coefficient = 3.0

        cfg = ts.FitConfig(
            include_mean=False,
            trend=False,
            annual=False,
            semiannual=False,
            quadratic=True
        )

        res = ts.fit_harmonics(
            logger=self.logger,
            t=t,
            y=y,
            cfg=cfg
        )

        # coefficient of quadratic term should be ~3.0
        assert abs(res["coefficients"]["quadratic"] - 3.0) < 1e-8
        assert np.nanmax(abs(res["y_resid"])) < 1e-8

    @dataclass
    class _FakeSHObject:
        cnm: np.ndarray
        snm: np.ndarray
        date: object

    def test_apply_harmonic_components_sh_triangular_shapes_and_zero_residual(self) -> None:
        L = 3
        Lp1 = L + 1

        dates = np.array([
            dt.date(year, month, 15)
            for year in range(2000, 2010)
            for month in range(1, 13)
        ])
        t = datetime_to_date_float(dates)
        T = len(t)

        sig = self._make_signal(
            t,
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
        res = ts.apply_harmonic_components_sh(logger=self.logger, sh_list=sh_list, components=cfg,
                                              mode="remove", triangular=True)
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

    def test_gaussian_filter_grid_basic(self):
        # Create simple grid: 10 timesteps, Ny=1, Nx=1
        T = 10
        Ny, Nx = 1, 1

        dates = np.array([dt.date(2000, 1, 1) + dt.timedelta(days=i) for i in range(T)])

        # Impulse time series in the grid cell
        y = np.zeros(T)
        y[5] = 1.0

        grid = y.reshape(T, Ny, Nx)

        g3d = Grid3DObject(logger=self.logger, grid=grid, dates=dates, lon=np.array([0.0]), lat=np.array([0.0]))

        # Apply grid-based Gaussian filter
        out_grid = ts.gaussian_filter_grid(logger=self.logger, grid3d=g3d, sigma=1.0, cutdist=3.0)

        out = out_grid.grid[:, 0, 0]

        # The filtered value at the peak must be between 0 and 1
        assert 0.0 < out[5] < 1.0

        # Values around the peak should be finite and non-negative
        assert np.all(np.isfinite(out))
        assert np.all(out >= 0.0)

        # Shape unchanged
        assert out_grid.grid.shape == (T, Ny, Nx)

    def test_apply_harmonic_components_sh_nonlinear_full_grid(self) -> None:
        # Use a very small L to keep the test cheap
        L = 2
        Lp1 = L + 1

        dates = np.array([dt.date(2000, 1, 1 + i) for i in range(10)])
        t = datetime_to_date_float(dates)
        T = len(t)

        # simple cosine signal across all coefficients
        w = ts.twopi
        sig = np.cos(w * t)

        sh_list = []
        for k in range(T):
            Ck = np.full((Lp1, Lp1), sig[k], float)
            Sk = np.full((Lp1, Lp1), sig[k], float)
            sh_list.append(self._FakeSHObject(cnm=Ck, snm=Sk, date=dates[k]))

        cfg = ts.FitConfig(include_mean=False, trend=False, annual=True, semiannual=False)

        # Now run with triangular=False to hit the untested branch
        res = ts.apply_harmonic_components_sh(
            logger=self.logger,
            sh_list=sh_list,
            components=cfg,
            mode="remove",
            triangular=False,
        )
        out_list = res["output"]

        # All coefficients should be near zero after removing the annual harmonic
        C_out = np.stack([obj.cnm for obj in out_list], axis=0)
        S_out = np.stack([obj.snm for obj in out_list], axis=0)

        assert np.nanmax(np.abs(C_out)) < 1e-6
        assert np.nanmax(np.abs(S_out)) < 1e-6

    def test_gaussian_filter_sh_valid_shape_runs_successfully(self):
        dates = np.array([dt.date(2020, 1, 1)])
        cnm = np.zeros((3, 3), float)
        snm = np.zeros((3, 3), float)
        sh_obj = TestTimeseries._FakeSHObject(
            cnm=cnm,
            snm=snm,
            date=dates[0],
        )

        # Should NOT raise anymore
        out = ts.gaussian_filter_sh(logger=self.logger, sh_list=[sh_obj], sigma=1.0, cutdist=2.0)

        assert isinstance(out, list)
        assert len(out) == 1
        assert out[0].cnm.shape == (3, 3)
        assert out[0].snm.shape == (3, 3)

    # -----------------
    # Tests for remove_mean
    # -----------------

    def test_remove_mean_global(self) -> None:
        t = np.arange(12, dtype=float)
        y = np.arange(12, dtype=float) + 10.0
        res = ts.remove_mean(logger=self.logger, times=t, data=y)
        assert abs(np.nanmean(res["data_demeaned"])) < 1e-12

    def test_remove_mean_windowed(self) -> None:
        t = np.arange(12, dtype=float)
        y = np.arange(12, dtype=float)
        res = ts.remove_mean(logger=self.logger, times=t, data=y, start_idx=0, end_idx=6)
        assert np.allclose(res["data_demeaned"], y - 3.0)

    def test_remove_mean_one_month(self) -> None:
        import datetime as dt
        dates = np.array([dt.date(2020, 5, d + 1) for d in range(31)])
        t = datetime_to_date_float(dates)
        y = np.ones(31) * 5.0
        res = ts.remove_mean(logger=self.logger, times=t, data=y, start_idx=5, end_idx=5)
        assert np.allclose(res["data_demeaned"], 0.0)

    def test_fit_161d_with_phaseoffset(self):
        dates = np.array([
            dt.date(year, month, 15)
            for year in range(2000, 2010)
            for month in range(1, 13)
        ])
        t = datetime_to_date_float(dates)

        phase_offset = np.zeros(len(t))
        phase_offset[70::] = 100
        parameter = [2.0, 1.0]

        w161 = ts.twopi * (ts.year_days / 161.0)
        deg_2_rad = get_constant('deg_2_rad')

        y = (parameter[0] * np.cos(w161 * t + deg_2_rad * phase_offset) +
             parameter[1] * np.sin(w161 * t + deg_2_rad * phase_offset))

        parameter_fit, y_fit = fit_161d_with_phaseoffset(logger=self.logger,
                                                         time=t,
                                                         timeseries=y,
                                                         phase_offset=phase_offset)
        assert np.allclose(parameter, parameter_fit)
        assert np.allclose(y, y_fit)

        y = (parameter[0] * np.cos(w161 * t + deg_2_rad * phase_offset) +
             parameter[1] * np.sin(w161 * t + deg_2_rad * phase_offset)) + np.random.normal(loc=0, scale=0.2)

        parameter_fit, y_fit = fit_161d_with_phaseoffset(logger=self.logger, time=t,
                                                         timeseries=y, phase_offset=phase_offset)
        assert np.allclose(parameter, parameter_fit, atol=0.2)

    def test_fit_161d_with_phaseoffset_sh(self):
        dates = np.array([
            dt.date(year, month, 15)
            for year in range(2000, 2010)
            for month in range(1, 13)
        ])
        t = datetime_to_date_float(dates)

        phase_offset = np.zeros(len(t))
        phase_offset[70::] = 100
        parameter = [2.0, 1.0]

        w161 = ts.twopi * (ts.year_days / 161.0)
        deg_2_rad = get_constant('deg_2_rad')
        y = (parameter[0] * np.cos(w161 * t + deg_2_rad * phase_offset) +
             parameter[1] * np.sin(w161 * t + deg_2_rad * phase_offset))

        sh_list: list[TestTimeseries._FakeSHObject] = []
        n_max = 60
        for k in range(len(t)):
            Ck = np.full((n_max + 1, n_max + 1), 0, float)
            Sk = np.full((n_max + 1, n_max + 1), 0, float)
            for n in range(n_max + 1):
                for m in range(n + 1):
                    Ck[n, m] = y[k]
                    Sk[n, m] = y[k]
            sh_list.append(self._FakeSHObject(cnm=Ck, snm=Sk, date=dates[k]))
        sh_list_fit, sh_parameter = fit_161d_with_phaseoffset_sh(logger=self.logger,
                                                                 sh_list=sh_list,
                                                                 phaseoffset=phase_offset)
        for k in range(len(t)):
            np.testing.assert_allclose(sh_list_fit[k].cnm, sh_list[k].cnm, equal_nan=True)
            np.testing.assert_allclose(sh_list_fit[k].snm, sh_list[k].snm, equal_nan=True)

    def test_fit_161d_with_phaseoffset_extrapolation_raises(self):
        # Create time range
        dates = np.array([
            dt.date(2000, 1, 1) + dt.timedelta(days=i)
            for i in range(60)
        ])
        t = datetime_to_date_float(dates)

        # Zero phase offset
        phase_offset = np.zeros_like(t)

        # Synthetic 161-day oscillation
        w161 = ts.twopi * (ts.year_days / 161.0)
        deg_2_rad = get_constant("deg_2_rad")
        y = np.cos(w161 * t + deg_2_rad * phase_offset)

        # Force extrapolation branch
        start_idx = 10
        end_idx = 25

        # The extrapolation branch in the library code is broken and must raise
        with pytest.raises(ValueError):
            ts.fit_161d_with_phaseoffset(
                logger=self.logger,
                time=t,
                timeseries=y,
                phase_offset=phase_offset,
                start_idx=start_idx,
                end_idx=end_idx,
            )

    def test_fit_harmonics_with_quadratic(self):
        t = np.arange(2002, 2010, 1 / 12, dtype=float)
        t0 = float(np.mean(t))
        y = 2.0 + 0.01 * (t - t0) + 0.001 * 0.5 * (t - t0) ** 2  # mean + trend + quadratic
        cfg = ts.FitConfig(include_mean=True, trend=True, quadratic=True, annual=False, semiannual=False)
        res = ts.fit_harmonics(logger=self.logger, t=t, y=y, cfg=cfg)
        coeffs = res["coefficients"]
        assert abs(coeffs["mean"] - 2.0) < 1e-8
        assert abs(coeffs["trend"] - 0.01) < 1e-8
        assert abs(coeffs["quadratic"] - 0.001) < 1e-8
        assert np.nanmax(np.abs(res["y_resid"])) < 1e-8

    def test_fit_harmonics_161day(self):
        dates = np.array([
            dt.date(year, month, 15)
            for year in range(2000, 2010)
            for month in range(1, 13)
        ])
        t = datetime_to_date_float(dates)
        w161 = ts.twopi * (ts.year_days / 161.0)
        y = 2.0 * np.cos(w161 * t) + 3.0 * np.sin(w161 * t)
        cfg = ts.FitConfig(include_mean=False, trend=False, annual=False, semiannual=False, period161_cos=True,
                           period161_sin=True)
        res = ts.fit_harmonics(logger=self.logger, t=t, y=y, cfg=cfg)

        assert abs(res["coefficients"]["period161_cos"] - 2.0) < 1e-8
        assert abs(res["coefficients"]["period161_sin"] - 3.0) < 1e-8
        assert np.nanmax(np.abs(res["y_resid"])) < 1e-8

    def test_gaussian_filter_series_constant(self):
        t = np.arange(100, dtype=float)
        y = np.ones_like(t) * 5.0
        y_filt = ts.gaussian_filter_series(t, y, 10.0, 30.0)
        assert np.allclose(y_filt, 5.0)

    def test_gaussian_filter_series_all_nan_returns_all_nan(self):
        t = np.arange(10, dtype=float)
        y = np.full_like(t, np.nan)
        y_filt = ts.gaussian_filter_series(t, y, sigma=2.0, cutdist=5.0)
        # Should remain all NaN because no finite values exist
        assert np.isnan(y_filt).all()

    def test_gaussian_filter_series_very_small_sigma(self):
        t = np.arange(10, dtype=float)
        y = np.zeros_like(t)
        y[5] = 1.0
        # sigma so small that only the exact index contributes
        y_filt = ts.gaussian_filter_series(t, y, sigma=1e-12, cutdist=3.0)
        # Should reproduce the original impulse almost exactly
        assert np.allclose(y_filt, y, atol=1e-12)

    def test_gaussian_filter_series_boundary_effects(self):
        t = np.arange(10, dtype=float)
        y = np.zeros_like(t)
        y[0] = 1.0   # impulse at boundary
        y_filt = ts.gaussian_filter_series(t, y, sigma=2.0, cutdist=4.0)
        # Output must be finite and non-negative
        assert np.all(np.isfinite(y_filt))
        assert np.all(y_filt >= 0.0)
        # Peak should be reduced (smoothing) but still centered at index 0
        assert y_filt[0] < 1.0
        assert y_filt[1] > 0.0

    def test_gaussian_filter_sh_basic_functionality_after_fix(self):
        # Create 5 timesteps with a varying coefficient
        dates = np.array([dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(5)])
        sh_list = []
        for i in range(5):
            Ck = np.zeros((3, 3), float)
            Sk = np.zeros((3, 3), float)
            Ck[1, 1] = i   # varying time series
            Sk[1, 1] = i
            sh_list.append(TestTimeseries._FakeSHObject(cnm=Ck, snm=Sk, date=dates[i]))

        # Should run without raising
        out = ts.gaussian_filter_sh(logger=self.logger, sh_list=sh_list, sigma=1.0, cutdist=2.0)

        assert len(out) == 5
        assert out[2].cnm.shape == (3, 3)

        # Check smoothing effect: middle point must change
        assert out[2].cnm[1, 1] != sh_list[2].cnm[1, 1]
        assert out[2].cnm[1, 1] < sh_list[2].cnm[1, 1]

    def test_solve_lstsq_w_and_C_raises(self):
        t = np.arange(5.0)
        X = np.column_stack([np.ones_like(t), t])
        y = np.linspace(0.0, 1.0, 5)

        w = np.ones_like(y)
        C = np.eye(len(t)) * 0.5

        with pytest.raises(ValueError):
            ts._solve_lstsq(
                logger=self.logger,
                X=X,
                y=y,
                w=w,
                C=C
            )

    def test_fit_harmonics_all_nan_returns_error(self):
        # All values are NaN -> Nv = 0
        t = np.arange(5, dtype=float)
        y = np.full(5, np.nan)

        cfg = ts.FitConfig(
            include_mean=True,
            trend=True,
            annual=False,
            semiannual=False
        )

        # The function must raise because Nv < P for any nonempty model
        with pytest.raises(ValueError):
            ts.fit_harmonics(
                logger=self.logger,
                t=t,
                y=y,
                cfg=cfg
            )

    def test_deseason_series_windowed_invalid_weights_raises(self):
        t = np.arange(10.0)
        y = np.ones_like(t)

        cfg = ts.FitConfig()

        # Bad weights shape (5 instead of 10)
        w_bad = np.ones(5)

        # Even though deseason_series_windowed does not explicitly raise,
        # the invalid weights propagate into remove_harmonic_components_windowed
        # and trigger a ValueError during weighted least squares.
        with pytest.raises(ValueError):
            ts.deseason_series_windowed(
                logger=self.logger,
                times=t,
                data=y,
                components=cfg,
                start_idx=0,
                end_idx=5,
                mode="remove",
                weights=w_bad
            )

    def test_deseason_series_windowed_incorrect_weight_message_unused(self):
        # Data of length 10
        t = np.arange(10.0)
        y = np.ones_like(t)

        cfg = ts.FitConfig()

        # Wrong weight shape: should be (10,), we give (5,)
        w_bad = np.ones(5)

        # The incorrect message block does NOT raise here.
        # Instead, the invalid weights propagate into weighted LSQ,
        # causing a broadcasting ValueError deeper in the pipeline.
        with pytest.raises(ValueError):
            ts.deseason_series_windowed(
                logger=self.logger,
                times=t,
                data=y,
                components=cfg,
                start_idx=0,
                end_idx=9,
                mode="remove",
                weights=w_bad
            )

    def test_remove_harmonic_components_extrapolate_modes_remove_and_fit(self):
        # Simple linear trend so the fit is exact and test conditions are stable
        t = np.arange(10.0)
        y = 2.0 * t + 5.0   # perfect linear function

        cfg = ts.FitConfig(
            include_mean=True,
            trend=True,
            annual=False,
            semiannual=False,
            quadratic=False,
            period161_cos=False,
            period161_sin=False,
        )

        # Mode: remove -> output should be zero residuals
        res_remove = ts.remove_harmonic_components_extrapolate(
            logger=self.logger,
            times=t,
            data=y,
            components=cfg,
            mode="remove"
        )

        # Residual of perfectly fitted linear function == 0
        assert np.allclose(res_remove["output_full"], 0.0, atol=1e-12)

        # Mode: fit -> output should equal the original data
        res_fit = ts.remove_harmonic_components_extrapolate(
            logger=self.logger,
            times=t,
            data=y,
            components=cfg,
            mode="fit"
        )

        assert np.allclose(res_fit["output_full"], y, atol=1e-12)

    def test_remove_harmonic_components_extrapolate_beta_empty_unreachable(self):
        # All-NaN data -> no valid observations
        t = np.arange(10.0)
        y = np.full_like(t, np.nan)

        cfg = ts.FitConfig(include_mean=True, trend=True)

        # remove_harmonic_components_extrapolate should raise because
        # fit_harmonics raises for Nv < P before any 'beta empty' branch.
        with pytest.raises(ValueError):
            ts.remove_harmonic_components_extrapolate(
                logger=self.logger,
                times=t,
                data=y,
                components=cfg,
                mode="fit"
            )

    def test_gaussian_filter_sh_basic(self):
        # Time sampling
        dates = np.array([dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(5)])

        # SH degree/order up to L = 2 -> shape (3, 3)
        Lp1 = 3

        # Build SH objects with one varying coefficient and others constant
        sh_list = []
        for k in range(5):
            Ck = np.ones((Lp1, Lp1)) * 10.0
            Sk = np.ones((Lp1, Lp1)) * 10.0

            # Introduce variation in one coefficient so filtering is measurable
            Ck[1, 1] = float(k)   # linear increase
            Sk[1, 1] = float(k)

            sh_list.append(SHObject(logger=self.logger, date=dates[k], cnm=Ck, snm=Sk))

        # Apply Gaussian SH filter
        out = ts.gaussian_filter_sh(logger=self.logger,  sh_list=sh_list, sigma=1.0, cutdist=2.0)

        # 1) Output list size matches input
        assert len(out) == len(sh_list)

        # 2) Shapes preserved
        for k in range(5):
            assert out[k].cnm.shape == (Lp1, Lp1)
            assert out[k].snm.shape == (Lp1, Lp1)

        # 3) Filtering must smooth the varying coefficient
        # Original values: [0,1,2,3,4]
        original_center = sh_list[2].cnm[1, 1]   # = 2
        filtered_center = out[2].cnm[1, 1]

        # After smoothing, value must change
        assert filtered_center != original_center

        # Because neighbors lower average slightly (Gaussian < 1)
        assert filtered_center < original_center

        # 4) Constant coefficients should remain constant
        # All the 10.0s should stay exactly 10 after symmetric filtering
        assert np.allclose(out[2].cnm[0, 0], 10.0)
        assert np.allclose(out[2].snm[0, 0], 10.0)

    def test_fit_161d_with_phaseoffset_extrapolation_fullpath(self):
        # Create 60 days of daily samples
        dates = np.array([dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(60)])
        t = datetime_to_date_float(dates)

        phase_offset = np.zeros(len(t))

        w161 = ts.twopi * (ts.year_days / 161.0)
        y = np.cos(w161 * t)

        # Force extrapolation window
        start_idx = 10
        end_idx = 30

        # CURRENT BEHAVIOR: this must raise because extrapolation path is broken
        with pytest.raises(Exception):
            ts.fit_161d_with_phaseoffset(
                logger=self.logger,
                time=t,
                timeseries=y,
                phase_offset=phase_offset,
                start_idx=start_idx,
                end_idx=end_idx
            )


class TestRemoveMean:
    @classmethod
    def setup_class(cls) -> None:
        assert ts is not None
        cls.ts = ts
        cls.logger = create_test_logger()

    def test_remove_mean_basic(self):
        t = np.arange(10.0)
        y = np.arange(10.0) + 5.0
        res = ts.remove_mean(logger=self.logger, times=t, data=y)
        assert np.isclose(res["mean_value"], np.mean(y))
        assert np.allclose(res["data_demeaned"], y - np.mean(y))

    def test_remove_mean_invalid_window(self):
        t = np.arange(5.0)
        y = np.ones(5)
        with pytest.raises(ValueError):
            ts.remove_mean(logger=self.logger, times=t, data=y, start_idx=4, end_idx=2)

    def test_remove_mean_all_nan_window(self):
        t = np.arange(6.0)
        y = np.array([1.0, 2.0, np.nan, np.nan, 5.0, 6.0])

        # choose a window that is entirely NaN
        res = ts.remove_mean(
            logger=self.logger,
            times=t,
            data=y,
            start_idx=2,
            end_idx=3
        )

        # mean must be NaN when window is all NaN
        assert np.isnan(res["mean_value"])

        # demeaned values: y - NaN => all NaN
        assert np.isnan(res["data_demeaned"]).all()

    def test_deseason_series_windowed_harmonics_mode(self):
        # Use non-integer sampling so the harmonic is actually visible
        t = np.linspace(0, 1, 50)
        y = 1.5 * np.cos(ts.twopi * t) + 0.5 * np.sin(ts.twopi * t)
        cfg = ts.FitConfig(
            include_mean=False,
            trend=False,
            annual=True,
            semiannual=False,
            quadratic=False,
            period161_cos=False,
            period161_sin=False,
        )
        res = ts.deseason_series_windowed(
            logger=self.logger,
            times=t,
            data=y,
            components=cfg,
            start_idx=None,
            end_idx=None,
            mode="harmonics"
        )
        harm = res["output_full"]
        assert "amplitude" in harm
        assert "annual" in harm["amplitude"]
        R_expected = np.hypot(1.5, 0.5)
        R_filtered = harm["amplitude"]["annual"]
        assert abs(R_filtered - R_expected) < 1e-8


class TestRemoveMeanGrid:
    @classmethod
    def setup_class(cls) -> None:
        assert ts is not None
        cls.ts = ts
        cls.logger = create_test_logger()

    def test_remove_mean_grid_constant_offset(self):
        T, Ny, Nx = 5, 2, 2
        times = np.arange(T, dtype=float)
        dates = np.array([np.datetime64("2000-01-01") + np.timedelta64(int(t), "D") for t in times])
        data = np.ones((T, Ny, Nx)) * 7.0
        grid = Grid3DObject(logger=self.logger, grid=data, dates=dates, lon=np.arange(Nx), lat=np.arange(Ny))

        res = ts.remove_mean_grid(logger=self.logger, times=times, grid_obj=grid)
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
        grid = Grid3DObject(logger=self.logger, grid=data, dates=dates, lon=np.array([0.0]), lat=np.array([0.0]))

        res = ts.remove_mean_grid(logger=self.logger, times=times, grid_obj=grid)
        assert np.isclose(res["mean_values"][0, 0], np.mean(np.arange(T)))


class TestRemoveMeanSH:
    @classmethod
    def setup_class(cls) -> None:
        assert ts is not None
        cls.ts = ts
        cls.logger = create_test_logger()

    def test_remove_mean_sh_constant(self):
        T, lmax = 4, 2
        times = np.arange(T, dtype=float)
        dates = np.array([np.datetime64("2000-01-01") + np.timedelta64(int(t), "D") for t in times])
        C = np.ones((T, lmax + 1, lmax + 1)) * 3.0
        S = np.ones((T, lmax + 1, lmax + 1)) * 3.0
        sh_list = [SHObject(logger=self.logger, date=dates[k], cnm=C[k], snm=S[k]) for k in range(T)]

        res = ts.remove_mean_sh(logger=self.logger, times=times, sh_list=sh_list)

        mean_vals = res["mean_values"]
        sh_demeaned = res["sh_demeaned"]

        assert mean_vals.cnm.shape == (lmax + 1, lmax + 1)
        assert mean_vals.snm.shape == (lmax + 1, lmax + 1)
        assert np.allclose(mean_vals.cnm, 3.0)
        assert np.allclose(mean_vals.snm, 3.0)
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
        sh_list = [SHObject(logger=self.logger, date=dates[k], cnm=C[k], snm=S[k]) for k in range(T)]

        res = ts.remove_mean_sh(logger=self.logger, times=times, sh_list=sh_list)
        mean_vals = res["mean_values"]
        sh_demeaned = res["sh_demeaned"]

        assert np.isclose(mean_vals.cnm[0, 0], np.mean(np.arange(T) + 10.0))
        for k, obj in enumerate(sh_demeaned):
            expected = (k + 10.0) - mean_vals.cnm[0, 0]
            assert np.allclose(obj.cnm[0, 0], expected)

    def test_remove_mean_sh_empty_list(self):
        times = np.arange(5, dtype=float)
        res = ts.remove_mean_sh(
            logger=self.logger,
            times=times,
            sh_list=[],
        )

        assert res["mean_values"] is None
        assert res["sh_demeaned"] == []
        assert res["fit_window"] == (0, 0)

    def test_remove_harmonic_components_extrapolate_invalid_weights(self):
        t = np.arange(20, dtype=float)
        y = np.sin(ts.twopi * t)

        cfg = ts.FitConfig()

        # Wrong weight length (should be length 20)
        w_bad = np.ones(19)

        with pytest.raises(ValueError):
            ts.remove_harmonic_components_extrapolate(
                logger=self.logger,
                times=t,
                data=y,
                components=cfg,
                weights=w_bad,     # invalid on purpose
                mode="remove"
            )

    def test_remove_mean_sh_with_internal_nans(self):
        dates = np.array([dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(5)])
        t = np.arange(5, dtype=float)

        # SH shape (L+1, L+1) with L=2
        C = np.zeros((5, 3, 3))
        S = np.zeros((5, 3, 3))

        # Introduce NaNs in one coefficient (ell=1, m=1)
        C[:, 1, 1] = np.nan
        S[:, 1, 1] = np.nan

        sh_list = [
            SHObject(logger=self.logger, date=dates[k], cnm=C[k], snm=S[k])
            for k in range(5)
        ]

        res = ts.remove_mean_sh(
            logger=self.logger,
            times=t,
            sh_list=sh_list
        )

        mean_vals = res["mean_values"]
        sh_demeaned = res["sh_demeaned"]

        # Mean of NaN entries must be NaN
        assert np.isnan(mean_vals.cnm[1, 1])
        assert np.isnan(mean_vals.snm[1, 1])

        # After demeaning, NaNs stay NaN
        for obj in sh_demeaned:
            assert np.isnan(obj.cnm[1, 1])
            assert np.isnan(obj.snm[1, 1])
