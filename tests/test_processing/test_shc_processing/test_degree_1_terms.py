#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for degree 1 terms in `geogravL3` package."""

import logging
import os
import pytest

import numpy as np

from geogravl3.datamodels.grids import Grid2DObject
from geogravl3.datamodels.shc import SHObject
from geogravl3.io.readers import read_mask, read_load_love_numbers, read_shnc_coeff_2_SHObject
from geogravl3.processing.shc_processing.degree_1_terms import estimate_degree1_sh, int_sphere, degree_one_sw06
from tests import path_testdata, path_resources


class TestEstimateDegree1SH:
    """Tests for the `estimate_degree1_sh` function."""

    @classmethod
    def setup_class(cls):
        cls.logger = logging.getLogger("test_logger")
        cls.logger.setLevel(logging.INFO)

        # Generate data for testing
        cls.lmax = 45
        file_name = os.path.join(path_testdata, "processing_testdata", "gsm_ddk3_gia.sh.nc")
        cls.shc = read_shnc_coeff_2_SHObject(logger=cls.logger, filename=file_name, variable_name='SHM')
        file_name = os.path.join(path_resources, 'masks',
                                 'Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc')
        cls.lomask = read_mask(logger=cls.logger, file_name=file_name)
        file_name = os.path.join(path_resources, 'love', 'Load_Love2_CF.dat')
        cls.love_numbers = read_load_love_numbers(logger=cls.logger, file_name=file_name)
        cls.n_it = 5
        cls.buf = 200
        cls.case = "one"

    def test_result_structure(self):
        """Test if `estimate_degree1_sh` returns a NumPy array and the expected values."""

        list_shc, cs1 = estimate_degree1_sh(
            logger=self.logger,
            sh_objects=self.shc,
            lomask=self.lomask,
            lmax=self.lmax,
            love_numbers=self.love_numbers,
            n_it=self.n_it,
            buf=200,
         )
        assert isinstance(cs1, np.ndarray), "The cs1 should be a NumPy array."
        assert len(cs1) == 3
        assert isinstance(list_shc, list)
        assert isinstance(list_shc[0], SHObject)
        assert len(list_shc) == 1
        d1 = cs1[:, 0]
        expected = np.array([[4.41350656e-11,  8.38946820e-11, -1.78037977e-10]])
        assert np.allclose(d1, expected, atol=10**-11)

    def test_invalid_lmax(self):
        """Test if function raises an error for invalid lmax values."""
        with pytest.raises(ValueError):
            estimate_degree1_sh(
                logger=self.logger,
                sh_objects=self.shc,
                lomask=self.lomask,
                lmax=-1,  # Invalid lmax
                love_numbers=self.love_numbers,
                n_it=self.n_it,
                buf=self.buf,
            )

    def test_invalid_buffer(self):
        """Test if function raises an error for negative buffer values."""
        with pytest.raises(ValueError):
            estimate_degree1_sh(
                logger=self.logger,
                sh_objects=self.shc,
                lomask=self.lomask,
                lmax=self.lmax,
                love_numbers=self.love_numbers,
                n_it=self.n_it,
                buf=-10,  # Invalid buffer
            )

    # 1) shape mismatch -> "Func must be of size lat x lon!"
    def test_int_sphere_raises_on_shape_mismatch(self):
        lat = np.linspace(-90, 90, 3)  # 3 lat points
        lon = np.linspace(0, 270, 4)  # 4 lon points
        data = np.zeros((3, 4))  # correct shape to create the object

        grid = Grid2DObject(logger=self.logger, grid=data, lon=lon, lat=lat)

        grid.grid = np.zeros((4, 4))  # WRONG shape: 4 x 4 instead of 3 x 4

        with pytest.raises(ValueError, match="Func must be of size lat x lon"):
            int_sphere(logger=self.logger, grid=grid, radius=1.0)

    # 2) _equally_spaced(x) with x.size < 2  (lat, lon each single value)
    def test_int_sphere_single_point_grid_triggers_equally_spaced_trivial(self):
        lat = np.array([0.0])
        lon = np.array([0.0])
        grid = _make_grid(logger=self.logger, lat=lat, lon=lon, values=[[42.0]])  # arbitrary value

        # This should run through without error and use the x.size < 2 -> True branch
        result = int_sphere(logger=self.logger, grid=grid, radius=1.0)
        assert isinstance(result, float)

    # 3) non-equally spaced latitude -> logger.error + ValueError
    def test_int_sphere_unequally_spaced_lat_raises(self, caplog):
        # Latitudes: -90, -30, 60  (steps: 60, 90) => not equally spaced
        lat = np.array([-90.0, -30.0, 60.0])
        lon = np.array([0.0, 120.0, 240.0])
        logger = self.logger
        grid = _make_grid(logger=logger, lat=lat, lon=lon)

        with caplog.at_level(logging.ERROR, logger=logger.name):
            with pytest.raises(ValueError, match="latitude vector must be equally spaced"):
                int_sphere(logger=logger, grid=grid, radius=1.0)

        assert "latitude vector must be equally spaced" in caplog.text

    # 4) non-equally spaced longitude -> logger.error + ValueError
    def test_int_sphere_unequally_spaced_lon_raises(self, caplog):
        lat = np.array([-90.0, 0.0, 90.0])
        # Longitudes: 0, 10, 50 (steps: 10, 40) => not equally spaced
        lon = np.array([0.0, 10.0, 50.0])
        logger = self.logger
        grid = _make_grid(logger=self.logger, lat=lat, lon=lon)

        with caplog.at_level(logging.ERROR, logger=logger.name):
            with pytest.raises(ValueError, match="longitude vector must be equally spaced"):
                int_sphere(logger=logger, grid=grid, radius=1.0)

        assert "longitude vector must be equally spaced" in caplog.text

    # 5) global grid wrap (0..360) AND polar caps with non-constant pole rows
    #    -> covers:
    #       - nlon >= 2 and abs(lon[0] - lon[-1]) ~ 360 (drop first column)
    #       - both logger.warning branches at the poles
    #       - spherical cap area computation and removal of first/last rows
    def test_int_sphere_global_wrap_and_polar_warnings(self, caplog):
        # lat includes both poles and an interior latitude
        lat = np.array([90.0, 0.0, -90.0])
        # lon wraps 0 .. 360, equally spaced by 120°
        lon = np.array([0.0, 120.0, 240.0, 360.0])

        # grid with non-constant values in first and last row -> triggers warnings
        values = [
            [1.0, 2.0, 3.0, 4.0],  # North pole row (non-constant)
            [5.0, 5.0, 5.0, 5.0],  # mid-lat row
            [6.0, 7.0, 8.0, 9.0],  # South pole row (non-constant)
        ]
        logger = self.logger
        grid = _make_grid(logger=logger, lat=lat, lon=lon, values=values)

        with caplog.at_level(logging.WARNING, logger=logger.name):
            result = int_sphere(logger=logger, grid=grid, radius=1.0)

        # Check that the warning message was emitted (at least once)
        assert "Grid seems to include the pole, but the grid values at the pole differ" in caplog.text
        assert isinstance(result, float)

    # 6) polar caps remove *all* latitudes -> nlat == 0 branch
    #    -> "nothing left but possibly caps" return float(int_cap)
    def test_int_sphere_only_poles_returns_cap_only(self):
        # Only two latitudes, both poles; equally spaced
        lat = np.array([90.0, -90.0])
        lon = np.array([0.0, 120.0, 240.0, 360.0])

        # Constant values at poles (no warning in this test, just cap integration)
        values = [
            [1.0, 1.0, 1.0, 1.0],  # North pole
            [2.0, 2.0, 2.0, 2.0],  # South pole
        ]
        logger = self.logger
        grid = _make_grid(logger=logger, lat=lat, lon=lon, values=values)

        result = int_sphere(logger=logger, grid=grid, radius=1.0)

        # We mainly care about hitting the nlat == 0 branch;
        # result should be a float = 6*pi.
        assert np.isclose(result, 6*np.pi)

    def test_degree_one_sw06_kappa_shape_mismatch(self, caplog):
        """kappa shape != oc_mask.shape -> logger.error + ValueError."""
        lat = np.array([-90.0, 0.0, 90.0])  # 3 lat
        lon = np.array([0.0, 120.0, 240.0])  # 3 lon
        logger = self.logger
        ocean_grid = _make_grid(logger=logger, lat=lat, lon=lon)  # oc_mask shape (3,3)

        # wrong shape: (2,3) instead of (3,3)
        kappa = np.zeros((2, 3))
        oc_n1 = np.array([1.0, 2.0, 3.0])  # correct length for this test

        with caplog.at_level(logging.ERROR, logger=self.logger.name):
            with pytest.raises(ValueError, match="kappa must match oc_mask"):
                degree_one_sw06(
                    logger=self.logger,
                    ocean_grid=ocean_grid,
                    kappa=kappa,
                    oc_n1=oc_n1,
                )

        assert "degree_one_sw06: kappa must match oc_mask" in caplog.text

    def test_degree_one_sw06_oc_n1_wrong_length(self, caplog):
        """oc_n1.size != 3 -> logger.error + ValueError."""
        lat = np.array([-90.0, 0.0, 90.0])
        lon = np.array([0.0, 120.0, 240.0])
        logger = self.logger
        ocean_grid = _make_grid(logger=logger, lat=lat, lon=lon)  # (3,3)

        # correct shape for kappa
        kappa = np.zeros((3, 3))

        # wrong length: 2 instead of 3
        oc_n1 = np.array([1.0, 2.0])

        with caplog.at_level(logging.ERROR, logger=self.logger.name):
            with pytest.raises(ValueError, match="oc_n1 must be length 3"):
                degree_one_sw06(
                    logger=self.logger,
                    ocean_grid=ocean_grid,
                    kappa=kappa,
                    oc_n1=oc_n1,
                )

        assert "degree_one_sw06: oc_n1 must be length 3" in caplog.text


def _make_grid(logger, lat, lon, values=None):
    """Helper to build a Grid2DObject with correct shape."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    nlat, nlon = lat.size, lon.size

    if values is None:
        data = np.ones((nlat, nlon), dtype=float)
    else:
        data = np.asarray(values, dtype=float).reshape(nlat, nlon)

    return Grid2DObject(logger=logger, grid=data, lon=lon, lat=lat)
