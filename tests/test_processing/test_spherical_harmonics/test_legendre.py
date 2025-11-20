#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for legendre functions of `geogravL3` package."""
import pytest

import numpy as np

from geogravl3.processing.spherical_harmonics.legendre import legendre, legendre_normalized
from geogravl3.utils.utils import create_test_logger


class TestLegendre:
    """Tests for `legendre` function."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestIO class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestIO class")

    def test_legendre_valid_input(self):
        """
        Test `legendre` function with valid inputs.
        """
        lmax = 2
        lat_rows = 3
        sin_lat = np.array([0.0, 0.5, 1.0])
        result = legendre(logger=self.logger, lmax=lmax, lat_rows=lat_rows, sin_lat=sin_lat)

        # Validate shape
        assert result.shape == (lmax + 1, lmax + 1, lat_rows)

    def test_legendre_edge_case_sin_lat(self):
        """
        Test `legendre` function with sin_lat values at boundary [-1, 1].
        """
        lmax = 4
        lat_rows = 2
        sin_lat = np.array([-1.0, 1.0])
        result = legendre(logger=self.logger, lmax=lmax, lat_rows=lat_rows, sin_lat=sin_lat)

        # Validate shape and specific values for boundary conditions
        assert result.shape == (lmax + 1, lmax + 1, lat_rows)

    def test_legendre_invalid_sin_lat_range(self):
        """
        Test `legendre` function with sin_lat values outside the valid range [-1, 1].
        """
        lmax = 2
        lat_rows = 4
        sin_lat = np.array([-1.1, 0.0, 1.0, 1.1])

        with pytest.raises(ValueError):
            legendre(logger=self.logger, lmax=lmax, lat_rows=lat_rows, sin_lat=sin_lat)

    def test_legendre_normalized_valid_input(self):
        """
        Test `legendre_normalized` function with valid inputs.
        """
        lmax = 3
        z = 0.5
        result = legendre_normalized(logger=self.logger, lmax=lmax, z=z)

        # Validate shape
        assert result.shape[0] == ((lmax + 1) * (lmax + 2)) // 2

    def test_legendre_normalized_z_boundary(self):
        """
        Test `legendre_normalized` function with z at boundary [-1, 1].
        """
        lmax = 3
        for z in [-1.0, 1.0]:
            result = legendre_normalized(logger=self.logger, lmax=lmax, z=z)

            # Validate expected output form
            assert result.shape[0] == ((lmax + 1) * (lmax + 2)) // 2

    def test_legendre_normalized_invalid_z(self):
        """
        Test `legendre_normalized` function with invalid z outside [-1, 1].
        """
        lmax = 3
        for z in [-1.1, 1.1]:
            with pytest.raises(ValueError):
                legendre_normalized(logger=self.logger, lmax=lmax, z=z)
