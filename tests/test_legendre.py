# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for legendre functions of `os_l3_publication` package."""

import numpy as np
import pytest
from os_l3_publication.legendre import legendre, legendre_normalized


class TestLegendre:
    """Tests for the `legendre` function."""

    def test_legendre_basic(self):
        """Test `legendre` with a basic input."""
        lmax = 2
        lat_rows = 2
        sin_lat = np.array([0.0, 1.0])
        expected_shape = (lmax + 1, lmax + 1, lat_rows)
        result = legendre(lmax, lat_rows, sin_lat)
        assert result.shape == expected_shape

    def test_legendre_invalid_sin_lat(self):
        """Test `legendre` with invalid sin_lat values."""
        lmax = 2
        lat_rows = 1
        sin_lat = np.array([2.0])  # Invalid value (> 1)
        with pytest.raises(ValueError):
            legendre(lmax, lat_rows, sin_lat)

    def test_legendre_edge_case(self):
        """Test `legendre` function with lmax = 0."""
        lmax = 0
        lat_rows = 3
        sin_lat = np.array([0.0, -0.5, 0.5])
        result = legendre(lmax, lat_rows, sin_lat)
        expected_shape = (1, 1, lat_rows)
        assert result.shape == expected_shape
        assert np.all(result == 1.0)

    def test_legendre_normalized(self):
        """Test `legendre_normalized` with valid input."""
        lmax = 2
        z = 0.5
        result = legendre_normalized(lmax, z)
        expected_shape = (lmax + 1, lmax + 1)
        assert result.shape == expected_shape

    def test_legendre_normalized_invalid_input(self):
        """Test `legendre_normalized` with z out of bounds."""
        lmax = 2
        z = 2.0  # Invalid value (> 1)
        with pytest.raises(ValueError):
            legendre_normalized(lmax, z)

    def test_legendre_normalized_edge_case(self):
        """Test `legendre_normalized` with lmax = 0."""
        lmax = 0
        z = 0.0
        result = legendre_normalized(lmax, z)
        expected = np.array([[1.0]])  # Only one normalized polynomial P_0^0 = 1
        assert result.shape == (1, 1)
        assert np.allclose(result, expected)
