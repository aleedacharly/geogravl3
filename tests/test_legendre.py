# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for legendre functions of `os_l3_publication` package."""

import unittest
import numpy as np

from os_l3_publication.legendre import (
    compute_legendre_polynomials,
    compute_plmbar,
    get_max_kff_records,
)

class TestLegendrePolynomials(unittest.TestCase):

    def test_get_max_kff_records(self):
        # Compare with known values of triangular numbers
        known = [1, 3, 6, 10, 15, 21, 28]
        for deg, expected in enumerate(known):
            self.assertEqual(get_max_kff_records(deg), expected)

    def test_compute_plmbar_size_and_basic_values(self):
        z = 0.0  # sin(latitude) = 0
        lmax = 3
        plm = compute_plmbar(lmax, z)
        expected_size = get_max_kff_records(lmax)
        self.assertEqual(len(plm), expected_size)

        # Basic checks for known values
        self.assertAlmostEqual(plm[0], 1.0, places=12)  # P_0^0
        self.assertAlmostEqual(plm[1], 0.0, places=12)  # P_1^0 at z = 0

    def test_compute_legendre_polynomials_shape(self):
        lmax = 4
        latitudes_deg = [-90, -45, 0, 45, 90]
        sin_latitudes = np.sin(np.radians(latitudes_deg))
        P = compute_legendre_polynomials(lmax, sin_latitudes)

        self.assertEqual(P.shape, (lmax + 1, lmax + 1, len(sin_latitudes)))

    def test_legendre_symmetry(self):
        lmax = 5
        z = 0.5
        plm_pos = compute_plmbar(lmax, z)
        plm_neg = compute_plmbar(lmax, -z)

        def idx(l, m):
            return l * (l + 1) // 2 + m

        # Only test m=0, where symmetry is defined
        for l in range(lmax + 1):
            i = idx(l, 0)
            expected_sign = (-1) ** l
            self.assertAlmostEqual(plm_neg[i], expected_sign * plm_pos[i], places=12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            compute_plmbar(3, 1.5)
        with self.assertRaises(ValueError):
            get_max_kff_records(-1)


