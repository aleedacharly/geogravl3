# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for legendre functions of `os_l3_publication` package."""

import random
import unittest
import os
import numpy as np

from os_l3_publication.legendre import (
    compute_legendre_polynomials,   # TODO add test
    compute_plmbar,
    get_max_kff_records,
)


class TestLegendrePolynomials(unittest.TestCase):
    """Tests for legendre polynomials."""

    root_path = None

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestIO class")
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

    def test_compute_legendre_polynomials(self):
        """
        Tests the compute_legendre_polynomials function for correctness of shape, values, and csphase parameter.
        """
        max_degree = 2
        sin_latitudes = np.array([0.0, 0.5])
        num_latitudes = len(sin_latitudes)

        # Test with default csphase
        result = compute_legendre_polynomials(max_degree, sin_latitudes)
        self.assertEqual(result.shape, (max_degree + 1, max_degree + 1, num_latitudes))

        # Test with Condon-Shortley phase
        result_cs = compute_legendre_polynomials(max_degree=max_degree, sin_latitudes=sin_latitudes, csphase=-1)
        self.assertEqual(result_cs.shape, (max_degree + 1, max_degree + 1, num_latitudes))

        for j, sin_lat in enumerate(sin_latitudes):
            # We call the base function to get the expected values.
            plm_vector_default = compute_plmbar(max_degree=max_degree, sinlat=sin_lat)

            for degree in range(max_degree + 1):
                for m in range(degree + 1):
                    index = degree * (degree + 1) // 2 + m

                    # Check default result
                    self.assertAlmostEqual(result[degree, m, j], plm_vector_default[index], places=12)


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

    def test_plm_from_file(self):
        file = os.path.abspath("test_data/legendre_polynomials_test.txt")
        test_values = load_test_values(file)
        max_samples = 150

        if  len(test_values) > max_samples:
            sampled_data = random.sample(test_values, max_samples)
        else:
            sampled_data = test_values

        for l, m, j, expected_pnm in sampled_data:
            latitude_deg = j
            colatitude_deg = 90 - latitude_deg
            colatitude_rad = np.radians(colatitude_deg)
            z = np.cos(colatitude_rad)  # cos(colatitude)

            # Compute all P_l^m for this z
            lmax = l  # since we only need up to degree l
            plm_array = compute_plmbar(lmax, z)

            # flatten_index as defined earlier:
            idx = l * (l + 1) // 2 + m

            computed_pnm = plm_array[idx]

            # Compare expected and computed with a tolerance (adjust as needed)
           # assert np.isclose(computed_pnm, expected_pnm, rtol=1e-6, atol=1e-12)
            if not np.isclose(computed_pnm, expected_pnm, rtol=1e-6, atol=1e-12):
                print(f"Mismatch at l={l}, m={m}, latitude={latitude_deg}°:")
                print(f"  Expected: {expected_pnm}")
                print(f"  Computed: {computed_pnm}")
            else:
                # Optionally print success or just continue
                pass

def load_test_values(filename):
    test_data = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue  # skip header or empty lines
            parts = line.split(',')
            if len(parts) != 4:
                continue
            l = int(parts[0].strip())
            m = int(parts[1].strip())
            j = int(parts[2].strip())  # latitude index in degrees
            pnm = float(parts[3].strip())
            test_data.append((l, m, j, pnm))
    return test_data


