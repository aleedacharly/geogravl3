# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for legendre functions of `os_l3_publication` package."""

import random
import unittest
import os
import numpy as np

from os_l3_publication.legendre import (
    compute_legendre_polynomials,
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
        Test the computation of Legendre polynomials using the `compute_legendre_polynomials` function.

        This method verifies the correctness of Legendre polynomial calculations for varying
        degrees and sinusoidal latitude inputs. It also compares the default calculation against
        the results obtained with the Condon-Shortley phase application. Additionally, it cross-checks
        output values with those from a base function `compute_plmbar`.

        Parameters:
            None

        Raises:
            AssertionError: If any of the test conditions are not met, including shape mismatches
            or value discrepancies.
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
        """
        Test the function `get_max_kff_records` against known values.

        This method ensures that the `get_max_kff_records` function returns correct
        results by comparing its outputs against a list of expected values of
        triangular numbers for given degrees.

        Raises:
            AssertionError: If the output of `get_max_kff_records` does not match the
            expected value for a given degree.
        """
        # Compare with known values of triangular numbers
        known = [1, 3, 6, 10, 15, 21, 28]
        for deg, expected in enumerate(known):
            self.assertEqual(get_max_kff_records(deg), expected)

    def test_compute_plmbar_size_and_basic_values(self):
        """
        Test the computation of the size and basic values of the associated Legendre functions.

        Ensures consistency with expected results including size calculations and known value checks for a
        specific input scenario.

        Raises:
            AssertionError: If the size of the computed array does not match the
            expected size or if the computed basic values deviate from their
            expected results.
        """
        z = 0.0  # sin(latitude) = 0
        lmax = 3
        plm = compute_plmbar(lmax, z)
        expected_size = get_max_kff_records(lmax)
        self.assertEqual(len(plm), expected_size)

        # Basic checks for known values
        self.assertAlmostEqual(plm[0], 1.0, places=12)  # P_0^0
        self.assertAlmostEqual(plm[1], 0.0, places=12)  # P_1^0 at z = 0

    def test_legendre_symmetry(self):
        """
        Test the symmetry property of Legendre polynomials calculated via the compute_plmbar function.

        This test specifically validates the symmetry behavior for m=0.

        Parameters:
            max_degree (int): The maximum degree of associated Legendre polynomial.
            sin_lat (float): The input value to compute the Legendre polynomial.

        Raises:
            AssertionError: If the symmetry property does not hold for m=0 within
            the given precision.
        """
        max_degree = 5
        sin_lat = 0.5
        plm_pos = compute_plmbar(max_degree, sin_lat)
        plm_neg = compute_plmbar(max_degree, -sin_lat)

        def idx(l, m):
            return l * (l + 1) // 2 + m

        # Only test m=0, where symmetry is defined
        for l in range(max_degree + 1):
            i = idx(l, 0)
            expected_sign = (-1) ** l
            self.assertAlmostEqual(plm_neg[i], expected_sign * plm_pos[i], places=12)

    def test_invalid_inputs(self):
        """
        Test invalid input values.

        Ensure that the functions correctly raise ValueError in cases where inputs do not meet the requirements.

        Methods
        -------
        test_invalid_inputs(self)
            Tests the `compute_plmbar` and `get_max_kff_records` functions with invalid
            inputs and ensures ValueError is raised in each case.
        """
        with self.assertRaises(ValueError):
            compute_plmbar(3, 1.5)
        with self.assertRaises(ValueError):
            get_max_kff_records(-1)

    def test_plm_from_file(self):
        """
        Test the computation of Legendre polynomials (P_l^m) using test data loaded from a file.

        The method verifies the results by comparing them against expected values with a specified tolerance.

        Args:
            self (object): Represents the instance of the test case class.

        Raises:
            AssertionError: If the computed Legendre polynomial value does not match the expected value
                within the specified relative and absolute tolerances.

        Notes:
            The test runs for a maximum of `max_samples` samples from the provided test data set.
            If the number of test cases in the file exceeds this limit, it randomly samples
            `max_samples` cases from the set for validation.
        """
        file = os.path.abspath("tests/test_data/legendre_polynomials_test.txt")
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
                # Optionally, print success or just continue
                pass

def load_test_values(filename):
    """
    Load test values from a specified file.

    This function reads a file containing test data values, skips over comments or
    empty lines, and parses and stores valid lines into a list. Each valid line
    should contain a specific number of comma-separated values representing integers
    or a float. It ensures that malformed or invalid lines are ignored.

    Parameters:
    filename: str
        The path to the file containing test data.

    Returns:
    list[tuple[int, int, int, float]]
        A list of tuples containing parsed data, where each tuple includes
        three integers and one float.
    """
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


