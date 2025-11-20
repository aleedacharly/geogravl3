#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for ddk filter in `geogravL3` package."""
import os
from unittest.mock import patch
import pytest
import datetime as dt

import numpy as np

from geogravl3.processing.shc_processing.ddk_filter import filt_ddk, _extract_block
from geogravl3.io.readers import read_shnc_coeff_2_SHObject
from geogravl3.datamodels.shc import SHObject
from geogravl3.processing.shc_processing.run_filter import run_ddk_filter, run_filter
from geogravl3.utils.utils import create_test_logger
from ... import path_testdata


class TestFiltDDK:
    """Tests for `ddk_filter` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestFiltDDK class")
        cls.logger = create_test_logger()

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestFiltDDK class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    # testing filt_ddk things
    @pytest.fixture
    def dummy_shc(self):
        """Create a list of dummy SHObjects with small lmax=4."""
        lmax = 4
        cnm = np.zeros((lmax + 1, lmax + 1))
        snm = np.zeros((lmax + 1, lmax + 1))

        # fill with identifiable values for testing
        for n in range(lmax + 1):
            for m in range(n + 1):
                cnm[n, m] = 10 * n + m
                snm[n, m] = -(10 * n + m)
        snm[:, 0] = 0

        return [SHObject(logger=self.logger, date=dt.date(2010, 1, 1), cnm=cnm, snm=snm)]

    @pytest.fixture
    def fake_filter_data(self):
        """
        Fake read_BIN output with consistent block sizes for lmax=4.

        Needs 1 (m=0) + 2*lmax (m>0) blocks = 9 total blocks.
        """
        lmax = 4
        block_sizes = [lmax - 1]  # first block (m=0) → size 3

        # add 2 blocks per order (for C and S)
        for order in range(1, lmax + 1):
            size = lmax - order + 1  # max_dim for this order
            block_sizes.extend([size, size])

        # compute cumulative blockind
        blockind = []
        total = 0
        for sz in block_sizes:
            total += sz
            blockind.append(total)

        # fill pack1 with enough numbers
        pack1 = np.arange(1, sum(sz * sz for sz in block_sizes) + 1, dtype=float)

        return {"blockind": blockind, "pack1": pack1, "type": 'BDFULLV0'}

    def test_returns_correct_length(self, dummy_shc, fake_filter_data):
        """Output should have same length as input."""
        with patch("geogravl3.processing.shc_processing.ddk_filter.read_BIN", return_value=fake_filter_data):
            out = filt_ddk(logger=self.logger, input_shc=dummy_shc, filename_filter="fakefile", lmax=4)
        assert len(out) == len(dummy_shc)
        assert all(isinstance(sh, SHObject) for sh in out)

    def test_preserves_dates(self, dummy_shc, fake_filter_data):
        """Dates should be preserved."""
        with patch("geogravl3.processing.shc_processing.ddk_filter.read_BIN", return_value=fake_filter_data):
            out = filt_ddk(logger=self.logger, input_shc=dummy_shc, filename_filter="fakefile", lmax=4)
        assert out[0].date == dummy_shc[0].date

    def test_shapes_of_coefficients(self, dummy_shc, fake_filter_data):
        """cnm/snm arrays must keep correct shape (lmax+1, lmax+1)."""
        lmax = 4
        with patch("geogravl3.processing.shc_processing.ddk_filter.read_BIN", return_value=fake_filter_data):
            out = filt_ddk(logger=self.logger, input_shc=dummy_shc, filename_filter="fakefile", lmax=lmax)
        assert out[0].cnm.shape == (lmax + 1, lmax + 1)
        assert out[0].snm.shape == (lmax + 1, lmax + 1)

    def test_filter_applies_nontrivial_changes(self, dummy_shc, fake_filter_data):
        """After filtering, coefficients (degree>=2) should change from input."""
        lmax = 4
        with patch("geogravl3.processing.shc_processing.ddk_filter.read_BIN", return_value=fake_filter_data):
            out = filt_ddk(logger=self.logger, input_shc=dummy_shc, filename_filter="fakefile", lmax=lmax)
        # m=0, l>=2 must be changed
        assert not np.allclose(out[0].cnm[2:, 0], dummy_shc[0].cnm[2:, 0])

    def test_zero_input_remains_zero(self, fake_filter_data):
        """If cnm/snm are zero, output should remain zero."""
        lmax = 4
        zero_shc = [SHObject(logger=self.logger, date=dt.date(2010, 1, 1),
                             cnm=np.zeros((lmax + 1, lmax + 1)),
                             snm=np.zeros((lmax + 1, lmax + 1)))]
        with patch("geogravl3.processing.shc_processing.ddk_filter.read_BIN", return_value=fake_filter_data):
            out = filt_ddk(logger=self.logger, input_shc=zero_shc, filename_filter="fakefile", lmax=lmax)
        assert np.allclose(out[0].cnm, 0)
        assert np.allclose(out[0].snm, 0)

    # Test _extract_block
    @pytest.fixture
    def simple_dat(self):
        """Make a fake dat dictionary with sequential values in pack1."""
        # we’ll make two blocks: sizes 3 and 2
        block_sizes = [3, 2]
        nstart = [1, 10]  # first block uses 9 entries, second starts at 10
        nend = [9, 13]  # second uses 4 entries (2x2)
        pack1 = np.arange(1, 14, dtype=float)
        return {"pack1": pack1}, block_sizes, nstart, nend

    def test_extract_block_order0_truncates(self, simple_dat):
        dat, block_sizes, nstart, nend = simple_dat
        lmax = 4
        block = _extract_block(dat, 0, block_sizes, nstart, nend, lmax, order=0)
        # Original block is 3x3; for lmax=4, we slice [:3,:3] → still 3x3
        assert block.shape == (3, 3)
        # Values should match reshaped pack1
        expected = np.reshape(dat["pack1"][0:9], (3, 3)).T
        np.testing.assert_array_equal(block, expected)

    def test_extract_block_order1_truncates(self, simple_dat):
        dat, block_sizes, nstart, nend = simple_dat
        lmax = 4
        # Take the second block (2x2)
        block = _extract_block(dat, 1, block_sizes, nstart, nend, lmax, order=1)
        # For lmax=4, order=1: max_dim = min(3, 4) = 3
        # Block is only 2x2, so stays 2x2
        assert block.shape == (2, 2)
        expected = np.reshape(dat["pack1"][9:13], (2, 2)).T
        np.testing.assert_array_equal(block, expected)

    @pytest.mark.parametrize("order,expected_size", [(0, 3), (1, 3), (2, 3), (3, 2), (4, 1)])
    def test_truncation_logic(self, order, expected_size):
        """Check truncation depends on order."""
        lmax = 4
        size = 5
        block = np.arange(1, size * size + 1, dtype=float).reshape((size, size))
        dat = {"pack1": block.flatten()}
        block_sizes = [size]
        nstart, nend = [1], [size * size]
        out = _extract_block(dat, 0, block_sizes, nstart, nend, lmax, order=order)
        assert out.shape[0] == expected_size
        assert out.shape[1] == expected_size

    # Test if the filter returns the correct results with real example
    def test_run_ddk_filter(self):
        """
        Test the run_ddk_filter function.

        filename_input_shc:
            Path to input data
        filename_output_ref_shc:
            Path to the reference results which have to be duplicated

        The function tests:
        - Correct filtering if lmax is None
        - Correct filtering if lmax is 60 (smaller than max degree of input file)
        - Correct filtering if lmax is 120 (larger than max degree of input file)
        """
        ddk = 'DDK3'

        filename_input_shc = os.path.join(path_testdata, 'processing_testdata', "gsm_mean_full_reduced_1.sh.nc")
        input_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                               filename=filename_input_shc,
                                               variable_name='SHM')
        max_deg_input = input_shc[0].get_max_degree()

        filename_output_ref_shc = os.path.join(path_testdata, 'processing_testdata', "gsm_ddk3.sh.nc")
        output_ref_shc = read_shnc_coeff_2_SHObject(logger=self.logger,
                                                    filename=filename_output_ref_shc,
                                                    variable_name='SHM')

        output_shc = run_ddk_filter(input_shc=input_shc, ddk_name=ddk, lmax=None, logger=self.logger)
        assert np.allclose(output_shc[0].cnm, output_ref_shc[0].cnm)
        assert np.allclose(output_shc[0].snm, output_ref_shc[0].snm)

        output_shc = run_ddk_filter(input_shc=input_shc, ddk_name=ddk, lmax=60, logger=self.logger)
        assert np.allclose(output_shc[0].cnm, output_ref_shc[0].cnm[:61, :61])
        assert np.allclose(output_shc[0].snm, output_ref_shc[0].snm[:61, :61])
        assert output_shc[0].cnm.shape == (61, 61)
        assert output_shc[0].snm.shape == (61, 61)

        output_shc = run_ddk_filter(input_shc=input_shc, ddk_name=ddk, lmax=120, logger=self.logger)
        assert np.allclose(output_shc[0].cnm, output_ref_shc[0].cnm)
        assert np.allclose(output_shc[0].snm, output_ref_shc[0].snm)
        assert output_shc[0].cnm.shape == (max_deg_input + 1, max_deg_input + 1)
        assert output_shc[0].snm.shape == (max_deg_input + 1, max_deg_input + 1)

    def test_run_filter_error(self):

        test_shc = [SHObject(logger=self.logger, date=dt.date(2002, 4, 18),
                             cnm=np.ones((15, 15)), snm=np.ones((15, 15)))]
        filter_name = 'invalid'
        with pytest.raises(ValueError):
            run_filter(logger=self.logger, filter_name=filter_name, input_shc=test_shc, lmax=14)
