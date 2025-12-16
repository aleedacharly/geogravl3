#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for `replace_low_degrees` in `geogravL3` package."""
import os
import pytest
import datetime as dt

import numpy as np

from geogravl3.config.json_config import load_json_configuration
from geogravl3.io.readers import read_gfc
from geogravl3.processing.shc_processing.replace_low_degrees import replace_low_degrees, _to_datetime, \
    _get_nearest_date
from geogravl3.utils.utils import create_test_logger
from ... import path_testdata


class TestLowDegrees:
    """Tests for `remove_mean` part of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestLowDegrees class")
        cls.logger = create_test_logger()
        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_json_configuration(path=cls.config_file)

        test_data = os.path.join(path_testdata,
                                 "io_testdata/GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered/"
                                 "GSM-2_2018305-2018334_GRFO_GFZOP_BB01_0601.gfc")
        cls.shc = [read_gfc(logger=cls.logger, file_name=test_data)]
        cls.low_degree = cls.configuration["optional_settings"]['lowdegree_coefficients']

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestLowDegrees class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_replace_low_degrees(self):
        shc_replaced = replace_low_degrees(logger=self.logger,
                                           shc=self.shc,
                                           filename_replacements=self.low_degree)
        assert shc_replaced[0].cnm[2, 0] == -.484165391662E-03

    def test_to_datetime(self):
        date = dt.date(2000, 1, 1)
        date_dt = _to_datetime(date)
        assert isinstance(date_dt, dt.datetime)

    def test_get_nearest_date(self):
        dates = np.array([dt.date(2000, m, 15) for m in range(1, 13)])
        target = dt.date(2000, 1, 16)
        index = _get_nearest_date(logger=self.logger,
                                  d_target=target,
                                  dates=dates)
        assert index == 0

        target = dt.date(2000, 1, 29)
        index = _get_nearest_date(logger=self.logger,
                                  d_target=target,
                                  dates=dates)
        assert index == 0

        target = dt.date(1999, 12, 27)
        with pytest.raises(ValueError):
            _get_nearest_date(logger=self.logger,
                              d_target=target,
                              dates=dates)

        target = dt.datetime(2000, 1, 30, 12, 0, 0)
        index = _get_nearest_date(logger=self.logger,
                                  d_target=target,
                                  dates=dates)
        assert index == 0
