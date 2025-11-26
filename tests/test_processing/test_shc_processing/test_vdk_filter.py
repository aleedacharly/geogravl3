#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for vdk filter in `geogravL3` package."""
import os
import datetime as dt
import pytest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from geogravl3 import run_pipeline
from geogravl3.config import path_testdata
from geogravl3.datamodels.shc import SHObject
from geogravl3.config.json_config import load_json_configuration
from geogravl3.io.readers import read_gfc
from geogravl3.processing.shc_processing.vdk_filter_functions import vdk, _build_CS_matrices
from geogravl3.utils.utils import create_test_logger
import geogravl3.io.readers as rd

testfile = "tests/data/vdk_testdata/P1_KRR_w5e5+P2_KRR_w5e5+P1_GPS_w1.0+P2_GPS_w1.0_01.EXrf.snx"
# The test file is too large to be uploaded to git. Thus, the following tests will only run locally.


@pytest.mark.skipif(not os.path.exists(testfile), reason=f"Test file missing: {testfile}")
class TestFiltVDK:
    """Tests for `vdk_filter` and sinex related parts of the package."""

    @classmethod
    def setup_class(cls):
        """Run once for the entire class to set up any state."""
        print("Setting up TestFiltVDK class")
        cls.logger = create_test_logger()
        cls.test_folder = "tests/data/vdk_testdata"
        cls.config_file = os.path.join(path_testdata, "default_config.json")
        cls.configuration = load_json_configuration(path=cls.config_file)
        # Set up resources before tests.
        gridfile = str(cls.configuration["optional_settings"]["grid"])
        cls.sample_gridinfo = rd.read_grid_definition(file_name=gridfile)
        lovefile = str(cls.configuration["optional_settings"]["love_numbers"])
        cls.sample_love_numbers = rd.read_load_love_numbers(logger=cls.logger, file_name=lovefile)
        cls.spherical_surface = cls.configuration["optional_settings"]["reference_surface"]
        cls.n_max = 120

    @classmethod
    def teardown_class(cls):
        """Run once after all tests in the class have run."""
        print("Tearing down TestFiltVDK class")

    def setup_method(self, method):
        """Run before each test method to set up clean state."""
        print(f"Setting up for {method.__name__}")

    def teardown_method(self, method):
        """Run after each test method to clean up."""
        print(f"Tearing down {method.__name__}")

    def test_sinex_sections(self):
        filename = os.path.join(testfile)
        sections = rd.parse_sinex_sections(filename)
        allowed_keys = ['nou', 'estimate', 'apriori', 'neq_vector', 'neq_matrix', 'total_lines']
        assert all(k in allowed_keys for k in sections)

    def test_read_sinex_data(self):
        filename = os.path.join(testfile)
        sections = rd.parse_sinex_sections(filename)

        data = rd.read_sinex_data(logger=self.logger,
                                  path=filename,
                                  sections=sections)
        assert data['nou'] == sections['nou']
        allowed_keys = ['nou', 'estimate', 'apriori', 'neq_vector', 'neq_matrix', 'date', 'max_degree']
        assert all(k in allowed_keys for k in data), f"Invalid keys found: {set(data) - set(allowed_keys)}"

        keys_to_keep = ['nou', 'estimate', 'total_lines', 'date', 'max_degree']
        sections_subset = {k: sections[k] for k in keys_to_keep if k in sections}
        data = rd.read_sinex_data(logger=self.logger,
                                  path=filename,
                                  sections=sections_subset)
        assert all(k in keys_to_keep for k in data)

    def test_vdk(self):
        filenname_sinex = os.path.join(testfile)
        sections = rd.parse_sinex_sections(filenname_sinex)
        keys_to_keep = ['nou', 'estimate', 'apriori', 'total_lines', 'date', 'max_degree']
        sections_subset = {k: sections[k] for k in keys_to_keep if k in sections}

        data = rd.read_sinex_data(logger=self.logger,
                                  path=filenname_sinex,
                                  sections=sections_subset)
        x_raw = pd.DataFrame({
            "type": data['estimate']["type"],
            "degree": data['estimate']["degree"],
            "order": data['estimate']["order"],
            "value": data['estimate']['value'] - data['apriori']['value']
        })
        cnm, snm = _build_CS_matrices(df=x_raw, n_max=data['max_degree'])
        input_shc = [SHObject(logger=self.logger, date=data['date'], cnm=cnm, snm=snm)]

        filtered_shc = vdk(logger=self.logger,
                           shc=input_shc[0],
                           path_snx=filenname_sinex,
                           alpha=8 * 1e21,
                           variance_method="Kaula")

        filename_reference = os.path.join(self.test_folder, 'Output', "vdk_regularised_data8.0e+21.gfc")
        ref_shc = read_gfc(logger=self.logger, file_name=filename_reference, max_degree=120)

        np.testing.assert_allclose(ref_shc.cnm, filtered_shc.cnm, atol=10 ** -15)
        np.testing.assert_allclose(ref_shc.snm, filtered_shc.snm, atol=10 ** -15)

        filtered_shc = vdk(logger=self.logger,
                           shc=input_shc[0],
                           path_snx=filenname_sinex,
                           alpha=8 * 1e20,
                           variance_method="Kaula")

        filename_reference = os.path.join(self.test_folder, 'Output', "vdk_regularised_data8.0e+20.gfc")
        ref_shc = read_gfc(logger=self.logger, file_name=filename_reference, max_degree=120)
        np.testing.assert_allclose(ref_shc.cnm, filtered_shc.cnm, atol=10 ** -15)
        np.testing.assert_allclose(ref_shc.snm, filtered_shc.snm, atol=10 ** -15)

    def test_read_input_folder(self):
        """ Test the correct handling of reading the input folder for gfc and snx files """
        config_dict = self.configuration
        input_shc, dict_date_to_filename = rd.read_input_folder(
            file_list=config_dict["mandatory_settings"]["input_folder"],
            max_degree=config_dict["optional_settings"]["max_degree"],
            logger=self.logger)
        assert not dict_date_to_filename
        assert len(input_shc) == 70
        config_dict["mandatory_settings"]["input_folder"] = self.test_folder
        input_shc, dict_date_to_filename = rd.read_input_folder(
            file_list=config_dict["mandatory_settings"]["input_folder"],
            max_degree=config_dict["optional_settings"]["max_degree"],
            logger=self.logger)
        assert len(input_shc) == 1
        expected_key = dt.datetime(2007, 2, 14, 12, 0)
        expected_value = 'P1_KRR_w5e5+P2_KRR_w5e5+P1_GPS_w1.0+P2_GPS_w1.0_01.EXrf.snx'
        assert list(dict_date_to_filename.keys()) == [expected_key]
        assert dict_date_to_filename[expected_key].endswith(expected_value)

    def test_run_pipeline_sinex(self):
        """ Test the pipeline for sinex file input"""
        config = self.configuration
        with TemporaryDirectory() as td:
            config['mandatory_settings']['output_folder'] = td
            config['mandatory_settings']['input_folder'] = self.test_folder
            # pipeline needs to fail at the beginning of  the level 3 processing
            with pytest.raises(ValueError, match="Insufficient observations for fitting the harmonic signals"):
                run_pipeline(config_dict=config)
