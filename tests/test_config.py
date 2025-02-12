# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Tests for config of `os_l3_publication` package."""

import os
import shutil
import unittest
import pytest

from os_l3_publication.config import load_configuration, Config
from copy import deepcopy


class TestConfig(unittest.TestCase):
    root_path = None
    config_file = None
    configuration = None
    output_data_path = None

    @classmethod
    def setUp(cls) -> None:
        """
        Define the Class method SetUp.

        Raises
        ------
        OSError
            Failed to load the configuration json file.
        """
        cls.root_path = "./"
        if os.path.basename(os.getcwd()) == "tests":
            cls.root_path = "../"

        cls.config_file = os.path.abspath(f"{cls.root_path}tests/test_data/default_config.json")
        cls.configuration = load_configuration(path=cls.config_file)

        cls.configuration['default_settings']['output_folder'] = (
            os.path.abspath(os.path.join(cls.root_path, "tests/temp_results")))

        cls.output_data_path = cls.configuration['default_settings']['output_folder']

        try:
            if os.path.exists(cls.output_data_path):
                shutil.rmtree(cls.output_data_path)
            os.mkdir(cls.output_data_path)
        except OSError:
            print(f"Creation of test data output directory {cls.output_data_path} failed")
            raise

    @classmethod
    def tearDown(cls) -> None:
        """Define the Class method tearDown."""
        # delete test folder
        try:
            if os.path.exists(cls.output_data_path):
                shutil.rmtree(cls.output_data_path)
                print()
        except OSError:
            print("Deletion of the directory %s failed" % cls.output_data_path)
        else:
            print("Successfully deleted the directory %s" % cls.output_data_path)

    def testGrid(self):
        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['grid'] == "tests/test_data/grid_parameters_360x180.dat"

        # Test invalid value
        config['optional_settings']['grid'] = ""
        with pytest.raises(ValueError):
            Config(**config)

        # Test invalid content: wrong grid type
        config['optional_settings']['grid'] = "tests/test_data/invalid/grid_parameters_360x180_inv.dat"
        with pytest.raises(ValueError):
            Config(**config)

        # Test invalid content: missing key
        config['optional_settings']['grid'] = "tests/test_data/invalid/grid_parameters_360x180_inv_key.dat"
        with pytest.raises(ValueError):
            Config(**config)

    def testLoveNumbers(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['love_numbers'] == "tests/test_data/Load_Love2_CM.dat"

        # Test invalid value
        config['optional_settings']['love_numbers'] = ""
        with pytest.raises(ValueError):
            Config(**config)

        # Test invalid file type
        config['optional_settings']['love_numbers'] = "tests/test_data/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask.nc"
        with pytest.raises(ValueError):
            Config(**config)

    def testLowdegreeCoefficients(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['lowdegree_coefficients'] == "tests/test_data/GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0003.dat"

        # Test invalid value
        config['optional_settings']['lowdegree_coefficients'] = ""
        with pytest.raises(ValueError):
            Config(**config)

        # Test invalid file type
        config['optional_settings']['lowdegree_coefficients'] = "tests/test_data/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask.nc"
        with pytest.raises(ValueError):
            Config(**config)

    def testFilter(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['filter'] == ["DDK3"]

        # Test valid value
        config['optional_settings']['filter'] = ["DDK2", "VDK7"]
        instance = Config(**config)
        assert instance.optional_settings.filter == ["DDK2", "VDK7"]

        # Test all values
        config['optional_settings']['filter'] = ["DDK1", "DDK2","DDK3","DDK4","DDK5","DDK6","DDK7","DDK8", "VDK1", "VDK2","VDK3","VDK4","VDK5","VDK6","VDK7","VDK8"]
        instance = Config(**config)
        assert instance.optional_settings.filter == ["DDK1", "DDK2","DDK3","DDK4","DDK5","DDK6","DDK7","DDK8", "VDK1", "VDK2","VDK3","VDK4","VDK5","VDK6","VDK7","VDK8"]

        # Test empty value (or "None")
        config['optional_settings']['filter'] = []
        instance = Config(**config)
        assert instance.optional_settings.filter == ["DDK3"]

    def testGiaModel(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['gia_model'] == "Ice6G"

        # Test valid value
        config['optional_settings']['gia_model'] = None
        instance = Config(**config)
        assert instance.optional_settings.gia_model is None

    def testEarthquake(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['earthquake'] == ["2004","2010"]

        # Test valid value
        config['optional_settings']['earthquake'] = ["2011"]
        instance = Config(**config)
        assert instance.optional_settings.earthquake == ["2011"]

        # Test valid all values
        config['optional_settings']['earthquake'] = ["2011", "2010", "2004"]
        instance = Config(**config)
        assert instance.optional_settings.earthquake == ["2011", "2010", "2004"]

        # Test valid value None
        config['optional_settings']['earthquake'] = []
        instance = Config(**config)
        assert instance.optional_settings.earthquake is None

        # Test invalid value
        config['optional_settings']['earthquake'] = ["2017"]
        with pytest.raises(ValueError):
            Config(**config)

    def testTimeMean(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['time_mean'] == "2002-04"

        # Test valid value
        config['optional_settings']['time_mean'] = "2018-05"
        instance = Config(**config)
        assert instance.optional_settings.time_mean == "2018-05"

        # Test invalid value
        config['optional_settings']['time_mean'] = "13"
        with pytest.raises(ValueError):
            Config(**config)

        # Test invalid value
        config['optional_settings']['time_mean'] = "2024-12"
        with pytest.raises(ValueError):
            Config(**config)

        # Test invalid value
        config['optional_settings']['time_mean'] = "2002-03"
        with pytest.raises(ValueError):
            Config(**config)

    def testMaxDegree(self):
        """Test configuration for max_degree Parameter."""

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['max_degree'] == 96

        # Test valid value
        config['optional_settings']['max_degree'] = 55
        instance = Config(**config)
        assert instance.optional_settings.max_degree == 55

        # Test invalid value
        config['optional_settings']['max_degree'] = -10
        with pytest.raises(ValueError):
            Config(**config)

        # Test empty value (or "None")
        config['optional_settings']['max_degree'] = ""
        instance = Config(**config)
        assert instance.optional_settings.max_degree == 96

    def testDomain(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['domain'] == ["all"]

        # Test valid value
        config['optional_settings']['domain'] = ["greenland", "antarctica"]
        instance = Config(**config)
        assert instance.optional_settings.domain == ["greenland", "antarctica"]

        # Test valid value
        config['optional_settings']['domain'] = ["greenland", "antarctica", "land", "ocean"]
        instance = Config(**config)
        assert instance.optional_settings.domain == ["greenland", "antarctica", "land", "ocean"]

        # Test valid value
        config['optional_settings']['domain'] = ["all", "land", "ocean"]
        instance = Config(**config)
        assert instance.optional_settings.domain == ["all"]

        # Test valid value
        config['optional_settings']['domain'] = []
        instance = Config(**config)
        assert instance.optional_settings.domain == ["all"]

        # Test invalid value
        config['optional_settings']['domain'] = ["forest"]
        with pytest.raises(ValueError):
            Config(**config)

    def testLandOceanMask(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['land_ocean_mask'] == "tests/test_data/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask.nc"

        # Test invalid value: wrong file type
        config['optional_settings']['land_ocean_mask'] = "tests/test_data/GRAVIS-2B_GFZOP_GEOCENTER_0003.dat"
        with pytest.raises(ValueError):
            Config(**config)

    def testReferenceSurface(self):

        config = deepcopy(self.configuration)

        # Test default value
        assert config['optional_settings']['reference_surface'] == "ellipsoidal"

        # Test valid value
        config['optional_settings']['reference_surface'] = "spherical"
        instance = Config(**config)
        assert instance.optional_settings.reference_surface == "spherical"

        # Test valid value: set to default
        config['optional_settings']['reference_surface'] = ""
        instance = Config(**config)
        assert instance.optional_settings.reference_surface == "ellipsoidal"

        # Test invalid value
        config['optional_settings']['reference_surface'] = ["cubic"]
        with pytest.raises(ValueError):
            Config(**config)
