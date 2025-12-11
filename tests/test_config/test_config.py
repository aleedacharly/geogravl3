# # SPDX-License-Identifier: GPL-3.0-or-later
# # FileType: SOURCE
# # SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# # SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
# """Tests for config of `geogravL3` package."""

# import os
# import shutil
# import unittest
# from copy import deepcopy
# import pytest

# from geogravl3.config import Config
# from geogravl3.config.json_config import load_json_configuration
# from .. import path_testdata, path_resources, path_temp_results


# class TestConfig(unittest.TestCase):
#     """Test the Config class."""

#     config_file = None
#     config_file_minimum = None
#     configuration = None
#     configuration_minimum = None
#     output_data_path = None

#     @classmethod
#     def setUp(cls) -> None:
#         """
#         Define the Class method SetUp.

#         Raises
#         ------
#         OSError
#             Failed to load the configuration json file.
#         """
#         cls.test_folder = os.path.join(path_testdata, "config_testdata")

#         cls.config_file = os.path.join(path_testdata, "default_config.json")
#         cls.configuration = load_json_configuration(path=cls.config_file)

#         cls.config_file_minimum = os.path.join(cls.test_folder, "minimum_config.json")
#         cls.configuration_minimum = load_json_configuration(path=cls.config_file_minimum)

#         cls.configuration['mandatory_settings']['output_folder'] = path_temp_results
#         cls.output_data_path = cls.configuration['mandatory_settings']['output_folder']

#         try:
#             if os.path.exists(cls.output_data_path):
#                 shutil.rmtree(cls.output_data_path)
#             os.mkdir(cls.output_data_path)
#         except OSError:
#             print(f"Creation of test data output directory {cls.output_data_path} failed")
#             raise

#     @classmethod
#     def tearDown(cls) -> None:
#         """Define the Class method tearDown."""
#         # delete test folder
#         try:
#             if os.path.exists(cls.output_data_path):
#                 shutil.rmtree(cls.output_data_path)
#                 print()
#         except OSError:
#             print("Deletion of the directory %s failed" % cls.output_data_path)
#         else:
#             print("Successfully deleted the directory %s" % cls.output_data_path)

#     def test_inputfolder(self):
#         " Test if the validation of the input folder is correct"
#         config = deepcopy(self.configuration)
#         input_folder = os.path.join(path_testdata, "io_testdata/GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered")
#         assert config['mandatory_settings']["input_folder"] == input_folder
#         config['mandatory_settings']["input_folder"] = os.path.join(path_testdata, "processing_testdata")
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_grid(self):
#         """
#         Test the validation and default handling of the 'grid' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'grid' points to `"resources/grid/grid_parameters_360x180.dat"`.
#         2. An empty value for 'grid' raises a `ValueError`.
#         3. A grid file with an invalid grid type raises a `ValueError`.
#         4. A grid file with missing required keys raises a `ValueError`.
#         5. 'grid' missing in minimum_config, default set to `"resources/grid/grid_parameters_360x180.dat"`.

#         Test Cases:
#             - **Default value check**: Verifies that the default value of 'grid' points to the correct
#                 grid definition file.
#             - **Empty value check**: Ensures that an empty string for 'grid' raises a `ValueError`.
#             - **Invalid grid type check**: Ensures that a grid file with an incorrect grid type raises a `ValueError`.
#             - **Missing key check**: Ensures that a grid file missing required keys raises a `ValueError`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['grid'] == os.path.join(path_resources,
#                                                                    "grid", "grid_parameters_360x180.dat")

#         # Test invalid value
#         config['optional_settings']['grid'] = ""
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid content: wrong grid type
#         config['optional_settings']['grid'] = (
#             os.path.join(self.test_folder, "grid_parameters_360x180_inv.dat"))
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid content: missing key
#         config['optional_settings']['grid'] = (
#             os.path.join(self.test_folder, "grid_parameters_360x180_inv_key.dat"))
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert (config_minimum['optional_settings']['grid'] ==
#                 os.path.join(path_resources, "grid", "grid_parameters_360x180.dat"))

#     def test_love_numbers(self):
#         """
#         Test the validation and default handling of the 'love_numbers' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'love_numbers' is correctly set to
#            `"tests/data/Load_Love2_CF.dat"`.
#         2. An empty value for 'love_numbers' raises a `ValueError`.
#         3. None string value for 'love_numbers' raises a `ValueError`.
#         4. A file path with an incorrect extension (not `.dat`) raises a `ValueError`.
#         5. File does not exist at the path raises  a `ValueError`.
#         6. 'love_numbers' missing in minimum_config, default set to `"tests/data/Load_Love2_CF.dat"`.

#         Test Cases:
#             - **Default value check**: Verifies that the default value of 'love_numbers'
#             points to the correct file path.
#             - **Empty value check**: Ensures that an empty string for 'love_numbers' raises a `ValueError`.
#             - **Invalid value check**: Ensures that a non string for 'love_numbers' raises a `ValueError`.
#             - **Invalid file type check**: Ensures that a file path with an invalid extension (e.g., `.nc`)
#             raises a `ValueError`.
#             - **Invalid file path**: Ensures that a non-existing file raises a 'ValueError'
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set

#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['love_numbers'] == os.path.join(path_resources, "love", "Load_Love2_CF.dat")

#         # Test invalid value
#         config['optional_settings']['love_numbers'] = ""
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid value
#         config['optional_settings']['love_numbers'] = 1235
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid file type
#         config['optional_settings']['love_numbers'] = \
#             os.path.join(self.test_folder, "test.nc")
#         with pytest.raises(ValueError) as excinfo:
#             Config(**config)
#         assert "love_numbers must point to a file with a '.dat' extension." in str(excinfo.value)

#         # File does not exist at given location
#         config['optional_settings']['love_numbers'] = \
#             os.path.join(path_resources, "Load_Love2_CF.dat")
#         with pytest.raises(ValueError) as excinfo:
#             Config(**config)
#         assert "love_numbers file does not exist at the provided path:" in str(excinfo.value)

#         # Test default setting
#         assert (config_minimum['optional_settings']['love_numbers'] ==
#                 os.path.join(path_resources, "love", "Load_Love2_CF.dat"))

#     def test_lowdegree_coefficients(self):
#         """
#         Test the validation and default handling of the 'lowdegree_coefficients' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'lowdegree_coefficients' is correctly set to
#            `"tests/data/GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0003.dat"`.
#         2. None returns none
#         2. An empty value for 'lowdegree_coefficients' raises a `ValueError`.
#         3. A non string for 'lowdegree_coefficients' raises a `ValueError`.
#         4. A file path with an incorrect extension (not `.dat`) raises a `ValueError`.
#         5. File does not exist at the path raises  a `ValueError`.
#         6. 'lowdegree_coefficients' missing in minimum_config, default set to `None`.

#         Test Cases:
#             - **Default value check**: Verifies that the default value of 'lowdegree_coefficients' is the
#                 correct file path.
#             - **Empty value check**: Ensures that an empty string for 'lowdegree_coefficients' raises a `ValueError`.
#             - **Invalid file type check**: Verifies that a file path with an incorrect extension (e.g., `.nc`)
#                 raises a `ValueError`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert (config['optional_settings']['lowdegree_coefficients'] ==
#                 os.path.join(self.test_folder, "GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0004.dat"))

#         # Test Nones
#         config['optional_settings']['lowdegree_coefficients'] = None
#         instance = Config(**config)
#         assert instance.optional_settings.lowdegree_coefficients is None

#         config['optional_settings']['lowdegree_coefficients'] = "none"
#         instance = Config(**config)
#         assert instance.optional_settings.lowdegree_coefficients is None

#         # Test invalid value
#         config['optional_settings']['lowdegree_coefficients'] = ""
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test type
#         config['optional_settings']['lowdegree_coefficients'] = 1234
#         with pytest.raises(ValueError):
#             Config(**config)

#         # File does not exist at given location
#         config['optional_settings']['lowdegree_coefficients'] = (
#             os.path.abspath(os.path.join(self.test_folder, "..", "GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0003.dat")))
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid file type
#         config['optional_settings']['lowdegree_coefficients'] = \
#             os.path.join(self.test_folder, "test.nc")
#         with pytest.raises(ValueError) as excinfo:
#             Config(**config)
#         assert "lowdegree_coefficients must point to a file with a '.dat' extension." in str(excinfo.value)

#         # Test default setting
#         assert config_minimum['optional_settings']['lowdegree_coefficients'] is None

#     def test_filter(self):
#         """
#         Test the validation and default handling of the 'filter' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'filter' is correctly set to `["DDK3"]`.
#         2. None returns none
#         3. A valid list of filter values such as ["DDK2", "VDK7"] is accepted.
#         4. A list with all valid DDK and VDK values (1-8) is accepted.
#         5. A list with a valid GaussXXX value (e.g. ["Gauss15"]) is accepted.
#         6. An empty list results in None.
#         7. A list containing only "None" (case-insensitive) results in None.
#         8. Combining "None" with any other valid value raises a ValueError.
#         9. Wrong inputs lead to ValueErrors
#         10. 'filter' missing in minimum_config, default set to `None`.

#         Test Cases:
#             - **Default value check**: Verifies that the default value of 'filter' is correct
#             - **Shape check**: Verifies that a list of values is accepted
#             - **Value check 1**: Verifies that only valid values for DDK and VDK are accepted
#             - **Value check 2**: Verifies that only valid values for Gaussian filter are accepted
#             - **Empty value check 1**: Ensures that an empty list for 'filter' results in None.
#             - **Empty value check 2**: Ensures that a list of 'None's for 'filter' results in None.
#             - **Invalid value check1**: Verifies that a list of valid entries and None raises a `ValueError`.
#             - **Invalid value check2**: Verifies that an invalid entry raises a `ValueError`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#             - **Non-list input**: If the input is not a list it raises ValueError.
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['filter'] == ["DDK3"]

#         # Test Nones
#         config['optional_settings']['filter'] = None
#         instance = Config(**config)
#         assert instance.optional_settings.filter is None

#         # Test valid values list
#         config['optional_settings']['filter'] = ["DDK2"]
#         instance = Config(**config)
#         assert instance.optional_settings.filter == ["DDK2"]

#         # Test all valid DDK and VDK values
#         config['optional_settings']['filter'] = [
#             "DDK1", "DDK2", "DDK3", "DDK4", "DDK5", "DDK6", "DDK7", "DDK8",
#         ]
#         instance = Config(**config)
#         expected_ddk = [
#             "DDK1", "DDK2", "DDK3", "DDK4", "DDK5", "DDK6", "DDK7", "DDK8"
#         ]
#         assert instance.optional_settings.filter == expected_ddk

#         config['optional_settings']['filter'] = [
#             "VDK1", "VDK2", "VDK3", "VDK4", "VDK5", "VDK6", "VDK7", "VDK8"
#         ]
#         with pytest.raises(ValueError, match="Value error, VDK Filter has been set but no SINEX file is "):
#             Config(**config)

#         # Test GaussXXX
#         config['optional_settings']['filter'] = ["Gauss15"]
#         instance = Config(**config)
#         assert instance.optional_settings.filter == ["Gauss15"]

#         # Test combination of all filter types
#         config['optional_settings']['filter'] = ["Gauss142", "DDK8"]
#         instance = Config(**config)
#         assert instance.optional_settings.filter == ["Gauss142", "DDK8"]

#         # Empty List Check
#         config['optional_settings']['filter'] = []
#         instance = Config(**config)
#         assert instance.optional_settings.filter is None

#         # "None" List Check
#         config['optional_settings']['filter'] = ["None"]
#         instance = Config(**config)
#         assert instance.optional_settings.filter is None

#         # Combining "None" with another value should raise a ValueError.
#         config['optional_settings']['filter'] = ["None", "DDK3"]
#         with pytest.raises(ValueError) as excinfo:
#             Config(**config)
#         assert "'None' cannot be combined with other filter selections" in str(excinfo.value)

#         config['optional_settings']['filter'] = ["DDK17"]
#         with pytest.raises(ValueError) as excinfo:
#             Config(**config)
#         assert "Invalid filter value" in str(excinfo.value)

#         config['optional_settings']['filter'] = ["Gauss"]
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert config_minimum['optional_settings']['filter'] is None

#         # Test non-list input: should raise ValueError
#         config['optional_settings']['filter'] = "DDK3"
#         with pytest.raises(ValueError) as excinfo:
#             Config(**config)
#         assert "filter must be provided as a list" in str(excinfo.value)

#     def test_gia_model(self):
#         """
#         Test the validation and default handling of the 'gia_model' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'gia_model' is correctly set to "Ice6G".
#         2. A `None` value for 'gia_model' is properly handled and results in `None`.
#         3. 'gia_model' missing in minimum_config, default set to `None`.

#         Test Cases:
#             - **Default value check**: Verifies that the default value of 'gia_model' is set to `"Ice6G"`.
#             - **Valid value check**: Ensures that when 'gia_model' is set to `None`, it correctly results in `None`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert (config['optional_settings']['gia_model'] ==
#                 os.path.join(path_resources, "gia", "ICE-6G_D-STOKES_GraceApprox.gfc_2000_01_01.gfc"))

#         # Test valid value
#         config['optional_settings']['gia_model'] = None
#         instance = Config(**config)
#         assert instance.optional_settings.gia_model is None

#         # Test default setting
#         assert config_minimum['optional_settings']['gia_model'] is None

#     def test_earthquake(self):
#         """
#         Test the validation and default handling of the 'earthquake' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'earthquake' is correctly set to ["2004", "2010"].
#         2. Valid 'earthquake' values, representing years, are accepted and correctly assigned.
#         3. An empty list for 'earthquake' results in `None`, indicating no earthquake years.
#         4. Invalid earthquake years, not in the allowed set, trigger a `ValueError`.
#         5. 'earthquake' missing in minimum_config, default set to `None`.


#         Test Cases:
#             - **Default value check**: Verifies that the default 'earthquake' values are set to `["2004", "2010"]`.
#             - **Valid value check**: Ensures that valid earthquake years like `"2011"` are correctly processed
#             and accepted.
#             - **Multiple valid years check**: Ensures that multiple valid earthquake years, such as
#             `["2011", "2010", "2004"]`, are accepted.
#             - **Empty list check**: Verifies that an empty list for 'earthquake' sets the value to `None`.
#             - **Invalid value check**: Ensures that an invalid earthquake year, like `"2017"`, raises a `ValueError`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['earthquake'] == ["2004", "2010", "2011"]

#         # Test valid value
#         config['optional_settings']['earthquake'] = ["2011"]
#         instance = Config(**config)
#         assert instance.optional_settings.earthquake == ["2011"]

#         # Test valid all values
#         config['optional_settings']['earthquake'] = ["2011", "2010", "2004"]
#         instance = Config(**config)
#         assert instance.optional_settings.earthquake == ["2011", "2010", "2004"]

#         # Test valid value None
#         config['optional_settings']['earthquake'] = []
#         instance = Config(**config)
#         assert instance.optional_settings.earthquake is None

#         # Test invalid value
#         config['optional_settings']['earthquake'] = ["2017"]
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid value
#         config['optional_settings']['earthquake'] = 2017
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert config_minimum['optional_settings']['earthquake'] is None

#     def test_timemean(self):
#         """
#         Test the validation and default handling of the 'time_mean' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'time_mean' is correctly set to "2002/04".
#         2. Valid 'time_mean' values, in the format YYYY/MM and YYYY/MM-YYYY/MM, are accepted.
#         3. Invalid 'time_mean' values, including incorrect formats and out-of-range dates, trigger a `ValueError`.
#         4. 'time_mean' missing in minimum_config, default set to "2002/04-2020/03".


#         Test Cases:
#             - **Default value check**: Verifies that the default 'time_mean' is set to `"2002/04"`.
#             - **Valid value check**: Ensures that a valid 'time_mean', such as `"2018/05"` and `"2016/11-2018/02"`,
#             are correctly processed and accepted.
#             - **Invalid format check**: Ensures that a 'time_mean' value with an invalid format, like `"13"`,
#             triggers a `ValueError`.
#             - **Out-of-range year check**: Verifies that a 'time_mean' value with a year outside the valid range,
#             like `"2024/12"`, raises a `ValueError`.
#             - **Out-of-range month check**: Ensures that a 'time_mean' value with an invalid month, such as
#             `"2002/03"`, raises a `ValueError`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['time_mean'] == "2002/04-2020/03"

#         # Test valid value
#         config['optional_settings']['time_mean'] = "2018/05"
#         instance = Config(**config)
#         assert instance.optional_settings.time_mean == "2018/05"

#         # Test valid value
#         config['optional_settings']['time_mean'] = "2016/11-2018/02"
#         instance = Config(**config)
#         assert instance.optional_settings.time_mean == "2016/11-2018/02"

#         # Test invalid value
#         config['optional_settings']['time_mean'] = "13"
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid value
#         config['optional_settings']['time_mean'] = "3000/12"
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid value
#         config['optional_settings']['time_mean'] = "2002/03"
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid value
#         config['optional_settings']['time_mean'] = "2002/04-3000/01"
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid value
#         config['optional_settings']['time_mean'] = "2000/04-2020/01"
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert config_minimum['optional_settings']['time_mean'] == "2002/04-2020/03"

#         # Test invalid range: start is after end
#         config['optional_settings']['time_mean'] = "2020/05-2018/02"
#         with pytest.raises(ValueError, match="start of the time range must be earlier"):
#             Config(**config)

#     def test_max_degree(self):
#         """
#         Test the validation and default handling of the 'max_degree' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'max_degree' is correctly set to 96.
#         2. Valid values for 'max_degree' are correctly processed and accepted.
#         3. Invalid values for 'max_degree', such as negative numbers, raise a `ValueError`.
#         4. An empty or "None" value is correctly handled by reverting to the default value of 96.
#         5. 'max_degree' missing in minimum_config, default set to "96".


#         Test Cases:
#             - **Default value check**: Verifies that the default 'max_degree' is set to `96`.
#             - **Valid value check**: Ensures that setting 'max_degree' to a valid positive integer, such as `55`,
#               is accepted and correctly set.
#             - **Invalid value check**: Ensures that setting 'max_degree' to a negative integer triggers a `ValueError`.
#             - **Empty value check**: Verifies that an empty string (or "None") for 'max_degree' defaults back to `96`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['max_degree'] == 96

#         # Test valid value
#         config['optional_settings']['max_degree'] = 55
#         instance = Config(**config)
#         assert instance.optional_settings.max_degree == 55

#         # Test invalid value
#         config['optional_settings']['max_degree'] = -10
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test empty value (or "None")
#         config['optional_settings']['max_degree'] = ""
#         instance = Config(**config)
#         assert instance.optional_settings.max_degree == 96

#         # Test default setting
#         assert config_minimum['optional_settings']['max_degree'] == 96

#     def test_domain(self):
#         """
#         Test the validation and default handling of the 'domain' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'domain' is correctly set to ["all"].
#         2. Valid domain values, including individual domains and combinations of allowed domains,
#            are accepted and processed correctly.
#         3. The 'domain' field is normalized to a single valid value when conflicting values like "all"
#            are included.
#         4. Invalid domain values trigger a `ValueError`.
#         5. 'domain' missing in minimum_config, default set to "all".

#         Test Cases:
#             - **Default value check**: Ensures that the default 'domain' is set to `["all"]`.
#             - **Valid values check**: Verifies that various combinations of valid domains such as
#               ["greenland", "antarctica"], ["land", "ocean"], and others are correctly processed.
#             - **Normalization of conflicting values**: Checks that if "all" is included in the domain list,
#               the resulting value is `["all"]`, regardless of other domain entries.
#             - **Empty domain check**: Verifies that an empty domain list defaults to `["all"]`.
#             - **Invalid domain check**: Ensures that if an invalid domain (e.g., "forest") is provided,
#               a `ValueError` is raised.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['domain'] == ["land", "ocean", "greenland"]

#         # Test valid value
#         config['optional_settings']['domain'] = ["greenland", "antarctica"]
#         instance = Config(**config)
#         assert instance.optional_settings.domain == ["greenland", "antarctica"]

#         # Test valid value
#         config['optional_settings']['domain'] = ["greenland", "antarctica", "land", "ocean", "ice"]
#         instance = Config(**config)
#         assert instance.optional_settings.domain == ["greenland", "antarctica", "land", "ocean", "ice"]

#         # Test valid value
#         config['optional_settings']['domain'] = []
#         instance = Config(**config)
#         assert instance.optional_settings.domain == ["all"]

#         # Test invalid value
#         config['optional_settings']['domain'] = ["forest"]
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert config_minimum['optional_settings']['domain'] == ["all"]

#     def test_land_ocean_mask(self):
#         """
#         Test the validation and default handling of the 'land_ocean_mask' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'land_ocean_mask' is correctly set to the expected file path.
#         2. An invalid file type (e.g., a non-NC file) for 'land_ocean_mask' raises a ValueError.
#         3. 'land_ocean_mask' missing in minimum_config, default set to
#             "resources/masks/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc".

#         Test Cases:
#             - **Default value check**: Ensures that the default 'land_ocean_mask' is set to the expected
#               file path pointing to a '.nc' file.
#             - **Invalid file type check**: Verifies that if an invalid file type (e.g., a '.dat' file) is provided
#               for 'land_ocean_mask', a `ValueError` is raised.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert (config['optional_settings']['land_ocean_mask'] ==
#                 os.path.join(path_resources, "masks",
#                              "Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc"))

#         # Test invalid value: wrong file type
#         config['optional_settings']['land_ocean_mask'] = \
#             os.path.join(self.test_folder, "test.dat")
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert (config_minimum['optional_settings']['land_ocean_mask'] ==
#                 os.path.join(path_resources, "masks",
#                              "Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc"))

#         # Test invalid value: empty string
#         config['optional_settings']['land_ocean_mask'] = "   "
#         with pytest.raises(ValueError, match="land_ocean_mask cannot be an empty string"):
#             Config(**config)

#     def test_ice_mask(self):
#         """
#         Test the validation and default handling of the 'land_ice_mask' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'land_ice_mask' is correctly set to the expected file path.
#         2. An invalid file type (e.g., a non-NC file) for 'land_ice_mask' raises a ValueError.
#         3. 'land_ice_mask' missing in minimum_config, default set to "None".

#         Test Cases:
#             - **Default value check**: Ensures that the default 'land_ice_mask' is set to the expected
#               file path pointing to a '.nc' file.
#             - **Invalid file type check**: Verifies that if an invalid file type (e.g., a '.dat' file) is provided
#               for 'land_ice_mask', a `ValueError` is raised.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert (config['optional_settings']['land_ice_mask'] ==
#                 os.path.join(path_resources, "masks", "ice_mask.nc"))

#         # Test invalid value: wrong file type
#         config['optional_settings']['land_ice_mask'] = os.path.join(self.test_folder, "test.dat")
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert config_minimum['optional_settings']['land_ice_mask'] is None

#     def test_reference_surface(self):
#         """
#         Test the validation and default handling of the 'reference_surface' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'reference_surface' is correctly set to 'ellipsoidal'.
#         2. The 'reference_surface' can be correctly set to a valid value ('spherical').
#         3. An empty value for 'reference_surface' is treated as the default ('ellipsoidal').
#         4. An invalid value for 'reference_surface' (e.g., a list or unsupported string) raises a ValueError.
#         5. 'reference_surface' missing in minimum_config, default set to 'ellipsoidal'.

#         Test Cases:
#             - **Default value check**: Ensures that the default 'reference_surface' value is 'ellipsoidal'
#               when no value is provided.
#             - **Valid value assignment**: Tests that 'reference_surface' can be set to 'spherical'.
#             - **Empty string check**: Verifies that an empty string for 'reference_surface' defaults to 'ellipsoidal'.
#             - **Invalid value check**: Ensures that assigning an invalid value (e.g., 'cubic') raises a `ValueError`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['reference_surface'] == "ellipsoidal"

#         # Test valid value
#         config['optional_settings']['reference_surface'] = "spherical"
#         instance = Config(**config)
#         assert instance.optional_settings.reference_surface == "spherical"

#         # Test valid value: set to default
#         config['optional_settings']['reference_surface'] = ""
#         instance = Config(**config)
#         assert instance.optional_settings.reference_surface == "ellipsoidal"

#         # Test invalid value
#         config['optional_settings']['reference_surface'] = ["cubic"]
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert config_minimum['optional_settings']['reference_surface'] == "ellipsoidal"

#     def test_logging_level(self):
#         """
#         Test the validation and default handling of the 'logging_level' field in the configuration settings.

#         This test ensures that:
#         1. The default value of 'logging_level' is correctly set to 'INFO'.
#         2. The 'logging_level' can be correctly set to a valid value ('DEBUG').
#         3. An empty value for 'logging_level' raises a ValueError.
#         4. An invalid value for 'logging_level' (e.g., a list or unsupported string) raises a ValueError.
#         5. 'logging_level' missing in minimum_config, default set to 'INFO'.

#         Test Cases:
#             - **Default value check**: Ensures that the default 'reference_surface' value is 'ellipsoidal'
#               when no value is provided.
#             - **Valid value assignment**: Tests that 'reference_surface' can be set to 'spherical'.
#             - **Empty string check**: Verifies that an empty string for 'reference_surface' defaults to 'ellipsoidal'.
#             - **Invalid value check**: Ensures that assigning an invalid value (e.g., 'cubic') raises a `ValueError`.
#             - **Missing settings check**: Verifies that in case of omitted setting correct default value is set
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test default value
#         assert config['optional_settings']['logging_level'] == "INFO"

#         # Test valid value
#         config['optional_settings']['logging_level'] = "DEBUG"
#         instance = Config(**config)
#         assert instance.optional_settings.logging_level == "DEBUG"

#         # Test invalid value
#         config['optional_settings']['logging_level'] = ""
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test invalid value
#         config['optional_settings']['logging_level'] = ["HI"]
#         with pytest.raises(ValueError):
#             Config(**config)

#         # Test default setting
#         assert config_minimum['optional_settings']['logging_level'] == "INFO"

#     def test_s2_flag(self):
#         """
#         Test the validation and default handling of the 'remove_s2_aliased_signal' field in the configuration settings.
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test valid value
#         assert config['optional_settings']['remove_s2_aliased_signal'] is True
#         instance = Config(**config)
#         assert instance.optional_settings.remove_s2_aliased_signal is True

#         config['optional_settings']['remove_s2_aliased_signal'] = "n"
#         instance = Config(**config)
#         assert instance.optional_settings.remove_s2_aliased_signal is False

#         # Test default value
#         config['optional_settings']['remove_s2_aliased_signal'] = None
#         instance = Config(**config)
#         assert instance.optional_settings.remove_s2_aliased_signal

#         # Test default setting
#         assert config_minimum['optional_settings']['remove_s2_aliased_signal'] is False

#         # Test invalid value
#         config['optional_settings']['remove_s2_aliased_signal'] = ["HI"]
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_deg1_flag(self):
#         """
#         Test the validation and default handling of the 'insert_geocenter_motion' field in the configuration settings.
#         """
#         config = deepcopy(self.configuration)
#         config_minimum = deepcopy(self.configuration_minimum)

#         # Test valid value
#         assert config['optional_settings']['insert_geocenter_motion'] is True
#         instance = Config(**config)
#         assert instance.optional_settings.insert_geocenter_motion is True

#         config['optional_settings']['insert_geocenter_motion'] = "n"
#         instance = Config(**config)
#         assert instance.optional_settings.insert_geocenter_motion is False

#         # Test default value
#         config['optional_settings']['insert_geocenter_motion'] = None
#         instance = Config(**config)
#         assert instance.optional_settings.insert_geocenter_motion

#         # Test default setting
#         assert config_minimum['optional_settings']['remove_s2_aliased_signal'] is False

#         # Test invalid value
#         config['optional_settings']['insert_geocenter_motion'] = ["HI"]
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_region_geojson(self):
#         """ Test the validation of the geojsons for mean time series"""
#         config = deepcopy(self.configuration)
#         assert (config['optional_settings']['region_land_geojson'] == os.path.join(path_resources, "regions",
#                                                                                    "river_basins.geojson"))
#         assert (config['optional_settings']['region_ocean_geojson'] == os.path.join(path_resources, "regions",
#                                                                                     "ocean_regions.geojson"))
#         config['optional_settings']['region_land_geojson'] = 'none'
#         config['optional_settings']['region_ocean_geojson'] = 'none'
#         instance = Config(**config)
#         assert instance.optional_settings.region_ocean_geojson is None
#         assert instance.optional_settings.region_land_geojson is None

#         config_minimum = deepcopy(self.configuration_minimum)

#         assert config_minimum['optional_settings']['region_land_geojson'] is None
#         assert config_minimum['optional_settings']['region_ocean_geojson'] is None

#     def test_ice_kernel_dependency(self):
#         """
#         Tests the sensitivity kernel dependency of the configuration settings.

#         This method verifies that the 'sensitivity_kernel' configuration behaves as expected
#         under various conditions. It ensures that default, valid, and invalid values are
#         handled appropriately.

#         Raises
#         ------
#         ValueError
#             If no 'sensitivity_kernel' is provided but ice domain is used.
#         """
#         config = deepcopy(self.configuration)

#         # Test default value
#         assert (config['optional_settings']['sensitivity_kernel_greenland'] ==
#                 os.path.join(path_resources, "Sensitivity_Kernels", "Eta_and_grid_information_GIS.nc"))

#         # Test default value
#         assert (config['optional_settings']['sensitivity_kernel_antarctica'] ==
#                 os.path.join(path_resources, "Sensitivity_Kernels", "Eta_and_grid_information_AIS.nc"))

#         # Test valid value
#         config['optional_settings']['domain'] = ["antarctica"]
#         Config(**config)

#         # Test invalid value
#         config['optional_settings']['domain'] = ["greenland"]
#         config['optional_settings']['sensitivity_kernel_greenland'] = None
#         with pytest.raises(ValueError):
#             Config(**config)

#         config['optional_settings']['domain'] = ["antarctica"]
#         config['optional_settings']['sensitivity_kernel_antarctica'] = None
#         with pytest.raises(ValueError):
#             Config(**config)

#         config['optional_settings']['domain'] = ["ice"]
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_dependency_spatial_resolution(self):
#         """
#         Tests the spatial resolution kernel dependency of the configuration settings.

#         Raises
#         ------
#         ValueError
#             If masks and grid definition do not match.
#         """

#         config = deepcopy(self.configuration)
#         config['optional_settings']['grid'] = os.path.join(self.test_folder, "grid_parameters_720x360.dat")
#         with pytest.raises(ValueError):
#             Config(**config)

#         config['optional_settings']['grid'] = os.path.join(path_resources, "grid_parameters_360x180.dat")
#         config['optional_settings']['land_ocean_mask'] = (
#             os.path.join(self.test_folder, "Land_Ocean_mask_fraction_0.5deg_based_on_ESA_150m_land_ocean_mask.nc"))
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_dependency_max_n_gia(self):
#         """
#         Tests the dependency of the max degree of the configuration settings and the gia model.

#         Raises
#         ------
#         ValueError
#             If max degree of config larger than max degree of gia model.
#         """
#         config = deepcopy(self.configuration)
#         config['optional_settings']['max_degree'] = 300
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_dependency_len_low_degree_file(self):
#         config = deepcopy(self.configuration)
#         config['optional_settings']['lowdegree_coefficients'] = (
#             os.path.join(self.test_folder,
#                          "GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0003_invalid.dat"))
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_dependency_inputfiletype_vdkfilter(self):
#         config = deepcopy(self.configuration)
#         config['optional_settings']['filter'] = ["VDK3"]
#         with pytest.raises(ValueError):
#             Config(**config)

#     def test_l2b_config_defaults(self):
#         # A valid input folder containing .gfc test files
#         input_folder = os.path.join(path_testdata, "gfc_input")
#         output_folder = "/tmp"

#         cfg = Config(
#             mandatory_settings={
#                 "input_folder": input_folder,
#                 "output_folder": output_folder,
#             },
#             optional_settings={}
#         )

#         # Check that NEW L2B flags correctly exist and have defaults
#         assert cfg.optional_settings.read_l2b_output is False
#         assert cfg.optional_settings.write_l2b_output is False
#         assert cfg.optional_settings.l2b_input_file is None
#         assert cfg.optional_settings.l2b_output_file is None
#         assert cfg.optional_settings.write_output is False
#         assert cfg.optional_settings.read_output is False
