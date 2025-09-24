.. _config:

Config
=====

Config File
***********

To use this configuration loader in a project::

    import os
    import json
    from os_l3_publication.config import load_configuration, Config

    config_file = os.path.abspath("../tests/data/config.json")
    config = load_configuration(path=config_file)


*Note:*

The configuration is strictly validated using Pydantic models. Invalid or missing settings will raise clear error messages.

----

Command line utilities
**********************

Currently, this package does not provide a dedicated CLI. Use the Python API for loading and validating the configuration JSON.

Input Configuration
*******************

The package expects a configuration file in ``json`` format. A valid configuration might look like the following:

.. code-block:: json

    {
    "default_settings": {
        "input_folder":  "tests/test_data/GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered",
        "output_folder": "tests/output"
    },
    "optional_settings": {
        "grid": "resources/grid/grid_parameters_360x180.dat",
        "love_numbers": "resources/love/Load_Love2_CF.dat",
        "lowdegree_coefficients": "tests/test_data/GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0003.dat",
        "filter": ["DDK3"],
        "gia_model": "resources/gia/ICE-6G_D-STOKES_GraceApprox.sh.nc",
        "earthquake": ["2004","2010"],
        "time_mean": "2002/04-2020/03",
        "max_degree": 96,
        "domain": ["all"],
        "land_ocean_mask": "resources/masks/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc",
        "land_ice_mask" : "resources/masks/ice_mask.nc",
        "logging_level": "INFO"
    }
}

Parameter Descriptions
======================

Default Settings
-----------------

.. list-table::
    :header-rows: 1

    * - Parameter
      - Description
      - Examples
    * - ``input_folder``
      - Folder containing input data files (e.g., SH coefficients). Must contain at least one ``.gfc`` file.
      - ``"input_folder": "data/input/"``
    * - ``output_folder``
      - Folder where all output data will be saved.
      - ``"output_folder": "data/output/"``

Optional Settings
------------------

.. list-table::
    :header-rows: 1

    * - Parameter
      - Description
      - Examples
    * - ``grid``
      - Path to the grid definition file. Must include keys: xsize, ysize, xfirst, yfirst, xinc, yinc. Only 'lonlat' grids are supported.
      - ``"grid": "resources/grid/grid_parameters_360x180.dat"``
    * - ``love_numbers``
      - Path to Love numbers file. Must be a valid `.dat` file.
      - ``"love_numbers": "resources/love/Load_Love2_CF.dat"``
    * - ``lowdegree_coefficients``
      - Optional path to low-degree coefficients `.dat` file. Set to null to ignore.
      - ``"lowdegree_coefficients": null``
    * - ``filter``
      - List of filters to apply. Allowed patterns: DDK1-8, VDK1-8, Gauss<positive integer>. Use null or empty list for no filter.
      - ``"filter": ["DDK1", "VDK3", "Gauss10"]``
    * - ``gia_model``
      - Optional path to GIA model `.nc` file. Set to null to skip correction.
      - ``"gia_model": null``
    * - ``earthquake``
      - List of earthquakes to include. Allowed values: 2004, 2010, 2011. Null for none.
      - ``"earthquake": ["2004", "2010"]``
    * - ``time_mean``
      - Single month (`YYYY/MM`) or range (`YYYY/MM-YYYY/MM`) to process. Default: `"2002/04-2020/03"`.
      - ``"time_mean": "2002/04-2020/03"``
    * - ``max_degree``
      - Maximum spherical harmonic degree. Must be positive integer. Default: 96.
      - ``"max_degree": 96``
    * - ``domain``
      - Domains to process. Allowed: "land", "ocean", "ice", "greenland", "antarctica", or "all". Default: "all".
      - ``"domain": ["all"]``
    * - ``land_ocean_mask``
      - Path to land-ocean mask `.nc` file. Default provided by package.
      - ``"land_ocean_mask": "resources/masks/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc"``
    * - ``land_ice_mask``
      - Path to land-ice mask `.nc` file for Greenland/Antarctica. Null to skip.
      - ``"land_ice_mask": null``
    * - ``reference_surface``
      - Reference surface for computations. Allowed: `"ellipsoidal"`, `"spherical"`.
      - ``"reference_surface": "ellipsoidal"``
    * - ``logging_level``
      - Logging level. Allowed: DEBUG, INFO, WARN, ERROR.
      - ``"logging_level": "INFO"``

Validation
==========

All fields are validated during loading. Key validations include:

- ``input_folder`` and ``output_folder`` must be non-empty strings and valid directories.
- Grid file must exist and include required keys.
- `.dat` and `.nc` files must exist and have the correct extension.
- Filters must follow defined patterns.
- ``time_mean`` must be within `2002/04` to current month.
- ``domain`` must include only allowed values or "all".
- Logging levels must be one of: DEBUG, INFO, WARN, ERROR.
