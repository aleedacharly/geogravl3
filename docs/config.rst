.. SPDX-License-Identifier: GPL-3.0-or-later
.. FileType: DOCUMENTATION
.. SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
.. SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam

.. _config:

Config
======

Config File
***********

Adapt the config JSON or XML file before running geogravL3.

*Note:*

The configuration is strictly validated using Pydantic models. Invalid or missing settings will raise clear error messages.

----

Input Configuration
*******************

The package expects a configuration file in ``json`` or ``xml`` format. A valid configuration might look like the following:

.. code-block:: json

    {
        "mandatory_settings": {
            "input_folder":  "resources/data/GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered",
            "output_folder": "output"
        },
        "optional_settings": {
            "time_mean": "2002/04-2020/03",
            "filter": ["DDK3"],
            "lowdegree_coefficients": "path/to/lowdegree/GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0004.dat",
            "gia_model": "resources/gia/ICE-6G_D-STOKES_GraceApprox.gfc_2000_01_01.gfc",
            "insert_geocenter_motion": true,
            "remove_s2_aliased_signal": true,
            "grid": "resources/grid/grid_parameters_360x180.dat",
            "max_degree": 96,
            "love_numbers": "resources/love/Load_Love2_CF.dat",
            "earthquake": ["2004","2010", "2011"],
            "domain": ["land", "ocean", "greenland"],
            "land_ocean_mask": "resources/masks/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc",
            "land_ice_mask" : "resources/masks/ice_mask.nc",
            "sensitivity_kernel_greenland": "resources/Sensitivity_Kernels/Eta_and_grid_information_GIS.nc",
            "sensitivity_kernel_antarctica": "resources/Sensitivity_Kernels/Eta_and_grid_information_AIS.nc",
            "logging_level": "INFO",
            "reference_surface": "spherical",
            "region_ocean_geojson": "resources/regions/ocean_regions.geojson",
            "region_land_geojson": "resources/regions/river_basins.geojson"
        }
    }


Parameter Descriptions
**********************

Mandatory Settings
------------------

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
-----------------

.. list-table::
    :header-rows: 1

    * - Parameter
      - Description
      - Examples
    * - ``time_mean``
      - Single month (`YYYY/MM`) or range (`YYYY/MM-YYYY/MM`) to process. Default: `"2002/04-2020/03"`.
      - ``"time_mean": "2002/04-2020/03"``
    * - ``filter``
      - List of filters to apply. Allowed patterns: DDK1-8, VDK1-8, Gauss<positive integer>. Use null or empty list for no filter.
      - ``"filter": ["DDK1", "VDK3", "Gauss10"]``
    * - ``lowdegree_coefficients``
      - Path to low-degree coefficients `.dat` file. Set to null to ignore.
      - ``"lowdegree_coefficients": null``
    * - ``gia_model``
      - Path to GIA model `.nc` file. Set to null to skip correction.
      - ``"gia_model": null``
    * - ``insert_geocenter_motion``
      -  Flag for estimation and insertion of geocentre motion. Degree 1 coefficients. If 'True' signal is estimated and inserted.
      - ``"insert_geocenter_motion": true``
    * - ``remove_s2_aliased_signal``
      - Flag for s2 aliased signal removal. If 'True' signal is estimated and removed.
      - ``"remove_s2_aliased_signal": true``
    * - ``grid``
      - Path to the grid definition file. Must include keys: xsize, ysize, xfirst, yfirst, xinc, yinc. Only 'lonlat' grids are supported.
      - ``"grid": "resources/grid/grid_parameters_360x180.dat"``
    * - ``max_degree``
      - Maximum spherical harmonic degree. Must be positive integer. Default: 96.
      - ``"max_degree": 96``
    * - ``love_numbers``
      - Path to Love numbers file. Must be a valid `.dat` file.
      - ``"love_numbers": "resources/love/Load_Love2_CF.dat"``
    * - ``earthquake``
      - List of earthquakes to include. Allowed values: 2004, 2010, 2011. Null for none.
      - ``"earthquake": ["2004", "2010"]``
    * - ``domain``
      - Domains to process. Allowed: "land", "ocean", "ice", "greenland", "antarctica", or "all". Default: "all".
      - ``"domain": ["all"]``
    * - ``land_ocean_mask``
      - Path to land-ocean mask `.nc` file. Default provided by package.
      - ``"land_ocean_mask": "resources/masks/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc"``
    * - ``land_ice_mask``
      - Path to land-ice mask `.nc` file for Greenland/Antarctica. Null to skip.
      - ``"land_ice_mask": null``
    * - ``sensitivity_kernel_greenland``
      - Path to greenland sensitivity kernel file.
      - ``"sensitivity_kernel_greenland": "resources/Sensitivity_Kernels/Eta_and_grid_information_GIS.nc"``
    * - ``sensitivity_kernel_antarctica``
      - Path to antarctica sensitivity kernel file.
      - ``"sensitivity_kernel_antarctica": "resources/Sensitivity_Kernels/Eta_and_grid_information_AIS.nc"``
    * - ``logging_level``
      - Logging level. Allowed: DEBUG, INFO, WARN, ERROR.
      - ``"logging_level": "INFO"``
    * - ``reference_surface``
      - Reference surface for computations. Allowed: `"ellipsoidal"`, `"spherical"` (default).
      - ``"reference_surface": "ellipsoidal"``
    * - ``region_ocean_geojson``
      - Path to geojson file with ocean regions for mean timeseries.
      - ``"region_ocean_geojson": "resources/regions/ocean_regions.geojson"``
    * - ``region_land_geojson``
      - Path to geojson file with land regions for mean timeseries.
      - ``"region_land_geojson": "resources/regions/river_basins.geojson"``


Validation
**********

All fields are validated during loading. Key validations include:

- ``input_folder`` and ``output_folder`` must be non-empty strings and valid directories.
- Grid file must exist and include required keys.
- `.dat` and `.nc` files must exist and have the correct extension.
- Filters must follow defined patterns.
- ``time_mean`` must be within `2002/04` to current month.
- ``domain`` must include only allowed values or "all".
- Logging levels must be one of: DEBUG, INFO, WARN, ERROR.
- For ice domains, sensitivity kernels must be provided
- When using VDK filters, a SINEX files must be provided


Path settings
*************

Paths need to be either absolute or relative to the location of the config file.
