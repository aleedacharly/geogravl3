.. SPDX-License-Identifier: GPL-3.0-or-later
.. FileType: DOCUMENTATION
.. SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
.. SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam

Test configuration files
----
* default_config.json: Default and test configuration in json format
* default_config.xml: Default and test configuration in xml format

Folder config_testdata
-----
Contains the test files for the configuration

* GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0004.dat
* GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0003_invalid.dat
* grid_parameters_360x180_inv.dat
* grid_parameters_360x180_inv_key.dat
* grid_parameters_720x360.dat
* Land_Ocean_mask_fraction_0.5deg_based_on_ESA_150m_land_ocean_mask.nc
* minimum_config.json

Folder io_testdata
----
Contains the test data for the io routine

* GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered
* GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0004.dat softlink to ../config_testdata/GRAVIS-2B_GFZOP_GRACE+SLR_LOW_DEGREES_0004.dat
* gsm_mean_full_reduced_1.sh.nc softlink to ../processing_testdata/gsm_mean_full_reduced_1.sh.nc
* Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid2.nc
* Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid3.nc
* Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid4.nc
* Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_invalid.nc

Folder processing_testdata
----
Contains the test data for the pipeline processing steps.

**Mean field**

* Input:
    * gsm.sh.nc
* Output:
    * gsm_mean_full_reduced_1.sh.nc for mean from full field
    * gsm_mean_1_12.sh.nc mean from first 12 months
    * gsm_mean_1_12_reduced_1.sh.nc for mean from first 12 months

**Gaussian filter**

* Filter coefficients:
    * gauss_filter_coeff_300.txt
* Input:
    * gsm_mean_full_reduced_1.sh.nc
* Output:
    * gsm_gauss300.sh.nc
    * gsm_gauss500.sh.nc

**DDK filter**

* Input:
    * gsm_mean_full_reduced.sh.nc
* Output:
    * gsm_ddk3.sh.nc

**GIA**

* Reference file:
    * gia_trend_1_12.sh.nc
GIA correction:

* Input:
    * gsm_ddk3.sh.nc
* Output:
    * gsm_ddk3_gia.sh.nc (only first month of gia corrected field)

**SH Synthese**

* Input:
    * gsm_ddk3_gia.sh.nc
* Output:
    * gsm_ddk3_gia_spherical.nc
    * gsm_ddk3_gia_ellipsoidal.nc

**SH Analyse**

* Input:
    * gsm_ddk3_gia_spherical.nc
* Output:
    * gsm_sha_spherical.sh.nc

**TWSA**

* Input:
    * gsm_ddk3_gia_spherical_fulltimeseries.nc
* Output:
    * twsa.nc (only first month)


**OBP**

* Input:
    * gsm_ddk3_gia_spherical_fulltimeseries.nc

**IM**

* Input:
    * GRAVIS-2B_GFZOP_0603_NFIL_0004.sh.nc
* Output:
    * GIS_grid.nc

**Earthquakes**

* Input:
    * gsm_ddk3_gia_spherical_fulltimeseries.nc
    * Maule-Chile_2019.dat
    * prebox.nc
* Output:
    * gsm_eq_chile_2019.nc
    * prebox_smooth9_smooth9.nc

**Land ocean masks**

test files:

* ice_mask_misfit.nc
* Land_Ocean_mask_fraction_05deg_based_on_ESA_150m_land_ocean_mask.nc
