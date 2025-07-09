GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601.sh.nc
	Spherical harmonic coefficients of file GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered/GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601.gfc in netcdf format
	*.sh.nc indicates netcdf files storing spherical harmonic coefficients
GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_ddk3.sh.nc
	Result of "csh SH_ddkfilter.csh -i GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601.sh.nc -v SHM -o GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_ddk3.sh.nc -f DDK3"
GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300.sh.nc
	Result of "csh SH_gaussfilter.csh -i GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601.sh.nc -v SHM -o GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300.sh.nc -r 300"
GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300_sphere.nc
	Result of "csh SH_synthese.csh -i GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300.sh.nc -v SHM -t 'wth' -o GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300_sphere.nc -n SHM -s 'SPH' "
GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300_ellipsoid.nc
	Result of "csh SH_synthese.csh -i GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300.sh.nc -v SHM -t 'wth' -o GSM-2_2020001-2020031_GRFO_GFZOP_BB01_0601_gauss300_ellipsoid.nc -n SHM -s 'ELL' "