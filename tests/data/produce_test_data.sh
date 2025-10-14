#!/bin/sh

input_folder=/home/boergens/Documents/shnc/test_data
output_folder=/home/boergens/Documents/shnc/test_output

scratch=scratch_folder

if [ -d $scratch ]
then
  cd $scratch
  #rm -rf *
else
  mkdir $scratch
  cd $scratch
fi

# cp ${input_folder}/GFZ_GFZ-Release-06.1-GFO_96x96_unfiltered/*.gfc .

# csh ../write_icgem2nc.csh -i 'GSM-2_*' -o gsm.sh.nc

# cdo -s replace -seltimestep,1 gsm.sh.nc -timmean gsm.sh.nc gsm_mean_full.sh.nc
# cdo -s replace -seltimestep,1 gsm.sh.nc -timmean -seltimestep,1/12 gsm.sh.nc gsm_mean_1_12.sh.nc
# csh ../SH_sub.csh gsm.sh.nc gsm_mean_full.sh.nc gsm_mean_full_reduced.sh.nc
# csh ../SH_sub.csh gsm.sh.nc gsm_mean_1_12.sh.nc gsm_mean_1_12_reduced.sh.nc

# # Filter
# csh ../SH_gaussfilter.csh -i gsm_mean_full_reduced.sh.nc -v SHM -o gsm_gauss300.sh.nc -r 300 
# csh ../SH_ddkfilter.csh -i gsm_mean_full_reduced.sh.nc -v SHM -o gsm_ddk3.sh.nc -f ${input_folder}/DDK3
# # GIA
# csh ../SH_remove_gia.csh -i gsm_ddk3.sh.nc -v SHM -g /home/boergens/Documents/shnc/def/gia/Argus/ICE-6G_D-STOKES_GraceApprox.sh.nc \
#     -n GIA -o gsm_ddk3_gia.sh.nc

# # SH synthesis
# csh ../SH_synthese.csh -i gsm_ddk3_gia.sh.nc -v SHM -t wth -o gsm_ddk3_gia_spherical.nc \
#     -n GRACE_WTH -s ELL  -g /home/boergens/Documents/shnc/def/grid/grid_parameters_360x180.dat -s SPH
# csh ../SH_synthese.csh -i gsm_ddk3_gia.sh.nc -v SHM -t wth -o gsm_ddk3_gia_ellipsoidal.nc \
#     -n GRACE_WTH -s ELL  -g /home/boergens/Documents/shnc/def/grid/grid_parameters_360x180.dat -s ELL

# SH analysis
# cdo -seltimestep,1/2 gsm_ddk3_gia_spherical.nc input_sha.nc
# csh ../SH_analyse.csh -i input_sha.nc -v GRACE_WTH -t wth -o gsm_sha_spherical.sh.nc -n SHM -s SPH -d 90

# define masks for l3 processing
inputfile=gsm_ddk3_gia_spherical.nc
# def=/home/boergens/Documents/shnc/def
# openocean=${def}/lwmask/open_ocean_1deg.nc
# landmask=${def}/lwmask/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask_w_ice.nc  
# icemask=${def}/lwmask/ice_mask.nc

# # land mask
# cdo -s -sellonlatbox,0,360,-90,90 -setmisstoc,0 ${landmask} land.nc
# #cdo -s div land.nc land.nc land_nan.nc

# # mask Greenland Antarctica
# cdo -setmisstoc,0 -div ${icemask} ${icemask} mask_ice2.nc
# cdo sub land.nc mask_ice2.nc noice.nc
# # final no-ice land mask
# cdo -s setctomiss,0 noice.nc noice_nan.nc

# # open  ocean mask
# cdo -s setmisstoc,0 ${openocean} openoceanbuff.nc
# cdo -s div openoceanbuff.nc openoceanbuff.nc openoceanbuff_nan.nc


# # ---- TWS ----
# cdo -s -chname,GRACE_WTH,tws -mulc,1000 -mul ${inputfile} noice_nan.nc tws.nc 

# # std
# csh ../GRID_deseason.csh -i ${inputfile} -v GRACE_WTH -o oh_tasrem.nc -t 'remove'
# cdo -s enlarge,oh_tasrem.nc -fldstd -mul oh_tasrem.nc openoceanbuff_nan.nc oh_std.nc   
# cdo -s -chname,GRACE_WTH,std_tws -mulc,1000 -mul oh_std.nc noice_nan.nc tws_std.nc

# cdo -s -r -O -merge tws.nc tws_std.nc twsa.nc 


# # ---- Earthquakes ----
# csh ../GRID_remove_coseismic.csh -i ${inputfile} -v GRACE_WTH -e ${def}/eq/Maule-Chile_2019.dat -o gsm_eq_chile_2019.nc


# ---- OBP ----
# set oceans in gsm to zero for SLE calculation
cdo -s seltimestep,1,2 -mul ${inputfile} land.nc sle_in.nc

csh ../GRID_calcSLE.csh -i sle_in.nc -v GRACE_WTH -o sleout_rotational_feedback_onlyocean.nc -n 2 -m 180 -r y -c y
csh ../GRID_calcSLE.csh -i sle_in.nc -v GRACE_WTH -o sleout_rotational_feedback.nc -n 2 -m 180 -r y -c n
csh ../GRID_calcSLE.csh -i sle_in.nc -v GRACE_WTH -o sleout_onlyocean.nc -n 2 -m 180 -r n -c y
csh ../GRID_calcSLE.csh -i sle_in.nc -v GRACE_WTH -o sleout.nc -n 2 -m 180 -r n -c n

# move to output folder
cp gsm_mean_*_reduced.sh.nc $output_folder
cdo copy -seltimestep,1/2 gsm_ddk3.sh.nc $output_folder/gsm_ddk3.sh.nc
cdo copy -seltimestep,1/2 gsm_gauss300.sh.nc $output_folder/gsm_gauss300.sh.nc
cdo copy -seltimestep,1/2 gsm_ddk3_gia.sh.nc $output_folder/gsm_ddk3_gia.sh.nc
cdo copy gsm_ddk3_gia_spherical.nc $output_folder/gsm_ddk3_gia_spherical.nc
cdo copy -seltimestep,1/2 gsm_ddk3_gia_ellipsoidal.nc $output_folder/gsm_ddk3_gia_ellipsoidal.nc
cdo copy gsm_eq_chile_2019.nc $output_folder/gsm_eq_chile_2019.nc

cp twsa.nc $output_folder
cp sleout* $output_folder
cp sle_in.nc $output_folder
cd ..
#rm -rf $scratch
