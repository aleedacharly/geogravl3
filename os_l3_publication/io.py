#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""IO functions for os_l3_publication package."""

import datetime as dt
import os
from typing import Tuple, Union

import numpy as np
from netCDF4 import Dataset


def read_folder_gfc(file_list: Union[list[str], str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Function reading all SH coefficient files in the format gfc (Standard of ICGEM) in folder or list.

    Parameters
    ----------
    file_list: list of strings of all files or string of folder name. then all files in folder will be read

    Returns
    -------
    dates: np.ndarray containing the dates in datetime object format for all
    cnm: np.ndarray containing the cnm for all files, size [t,n,m] where t=#files, n=m=max_degree of SH coefficients in files,
        if max_degree varys between files i, max_degree=min(max_degree_i)
    snm: np.ndarray containing the snm for all files, size [t,n,m]
    """
    dates = []
    max_degree = 0

    for filename in sorted(os.listdir(file_list)):
        if filename.endswith(".gfc"):
            filepath = os.path.join(file_list, filename)
            with open(filepath) as file:
                lines = file.readlines()
                # extract the "mid" date from line 21:
                date_line = lines[20].strip()
                mid_date_str = date_line.split(": ", 1)[1].removesuffix(")")
                date = dt.datetime.strptime(mid_date_str, "%Y%m%d")
                dates.append(date)
                # extract "max_degree" from line 29
                max_from_file = lines[28].split("  ", 1)[1].strip()
                if int(max_from_file) > max_degree:
                    max_degree = int(max_from_file)
    # create cnm and snm:
    cnm = np.zeros((len(dates), max_degree, max_degree))
    snm = np.zeros((len(dates), max_degree, max_degree))

    return np.array(dates), cnm, snm


def read_gfc(file_name: str) -> tuple[dt.date, np.ndarray, np.ndarray]:
    """
    Read single gfc file.

    Parameters
    ----------
    file_name: str, name of gfc file

    Returns
    -------
    date: dt.date, date for each solution is mean of coverage period given in file header
    cnm: np.ndarray containing the cnm, size [n,m]
    snm: np.ndarray containing the snm, size [n,m]
    """
    with open(file_name) as file:
        lines = file.readlines()
        date_line = lines[20].strip()
        date_str = date_line.split(": ", 1)[1].removesuffix(")")
        date = dt.datetime.strptime(date_str, "%Y%m%d")
        data_lines = lines[
            lines.index("end_of_head ==================================================================\n") + 1 :
        ]
        cnm = np.zeros((97, 97))
        snm = np.zeros((97, 97))
        for line in data_lines:
            parts = line.split()
            var_L = int(parts[1])
            var_M = int(parts[2])
            var_C = float(parts[3])
            var_S = float(parts[4])
            cnm[var_L, var_M] = var_C
            snm[var_L, var_M] = var_S
    return date, cnm, snm


def read_lowdegree_coefficients(file_name):
    """
    Read low-degree coefficients from a GRACE/GRACE-FO data file.

    Parameters
    ----------
    file_name (str): Path to the data file

    Returns
    -------
    tuple: Containing lists/arrays of:
    - dates (MJD)
    - c20 coefficients
    - c21 coefficients
    - s21 coefficients
    - c30 coefficients
    """
    dates = []
    c20 = []
    c21 = []
    s21 = []
    c30 = []
    # Skip header lines
    with open(file_name) as f:
        lines = f.readlines()
        data_lines = lines[lines.index("PRODUCT:\n") + 1 :]
        for line in data_lines:
            # Extract columns based on the format description
            parts = line.split()
            # convert MJD from column 0 to datetime object
            mjd_epoch = dt.datetime(year=1858, month=11, day=17)
            mjd_date = mjd_epoch + dt.timedelta(days=np.float64(parts[0]))
            # fill lists
            dates.append(mjd_date)  # MJD (Column 1)
            c20.append(np.float64(parts[2]))  # C(2,0) coefficient (Column 3)
            c30.append(np.float64(parts[5]))  # C(3,0) coefficient (Column 6)
            c21.append(np.float64(parts[8]))  # C(2,1) coefficient (Column 9)
            s21.append(np.float64(parts[11]))  # S(2,1) coefficient (Column 12)

    return dates, c20, c21, s21, c30


def read_nc(file_name: str) -> dict:
    """
    Read any generic netcdf file.

    Parameters
    ----------
    file_name : str, name of netcdf file

    Returns
    -------
    file_content: dict, Keys of dictionary are variable names and values are again dictionary, with keys "value" and "attributes"
                "attributes" in turn again dictionary with all attribute names as keys
    """
    file_content = {}

    # Open the NetCDF file
    with Dataset(file_name, mode="r") as nc_file:
        # Loop through all variables in the file
        for var_name in nc_file.variables:
            var_data = nc_file.variables[var_name]

            # Read variable data and attributes
            value = var_data[:]
            attributes = {attr_name: getattr(var_data, attr_name) for attr_name in var_data.ncattrs()}

            # Store data in the output dictionary
            file_content[var_name] = {"value": value, "attributes": attributes}

    return file_content


def read_mask(file_name: str) -> np.ndarray:
    """
    Read a netcdf file containing a mask.

    Parameters
    ----------
    file_name: str, name of netcdf file

    Returns
    -------
    mask: np.ndarray containing the mask
    """
    ncdata = read_nc(file_name)

    mask = ncdata["land_mask"]["value"]

    # Convert the dtype to bool
    bool_masked_array = mask.astype(bool)

    return bool_masked_array


def read_load_love_numbers(file_name: str) -> dict:
    """
    Read the load love numbers from file.

    Parameters
    ----------
    file_name: str, name of load love numbers file, column 1: degrees, column 2: h, column 3: l, column 4: k

    Returns
    -------
    lln: dict, keys are 'degree', 'h', 'l', 'k', values each np.ndarray containing the resp. columns of the file
    """
    degree = []
    h = []
    l = []
    k = []
    with open(file_name) as f:
        lines = f.readlines()
        for line in lines:
            # Extract columns based on the format description
            parts = line.split()
            degree.append(int(parts[0]))  # (Column 1)
            h.append(np.float64(parts[1].replace("D", "E")))  # (Column 2)
            l.append(np.float64(parts[2].replace("D", "E")))  # (Column 3)
            k.append(np.float64(parts[3].replace("D", "E")))  # (Column 4)

    return dict(degree=np.array(degree), h=np.array(h), l=np.array(l), k=np.array(k))


def read_grid_definition(file_name: str) -> dict:
    """Reads a grid definition file of the service format.
    Necessary parameters: e.g. global 1 degree grid (360x180) starting at 0deg East, and 90deg North:
    gridtype  = lonlat [optional]
    xsize     = 360,
    ysize     = 180,
    xfirst    = 0.5,
    xinc      = 1,
    yfirst    = 89.5,
    yinc      = -1
    Only lonlat grids are accepted

    Parameters
    ----------
    file_name: str, name of grid definition file

    Returns
    -------
    grid_information: dict, containing keys xsize, ysize, xfirst, yfirst, xinc, yinc

    """
    grid_information = {}

    with open(file_name) as file:
        for line in file:
            # Remove whitespace and split at '='
            parts = line.strip().split("=")
            if len(parts) == 2:
                key, value = parts[0].strip(), parts[1].strip().removesuffix(",")
                print(key, value)

                # Ensure only supported gridtype is processed
                if key == "gridtype" and value != "lonlat":
                    raise ValueError("Only 'lonlat' grids are supported.")

                # Add relevant keys to the dictionary
                if key in ["xsize", "ysize"] or key in ["xfirst", "xinc", "yfirst", "yinc"]:
                    grid_information[key] = np.float64(value)

    # Validate that all required keys are present
    required_keys = ["xsize", "ysize", "xfirst", "yfirst", "xinc", "yinc"]
    missing_keys = [key for key in required_keys if key not in grid_information]
    if missing_keys:
        raise ValueError(f"Missing required keys in grid definition file: {', '.join(missing_keys)}")

    return grid_information


def write_nc(
    filename: str,
    dimensions: [np.ndarray],
    dimension_names: [str],
    dimension_units: [str],
    variables: [np.ndarray],
    variable_names: [str],
    variable_units: [str],
    variable_dimensions: [[str]],
) -> None:
    """
    Save any generic netcdf file.

    Parameters
    ----------
    filename: str, filename of netcdf file
    dimensions: [np.ndarray], list of np.ndarray, each containing the values of the dimensions
    dimension_names: [str], list of dimension names
    dimension_units: [str], list of dimension units
    variables: [np.ndarray], list of np.ndarray, each containing the values of the variables
    variable_names: [str], list of variable names
    variable_units: [str], list of variable units
    variable_dimensions: [[str]], list containing a list for each variable, which contains the names of the dimensions
    """
    # Open a new NetCDF file for writing
    with Dataset(filename, "w", format="NETCDF4") as nc_file:
        # Define dimensions
        dim_map = {}
        for dim_name, dim_data, dim_unit in zip(dimension_names, dimensions, dimension_units):
            dim_length = len(dim_data)
            nc_file.createDimension(dim_name, dim_length)
            dim_var = nc_file.createVariable(dim_name, dim_data.dtype, (dim_name,))
            dim_var[:] = dim_data
            dim_var.units = dim_unit
            dim_map[dim_name] = dim_var

        # Define variables
        for var_name, var_data, var_unit, var_dims in zip(
            variable_names, variables, variable_units, variable_dimensions
        ):
            var_dims_tuple = tuple(var_dims)
            var = nc_file.createVariable(var_name, var_data.dtype, var_dims_tuple)
            var[:] = var_data
            var.units = var_unit
    return
