#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""IO functions for os_l3_publication package."""

import datetime as dt
import os
from typing import Union, Tuple, List

import numpy as np
from netCDF4 import Dataset


class SHObject:
    """
    Represents spherical harmonic coefficients and associated metadata.

    Attributes
    ----------
    date : dt.date
        The date corresponding to the data, derived from the file header.
    cnm : np.ndarray
        A 2D array containing the C_nm coefficients (cosine terms).
    snm : np.ndarray
        A 2D array containing the S_nm coefficients (sine terms).
    """

    def __init__(self, date: dt.date, cnm: np.ndarray, snm: np.ndarray):
        """
        Initialize an SHObject instance with spherical harmonic coefficients and metadata.

        Args:
            date (dt.date): The date corresponding to the data, typically derived from the file header.
            cnm (np.ndarray): A 2D array containing the C_nm coefficients (cosine terms).
            snm (np.ndarray): A 2D array containing the S_nm coefficients (sine terms).

        Attributes:
            date (dt.date): The date of the data.
            cnm (np.ndarray): The cosine terms of the spherical harmonic coefficients.
            snm (np.ndarray): The sine terms of the spherical harmonic coefficients.

        Raises:
            IndexError: If the dimensions are not fitting together
        """
        if cnm.shape != snm.shape:
            raise IndexError("cnm and snm do not have the same dimensions")

        self.date = date
        self.cnm = cnm
        self.snm = snm


class Grid2DObject:
    """
    Represents 2D grids and associated coordinates.

    Attributes
    ----------
    grid : np.ndarray
        A 2D array containing the grid [n x m].
    lon : np.ndarray
        A 1D array containing the longitude coordinates [m].
    lat : np.ndarray
        A 1D array containing the latitude coordinates [n].
    """

    def __init__(self, grid: np.ndarray, lon: np.ndarray, lat: np.ndarray):
        """
        Initialize an SHObject instance with spherical harmonic coefficients and metadata.

        Args:
            grid (np.ndarray): A 2D array containing the grid [n x m].
            lon (np.ndarray): A 1D array containing the longitude coordinates [m].
            lat (np.ndarray): A 1D array containing the latitude coordinates [n].

        Attributes:
            grid (np.ndarray): The grid.
            lon (np.ndarray): The longitude coordiantes of the grid
            lat (np.ndarray): the latitude coordinates of the grid

        Raises:
            IndexError: If the dimensions are not fitting together
        """
        if grid.shape[0] != lat.shape[0] or grid.shape[1] != lon.shape[0]:
            raise IndexError("The dimensions of the grid are not matching the dimensions of lon and lat")

        self.grid = grid
        self.lon = lon
        self.lat = lat


class Grid3DObject:
    """
    Represents 3D grids and associated coordinates.

    Attributes
    ----------
    grid : np.ndarray
        A 2D array containing the grid [t x n x m].
    dates : np.ndarray
        A 1D array containing the dates, as datetime.date objects, corresponding to the data [t].
    lon : np.ndarray
        A 1D array containing the longitude coordinates [m].
    lat : np.ndarray
        A 1D array containing the latitude coordinates [n].
    """

    def __init__(self, grid: np.ndarray, dates: np.ndarray, lon: np.ndarray, lat: np.ndarray):
        """
        Initialize an SHObject instance with spherical harmonic coefficients and metadata.

        Args:
            grid (dt.date): A 2D array containing the grid [t x n x m].
            dates (np.ndarray): A 1D array containing the dates of the grid [t].
            lon (np.ndarray): A 1D array containing the longitude coordinates [m].
            lat (np.ndarray): A 1D array containing the latitude coordinates [n].

        Attributes:
            grid (np.ndarray): The grid.
            lon (np.ndarray): The longitude coordinates of the grid
            lat (np.ndarray): the latitude coordinates of the grid

        Raises:
            IndexError: If the dimensions are not fitting together
        """
        if grid.shape[1] != lat.shape[0] or grid.shape[2] != lon.shape[0]:
            raise IndexError("The dimensions of the grid are not matching the dimensions of lon and lat")

        if grid.shape[0] != dates.shape[0]:
            raise IndexError("The time dimensions of the grid are not matching the dimension of the date vector")

        self.grid = grid
        self.dates = dates
        self.lon = lon
        self.lat = lat


def read_folder_gfc(file_list: Union[list[str], str], max_degree: int = 96) -> list[SHObject]:
    """
    Read all SH coefficient files in the format gfc (Standard of ICGEM) in folder or list.

    Parameters
    ----------
    file_list: Union[list of str, str]
        List of filenames or a string representing the folder name. If a folder is provided,
        all files in the folder will be read.
    max_degree: int, optional
        Maximum degree for the spherical harmonic coefficients (default is 96).

    Returns
    -------
    sh_objects: list[SHObject]
        A list of SHObject instances, one for each file. Uses the lowest max_degree found across all files.
    """
    sh_objects = []

    if isinstance(file_list, str):
        # Treat as folder
        file_list = [os.path.join(file_list, f) for f in sorted(os.listdir(file_list)) if f.endswith(".gfc")]

    min_max_degree = max_degree

    # First pass to determine the lowest max_degree
    for filepath in file_list:
        if filepath.endswith(".gfc"):
            with open(filepath) as file:
                lines = file.readlines()
                max_from_file = lines[28].split("  ", 1)[1].strip()
                min_max_degree = min(min_max_degree, int(max_from_file))

    # Notify user if min_max_degree differs from initial max_degree
    if min_max_degree < max_degree:
        print(
            f"Warning: The minimum max_degree found across all files ({min_max_degree}) is lower "
            f"than the specified max_degree ({max_degree}). Using {min_max_degree}."
        )
    if min_max_degree > max_degree:
        print(
            f"Warning: The minimum max_degree found across all files ({min_max_degree}) is higher "
            f"than the specified max_degree ({max_degree}). Using {max_degree}."
        )

    # Second pass to read files using the lowest max_degree
    for filepath in file_list:
        if filepath.endswith(".gfc"):
            try:
                sh_objects.append(read_gfc(file_name=filepath, max_degree=min_max_degree))
            except (IndexError, ValueError) as e:
                print(f"Error reading file {filepath}: {e}")

    return sh_objects


def read_gfc(file_name: str, max_degree: int = 96) -> SHObject:
    """
    Read single gfc file.

    Parameters
    ----------
    file_name: str, name of gfc file
    max_degree: int, optional Maximum degree for the spherical harmonic coefficients (default is 96).

    Returns
    -------
    SHObject: SHObject: an instance of the SHObject class containing the date, cnm, and snm.
    """
    with open(file_name) as file:
        lines = file.readlines()
        date_line = lines[20].strip()
        date_str = date_line.split(": ", 1)[1].removesuffix(")")
        date = dt.datetime.strptime(date_str, "%Y%m%d")
        data_lines = lines[
            lines.index("end_of_head ==================================================================\n") + 1:
            ]
        cnm = np.zeros((max_degree + 1, max_degree + 1))
        snm = np.zeros((max_degree + 1, max_degree + 1))
        for line in data_lines:
            parts = line.split()
            var_l = int(parts[1])
            var_m = int(parts[2])
            if var_l <= max_degree and var_m <= max_degree:
                var_c = float(parts[3])
                var_s = float(parts[4])
                cnm[var_l, var_m] = var_c
                snm[var_l, var_m] = var_s
        # Return an instance of SHObject
        return SHObject(date, cnm, snm)


def read_lowdegree_coefficients(file_name: str) \
        -> Tuple[List[dt.date], List[float], List[float], List[float], List[float]]:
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
        data_lines = lines[lines.index("PRODUCT:\n") + 1:]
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
    Read the contents of a NetCDF file and extracts variable data along with its attributes.

    Args:
        file_name (str): Path to the NetCDF file to be read.

    Returns:
        dict: A dictionary containing the variables from the NetCDF file.
              Each variable is represented as a key, and its value is a dictionary with:
              - `"value"`: The variable's data (as a NumPy array or similar structure).
              - `"attributes"`: A dictionary of the variable's attributes.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        OSError: If there is an issue opening or reading the NetCDF file.

    Example Usage:
        ```
        data = read_nc("data_file.nc")
        print(data["temperature"]["attributes"]["units"])  # Access temperature units
        ```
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


def read_mask(file_name: str) -> Grid2DObject:
    """
    Read a netcdf file containing a mask.

    Parameters
    ----------
    file_name: str, name of netcdf file

    Returns
    -------
    mask: Grid2DObject: an instance of the Grid2DObject class containing the mask, lon, and lat.

    Raises
    -------
        ValueError: If there is an issue opening or reading the NetCDF file.
    """
    ncdata = read_nc(file_name)

    # Takes the first variable in the nc file that contains mask in the variable name.
    # If no variable name contains grid, take the first variable of the nc file but not lon, lat, or time
    mask = next(
        (ncdata[key]["value"] for key in ncdata if "mask" in key),
        next(
            (ncdata[key]["value"] for key in ncdata if key not in {"lon", "lat", "time"}),
            None))
    if mask is None:
        raise ValueError("No mask or variable that could be understood as mask found in NetCDF file {}"
                         .format(file_name))
    # Convert the dtype to bool
    bool_masked_array = mask.astype(bool)

    lon = next(
        (ncdata[key]["value"] for key in ncdata if key in {"lon", "longitude"}),
        None)
    if lon is None:
        raise ValueError("No lon or longitude definition found in NetCDF file {}"
                         .format(file_name))

    lat = next(
        (ncdata[key]["value"] for key in ncdata if key in {"lat", "latitude"}),
        None)
    if lat is None:
        raise ValueError("No lat or latitude definition found in NetCDF file {}"
                         .format(file_name))

    return Grid2DObject(bool_masked_array, lon, lat)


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
    var_l = []    # noqa
    k = []
    with open(file_name) as f:
        lines = f.readlines()
        for line in lines:
            # Extract columns based on the format description
            parts = line.split()
            degree.append(int(parts[0]))  # (Column 1)
            h.append(np.float64(parts[1].replace("D", "E")))  # (Column 2)
            var_l.append(np.float64(parts[2].replace("D", "E")))  # (Column 3)
            k.append(np.float64(parts[3].replace("D", "E")))  # (Column 4)

    return dict(degree=np.array(degree), h=np.array(h), l=np.array(var_l), k=np.array(k))


def read_grid_definition(file_name: str) -> dict:
    """
    Read and parses a grid definition file to extract grid-related parameters.

    Args:
        file_name (str): Path to the grid definition file.

    Returns:
        dict: A dictionary containing grid parameters extracted from the file.
              The keys include:
              - "xsize", "ysize" (grid dimensions)
              - "xfirst", "xinc", "yfirst", "yinc" (coordinate and increment values)

    The function processes each line in the file, extracting key-value pairs where:
    - Keys are specific parameters such as "xsize" or "xinc".
    - Values are converted to `numpy.float64` for precision.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If the file contains improperly formatted lines.

    Example:
        ```
        grid_info = read_grid_definition("grid_config.txt")
        print(grid_info)
        # Output: {'xsize': 1000.0, 'ysize': 500.0, 'xfirst': 0.0, 'xinc': 0.1, 'yfirst': 0.0, 'yinc': 0.1}
        ```
    """
    grid_information = {}

    with open(file_name) as file:
        for line in file:
            # Remove whitespace and split at '='
            parts = line.strip().split("=")
            if len(parts) == 2:
                key, value = parts[0].strip(), parts[1].strip().removesuffix(",")

                # Add relevant keys to the dictionary
                if key in ["xsize", "ysize"] or key in ["xfirst", "xinc", "yfirst", "yinc"]:
                    grid_information[key] = np.float64(value)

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
