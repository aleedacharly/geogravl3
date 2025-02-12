# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
import json
import os
import re
from json import JSONDecodeError
from pathlib import Path

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Any

from typing_extensions import ClassVar


class OptionalSettings(BaseModel, extra="forbid"):
    """Template for optional settings in config file."""
    GRID_KEYS: ClassVar[list[str]] = ["xsize", "ysize", "xfirst", "yfirst", "xinc", "yinc"]

    grid: Optional[str] = Field(
        title="Grid. Must contain parameters: xsize, ysize, xfirst, yfirst, xinc und yinc."
    )

    love_numbers: Optional[str] = Field(
        title="File path for love numbers file."
    )

    lowdegree_coefficients: Optional[str] = Field(
        title="Path to lowdegree coefficients file."
    )

    filter: Optional[List[str]] = Field(
        title="Filter. Possible values: DDK1-8, VDK1-8 or a combination.",
        default="DDK3"
    )

    gia_model: Optional[str] = Field(
        title="GIA Model: Ice6G or None.",
        default="Ice6G"
    )

    earthquake: Optional[List[str]] = Field(
        title="List of earthquakes to be considered.",
        description="Can be 2004, 2010, 2011 or any combination. If None is selected.",
        default="None"
    )

    time_mean: Optional[str] = Field(
        title="Time mean in format YYYY-MM.",
        description="Anything between 2002-04 to 2020-03 is possible.",
        default="2002-04."
    )

    max_degree: Optional[int] = Field(
        title="Max degree.",
        description="Positive Integer. If files with lower max_degree exists, the minimum will be used.",
        default=96
    )

    domain: Optional[List[str]] = Field(
        title="Domain.",
        description="Can be either all, or any selection of: land, ocean, greenland, antarctica.",
        default="all"
    )

    land_ocean_mask: Optional[str] = Field(
        title="Path to land_ocean_mask file.",
        default="tests/test_data/Land_Ocean_mask_fraction_1deg_based_on_ESA_150m_land_ocean_mask.nc"
    )

    reference_surface: Optional[str] = Field(
        title="Reference surface.",
        description="Can be either ellipsoidal or spherical.",
        default="ellipsoidal"
    )

    @field_validator("grid")
    def checkGrid(cls, v: str):
        grid_information = {}
        # check that the file exists and read key-value pairs
        try:
            with open(v) as file:
                for line in file:
                    parts = line.strip().split("=")
                    if len(parts) == 2:
                        key, value = parts[0].strip(), parts[1].strip().removesuffix(",")
                        grid_information[key] = value  # Populate grid_information
        except FileNotFoundError:
            raise ValueError(f"Grid definition file '{v}' not found.")

        # Ensure only supported gridtype is processed
        if "gridtype" not in grid_information or grid_information["gridtype"] != "lonlat":
            raise ValueError("Only 'lonlat' grids are supported.")

        # Validate that all required keys are present
        missing_keys = [key for key in cls.GRID_KEYS if key not in grid_information]
        if missing_keys:
            raise ValueError(f"Missing required keys in grid definition file: {', '.join(missing_keys)}")

        return v

    @field_validator("love_numbers", "lowdegree_coefficients", mode="before")
    def validate_love_numbers(cls, value: Any) -> str:
        # Ensure the value is a string.
        if not isinstance(value, str):
            raise ValueError("love_numbers must be a string representing the file path.")

        # Trim any extra whitespace.
        value = value.strip()
        if not value:
            raise ValueError("love_numbers cannot be an empty string.")

        # Check that the file path ends with '.dat'
        if not value.endswith(".dat"):
            raise ValueError("love_numbers must point to a file with a '.dat' extension.")

        # Optionally, check if the file exists.
        path = Path(value)
        if not path.exists():
            raise ValueError(f"love_numbers file does not exist at the provided path: {value}")

        return value

    @field_validator("filter", mode="before")
    def checkFilter(cls, v: List[str]):
        if v is None or v==[]:
            return ["DDK3"]

        # Define the valid pattern: either DDK or VDK followed by a digit 1-8.
        pattern = re.compile(r'^(DDK|VDK)[1-8]$')

        # If the value is a string, assume it is a comma-separated list of years.
        if isinstance(v, str):
            tokens = [token.strip() for token in v.split(",") if token.strip()]
        elif isinstance(v, list):
            tokens = v
        else:
            raise ValueError("filter must be provided as a list, a comma-separated string, or 'None'")

        for token in tokens:
            if not pattern.fullmatch(token):
                raise ValueError(f"Invalid filter value: {token}")

        return v

    @field_validator("gia_model", mode="before")
    def validate_gia_model(cls, value: Any) -> Optional[str]:
        # Allow None to pass through.
        if value is None:
            return None

        # Ensure the value is a string.
        if not isinstance(value, str):
            raise ValueError("gia_model must be provided as a string.")

        # Normalize the input.
        normalized = value.strip().lower()

        if normalized == "none":
            # Return actual None if the input is "None"
            return None
        if normalized == "ice6g":
            # Return the canonical string.
            return "Ice6G"
        # Otherwise, raise an error.
        raise ValueError("gia_model must be either 'Ice6G' or 'None'.")

    @field_validator("earthquake")
    def validate_earthquake(cls, v: Any) -> Optional[List[str]]:
        # If the value is the string "None", convert it to a Python None.
        if not v:
            return None

        # If the value is a string, assume it is a comma-separated list of years.
        if isinstance(v, str):
            tokens = [token.strip() for token in v.split(",") if token.strip()]
        elif isinstance(v, list):
            tokens = v
        else:
            raise ValueError("earthquake must be provided as a list, a comma-separated string, or 'None'")

        # Define the set of allowed earthquake years.
        allowed_years = {"2004", "2010", "2011"}
        for token in tokens:
            if token not in allowed_years:
                raise ValueError(f"Invalid earthquake value: {token}. Allowed values are {allowed_years}.")

        return tokens

    @field_validator("time_mean", mode="before")
    def validate_time_mean(cls, value: Optional[str]) -> Optional[str]:
        # If value is None, empty, or the default descriptive string, set it to the default valid value "2002-04".
        if value is None or value.strip() == "" or value == "2002-04":
            return "2002-04"

        # Validate that the format is YYYY-MM.
        pattern = re.compile(r'^(\d{4})-(\d{2})$')
        match = pattern.fullmatch(value)
        if not match:
            raise ValueError("time_mean must be in format YYYY-MM.")

        year, month = int(match.group(1)), int(match.group(2))

        # Ensure the month is valid.
        if not (1 <= month <= 12):
            raise ValueError("Month must be between 01 and 12.")

        # Check that the year-month is between 2002-04 and 2020-03.
        if (year, month) < (2002, 4) or (year, month) > (2020, 3):
            raise ValueError("time_mean must be between 2002-04 and 2020-03.")

        # Return a normalized string (e.g., ensuring two-digit month).
        return f"{year:04d}-{month:02d}"

    @field_validator("max_degree", mode="before")
    def validate_max_degree(cls, value: Any) -> int:
        # If the value is None, an empty string, or the string "None" (case insensitive),
        # return the default value of 96.
        if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none")):
            return 96

        try:
            # Convert the value to an integer.
            int_value = int(value)
        except (TypeError, ValueError):
            raise ValueError("max_degree must be a positive integer")

        # Check that the integer is positive.
        if int_value <= 0:
            raise ValueError("max_degree must be a positive integer greater than zero")

        return int_value

    @field_validator("domain", mode="before")
    def validate_domain(cls, value: Any) -> Optional[List[str]]:
        allowed = {"land", "ocean", "greenland", "antarctica"}

        if isinstance(value, list):
            if not value:
                return ["all"]
            tokens = []
            for item in value:
                if not isinstance(item, str):
                    raise ValueError("Each domain value must be a string.")
                token = item.strip()
                if token != "all" and token not in allowed:
                    raise ValueError(f"Invalid domain value: '{token}'. Allowed values are 'all' or {allowed}.")
                tokens.append(token)
            if "all" in tokens and len(tokens) > 1:
                return ["all"]
            return tokens
        else:
            raise ValueError("domain must be provided as a string or a list of strings.")

    @field_validator("reference_surface", mode="before")
    def validate_reference_surface(cls, value: Any) -> str:
        # If the value is None or an empty string, default to "ellipsoidal".
        if value is None or (isinstance(value, str) and not value.strip()):
            return "ellipsoidal"
        if not isinstance(value, str):
            raise ValueError("reference_surface must be provided as a string.")

        # Normalize the string (trim whitespace and convert to lowercase).
        value = value.strip().lower()
        allowed = {"ellipsoidal", "spherical"}
        if value not in allowed:
            raise ValueError(
                f"Invalid reference_surface value: '{value}'. Allowed values are: {allowed}."
            )
        return value

    @field_validator("land_ocean_mask",mode="before")
    def validate_land_ocean_mask(cls, value: Any) -> str:
        # Ensure the value is a string.
        if not isinstance(value, str):
            raise ValueError("land_ocean_mask must be a string representing the file path.")

        # Trim any extra whitespace.
        value = value.strip()
        if not value:
            raise ValueError("land_ocean_mask cannot be an empty string.")

        # Check that the file path ends with '.nc'
        if not value.endswith(".nc"):
            raise ValueError("land_ocean_mask must point to a file with a '.nc' extension.")

        # Optionally, check if the file exists.
        path = Path(value)
        if not path.exists():
            raise ValueError(f"land_ocean_mask file does not exist at the provided path: {value}")

        return value


class DefaultSettings(BaseModel, extra="forbid"):
    """Template for necessary settings in config file."""

    input_folder: str = Field(
        title="Location of the input folder.",
        description="The Folder of the SH coefficients."
    )

    output_folder: str = Field(
        title="Location of the output directory.",
        description="Define folder where all output data should be stored."
    )

    @field_validator("input_folder")
    def checkInputFolder(cls, v: str) -> str:  # noqa: N805
        """
        Validate that a folder path is defined and is not an empty string and contains data files.

        If the folder path is relative, it will be converted to an absolute path.

        Parameters
        ----------
        v : str
            The folder path to validate.

        Returns
        -------
        str
            The validated folder path, converted to an absolute path if it was relative.

        Raises
        ------
        ValueError
            If the folder path is an empty string.
        """
        if v == "":
            raise ValueError("Empty string is not allowed.")
        if os.path.isabs(v) is False:
            v = os.path.realpath(v)
        if os.path.isdir(v):
            # check files in the directory
            gfc_files = [file for file in os.listdir(v) if file.endswith('.gfc')]
            if not gfc_files:
                raise ValueError("The directory does not contain valid data files.")

        return v

    @field_validator("output_folder")
    def checkOutputFolder(cls, v: str) -> str:  # noqa: N805
        """
        Validate that a folder path is defined and is not an empty string.

        If the folder path is relative, it will be converted to an absolute path.

        Parameters
        ----------
        v : str
            The folder path to validate.

        Returns
        -------
        str
            The validated folder path, converted to an absolute path if it was relative.

        Raises
        ------
        ValueError
            If the folder path is an empty string.
        """
        if v == "":
            raise ValueError("Empty string is not allowed.")
        if os.path.isabs(v) is False:
            v = os.path.realpath(v)
        return v


class Config(BaseModel):
    """Template for the Sentinel 2 portal configuration file."""

    default_settings: DefaultSettings = Field(title="Default settings.", description="")

    optional_settings: OptionalSettings = Field(title="Optional settings.", description="")


def loadConfiguration(*, path: str) -> dict:
    """
    Load configuration json file.

    Parameters
    ----------
    path : str
        Path to the configuration json file.

    Returns
    -------
    : dict
        A dictionary containing configurations.

    Raises
    ------
    OSError
        Failed to load the configuration json file.
    """
    try:
        with open(path) as config_fp:
            config = json.load(config_fp)
            config = Config(**config).model_dump(by_alias=True)
    except JSONDecodeError as e:
        raise OSError(f"Failed to load the configuration json file => {e}") from e
    return config
