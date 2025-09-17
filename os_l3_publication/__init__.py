# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""Top-level package for os_l3_publication.

Ocean Science Level 3 publication tools and utilities.
"""

from __future__ import annotations

__author__ = """ "Eva Boergens" """
__email__ = "boergens@gfz-potsdam.de"

# Package version
__version__ = "0.1.0"

# Re-export public API from the implementation module
from .timeseries_all import (  # noqa: E402
    YEAR_DAYS,
    TWOPI,
    FitConfig,
    fit_harmonics,
    remove_components,
    deseason_series_windowed,
    deseason_series_extrapolate,
    apply_grid,
    apply_sh,
    main,
)

__all__ = [
    "YEAR_DAYS",
    "TWOPI",
    "FitConfig",
    "fit_harmonics",
    "remove_components",
    "deseason_series_windowed",
    "deseason_series_extrapolate",
    "apply_grid",
    "apply_sh",
    "main",
    "__version__",
]

# Touch names to appease linters for explicit re-exports
_ = (
    YEAR_DAYS,
    TWOPI,
    FitConfig,
    fit_harmonics,
    remove_components,
    deseason_series_windowed,
    deseason_series_extrapolate,
    apply_grid,
    apply_sh,
    main,
    __version__,
)
del _
