# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Unit test package for geogravL3 main."""


import os
from geogravl3 import __path__ as repo_path

path_testdata = os.path.join(__path__[0], 'data')
path_resources = os.path.abspath(os.path.join(repo_path[0], 'resources'))
path_temp_results = os.path.join(__path__[0], 'temp_results')
