# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Unit test package for os_l3_publication."""


import os
from os_l3_publication import __path__ as repo_path

path_testdata = os.path.join(__path__[0], 'data')
path_resources = os.path.abspath(os.path.join(repo_path[0], 'resources'))
path_temp_results = os.path.join(__path__[0], 'temp_results')
