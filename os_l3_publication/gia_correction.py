#!/usr/bin/env python

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam
"""IO functions for os_l3_publication package."""

import datetime as dt
import os
from typing import Union, Tuple, List

import numpy as np
from .io import read_gfc, SHObject


def get_gia_model(filename: str, max_degree: int, dates: list[dt.datetime]) -> SHObject:

    gia_model_shc = read_gfc(filename, max_degree)

    dates_float = datetime_to_date_float(date_input)

    return gia_model_shc
