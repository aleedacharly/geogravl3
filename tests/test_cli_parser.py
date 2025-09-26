#!/usr/bin/env python
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: EUPL-1.2
# FileType: SOURCE
# FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for the command line argument parser of os_l3_publication."""

from unittest import TestCase
import os
from os.path import join as pjoin
from runpy import run_path
from tempfile import TemporaryDirectory
from io import StringIO
from unittest.mock import patch

import pytest
import os_l3_publication
from . import path_testdata

__author__ = 'Daniel Scheffler'


path_run_cli = os.path.abspath(os.path.join(os_l3_publication.__path__[0], 'cli.py'))


class Test_CLIParser(TestCase):
    baseargs = []

    def setUp(self):
        self.parser_run = run_path(path_run_cli)['get_argparser']()
        self.main = run_path(path_run_cli)['main']
        self.p_test_config_json = pjoin(path_testdata, 'default_config.json')
        self.p_test_config_xml = pjoin(path_testdata, 'default_config.xml')

    def test_config_json(self):
        with TemporaryDirectory() as td:
            self.parser_run.parse_args([
                self.p_test_config_json
            ])

    def test_config_xml(self):
        with TemporaryDirectory() as td:
            self.parser_run.parse_args([
                self.p_test_config_xml
            ])

    def test_main(self):
        with patch.dict('os.environ', dict(IS_CI_TEST='True')):
            parsed_args = self.parser_run.parse_args([
                self.p_test_config_json
            ])
            self.main(parsed_args)

    def test_main_invalid_config(self):
        with pytest.raises(ValueError, match='neither a json nor an xml file'):
            parsed_args = self.parser_run.parse_args([
                self.p_test_config_json.replace('.json', '.invalid')
            ])
            self.main(parsed_args)

if __name__ == '__main__':
    pytest.main()
