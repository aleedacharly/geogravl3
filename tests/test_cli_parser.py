#!/usr/bin/env python
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam
"""Tests for the command line argument parser of geogravL3."""

from unittest import TestCase
import os
from os.path import join as pjoin
from runpy import run_path
from unittest.mock import patch

import pytest
import geogravl3
from . import path_testdata

__author__ = 'Daniel Scheffler'


path_run_cli = os.path.abspath(os.path.join(geogravl3.__path__[0], 'cli.py'))


class Test_CLIParser(TestCase):
    baseargs = []

    def setUp(self):
        self.parser = run_path(path_run_cli)['get_argparser']()
        self.main = run_path(path_run_cli)['main']
        self.p_test_config_json = pjoin(path_testdata, 'default_config.json')
        self.p_test_config_xml = pjoin(path_testdata, 'default_config.xml')

    def test_run__config_json(self):
        self.parser.parse_args([
            'run_pipeline',
            self.p_test_config_json
        ])

    def test_run__config_xml(self):
        self.parser.parse_args([
            'run_pipeline',
            self.p_test_config_xml
        ])

    def test_main_run(self):
        with patch.dict('os.environ', dict(IS_CI_TEST='True')):
            parsed_args = self.parser.parse_args([
                'run_pipeline',
                self.p_test_config_json
            ])
            self.main(parsed_args)

    def test_main_run__invalid_config(self):
        with pytest.raises(ValueError, match='neither a json nor an xml file'):
            parsed_args = self.parser.parse_args([
                'run_pipeline',
                self.p_test_config_json.replace('.json', '.invalid')
            ])
            self.main(parsed_args)

    def test_download_resources(self):
        parsed_args = self.parser.parse_args([
            'download_resources'
        ])
        # Should not raise, just run the downloader
        self.main(parsed_args)

    def test_download_resources_invalid_path(self):
        with pytest.raises(TypeError, match='expected str instance'):
            parsed_args = self.parser.parse_args([
                'download_resources',
                None
            ])
            self.main(parsed_args)


if __name__ == '__main__':
    pytest.main()
