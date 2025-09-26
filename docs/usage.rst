.. SPDX-License-Identifier: EUPL-1.2
.. FileType: DOCUMENTATION
.. FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam



.. _usage:

Usage
=====


Usage of the Python API
***********************

To use os_l3_publication in a project::

    import os_l3_publication

----

Command line utilities
**********************

os_l3_publication
-----------------

At the command line, OS_L3_Publication provides the **os_l3_publication** command:

.. argparse::
   :filename: ./../os_l3_publication/cli.py
   :func: get_argparser
   :prog: os_l3_publication
