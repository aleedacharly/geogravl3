.. SPDX-License-Identifier: EUPL-1.2
.. FileType: DOCUMENTATION
.. FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam



.. _usage:

Usage
=====


Usage of the Python API
***********************

To use geogravL3 in a project::

    import geogravl3

----

Command line utilities
**********************

geogravL3
---------

At the command line, OS_L3_Publication provides the **geogravL3** command:

.. argparse::
   :filename: ./../geogravl3/cli.py
   :func: get_argparser
   :prog: geogravL3
