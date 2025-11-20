.. SPDX-License-Identifier: GPL-3.0-or-later
.. FileType: DOCUMENTATION
.. SPDX-FileCopyrightText: 2025 GFZ Helmholtz Center for Geosciences
.. SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam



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

At the command line, geogravL3 provides the **geogravL3** command:

.. argparse::
   :filename: ./../geogravl3/cli.py
   :func: get_argparser
   :prog: geogravL3
