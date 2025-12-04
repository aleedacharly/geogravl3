.. SPDX-License-Identifier: GPL-3.0-or-later
.. FileType: DOCUMENTATION
.. SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
.. SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam



.. _usage:

Usage
=====

Command line utilities
**********************

At the command line, geogravL3 provides the **geogravL3** command:

.. argparse::
   :filename: ./../geogravl3/cli.py
   :func: get_argparser
   :prog: geogravL3


Usage of the Python API
***********************

To run a full pipeline with definitions provided in a :doc:`configuration file <config>` ('config.json' or
'config.xml') from inside a python programm, do:

.. code-block:: python

    import geogravl3

    config = geogravl3.load_configuration(path=config_file)
    geogravl3.pipeline.run_pipeline(config_dict=config)

To access all other functions of the package directly, they have to be imported explicitly.

For example for the spherical harmonic synthesis:

.. code-block:: python

    import geogravl3.processing.spherical_harmonics.sh_synthesis

    ewh_gridded = geogravl3.processing.spherical_harmonics.sh_synthesis.sh_synthesis(logger, shc, gridinfo, love_numbers,
                    n_max=None, case='ewh', ref_surface='spherical')

More information about all submodules and package functions can be found
:doc:`here <modules>`.



