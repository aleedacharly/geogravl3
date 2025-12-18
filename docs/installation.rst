.. SPDX-License-Identifier: GPL-3.0-or-later
.. FileType: DOCUMENTATION
.. SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
.. SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam



.. _installation:

============
Installation
============


Install via pip or conda (recommended)
--------------------------------------

Using mamba_ , conda or pip_ (latest version recommended), geogravL3 is installed as follows:

Install from conda-forge:

   .. code-block:: bash

    $ mamba install geogravl3

Install from pip:

   .. code-block:: bash

    $ pip install geogravl3

This is the preferred method to install geogravL3, as it always installs the most recent stable release and
automatically resolves all the dependencies.



Clone Repository and install with Mamba
---------------------------------------

Using mamba_ (latest version recommended), geogravL3 is installed as follows:

1. Install Git and Git LFS_ (installation is platform-dependent and documented there).


2. Clone the geogravL3 source code:

   .. code-block:: bash

    $ git clone git@git.gfz.de:grace_l3/geogravl3.git
    $ cd geogravl3


3. Create virtual environment for geogravL3 and install all dependencies from the environment_geogravl3.yml file and install geogravL3 itself:

   .. code-block:: bash

    $ mamba env create -f tests/CI_docker/context/environment_geogravl3.yml
    $ mamba activate geogravl3
    $ pip install .



.. _pip: https://pip.pypa.io
.. _conda: https://conda.io/docs
.. _mamba: https://github.com/mamba-org/mamba
.. _LFS: https://git-lfs.com/
