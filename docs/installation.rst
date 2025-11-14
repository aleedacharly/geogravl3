.. SPDX-License-Identifier: GPL-3.0-or-later
.. FileType: DOCUMENTATION
.. FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam



.. _installation:

============
Installation
============


Using Mamba (recommended)
-------------------------

Using mamba_ (latest version recommended), geogravL3 is installed as follows:

1. Update the base environment and install system-packages

   .. code-block:: bash

    $ apt-get update -y && \
       echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections && \
    $ apt-get install -y -q dialog apt-utils && \
    $ apt-get install -y -q \
          bzip2 \
          curl \
          fish \
          gcc \
          gdb \
          make \
          nano \
          python3-pip \
          tree \
          wget \
          cron \
          zip \
          unzip \
          vim \
          bash-completion \
          git \
          git-lfs && \
    $ git-lfs install

    $ mamba activate base
    $ mamba update all


2. Clone the geogravL3 source code:

   .. code-block:: bash

    $ git clone git@git.gfz-potsdam.de:grace_l3/geogravl3.git
    $ cd geogravl3


3. Create virtual environment for geogravL3 and install all dependencies from the environment_geogravl3.yml file and install geogravL3 itself:

   .. code-block:: bash

    $ mamba env create -f tests/CI_docker/context/environment_geogravl3.yml
    $ mamba activate geogravl3
    $ pip install .


This is the preferred method to install geogravL3, as it always installs the most recent stable release and
automatically resolves all the dependencies.


Using Anaconda or Miniconda
---------------------------

Using conda_ (latest version recommended), geogravL3 is installed as follows:

1. Update the base environment and install system-packages:

   .. code-block:: bash

    $ apt-get update -y && \
       echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections && \
    $ apt-get install -y -q dialog apt-utils && \
    $ apt-get install -y -q \
          bzip2 \
          curl \
          fish \
          gcc \
          gdb \
          make \
          nano \
          python3-pip \
          tree \
          wget \
          cron \
          zip \
          unzip \
          vim \
          bash-completion \
          git \
          git-lfs && \
    $ git-lfs install

    $ conda activate base
    $ conda update all


2. Then clone the geogravL3 source code:

   .. code-block:: bash

    $ git clone git@git.gfz-potsdam.de:grace_l3/geogravl3.git
    $ cd geogravl3


3. Create virtual environment for geogravL3 and install all dependencies from the environment_geogravl3.yml file and install geogravL3 itself:

   .. code-block:: bash

    $ conda env create -f tests/CI_docker/context/environment_geogravl3.yml
    $ conda activate geogravl3
    $ pip install .


.. note::

    geogravL3 has been tested with Python 3.11+., i.e., should be fully compatible to all Python versions from 3.11 onwards.


.. _pip: https://pip.pypa.io
.. _Python installation guide: https://docs.python-guide.org/starting/installation/
.. _conda: https://conda.io/docs
.. _mamba: https://github.com/mamba-org/mamba
