.. SPDX-License-Identifier: EUPL-1.2
.. FileType: DOCUMENTATION
.. FileCopyrightText: 2024, "Eva Boergens" at GFZ Potsdam



.. _installation:

============
Installation
============


Using Mamba (recommended)
-------------------------

Using mamba_ (latest version recommended), os_l3_publication is installed as follows:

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


2. Clone the os_l3_publication source code:

   .. code-block:: bash

    $ git clone git@git.gfz-potsdam.de:grace_l3/os_l3_publication.git
    $ cd os_l3_publication


3. Create virtual environment for os_l3_publication and install all dependencies from the environment_os_l3_publication.yml file and install os_l3_publication itself:

   .. code-block:: bash

    $ mamba env create -f tests/CI_docker/context/environment_os_l3_publication.yml
    $ mamba activate os_l3_publication
    $ pip install .


This is the preferred method to install os_l3_publication, as it always installs the most recent stable release and
automatically resolves all the dependencies.


Using Anaconda or Miniconda
---------------------------

Using conda_ (latest version recommended), os_l3_publication is installed as follows:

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


2. Then clone the os_l3_publication source code:

   .. code-block:: bash

    $ git clone git@git.gfz-potsdam.de:grace_l3/os_l3_publication.git
    $ cd os_l3_publication


3. Create virtual environment for os_l3_publication and install all dependencies from the environment_os_l3_publication.yml file and install os_l3_publication itself:

   .. code-block:: bash

    $ conda env create -f tests/CI_docker/context/environment_os_l3_publication.yml
    $ conda activate os_l3_publication
    $ pip install .


.. note::

    os_l3_publication has been tested with Python 3.6+., i.e., should be fully compatible to all Python versions from 3.6 onwards.


.. _pip: https://pip.pypa.io
.. _Python installation guide: https://docs.python-guide.org/starting/installation/
.. _conda: https://conda.io/docs
.. _mamba: https://github.com/mamba-org/mamba
