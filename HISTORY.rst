.. SPDX-License-Identifier: GPL-3.0-or-later
.. FileType: DOCUMENTATION
.. SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
.. SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam



=======
History
=======

1.1.2 (2025-12-11)
------------------
* Fixed Pydantic checks for mode="after"
* Fixed missing output files for more than one filter

1.1.1 (2025-12-03)
------------------
* Fixed Python 3.10/3.11 incompatibility related to nested string literals.
* Added PyPI badges to README.
* Added Python 3.14 compatibility.

1.1.0 (2025-12-01)
------------------
* Publication of first release
* DOI and citation added

1.0.2 (2025-11-24)
------------------
* switch from urlchecker to lychee
* Revised package build procedure.
* Implemented automatic download of resource files on the user's local machine.

1.0.1 (2025-11-20)
------------------
* Add removal of s2 aliased signal (161d signal)
* Replacement of low degree harmonics (c20 and c30)
* Splitting of utils.py in several subfiles
* Adding scaling factors "one", "geo", "pre" to SH Analysis and SH Synthesis
* Add Degree-1-Terms estimation
* Add VDK filter
* Improve documentation
* Move test files to git LSF

1.0.0 (2025-10-22)
------------------
* Add ocean pipeline
* Add solving for the sea level equation
* Revised the entire package structure and also reflected the new structure in the tests.
* Added Remove Coseismic functionality

0.2.0 (2025-09-30)
------------------
* Full processing pipeline from L2 to L3 (Ice and TWS) working
* Add ice processing pipeline
* Add tws processing pipeline
* Moved def folder into actual package folder and refactored it into "resources".
* Added command line argument parser.

0.1.5 (2025-09-18)
------------------
* Add SH Synthesis incl. Legendre polynomials

0.1.4 (2025-09-17)
------------------
* Add filtering functions

0.1.3 (2025-09-10)
------------------
* Define def with default auxillary input fields
* Adapt config to need of main function
* Add GIA correction
* Add utils functions for time
* Add additional tests to raise test coverage

0.1.2 (2025-09-02)
------------------
* Added ice mask to config
* Grid Objects Grid2DObject and Grid3DObject
* Improved test files

0.1.1 (2025-07-21)
------------------

* Added config file including checks
* Added logging and basic main function


0.1.0 (2024-11-07)
------------------

* Package skeleton created with https://github.com/fernlab/cookiecutter-py-package.
