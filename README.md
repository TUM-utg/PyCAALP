# PyCAALP (Computer-Aided Assembly Line Planning)

[![CI](https://github.com/TUM-utg/PyCAALP/actions/workflows/python-package-conda.yml/badge.svg)](https://github.com/TUM-utg/PyCAALP/actions/workflows/python-package-conda.yml)
[![codecov](https://codecov.io/gh/TUM-utg/PyCAALP/branch/main/graph/badge.svg)](https://codecov.io/gh/TUM-utg/PyCAALP)
[![Docs](https://github.com/TUM-utg/PyCAALP/actions/workflows/docs.yml/badge.svg)](https://tum-utg.github.io/PyCAALP/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.jmsy.2026.09.019-blue)](https://doi.org/10.1016/j.jmsy.2026.09.019)

A Unified Framework for Automated Assembly Sequence and Production Line Planning using Graph-based Optimization

## About

__PyCAALP__ is an open-source, Python-based framework designed to solve the Assembly Sequence Planning (ASP) and Production Line Planning (PLP) problems simultaneously.

Traditionally, product design and production planning are treated as separate sequential stages.
__PyCAALP__ bridges this gap by transforming the physical assembly definition into a graph-based optimization problem.
It uses a Mixed-Integer Programming (MIP) formulation to balance manufacturing station times while respecting critical engineering constraints.

This framework is capable of handling complex industrial assemblies by integrating kinematic boundary conditions (collision detection) and applying heuristic reduction techniques to ensure scalability.

## Features

__Unified Optimization__: Solves ASP and PLP in a single workflow using a weighted directed graph approach.

__Geometric Feasibility__: Built-in collision detection using Degree-of-Freedom (DoF) matrices to prune infeasible sequences automatically.

__Constraint Management__: Supports Engineering constraints (handling fragility, tolerance accumulation, part mass, technology switching - engineering factor $\mu$).

__Scalable__: Includes a deterministic, path-guided edge reduction to handle complex assemblies with massive solution spaces.

__Customizable__: Flexible trade-off between sequence quality and assembly line efficiency via the time-balancing factor ($\lambda$)

## Installation

Python 3.10 or newer is required. To use PyCAALP and run the examples:

```bash
git clone https://github.com/TUM-utg/PyCAALP.git
cd PyCAALP
pip install -e ".[dev]"
```

With `-e`, your changes to the code take effect without reinstalling. Extracting DoF matrices from STL files needs extra libraries: `pip install -e ".[stl]"`.

> [!NOTE]
> A PyPI package release is planned for the near future.

## Usage

Run this from the repository's root folder:

```python
from pycaalp import create_assembly_digraph, optimize, station_plan

# Generate the weighted assembly directed graph
assembly_digraph = create_assembly_digraph(
    file_name="data/assembly_1/assembly_1_2_tech_parts.json",
    # dfm_file="...",  # optional DoF matrices, for the collision check
    # Engineering weights (mu); they must sum to 1
    w_tech=1.0,
    w_hand=0.0,
    w_tol=0.0,
    w_mass=0.0,
)

# Select the assembly sequence and balance the station times
result, best_path = optimize(
    assembly_digraph=assembly_digraph,
    num_phases=3,  # number of stations
    w_balanced=0.5,  # time-balancing factor (lambda)
    full_result_output=True,
)

# One row per joint, in assembly order
for row in station_plan(assembly_digraph, best_path):
    print(row["station"], row["joint"], row["parts"], row["time"])
```

For larger assemblies, the full MIP can take hours. `optimize_reduced` takes the same arguments, plus `subgraph_percentage`, and solves the MIP on a small part of the digraph. The result is always a valid sequence, but it is not guaranteed to be the optimum.

`result` consists of all the solution's attributes:  _'operations', 'technology', 'handling', 'tolerance', 'time', 'absolute_handling', 'absolute_tolerance', 'absolute_time', 'mass', 'absolute_mass', 'phase', 'operations_per_phase', 'time_per_phase', 'absolute_time_per_phase', 'alpha', 'objective', 'digraph_weights', 'equal_effect_factor', 'scip_status', 'scip_gap'_

`best path` is a list consisting of `num_phases` lists. Each list consists of the joints/operations that take place at the current phase, in assembly order, as part tuples, i.e., `[[(partA, partB), (partB, partC)], [...], ... ]`

## Examples

The scripts in [`examples/`](examples/README.md) cover the main features, with their expected output. Start with `python examples/run_assembly_1.py`.

To extend PyCAALP, see [`EXTENDING.md`](EXTENDING.md). The documentation, with the API reference, is at [tum-utg.github.io/PyCAALP](https://tum-utg.github.io/PyCAALP/).

## Citation

```bibtex
@article{hartmann2026pycaalp,
  title   = {A unified framework for automated assembly sequence and production line planning using graph-based optimization},
  author  = {Hartmann, Christoph and Demetriades, Marios and Pr{\"u}fer, Kevin and Zhang, Zichen and Spindler, Klaus and Weltge, Stefan},
  journal = {Journal of Manufacturing Systems},
  volume  = {89},
  pages   = {540--553},
  year    = {2026},
  issn    = {0278-6125},
  doi     = {10.1016/j.jmsy.2026.09.019},
  url     = {https://www.sciencedirect.com/science/article/pii/S027861252600258X}
}
```

## License

This project is released under the MIT License.  
Copyright (c) 2025  
Chair of Metal Forming and Casting (UTG),
Technical University of Munich (TUM).

## Contact

__Project Maintainer:__ Marios Demetriades [@MariosDem](https://github.com/MariosDem)

* __Bug Reports & Feature Requests:__ Please open an issue on the [GitHub Issue Tracker](https://github.com/TUM-utg/PyCAALP/issues).

__Research Coordinator:__ Dr.-Ing. Christoph Hartmann

* __Institution:__ Chair of Metal Forming and Casting, Technical University of Munich
* __Research & Collaboration Inquiries:__ Email [christoph.hartmann@utg.de](mailto:christoph.hartmann@utg.de).
