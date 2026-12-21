# PyCAALP

**Computer-Aided Assembly Line Planning**: joint assembly sequence planning (ASP) and production line planning (PLP) with graphs and mixed-integer programming.

PyCAALP turns the parts and joints of a product into a directed graph of every possible assembly sequence, and then chooses a sequence and assigns its joints to stations in one optimization. It is the code of the paper [*A unified framework for automated assembly sequence and production line planning using graph-based optimization*](https://doi.org/10.1016/j.jmsy.2026.09.019) (Journal of Manufacturing Systems, 2026).

![Assembly 2 on the CAD model, step by step, in the colors of its three stations](https://github.com/TUM-utg/PyCAALP/raw/main/examples/figures/assembly_2_cad_sequence.gif)

## What it does

- **One optimization for sequence and line.** A weighted digraph holds every valid assembly sequence, and a MIP picks one and balances the station times.
- **Geometric feasibility.** A collision check on DoF matrices and free directions, generated from the STL files of the parts, removes sequences in which a part cannot be put in place.
- **Engineering constraints.** Technology changes, handling, tolerances and part mass weight the sequence (the factors $\mu$).
- **A trade-off you choose.** $\lambda$ sets how much the station times count against the engineering cost of the sequence.
- **Large assemblies.** `optimize_reduced` solves the MIP on a deterministic, path-guided part of the digraph.
- **Figures.** The plan as a part graph, step by step, or on the CAD model.

## Where to go next

| | |
|---|---|
| [Getting started](getting-started.md) | Install PyCAALP, describe an assembly, and plan it |
| [Examples](examples.md) | Scripts with their outputs and figures |
| [Extending PyCAALP](guide/extending.md) | From the paper to the code, the collision check, and the DFM generator |
| [API reference](api/planning.md) | The functions and their arguments |
| [Citing](citing.md) | How to cite PyCAALP |
