# Getting started

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/TUM-utg/PyCAALP.git
cd PyCAALP
pip install -e .
```

Optional extras:

| Extra | For |
|---|---|
| `pip install -e ".[stl]"` | DoF matrices from STL files and the figures on the CAD model |
| `pip install -e ".[dev]"` | The tests (`pytest`) |

## Describe an assembly

An assembly is a JSON file with its parts and joints. `data/example/example_parts.json` is the smallest complete one:

```json
{
    "parts": {
        "P1": {"weight": 1, "handling": 1},
        "P2": {"weight": 0.1, "handling": 3},
        "P3": {"weight": 0.5, "handling": 2}
    },
    "joints": {
        "joint1": {"parts": ["P1", "P2"], "technology": "WELD1", "time": 100, "tolerance": 1},
        "joint2": {"parts": ["P2", "P3"], "technology": "WELD2", "time": 50, "tolerance": 5}
    }
}
```

- Each part has a `weight` and a `handling` value; higher handling means a more fragile part.
- Each joint has two `parts`, a `technology`, a `time` and a `tolerance`; a higher tolerance value means a tighter tolerance.
- There can be only one joint between the same two parts, and the parts must form one connected graph.

## Plan it

Run this from the repository's root folder:

```python
from pycaalp import create_assembly_digraph, optimize, station_plan

# Every valid assembly sequence, with the engineering weights (mu, sum 1)
assembly_digraph = create_assembly_digraph(
    file_name="data/assembly_1/assembly_1_2_tech_parts.json",
    w_tech=1.0, w_hand=0.0, w_tol=0.0, w_mass=0.0,
)

# Choose the sequence and balance the station times
result, best_path = optimize(
    assembly_digraph=assembly_digraph,
    num_phases=3,     # number of stations
    w_balanced=0.5,   # lambda: 0 only the sequence counts, 1 only the station times
    full_result_output=True,
)

for row in station_plan(assembly_digraph, best_path):
    print(row["step"], row["station"], row["joint"], row["parts"], row["time"])
```

`best_path` has one list per station, with its joints in assembly order as part pairs. `result` holds all values of the solution, such as `absolute_time_per_phase` (the time of each station) and `objective`.

## With the collision check

Pass a DFM file with the DoF matrices and free directions of the joints:

```python
assembly_digraph = create_assembly_digraph(
    file_name="data/assembly_2/assembly_2_parts.json",
    dfm_file="data/assembly_2/assembly_2_dfm.json",
)
```

The default check, `collision_method="directions"`, keeps a step only if the new part can be moved in along one direction that is free at all its joints to parts already in place. To make a DFM file for your own assembly from its STL files, see [Generating the DFM file](guide/extending.md#generating-the-dfm-file).

## Large assemblies

The full MIP can take hours for large assemblies such as Assembly 2 (17 joints). `optimize_reduced` takes the same arguments plus `subgraph_percentage`, and solves the MIP on a small, deterministic part of the digraph. Its result is always a valid sequence, but not necessarily the optimum.

## Figures

```python
from pycaalp import plot_plan, plot_sequence, plot_cad_sequence

plot_plan(assembly_digraph, best_path, file="plan.png")          # part graph by station
plot_sequence(assembly_digraph, best_path, file="sequence.gif")  # step by step
plot_cad_sequence(assembly_digraph, best_path, file="cad.gif",   # on the CAD model
                  stl_source="path/to/stl/folder")
```
