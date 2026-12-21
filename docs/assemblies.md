# Assemblies

The assemblies in `data/`, drawn as in the JMS paper. Each part is a node and each joint an edge. The first figure of each assembly shows its joints with their welding length (`w_len`, the joining time in mm), tolerance (`tol`) and technology (`tech`). The second shows its parts with their mass and handling. Higher handling and tolerance values mean more fragile parts and tighter tolerances.

Parts and joints are numbered in the order of the parts JSON. `examples/part_graphs.py` draws these figures.

## Example

`data/example/example_parts.json`, the smallest complete input file (see [Getting started](getting-started.md#describe-an-assembly)).

![Example: joints and their attributes](https://github.com/TUM-utg/PyCAALP/raw/main/examples/figures/part_graphs_example_joints.png)

![Example: parts and their attributes](https://github.com/TUM-utg/PyCAALP/raw/main/examples/figures/part_graphs_example_parts.png)

## Assembly 1

`data/assembly_1/assembly_1_2_tech_parts.json`: 14 parts and 13 joints, with two technologies (MAG and MAG2). Its joints form no loop (a tree), and each part has at most three joints.

![Assembly 1: joints and their attributes](https://github.com/TUM-utg/PyCAALP/raw/main/examples/figures/part_graphs_assembly_1_joints.png)

![Assembly 1: parts and their attributes](https://github.com/TUM-utg/PyCAALP/raw/main/examples/figures/part_graphs_assembly_1_parts.png)

| Part | | Part | | Part | |
|---|---|---|---|---|---|
| P1 | 3268741 | P6 | 3520162 | P11 | 3422998 |
| P2 | 3425762 | P7 | 3307092 | P12 | 2495223X |
| P3 | 1966592X | P8 | 3268740 | P13 | 1353870_01 |
| P4 | 3452192 | P9 | 3524054 | P14 | 2245784X |
| P5 | 1353870 | P10 | 3179975 | | |

| Joint | Parts | Joint | Parts |
|---|---|---|---|
| J1 | P1 – P2 | J8 | P6 – P9 |
| J2 | P1 – P3 | J9 | P9 – P10 |
| J3 | P3 – P4 | J10 | P10 – P11 |
| J4 | P4 – P5 | J11 | P11 – P12 |
| J5 | P4 – P6 | J12 | P11 – P13 |
| J6 | P6 – P7 | J13 | P12 – P14 |
| J7 | P8 – P9 | | |

## Assembly 2

`data/assembly_2/assembly_2_parts.json`: 15 parts and 17 joints, all MAG. The joints form loops, so the order in which parts are added matters for the collision check (see [Collision check](guide/extending.md#collision-check)).

![Assembly 2: joints and their attributes](https://github.com/TUM-utg/PyCAALP/raw/main/examples/figures/part_graphs_assembly_2_joints.png)

![Assembly 2: parts and their attributes](https://github.com/TUM-utg/PyCAALP/raw/main/examples/figures/part_graphs_assembly_2_parts.png)

| Part | | Part | | Part | |
|---|---|---|---|---|---|
| P1 | 1769119X | P6 | 1618293XA | P11 | 1769156X |
| P2 | 1769143X | P7 | 1769154X | P12 | 1769115X |
| P3 | 1280322X | P8 | 1911442X | P13 | 1769142X |
| P4 | 1618293XB | P9 | 2284176X | P14 | 1769141X |
| P5 | 1885921X | P10 | 2287314X | P15 | 1769146X |

| Joint | Parts | Joint | Parts | Joint | Parts |
|---|---|---|---|---|---|
| J1 | P1 – P2 | J7 | P7 – P8 | J13 | P5 – P12 |
| J2 | P2 – P3 | J8 | P7 – P9 | J14 | P13 – P14 |
| J3 | P2 – P4 | J9 | P9 – P10 | J15 | P14 – P15 |
| J4 | P2 – P5 | J10 | P7 – P11 | J16 | P5 – P15 |
| J5 | P5 – P6 | J11 | P5 – P13 | J17 | P7 – P14 |
| J6 | P5 – P7 | J12 | P2 – P12 | | |
