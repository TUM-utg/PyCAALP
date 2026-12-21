# Examples

Install PyCAALP first (`pip install -e .` in the repository's root folder). Then run any example, for instance:

```bash
python examples/run_assembly_1.py
```

| Script | Shows | Run time |
|---|---|---|
| `run_assembly_1.py` | The basic workflow. **Start here.** | 5 s |
| `weights_and_lambda.py` | What the engineering weights and lambda change | 10 s |
| `number_of_stations.py` | Lines with 2 to 6 stations | 5 s |
| `reduced_vs_full_mip.py` | Speed and quality of the edge reduction | 25 s |
| `two_subassemblies.py` | Two subassemblies at the same time, in the digraph only | 3 s |
| `assembly_2_collision_check.py` | A larger assembly with the collision check (`"directions"`, regenerated DoF matrices) | 6 min |
| `assembly_1_cad_sequence.py` | The Assembly 1 plan on the CAD model, step by step (needs `pip install -e ".[stl]"` and the STL files of Assembly 1, which are not public) | 45 s |
| `assembly_2_cad_sequence.py` | The same for Assembly 2 | 8 min |
| `part_graphs.py` | The part graphs of the assemblies with their joint and part attributes, as in the JMS paper | 5 s |
| `collision_check_notes.py` | The `"notes"` collision check step by step for part P12 (see `collision_check_notes.md`) | 5 s |

Assembly 1 has 14 parts and 13 joints, Assembly 2 has 15 parts and 17 joints. Their joint times are welding lengths in mm. Run times are from one desktop computer, and log messages are left out of the outputs below. Each example first prints its problem settings (data files, collision check, the engineering weights mu of the sequence (ASP), the number of stations and lambda of the line (PLP), and the solver); this block is shown for the first example and, with the edge reduction of `optimize_reduced`, for `assembly_2_collision_check.py`. Use `print_settings` in your own scripts in the same way. `run_assembly_1.py` and `assembly_2_collision_check.py` also save three figures in [`figures/`](figures/): `<script>_plan.png` (`plot_plan`) shows the parts and joints of the assembly, each joint colored by its station and numbered by its assembly step; `<script>_sequence.png` (`plot_sequence`) shows the assembly after each step, one panel per joint; `<script>_sequence.gif` shows the same steps as an animation (`plot_sequence` with a `.gif` file name). The figures of both examples are shown below their outputs. If several solutions are equally good, yours may list a different one with the same objective.

## `run_assembly_1.py`

The columns are the step, the station, the joint, its two parts, the technology and the time.

```text
Problem settings
  Parts file           data/assembly_1/assembly_1_2_tech_parts.json
  Assembly             14 parts, 13 joints, total joining time 2156.85
  Collision check      off (no DoF matrices)
  Subassemblies        up to 1
  ASP weights (mu)     tech 1, hand 0, tol 0, mass 0
  Digraph              343 nodes, 1,105 edges
  Stations             3
  PLP weight (lambda)  0.5
  Solver               optimize
  Edge reduction       none (full MIP on all edges)
  MIP                  SCIP, relative gap 0 (optimum of the digraph)

 1  station 1  joint6   3520162 + 3307092    MAG    100.48
 2  station 1  joint8   3520162 + 3524054    MAG    166.00
 3  station 1  joint9   3524054 + 3179975    MAG    166.00
 4  station 1  joint10  3179975 + 3422998    MAG    184.63
 5  station 1  joint12  3422998 + 1353870_01 MAG2    94.20
 6  station 2  joint11  3422998 + 2495223X   MAG    235.50
 7  station 2  joint5   3452192 + 3520162    MAG    242.00
 8  station 2  joint3   1966592X + 3452192   MAG    244.92
 9  station 3  joint13  2495223X + 2245784X  MAG    166.00
10  station 3  joint2   3268741 + 1966592X   MAG    244.92
11  station 3  joint1   3268741 + 3425762    MAG2   108.00
12  station 3  joint7   3268740 + 3524054    MAG2   110.00
13  station 3  joint4   3452192 + 1353870    MAG2    94.20
Station 1: 711.31
Station 2: 722.42
Station 3: 723.12
Objective: 0.8991
```

![Assembly 1: joints colored by station and numbered by assembly step](figures/run_assembly_1_plan.png)

![Assembly 1 step by step: filled parts are in place, the outlined joint is the new one](figures/run_assembly_1_sequence.png)

The same steps as an animation: [`figures/run_assembly_1_sequence.gif`](figures/run_assembly_1_sequence.gif).

## `weights_and_lambda.py`

`C_eng` is the engineering cost of the sequence, and `C_time` is the scaled longest station time. Compare `C_eng` only between rows with the same priority, because each priority measures a different cost.

```text
priority    lambda  tech.changes  max.station.time  C_eng   C_time
technology  0.1     1             753.40            0.8934  0.9362
technology  0.5     3             723.12            0.8997  0.8985
technology  0.9     3             723.12            0.8997  0.8985
handling    0.1     6             780.81            1.5045  1.6340
handling    0.5     6             758.63            1.5115  1.5876
handling    0.9     8             722.42            2.1521  1.5118
tolerance   0.1     5             752.13            0.8227  0.8607
tolerance   0.5     5             752.13            0.8227  0.8607
tolerance   0.9     7             722.42            0.9354  0.8267
mass        0.1     7             794.92            0.4627  0.5115
mass        0.5     7             794.92            0.4627  0.5115
mass        0.9     5             731.84            0.6067  0.4710
equal       0.1     2             752.13            1.2362  1.2846
equal       0.5     3             747.12            1.2544  1.2760
equal       0.9     6             722.42            1.4853  1.2338
```

With technology as the priority and a small lambda, the sequence changes technology only once, which is the minimum for two technologies. A higher lambda gives shorter station times, at a higher engineering cost.

## `number_of_stations.py`

```text
stations  max.station.time  lower.bound  joints per station
2         1092.52           1078.42      [6, 7]
3         722.42            718.95       [5, 3, 5]
4         581.12            539.21       [3, 4, 3, 3]
5         447.12            431.37       [3, 3, 2, 2, 3]
6         408.00            359.47       [2, 2, 2, 2, 2, 3]
```

## `reduced_vs_full_mip.py`

The columns are the solving time, the objective (lower is better) and the gap to the full MIP.

```text
full MIP     21.0 s  1.2581
  1% edges    0.3 s  1.2652  gap 0.56%
  3% edges    0.3 s  1.2652  gap 0.56%
 10% edges    0.6 s  1.2652  gap 0.56%
 20% edges    0.6 s  1.2587  gap 0.04%
```

## `two_subassemblies.py`

```text
Up to 1 subassemblies: 343 nodes, 1105 edges, cheapest sequence 1.2279
  joint4   subassemblies before: 0
  joint3   subassemblies before: 1
  joint5   subassemblies before: 1
  joint6   subassemblies before: 1
  joint8   subassemblies before: 1
  joint7   subassemblies before: 1
  joint9   subassemblies before: 1
  joint10  subassemblies before: 1
  joint11  subassemblies before: 1
  joint13  subassemblies before: 1
  joint2   subassemblies before: 1
  joint1   subassemblies before: 1
  joint12  subassemblies before: 1

Up to 2 subassemblies: 2430 nodes, 11234 edges, cheapest sequence 1.1082
  joint4   subassemblies before: 0
  joint13  subassemblies before: 1
  joint3   subassemblies before: 2
  joint5   subassemblies before: 2
  joint6   subassemblies before: 2
  joint8   subassemblies before: 2
  joint9   subassemblies before: 2
  joint2   subassemblies before: 2
  joint11  subassemblies before: 2
  joint10  subassemblies before: 2
  joint7   subassemblies before: 1
  joint1   subassemblies before: 1
  joint12  subassemblies before: 1
```

With two subassemblies allowed, the digraph has about ten times as many edges and contains a cheaper sequence.

## `assembly_2_collision_check.py`

```text
Problem settings
  Parts file           data/assembly_2/assembly_2_parts.json
  Assembly             15 parts, 17 joints, total joining time 2689
  Collision check      directions (DoF matrices: data/assembly_2/assembly_2_dfm.json)
  Subassemblies        up to 1
  ASP weights (mu)     tech 0.25, hand 0.25, tol 0.25, mass 0.25
  Digraph              17,083 nodes, 109,672 edges
  Stations             3
  PLP weight (lambda)  0.8
  Solver               optimize_reduced
  Edge reduction       adaptive path-guided subgraph (JMS paper, Sec. 5.5)
    1. bl-union        Yen paths on the blended weight, lambda grid 0, 0.5, 1; until 2 rounds add no new edge
    2. diverse         penalized rerouting at lambda = 0.8, penalty 0.5; until the budget is reached
    Subgraph budget    1 % of the edges (about 1,097 of 109,672)
  MIP                  SCIP, relative gap 0 (optimum of the subgraph)

 1  station 1  joint12  1769143X + 1769115X        52.00
 2  station 1  joint1   1769119X + 1769143X       200.00
 3  station 1  joint2   1769143X + 1280322X        75.00
 4  station 1  joint4   1769143X + 1885921X       560.00
 5  station 2  joint6   1885921X + 1769154X       560.00
 6  station 2  joint10  1769154X + 1769156X       158.00
 7  station 2  joint7   1769154X + 1911442X       133.00
 8  station 2  joint13  1885921X + 1769115X        52.00
 9  station 3  joint8   1769154X + 2284176X       240.00
10  station 3  joint9   2284176X + 2287314X       240.00
11  station 3  joint3   1769143X + 1618293XB       93.00
12  station 3  joint16  1885921X + 1769146X        25.00
13  station 3  joint15  1769141X + 1769146X        50.00
14  station 3  joint14  1769142X + 1769141X        50.00
15  station 3  joint17  1769154X + 1769141X        25.00
16  station 3  joint11  1885921X + 1769142X       101.00
17  station 3  joint5   1885921X + 1618293XA       75.00
Station 1: 887.00
Station 2: 903.00
Station 3: 899.00
Objective: 0.9532
```

![Assembly 2: joints colored by station and numbered by assembly step](figures/assembly_2_collision_check_plan.png)

![Assembly 2 step by step: filled parts are in place, the outlined joint is the new one](figures/assembly_2_collision_check_sequence.png)

The same steps as an animation: [`figures/assembly_2_collision_check_sequence.gif`](figures/assembly_2_collision_check_sequence.gif).

## `assembly_1_cad_sequence.py` and `assembly_2_cad_sequence.py`

These draw the plans of `run_assembly_1.py` and `assembly_2_collision_check.py` on the STL files of the parts. `plot_cad_sequence` saves an animation: the product after each step, every part in the color of its station, with the new part moving in along a direction that is free at all its joints, and the new part alone on the right. `plot_cad_parts` draws only the parts, in the order they are added. They print nothing but the folder of the figures.

The STL files of Assembly 2 are read from `pycaalp/freedom_matrices_stl_based/35up_data.zip`. The STL files of Assembly 1 are not public and not in the repository, so `assembly_1_cad_sequence.py` only runs if you have them in `data/assembly_1/stl`. Its DoF matrices, `data/assembly_1/assembly_1_dfm.json`, are included (see "Generating the DFM file" in [`EXTENDING.md`](../EXTENDING.md)). Assembly 1 is a tree (its joints form no loop), so the collision check keeps every sequence; its plan is the one of `run_assembly_1.py`, or another with the same objective.

![Assembly 2 on the CAD model, step by step](figures/assembly_2_cad_sequence.gif)

![Assembly 2: the parts in the order they are added](figures/assembly_2_cad_sequence_parts.png)

## `part_graphs.py`

The part graphs as in the JMS paper: one figure with the joints and a table of their welding length, tolerance and technology, and one with the parts and a table of their mass and handling. Parts and joints are numbered in the order of the parts JSON; the script prints which part and joint each number stands for (shown here for Assembly 2).

```text
Assembly 2: 15 parts, 17 joints
  P1 1769119X, P2 1769143X, P3 1280322X, P4 1618293XB, P5 1885921X, P6 1618293XA, P7 1769154X, P8 1911442X, P9 2284176X, P10 2287314X, P11 1769156X, P12 1769115X, P13 1769142X, P14 1769141X, P15 1769146X
  J1 1769119X-1769143X, J2 1769143X-1280322X, J3 1769143X-1618293XB, J4 1769143X-1885921X, J5 1885921X-1618293XA, J6 1885921X-1769154X, J7 1769154X-1911442X, J8 1769154X-2284176X, J9 2284176X-2287314X, J10 1769154X-1769156X, J11 1885921X-1769142X, J12 1769143X-1769115X, J13 1885921X-1769115X, J14 1769142X-1769141X, J15 1769141X-1769146X, J16 1885921X-1769146X, J17 1769154X-1769141X
```

![Assembly 1: joints and their attributes](figures/part_graphs_assembly_1_joints.png)

![Assembly 1: parts and their attributes](figures/part_graphs_assembly_1_parts.png)

![Assembly 2: joints and their attributes](figures/part_graphs_assembly_2_joints.png)

![Assembly 2: parts and their attributes](figures/part_graphs_assembly_2_parts.png)

The figures of the example assembly are `figures/part_graphs_example_joints.png` and `figures/part_graphs_example_parts.png`. All of them are also on the [Assemblies](https://tum-utg.github.io/PyCAALP/assemblies/) page of the documentation.
