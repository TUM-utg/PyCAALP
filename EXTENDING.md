# Extending PyCAALP

This guide is for students and researchers who want to add to PyCAALP. It explains how the code is organized, where common extensions fit, and what to watch out for.

## Getting started

1. Fork the repository, create your own branch, and install it with `pip install -e ".[dev]"`.
2. Run `python examples/run_assembly_1.py`, then the other [examples](examples/README.md).
3. Read the [paper](https://doi.org/10.1016/j.jmsy.2026.09.019) next to the code, using the table below.
4. Run `pytest` before and after your changes. The full suite takes about 5 minutes.

## From the paper to the code

| Step | Code |
|---|---|
| Part graph and normalized attributes | `read_graph_from_json` in `gapp/read_write.py`, `normalize_attributes` in `gapp/filtering.py` |
| DoF matrices from STL files | `freedom_matrices_stl_based/` |
| Digraph generation, single-piece flow | `create_assembly_digraph` in `gapp/assembly_digraph.py` |
| Engineering edge weight | `calculate_di_edge_weight` in `gapp/assembly_digraph.py` |
| Collision check | `complete_collision_check` in `gapp/freedom_matrices.py` |
| Path enumeration and blended weights | `gapp/paths.py` |
| Edge reduction | `time_balancing/subgraph_mip.py`, `find_adaptive_protected_edges` in `gapp/filtering.py` |
| MIP: variables, objective, constraints | `add_vars`, `set_objective`, `set_constraints` in `time_balancing/model.py` |

All paths are inside `pycaalp/`. The functions to call from your own scripts are in `pycaalp/run.py`.

## How the digraph works

- Each node is a state of the assembly, named `layer_index`. The layer is the number of joints made so far: `0_1` is the empty start, and `13_1` is the finished assembly for 13 joints.
- Each edge adds one joint, so every path from start to end is one assembly sequence.
- `assembly_digraph.assembly_digraph` is this digraph. `assembly_digraph.graph` is the part graph, where nodes are parts and edges are joints.
- Edge attributes of the digraph: `operation` (the joint, as a pair of parts), `edge_weight` (engineering cost), `connected_subgraphs` (number of subassemblies before the joint is added).

## Input data

`data/example/example_parts.json` is the smallest complete input file. Each part has a `weight` and a `handling` value. Each joint has two `parts`, a `technology`, a `time` and a `tolerance`. Higher handling and tolerance values mean more fragile parts and tighter tolerances.

There can be only one joint between the same two parts, and the parts must form one connected graph.

## Where common extensions fit

**New part attributes** (for example stiffness or size, computed from CAD):

1. Add the value to the JSON file, and read it in `read_graph_from_json`. A joint currently takes the higher value of its two parts.
2. Normalize it in `normalize_attributes`.
3. Add its weight to `AssemblyDigraph.__init__`, and its term to `calculate_di_edge_weight`.

`mass` was added this way, so searching for `mass` shows every place to change. To only replace how `handling` is obtained, write new values to the JSON file; the code does not need to change.

**Subassemblies built in parallel:** `num_par_ass=2` already allows two subassemblies in the digraph (`examples/two_subassemblies.py`). The MIP still places all joints on one line, one after the other, so it needs new variables or constraints.

**Parallel stations, or an open number of stations:** the number of stations is fixed, and `alpha` is the longest station time. Station copies and their cost belong in `add_vars`, `set_objective` and the last constraint of `set_constraints`.

**Other time models** (for example transfer, tool changes, random times): every joint has one fixed time, used in the last constraint of `set_constraints`. The edge reduction also uses these times (`set_blended_weights` in `gapp/paths.py`), so change both.

**Times that depend on the state** (a joint takes longer or shorter depending on what is already assembled): store the time on each digraph edge instead of on the joint, and use it in the MIP. The time done at a node is then no longer the sum of its joints (`compute_cumulative_operation_time` in `gapp/paths.py`), because it depends on the sequence that led to the node. A dynamic program over the edges can replace it: going backwards from the finished assembly gives, for every node, the shortest and longest time still to do, and the edge reduction can use those ranges.

**Simulation of the planned line:** `station_plan` returns the station, joint and time of every step, which is the input a simulation needs.

**DoF matrices and free directions for a new assembly:** run `regenerate_dfm_json` on the parts JSON and a folder with one STL file per part (see "Generating the DFM file" below). It writes the JSON that `dfm_file` expects. The older `DOFMatrixGenerator` in `freedom_matrices_stl_based/` needs the joints and their frames as CSV files and returns a Python dictionary instead.

## What to watch out for

- **Run time grows quickly.** The digraph generation tests every combination of joints, so each extra joint at least doubles the work. 13 joints take under a second, and 17 joints take several minutes. Start with a small assembly.
- **Mass is included by default.** The edge weight in the paper (Eq. 3) has three terms: technology, handling and tolerance. The code has `mass` as a fourth, and each weight defaults to 0.25. Set all four when you compare results.
- **Solving time varies a lot** with `num_phases` and `w_balanced`. Use `optimize_reduced` while developing, and compare with `optimize` on a small case.
- **`time_balancing/digraph_reduction.py` and `time_balancing/sp_var_weigh_constants_mix.py` do not work.** They are old code that imports a module which no longer exists.
- **The default collision check is `"directions"`.** It needs a DFM file with free directions: `data/assembly_1/assembly_1_dfm.json` and `data/assembly_2/assembly_2_dfm.json` have them. The DFM file of the JMS paper is no longer in the repository: to reproduce the published results, take `data/assembly_2/assembly_2_dfm.json` from the `main` branch (`git show main:data/assembly_2/assembly_2_dfm.json > paper_dfm.json`) and pass it with `collision_method="jms"`.

## Collision check

`create_assembly_digraph(..., collision_method=...)` selects the check. It is used only when a `dfm_file` is given. The default is `"directions"`.

| `collision_method` | What it does | Assembly 2 |
|---|---|---|
| `"jms"` | The check used for the results of the JMS paper. It has known bugs: it can take the other part's DoF matrix, and it mixes translation and rotation entries. | 36,280 edges with the paper's DFM file (the paper reports 134,216, which also counts the edges of unreachable states; see below) |
| `"notes"` | The method of the DFM notes: convert each other joint's free translations to the new joint's coordinates, then compare the number of free + and − directions. | No feasible sequence |
| `"directions"` (default) | Is one direction free at all joints of the new part? Needs a DFM file with free directions. | 109,672 edges |

**Unreachable states.** The digraph is built from the finished assembly backwards. With a collision check, some states have edges towards the finished assembly, but none from the empty start, because every way of adding their last part collides. No sequence passes through them, so `remove_unreachable_states` deletes them at the end of the construction. The usable sequences and the optimum of the full MIP stay the same. The edge counts are smaller than those of the JMS paper, which also counted these edges: 36,280 instead of 134,216 for `"jms"`. The edge budget of `optimize_reduced` (`subgraph_percentage`) is now a share of the usable edges.

**Times of the states.** Every node stores its assembled joints (node attribute `joints`), and the time done at a node is the sum of their times. Earlier versions summed the times along the edges from the empty start, which gave the unreachable states a time of 0. The edge reduction of `optimize_reduced` uses these times, so with `"jms"` it now gives a longest station of 901 mm for Assembly 2, where the paper reports 900 mm.

`examples/collision_check_notes.py` shows the `"notes"` check step by step for part 1769115X (P12), which blocks Assembly 2. `examples/collision_check_notes.md` explains in detail why P12 is rejected although it is easy to put on.

**Why counting directions fails.** A direction that is not aligned with the reference joint's axes has two or three non-zero components, so it "needs" more directions than the joint offers, even when the parts can move the same way. P12 can be put on from roughly world +z with both neighbors in place, but each check rejects it.

**The `"directions"` check: free directions tested on the meshes.**

Instead of 6 axis entries per part in each joint's own frame, each joint stores which directions out of one common list are free.

1. **Directions.** The DFM file has a top-level `"directions"` list of unit vectors in world coordinates, the same for all joints: 400 spread evenly over a sphere (about 10° apart), plus both directions of every joint axis. Pins and sleeves only accept directions within a few degrees of their axis, so the sphere directions alone can miss all of them: with only the 400, J1, J8 and J9 had no free direction. An axis is added unless it is within 0.01° of a listed direction; Assembly 2 has 490 directions and Assembly 1 478. The opposite of direction i is direction (i + n/2) mod n.
2. **Generation, once per joint** (from the STL files, by `regenerate_dfm_json`; below). Hold part q fixed and move part p along direction d in 0.5 mm steps until p is completely past q. d is free for p if no step makes the two meshes overlap (the shrink test, below). Each joint gets `"free_directions"`: per part, the indices of its free directions. q's list is the mirror of p's: d free for p ⇔ −d free for q.
   A free direction is a straight path, with the part kept in its assembled orientation and never tilted. The stored direction moves p away from q; p is inserted along the opposite one. A direction a few degrees off a pin's axis is free because of clearance or chamfers, and partly because of the test's own tolerances (the band, 0.5 mm steps); read it as "along the axis, with play", not as a separate way in. In Assembly 2 the largest free angle from the joint axis is 0° for J1 (only the axis), about 2° for J8 and J9, 3° for J4 and J6, 8° for J2 and 11–12° for J16 and J17. Parts that sit on a face (J3, J7, J11, J14: 107 to 212 free directions) can leave in a range of directions up to a half-sphere, so there the angle is a real choice.
3. **Check** (`directions_complete_collision_check` in `gapp/freedom_matrices.py`). When p is added through joint e and also has joints f₁ … f_k with parts already in place: free(p) = free(p, e) AND free(p, f₁) AND … AND free(p, f_k). The step is possible if at least one direction is left.

There are no frames, angles or counts in the check, free directions between the axes are found, pairs are mirrored by construction, and no part can jump past an obstacle. For P12, 112 of the 490 directions are free at both of its joints, around world +z, so it can be added with both neighbors in place. In Assembly 2, 26 of 42 pairs of joints on the same part share no direction, so the order still matters, but complete sequences exist.

Assembly 1 is a tree: its joints form no loop, so each new part has only one joint to the parts already in place. A direction is free at every joint (J8 and J9 have only their axis), so the check removes no sequence, and the plan is the same as without a DFM file.

Limits: straight movements only; only parts joined to p are checked, not other parts in the way; a way in that is narrower than about 10° and not along a joint axis can be missed; an overlap shallower than the band (0.06–0.13 mm in Assembly 2, 0.4–0.66 mm in Assembly 1) is not detected. A step that joins two parts that are both already placed is not checked again, but with the default `one_assembly_policy=True` (and `num_par_ass=1`) every state is one connected group, parts are added one at a time, and this joint was already in the AND when the later of the two parts was added (in the Assembly 2 plan: J13 at J4, J17 at J15, J11 at J14). What is not checked is joining two subassemblies (`num_par_ass` > 1), where several joints close at once; that would work the same way, with the AND over every joint between them, but is not implemented.

## Generating the DFM file

```
python -m pycaalp.freedom_matrices_stl_based.regenerate_dfm_json <input JSON> <STL folder> <output JSON>
```

The input is either an existing DFM file, whose joint frames are kept (Assembly 2), or the parts JSON of the assembly (Assembly 1: `data/assembly_1/assembly_1_2_tech_parts.json` with its STL files, which are not public and not in the repository). From a parts JSON, each joint frame is estimated from the contact of the two meshes: the origin is the center of the contact area, x the main contact normal, and z the direction along which the normals do not change, such as the axis of a pipe in a sleeve. The STL file of a part is `<part>.stl`, or, if the folder has a `stl_files.json`, the file it names for the part. The STL files of Assembly 2 are in `freedom_matrices_stl_based/35up_data.zip`. All joints take about 1 minute for Assembly 2 and a few minutes for Assembly 1.

The file has the DoF matrices (for `"jms"` and `"notes"`) and the free directions (for `"directions"`). Compared with `DOFMatrixGenerator`, the matrices are made with:

- the shrink test below, with no MeshLib boolean;
- 0.5 mm steps until the part is completely past the other part, instead of 5 large steps;
- rotations in steps that move no point more than 0.5 mm, up to 150°;
- only the first part of each joint is moved, and the second part's matrix is its mirror image (T+ ↔ T−, R+ ↔ R−);
- frames that are not orthonormal are replaced by the nearest orthonormal frames (in Assembly 2, J9 and J17: axes moved by 2–4°).

**The overlap test (`--overlap shrink`, the default).** STL parts are often open on purpose: a pipe with open ends, a sheet. So the test does not use an inside or a volume. Two meshes that fit, such as a pin in a hole, touch along their whole contact, and their flat triangles cross each other as soon as one moves, by up to the chord error: how far a triangle lies from the round surface it stands for. The test gives each joint a band of 0.05 mm plus the chord error of both meshes near the joint, and shrinks each closed mesh by it (each vertex moved against its normal; half each if both are closed). An open mesh is not shrunk, and its closed partner takes the whole band. Any contact of the shrunk meshes is then a collision. If both meshes are open, or the shrunk meshes still touch in the assembled position, the joint falls back to the depth rule below and is marked `"overlap_fallback"` in the file (no joint of Assembly 1 or 2 needs it). The band is stored per joint as `"overlap_band"`.

`--overlap depth` keeps the earlier rule: a contact is a collision if FCL's penetration depth is more than 0.05 mm deeper than in the assembled position. FCL's depth on meshes is computed per pair of triangles and is not a geometric depth: it blocked the round fits of J6 and J8 in Assembly 1 (no free direction, so no feasible sequence) and gave an overlap of 8 mm at J5 in the assembled position. In Assembly 2 the shrink test keeps every free direction of the depth rule, adds 0 to 6 per joint, and gives the same digraph (same nodes, edges, weights) and plan. `data/dfm_candidates/` has the files of both rules, the previous Assembly 2 file and the comparison.

**The DoF matrices of the JMS paper** (`data/assembly_2/assembly_2_dfm.json` on the `main` branch, made with `DOFMatrixGenerator`) have known issues:

- For 11 of 17 joints, the two parts' translations are not mirror images, as they should be. The generator moves a part by 0.4 to 2 times its own size, so a large part can jump past a small one and the direction counts as free.
- The axes of joints 8 and 9 have a typo (0.0077 instead of 0.077), and the x and y axes of joint 17 are not perpendicular.
- The generator treated a failed MeshLib boolean as "no overlap". For 1769143X at joint 12 (joint14 in the generator's CSV), moved along −y, the boolean fails at 14–16 mm with "Bad contour … self-intersections" and returns volume 0, between steps with about 300 mm³ overlap, so a blocked direction was marked free. `DOFMatrixGenerator` now confirms contacts with FCL's penetration depth (`overlap_measure = "penetration"`), and `overlap_measure = "volume"` counts a failed boolean as a collision.
- The two sleeves 1618293XA and 1618293XB: `part_joint.csv` in `35up_data.zip` has them at each other's joint. The JSON has them right (B at J3, A at J5, each 2.3 mm from the joint origin). Use the JSON's pairing, or fix the CSV, before using `DOFMatrixGenerator` again.

Every entry that `regenerate_dfm_json` changed in these matrices went from free to blocked: directions the old generator jumped past, or called free when a boolean failed (J16).
