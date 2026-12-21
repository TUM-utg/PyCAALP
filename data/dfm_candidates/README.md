# DFM candidates: the "shrink" collision test

These files were made on 2026-12-21 to compare two collision tests of the DFM generator (`pycaalp/freedom_matrices_stl_based/regenerate_dfm_json.py`). The shrink test is now the generator's default, and its files are in use:

- `assembly_2_dfm_shrink.json` is now `data/assembly_2/assembly_2_dfm.json`. The file it replaced (depth test, 488 directions) is kept here as `assembly_2_dfm_previous.json`.
- `assembly_1_dfm_shrink.json` is now `data/assembly_1/assembly_1_dfm.json`.

The other files are kept to compare with, or to switch back.

## Why

The generator moves one part of a joint away from the other in 0.5 mm steps and asks FCL whether the meshes overlap.

The earlier test (`--overlap depth`) uses FCL's penetration depth. It calls a contact a collision when it is more than 0.05 mm deeper than in the assembled position. Between triangle meshes, that depth is not a geometric depth, and two things go wrong:

- **False blocks on coarse meshes.** A round fit, such as a pin in a hole or a pipe in a socket, makes the triangles of the two parts cross as soon as one slides. FCL then reports up to about 1 mm. Assembly 1, joints 6 and 8, are blocked in every direction because of this, so Assembly 1 has no feasible sequence.
- **Missed or wrong values in general.** It misses a block pushed into a block (see `tests/test_overlap_shrink.py`). At Assembly 1, joint5, it reports an assembled "overlap" of 8 mm. Every movement is then compared with those 8 mm, and 176 directions pass where only the pipe axis is free.

The new test (`--overlap shrink`, now the default) uses the STL itself to set the tolerance:

- **The band.** For each joint, the band is 0.05 mm plus the chord error of both meshes near the joint: how far the flat triangles can lie from the round surface they stand for.
- **Shrinking.** Closed (watertight) meshes are shrunk by the band, by moving each vertex against its normal. If both parts are closed, each takes half. Open meshes, such as pipes with open ends and sheets, are left as they are, and their closed partner takes the whole band.
- **The test.** Any FCL contact of the shrunk meshes is a collision.
- **Fallback.** If both meshes are open, or the shrunk meshes still overlap when assembled, the joint uses the old depth rule and is marked `"overlap_fallback": true`. In these files, no joint needed it.

Each joint stores its band as `"overlap_band"` (mm).

## Files

| File | Made from | Test |
|---|---|---|
| `assembly_1_dfm_depth.json` | `data/assembly_1/assembly_1_2_tech_parts.json` + `data/assembly_1/stl/` | depth |
| `assembly_1_dfm_shrink.json` | the same | shrink |
| `assembly_2_dfm_depth.json` | `data/assembly_2/assembly_2_dfm.json` (frames) + STLs from `35up_data.zip` | depth |
| `assembly_2_dfm_shrink.json` | the same | shrink |
| `assembly_2_dfm_previous.json` | the Assembly 2 file in use before the switch | depth, axes merged within 0.5° |

Commands (from the repository root; the Assembly 2 STLs extracted to a folder first):

```bash
python -m pycaalp.freedom_matrices_stl_based.regenerate_dfm_json \
    data/assembly_1/assembly_1_2_tech_parts.json data/assembly_1/stl \
    data/dfm_candidates/assembly_1_dfm_shrink.json --overlap shrink
python -m pycaalp.freedom_matrices_stl_based.regenerate_dfm_json \
    data/assembly_2/assembly_2_dfm.json <stl folder> \
    data/dfm_candidates/assembly_2_dfm_shrink.json --overlap shrink
```

Assembly 1 has no DFM file to take frames from. The joint frames come from the meshes: the origin is the centre of the contact, x the contact normal and z the pipe axis. `data/assembly_1/stl/stl_files.json` maps each part to its STL file. The STL files of Assembly 1 are not public, so this folder is not in the repository.

Both `_depth` files also include a generator fix. A joint axis is now kept as a test direction unless it is within 0.01° of one already listed. It used to be within 0.5°, and then a sphere direction 0.5° off the axis took its place, which is already blocked for a pipe in a sleeve. This is why the `_depth` files have 478 and 490 directions, where the previous Assembly 2 file has 488.

## Results

### Free directions per joint

- **Assembly 2 (fine meshes, band 0.06–0.13 mm).**
  - The shrink test keeps every free direction of the depth test and adds a few: 0 to 5 per joint, and 4 at joint2 (2 → 6).
  - Previous file → depth → shrink, for example: joint2 2 → 2 → 6, joint16 7 → 7 → 9, joint5 101 → 101 → 106.
- **Assembly 1 (coarse meshes, band 0.40–0.66 mm).**

| Joint | Part moved | depth | shrink | Shrink direction(s), relative to the joint frame |
|---|---|---|---|---|
| joint5 | 3452192 (P4) | 176 | 3 | along the pipe axis only (slip fit) |
| joint6 | 3307092 (P7) | **0** | 6 | out of the hole, within 6° of its axis |
| joint8 | 3520162 (P6) | **0** | 1 | along the pipe axis |
| joint12 | 3422998 | 19 | 12 | cone around the contact normal |
| others | | 1–89 | 2–101 | mostly the same directions |

### Plans

| Case | Digraph | Plan (stations) | Objective |
|---|---|---|---|
| Assembly 2, previous file (directions, reduced MIP λ 0.8, 1 %) | 17,083 nodes, 109,672 edges | 887 / 903 / 899 | 0.9532 |
| Assembly 2, `assembly_2_dfm_shrink.json` (same settings) | 17,083 nodes, 109,672 edges | 887 / 903 / 899 | 0.9532 |
| Assembly 1, no check (full MIP, λ 0.5, μ_tech 1) | 343 nodes, 1,105 edges | 711.3 / 722.4 / 723.1 | 0.8991 |
| Assembly 1, `assembly_1_dfm_shrink.json` (same settings) | 343 nodes, 1,105 edges | same | 0.8991 |
| Assembly 1, `assembly_1_dfm_depth.json` | infeasible (joints 6 and 8 have no free direction) | | |

Assembly 1 is a chain: 14 parts, 13 joints, no loop. Each new part joins the placed parts through one joint, so the check can only remove a sequence when a joint has no free direction at all. Once every joint has one, the digraph is the same as without the check.

Edge by edge, the two Assembly 2 digraphs are identical: the same nodes with the same assembled joints, the same edges, and the same operation and weight on every edge.

## Switching back

Copy `assembly_2_dfm_previous.json` (or `assembly_2_dfm_depth.json`) to `data/assembly_2/assembly_2_dfm.json`, and pass `--overlap depth` to the generator. With `assembly_1_dfm_depth.json`, Assembly 1 has no feasible sequence.
