# Changelog

All notable changes to PyCAALP are listed here.

## [1.1.0] - Unreleased

The first packaged release, after `v1.0.0-jms` (the code of the JMS paper). **Impact on the results of the JMS paper: minimal**; its method and conclusions are not affected. Assembly 1 is unchanged. Assembly 2 with the paper's setup has the same sequences and the same optimum of the full MIP; only the edge count (unreachable states are no longer counted) and the reduced MIP (901 mm instead of 900 mm, +0.1%; 3 stations, λ = 0.8, 1% of the edges) differ. The new defaults (`"directions"` check, regenerated DFM file) allow more sequences, which the paper's check rejected, and give a longest station of 903 mm (+0.3%). See "Reproducing the JMS paper" below.

### Added

- Packaging with `pyproject.toml`: `pip install -e .`, with the optional extras `stl` (DoF matrices and CAD figures) and `dev` (tests).
- A public API in `pycaalp` (`create_assembly_digraph`, `optimize`, `optimize_reduced`, `station_plan`, `print_settings`, `plot_plan`, `plot_sequence`, `plot_cad_sequence`, `plot_cad_parts`).
- `optimize_reduced`: the MIP on a deterministic, path-guided subgraph with an edge budget in percent (JMS paper, Section 5.5).
- Collision check `"directions"` (now the default): a part can be added if one direction is free at all its joints to parts already in place. Also `"notes"`, the method of the DFM notes, for comparison.
- `regenerate_dfm_json`: DoF matrices and free directions from STL files, from an existing DFM file or from the parts JSON of an assembly (joint frames estimated from the meshes). STL files can be mapped to part names with `stl_files.json`.
- The `shrink` overlap test (default of `regenerate_dfm_json`): meshes are shrunk by a band of 0.05 mm plus their chord error near the joint, and any contact is a collision. It works with open meshes (pipes, sheets).
- DoF matrices for Assembly 1: `data/assembly_1/assembly_1_dfm.json`.
- Plots: `plot_plan`, `plot_sequence` (PNG or GIF) and, on the STL files, `plot_cad_sequence` and `plot_cad_parts`.
- Examples with their outputs in `examples/README.md`, `EXTENDING.md`, `CONTRIBUTING.md` and `CITATION.cff`.
- Documentation site (MkDocs, `docs/`) with an API reference from the docstrings, published to GitHub Pages; optional extra `docs`.
- Tests of the whole STL pipeline on a synthetic assembly (DFM generation, digraph, CAD figures), of all three collision methods, of `DOFMatrixGenerator`, the subgraph strategies, the MIP options and the file helpers.
- `regenerate_dfm_json --workers 1` runs without a process pool.

### Changed

- `data/assembly_2/assembly_2_dfm.json` is regenerated with `regenerate_dfm_json` (490 directions, shrink test). The earlier regenerated file and the files of the `depth` test are in `data/dfm_candidates/`.
- The digraph no longer has states that the empty start cannot reach (`remove_unreachable_states`). The usable sequences and the optimum of the full MIP are the same, but the edge counts are smaller: for Assembly 2 with `"jms"`, 36,280 instead of the 134,216 of the paper. The edge budget of `optimize_reduced` is now a share of the usable edges.
- Every digraph node stores its assembled joints (`joints`), and its cumulative time is the sum of their times. Earlier versions summed along the edges from the start, which gave unreachable states a time of 0.
- `DOFMatrixGenerator` confirms contacts with FCL's penetration depth by default (`overlap_measure = "penetration"`); the MeshLib volume test now counts a failed boolean as a collision.
- The MIP results list the operations of each station in assembly order, and include the two terms of the objective.

### Fixed

- The cumulative times of the states, used by the edge reduction (see above).
- Merging of the joint axes into the direction list: an axis is kept unless it is within 0.01° of a listed direction (it was 0.5°, which let a blocked sphere direction replace a pipe's axis).
- Non-orthonormal joint frames are replaced by the nearest orthonormal frame in `regenerate_dfm_json`.
- f-strings in `plots.py` that need Python 3.12; `import pycaalp` now loads `plots.py`, so they broke Python 3.10 and 3.11.
- `filter_assembly_diagraph_nodes` removed no node, because the digraph's nodes are no longer in layer order.
- `dict_assembly_digraph_length_per_layer` counted one node too few per layer.

### Known limitations

- `num_par_ass` > 2 is not supported by the digraph construction.
- The MIP places all joints on one line, also with two subassemblies in the digraph.
- `time_balancing/digraph_reduction.py` and `time_balancing/sp_var_weigh_constants_mix.py` are old code that does not run.

### Reproducing the JMS paper

The paper used the original DFM file and the `"jms"` check, which has known bugs (see "Collision check" in `EXTENDING.md`). The original file is on the `main` branch and at the tag `v1.0.0-jms`:

```bash
git show v1.0.0-jms:data/assembly_2/assembly_2_dfm.json > paper_dfm.json
```

Pass it as `dfm_file` with `collision_method="jms"`. Because the unreachable states are now removed and the times of the states are corrected, the reduced MIP gives a longest station of 901 mm for Assembly 2, where the paper reports 900 mm. The code of the paper itself is at the tag `v1.0.0-jms`.

## [1.0.0-jms]

The code and data used for the results of the JMS paper (tag `v1.0.0-jms`).
