"""Show the Assembly 1 plan on the CAD model of the product.

The plan is the one of run_assembly_1.py (3 stations, lambda 0.5, mu_tech 1,
full MIP), here with the collision check: data/assembly_1/assembly_1_dfm.json
was made from the STL files in data/assembly_1/stl with
`regenerate_dfm_json` (see EXTENDING.md). Assembly 1 is a tree (its joints form
no loop, so each new part has one joint to the parts in place), so the check
keeps every sequence and the plan is the same as without it; the free directions of the file give the
direction in which each part moves in. The product is seen from above, with
P1 on the left. It needs the optional STL tools: pip install "pycaalp[stl]".

The STL files of Assembly 1 are not public, so they are not in the
repository: put them in data/assembly_1/stl (one "<part>.stl" per part, or any
names listed in data/assembly_1/stl/stl_files.json) to run this example.

Run time: under a minute.
"""

from pathlib import Path

from pycaalp import (
    create_assembly_digraph,
    optimize,
    plot_cad_parts,
    plot_cad_sequence,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "assembly_1"
VIEW = dict(view=(0, 0, 1), up=(0, 1, 0))  # from above, P1 on the left

if __name__ == "__main__":
    if not (DATA / "stl").is_dir():
        raise SystemExit(f"This example needs the STL files of Assembly 1 in {DATA / 'stl'}"
                         " (not included in the repository).")
    assembly_digraph = create_assembly_digraph(
        file_name=str(DATA / "assembly_1_2_tech_parts.json"),
        dfm_file=str(DATA / "assembly_1_dfm.json"),
        w_tech=1.0,
        w_hand=0.0,
        w_tol=0.0,
        w_mass=0.0,
        log_format="ERROR",
    )
    result, best_path = optimize(
        assembly_digraph=assembly_digraph,
        num_phases=3,
        w_balanced=0.5,
        full_result_output=True,
    )

    figures = Path(__file__).with_name("figures")
    figures.mkdir(exist_ok=True)
    stem = Path(__file__).stem
    stl = DATA / "stl"
    plot_cad_sequence(assembly_digraph, best_path, file=figures / f"{stem}.gif",
                      stl_source=stl, size=(1360, 640), **VIEW)
    plot_cad_parts(assembly_digraph, best_path, file=figures / f"{stem}_parts.png",
                   stl_source=stl, **VIEW)
    print(f"Figures in {figures}")
