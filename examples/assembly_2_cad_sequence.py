"""Show the Assembly 2 plan on the CAD model of the product.

The plan is the one of assembly_2_collision_check.py ("directions" check,
3 stations, lambda 0.8, reduced MIP). `plot_cad_sequence` reads the STL files
of the parts from freedom_matrices_stl_based/35up_data.zip and draws the
product step by step: each new part moves in along a direction that is free at
all its joints to the parts already in place, and every part has the color of
its station. The animation shows the part that is placed on the right, and
`plot_cad_parts` draws only the parts, one panel each, in the order they are
added. It needs the optional STL tools: pip install "pycaalp[stl]".

Run time: about 8 minutes, most of it for the digraph and the animation.
"""

from pathlib import Path

from pycaalp import (
    create_assembly_digraph,
    optimize_reduced,
    plot_cad_parts,
    plot_cad_sequence,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "assembly_2"

if __name__ == "__main__":
    assembly_digraph = create_assembly_digraph(
        file_name=str(DATA / "assembly_2_parts.json"),
        dfm_file=str(DATA / "assembly_2_dfm.json"),
        collision_method="directions",
        log_format="ERROR",
    )
    result, best_path = optimize_reduced(
        assembly_digraph=assembly_digraph,
        num_phases=3,
        w_balanced=0.8,
        subgraph_percentage=1,
        full_result_output=True,
    )

    figures = Path(__file__).with_name("figures")
    figures.mkdir(exist_ok=True)
    stem = Path(__file__).stem
    plot_cad_sequence(assembly_digraph, best_path, file=figures / f"{stem}.gif")
    plot_cad_parts(assembly_digraph, best_path, file=figures / f"{stem}_parts.png")
    print(f"Figures in {figures}")
