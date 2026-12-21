"""Plan Assembly 2 (15 parts, 17 joints) with the collision check.

This is the large case of the JMS paper (Sections 5.4 and 6.3), with the
regenerated DoF matrices and the default "directions" check. The digraph has
109,672 edges, and the full MIP can take hours, so the reduced MIP is used (the
times of this assembly are welding lengths in mm).

The paper used its own DFM file (data/assembly_2/assembly_2_dfm.json on the
main branch) and collision_method="jms". Its 134,216 edges also count states that the empty start cannot reach; PyCAALP now
removes them, which leaves 36,280. With that setup the reduced MIP gives a
longest station of 901 mm, where the paper reports 900 mm; the difference comes
from the corrected times of the states (see EXTENDING.md).

Run time: several minutes, nearly all of it for generating the digraph.
"""

from pathlib import Path

from pycaalp import (
    create_assembly_digraph,
    optimize_reduced,
    plot_plan,
    plot_sequence,
    print_settings,
    station_plan,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "assembly_2"

if __name__ == "__main__":
    # Default weights: technology, handling, tolerance and mass count equally
    assembly_digraph = create_assembly_digraph(
        file_name=str(DATA / "assembly_2_parts.json"),
        dfm_file=str(DATA / "assembly_2_dfm.json"),
    )
    print_settings(
        assembly_digraph,
        num_phases=3,
        w_balanced=0.8,
        solver="optimize_reduced",
        subgraph_percentage=1,
    )

    result, best_path = optimize_reduced(
        assembly_digraph=assembly_digraph,
        num_phases=3,
        w_balanced=0.8,
        subgraph_percentage=1,
        full_result_output=True,
    )
    for row in station_plan(assembly_digraph, best_path):
        print(
            f"{row['step']:>2}  station {row['station']}  {row['joint']:<8} "
            f"{' + '.join(row['parts']):<24} {row['time']:>7.2f}"
        )
    for station, time in sorted(result["absolute_time_per_phase"].items()):
        print(f"Station {station + 1}: {time:.2f}")
    print(f"Objective: {result['objective']:.4f}")

    figures = Path(__file__).with_name("figures")
    figures.mkdir(exist_ok=True)
    stem = Path(__file__).stem
    plot_plan(assembly_digraph, best_path, file=figures / f"{stem}_plan.png")
    # One panel per step, and the same as an animation (one frame per step)
    plot_sequence(assembly_digraph, best_path, file=figures / f"{stem}_sequence.png")
    plot_sequence(assembly_digraph, best_path, file=figures / f"{stem}_sequence.gif")
    print(
        f"Figures in {figures}: {stem}_plan.png, {stem}_sequence.png, "
        f"{stem}_sequence.gif"
    )
