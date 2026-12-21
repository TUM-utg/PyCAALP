"""Plan the sequence and the stations of Assembly 1 (14 parts, 13 joints).

The assembly uses 2 joining technologies. MU_TECH = 1.0 asks for a sequence with
few technology changes, while LAMBDA balances the station times.

Run time: a few seconds.
"""

from pathlib import Path

from pycaalp import (
    create_assembly_digraph,
    optimize,
    plot_plan,
    plot_sequence,
    print_settings,
    station_plan,
)

DATA = Path(__file__).resolve().parents[1] / "data"

# Engineering weights (mu); they must sum to 1.0
MU_TECH = 1.0
MU_HAND = 0.0
MU_TOL = 0.0
MU_MASS = 0.0

NUM_PHASES = 3  # number of stations
LAMBDA = 0.5  # 0: only the sequence matters, 1: only the station times matter

if __name__ == "__main__":
    # 1. Generate the weighted digraph with all valid assembly sequences
    assembly_digraph = create_assembly_digraph(
        file_name=str(DATA / "assembly_1" / "assembly_1_2_tech_parts.json"),
        w_tech=MU_TECH,
        w_hand=MU_HAND,
        w_tol=MU_TOL,
        w_mass=MU_MASS,
    )

    print_settings(assembly_digraph, num_phases=NUM_PHASES, w_balanced=LAMBDA,
                   solver="optimize")

    # 2. Select the sequence and assign its joints to stations
    result, best_path = optimize(
        assembly_digraph=assembly_digraph,
        num_phases=NUM_PHASES,
        w_balanced=LAMBDA,
        full_result_output=True,
    )

    # 3. Print the plan
    for row in station_plan(assembly_digraph, best_path):
        print(
            f"{row['step']:>2}  station {row['station']}  {row['joint']:<8} "
            f"{' + '.join(row['parts']):<20} {row['technology']:<5} {row['time']:>7.2f}"
        )
    for station, time in sorted(result["absolute_time_per_phase"].items()):
        print(f"Station {station + 1}: {time:.2f}")
    print(f"Objective: {result['objective']:.4f}")

    # 4. Draw the plan: joints colored by station, numbered by step,
    #    and the sequence step by step
    figures = Path(__file__).with_name("figures")
    figures.mkdir(exist_ok=True)
    stem = Path(__file__).stem
    plot_plan(assembly_digraph, best_path, file=figures / f"{stem}_plan.png")
    # One panel per step, and the same as an animation (one frame per step)
    plot_sequence(assembly_digraph, best_path, file=figures / f"{stem}_sequence.png")
    plot_sequence(assembly_digraph, best_path, file=figures / f"{stem}_sequence.gif")
    print(f"Figures in {figures}: {stem}_plan.png, {stem}_sequence.png, "
          f"{stem}_sequence.gif")
