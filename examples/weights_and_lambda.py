"""Show what the engineering weights (mu) and lambda do (JMS paper, Section 6.2).

For every setting, the script prints the number of technology changes, the
longest station time, and the two terms of the objective:
C_eng = sum of the selected edge weights, C_time = c * alpha.

Run time: about a minute (the reduced MIP is used).
"""

from pathlib import Path

from pycaalp import (
    create_assembly_digraph,
    optimize_reduced,
    print_settings,
    station_plan,
)

DATA = Path(__file__).resolve().parents[1] / "data"
NUM_PHASES = 3

WEIGHTS = {
    "technology": {"w_tech": 1.0, "w_hand": 0.0, "w_tol": 0.0, "w_mass": 0.0},
    "handling": {"w_tech": 0.0, "w_hand": 1.0, "w_tol": 0.0, "w_mass": 0.0},
    "tolerance": {"w_tech": 0.0, "w_hand": 0.0, "w_tol": 1.0, "w_mass": 0.0},
    "mass": {"w_tech": 0.0, "w_hand": 0.0, "w_tol": 0.0, "w_mass": 1.0},
    "equal": {"w_tech": 0.25, "w_hand": 0.25, "w_tol": 0.25, "w_mass": 0.25},
}

if __name__ == "__main__":
    print_settings(
        create_assembly_digraph(
            file_name=str(DATA / "assembly_1" / "assembly_1_2_tech_parts.json"),
            log_format="ERROR",
        ),
        num_phases=NUM_PHASES,
        w_balanced="0.1, 0.5, 0.9",
        solver="optimize_reduced",
        asp_weights="one weight 1 at a time, then all 0.25 (see table)",
        subgraph_percentage=10,
    )
    print("priority    lambda  tech.changes  max.station.time  C_eng   C_time")
    for name, weights in WEIGHTS.items():
        assembly_digraph = create_assembly_digraph(
            file_name=str(DATA / "assembly_1" / "assembly_1_2_tech_parts.json"),
            log_format="ERROR",
            **weights,
        )
        for lam in (0.1, 0.5, 0.9):
            result, best_path = optimize_reduced(
                assembly_digraph=assembly_digraph,
                num_phases=NUM_PHASES,
                w_balanced=lam,
                subgraph_percentage=10,
                full_result_output=True,
            )
            techs = [
                row["technology"] for row in station_plan(assembly_digraph, best_path)
            ]
            changes = sum(a != b for a, b in zip(techs, techs[1:]))
            max_time = max(result["absolute_time_per_phase"].values())
            c_eng = sum(result["digraph_weights"].values())
            c_time = result["equal_effect_factor"] * result["alpha"]
            print(
                f"{name:<11} {lam:<7} {changes:<13} {max_time:<17.2f} "
                f"{c_eng:<7.4f} {c_time:.4f}"
            )
