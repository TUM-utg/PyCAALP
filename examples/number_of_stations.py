"""Compare lines with a different number of stations.

The number of stations is an input of the MIP, so it is solved once per value.
The longest station time cannot be shorter than total time / number of stations,
nor shorter than the longest single joint.

Run time: a few seconds (the reduced MIP is used).
"""

from pathlib import Path

from pycaalp import (
    create_assembly_digraph,
    optimize_reduced,
    print_settings,
    station_plan,
)

DATA = Path(__file__).resolve().parents[1] / "data"
LAMBDA = 0.9  # focus on the station times

if __name__ == "__main__":
    assembly_digraph = create_assembly_digraph(
        file_name=str(DATA / "assembly_1" / "assembly_1_2_tech_parts.json"),
        log_format="ERROR",
    )
    print_settings(assembly_digraph, num_phases="2 to 6", w_balanced=LAMBDA,
                   solver="optimize_reduced", subgraph_percentage=10)
    print("stations  max.station.time  lower.bound  joints per station")
    for num_stations in range(2, 7):
        best_path = optimize_reduced(
            assembly_digraph=assembly_digraph,
            num_phases=num_stations,
            w_balanced=LAMBDA,
            subgraph_percentage=10,
        )
        plan = station_plan(assembly_digraph, best_path)
        times = [row["time"] for row in plan]
        station_times = [
            sum(row["time"] for row in plan if row["station"] == station)
            for station in range(1, num_stations + 1)
        ]
        bound = max(sum(times) / num_stations, max(times))
        joints = [len(phase) for phase in best_path]
        print(f"{num_stations:<9} {max(station_times):<17.2f} {bound:<12.2f} {joints}")
