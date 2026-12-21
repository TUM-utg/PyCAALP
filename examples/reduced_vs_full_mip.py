"""Compare the adaptive edge reduction with the full MIP (JMS paper, Section 5.5).

The reduced MIP only sees a small part of the digraph, so it is much faster. Its
solution is always valid, but it is not guaranteed to be the optimum: the gap
column shows how far it is from the full MIP.

Run time: about a minute, nearly all of it for the full MIP.
"""

import time
from pathlib import Path

from pycaalp import create_assembly_digraph, optimize, optimize_reduced, print_settings

DATA = Path(__file__).resolve().parents[1] / "data"
SETTINGS = {"num_phases": 3, "w_balanced": 0.5, "full_result_output": True}

if __name__ == "__main__":
    # Default weights: technology, handling, tolerance and mass count equally
    assembly_digraph = create_assembly_digraph(
        file_name=str(DATA / "assembly_1" / "assembly_1_2_tech_parts.json"),
        log_format="ERROR",
    )

    print_settings(assembly_digraph, num_phases=SETTINGS["num_phases"],
                   w_balanced=SETTINGS["w_balanced"],
                   solver="optimize, then optimize_reduced with 1, 3, 10, 20 % of the edges")

    start = time.perf_counter()
    full, _ = optimize(assembly_digraph=assembly_digraph, **SETTINGS)
    print(f"full MIP   {time.perf_counter() - start:6.1f} s  {full['objective']:.4f}")

    for percentage in (1, 3, 10, 20):
        start = time.perf_counter()
        reduced, _ = optimize_reduced(
            assembly_digraph=assembly_digraph,
            subgraph_percentage=percentage,
            **SETTINGS,
        )
        gap = 100 * (reduced["objective"] / full["objective"] - 1)
        print(
            f"{percentage:>3}% edges {time.perf_counter() - start:6.1f} s  "
            f"{reduced['objective']:.4f}  gap {gap:.2f}%"
        )
