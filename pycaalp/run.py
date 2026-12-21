import inspect
import math
import os

from pycaalp.gapp.assembly_digraph import AssemblyDigraph
from pycaalp.gapp.filtering import find_adaptive_protected_edges
from pycaalp.gapp.plots import plot_plan, plot_sequence  # noqa: F401 (public API)
from pycaalp.gapp.plot_cad import (  # noqa: F401 (public API)
    plot_cad_parts,
    plot_cad_sequence,
)
from pycaalp.time_balancing.model import run_mip
from pycaalp.time_balancing.subgraph_mip import (
    build_budget_subgraph,
    solve_by_subgraph_mip,
)


def create_assembly_digraph(**kwargs) -> AssemblyDigraph:
    """
    Accepted arguments:
    - file_name: Parts data file name (JSON)
    - dfm_file: DFM file name (JSON)
    - collision_method: "directions" (default), "jms" or "notes"
    - w_tech: Techology weight. Defaults to 0.3333.
    - w_hand: Handling weight. Defaults to 0.3333.
    - w_tol: Tolerance weight. Defaults to 0.3333.
    - reduction_percentage: Edge reduction percentage

    Returns:
        AssemblyDigraph: Fully constructed assembly digraph
    """
    _assem_digr = AssemblyDigraph(**kwargs)
    _assem_digr.compute_assembly_digraph_complete()
    return _assem_digr


def optimize(**kwargs):
    """
    Accepted arguments:
    - assembly_digraph: Assembly digraph.
    - num_phases: Number of phases for MIP, defaults to 3.
    - w_balanced: Time balancing weight, defaults to 0.5. Range [0,1]
    - relative_gap: Relative gap for the MIP model solution. Range [0,1]
    - full_result_output: True|False

    Returns:
        [optional] result: all results per operation or phase
        best path: part connections per phase
    """
    return run_mip(**kwargs)


def optimize_reduced(
    assembly_digraph: AssemblyDigraph,
    num_phases: int = 3,
    w_balanced: float = 0.5,
    subgraph_percentage: float = 3.0,
    **kwargs,
):
    """Solve the MIP on a small, deterministic subgraph (adaptive edge reduction).

    Use it when `optimize` is too slow. The solution is always a valid assembly
    sequence, and its objective is an upper bound on that of the full MIP.

    Args:
        assembly_digraph: Assembly digraph.
        num_phases: Number of phases (stations).
        w_balanced: Time balancing weight (lambda). Range [0,1]
        subgraph_percentage: Edge budget, as a percentage of the digraph edges.
        **kwargs: relative_gap, hide_output, full_result_output; see `optimize`.

    Returns:
        Same as `optimize`.
    """
    subgraph = build_budget_subgraph(
        assembly_digraph, subgraph_percentage, num_phases, w_balanced
    )
    return solve_by_subgraph_mip(
        assembly_digraph,
        num_phases=num_phases,
        w_balanced=w_balanced,
        subgraph=subgraph,
        **kwargs,
    )


def station_plan(assembly_digraph: AssemblyDigraph, best_path: list) -> list[dict]:
    """Turn the solver's `best_path` into a readable plan with joint names.

    Args:
        assembly_digraph: The digraph that was optimized.
        best_path: Operations (part tuples) per phase, as returned by `optimize`.

    Returns:
        One dict per joint, in assembly order, with the keys:
        step, station, joint, parts, technology, time.
    """
    plan = []
    for station, operations in enumerate(best_path, start=1):
        for part_a, part_b in operations:
            joint = assembly_digraph.graph.edges[part_a, part_b]
            plan.append(
                {
                    "step": len(plan) + 1,
                    "station": station,
                    "joint": joint["name"],
                    "parts": (part_a, part_b),
                    "technology": joint["technology"],
                    "time": joint["absolute_time"],
                }
            )
    return plan


def _show_path(path) -> str:
    """A file path relative to the working directory, if it is below it."""
    if not path:
        return "-"
    relative = os.path.relpath(path)
    return path if relative.startswith("..") else relative


def _show_value(value) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _reduction_rows(digraph, w_balanced, percentage) -> list:
    """Rows for the edge reduction of `optimize_reduced` (JMS paper, Section 5.5).

    The parameters are read from the functions themselves, so the printout follows
    the code.
    """
    if percentage is None:
        percentage = inspect.signature(optimize_reduced).parameters[
            "subgraph_percentage"].default
    adaptive = {
        name: parameter.default
        for name, parameter in inspect.signature(
            find_adaptive_protected_edges).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    budget = f"{percentage:g} % of the edges"
    if digraph.assembly_digraph is not None:
        edges = digraph.assembly_digraph.number_of_edges()
        budget += f" (about {math.ceil(percentage / 100 * edges):,} of {edges:,})"
    lam = "lambda" if w_balanced is None else f"lambda = {_show_value(w_balanced)}"
    blends = ", ".join(f"{b:g}" for b in adaptive["blends"])
    return [
        ("Edge reduction", "adaptive path-guided subgraph (JMS paper, Sec. 5.5)"),
        ("  1. bl-union", f"Yen paths on the blended weight, lambda grid {blends};"
                          f" until {adaptive['stall_rounds']} rounds add no new edge"),
        ("  2. diverse", f"penalized rerouting at {lam}, penalty"
                         f" {adaptive['penalty']:g}; until the budget is reached"),
        ("  Subgraph budget", budget),
    ]


def print_settings(
    assembly_digraph: AssemblyDigraph,
    num_phases=None,
    w_balanced=None,
    solver: str = None,
    asp_weights: str = None,
    **options,
) -> None:
    """Print the settings of a planning problem: data, ASP and PLP weights.

    The data files, the engineering weights (ASP) and the collision check are
    read from the digraph. The number of stations, lambda and the solver are
    only known when the optimizer is called, so pass them here.

    Args:
        assembly_digraph: The digraph of the problem.
        num_phases: Number of stations, or a text for a sweep, e.g. "2 to 6".
        w_balanced: Time balancing weight lambda, or a text for a sweep.
        solver: For example "optimize" or "optimize_reduced".
        asp_weights: A text that replaces the four weights, for examples that
            vary them.
        **options: Further settings to print, e.g. subgraph_percentage=1.
    """
    digraph = assembly_digraph
    graph = digraph.graph
    total_time = sum(t for _, _, t in graph.edges.data("absolute_time", default=0))
    if digraph.dfm_file:
        collision = f"{digraph.collision_method} (DoF matrices: {_show_path(digraph.dfm_file)})"
    else:
        collision = "off (no DoF matrices)"
    if asp_weights is None:
        asp_weights = (
            f"tech {digraph.w_tech:g}, hand {digraph.w_hand:g}, "
            f"tol {digraph.w_tol:g}, mass {digraph.w_mass:g}"
        )
    rows = [
        ("Parts file", _show_path(digraph.graph_file_name)),
        ("Assembly", f"{graph.number_of_nodes()} parts, {graph.number_of_edges()} joints,"
                     f" total joining time {total_time:g}"),
        ("Collision check", collision),
        ("Subassemblies", f"up to {digraph.num_par_ass}"),
        ("ASP weights (mu)", asp_weights),
    ]
    if digraph.assembly_digraph is not None:
        rows.append(("Digraph", f"{digraph.assembly_digraph.number_of_nodes():,} nodes,"
                                f" {digraph.assembly_digraph.number_of_edges():,} edges"))
    if num_phases is not None:
        rows.append(("Stations", _show_value(num_phases)))
    if w_balanced is not None:
        rows.append(("PLP weight (lambda)", _show_value(w_balanced)))
    if solver is not None:
        rows.append(("Solver", solver))
    if solver == "optimize_reduced":
        rows += _reduction_rows(digraph, w_balanced, options.pop("subgraph_percentage", None))
    elif solver == "optimize":
        rows.append(("Edge reduction", "none (full MIP on all edges)"))
    if solver in ("optimize", "optimize_reduced"):
        gap = options.pop("relative_gap", 0.0)
        scope = "subgraph" if solver == "optimize_reduced" else "digraph"
        rows.append(("MIP", f"SCIP, relative gap {gap:g}"
                            + (f" (optimum of the {scope})" if gap == 0 else "")))
    labels = {"subgraph_percentage": "Subgraph (% of edges)", "relative_gap": "MIP relative gap"}
    rows += [(labels.get(name, name), _show_value(value)) for name, value in options.items()]

    width = max(len(name) for name, _ in rows)
    print("Problem settings")
    for name, value in rows:
        print(f"  {name:<{width}}  {value}")
    print()
