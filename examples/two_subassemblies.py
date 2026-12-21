"""Allow two subassemblies to exist at the same time (JMS paper, Appendix B).

By default, every joint must extend the one existing subassembly (single-piece
flow). With num_par_ass=2, a second group of parts can be built and joined later.

The digraph supports this, but the MIP does not: it still puts all joints on one
line, one after the other. Building the groups in parallel is an open extension.

Run time: a few seconds.
"""

from pathlib import Path

import networkx as nx

from pycaalp import create_assembly_digraph, print_settings

DATA = Path(__file__).resolve().parents[1] / "data"

if __name__ == "__main__":
    for num_subassemblies in (1, 2):
        assembly_digraph = create_assembly_digraph(
            file_name=str(DATA / "assembly_1" / "assembly_1_2_tech_parts.json"),
            num_par_ass=num_subassemblies,
            log_format="ERROR",
        )
        print()
        print_settings(assembly_digraph)
        digraph = assembly_digraph.assembly_digraph
        last_layer = assembly_digraph.graph.number_of_edges()
        path = nx.shortest_path(
            digraph, "0_1", f"{last_layer}_1", weight="edge_weight"
        )
        print(
            f"\nUp to {num_subassemblies} subassemblies: "
            f"{digraph.number_of_nodes()} nodes, {digraph.number_of_edges()} edges, "
            f"cheapest sequence {nx.path_weight(digraph, path, 'edge_weight'):.4f}"
        )
        # connected_subgraphs: number of subassemblies before the joint is added
        for edge in zip(path, path[1:]):
            data = digraph.edges[edge]
            joint = assembly_digraph.graph.edges[data["operation"]]["name"]
            print(f"  {joint:<8} subassemblies before: {data['connected_subgraphs']}")
