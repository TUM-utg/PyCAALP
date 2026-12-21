"""Draw the part graphs of the assemblies with their joint and part attributes.

The figures of the JMS paper (Sections 5 and 6): for each assembly, the part
graph with its joints J1, J2, ... and a table of the joints' welding length,
tolerance and technology; and the same graph with its parts P1, P2, ... and a
table of their mass and handling. Parts and joints are numbered in the order of
the parts JSON. The script also prints which part and joint each number stands
for.

Run time: a few seconds.
"""

from pathlib import Path

import networkx as nx

from pycaalp.gapp.filtering import normalize_attributes
from pycaalp.gapp.plots import plot_edge_attributes_w_table, plot_node_attributes_w_table
from pycaalp.gapp.read_write import read_graph_from_json

DATA = Path(__file__).resolve().parents[1] / "data"
ASSEMBLIES = {
    "Example": DATA / "example" / "example_parts.json",
    "Assembly 1": DATA / "assembly_1" / "assembly_1_2_tech_parts.json",
    "Assembly 2": DATA / "assembly_2" / "assembly_2_parts.json",
}

if __name__ == "__main__":
    figures = Path(__file__).with_name("figures")
    for name, file in ASSEMBLIES.items():
        graph = normalize_attributes(read_graph_from_json(str(file)))
        pos = nx.kamada_kawai_layout(graph)  # the same layout in both figures
        stem = f"part_graphs_{name.lower().replace(' ', '_')}"
        plot_edge_attributes_w_table(graph, pos, plot_dir=str(figures),
                                     part_name=name, save_format="png")
        plot_node_attributes_w_table(graph, pos, plot_dir=str(figures),
                                     part_name=name, save_format="png")
        # The functions name the files after part_name; give them the script's stem
        for kind in ("edge", "node"):
            saved = figures / f"{name.replace(' ', '')}_{kind}_attributes.png"
            saved.replace(figures / f"{stem}_{'joints' if kind == 'edge' else 'parts'}.png")

        print(f"{name}: {graph.number_of_nodes()} parts, {graph.number_of_edges()} joints")
        print("  " + ", ".join(f"P{i + 1} {part}" for i, part in enumerate(graph.nodes)))
        print("  " + ", ".join(
            f"{data['name'].replace('joint', 'J')} {a}-{b}"
            for a, b, data in sorted(graph.edges(data=True),
                                     key=lambda e: int(e[2]["name"].replace("joint", "")))
        ))
    print(f"Figures in {figures}")
