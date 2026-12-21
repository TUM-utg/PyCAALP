"""Tests for the subgraph strategies, MIP options, file helpers, table plots,
input checks of AssemblyDigraph and the small graph helpers."""

import json

import matplotlib

matplotlib.use("Agg")

import networkx as nx  # noqa: E402
import pytest  # noqa: E402

from pycaalp.gapp import checks, file_formats  # noqa: E402
from pycaalp.gapp.assembly_digraph import AssemblyDigraph  # noqa: E402
from pycaalp.gapp.filtering import (  # noqa: E402
    filter_assembly_diagraph_nodes,
    find_all_shortest_paths,
    keep_only_unique_nodes,
    normalize_attributes,
)
from pycaalp.gapp.paths import (  # noqa: E402
    compute_phase_boundary_crossing,
    create_time_balanced_edge_weights,
    diverse_shortest_paths,
)
from pycaalp.gapp.read_write import read_graph_from_json  # noqa: E402
from pycaalp.time_balancing.model import run_mip  # noqa: E402
from pycaalp.time_balancing.subgraph_mip import (  # noqa: E402
    build_adaptive_subgraph,
    build_blended_union_subgraph,
    build_diverse_subgraph,
)

EXAMPLE_JSON = "data/example/example_parts.json"
ASSEMBLY_1_JSON = "data/assembly_1/assembly_1_2_tech_parts.json"
NUM_JOINTS = 13


@pytest.fixture(scope="module")
def assembly1():
    digraph = AssemblyDigraph(
        file_name=ASSEMBLY_1_JSON, w_tech=1.0, w_hand=0.0, w_tol=0.0, w_mass=0.0,
        log_format="ERROR",
    )
    digraph.compute_assembly_digraph_complete()
    return digraph


@pytest.fixture(scope="module")
def example():
    digraph = AssemblyDigraph(file_name=EXAMPLE_JSON, log_format="ERROR")
    digraph.compute_assembly_digraph_complete()
    return digraph


def _is_subgraph_with_ends(subgraph, assembly):
    full = set(assembly.assembly_digraph.edges)
    return (
        set(subgraph.edges) <= full
        and {"0_1", f"{NUM_JOINTS}_1"} <= set(subgraph.nodes)
    )


# --- subgraph strategies ----------------------------------------------------

def test_blended_union_subgraph(assembly1):
    small = build_blended_union_subgraph(assembly1, k=3, blends=[0.0])
    union = build_blended_union_subgraph(assembly1, k=3, blends=[0.0, 0.5, 1.0])
    assert _is_subgraph_with_ends(union, assembly1)
    assert set(small.edges) <= set(union.edges)


def test_diverse_subgraph_grows_with_k(assembly1):
    small = build_diverse_subgraph(assembly1, k=2, lam=0.5)
    large = build_diverse_subgraph(assembly1, k=10, lam=0.5)
    assert _is_subgraph_with_ends(large, assembly1)
    assert large.number_of_edges() >= small.number_of_edges()


def test_adaptive_subgraph(assembly1):
    subgraph = build_adaptive_subgraph(assembly1, k=5, blends=[0.0, 1.0], lam=0.5)
    assert _is_subgraph_with_ends(subgraph, assembly1)


def test_diverse_shortest_paths_spread_out():
    graph = nx.DiGraph()
    graph.add_edge("s", "a", w=0.0)
    graph.add_edge("a", "t", w=0.0)
    graph.add_edge("s", "b", w=0.1)
    graph.add_edge("b", "t", w=0.1)
    same = diverse_shortest_paths(graph, "s", "t", k=2, weight="w", penalty=0.0)
    spread = diverse_shortest_paths(graph, "s", "t", k=2, weight="w", penalty=1.0)
    assert same == [["s", "a", "t"]] * 2
    assert spread == [["s", "a", "t"], ["s", "b", "t"]]
    assert graph["s"]["a"]["w"] == 0.0  # the weight itself is not changed


def test_no_path_stops_the_diverse_paths():
    graph = nx.DiGraph()
    graph.add_edge("s", "a", w=1.0)
    graph.add_node("t")
    assert diverse_shortest_paths(graph, "s", "t", k=3, weight="w") == []


# --- phase-boundary weights -------------------------------------------------

def test_phase_boundary_crossing_and_weights(example):
    digraph = example.assembly_digraph
    times = nx.get_edge_attributes(example.graph, "time")
    crossing, cum_time = compute_phase_boundary_crossing(digraph, times, num_phases=2)
    assert set(crossing) == set(digraph.edges)
    assert any(crossing.values())
    assert cum_time["0_1"] == 0.0
    weights = create_time_balanced_edge_weights(digraph, times, num_phases=2)
    assert set(weights) == set(digraph.edges)
    assert all(w >= 0.001 for w in weights.values())


# --- MIP options ------------------------------------------------------------

def test_mip_relaxation_and_written_results(example, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results_file = tmp_path / "results.txt"
    model, results = run_mip(
        assembly_digraph=example,
        num_phases=2,
        var_type="CONTINUOUS",
        write_milp_res=True,
        bal_res_filename=str(results_file),
        print_all_solutions=True,
        return_model=True,
    )
    assert model.getStatus() == "optimal"
    text = results_file.read_text()
    for section in ("x variables", "y variables", "z variables", "alpha ="):
        assert section in text


def test_mip_rejects_an_unknown_variable_type(example):
    with pytest.raises(ValueError, match="var_type"):
        run_mip(assembly_digraph=example, var_type="INTEGER")


# --- file helpers -----------------------------------------------------------

def test_pickle_round_trip(example, tmp_path):
    data = file_formats.assembly_digraph_to_dict(example)
    file = tmp_path / "digraph.pkl"
    file_formats.save_to_pkl(data, str(file))
    loaded = file_formats.load_pkl(str(file))
    assert set(loaded["assembly_digraph"].edges) == set(example.assembly_digraph.edges)
    assert set(loaded["main_graph"].nodes) == set(example.graph.nodes)


def test_save_class_to_pickle(example, tmp_path):
    file = tmp_path / "class.pkl"
    example.save_class_to_pickle(file_name=str(file))
    assert "assembly_digraph" in file_formats.load_pkl(str(file))


def test_save_all_results_to_json(tmp_path):
    results = {
        (1.0, 0.0): {"operations": {("0_1", "1_1"): "joint1"}, "objective": 1.5},
        (0.5, 0.5): (12.0, 0.8),
    }
    file = tmp_path / "results.json"
    file_formats.save_all_res_to_json(results, str(file))
    saved = json.loads(file.read_text())
    assert saved["(1.0, 0.0)"]["operations"] == {"('0_1', '1_1')": "joint1"}
    assert saved["(0.5, 0.5)"] == {"total_time": 12.0, "objective_value": 0.8}


# --- table plots of the part graph ------------------------------------------

def test_attribute_tables_are_saved(tmp_path):
    graph = normalize_attributes(read_graph_from_json(ASSEMBLY_1_JSON))
    from pycaalp.gapp.plots import save_plot_assembly_graphs_w_table

    save_plot_assembly_graphs_w_table(graph, plot_dir=f"{tmp_path}/",
                                      part_name="Assembly 1")
    assert {f.name for f in tmp_path.iterdir()} == {
        "Assembly1_edge_attributes.svg",
        "Assembly1_node_attributes.svg",
    }


def test_sort_joint_names():
    from pycaalp.gapp.plots import sort_from_index_list, sort_name_ind

    order = sort_name_ind(["J3", "J1", "J2"])
    assert order == [1, 2, 0]
    assert sort_from_index_list(["c", "a", "b"], order) == ["a", "b", "c"]


# --- input checks of AssemblyDigraph ----------------------------------------

@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"dfm_file": 1}, "should be a str"),
        ({"dfm_file": "dfm.csv"}, "JSON format"),
        ({"file_name": 1}, "string path"),
        ({"file_name": "parts.csv"}, ".json"),
    ],
)
def test_invalid_files_are_rejected(kwargs, match):
    kwargs = {"file_name": EXAMPLE_JSON, **kwargs}
    with pytest.raises(ValueError, match=match):
        AssemblyDigraph(log_format="ERROR", **kwargs)


def test_part_graph_must_be_connected():
    graph = nx.Graph()
    graph.add_edge("A", "B")
    graph.add_edge("C", "D")
    with pytest.raises(ValueError, match="not connected"):
        AssemblyDigraph(graph=graph, log_format="ERROR")


def test_layers_and_paths_need_a_digraph():
    digraph = AssemblyDigraph(file_name=EXAMPLE_JSON, log_format="SET_OUT")
    with pytest.raises(ValueError, match="No assembly digraph"):
        digraph.get_num_layers  # noqa: B018 - property
    with pytest.raises(ValueError, match="No assembly digraph"):
        digraph.get_num_simple_paths()


def test_layers_and_paths_of_the_example(example):
    assert example.get_num_layers == example.graph.number_of_edges() + 1
    assert example.get_num_simple_paths() == 2  # two joints, either order


# --- small graph helpers ----------------------------------------------------

def test_nodes_per_layer(assembly1):
    digraph = assembly1.assembly_digraph
    counts = checks.dict_assembly_digraph_length_per_layer(digraph, print_results=True)
    names = checks.dict_assembly_digraph_nodes_per_layer(digraph)
    assert counts[0] == 1 and counts[NUM_JOINTS] == 1
    assert sum(counts.values()) == digraph.number_of_nodes()
    assert {layer: len(nodes) for layer, nodes in names.items()} == counts


def test_most_joints_at_one_part(assembly1, capsys):
    assert checks.find_max_edges_connected_per_node(assembly1.graph) == max(
        dict(assembly1.graph.degree).values()
    )
    checks.print_assembly_states_length_per_layer({0: [1], 1: [1, 2]})
    assert "Layer 1: 2" in capsys.readouterr().out


def test_disassembly_state_policy():
    graph = nx.path_graph(4)  # 0-1-2-3
    one_part_off = graph.copy()
    one_part_off.remove_edge(2, 3)
    split_in_two = graph.copy()
    split_in_two.remove_edge(1, 2)
    assert checks.check_num_subgraphs_and_one_assembly_policy(graph, one_part_off)
    assert not checks.check_num_subgraphs_and_one_assembly_policy(graph, split_in_two)
    assert checks.check_num_subgraphs_and_one_assembly_policy(
        None, one_part_off, check_subgraphs=False
    )


# --- node filters -----------------------------------------------------------

def test_node_filters(example, assembly1):
    digraph = assembly1.assembly_digraph.copy()
    filtered = filter_assembly_diagraph_nodes(digraph, 50, assembly1.get_num_layers)
    assert {"0_1", f"{NUM_JOINTS}_1"} <= set(filtered.nodes)
    assert filtered.number_of_nodes() < assembly1.assembly_digraph.number_of_nodes()

    unique = find_all_shortest_paths(example.assembly_digraph.copy(), 2)
    kept = keep_only_unique_nodes(example.assembly_digraph.copy(), unique, 2)
    assert {"0_1", "2_1"} <= set(kept.nodes)
