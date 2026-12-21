"""Tests for the DFM collision checks (method="notes" and method="directions")."""

import math

import numpy as np
import pytest

from pycaalp.gapp.assembly_digraph import AssemblyDigraph
from pycaalp.gapp.freedom_matrices import (
    notes_collision_check,
    transform_dfm_notes,
)


def dfm(t_plus=(0, 0, 0), t_minus=(0, 0, 0)):
    """DFM [4x3], rows T+, T-, R+, R-, columns x, y, z."""
    return np.array([t_plus, t_minus, (0, 0, 0), (0, 0, 0)], dtype=int)


def homogeneous(rotation, translation=(0.0, 0.0, 0.0)):
    mat = np.eye(4)
    mat[:3, :3] = rotation
    mat[:3, 3] = translation
    return mat


def rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def test_identity_keeps_directions():
    needed = transform_dfm_notes(dfm(t_plus=(0, 0, 1)), np.eye(4))
    np.testing.assert_array_equal(needed, [[0, 0], [0, 0], [1, 0]])


def test_translation_of_the_trafo_is_ignored():
    mat = homogeneous(np.eye(3), translation=(100.0, -50.0, 7.0))
    needed = transform_dfm_notes(dfm(t_plus=(0, 0, 1)), mat)
    np.testing.assert_array_equal(needed, [[0, 0], [0, 0], [1, 0]])


def test_negative_component_moves_to_the_other_direction():
    # +z turned by 180 degrees about y becomes -z
    needed = transform_dfm_notes(dfm(t_plus=(0, 0, 1)), homogeneous(rot_y(math.pi)))
    np.testing.assert_array_equal(needed, [[0, 0], [0, 0], [0, 1]])


def test_small_values_count_as_zero():
    needed = transform_dfm_notes(dfm(t_plus=(0, 0, 1)), homogeneous(rot_y(1e-5)))
    np.testing.assert_array_equal(needed, [[0, 0], [0, 0], [1, 0]])


def test_slide_example():
    """DFM transformation slide: +z of joint A needs 3 + directions in A2,
    joint B offers 1, so the part cannot be added."""
    trafo_a1_a2 = np.array(
        [
            [-0.7321, -0.1989, 0.6515, -59.377],
            [0.6406, 0.1244, 0.7577, 149.158],
            [-0.2318, 0.9721, 0.0364, 6.469],
            [0, 0, 0, 1],
        ]
    )
    needed = transform_dfm_notes(dfm(t_plus=(0, 0, 1)), trafo_a1_a2)
    np.testing.assert_array_equal(needed, [[1, 0], [1, 0], [1, 0]])
    assert notes_collision_check(dfm(t_plus=(0, 0, 1)), needed)


def test_same_frame_and_same_directions_is_possible():
    part_dfm = dfm(t_plus=(1, 0, 0), t_minus=(0, 0, 1))
    needed = transform_dfm_notes(part_dfm, np.eye(4))
    assert not notes_collision_check(part_dfm, needed)


def test_both_counts_must_hold():
    reference = dfm(t_plus=(1, 1, 0))  # 2 in +, 0 in -
    needed = transform_dfm_notes(dfm(t_minus=(1, 0, 0)), np.eye(4))  # 0 in +, 1 in -
    assert notes_collision_check(reference, needed)


def test_unknown_collision_method_is_rejected():
    with pytest.raises(ValueError, match="collision_method"):
        AssemblyDigraph(
            file_name="data/assembly_2/assembly_2_parts.json",
            dfm_file="data/assembly_2/assembly_2_dfm.json",
            collision_method="unknown",
        )


def test_default_is_directions_and_legacy_name_is_gone():
    digraph = AssemblyDigraph(
        file_name="data/assembly_2/assembly_2_parts.json",
        dfm_file="data/assembly_2/assembly_2_dfm.json",
    )
    assert digraph.collision_method == "directions"
    with pytest.raises(ValueError, match="collision_method"):
        AssemblyDigraph(
            file_name="data/assembly_2/assembly_2_parts.json",
            dfm_file="data/assembly_2/assembly_2_dfm.json",
            collision_method="legacy",
        )


def test_dfm_is_stored_per_part_name():
    digraph = AssemblyDigraph(
        file_name="data/assembly_2/assembly_2_parts.json",
        dfm_file="data/assembly_2/assembly_2_dfm.json",
        collision_method="jms",
    )
    edge = digraph.graph.edges["1769115X", "1769143X"]
    # joint12, 1769115X: x and z free in - direction
    np.testing.assert_array_equal(edge["fm"]["1769115X"][:2], [[0, 0, 0], [1, 0, 1]])


# --- method="directions" ---------------------------------------------------

from pycaalp.gapp.freedom_matrices import (  # noqa: E402
    directions_complete_collision_check,
)

DFM_2 = "data/assembly_2/assembly_2_dfm.json"


def stl_tools():
    """The direction set is made by the STL tools (optional extra "stl")."""
    pytest.importorskip("fcl")
    pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    from pycaalp.freedom_matrices_stl_based import regenerate_dfm_json

    return regenerate_dfm_json


def test_sphere_directions_are_unit_vectors_in_opposite_pairs():
    dirs = stl_tools().sphere_directions(400)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
    np.testing.assert_allclose(dirs[:200], -dirs[200:])
    # Evenly spread: every direction has a neighbour within about 10 degrees
    cos = np.clip(dirs @ dirs.T - 2 * np.eye(400), -1, 1)
    assert np.degrees(np.arccos(cos.max(axis=1))).max() < 12


def test_direction_set_contains_joint_axes_once():
    frame = np.eye(3)
    dirs = stl_tools().direction_set([frame, frame], 400)
    half = len(dirs) // 2
    np.testing.assert_allclose(dirs[:half], -dirs[half:])
    for axis in np.vstack([frame, -frame]):
        assert np.isclose(dirs @ axis, 1.0).sum() == 1


def tiny_graph(free_new_a, free_new_b):
    """Part "n" joined to "a" and "b"; 4 directions, given as index lists."""
    import networkx as nx

    def mask(indices):
        free = np.zeros(4, dtype=bool)
        free[indices] = True
        return free

    graph = nx.Graph()
    graph.add_edge("n", "a", free_dirs={"n": mask(free_new_a)})
    graph.add_edge("n", "b", free_dirs={"n": mask(free_new_b)})
    graph.add_edge("a", "b")
    return graph


def test_directions_common_direction_is_possible():
    graph = tiny_graph([0, 1], [1, 2])
    placed = graph.edge_subgraph([("a", "b")])
    assert not directions_complete_collision_check(graph, placed, ("n", "a"), "n")


def test_directions_no_common_direction_is_a_collision():
    graph = tiny_graph([0, 1], [2, 3])
    placed = graph.edge_subgraph([("a", "b")])
    assert directions_complete_collision_check(graph, placed, ("n", "a"), "n")


def test_directions_ignores_parts_not_placed_yet():
    graph = tiny_graph([0, 1], [2, 3])
    graph.remove_edge("a", "b")
    graph.add_edge("a", "c")
    placed = graph.edge_subgraph([("a", "c")])  # b is not placed
    assert not directions_complete_collision_check(graph, placed, ("n", "a"), "n")


def test_directions_needs_free_directions_in_the_file(tmp_path):
    import json

    with open(DFM_2, encoding="utf-8") as file:
        data = json.load(file)
    del data["directions"]
    for joint in data.values():
        joint.pop("free_directions")
    matrices_only = tmp_path / "dfm_without_directions.json"
    matrices_only.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="free directions"):
        AssemblyDigraph(
            file_name="data/assembly_2/assembly_2_parts.json",
            dfm_file=str(matrices_only),
            collision_method="directions",
        )


def test_assembly_2_partner_lists_are_mirror_images():
    import json

    with open(DFM_2, encoding="utf-8") as file:
        data = json.load(file)
    n = len(data["directions"])
    for name, joint in data.items():
        if name == "directions":
            continue
        part_p, part_q = joint["free_directions"].values()
        assert sorted((i + n // 2) % n for i in part_p) == sorted(part_q)


def test_assembly_2_p12_has_free_directions_around_up():
    digraph = AssemblyDigraph(
        file_name="data/assembly_2/assembly_2_parts.json",
        dfm_file=DFM_2,
        collision_method="directions",
    )
    graph = digraph.graph
    free = (
        graph.edges["1769115X", "1769143X"]["free_dirs"]["1769115X"]
        & graph.edges["1769115X", "1885921X"]["free_dirs"]["1769115X"]
    )
    import json

    with open(DFM_2, encoding="utf-8") as file:
        dirs = np.array(json.load(file)["directions"])
    assert free.sum() > 50
    mean = dirs[free].mean(axis=0)
    assert mean[2] / np.linalg.norm(mean) > 0.8  # within about 35 degrees of +z
