"""Tests for pycaalp/gapp/plot_cad.py (the step logic; rendering is not tested)."""

import networkx as nx
import numpy as np

from pycaalp.gapp.plot_cad import _deepest_free_direction, cad_steps

# +x, -x, +y, -y, +z, -z
DIRECTIONS = np.array([
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
], float)


def _free(*indices):
    mask = np.zeros(len(DIRECTIONS), bool)
    mask[list(indices)] = True
    return mask


def _graph():
    """A - B - C in a triangle; C is the part whose directions matter."""
    graph = nx.Graph()
    joints = {
        ("A", "B"): {"A": _free(4), "B": _free(5)},
        ("B", "C"): {"B": _free(0), "C": _free(1, 4)},
        ("A", "C"): {"A": _free(0, 2), "C": _free(1, 3, 4)},
    }
    for i, ((p, q), free) in enumerate(joints.items()):
        graph.add_edge(p, q, name=f"joint{i + 1}", absolute_time=10.0 * (i + 1),
                       free_dirs=free, coord_sys=np.zeros((4, 3)))
    return graph


def test_first_step_moves_the_first_part_onto_the_second():
    steps = cad_steps(_graph(), [[("A", "B")], [("B", "C"), ("A", "C")]], DIRECTIONS)
    assert steps[0]["base"] == "B"
    assert steps[0]["new_part"] == "A"
    np.testing.assert_array_equal(steps[0]["direction"], DIRECTIONS[4])


def test_new_part_needs_a_direction_free_at_all_joints_to_placed_parts():
    steps = cad_steps(_graph(), [[("A", "B")], [("B", "C"), ("A", "C")]], DIRECTIONS)
    # C joins B; A is placed too, so C needs a direction free at B-C and A-C
    assert steps[1]["new_part"] == "C"
    assert steps[1]["base"] is None
    assert steps[1]["station"] == 1
    assert steps[1]["direction"] is not None
    assert np.flatnonzero((DIRECTIONS == steps[1]["direction"]).all(axis=1))[0] in (1, 4)


def test_joint_between_placed_parts_adds_no_part():
    steps = cad_steps(_graph(), [[("A", "B")], [("B", "C"), ("A", "C")]], DIRECTIONS)
    assert steps[2]["new_part"] is None
    assert steps[2]["direction"] is None


def test_no_directions_means_no_motion():
    steps = cad_steps(_graph(), [[("A", "B"), ("B", "C"), ("A", "C")]], None)
    assert [s["new_part"] for s in steps] == ["A", "C", None]
    assert all(s["direction"] is None for s in steps)


def test_deepest_free_direction_is_the_middle_of_the_cone():
    angles = np.radians(np.arange(0, 360, 30))
    directions = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)]
    free = np.zeros(len(angles), bool)
    free[[2, 3, 4]] = True  # 60, 90 and 120 degrees
    np.testing.assert_allclose(
        _deepest_free_direction(free, directions), directions[3], atol=1e-12
    )
