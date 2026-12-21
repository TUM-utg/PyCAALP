"""The collision tests of the DFM generator on coarse meshes with known answers.

A pin and a hole (or an open tube) of the same diameter, with different
numbers of sides, so that their triangles cross where the round surfaces
touch; and two blocks face to face. "shrink" is the generator's default test
(with the chord-error band), "depth" the earlier one (``--overlap depth``).
"""

import numpy as np
import pytest

pytest.importorskip("fcl")
trimesh = pytest.importorskip("trimesh")
pytest.importorskip("scipy")

from trimesh.transformations import rotation_matrix  # noqa: E402

from pycaalp.freedom_matrices_stl_based.regenerate_dfm_json import (  # noqa: E402
    JointTester,
    chord_error,
)

X, Z = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
ORIGIN = np.zeros(3)


def _pin():
    return trimesh.creation.cylinder(radius=5, height=20, sections=10)


def _plate_with_hole():
    plate = trimesh.creation.annulus(r_min=5, r_max=20, height=4, sections=13)
    plate.apply_transform(rotation_matrix(0.1, [0, 0, 1]))
    return plate


def _open_tube():
    tube = trimesh.creation.cylinder(radius=5, height=8, sections=13)
    side = np.flatnonzero(np.abs(tube.face_normals[:, 2]) < 0.5)
    tube = tube.submesh([side], append=True)  # no caps: open at both ends
    tube.apply_transform(rotation_matrix(0.1, [0, 0, 1]))
    return tube


def _blocks():
    a = trimesh.creation.box([10, 10, 10])
    b = trimesh.creation.box([10, 10, 10])
    b.apply_translation([10, 0, 0])
    return a, b


def _shrink_tester(p, q):
    band = 0.05 + chord_error(p, ORIGIN) + chord_error(q, ORIGIN)
    return JointTester(p, q, 0.5, 0.05, band)


def test_chord_error_is_the_sagitta_of_a_polygon():
    expected = 5 * (1 - np.cos(np.pi / 10))
    assert chord_error(_pin(), ORIGIN) == pytest.approx(expected, rel=0.02)
    assert chord_error(trimesh.creation.box([10, 10, 10]), ORIGIN) == 0.0


@pytest.mark.parametrize("hole", [_plate_with_hole, _open_tube])
def test_shrink_lets_a_pin_slide_in_a_coarse_hole_and_blocks_sideways(hole):
    tester = _shrink_tester(_pin(), hole())
    assert not tester.fallback
    assert tester.translation_free(Z) and tester.translation_free(-Z)
    assert not tester.translation_free(X) and not tester.translation_free(-X)


def test_depth_blocks_a_pin_sliding_in_a_coarse_open_tube():
    """The failure that the shrink test fixes."""
    tester = JointTester(_pin(), _open_tube(), 0.5, 0.05)
    assert not tester.translation_free(Z)


def test_shrink_blocks_a_block_pushed_into_another():
    a, b = _blocks()
    tester = _shrink_tester(a, b)
    assert not tester.translation_free(X)
    assert tester.translation_free(-X) and tester.translation_free(Z)


def test_both_open_falls_back_to_the_depth_rule():
    tester = _shrink_tester(_open_tube(), _open_tube())
    assert tester.fallback
