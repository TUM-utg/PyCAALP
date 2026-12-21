"""The original DoF matrix generator (DOFMatrixGenerator) on two stacked boxes.

The top box sits on the base box. Moved up (T+ z) it is free, and pushed down
(T- z) into the base it is blocked, with either overlap measure.
"""

import numpy as np
import pytest

pytest.importorskip("pyvista")
pytest.importorskip("fcl")
trimesh = pytest.importorskip("trimesh")

from pycaalp.freedom_matrices_stl_based.dof_matrix_generator import (  # noqa: E402
    DOFMatrixGenerator,
)

# rows: origin, x, y, z of the joint frame (z not normalized on purpose)
JOINT_FRAME = np.array([[0.0, 0, 5], [1, 0, 0], [0, 1, 0], [0, 0, 2]])
Z, T_PLUS, T_MINUS = 2, 0, 1


@pytest.fixture(scope="module")
def boxes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("boxes")
    base = trimesh.creation.box(extents=(20, 20, 10))  # top at z = 5
    top = trimesh.creation.box(extents=(10, 10, 4))
    top.apply_translation((0, 0, 7))  # bottom at z = 5
    base.export(folder / "base.stl")
    top.export(folder / "top.stl")
    return str(folder / "top.stl"), str(folder / "base.stl")


@pytest.mark.parametrize("measure", ["penetration", "volume"])
def test_top_box_moves_up_but_not_into_the_base(boxes, measure):
    if measure == "volume":
        pytest.importorskip("meshlib")
    generator = DOFMatrixGenerator()
    generator.overlap_measure = measure
    top, base = boxes
    dfm_top = generator.construct_dof_matrix(top, base, JOINT_FRAME.copy(), "model1")
    assert dfm_top.shape == (3, 4)
    assert dfm_top[Z, T_PLUS] == 1
    assert dfm_top[Z, T_MINUS] == 0
    # The same joint seen from the base: it cannot move up into the top box
    dfm_base = generator.construct_dof_matrix(top, base, JOINT_FRAME.copy(), "model2")
    assert dfm_base[Z, T_PLUS] == 0


def test_joint_axes_are_normalized():
    frame = DOFMatrixGenerator().process_joint_coordinate(JOINT_FRAME.copy())
    np.testing.assert_allclose(np.linalg.norm(frame[1:], axis=1), 1.0)
    np.testing.assert_allclose(frame[0], JOINT_FRAME[0])
