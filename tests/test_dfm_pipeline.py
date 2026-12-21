"""From STL files to the plan on the CAD model, on a small synthetic assembly.

P1 is a plate with a hole, P2 a pin through the hole, and P3 a cap that sits
on the top of the pin. The pin can only leave the plate along its axis (±z),
and the cap cannot move down into the pin. The DFM file is made by
``regenerate_dfm_json`` from the parts JSON (frames from the meshes), and then
used for the digraph, the collision check and the CAD figures.
"""

import json
import zipfile

import numpy as np
import pytest

pytest.importorskip("fcl")
trimesh = pytest.importorskip("trimesh")
pytest.importorskip("scipy")

from pycaalp.freedom_matrices_stl_based import regenerate_dfm_json  # noqa: E402
from pycaalp.freedom_matrices_stl_based.stl_files import stl_path  # noqa: E402
from pycaalp.gapp.assembly_digraph import AssemblyDigraph  # noqa: E402

PARTS = {
    "parts": {
        "P1": {"weight": 1.0, "handling": 1},
        "P2": {"weight": 0.2, "handling": 2},
        "P3": {"weight": 0.5, "handling": 1},
    },
    "joints": {
        "joint1": {"parts": ["P2", "P1"], "technology": "PRESS", "time": 10,
                   "tolerance": 2},
        "joint2": {"parts": ["P3", "P2"], "technology": "WELD", "time": 20,
                   "tolerance": 1},
    },
}
NUM_DIRECTIONS = 40
PIN_FILE = "pin_export_v2.stl"  # not "<part>.stl": found by stl_files.json


def _meshes():
    plate = trimesh.creation.annulus(r_min=5, r_max=15, height=4, sections=24)
    pin = trimesh.creation.cylinder(radius=5, height=20, sections=24)  # z -10..10
    cap = trimesh.creation.box(extents=(16, 16, 4))
    cap.apply_translation((0, 0, 12))  # on the top of the pin
    return {"P1": plate, "P2": pin, "P3": cap}


@pytest.fixture(scope="module")
def assembly(tmp_path_factory):
    """STL folder, parts JSON and the generated DFM file."""
    root = tmp_path_factory.mktemp("synthetic")
    stl_dir = root / "stl"
    stl_dir.mkdir()
    for part, mesh in _meshes().items():
        mesh.export(stl_dir / (PIN_FILE if part == "P2" else f"{part}.stl"))
    (stl_dir / "stl_files.json").write_text(json.dumps({"P2": PIN_FILE}))
    parts_json = root / "parts.json"
    parts_json.write_text(json.dumps(PARTS))
    dfm_json = root / "dfm.json"
    regenerate_dfm_json.main([
        str(parts_json), str(stl_dir), str(dfm_json),
        "--directions", str(NUM_DIRECTIONS), "--workers", "1",
    ])
    with open(dfm_json, encoding="utf-8") as file:
        dfm = json.load(file)
    return {"root": root, "stl_dir": stl_dir, "parts_json": parts_json,
            "dfm_json": dfm_json, "dfm": dfm}


def _free(dfm, joint, part):
    return np.array(dfm["directions"])[dfm[joint]["free_directions"][part]]


# --- stl_files --------------------------------------------------------------

def test_stl_path_uses_the_map_and_the_part_name(assembly):
    stl_dir = assembly["stl_dir"]
    assert stl_path(stl_dir, "P2").name == PIN_FILE
    assert stl_path(stl_dir, "P1").name == "P1.stl"
    with pytest.raises(FileNotFoundError, match="P9"):
        stl_path(stl_dir, "P9")


# --- regenerate_dfm_json ----------------------------------------------------

def test_dfm_file_has_matrices_bands_and_directions(assembly):
    dfm = assembly["dfm"]
    n = len(dfm["directions"])
    assert n >= NUM_DIRECTIONS and n % 2 == 0
    for joint in ("joint1", "joint2"):
        entry = dfm[joint]
        assert set(entry["dfm"]) == set(PARTS["joints"][joint]["parts"])
        assert all(np.shape(m) == (3, 4) for m in entry["dfm"].values())
        assert entry["overlap_band"] > 0.05
        assert "overlap_fallback" not in entry
        axes = np.array([entry["Xuvec"], entry["Yuvec"], entry["Zuvec"]])
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-6)
        # The two parts' lists are mirror images
        part_p, part_q = entry["free_directions"].values()
        assert sorted((i + n // 2) % n for i in part_p) == sorted(part_q)


def test_pin_leaves_the_plate_only_along_its_axis(assembly):
    free = _free(assembly["dfm"], "joint1", "P2")
    assert len(free) >= 2
    # Every free direction is within a few degrees of +z or -z
    assert np.degrees(np.arccos(np.abs(free[:, 2]).min())) < 10
    assert free[:, 2].max() > 0.99 and free[:, 2].min() < -0.99


def test_joint_frame_of_the_pin_is_along_the_pin(assembly):
    entry = assembly["dfm"]["joint1"]
    # z of the frame: the direction along which the contact normals do not change
    assert abs(entry["Zuvec"][2]) > 0.99
    np.testing.assert_allclose(entry["Origin"][:2], [0, 0], atol=0.5)


def test_cap_cannot_move_down_into_the_pin(assembly):
    free = _free(assembly["dfm"], "joint2", "P3")
    assert free[:, 2].min() > -0.2
    assert free[:, 2].max() > 0.99  # straight up is free


def test_depth_rule_and_given_frames(assembly, tmp_path, capsys):
    """Second run from the DFM file: kept frames, a skewed frame, one joint."""
    source = json.loads(assembly["dfm_json"].read_text())
    source["joint2"]["Xuvec"] = (np.array(source["joint2"]["Xuvec"])
                                 + [0.0, 0.02, 0.0]).tolist()
    given = tmp_path / "given.json"
    given.write_text(json.dumps(source))
    out = tmp_path / "depth.json"
    regenerate_dfm_json.main([
        str(given), str(assembly["stl_dir"]), str(out), "--overlap", "depth",
        "--directions", "0", "--joints", "joint2", "--workers", "1",
    ])
    assert "not orthonormal" in capsys.readouterr().out
    result = json.loads(out.read_text())
    assert set(result) == {"joint2"}  # only this joint, no direction list
    entry = result["joint2"]
    assert "overlap_band" not in entry and "free_directions" not in entry
    axes = np.array([entry["Xuvec"], entry["Yuvec"], entry["Zuvec"]])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-6)


def test_format_json_puts_matrix_rows_on_one_line():
    text = regenerate_dfm_json.format_json({"m": [[1, 0], [0, 1]]})
    assert "[1, 0]" in text and "[0, 1]" in text


# --- the digraph with the generated file ------------------------------------

@pytest.mark.parametrize("method", ["directions", "jms", "notes"])
def test_digraph_with_the_generated_file(assembly, method):
    digraph = AssemblyDigraph(
        file_name=str(assembly["parts_json"]),
        dfm_file=str(assembly["dfm_json"]),
        collision_method=method,
        log_format="ERROR",
    )
    digraph.compute_assembly_digraph_complete()
    # Both orders of the two joints are possible
    assert digraph.assembly_digraph.number_of_edges() == 4
    assert {"0_1", "2_1"} <= set(digraph.assembly_digraph.nodes)


# --- CAD figures ------------------------------------------------------------

@pytest.fixture(scope="module")
def renderer():
    """Skip the rendering tests where VTK cannot render off screen."""
    pv = pytest.importorskip("pyvista")
    try:
        plotter = pv.Plotter(off_screen=True, window_size=(64, 48))
        plotter.add_mesh(pv.Sphere())
        image = plotter.screenshot(return_img=True)
        plotter.close()
    except Exception as error:  # noqa: BLE001 - any VTK/OpenGL failure
        pytest.skip(f"no off-screen rendering: {error}")
    if image is None or image.size == 0:
        pytest.skip("no off-screen rendering")
    return pv


@pytest.fixture(scope="module")
def planned(assembly):
    digraph = AssemblyDigraph(
        file_name=str(assembly["parts_json"]),
        dfm_file=str(assembly["dfm_json"]),
        log_format="ERROR",
    )
    digraph.compute_assembly_digraph_complete()
    best_path = [[("P2", "P1")], [("P3", "P2")]]  # two stations, one joint each
    return digraph, best_path


def test_load_part_meshes_from_a_folder_and_a_zip(assembly, renderer, tmp_path):
    from pycaalp.gapp.plot_cad import load_part_meshes

    folder = load_part_meshes(["P1", "P2", "P3"], assembly["stl_dir"])
    archive = tmp_path / "parts.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for part in ("P1", "P3"):
            zipped.write(assembly["stl_dir"] / f"{part}.stl", f"cad/{part}.stl")
    zipped_meshes = load_part_meshes(["P1", "P3"], archive)
    assert set(folder) == {"P1", "P2", "P3"}
    assert zipped_meshes["P1"].n_cells == folder["P1"].n_cells
    with pytest.raises(FileNotFoundError):
        load_part_meshes(["P2"], archive)
    decimated = load_part_meshes(["P2"], assembly["stl_dir"], max_faces=40)
    assert decimated["P2"].n_cells < folder["P2"].n_cells


def test_cad_sequence_gif_png_and_parts(assembly, planned, renderer, tmp_path):
    from PIL import Image

    from pycaalp.gapp.plot_cad import plot_cad_parts, plot_cad_sequence

    digraph, best_path = planned
    gif = tmp_path / "sequence.gif"
    plot_cad_sequence(digraph, best_path, file=gif, stl_source=assembly["stl_dir"],
                      frames=2, size=(480, 300))
    with Image.open(gif) as image:
        assert image.size == (480, 300)
        assert image.n_frames == 2 * (2 + 1)  # 2 steps, each 2 moving frames + 1
    png = tmp_path / "sequence.png"
    plot_cad_sequence(digraph, best_path, file=png, stl_source=assembly["stl_dir"],
                      view=(0, -1, 0), up=(0, 0, 1))
    parts = tmp_path / "parts.png"
    plot_cad_parts(digraph, best_path, file=parts, stl_source=assembly["stl_dir"])
    for file in (png, parts):
        with Image.open(file) as image:
            assert image.size[0] > 100 and image.size[1] > 100
