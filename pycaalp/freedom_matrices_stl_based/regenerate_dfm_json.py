"""Regenerate the DoF matrices of a DFM JSON file from the STL files.

The parts of each joint and the joint frames (Origin, Xuvec, Yuvec, Zuvec) are
read from an existing DFM JSON file; no CSV file is needed. The output has the
same format, so it can be passed as ``dfm_file``.

Differences to ``DOFMatrixGenerator``:

- Collision test (``--overlap shrink``, the default): the meshes are first
  shrunk by the band (every vertex moved against its normal), and any FCL
  contact of the shrunk meshes is a collision. Only a closed (watertight) mesh
  has an inside to shrink towards; an open mesh, such as a pipe with open ends
  or a sheet, is left as it is and its closed partner takes the whole band. If
  both are closed, each takes half. The band of a joint is ``tol`` plus the
  chord error of both meshes near the joint (``chord_error``): how far the
  flat triangles of an STL can lie from the round surface they stand for. Two
  round surfaces that touch, such as a pin in a hole, cross each other's
  triangles when they slide on coarse meshes; FCL's penetration depth of such
  crossings is not a geometric depth and can be close to the size of a
  triangle, so ``depth`` blocks them, while ``shrink`` lets them slide and
  still blocks an overlap deeper than the band. If both meshes are open, or
  the shrunk meshes still touch in the assembled position (an overlap in the
  CAD model deeper than the band), the joint falls back to the depth rule on
  the (shrunk) meshes; the file marks it with "overlap_fallback". The band of
  each joint is stored as "overlap_band".
- Collision test ``--overlap depth`` (the earlier rule, kept for comparison):
  FCL contact, confirmed by FCL's penetration depth. A contact counts as a
  collision if it is more than ``tol`` deeper than the overlap the two parts
  already have in their assembled position. On coarse round fits it can block
  a free direction, and it misses a block pushed into a block.
- Translations are tested in small steps (``step``, default 0.5 mm) until the
  moving part is completely past the other part along the axis, so a part
  cannot jump past an obstacle.
- Rotations are tested in angle steps that move no vertex more than ``step``,
  up to the generator's largest angle (150 degrees).
- Only the first part of each joint is moved. The second part's matrix is its
  mirror image (T+ <-> T-, R+ <-> R-): moving p by +d relative to q is the same
  relative motion as moving q by -d relative to p, and the same holds for a
  rotation about an axis through the joint origin.
- A joint frame whose axes are not orthonormal is replaced by the nearest
  orthonormal frame (reported on the console).

Matrix layout as in the input JSON: rows are the joint's x, y, z axes, columns
are T+, T-, R+, R-; 1 means free.

Free directions (for ``collision_method="directions"``): the file gets a
top-level ``"directions"`` list of unit vectors in world coordinates, and each
joint a ``"free_directions"`` entry: per part, the indices of the directions
along which it can be moved away from the other part. The list is the same for
all joints (see ``direction_set``): ``--directions`` (default 400) directions
spread evenly over the sphere (about 10 degrees apart), plus both directions of
every joint axis: pins and sleeves only accept directions within a few degrees
of their axis (Assembly 2: 0 to 10 degrees), so the sphere directions alone can
miss them all. A free direction moves the part without tilting it, in its
assembled orientation, away from the other part; it is inserted along the
opposite direction. They are tested
with the same translation test as the matrices, and the other part's list is
again the mirror image (direction i free for p <=> its opposite free for q).
Pass ``--directions 0`` to skip them.

Without a DFM file, pass the parts JSON of the assembly instead (the file
given as ``file_name``). The joints are read from it, and each joint frame is
estimated from the two meshes (see ``contact_frame``): the origin is the
center of the contact area, x the main contact normal, z the direction along
which the contact normals do not change (the axis of a pipe in a sleeve), and
y = z x x. The STL files are found by ``stl_files.stl_path``: "<part>.stl", or
the file named for the part in the folder's "stl_files.json".

Usage:
    python -m pycaalp.freedom_matrices_stl_based.regenerate_dfm_json \\
        data/assembly_2/assembly_2_dfm.json <stl folder> \\
        data/assembly_2/assembly_2_dfm_new.json
    python -m pycaalp.freedom_matrices_stl_based.regenerate_dfm_json \\
        data/assembly_1/assembly_1_2_tech_parts.json data/assembly_1/stl \\
        data/assembly_1/assembly_1_dfm.json
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import fcl
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pycaalp.freedom_matrices_stl_based.stl_files import stl_path

STEP = 0.5  # mm, largest movement of any vertex between two tested poses
TOL = 0.05  # mm, penetration allowed beyond the assembled overlap
MAX_ANGLE = 150.0  # degrees, largest rotation tested (as in DOFMatrixGenerator)
FRAME_TOL = 1e-3  # largest |U U^T - I| entry accepted without correction
N_DIRECTIONS = 400  # world directions tested for the "directions" check
SMOOTH_DEG = 40.0  # edges bent less are facets of a curved surface (9+ sides);
# 45 degree chamfers and 90 degree corners are real corners
CHORD_RADIUS = 40.0  # mm, region around the joint origin for the chord error
CONTACT_GAP = 0.5  # mm, surface points closer than this to the other part are in contact
CONTACT_SPACING = 0.25  # mm, spacing of the surface points of the contact estimate


def sphere_directions(n: int) -> np.ndarray:
    """n unit vectors spread evenly over the sphere, in opposite pairs.

    The first n/2 cover the upper half (z > 0) on a Fibonacci spiral; the
    second n/2 are their opposites, so the opposite of direction i is
    direction (i + n/2) % n. Neighbouring directions are about
    sqrt(41253 / n) degrees apart (about 10 degrees for n = 400).
    """
    if n % 2:
        raise ValueError("n must be even, so that every direction has its opposite")
    half = n // 2
    i = np.arange(half)
    z = 1.0 - (i + 0.5) / half
    r = np.sqrt(1.0 - z**2)
    phi = i * np.pi * (3.0 - np.sqrt(5.0))
    upper = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    return np.vstack([upper, -upper])


def direction_set(frames, n_sphere: int, merge_deg: float = 0.01) -> np.ndarray:
    """Directions for the free-direction lists, in opposite pairs.

    ``sphere_directions(n_sphere)`` plus the x, y and z axes of every joint
    frame, in both directions. An axis within ``merge_deg`` of a direction
    already in the set is not added again. Keep it small: a pipe in a sleeve
    is often blocked half a degree away from its axis, so a nearby sphere
    direction cannot stand in for the axis. As in ``sphere_directions``, the
    opposite of direction i is direction (i + n/2) % n.

    Args:
        frames: Orthonormal joint frames, each with rows x, y, z.
        n_sphere: Number of evenly spread directions (even).
        merge_deg: Axes closer than this to a listed direction are merged.
    """
    upper = list(sphere_directions(n_sphere)[: n_sphere // 2])
    cos_merge = np.cos(np.radians(merge_deg))
    for axes in frames:
        for axis in axes:
            # Use the axis' direction in the upper half; its opposite follows
            key = next((c for c in axis[::-1] if abs(c) > 1e-9), 1.0)
            axis = axis if key > 0 else -axis
            listed = np.array(upper)
            if (np.abs(listed @ axis) < cos_merge).all():
                upper.append(axis)
    upper = np.array(upper)
    return np.vstack([upper, -upper])


def orthonormal_frame(axes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest orthonormal frame to the given axes (rows x, y, z).

    Returns:
        The orthonormal axes, and the angle in degrees each axis was moved.
    """
    u, _, vt = np.linalg.svd(axes)
    fixed = u @ vt
    if np.linalg.det(fixed) < 0:
        raise ValueError("Joint frame is left-handed")
    moved = np.degrees(
        np.arccos(
            np.clip(
                np.sum(fixed * axes, axis=1) / np.linalg.norm(axes, axis=1), -1, 1
            )
        )
    )
    return fixed, moved


def _near_box(mesh: trimesh.Trimesh, lo, hi) -> trimesh.Trimesh:
    """The faces of the mesh whose bounding box reaches into the box lo-hi."""
    tri = mesh.triangles
    keep = ((tri.max(axis=1) >= lo) & (tri.min(axis=1) <= hi)).all(axis=1)
    return mesh.submesh([np.flatnonzero(keep)], append=True)


def contact_frame(mesh_p: trimesh.Trimesh, mesh_q: trimesh.Trimesh,
                  gap: float = CONTACT_GAP, spacing: float = CONTACT_SPACING):
    """Joint frame estimated from where two meshes touch.

    Both surfaces are sampled about every `spacing` mm near the overlap of
    their bounding boxes; the points of p closer than `gap` to q form the
    contact. Its frame:

    - origin: the mean of the contact points;
    - x: the main normal of p at the contact, pointing towards q;
    - z: the direction along which the contact normals do not change, e.g.
      the axis of a pipe in a sleeve or of a bracket on a pipe;
    - y = z x x, so that the frame is right-handed.

    x and z are the eigenvectors of the normals' scatter matrix with the
    largest and smallest eigenvalue.

    Returns:
        origin (3,), axes (3, 3) with rows x, y, z, and the number of contact
        points.
    """
    lo = np.maximum(mesh_p.bounds[0], mesh_q.bounds[0]) - gap - 1.0
    hi = np.minimum(mesh_p.bounds[1], mesh_q.bounds[1]) + gap + 1.0
    if (lo > hi).any():
        raise ValueError("The bounding boxes of the two parts do not touch")
    near_p, near_q = _near_box(mesh_p, lo, hi), _near_box(mesh_q, lo, hi)

    def sample(mesh):
        count = int(np.clip(mesh.area / spacing**2, 1000, 400_000))
        return trimesh.sample.sample_surface(mesh, count, seed=0)

    points_p, faces_p = sample(near_p)
    points_q, _ = sample(near_q)
    distance, _ = cKDTree(points_q).query(points_p, distance_upper_bound=gap)
    contact = np.isfinite(distance)
    if contact.sum() < 3:
        raise ValueError(f"The parts are not within {gap} mm of each other")
    points = points_p[contact]
    normals = near_p.face_normals[faces_p[contact]]
    _, vectors = np.linalg.eigh(normals.T @ normals / len(normals))  # ascending
    x, z = vectors[:, 2], vectors[:, 0]
    towards_q = mesh_q.bounds.mean(axis=0) - points.mean(axis=0)
    if x @ towards_q < 0:
        x = -x
    y = np.cross(z, x)
    return points.mean(axis=0), np.array([x, y, z]), int(contact.sum())


def chord_error(mesh: trimesh.Trimesh, center, radius: float = CHORD_RADIUS) -> float:
    """How far the triangles of the mesh can lie from its smooth surface.

    For two faces that meet at a smooth edge (bent less than SMOOTH_DEG), the
    true surface bulges out of the flat faces by about the face width across
    the edge times the bend angle / 8 (the sagitta of the arc). Returned is the
    99th percentile over the edges within `radius` of `center`; sharper edges
    are real corners of the part and are left out.
    """
    edges = mesh.vertices[mesh.face_adjacency_edges]
    length = np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)
    width = (2 * mesh.area_faces[mesh.face_adjacency].min(axis=1)
             / np.maximum(length, 1e-12))
    angle = mesh.face_adjacency_angles
    near = np.linalg.norm(edges.mean(axis=1) - center, axis=1) < radius
    keep = near & (angle < np.radians(SMOOTH_DEG))
    if not keep.any():
        return 0.0
    return float(np.percentile(width[keep] * angle[keep] / 8, 99))


def shrink(mesh: trimesh.Trimesh, distance: float) -> trimesh.Trimesh:
    """The mesh with every vertex moved by `distance` against its normal."""
    moved = mesh.vertices - mesh.vertex_normals * distance
    return trimesh.Trimesh(moved, mesh.faces, process=False)


class JointTester:
    """Collision tests of part p moving against fixed part q at one joint.

    With `band` None, a contact is a collision if FCL's penetration depth is
    more than `tol` above the assembled one. With a band, the closed meshes
    are shrunk by it (half each if both are closed) and every contact is a
    collision (see the module text).
    """

    def __init__(self, mesh_p: trimesh.Trimesh, mesh_q: trimesh.Trimesh, step, tol,
                 band=None):
        self.points_p = mesh_p.vertices
        self.points_q = mesh_q.vertices
        self.band = band
        self.fallback = False
        if band is not None:
            closed = [mesh_p.is_watertight, mesh_q.is_watertight]
            if any(closed):
                share = band / sum(closed)
                mesh_p = shrink(mesh_p, share) if closed[0] else mesh_p
                mesh_q = shrink(mesh_q, share) if closed[1] else mesh_q
        self.n_faces = len(mesh_p.faces) + len(mesh_q.faces)
        self.obj_p = fcl.CollisionObject(
            trimesh.collision.mesh_to_BVH(mesh_p), fcl.Transform()
        )
        self.obj_q = fcl.CollisionObject(
            trimesh.collision.mesh_to_BVH(mesh_q), fcl.Transform()
        )
        self.step = step
        self.tol = tol
        self.assembled_depth = self.depth(np.eye(3), np.zeros(3))
        # Both open, or shrunk meshes that still touch when assembled: depth rule
        self.fallback = band is not None and (
            not any(closed) or self.assembled_depth > 0)

    def depth(self, rot: np.ndarray, trans: np.ndarray) -> float:
        """Deepest contact between p (moved by rot, trans) and q; 0 if none."""
        self.obj_p.setTransform(fcl.Transform(rot, trans))
        if not fcl.collide(self.obj_p, self.obj_q, fcl.CollisionRequest()):
            return 0.0
        request = fcl.CollisionRequest(
            num_max_contacts=self.n_faces, enable_contact=True
        )
        result = fcl.CollisionResult()
        fcl.collide(self.obj_p, self.obj_q, request, result)
        return max((c.penetration_depth for c in result.contacts), default=0.0)

    def blocked(self, rot: np.ndarray, trans: np.ndarray) -> bool:
        if self.band is not None and not self.fallback:
            self.obj_p.setTransform(fcl.Transform(rot, trans))
            return bool(fcl.collide(self.obj_p, self.obj_q, fcl.CollisionRequest()))
        return self.depth(rot, trans) > self.assembled_depth + self.tol

    def translation_free(self, direction: np.ndarray) -> bool:
        """Move p along direction until it is completely past q."""
        clear = (self.points_q @ direction).max() - (self.points_p @ direction).min()
        for dist in np.arange(self.step, clear + 2 * self.step, self.step):
            if self.blocked(np.eye(3), direction * dist):
                return False
        return True

    def rotation_free(self, axis: np.ndarray, origin: np.ndarray, sign: float) -> bool:
        """Rotate p about the axis through origin, up to MAX_ANGLE."""
        rel = self.points_p - origin
        radius = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1).max()
        d_angle = min(np.radians(1.0), self.step / max(radius, 1e-9))
        for angle in np.arange(d_angle, np.radians(MAX_ANGLE) + d_angle, d_angle):
            rot = Rotation.from_rotvec(sign * min(angle, np.radians(MAX_ANGLE)) * axis)
            rot = rot.as_matrix()
            if self.blocked(rot, origin - rot @ origin):
                return False
        return True


def joint_matrices(args) -> tuple:
    """DoF matrices (3x4, rows x, y, z; columns T+, T-, R+, R-) of both parts."""
    name, part_p, part_q, stl_dir, origin, axes, step, tol, overlap, directions = args
    start = time.time()
    load = lambda part: trimesh.load(stl_path(stl_dir, part), force="mesh")
    mesh_p, mesh_q = load(part_p), load(part_q)
    band = None
    if overlap == "shrink":
        band = tol + chord_error(mesh_p, origin) + chord_error(mesh_q, origin)
    tester = JointTester(mesh_p, mesh_q, step, tol, band)
    dfm_p = np.zeros((3, 4), dtype=int)
    for i, axis in enumerate(axes):
        dfm_p[i, 0] = tester.translation_free(axis)
        dfm_p[i, 1] = tester.translation_free(-axis)
        dfm_p[i, 2] = tester.rotation_free(axis, origin, 1.0)
        dfm_p[i, 3] = tester.rotation_free(axis, origin, -1.0)
    # Mirror image for the other part: T+ <-> T-, R+ <-> R-
    dfm_q = dfm_p[:, [1, 0, 3, 2]]
    free_p = free_q = None
    if directions is not None:
        n_dirs = len(directions)
        free = np.array([tester.translation_free(d) for d in directions])
        free_p = np.flatnonzero(free).tolist()
        # Direction i free for p <=> its opposite (i + n/2) % n free for q
        free_q = sorted((i + n_dirs // 2) % n_dirs for i in free_p)
    return (name, dfm_p, dfm_q, free_p, free_q, tester.assembled_depth,
            time.time() - start, band, tester.fallback)


def format_json(data: dict) -> str:
    """JSON with each matrix row on one line, as in the original files."""
    text = json.dumps(data, indent=4)
    # Collapse the innermost lists (matrix rows and vectors) onto one line
    return re.sub(
        r"\[\s+([^\[\]]*?)\s+\]",
        lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
        text,
    )


def frames_from_meshes(parts_json: dict, stl_dir) -> dict:
    """A DFM-like dict (parts and frames, no matrices yet) from a parts JSON."""
    meshes = {}

    def load(part):
        if part not in meshes:
            meshes[part] = trimesh.load(stl_path(stl_dir, part), force="mesh")
        return meshes[part]

    source = {}
    for name, joint in parts_json["joints"].items():
        part_p, part_q = joint["parts"]
        origin, axes, n_points = contact_frame(load(part_p), load(part_q))
        print(f"{name}: frame from {n_points} contact points, origin"
              f" {np.round(origin, 1).tolist()}", flush=True)
        source[name] = {
            "dfm": {part_p: None, part_q: None},
            "Origin": np.round(origin, 3).tolist(),
            "Xuvec": np.round(axes[0], 9).tolist(),
            "Yuvec": np.round(axes[1], 9).tolist(),
            "Zuvec": np.round(axes[2], 9).tolist(),
        }
    return source


def _run(tasks, workers):
    """Results of joint_matrices, in the order they are done."""
    if workers == 1:  # in this process, e.g. for debugging and tests
        yield from map(joint_matrices, tasks)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(joint_matrices, task) for task in tasks]
        for future in as_completed(futures):
            yield future.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dfm_json", help="existing DFM JSON (parts and frames), or"
                        " the parts JSON of the assembly (frames from the meshes)")
    parser.add_argument("stl_dir", help="folder with the STL files of the parts")
    parser.add_argument("output", help="new DFM JSON to write")
    parser.add_argument("--step", type=float, default=STEP)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--overlap", choices=("shrink", "depth"), default="shrink",
                        help="collision test (see the module text)")
    parser.add_argument("--directions", type=int, default=N_DIRECTIONS,
                        help="number of world directions for the free-direction"
                        " lists (0: matrices only)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="processes for the joints (1: no process pool)")
    parser.add_argument("--joints", nargs="*", help="only these joints")
    opts = parser.parse_args(argv)

    with open(opts.dfm_json, encoding="utf-8") as file:
        source = json.load(file)
    if "joints" in source and "parts" in source:
        source = frames_from_meshes(source, opts.stl_dir)

    tasks, output, frames = [], {}, []
    for name, joint in source.items():
        if not isinstance(joint, dict) or "dfm" not in joint:
            continue  # e.g. the "directions" list of a regenerated file
        given = np.array([joint["Xuvec"], joint["Yuvec"], joint["Zuvec"]], dtype=float)
        axes = given
        if np.abs(axes @ axes.T - np.eye(3)).max() > FRAME_TOL:
            axes, moved = orthonormal_frame(axes)
            print(
                f"{name}: axes not orthonormal, replaced by the nearest orthonormal"
                f" frame (x, y, z moved by {np.round(moved, 2).tolist()} degrees)",
                flush=True,
            )
        else:
            axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        frames.append(axes)
        if opts.joints and name not in opts.joints:
            continue
        part_p, part_q = joint["dfm"].keys()
        # Keep the original numbers where the frame did not change
        frame = given if np.allclose(axes, given) else axes
        output[name] = {
            "dfm": {},
            "Origin": joint["Origin"],
            "Xuvec": joint["Xuvec"] if frame is given else frame[0].tolist(),
            "Yuvec": joint["Yuvec"] if frame is given else frame[1].tolist(),
            "Zuvec": joint["Zuvec"] if frame is given else frame[2].tolist(),
        }
        tasks.append(
            [name, part_p, part_q, opts.stl_dir, np.array(joint["Origin"], float),
             axes, opts.step, opts.tol, opts.overlap, None]
        )

    # One direction list for all joints, built from all frames of the file
    directions = direction_set(frames, opts.directions) if opts.directions else None
    for task in tasks:
        task[-1] = directions
    if directions is not None:
        print(f"{len(directions)} directions: {opts.directions} on the sphere"
              f" and {len(directions) - opts.directions} joint axes", flush=True)

    for (name, dfm_p, dfm_q, free_p, free_q, rest, secs, band,
         fallback) in _run(tasks, opts.workers):
        part_p, part_q = source[name]["dfm"].keys()
        output[name]["dfm"] = {part_p: dfm_p.tolist(), part_q: dfm_q.tolist()}
        if band is not None:
            output[name]["overlap_band"] = round(band, 4)
            if fallback:
                output[name]["overlap_fallback"] = True
        if free_p is not None:
            output[name]["free_directions"] = {part_p: free_p, part_q: free_q}
        print(
            f"{name}: {part_p} T+ {dfm_p[:, 0].tolist()} T- {dfm_p[:, 1].tolist()}"
            f" R+ {dfm_p[:, 2].tolist()} R- {dfm_p[:, 3].tolist()}"
            + (f" | free directions {len(free_p)}/{len(directions)}"
               if free_p is not None else "")
            + (f" | band {band:.3f} mm" if band is not None else "")
            + (" (depth rule: shrunk parts overlap)" if fallback else "")
            + f" | assembled overlap {rest:.3f} mm | {secs:.0f} s",
            flush=True,
        )

    if directions is not None:
        output["directions"] = np.round(directions, 9).tolist()
    with open(opts.output, "w", encoding="utf-8") as file:
        file.write(format_json(output) + "\n")
    print(f"written {opts.output}")


if __name__ == "__main__":
    sys.exit(main())
