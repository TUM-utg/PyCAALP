"""Regenerate the DoF matrices of a DFM JSON file from the STL files.

The parts of each joint and the joint frames (Origin, Xuvec, Yuvec, Zuvec) are
read from an existing DFM JSON file; no CSV file is needed. The output has the
same format, so it can be passed as ``dfm_file``.

Differences to ``DOFMatrixGenerator``:

- Collision test: FCL contact, confirmed by FCL's penetration depth. A contact
  counts as a collision if it is more than ``tol`` deeper than the overlap the
  two parts already have in their assembled position.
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

Usage:
    python -m pycaalp.freedom_matrices_stl_based.regenerate_dfm_json \\
        data/assembly_2/assembly_2_dfm.json <stl folder> \\
        data/assembly_2/assembly_2_dfm_v2.json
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
from scipy.spatial.transform import Rotation

STEP = 0.5  # mm, largest movement of any vertex between two tested poses
TOL = 0.05  # mm, penetration allowed beyond the assembled overlap
MAX_ANGLE = 150.0  # degrees, largest rotation tested (as in DOFMatrixGenerator)
FRAME_TOL = 1e-3  # largest |U U^T - I| entry accepted without correction
N_DIRECTIONS = 400  # world directions tested for the "directions" check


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


def direction_set(frames, n_sphere: int, merge_deg: float = 0.5) -> np.ndarray:
    """Directions for the free-direction lists, in opposite pairs.

    ``sphere_directions(n_sphere)`` plus the x, y and z axes of every joint
    frame, in both directions. An axis within ``merge_deg`` of a direction
    already in the set is not added again. As in ``sphere_directions``, the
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


class JointTester:
    """Collision tests of part p moving against fixed part q at one joint."""

    def __init__(self, mesh_p: trimesh.Trimesh, mesh_q: trimesh.Trimesh, step, tol):
        self.points_p = mesh_p.vertices
        self.points_q = mesh_q.vertices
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
    name, part_p, part_q, stl_dir, origin, axes, step, tol, directions = args
    start = time.time()
    load = lambda part: trimesh.load(
        os.path.join(stl_dir, f"{part}.stl"), force="mesh"
    )
    tester = JointTester(load(part_p), load(part_q), step, tol)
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
            time.time() - start)


def format_json(data: dict) -> str:
    """JSON with each matrix row on one line, as in the original files."""
    text = json.dumps(data, indent=4)
    # Collapse the innermost lists (matrix rows and vectors) onto one line
    return re.sub(
        r"\[\s+([^\[\]]*?)\s+\]",
        lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
        text,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dfm_json", help="existing DFM JSON (parts and frames)")
    parser.add_argument("stl_dir", help="folder with <part>.stl files")
    parser.add_argument("output", help="new DFM JSON to write")
    parser.add_argument("--step", type=float, default=STEP)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--directions", type=int, default=N_DIRECTIONS,
                        help="number of world directions for the free-direction"
                        " lists (0: matrices only)")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--joints", nargs="*", help="only these joints")
    opts = parser.parse_args(argv)

    with open(opts.dfm_json, encoding="utf-8") as file:
        source = json.load(file)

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
             axes, opts.step, opts.tol, None]
        )

    # One direction list for all joints, built from all frames of the file
    directions = direction_set(frames, opts.directions) if opts.directions else None
    for task in tasks:
        task[-1] = directions
    if directions is not None:
        print(f"{len(directions)} directions: {opts.directions} on the sphere"
              f" and {len(directions) - opts.directions} joint axes", flush=True)

    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        futures = [pool.submit(joint_matrices, task) for task in tasks]
        for future in as_completed(futures):
            name, dfm_p, dfm_q, free_p, free_q, rest, secs = future.result()
            part_p, part_q = source[name]["dfm"].keys()
            output[name]["dfm"] = {part_p: dfm_p.tolist(), part_q: dfm_q.tolist()}
            if free_p is not None:
                output[name]["free_directions"] = {part_p: free_p, part_q: free_q}
            print(
                f"{name}: {part_p} T+ {dfm_p[:, 0].tolist()} T- {dfm_p[:, 1].tolist()}"
                f" R+ {dfm_p[:, 2].tolist()} R- {dfm_p[:, 3].tolist()}"
                + (f" | free directions {len(free_p)}/{len(directions)}"
                   if free_p is not None else "")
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
