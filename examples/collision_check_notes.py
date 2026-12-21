"""One collision check from Assembly 2, step by step, as in the DFM notes.

Part 1769115X has two joints:
    joint12 with 1769143X and joint13 with 1885921X.
With the "notes" method, this part cannot be added once both neighbours are
in place, which is why Assembly 2 has no feasible sequence with that method.

The script prints every step of the check and saves a figure with three
panels:
    1. The part's free translation directions at both joints, in world
       coordinates, using the joint axes u, v, w from the JSON.
    2. The check with joint12 as reference: joint13's directions converted to
       joint12's coordinates with the trafo the code builds (angles A, B, C).
    3. The same with joint13 as reference.

Run:  python examples/collision_check_notes.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pycaalp.gapp.assembly_digraph import AssemblyDigraph
from pycaalp.gapp.freedom_matrices import (
    notes_collision_check,
    relative_transf_mat,
    transform_dfm_notes,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "assembly_2"
FIGURE = Path(__file__).resolve().parent / "collision_check_notes.png"

PART = "1769115X"
JOINTS = {"joint12": "1769143X", "joint13": "1885921X"}
AXES = "xyz"


def free_directions(dfm):
    """Free translations of a DFM (rows T+, T-, R+, R-) as (label, unit vector)."""
    out = []
    for row, sign in ((0, "+"), (1, "-")):
        for k in range(3):
            if dfm[row, k]:
                vec = np.zeros(3)
                vec[k] = 1.0 if sign == "+" else -1.0
                out.append((f"{sign}{AXES[k]}", vec))
    return out


def counts(dfm):
    return np.count_nonzero(dfm[0]), np.count_nonzero(dfm[1])


def print_matrix(title, rows, row_labels, col_labels):
    print(f"  {title}")
    print("        " + "  ".join(f"{c:>6}" for c in col_labels))
    for label, row in zip(row_labels, rows):
        print(f"    {label:>3} " + "  ".join(f"{v:>6.3g}" for v in row))


def draw_arrows(ax, directions, color, label, style="-"):
    for i, (name, vec) in enumerate(directions):
        ax.quiver(0, 0, 0, *vec, color=color, linewidth=2.5, linestyle=style,
                  arrow_length_ratio=0.15, label=label if i == 0 else None)
        ax.text(*(1.12 * vec), name, color=color, fontsize=9)


def style_axes(ax, title, axis_labels=("x", "y", "z")):
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_zlabel(axis_labels[2], labelpad=8)
    ax.set_box_aspect(None, zoom=0.85)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=8)


def main():
    digraph = AssemblyDigraph(
        file_name=str(DATA / "assembly_2_parts.json"),
        dfm_file=str(DATA / "assembly_2_dfm.json"),
        collision_method="notes",
        log_format="WARNING",
    )
    graph = digraph.graph
    edge = {}
    for joint, other in JOINTS.items():
        edge[joint] = (PART, other)
        assert graph.edges[edge[joint]]["name"] == joint

    dfm = {j: graph.edges[edge[j]]["fm"][PART] for j in JOINTS}
    trafo = {j: graph.edges[edge[j]]["trafo"] for j in JOINTS}

    print(f"Part {PART}")
    for j, other in JOINTS.items():
        print(f"\n{j} (with {other})")
        print_matrix("DFM of the part (from the JSON, transposed)", dfm[j],
                     ["T+", "T-", "R+", "R-"], ["x", "y", "z"])
        names = [n for n, _ in free_directions(dfm[j])]
        print(f"  free translations in {j} coordinates: {', '.join(names)}")

    fig = plt.figure(figsize=(18, 7.5))

    # Panel 1: world coordinates with the real joint axes u, v, w
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    colors = {"joint12": "tab:blue", "joint13": "tab:orange"}
    print("\nIn world coordinates (real joint axes u, v, w from the JSON):")
    world_dirs = {}
    for j in JOINTS:
        uvw = graph.edges[edge[j]]["coord_sys"][1:].astype(float).T
        world = [(n, uvw @ v) for n, v in free_directions(dfm[j])]
        world_dirs[j] = world
        draw_arrows(ax, world, colors[j], f"free at {j}")
        for n, v in world:
            print(f"  {j} {n:>3} -> ({v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f})")
    angle, n12, n13 = min(
        (np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))), na, nb)
        for na, a in world_dirs["joint12"]
        for nb, b in world_dirs["joint13"]
    )
    print(f"  closest pair: joint12 {n12} and joint13 {n13}, {angle:.0f} degrees apart")
    style_axes(
        ax,
        "1. Free directions in world coordinates (real joint frames)\n"
        f"closest: joint12 {n12} and joint13 {n13}, {angle:.0f}\N{DEGREE SIGN} apart",
    )

    # Panels 2 and 3: the notes' check, each joint as reference once
    verdicts = {}
    for panel, (ref, other) in enumerate((("joint12", "joint13"),
                                          ("joint13", "joint12")), start=2):
        transf_mat = relative_transf_mat(trafo[other], trafo[ref])
        needed = transform_dfm_notes(dfm[other], transf_mat)
        collision = notes_collision_check(dfm[ref], needed)
        verdicts[ref] = collision

        print(f"\nReference {ref}: convert {other} to {ref} coordinates")
        converted = [(n, transf_mat[:3, :3] @ v) for n, v in free_directions(dfm[other])]
        for n, v in converted:
            print(f"  {other} {n:>3} -> ({v[0]:+.3f}, {v[1]:+.3f}, {v[2]:+.3f})")
        print_matrix("directions needed in reference coordinates (after sign swap)",
                     needed, ["x", "y", "z"], ["+", "-"])
        pos_ref, neg_ref = counts(dfm[ref])
        pos_need, neg_need = needed[:, 0].sum(), needed[:, 1].sum()
        print(f"  available at {ref}: {pos_ref} in +, {neg_ref} in -")
        print(f"  needed by {other}:   {pos_need} in +, {neg_need} in -")
        print(f"  {pos_ref} >= {pos_need} and {neg_ref} >= {neg_need}"
              f" -> {'collision' if collision else 'possible'}")

        ax = fig.add_subplot(1, 3, panel, projection="3d")
        draw_arrows(ax, free_directions(dfm[ref]), colors[ref], f"free at {ref}")
        draw_arrows(ax, converted, colors[other], f"{other}, converted", style="--")
        verdict = "COLLISION" if collision else "possible"
        style_axes(
            ax,
            f"{panel}. Notes' check, reference {ref}\n"
            f"+: {pos_ref} available >= {pos_need} needed?   "
            f"-: {neg_ref} >= {neg_need}?   -> {verdict}",
            axis_labels=(f"x ({ref})", f"y ({ref})", f"z ({ref})"),
        )

    fig.suptitle(
        f"Part {PART}: added last through joint12 or joint13, it is checked "
        f"against the other joint",
        fontsize=12,
    )
    fig.subplots_adjust(left=0.02, right=0.97, top=0.80, bottom=0.05, wspace=0.12)
    fig.savefig(FIGURE, dpi=130)
    print(f"\nFigure saved to {FIGURE}")
    if all(verdicts.values()):
        print(f"{PART} is rejected with either joint as reference, so it cannot be"
              " added once both neighbours are in place.")


if __name__ == "__main__":
    main()
