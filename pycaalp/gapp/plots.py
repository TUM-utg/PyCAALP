"""Plot functions"""

import os

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import patheffects

TUM_BLUE = (0, 101 / 255, 189 / 255)
GRAY = (153 / 255, 153 / 255, 153 / 255)


def sort_name_ind(val: list[str]):
    sort_elem_list = [None] * len(val)
    for i in range(1, len(val) + 1):
        for j, v in enumerate(val):
            if int(v.replace("J", "")) == i:
                sort_elem_list[i - 1] = j
    return sort_elem_list


def sort_from_index_list(org_val: list[any], sort_elem_list: list[int]):
    sort_val = [None] * len(org_val)
    for i, ind in enumerate(sort_elem_list):
        sort_val[i] = org_val[ind]
    return sort_val


def plot_edge_attributes_w_table(
    graph: nx.Graph,
    pos: dict = None,
    plot_dir: str = None,
    part_name: str = None,
    save_format: str = "svg",
):
    """Plot edge attributes of an assembly in a table.

    Args:
        graph : graph to be plotted.
        pos : position of graph's nodes and edges.
        plot_dir : Plot file directory.
        part_name : Assembly part name.
        save_format : Save format ('png', 'svg'...).
    """
    if not pos:
        pos = nx.spring_layout(graph)

    plot_title = "joint attributes"
    if part_name:
        plot_title = f"{part_name} " + plot_title
    plt.title(plot_title, fontsize=16)
    # Basic plot
    nx.draw(
        graph,
        pos,
        node_color="black",
        edge_color=TUM_BLUE,
        font_size=7,
        width=1.5,
        node_size=50,
    )

    # Draw edge labels (weights)
    edge_short_names = {}
    edge_original_names = nx.get_edge_attributes(graph, "name")
    for joint, original_eges_names in edge_original_names.items():
        edge_short_names[joint] = f"J{original_eges_names.replace('joint', '')}"
    # For table representation case
    sort_edge_names_indices = sort_name_ind(list(edge_short_names.values()))

    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_short_names,
        font_size=8,
        font_color="black",
        font_weight="bold",
    )
    edge_short_names = sort_from_index_list(
        list(edge_short_names.values()), sort_edge_names_indices
    )
    time_labels = list(nx.get_edge_attributes(graph, "absolute_time").values())
    tol_labels = list(nx.get_edge_attributes(graph, "absolute_tolerance").values())
    tech_labels = list(nx.get_edge_attributes(graph, "technology").values())

    time_labels = sort_from_index_list(time_labels, sort_edge_names_indices)
    tol_labels = sort_from_index_list(tol_labels, sort_edge_names_indices)
    tech_labels = sort_from_index_list(tech_labels, sort_edge_names_indices)

    edge_table_data = [time_labels] + [tol_labels] + [tech_labels]
    row_labels = ["w_len", "tol", "tech"]
    table = plt.table(
        edge_table_data,
        colLabels=edge_short_names,
        colColours=[TUM_BLUE] * len(edge_short_names),
        rowLabels=row_labels,
        rowColours=[GRAY] * len(row_labels),
    )
    # https://matplotlib.org/stable/api/table_api.html#matplotlib.table.Cell.set_text_props
    for i in range(len(edge_short_names)):
        table[0, i].set_text_props(
            color="w", weight="bold", size="x-large", style="italic"
        )
    for i in range(len(row_labels)):
        table[i + 1, -1].set_text_props(
            color="w", weight="bold", size="x-large", style="italic"
        )

    plot_fname = f"{part_name.replace(' ', '')}_edge_attributes.{save_format}"
    if plot_dir:
        if not os.path.exists(plot_dir):
            os.makedirs(plot_dir)
        plot_fname = os.path.join(plot_dir, plot_fname)

    plt.savefig(plot_fname, format=save_format, bbox_inches="tight", dpi=200)
    plt.close()


def plot_node_attributes_w_table(
    graph: nx.Graph,
    pos: dict = None,
    plot_dir: str = None,
    part_name: str = None,
    save_format: str = "svg",
):
    """Plot node attributes of an assembly in a table.

    Args:
        graph : graph to be plotted.
        pos : position of graph's nodes and edges.
        plot_dir : Plot file directory.
        part_name : Assembly part name.
        save_format : Save format ('png', 'svg'...).
    """
    if not pos:
        pos = nx.spring_layout(graph)

    plot_title = "part attributes"
    if part_name:
        plot_title = f"{part_name} " + plot_title
    plt.title(plot_title, fontsize=16)
    # Basic plot
    nx.draw(
        graph,
        pos,
        node_color=[TUM_BLUE],
        edge_color="black",
        font_size=4,
        node_size=380,
    )

    # Draw node labels (weights)
    node_short_names = {}
    for i, part in enumerate(list(graph.nodes())):
        node_short_names[part] = f"P{i+1}"
    nx.draw_networkx_labels(
        graph, pos, node_short_names, font_size=7, font_weight="bold", font_color="w"
    )
    mass_label = list(nx.get_node_attributes(graph, "weight").values())
    handling_label = list(nx.get_node_attributes(graph, "absolute_handling").values())

    # Parts-Nodes table
    part_row = list(node_short_names.values())
    node_table_data = [mass_label] + [handling_label]
    row_labels = ["mass", "hand"]
    table = plt.table(
        node_table_data,
        colLabels=part_row,
        colColours=[TUM_BLUE] * len(part_row),
        rowLabels=row_labels,
        rowColours=[GRAY] * len(row_labels),
    )

    for i in range(len(part_row)):
        table[0, i].set_text_props(
            color="w", weight="bold", size="x-large", style="italic"
        )
    for i in range(len(row_labels)):
        table[i + 1, -1].set_text_props(
            color="w", weight="bold", size="x-large", style="italic"
        )

    plot_fname = f"{part_name.replace(' ', '')}_node_attributes.{save_format}"
    if plot_dir:
        if not os.path.exists(plot_dir):
            os.makedirs(plot_dir)
        plot_fname = os.path.join(plot_dir, plot_fname)

    plt.savefig(plot_fname, format=save_format, bbox_inches="tight", dpi=200)
    plt.close()


def save_plot_assembly_graphs_w_table(graph: nx.Graph, plot_dir=None, part_name=None):
    """Create 2 plots with node and edge attributes for a given graph.

    Args:
        graph : The graph to be plotted.
        plot_dir : Plot file directory.
        part_name : Assembly part name.
    """

    # pos = nx.spring_layout(graph)  # Layout for positioning nodes
    pos = nx.kamada_kawai_layout(graph)  # Layout for positioning nodes
    plot_edge_attributes_w_table(graph, pos, plot_dir=plot_dir, part_name=part_name)
    plot_node_attributes_w_table(graph, pos, plot_dir=plot_dir, part_name=part_name)


# Station colors: a fixed categorical order, so that station k always has the
# same color. The first three are colorblind-safe as a set; from station 4 on,
# the line style tells the stations apart as well.
STATION_COLORS = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
STATION_STYLES = [
    "solid",
    "solid",
    "solid",
    (0, (6, 2)),
    (0, (2, 2)),
    (0, (6, 2, 2, 2)),
]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
NOT_YET = "#d9d9d9"


def _station_style(station):
    return {
        "color": STATION_COLORS[station],
        "linestyle": STATION_STYLES[min(station, len(STATION_STYLES) - 1)],
    }


def _plan_steps(graph, best_path):
    """One dict per joint in assembly order: step, station, parts, time, name."""
    if len(best_path) > len(STATION_COLORS):
        raise ValueError(
            f"Plots show at most {len(STATION_COLORS)} stations, got {len(best_path)}"
        )
    steps = []
    for station, operations in enumerate(best_path):
        for part_a, part_b in operations:
            steps.append(
                {
                    "step": len(steps) + 1,
                    "station": station,
                    "parts": (part_a, part_b),
                    "name": graph.edges[part_a, part_b]["name"],
                    "time": graph.edges[part_a, part_b]["absolute_time"],
                }
            )
    return steps


def _layout(graph):
    """A fixed layout, so that the figure is the same on every run."""
    try:
        pos = nx.kamada_kawai_layout(graph)
    except ImportError:  # kamada_kawai_layout needs scipy, which is optional
        pos = nx.spring_layout(graph, seed=1)
    return {part: np.asarray(xy) for part, xy in pos.items()}


def _layout_aspect(pos):
    xy = np.array(list(pos.values()))
    width, height = np.ptp(xy, axis=0) + 1e-9
    return float(np.clip(width / height, 0.5, 2.0))


def _draw_joint(
    ax, pos, parts, style, lw=3, label=None, label_ec=None, fontsize=9, outline=False
):
    (xa, ya), (xb, yb) = pos[parts[0]], pos[parts[1]]
    effects = (
        [patheffects.Stroke(linewidth=lw + 3, foreground=TEXT), patheffects.Normal()]
        if outline
        else None
    )
    ax.plot(
        [xa, xb],
        [ya, yb],
        lw=lw,
        solid_capstyle="round",
        zorder=1.5 if outline else 1,
        path_effects=effects,
        **style,
    )
    if label is not None:
        ax.annotate(
            label,
            ((xa + xb) / 2, (ya + yb) / 2),
            ha="center",
            va="center",
            fontsize=fontsize,
            color=TEXT,
            zorder=3,
            bbox={
                "boxstyle": "circle,pad=0.3",
                "fc": "white",
                "ec": label_ec,
                "lw": 1.5,
            },
        )


def _free_direction(pos, part, neighbors):
    """Unit vector into the widest angular gap between the part's joints."""
    angles = sorted(np.arctan2(*(pos[n] - pos[part])[::-1]) for n in neighbors)
    if not angles:
        return np.array([0.0, 1.0])
    gaps = np.diff(angles + [angles[0] + 2 * np.pi])
    widest = int(np.argmax(gaps))
    angle = angles[widest] + gaps[widest] / 2
    return np.array([np.cos(angle), np.sin(angle)])


def _draw_parts(ax, graph, pos, placed=None, names=True, size=60):
    """Parts as circles: filled if placed (or always, if placed is None)."""
    for part, (x, y) in pos.items():
        filled = placed is None or part in placed
        ax.scatter(
            [x],
            [y],
            s=size,
            zorder=2,
            linewidths=1.2,
            c="white" if placed is None or not filled else TEXT,
            edgecolors=TEXT if filled else NOT_YET,
        )
    if not names:
        return
    # Part names on the side away from the part's joints, with a white outline
    halo = [patheffects.withStroke(linewidth=3, foreground="white")]
    for part, (x, y) in pos.items():
        away = _free_direction(pos, part, graph[part])
        ax.annotate(
            part,
            (x, y),
            xytext=tuple(10 * away),
            textcoords="offset points",
            ha="left" if away[0] > 0.3 else "right" if away[0] < -0.3 else "center",
            va="bottom" if away[1] > 0.3 else "top" if away[1] < -0.3 else "center",
            fontsize=8,
            color=TEXT_SECONDARY,
            zorder=4,
            path_effects=halo,
        )


def _station_handles(steps, num_stations):
    handles = []
    for station in range(num_stations):
        joints = [s for s in steps if s["station"] == station]
        handles.append(
            plt.Line2D(
                [],
                [],
                lw=3,
                **_station_style(station),
                label=f"Station {station + 1}: {len(joints)} joints, "
                f"time {sum(s['time'] for s in joints):g}",
            )
        )
    return handles


def _finish(ax):
    ax.set_aspect("equal")
    ax.margins(0.1)
    ax.axis("off")


def plot_plan(assembly_digraph, best_path, file=None, title=None):
    """Draw the assembly graph with every joint colored by its station.

    Parts are the nodes and joints the edges. Each joint is labeled with its
    step in the assembly sequence, so the figure shows both where on the
    product each station works and in which order.

    Args:
        assembly_digraph: The digraph that was optimized.
        best_path: Operations (part tuples) per station, as returned by
            `optimize` or `optimize_reduced`.
        file: If given, save the figure there (e.g. "plan.png").
        title: Figure title. Defaults to the number of stations.

    Returns:
        The matplotlib figure.
    """
    graph = assembly_digraph.graph
    steps = _plan_steps(graph, best_path)
    pos = _layout(graph)
    aspect = _layout_aspect(pos)

    fig, ax = plt.subplots(figsize=(4 + 5 * aspect, 7.5), layout="constrained")
    planned = {frozenset(s["parts"]) for s in steps}
    for part_a, part_b in graph.edges:  # joints that are not in the plan
        if frozenset((part_a, part_b)) not in planned:
            _draw_joint(ax, pos, (part_a, part_b), {"color": NOT_YET}, lw=1.5)
    for s in steps:
        _draw_joint(
            ax,
            pos,
            s["parts"],
            _station_style(s["station"]),
            label=str(s["step"]),
            label_ec=STATION_COLORS[s["station"]],
        )
    _draw_parts(ax, graph, pos)

    fig.legend(
        handles=_station_handles(steps, len(best_path)),
        loc="outside lower center",
        ncol=1,
        frameon=False,
        labelcolor=TEXT,
        fontsize=9,
    )
    ax.set_title(
        title
        or f"Assembly plan on {len(best_path)} stations " "(numbers: assembly step)",
        color=TEXT,
        fontsize=11,
    )
    _finish(ax)
    if file:
        fig.savefig(file, dpi=150)
    return fig


def _draw_state(ax, graph, pos, steps, upto, names, fontsize):
    """The assembly after step `upto`: joints done, the current one, the rest."""
    done = steps[:upto]
    placed = {part for s in done for part in s["parts"]}
    planned = {frozenset(s["parts"]) for s in done}
    for part_a, part_b in graph.edges:
        if frozenset((part_a, part_b)) not in planned:
            _draw_joint(ax, pos, (part_a, part_b), {"color": NOT_YET}, lw=1.2)
    for s in done[:-1]:
        _draw_joint(ax, pos, s["parts"], _station_style(s["station"]), lw=2.5)
    if done:
        current = done[-1]
        _draw_joint(
            ax,
            pos,
            current["parts"],
            _station_style(current["station"]),
            lw=4.5,
            outline=True,
        )
    _draw_parts(
        ax, graph, pos, placed=placed, names=names, size=30 if not names else 60
    )
    _finish(ax)


def plot_sequence(assembly_digraph, best_path, file=None, ncols=5, names=False):
    """Draw the assembly step by step: one small panel per joint.

    Each panel shows the assembly after that step. Placed parts are filled,
    joints that are done are colored by their station, the new joint is drawn
    thick with its step number, and the joints still to come are light gray.
    If `file` ends with ".gif", an animation with one frame per step is saved
    instead of the panels.

    Args:
        assembly_digraph: The digraph that was optimized.
        best_path: Operations (part tuples) per station, as returned by
            `optimize` or `optimize_reduced`.
        file: If given, save the figure there ("sequence.png") or an
            animation ("sequence.gif").
        ncols: Panels per row.
        names: Show the part names in every panel (they are always shown in
            the animation).

    Returns:
        The matplotlib figure (of the last frame, for an animation).
    """
    graph = assembly_digraph.graph
    steps = _plan_steps(graph, best_path)
    pos = _layout(graph)
    aspect = _layout_aspect(pos)
    handles = _station_handles(steps, len(best_path))

    def panel_title(s):
        return f"{s['step']}. {s['name']}, station {s['station'] + 1}"

    if file is not None and str(file).lower().endswith(".gif"):
        from matplotlib.animation import FuncAnimation, PillowWriter

        fig, ax = plt.subplots(figsize=(4 + 5 * aspect, 8))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.14)
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=1,
            frameon=False,
            labelcolor=TEXT,
            fontsize=9,
        )

        def frame(i):
            ax.clear()
            _draw_state(ax, graph, pos, steps, i + 1, names=True, fontsize=9)
            ax.set_title(f"Step {panel_title(steps[i])}", color=TEXT, fontsize=11)

        animation = FuncAnimation(fig, frame, frames=len(steps))
        animation.save(file, writer=PillowWriter(fps=1), dpi=100)
        return fig

    nrows = -(-len(steps) // ncols)
    panel = 2.6
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(max(10, ncols * panel * min(aspect, 1.2)), nrows * panel + 0.8),
        layout="constrained",
        squeeze=False,
    )
    for i, ax in enumerate(axes.flat):
        if i >= len(steps):
            ax.axis("off")
            continue
        _draw_state(ax, graph, pos, steps, i + 1, names=names, fontsize=7)
        ax.set_title(panel_title(steps[i]), color=TEXT, fontsize=9)
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=min(len(best_path), 3),
        frameon=False,
        labelcolor=TEXT,
        fontsize=9,
    )
    fig.suptitle(
        "Assembly sequence step by step (filled: parts in place, "
        "outlined: the new joint)",
        color=TEXT,
        fontsize=11,
    )
    if file:
        fig.savefig(file, dpi=150)
    return fig
