"""3D views of an assembly plan, drawn from the CAD (STL) files of the parts.

`plot_cad_sequence` shows the parts in their assembled CAD positions, step by
step: a part appears when its first joint is made, moving in along a direction
that the collision check allows. Each part has the color of the station where
it was added. It needs PyVista and trimesh (``pip install "pycaalp[stl]"``) and
a DFM file with free directions (``collision_method="directions"``); without
free directions the parts appear in place without moving.
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from pycaalp.freedom_matrices_stl_based.stl_files import stl_path
from pycaalp.gapp.plots import STATION_COLORS, TEXT, TEXT_SECONDARY, _plan_steps

DEFAULT_STL_SOURCE = (
    Path(__file__).resolve().parents[1] / "freedom_matrices_stl_based" / "35up_data.zip"
)
NOT_YET = "#d9d9d9"
MAX_FACES = 20000  # faces per part after decimation; enough for a figure


def load_part_meshes(parts, stl_source=None, max_faces=MAX_FACES) -> dict:
    """Read the STL file of every part, reduced to at most `max_faces` faces.

    Args:
        parts: Part names; the files are "<part>.stl".
        stl_source: A folder with the STL files ("<part>.stl", or as named
            in the folder's "stl_files.json") or a zip file that contains
            them in any folder. Default: the Assembly 2 zip in the package.
        max_faces: Larger meshes are decimated to about this number of faces.

    Returns:
        dict: part name -> pyvista.PolyData, in the CAD coordinates.
    """
    import pyvista as pv
    import trimesh

    source = Path(stl_source) if stl_source is not None else DEFAULT_STL_SOURCE
    if source.is_dir():
        def read(part):
            return stl_path(source, part).read_bytes()
    else:
        archive = zipfile.ZipFile(source)
        names = {Path(name).name: name for name in archive.namelist()}

        def read(part):
            if f"{part}.stl" not in names:
                raise FileNotFoundError(f"{part}.stl is not in {source}")
            return archive.read(names[f"{part}.stl"])

    meshes = {}
    for part in parts:
        mesh = pv.wrap(trimesh.load(io.BytesIO(read(part)), file_type="stl", force="mesh"))
        if mesh.n_cells > max_faces:
            mesh = mesh.decimate(1 - max_faces / mesh.n_cells)
        meshes[part] = mesh
    return meshes


def _deepest_free_direction(free, directions):
    """The free direction farthest from every blocked one (the middle of the cone)."""
    free_idx = np.flatnonzero(free)
    blocked = directions[~free]
    if len(blocked) == 0:
        return directions[free_idx[0]]
    # cos of the angle to the nearest blocked direction; smallest = farthest away
    nearest = (directions[free_idx] @ blocked.T).max(axis=1)
    return directions[free_idx[int(np.argmin(nearest))]]


def cad_steps(graph, best_path, directions=None) -> list:
    """The steps of `plot_sequence`, with the part that is added in each step.

    The part added is chosen as in the digraph's collision check: the first
    part of the joint, unless it is already placed. Its direction is the
    middle of the directions that are free at the joint and at every joint to
    a part that is already placed (see `directions_complete_collision_check`).

    Args:
        graph: The assembly graph (`assembly_digraph.graph`).
        best_path: Operations per station, as returned by `optimize`.
        directions: (n, 3) array of the DFM file's "directions", or None.

    Returns:
        list of dicts: the keys of `_plan_steps` and "base" (a part placed
        without a joint before, only in the first step of a subassembly),
        "new_part" (None if both parts are placed already) and "direction"
        (unit vector along which the new part is taken out, so it moves in
        along -direction; None if unknown).
    """
    steps = _plan_steps(graph, best_path)
    placed = set()
    for step in steps:
        part_a, part_b = step["parts"]
        step["base"] = step["new_part"] = step["direction"] = None
        if part_a in placed and part_b in placed:
            continue
        new_part = part_b if part_a in placed else part_a
        other = part_a if new_part == part_b else part_b
        if other not in placed:
            step["base"] = other
        step["new_part"] = new_part
        edge = graph.edges[step["parts"]]
        if directions is not None and "free_dirs" in edge:
            free = edge["free_dirs"][new_part].copy()
            for _, neighbor in graph.edges(new_part):
                if neighbor in placed and neighbor != other:
                    free &= graph.edges[new_part, neighbor]["free_dirs"][new_part]
            if free.any():
                step["direction"] = _deepest_free_direction(free, directions)
        placed.update(step["parts"])
    return steps


def _station_of_parts(steps):
    station = {}
    for step in steps:
        for part in (step["base"], step["new_part"]):
            if part is not None:
                station.setdefault(part, step["station"])
    return station


def _lighten(color, amount=0.55):
    """Blend a hex color towards white."""
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], float)
    rgb = rgb + (255 - rgb) * amount
    return "#" + "".join(f"{int(round(c)):02x}" for c in rgb)


def _read_directions(assembly_digraph):
    dfm_file = getattr(assembly_digraph, "dfm_file", None)
    if not dfm_file:
        return None
    with open(dfm_file) as f:
        data = json.load(f)
    return np.asarray(data["directions"], float) if "directions" in data else None


class _Scene:
    """Everything the CAD figures need: steps, meshes, colors and sizes."""

    def __init__(self, assembly_digraph, best_path, stl_source, max_faces, up, view):
        import pyvista as pv

        graph = assembly_digraph.graph
        self.steps = cad_steps(graph, best_path, _read_directions(assembly_digraph))
        self.station_of = _station_of_parts(self.steps)
        self.meshes = load_part_meshes(list(graph.nodes), stl_source, max_faces)
        self.bounds = np.array(pv.MultiBlock(list(self.meshes.values())).bounds).reshape(3, 2)
        self.size = float(np.linalg.norm(self.bounds[:, 1] - self.bounds[:, 0]))
        self.shift = 0.35 * self.size  # how far away a new part starts
        self.joint_origin = {
            s["step"]: np.asarray(graph.edges[s["parts"]]["coord_sys"][0], float)
            if "coord_sys" in graph.edges[s["parts"]] else None
            for s in self.steps
        }
        self.legend = [[f"Station {k + 1}", STATION_COLORS[k]]
                       for k in range(len(best_path))]
        self.up = up
        self.view = view
        # The animation's camera looks at the product plus a margin. A new
        # part starts its move at most `shift` away, and no further than the
        # margin allows (but at least a third of `shift`, so it still moves).
        margin = 0.12 * self.size
        frame_box = self.bounds + np.array([-margin, margin])
        self.move = {}
        boxes = [frame_box]
        for step in self.steps:
            if step["new_part"] is None or step["direction"] is None:
                continue
            box = np.array(self.meshes[step["new_part"]].bounds).reshape(3, 2)
            d = step["direction"]
            room = self.shift
            for axis in range(3):
                if d[axis] > 1e-9:
                    room = min(room, (frame_box[axis, 1] - box[axis, 1]) / d[axis])
                elif d[axis] < -1e-9:
                    room = min(room, (frame_box[axis, 0] - box[axis, 0]) / d[axis])
            self.move[step["step"]] = max(room, self.shift / 3) * d
            boxes.append(box + self.move[step["step"]][:, None])
        boxes = np.array(boxes)
        self.motion_bounds = np.column_stack([boxes[:, :, 0].min(0), boxes[:, :, 1].max(0)])

    def color(self, part, light=False):
        color = STATION_COLORS[self.station_of[part]]
        return _lighten(color) if light else color

    def camera(self, plotter, size, bounds=None, margin=0.92):
        """Look at `bounds` (default: the product) so that the box fills an
        image of `size` pixels, with a small margin."""
        bounds = self.bounds if bounds is None else bounds
        plotter.window_size = size
        if self.view is None:
            plotter.camera_position = "iso"
            plotter.set_viewup(self.up)
        else:
            plotter.view_vector(self.view, viewup=self.up)
        plotter.reset_camera(bounds=bounds.flatten())
        # reset_camera fits the bounding sphere, which leaves much of the
        # image empty for a long product: fit the projected box instead.
        camera = plotter.camera
        forward = np.subtract(camera.focal_point, camera.position)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, camera.up)
        right /= np.linalg.norm(right)
        upward = np.cross(right, forward)
        corners = np.array(np.meshgrid(*bounds)).reshape(3, -1).T
        width, height = np.ptp(corners @ right), np.ptp(corners @ upward)
        seen = np.linalg.norm(bounds[:, 1] - bounds[:, 0]) / np.cos(
            np.radians(camera.view_angle) / 2)  # image height after reset
        aspect = size[0] / size[1]
        camera.zoom(margin * min(seen / max(height, 1e-9),
                                 seen * aspect / max(width, 1e-9)))

    def add_state(self, plotter, upto, ghosts=True, moving_offset=None):
        """The product after step `upto` (1-based), the new part in full color."""
        import pyvista as pv

        done = self.steps[:upto]
        current = done[-1]
        placed = {p for s in done for p in (s["base"], s["new_part"]) if p is not None}
        for part, mesh in self.meshes.items():
            if part in placed:
                is_new = part == current["new_part"]
                if is_new and moving_offset is not None:
                    mesh = mesh.translate(moving_offset, inplace=False)
                plotter.add_mesh(mesh, color=self.color(part, light=not is_new),
                                 smooth_shading=True)
            elif ghosts:
                plotter.add_mesh(mesh, color=NOT_YET, opacity=0.12)
        origin = self.joint_origin[current["step"]]
        if origin is not None:
            plotter.add_mesh(pv.Sphere(radius=self.dot_radius(current), center=origin),
                             color=TEXT)

    def dot_radius(self, step):
        """Radius of the joint marker: small next to the whole product, and
        never larger than a fifth of the smaller part of the joint, so it does
        not hide a small part such as a flange."""
        smallest = min(float(np.linalg.norm(np.ptp(
            np.array(self.meshes[part].bounds).reshape(3, 2), axis=1)))
            for part in step["parts"])
        return min(0.012 * self.size, 0.2 * smallest)

    def add_close_up(self, plotter, step, size, part=None):
        """Only the part added in `step` (or `part`), zoomed in.

        A step that adds no part shows the two parts of its joint instead.
        """
        import pyvista as pv

        parts = [part or step["new_part"]] if (part or step["new_part"]) else step["parts"]
        shown = []
        for name in parts:
            mesh = self.meshes[name]
            plotter.add_mesh(mesh, color=self.color(name, light=len(parts) > 1),
                             smooth_shading=True)
            shown.append(mesh)
        part_size = float(np.linalg.norm(np.ptp(
            np.array(pv.MultiBlock(shown).bounds).reshape(3, 2), axis=1)))
        origin = self.joint_origin[step["step"]]
        if origin is not None:
            plotter.add_mesh(pv.Sphere(radius=0.025 * part_size, center=origin),
                             color=TEXT)
        self.camera(plotter, size, np.array(pv.MultiBlock(shown).bounds).reshape(3, 2),
                    margin=0.85)


# Layout of the figures, in pixels. The 3D views are rendered without text;
# titles, captions and the legend are drawn around them with Pillow.
PAD = 28
GAP = 20
LINE = "#e6e6e6"


def _font(size, bold=False):
    """DejaVu Sans (ships with matplotlib) at `size` pixels."""
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont(font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def _render(plotter, size):
    from PIL import Image

    return Image.fromarray(plotter.screenshot(return_img=True, window_size=size))


def _chip(draw, x, y, color, size=14):
    draw.rounded_rectangle([x, y, x + size, y + size], radius=3, fill=color)


def _draw_legend(draw, x, y, num_stations, size=15):
    font = _font(size)
    for k in range(num_stations):
        _chip(draw, x, y + 2, STATION_COLORS[k], size)
        label = f"Station {k + 1}"
        draw.text((x + size + 8, y), label, font=font, fill=TEXT_SECONDARY)
        x += size + 8 + draw.textlength(label, font=font) + 22
    return x


def _grid(tiles, title, num_stations, ncols, tile=(280, 240)):
    """Tiles (image, bold caption, caption, station) in a grid with a header."""
    from PIL import Image, ImageDraw

    caption_h = 50
    nrows = -(-len(tiles) // ncols)
    width = 2 * PAD + ncols * tile[0] + (ncols - 1) * GAP
    header = 52
    height = PAD + header + nrows * (caption_h + tile[1]) + (nrows - 1) * GAP + PAD
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((PAD, PAD), title, font=_font(22, bold=True), fill=TEXT)
    legend_w = _draw_legend(ImageDraw.Draw(Image.new("RGB", (1, 1))), 0, 0, num_stations)
    _draw_legend(draw, width - PAD - legend_w + 22, PAD + 5, num_stations)
    draw.line([PAD, PAD + header - 14, width - PAD, PAD + header - 14], fill=LINE, width=1)
    bold, regular = _font(16, bold=True), _font(14)
    for i, (image, line1, line2, station) in enumerate(tiles):
        x = PAD + (i % ncols) * (tile[0] + GAP)
        y = PAD + header + (i // ncols) * (caption_h + tile[1] + GAP)
        _chip(draw, x, y + 3, STATION_COLORS[station], 13)
        draw.text((x + 21, y), line1, font=bold, fill=TEXT)
        draw.text((x + 21, y + 22), line2, font=regular, fill=TEXT_SECONDARY)
        canvas.paste(image, (x, y + caption_h))
    return canvas


def plot_cad_sequence(
    assembly_digraph,
    best_path,
    file=None,
    stl_source=None,
    ncols=5,
    ghosts=True,
    frames=8,
    max_faces=MAX_FACES,
    up=(0.0, 0.0, -1.0),
    view=None,
    close_up=True,
    size=(1360, 820),
):
    """Draw the assembly plan step by step on the CAD model of the product.

    Each panel shows the product after one joint: the parts in place have the
    color of the station where they were added (lighter for the earlier
    steps), the new part is in full color, and the new joint is a black
    sphere. Parts still to come are light gray and see-through (`ghosts`).
    If `file` ends with ".gif", an animation is saved instead, in which every
    new part slides in; with `close_up`, the part that is placed is shown on
    its own on the right.

    Args:
        assembly_digraph: The digraph that was optimized; its DFM file gives
            the free directions.
        best_path: Operations (part tuples) per station, as returned by
            `optimize` or `optimize_reduced`.
        file: Where to save the figure ("cad_sequence.png") or the animation
            ("cad_sequence.gif"). None only returns the image.
        stl_source: Folder or zip file with "<part>.stl" for every part.
            Default: the Assembly 2 STL files in the package.
        ncols: Panels per row (figure only).
        ghosts: Show the parts still to come in light gray.
        frames: Frames of the motion of each new part in the animation.
        max_faces: Faces per part after decimation; more is slower.
        up: Direction shown upwards (CAD coordinates).
        view: Direction from the product towards the viewer (CAD
            coordinates); None for an isometric view.
        close_up: In the animation, show the part that is placed on the right.
        size: Width and height of the animation in pixels.

    Returns:
        PIL.Image.Image: the figure, or the last frame of the animation.
    """
    import pyvista as pv

    scene = _Scene(assembly_digraph, best_path, stl_source, max_faces, up, view)
    steps = scene.steps
    plotter = pv.Plotter(off_screen=True)

    if file is None or not str(file).lower().endswith(".gif"):
        tiles = []
        for i, step in enumerate(steps):
            plotter.clear_actors()
            scene.add_state(plotter, i + 1, ghosts)
            scene.camera(plotter, (280, 240))
            added = step["new_part"] or "parts already placed"
            tiles.append((_render(plotter, (280, 240)),
                          f"{step['step']}. {step['name']}",
                          f"station {step['station'] + 1}, {added}", step["station"]))
        plotter.close()
        figure = _grid(tiles, "Assembly sequence", len(best_path), ncols)
        if file is not None:
            figure.save(file)
        return figure

    from PIL import Image, ImageDraw

    width, height = size
    header = 96
    view_h = height - header - PAD - 44  # room for the legend below
    main_w = round(0.65 * width) if close_up else width - 2 * PAD
    side_x = PAD + main_w + 2 * GAP
    side_w = width - side_x - PAD
    title_font, sub_font = _font(26, bold=True), _font(18)
    side_label, side_name = _font(15), _font(21, bold=True)

    def frame_base(step, side_image):
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        title = f"Step {step['step']} of {len(steps)}"
        draw.text((PAD, PAD), title, font=title_font, fill=TEXT)
        x = PAD + draw.textlength(title, font=title_font) + 22
        _chip(draw, x, PAD + 8, STATION_COLORS[step["station"]], 18)
        draw.text((x + 28, PAD), f"Station {step['station'] + 1}", font=title_font,
                  fill=TEXT)
        if step["new_part"] is None:
            line = f"{step['name']} joins two parts that are already in place"
        else:
            line = f"{step['name']} adds part {step['new_part']}"
        draw.text((PAD, PAD + 38), line, font=sub_font, fill=TEXT_SECONDARY)
        _draw_legend(draw, PAD, height - PAD - 18, len(best_path))
        if close_up:
            draw.line([side_x - GAP, header, side_x - GAP, height - PAD], fill=LINE, width=2)
            label = "Part placed" if step["new_part"] else "Joint between placed parts"
            name = step["new_part"] or step["name"]
            draw.text((side_x, header), label, font=side_label, fill=TEXT_SECONDARY)
            draw.text((side_x, header + 22), name, font=side_name, fill=TEXT)
            canvas.paste(side_image, (side_x, header + 60))
        return canvas

    images, durations = [], []  # durations in ms
    for i, step in enumerate(steps):
        side_image = None
        if close_up:
            plotter.clear_actors()
            scene.add_close_up(plotter, step, (side_w, view_h - 60))
            side_image = _render(plotter, (side_w, view_h - 60))
        base = frame_base(step, side_image)
        moves = step["direction"] is not None
        for k in range(frames + 1 if moves else 1):
            remaining = (1 - k / frames) ** 2 if moves else 0.0  # slows down
            plotter.clear_actors()
            scene.add_state(plotter, i + 1, ghosts,
                            remaining * scene.move[step["step"]] if moves else None)
            scene.camera(plotter, (main_w, view_h), scene.motion_bounds)
            frame = base.copy()
            frame.paste(_render(plotter, (main_w, view_h)), (PAD, header))
            images.append(frame)
            durations.append(80)
        durations[-1] = 1400  # hold the finished step
    plotter.close()
    # 128 colors per frame: a third of the file size, no visible banding
    frames_q = [image.quantize(colors=128, method=Image.Quantize.FASTOCTREE)
                for image in images]
    frames_q[0].save(file, save_all=True, append_images=frames_q[1:],
                     duration=durations, loop=0, optimize=True)
    return images[-1]


def plot_cad_parts(
    assembly_digraph,
    best_path,
    file=None,
    stl_source=None,
    ncols=6,
    max_faces=MAX_FACES,
    up=(0.0, 0.0, -1.0),
    view=None,
):
    """Draw only the parts, one panel each, in the order they are added.

    Each panel shows one part on its own, in the color of its station and
    zoomed to its size, with the black sphere of the joint that is made with
    it. The view direction is the same as in `plot_cad_sequence`. Joints
    between parts that are already placed add no part, so they have no panel.

    Args:
        assembly_digraph: The digraph that was optimized.
        best_path: Operations (part tuples) per station, as returned by
            `optimize` or `optimize_reduced`.
        file: Where to save the figure. None only returns the image.
        stl_source: Folder or zip file with "<part>.stl" for every part.
            Default: the Assembly 2 STL files in the package.
        ncols: Panels per row.
        max_faces: Faces per part after decimation; more is slower.
        up: Direction shown upwards (CAD coordinates).
        view: Direction from the product towards the viewer (CAD
            coordinates); None for an isometric view.

    Returns:
        PIL.Image.Image: the figure.
    """
    import pyvista as pv

    scene = _Scene(assembly_digraph, best_path, stl_source, max_faces, up, view)
    plotter = pv.Plotter(off_screen=True)
    tiles = []
    for step in scene.steps:
        for part, note in ((step["base"], "first part"),
                           (step["new_part"], f"with {step['name']}")):
            if part is None:
                continue
            plotter.clear_actors()
            scene.add_close_up(plotter, step, (280, 240), part)
            tiles.append((_render(plotter, (280, 240)), part,
                          f"step {step['step']}, {note}", step["station"]))
    plotter.close()
    figure = _grid(tiles, "Parts in the order they are added", len(best_path), ncols)
    if file is not None:
        figure.save(file)
    return figure
