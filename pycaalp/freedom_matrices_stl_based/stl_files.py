"""Find the STL file of a part in a folder.

A part's file is "<part>.stl". CAD exports often use longer names; then the
folder holds a file "stl_files.json" that maps part names to file names:

    {"1353870": "1353870X_MANIFOLD_SOLID_BREP_27264.stl", ...}
"""

import json
from pathlib import Path

MAP_FILE = "stl_files.json"


def stl_path(stl_dir, part) -> Path:
    """Path of the STL file of `part` in the folder `stl_dir`."""
    folder = Path(stl_dir)
    mapping = folder / MAP_FILE
    if mapping.is_file():
        names = json.loads(mapping.read_text(encoding="utf-8"))
        if part in names:
            return folder / names[part]
    path = folder / f"{part}.stl"
    if not path.is_file():
        raise FileNotFoundError(
            f"No STL file for part {part!r} in {folder}: expected {path.name}"
            f" or an entry in {MAP_FILE}"
        )
    return path
