"""MkDocs hook: include the repository's Markdown files in the site.

A page that contains ``<!-- include: EXTENDING.md -->`` gets that file in its
place. The file's relative links are written for GitHub, so they are rewritten:
a link to another file that is a page of the site goes to that page, an image
to its raw file on GitHub, and anything else (code, data) to GitHub.
"""

import posixpath
import re
from pathlib import Path

REPO = "https://github.com/TUM-utg/PyCAALP"
BRANCH = "main"
ROOT = Path(__file__).resolve().parents[1]

# Repository files that are pages of the site
PAGES = {
    "EXTENDING.md": "guide/extending.md",
    "examples/README.md": "examples.md",
    "CHANGELOG.md": "changelog.md",
    "CONTRIBUTING.md": "contributing.md",
}
IMAGES = (".png", ".gif", ".jpg", ".jpeg", ".svg")
INCLUDE = re.compile(r"<!--\s*include:\s*(\S+)\s*-->")
LINK = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)(\))")


def _rewrite(target: str, source_dir: str, page_dir: str) -> str:
    if re.match(r"^[a-z]+:", target) or target.startswith(("#", "/")):
        return target  # absolute URL, mailto: or anchor
    path, _, anchor = target.partition("#")
    anchor = f"#{anchor}" if anchor else ""
    repo_path = posixpath.normpath(posixpath.join(source_dir, path))
    if repo_path in PAGES:
        return posixpath.relpath(PAGES[repo_path], page_dir or ".") + anchor
    if repo_path.lower().endswith(IMAGES):
        return f"{REPO}/raw/{BRANCH}/{repo_path}"
    return f"{REPO}/blob/{BRANCH}/{repo_path}{anchor}"


def _include(match, page_dir: str) -> str:
    name = match.group(1)
    text = (ROOT / name).read_text(encoding="utf-8")
    source_dir = posixpath.dirname(name)
    return LINK.sub(
        lambda m: m.group(1) + _rewrite(m.group(2), source_dir, page_dir) + m.group(3),
        text,
    )


def on_page_markdown(markdown, page, **kwargs):
    page_dir = posixpath.dirname(page.file.src_uri)
    return INCLUDE.sub(lambda m: _include(m, page_dir), markdown)
