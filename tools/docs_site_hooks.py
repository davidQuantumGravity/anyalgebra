"""MkDocs hooks for the documentation website.

The documents in ``docs/`` are written to be read on GitHub, so some of their
relative links point at files the website does not contain:

* repository files outside ``docs/``, such as ``../CHANGELOG.md``;
* files kept out of the website by ``exclude_docs`` in ``mkdocs.yml``;
* documents that are not published yet.

Before MkDocs checks the links of a page, this hook rewrites a link of the
first two kinds to the file's page on GitHub, and turns a link of the third
kind into plain text, reported at INFO level (``mkdocs build --verbose``).
Every other link is left for ``mkdocs build --strict`` to check.

The docstrings use Sphinx roles such as ``:func:`name```.  The API reference
pages show those names as code, without the role prefix.
"""

from __future__ import annotations

import logging
import posixpath
import re
from pathlib import Path
from typing import Any

log = logging.getLogger("mkdocs.hooks.docs_site")

FENCE = re.compile(r"^\s*(```|~~~)")
LINK = re.compile(r"(!?)\[([^\]\n]*)\]\(([^()\s]+)((?:\s+\"[^\"]*\")?)\)")
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
ROLE = re.compile(r":(?:class|func|meth|mod|attr|obj|data|exc):<code>")


def _blob_url(config: Any, repo_path: str, fragment: str) -> str | None:
    repo_url = (config.get("repo_url") or "").rstrip("/")
    if not repo_url:
        return None
    return f"{repo_url}/blob/main/{repo_path}{fragment}"


def _rewrite(match: re.Match[str], page: Any, config: Any, files: Any) -> str:
    bang, text, target, title = match.groups()
    if target.startswith(("#", "/")) or SCHEME.match(target):
        return match.group(0)
    path, hash_mark, fragment = target.partition("#")
    fragment = hash_mark + fragment
    page_dir = posixpath.dirname(page.file.src_uri)
    in_docs = posixpath.normpath(posixpath.join(page_dir, path))

    if not in_docs.startswith("../"):
        found = files.get_file_from_path(in_docs)
        if found is not None and not found.inclusion.is_excluded():
            return match.group(0)

    docs_dir = Path(config["docs_dir"]).resolve()
    root = Path(config["config_file_path"]).resolve().parent
    on_disk = (docs_dir / page_dir / path).resolve()
    try:
        repo_path = on_disk.relative_to(root).as_posix()
    except ValueError:
        return match.group(0)

    if on_disk.is_file():
        url = _blob_url(config, repo_path, fragment)
        if url is not None:
            return f"{bang}[{text}]({url}{title})"
        return match.group(0)

    log.info(
        "Doc file '%s' links to '%s', which is not published; "
        "the link is shown as plain text.",
        page.file.src_uri,
        target,
    )
    return text


def on_page_content(html: str, page: Any, config: Any, files: Any) -> str:
    """Drop the Sphinx role prefix (``:func:`` and so on) from docstrings."""
    return ROLE.sub("<code>", html)


def on_page_markdown(markdown: str, page: Any, config: Any, files: Any) -> str:
    """Point links that leave the website at GitHub, before link checking."""
    lines = []
    fenced = False
    for line in markdown.split("\n"):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            line = LINK.sub(lambda m: _rewrite(m, page, config, files), line)
        lines.append(line)
    return "\n".join(lines)
