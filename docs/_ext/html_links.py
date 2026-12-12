# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check local links, scripts, and stylesheets in Sphinx and Doxygen HTML."""

from __future__ import annotations

from functools import lru_cache
from html.parser import HTMLParser
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from typing_extensions import override

if TYPE_CHECKING:
    from pathlib import Path

    from sphinx.application import Sphinx
    from sphinx.util.typing import ExtensionMetadata


class Page(HTMLParser):
    """Collect HTML link destinations and both modern and legacy anchors."""

    def __init__(self) -> None:
        """Initialize per-page anchor and link collections."""
        super().__init__()
        self.anchors: set[str] = set()
        self.links: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record an element's anchors and hyperlinks."""
        attributes = dict(attrs)
        if bool(anchor := attributes.get("id")):
            self.anchors.add(anchor)
        if tag == "a" and bool(anchor := attributes.get("name")):
            self.anchors.add(anchor)
        if tag in {"a", "link"} and bool(href := attributes.get("href")):
            self.links.append(href)
        elif tag == "script" and bool(src := attributes.get("src")):
            self.links.append(src)


def check_links(root: Path) -> list[str]:
    """Return missing-file and anchor diagnostics for a completed HTML build."""

    @lru_cache
    def resolve_target(path: Path) -> tuple[Path, bool]:
        target = path.resolve()
        if target.is_dir():
            target /= "index.html"
        return target, target.is_file()

    root = root.resolve()
    pages = {}
    for path in sorted(root.rglob("*.html")):
        page = Page()
        page.feed(path.read_text(encoding="utf-8"))
        pages[path] = page
    if not pages:
        return [f"No HTML pages found in {root}"]
    errors = []
    for path, page in pages.items():
        for href in page.links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target, exists = resolve_target(path.parent / unquote(url.path)) if url.path else (path, True)
            if not exists:
                errors.append(f"{path.relative_to(root)}: missing file: {href}")
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].anchors:
                errors.append(f"{path.relative_to(root)}: missing anchor: {href}")
    return errors


def check_html_links(app: Sphinx, exception: Exception | None) -> None:
    """Report broken links in the finished HTML, including the published Doxygen pages.

    Raises:
        RuntimeError: If the site contains broken local links.
    """
    if exception is None and app.builder.name == "html" and (diagnostics := check_links(app.outdir)):
        raise RuntimeError("\n".join(diagnostics))


def setup(app: Sphinx) -> ExtensionMetadata:
    """Check links after Sphinx extensions have published their HTML.

    Returns:
        The extension's parallel build settings.
    """
    app.connect("build-finished", check_html_links, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
