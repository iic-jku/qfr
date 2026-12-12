# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Cross-reference native Doxygen HTML from Sphinx."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from xml.etree import ElementTree as ET  # ruff:ignore[suspicious-xml-etree-import]

from docutils import nodes
from sphinx.domains import Domain
from sphinx.errors import ExtensionError
from sphinx.roles import XRefRole
from sphinx.util.osutil import relative_uri
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sphinx import addnodes
    from sphinx.application import Sphinx
    from sphinx.builders import Builder
    from sphinx.environment import BuildEnvironment
    from sphinx.util.typing import ExtensionMetadata

_DOXYGEN_DIR = Path("_build/doxygen")


@dataclass(frozen=True)
class ApiTarget:
    """A link target read from a Doxygen tag file."""

    kind: str
    uri: str


class ApiXRefRole(XRefRole):
    """Cross-reference role supporting Sphinx's shortened-title syntax."""

    @override
    def process_link(
        self,
        env: BuildEnvironment,
        refnode: addnodes.pending_xref,
        has_explicit_title: bool,
        title: str,
        target: str,
    ) -> tuple[str, str]:
        """Strip a leading tilde and shorten the displayed qualified name.

        Returns:
            The display title and normalized reference target.
        """
        title, target = super().process_link(env, refnode, has_explicit_title, title, target)
        if not has_explicit_title and target.startswith("~"):
            target = target[1:]
            title = title.lstrip("~").rsplit("::", maxsplit=1)[-1]
        return title, target


def read_tagfile(path: Path) -> dict[str, ApiTarget]:
    """Read symbol names and HTML targets from a Doxygen tag file.

    Returns:
        The API targets indexed by their qualified and unqualified names.
    """
    root = ET.parse(path).getroot()  # ruff:ignore[suspicious-xml-element-tree-usage]
    targets: dict[str, ApiTarget] = {}

    for compound in root.findall("compound"):
        compound_kind = compound.get("kind", "object")
        compound_name = compound.findtext("name", "")
        compound_file = compound.findtext("filename", "")
        if compound_name and compound_file:
            targets.setdefault(compound_name, ApiTarget(compound_kind, compound_file))

        for member in compound.findall("member"):
            member_kind = member.get("kind", "object")
            member_name = member.findtext("name", "")
            anchor_file = member.findtext("anchorfile", "")
            anchor = member.findtext("anchor", "")
            if not member_name or not anchor_file:
                continue

            uri = f"{anchor_file}#{anchor}" if anchor else anchor_file
            target = ApiTarget(member_kind, uri)
            targets.setdefault(member_name, target)

            if compound_kind in {"class", "concept", "namespace", "struct", "union"}:
                qualified_name = f"{compound_name}::{member_name}"
                targets.setdefault(qualified_name, target)
            else:
                qualified_name = member_name

            arglist = member.findtext("arglist", "")
            if arglist:
                targets.setdefault(f"{qualified_name}{arglist}", target)

    return targets


class CppApiDomain(Domain):
    """Resolve C and C++ references from Doxygen's tag file."""

    name = "cpp-api"
    label = "MQT Core C and C++ API"
    roles: ClassVar[dict[str, XRefRole]] = {
        role: ApiXRefRole() for role in ("any", "class", "concept", "enum", "func", "struct", "type", "var")
    }
    directives: ClassVar[dict[str, object]] = {}
    initial_data: ClassVar[dict[str, object]] = {}

    @cached_property
    def _targets(self) -> dict[str, ApiTarget]:
        return read_tagfile(self.env.srcdir / _DOXYGEN_DIR / "mqt-core.tag")

    @override
    def resolve_xref(
        self,
        env: BuildEnvironment,
        fromdocname: str,
        builder: Builder,
        typ: str,
        target: str,
        node: nodes.Element,
        contnode: nodes.Element,
    ) -> nodes.reference | None:
        """Resolve a symbol reference to native Doxygen HTML.

        Returns:
            A link to the Doxygen target, or ``None`` if it is unknown.
        """
        del typ, node
        api_target = self._targets.get(target)
        if api_target is None:
            return None

        if builder.name == "linkcheck":
            # Only the HTML build publishes the native pages under cpp/.
            refuri = str(env.srcdir / _DOXYGEN_DIR / "html" / api_target.uri.partition("#")[0])
        else:
            refuri = relative_uri(builder.get_target_uri(fromdocname), "cpp/") + api_target.uri
        return nodes.reference("", "", contnode, internal=True, refuri=refuri)

    @override
    def get_objects(self) -> Iterable[tuple[str, str, str, str, str, int]]:
        """Return no local Sphinx objects; all targets live in Doxygen HTML."""
        return ()

    @override
    def resolve_any_xref(
        self,
        env: BuildEnvironment,
        fromdocname: str,
        builder: Builder,
        target: str,
        node: nodes.Element,
        contnode: nodes.Element,
    ) -> list[tuple[str, nodes.reference]]:
        """Resolve an ``any`` reference through the tag-file inventory.

        Returns:
            The matching domain role and link, or an empty list if unknown.
        """
        resolved = self.resolve_xref(env, fromdocname, builder, "any", target, node, contnode)
        if resolved is None:
            return []
        api_target = self._targets[target]
        return [(f"{self.name}:{api_target.kind}", resolved)]


def write_doxygen_header(doxygen: str, source_dir: Path) -> None:
    """Add MQT branding to the installed Doxygen version's HTML header.

    Raises:
        ExtensionError: If the generated header lacks the expected insertion points.
    """
    header = source_dir / "_build" / "doxygen-header.html"
    subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
        [doxygen, "-w", "html", str(header), os.devnull, os.devnull, "Doxyfile"],
        cwd=source_dir,
        check=True,
    )
    # shortcut: No native Mermaid diagrams; restore $mermaidjs if any are added.
    content = header.read_text(encoding="utf-8").replace("$mermaidjs", "")
    # Doxygen owns the version-specific scripts and open page structure.
    for marker, addition in (
        ("$extrastylesheet", '\n<script defer src="$relpath^cpp-api-navigation.js"></script>'),
        (
            '<div id="top">',
            (
                '\n<div class="mqt-docs-backlink"><a id="mqt-docs-backlink" href="$relpath^../index.html">'
                "← Back to MQT Core documentation</a></div>"
            ),
        ),
        (
            '<tr id="projectrow">',
            (
                '\n<td class="mqt-doxygen-logo">'
                '<img class="mqt-logo-light" alt="Munich Quantum Toolkit" src="$relpath^mqt_dark.png" />'
                '<img class="mqt-logo-dark" alt="Munich Quantum Toolkit" src="$relpath^mqt_light.png" />'
                "</td>"
            ),
        ),
    ):
        if content.count(marker) != 1:
            msg = f"Doxygen HTML header must contain exactly one {marker!r}"
            raise ExtensionError(msg)
        content = content.replace(marker, marker + addition, 1)
    header.write_text(content, encoding="utf-8")


def _stage_qdmi_headers(include_dir: Path, output: Path) -> None:
    """Prepare a private copy of the installed QDMI headers for Doxygen."""
    qdmi = shutil.copytree(include_dir.parent / "qdmi", output / "include" / "qdmi", copy_function=shutil.copyfile)
    # Doxygen 1.9.8 reads the multiplication sign as a list marker. Remove
    # this reflow once QDMI keeps the inline expression on one line.
    constants = qdmi / "constants.h"
    text = constants.read_text(encoding="utf-8").replace(
        "`raw_value\n   * * scale_factor`", "`raw_value * scale_factor`"
    )
    constants.write_text(text, encoding="utf-8")


def build_doxygen(app: Sphinx) -> None:
    """Generate the C and C++ reference from the installed headers.

    Raises:
        ExtensionError: If the headers are missing or Doxygen fails.
    """
    # The serialized llms.txt child reuses the primary build's native output.
    if app.tags.has("sphinx_llm_markdown"):
        return
    doxygen = shutil.which("doxygen")
    if doxygen is None:
        msg = "Doxygen is required to build the C and C++ API reference"
        raise ExtensionError(msg)
    # Doxygen leaves pages for removed symbols behind on incremental builds.
    output = app.srcdir / _DOXYGEN_DIR
    if output.exists():
        shutil.rmtree(output)
    try:
        include_dir = Path(
            subprocess.check_output([sys.executable, "-m", "mqt.core", "--include-dir"], text=True).strip()
        )
        _stage_qdmi_headers(include_dir, output)
        write_doxygen_header(doxygen, app.srcdir)
        subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
            [doxygen, "Doxyfile"],
            cwd=app.srcdir,
            env={**os.environ, "MQT_CORE_DOCS_INCLUDE_DIR": include_dir.as_posix()},
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        msg = "Unable to generate the C and C++ API reference"
        raise ExtensionError(msg) from error


def publish_doxygen_html(app: Sphinx, exception: Exception | None) -> None:
    """Publish native Doxygen HTML alongside an HTML Sphinx build."""
    if exception is not None or app.builder.format != "html":
        return
    source = app.srcdir / _DOXYGEN_DIR / "html"
    destination = app.outdir / "cpp"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.move(source, destination)


def setup(app: Sphinx) -> ExtensionMetadata:
    """Register the native cross-reference domain and Doxygen build hooks.

    Returns:
        Metadata declaring that the extension supports parallel builds.
    """
    app.add_domain(CppApiDomain)
    app.connect("builder-inited", build_doxygen)
    app.connect("build-finished", publish_doxygen_html)
    return {"parallel_read_safe": False, "parallel_write_safe": True}
