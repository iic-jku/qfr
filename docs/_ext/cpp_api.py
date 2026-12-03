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
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen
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


def read_tagfile(path: Path, base_uri: str) -> dict[str, ApiTarget]:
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
            targets.setdefault(compound_name, ApiTarget(compound_kind, urljoin(base_uri, compound_file)))

        for member in compound.findall("member"):
            member_kind = member.get("kind", "object")
            member_name = member.findtext("name", "")
            anchor_file = member.findtext("anchorfile", "")
            anchor = member.findtext("anchor", "")
            if not member_name or not anchor_file:
                continue

            uri = urljoin(base_uri, anchor_file)
            if anchor:
                uri = f"{uri}#{anchor}"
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
    """Resolve C++ references from Doxygen's tag file."""

    name = "cpp-api"
    label = "MQT Core C++ API"
    roles: ClassVar[dict[str, XRefRole]] = {
        role: ApiXRefRole() for role in ("any", "class", "concept", "enum", "func", "struct", "type", "var")
    }
    directives: ClassVar[dict[str, object]] = {}
    initial_data: ClassVar[dict[str, object]] = {}

    def _targets(self) -> dict[str, ApiTarget]:
        cached = self.data.get("targets")
        if isinstance(cached, dict):
            return cached

        tagfile, base_uri = self.env.config.cpp_api_tagfile
        path = Path(tagfile)
        if not path.is_absolute():
            path = Path(self.env.srcdir) / path
        targets = read_tagfile(path, base_uri)
        self.data["targets"] = targets
        return targets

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
        del env, typ, node
        api_target = self._targets().get(target)
        if api_target is None:
            return None

        parsed = urlparse(api_target.uri)
        if parsed.scheme or parsed.netloc:
            refuri = api_target.uri
            internal = False
        else:
            refuri = relative_uri(builder.get_target_uri(fromdocname), parsed.path)
            if parsed.fragment:
                refuri = f"{refuri}#{parsed.fragment}"
            internal = True
        return nodes.reference("", "", contnode, internal=internal, refuri=refuri)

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
        api_target = self._targets()[target]
        return [(f"{self.name}:{api_target.kind}", resolved)]


def _path_from_config(app: Sphinx, path: str) -> Path:
    """Resolve a documentation-relative path from an extension setting.

    Returns:
        The absolute path represented by ``path``.
    """
    configured_path = Path(path)
    return configured_path if configured_path.is_absolute() else Path(app.srcdir) / configured_path


def write_doxygen_header(doxygen: str, source_dir: Path) -> None:
    """Add MQT branding to the installed Doxygen version's HTML header.

    Raises:
        ExtensionError: If the generated header lacks the expected insertion points.
    """
    header = source_dir / "_build" / "doxygen-header.html"
    header.parent.mkdir(parents=True, exist_ok=True)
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


def build_doxygen(app: Sphinx) -> None:
    """Download the QDMI inventory and generate the native C++ API.

    Raises:
        ExtensionError: If the QDMI inventory cannot be downloaded or Doxygen
            cannot generate the API documentation.
    """
    # The serialized llms.txt child reuses the primary build's native output.
    if app.tags.has("sphinx_llm_markdown"):
        return
    tagfile = _path_from_config(app, app.config.qdmi_api_tagfile[0])
    tagfile.parent.mkdir(parents=True, exist_ok=True)
    doxygen = shutil.which("doxygen")
    if doxygen is None:
        msg = "Doxygen is required to build the native C++ API documentation"
        raise ExtensionError(msg)
    # Doxygen leaves pages for removed symbols behind on incremental builds.
    html_dir = _path_from_config(app, app.config.cpp_api_tagfile[0]).parent / "html"
    if html_dir.exists():
        shutil.rmtree(html_dir)
    try:
        include_dir = subprocess.check_output([sys.executable, "-m", "mqt.core", "--include-dir"], text=True).strip()
        write_doxygen_header(doxygen, Path(app.srcdir))
        with urlopen(urljoin(app.config.qdmi_api_tagfile[1], "qdmi.tag"), timeout=30) as response:  # ruff:ignore[suspicious-url-open-usage]
            tagfile.write_bytes(response.read())
        subprocess.run(  # ruff:ignore[subprocess-without-shell-equals-true]
            [doxygen, "-"],
            input=(Path(app.srcdir) / "Doxyfile").read_text(encoding="utf-8")
            + f'\nTAGFILES = "{tagfile}={app.config.qdmi_api_tagfile[1]}"\n',
            text=True,
            cwd=app.srcdir,
            env={**os.environ, "MQT_CORE_DOCS_INCLUDE_DIR": Path(include_dir).as_posix()},
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        msg = "Unable to generate the native C++ API documentation"
        raise ExtensionError(msg) from error


def rewrite_doxygen_linkcheck_uri(app: Sphinx, uri: str) -> str | None:
    """Map a C++ API URI to the generated file that linkcheck can inspect.

    Returns:
        The generated file path, or ``None`` for other URIs.
    """
    tagfile, base_uri = app.config.cpp_api_tagfile
    if not uri.startswith(base_uri):
        return None

    target_uri, _, _ = uri.removeprefix(base_uri).partition("#")
    html_dir = _path_from_config(app, tagfile).parent / "html"
    return str(html_dir / target_uri)


def publish_doxygen_html(app: Sphinx, exception: Exception | None) -> None:
    """Publish native Doxygen HTML alongside an HTML Sphinx build."""
    if exception is not None or app.builder.format != "html":
        return
    source = _path_from_config(app, app.config.cpp_api_tagfile[0]).parent / "html"
    destination = Path(app.outdir) / "cpp"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def setup(app: Sphinx) -> ExtensionMetadata:
    """Register the C++ cross-reference domain and Doxygen build hooks.

    Returns:
        Metadata declaring that the extension supports parallel builds.
    """
    app.add_config_value("cpp_api_tagfile", ("_build/doxygen/mqt-core.tag", "cpp/"), "env")
    app.add_config_value("qdmi_api_tagfile", ("_build/qdmi.tag", ""), "env")
    app.add_domain(CppApiDomain)
    app.connect("builder-inited", build_doxygen)
    app.connect("linkcheck-process-uri", rewrite_doxygen_linkcheck_uri)
    app.connect("build-finished", publish_doxygen_html)
    return {"parallel_read_safe": False, "parallel_write_safe": True}
