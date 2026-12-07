# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Discover installed QDMI manifests without importing provider packages."""

from __future__ import annotations

__lazy_modules__ = {"importlib.metadata", "pathlib", "warnings"}

import warnings
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

_ENTRY_POINT_GROUP = "mqt.core.qdmi.manifests"


def _manifest_paths(entry: EntryPoint) -> list[Path]:
    module_parts = entry.value.split(".")
    if not all(part.isidentifier() for part in module_parts):
        msg = f"invalid module anchor {entry.value!r}"
        raise ValueError(msg)

    distribution = entry.dist
    if distribution is None or (files := distribution.files) is None:
        msg = "distribution has no file list"
        raise ValueError(msg)

    prefix = PurePosixPath(*module_parts)
    paths = [
        Path(str(distribution.locate_file(file))).absolute()
        for file in files
        if file.name.endswith(".qdmi.json") and file.is_relative_to(prefix) and ".." not in file.parts
    ]
    if not paths:
        msg = f"no device manifests below {prefix}"
        raise ValueError(msg)
    return paths


def discover_qdmi_manifests(add_manifest: Callable[[Path], None]) -> None:
    """Stage each valid, explicitly advertised device manifest."""
    try:
        entries = tuple(entry_points(group=_ENTRY_POINT_GROUP))
    except Exception as error:  # ruff: ignore[blind-except]
        warnings.warn(
            f"Skipping QDMI manifest discovery: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    for entry in entries:
        try:
            for path in _manifest_paths(entry):
                add_manifest(path)
        except Exception as error:  # ruff: ignore[blind-except]
            warnings.warn(
                f"Skipping QDMI manifest entry point {entry.name!r}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
