# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Discover installed QDMI manifests without importing provider packages."""

from __future__ import annotations

__lazy_modules__ = {"base64", "importlib.metadata", "pathlib", "warnings"}

import os
import warnings
from base64 import b64encode
from functools import cache
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

_ENTRY_POINT_GROUP = "mqt.core.qdmi.manifests"


def _manifest_paths(entry: EntryPoint) -> list[Path]:
    module_parts = entry.value.split(".")
    if not module_parts or not all(part.isidentifier() for part in module_parts):
        msg = f"invalid module anchor {entry.value!r}"
        raise ValueError(msg)

    distribution = entry.dist
    if distribution is None or distribution.files is None:
        msg = "distribution has no file list"
        raise ValueError(msg)

    prefix = PurePosixPath(*module_parts)
    matches = []
    for file in distribution.files:
        candidate = PurePosixPath(str(file))
        if ".." in candidate.parts or not candidate.name.endswith(".qdmi.json"):
            continue
        if candidate.is_relative_to(prefix):
            matches.append(file)
    if not matches:
        msg = f"no device manifests below {prefix}"
        raise ValueError(msg)
    return [Path(str(distribution.locate_file(match))) for match in matches]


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


@cache
def cudaq_manifest_option() -> str:
    """Encode the installed manifest paths for CUDA-Q's native backend option.

    Paths can contain CUDA-Q's semicolon separator. Its backend option reader
    decodes base64 before passing the NUL-separated paths to the driver.

    Returns:
        The encoded option, or an empty string when no providers advertise manifests.
    """
    paths: list[Path] = []
    discover_qdmi_manifests(paths.append)
    if not paths:
        return ""
    return "base64_" + b64encode(b"\0".join(map(os.fsencode, paths))).decode("ascii")
