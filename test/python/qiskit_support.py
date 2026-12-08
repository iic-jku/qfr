# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test selection from the compiler's Qiskit adapter registry."""

from __future__ import annotations

import re
from functools import cache
from importlib.metadata import version
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version


@cache
def _installed_version() -> Version:
    return Version(version("qiskit"))


def supports_qiskit_translation(release: str | None = None) -> bool:
    """Return whether the installed release has a registered test adapter."""
    installed = _installed_version() if release is None else Version(release)
    registry = Path(__file__).resolve().parents[2] / "bindings/mlir/Target/Qiskit/SupportedVersions.inc"
    ranges = re.findall(r'^MQT_QISKIT_VERSION\([^\n]+"([^"\n]+)"\)', registry.read_text(), re.MULTILINE)
    return any(SpecifierSet(supported).contains(installed, prereleases=True) for supported in ranges)
