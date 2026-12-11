# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""PennyLane interface for gate-based QDMI devices."""

# ruff: file-ignore[non-empty-init-module]

from __future__ import annotations

__lazy_modules__ = {
    "mqt.core.plugins.pennylane.device",
    "mqt.core.plugins.pennylane.exceptions",
    "mqt.core.plugins.pennylane.job",
}

from importlib import import_module
from typing import TYPE_CHECKING

try:
    import_module("pennylane2")
except ModuleNotFoundError as error:
    if error.name != "pennylane2":
        raise
    HAS_PENNYLANE = False
else:
    HAS_PENNYLANE = True

__all__ = ["HAS_PENNYLANE"]

if TYPE_CHECKING or HAS_PENNYLANE:
    from mqt.core.plugins.pennylane.device import DDSIMDevice, QDMIDevice
    from mqt.core.plugins.pennylane.exceptions import (
        PennyLaneConfigurationError,
        PennyLaneExecutionError,
        PennyLaneTranslationError,
        PennyLaneValidationError,
        QDMIPluginError,
    )
    from mqt.core.plugins.pennylane.job import PennyLaneJob

    __all__ += [
        "DDSIMDevice",
        "PennyLaneConfigurationError",
        "PennyLaneExecutionError",
        "PennyLaneJob",
        "PennyLaneTranslationError",
        "PennyLaneValidationError",
        "QDMIDevice",
        "QDMIPluginError",
    ]
