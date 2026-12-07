# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Shared public typing helpers for MQT Core."""

import os  # ruff: ignore[typing-only-standard-library-import]
from collections.abc import Mapping
from typing import Any, TypedDict

from mqt.core.qdmi import CustomJobParameter, CustomSessionParameter

__all__ = ["QDMIJobParameters", "QDMISessionParameters", "QiskitEstimatorOptions", "QiskitSamplerOptions"]


def __dir__() -> list[str]:
    return __all__


class QDMISessionParameters(TypedDict, total=False):
    """Keyword arguments accepted when opening a QDMI device session."""

    driver_path: str | os.PathLike[str] | None
    base_url: str | None
    token: str | None
    auth_file: str | os.PathLike[str] | None
    auth_url: str | None
    username: str | None
    password: str | None
    project_id: str | None
    backend: str | None
    request_timeout_ms: int | None
    device_config: str | None
    device_config_file: str | os.PathLike[str] | None
    custom_parameters: Mapping[CustomSessionParameter, str] | None


QDMIJobParameters = Mapping[CustomJobParameter, str | bool | int | float | bytes]
"""Provider-specific values keyed by QDMI job parameter."""


class QiskitSamplerOptions(TypedDict, total=False):
    """Native options accepted by ``QDMIBackend.sampler``."""

    default_shots: int
    seed_simulator: int | None
    run_options: dict[str, Any] | None


class QiskitEstimatorOptions(TypedDict, total=False):
    """Native options accepted by ``QDMIBackend.estimator``."""

    default_precision: float
    abelian_grouping: bool
    seed_simulator: int | None
