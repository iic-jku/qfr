# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Run CUDA-Q kernels on QDMI devices."""

# Keep CUDA-Q and the optional compiler lazy, including on the native path.
# ruff: file-ignore[import-outside-top-level]

from __future__ import annotations

__lazy_modules__ = {"base64"}

from base64 import b64encode
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from cudaq._experimental import CustomTarget

__all__ = ["set_target"]

_PROGRAM_FORMATS = {
    "auto",
    "iqm-json",
    "qasm2",
    "qasm3",
    "qir-adaptive-module",
    "qir-adaptive-string",
    "qir-base-module",
    "qir-base-string",
}
_JOB_OPTIONS = frozenset(f"job_custom{index}" for index in range(1, 6))


def _encode_option(value: bytes) -> str:
    return "base64_" + b64encode(value).decode("ascii")


@cache
def _manifest_option(discover: Callable[[Callable[[Path], None]], None]) -> str:
    paths: list[Path] = []
    discover(paths.append)
    return _encode_option(b"\0".join(map(bytes, paths)))


def _native_target_options(
    discover: Callable[[Callable[[Path], None]], None], /, **options: str | int
) -> dict[str, str | int]:
    # Both Python distributions use this encoder with their own copy of discovery.
    for name, value in options.items():
        if not name or ";" in name or "\0" in name:
            msg = f"Invalid CUDA-Q target option name {name!r}."
            raise ValueError(msg)
        if isinstance(value, str) and (not value or ";" in value or "\0" in value or value.startswith("base64_")):
            options[name] = _encode_option(value.encode())
    options["__qdmi_manifests"] = _manifest_option(discover)
    return options


def set_target(device: str, *, program_format: str = "auto", **job_options: str) -> CustomTarget | None:
    """Select a QDMI device for CUDA-Q.

    Uses CUDA-Q's native QDMI target if available. Otherwise, installs a Python
    endpoint for synchronous terminal sampling via CUDA-Q's experimental custom
    target interface. The Python endpoint returns aggregate counts.

    Args:
        device: Stable QDMI device identifier.
        program_format: Target program format. By default, select a supported format.
        **job_options: Provider-defined string parameters ``job_custom1`` through
            ``job_custom5``.

    Returns:
        The custom target when using the Python endpoint.

    Raises:
        ImportError: CUDA-Q or the compiler support for the Python endpoint is unavailable.
        TypeError: A target option is unknown.
        ValueError: The device identifier or program format is invalid.
    """
    if not device:
        msg = "A stable QDMI device identifier is required."
        raise ValueError(msg)
    if program_format not in _PROGRAM_FORMATS:
        msg = f"Unknown QDMI program format {program_format!r}. Expected one of {', '.join(sorted(_PROGRAM_FORMATS))}."
        raise ValueError(msg)
    for name in job_options:
        if name not in _JOB_OPTIONS:
            msg = f"Unknown QDMI target option {name!r}."
            raise TypeError(msg)

    try:
        import cudaq
    except ImportError as exc:
        msg = "The QDMI target requires CUDA-Q. Install the 'mqt-core[cudaq]' extra."
        raise ImportError(msg) from exc

    if cudaq.has_target("qdmi"):
        from mqt.core._qdmi_discovery import discover_qdmi_manifests

        options = _native_target_options(
            discover_qdmi_manifests, device=device, program_format=program_format, **job_options
        )
        cudaq.set_target("qdmi", **options)
        return None

    from mqt.core.plugins._cudaq_endpoint import set_python_target

    return set_python_target(device, program_format, job_options)
