# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Named settings for the MQT Core DDSIM QDMI device."""

from __future__ import annotations

__lazy_modules__ = {"numbers", "typing"}

from numbers import Integral
from typing import Final

from mqt.core.qdmi import CustomJobParameter, CustomProperty
from mqt.core.qdmi import open_ddsim_device as open_device

__all__ = ["QIR_OUTPUT", "job_parameters", "open_device"]

QIR_OUTPUT: Final = CustomProperty.CUSTOM1
"""Captured QIR output, available through ``job.get_custom_result(QIR_OUTPUT, str)``."""


def job_parameters(*, max_workers: int = 0, capture_qir_output: bool = False) -> dict[CustomJobParameter, int | bool]:
    """Build the custom parameter mapping for a DDSIM job.

    Args:
        max_workers: Worker limit. Zero lets DDSIM select the concurrency.
        capture_qir_output: Capture the QIR output stream for a finite-shot QIR job.

    Returns:
        The custom parameters needed for the requested settings.

    Raises:
        ValueError: If the worker limit is invalid.
        TypeError: If the capture setting is not a boolean.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, Integral) or int(max_workers) not in range(2**31):
        msg = "max_workers must be an integer from 0 to 2147483647 (0 selects automatic concurrency)"
        raise ValueError(msg)
    if not isinstance(capture_qir_output, bool):
        msg = "capture_qir_output must be a bool"
        raise TypeError(msg)
    parameters: dict[CustomJobParameter, int | bool] = {}
    if max_workers:
        parameters[CustomJobParameter.CUSTOM3] = int(max_workers)
    if capture_qir_output:
        parameters[CustomJobParameter.CUSTOM2] = True
    return parameters
