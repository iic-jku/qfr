# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Shared native QDMI execution support."""

from collections.abc import Mapping, Sequence
from typing import Annotated, overload

import numpy as np
from numpy.typing import NDArray

import mqt.core.mlir
import mqt.core.qdmi

class Readout:
    """Logical outcomes of a completed QDMI job, with bit zero on the left."""

    def __init__(
        self,
        job: mqt.core.qdmi.Job,
        result_width: int,
        shots: int,
        program_index: int = 0,
        result_layout: mqt.core.mlir.ResultLayout | None = None,
    ) -> None: ...
    @overload
    def counts(self) -> dict[str, int]:
        """Return counts for all output bits."""

    @overload
    def counts(self, bits: Sequence[int]) -> dict[str, int]:
        """Return counts in the requested bit order."""

    def probabilities(
        self, bits: Sequence[int]
    ) -> Annotated[NDArray[np.float64], {"shape": (None,), "order": "C", "device": "cpu"}]:
        """Return probabilities in the requested bit order."""

class Context:
    """Retain a QDMI device and target snapshot."""

    def __init__(
        self, device: mqt.core.qdmi.Device, *, program_format: mqt.core.qdmi.ProgramFormat | None = None
    ) -> None:
        """Create an execution context from an open device."""

    @property
    def environment(self) -> mqt.core.mlir.TargetEnvironment[mqt.core.mlir.CompiledProgram]:
        """Target environment used to compile programs for this context."""

    def prepare(
        self, programs: tuple[mqt.core.mlir.CompiledProgram, ...]
    ) -> dict[mqt.core.qdmi.ProgramFormat, mqt.core.mlir.TargetEnvironment]:
        """Validate all format groups before submitting any program.

        Programs compiled for this context's environment, or a copy of it, reuse its
        target snapshot. Other groups obtain a fresh destination snapshot. Returns
        destinations indexed by format.
        """

    def try_submit(
        self,
        programs: Sequence[mqt.core.mlir.CompiledProgram],
        num_shots: int,
        *,
        seed: int | None = None,
        custom1: str | bool | float | bytes | None = None,
        custom2: str | bool | float | bytes | None = None,
        custom3: str | bool | float | bytes | None = None,
        custom4: str | bool | float | bytes | None = None,
        custom5: str | bool | float | bytes | None = None,
        custom_parameters: Mapping[mqt.core.qdmi.CustomJobParameter, str | bool | int | float | bytes | None]
        | None = None,
        destination: mqt.core.mlir.TargetEnvironment | None = None,
    ) -> mqt.core.qdmi.Job | None:
        """Submit a compatible group, returning None if the provider declines it.

        Args:
            programs: Programs with one payload format.
            num_shots: Nonnegative shot count applied to every program.
            seed: Optional base seed for the program group.
            custom1: First provider-specific job parameter.
            custom2: Second provider-specific job parameter.
            custom3: Third provider-specific job parameter.
            custom4: Fourth provider-specific job parameter.
            custom5: Fifth provider-specific job parameter.
            custom_parameters: Provider-specific parameters keyed by slot.
            destination: Validated destination from prepare, or this context's snapshot.
        """

    def supports(
        self,
        program_format: mqt.core.qdmi.ProgramFormat,
        count: int,
        num_shots: int,
        *,
        seed: int | None = None,
        custom1: str | bool | float | bytes | None = None,
        custom2: str | bool | float | bytes | None = None,
        custom3: str | bool | float | bytes | None = None,
        custom4: str | bool | float | bytes | None = None,
        custom5: str | bool | float | bytes | None = None,
        custom_parameters: Mapping[mqt.core.qdmi.CustomJobParameter, str | bool | int | float | bytes | None]
        | None = None,
    ) -> bool:
        """Check whether the device accepts a job of this size without submitting it.

        Args:
            program_format: Payload format of every program.
            count: Positive number of programs in the job.
            num_shots: Nonnegative shot count applied to every program.
            seed: Optional base seed for the program group.
            custom1: First provider-specific job parameter.
            custom2: Second provider-specific job parameter.
            custom3: Third provider-specific job parameter.
            custom4: Fourth provider-specific job parameter.
            custom5: Fifth provider-specific job parameter.
            custom_parameters: Provider-specific parameters keyed by slot.

        Returns:
            False if the device declines this format and count with these parameters.
            A supported size can still be declined for its actual programs.
        """
