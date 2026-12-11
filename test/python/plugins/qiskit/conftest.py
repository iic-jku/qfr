# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Keep Python device doubles at the native snapshot boundary."""

from __future__ import annotations

from collections import Counter
from copy import copy
from numbers import Integral
from typing import TYPE_CHECKING, Any, cast

import pytest

from mqt.core.mlir import CompilerTarget, PayloadSpecification, TargetEnvironment, decode_counts, decode_shots
from mqt.core.plugins.qiskit import QDMIBackend
from mqt.core.plugins.qiskit import backend as backend_module
from mqt.core.plugins.qiskit import job as job_module
from mqt.core.qdmi import CustomSessionParameter, Device, Job, ProgramFormat

if TYPE_CHECKING:
    from collections.abc import Sequence
    from unittest.mock import MagicMock

    from test_mock_backend import MockQDMIDevice

    from mqt.core.mlir import CompiledProgram, ResultLayout
    from mqt.core.typing import QDMIJobParameters


@pytest.fixture
def ddsim_backend() -> QDMIBackend:
    """Open a DDSIM backend for circuits of up to six qubits.

    Returns:
        A QDMIBackend instance wrapping the DDSIM device.
    """
    return QDMIBackend.from_device_id("mqt.ddsim.default", custom_parameters={CustomSessionParameter.CUSTOM1: "6"})


@pytest.fixture
def mock_device_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot Python device doubles; genuine devices use the native adapter."""
    native_snapshot = CompilerTarget.from_device
    native_environment = TargetEnvironment.from_device
    native_context = backend_module.Context

    def snapshot(device: Device) -> CompilerTarget:
        if isinstance(device, Device):
            return native_snapshot(device)
        operations = []
        for operation in device.operations():
            arity = operation.qubits_num()
            placements = operation.site_pairs() if arity == 2 else operation.sites()
            tuples = (
                []
                if placements is None
                else [
                    CompilerTarget.SiteTuple([site.index() for site in pair])
                    for pair in (placements if arity == 2 else [(site,) for site in placements])
                ]
            )
            operations.append(
                CompilerTarget.OperationCapability(
                    operation.name(), arity, operation.parameters_num(), site_tuples=tuples
                )
            )
        coupling = device.coupling_map()
        return CompilerTarget(
            device.name(),
            [CompilerTarget.Site(site.index()) for site in device.sites()],
            connectivity=CompilerTarget.Connectivity.all_to_all()
            if coupling is None
            else CompilerTarget.Connectivity([(a.index(), b.index()) for a, b in coupling]),
            native_operations=CompilerTarget.NativeOperations(operations),
        )

    monkeypatch.setattr(CompilerTarget, "from_device", snapshot)

    def environment(device: Device, *, program_format: ProgramFormat | None = None) -> TargetEnvironment:
        if isinstance(device, Device):
            return native_environment(device, program_format=program_format)
        formats = device.supported_program_formats()
        chosen = program_format or next(iter(formats), None)
        if chosen is None:
            msg = "Device reports no supported program formats"
            raise ValueError(msg)
        if chosen not in formats:
            msg = "Device does not support the requested program format"
            raise ValueError(msg)
        return TargetEnvironment(snapshot(device), PayloadSpecification.from_program_format(chosen))

    monkeypatch.setattr(TargetEnvironment, "from_device", environment)

    def submit_programs(
        device: Device,
        programs: Sequence[CompiledProgram],
        num_shots: int,
        *,
        destination: TargetEnvironment | None = None,
        custom_parameters: QDMIJobParameters | None = None,
    ) -> Job | None:
        if destination is not None:
            for program in programs:
                program._validate_environment(destination)  # ruff:ignore[private-member-access] Match native submission preflight for device doubles.
        if len(programs) == 1:
            return device.submit_job(
                programs[0].payload, programs[0].program_format, num_shots, custom_parameters=custom_parameters
            )
        return device.try_submit_job(
            cast("Sequence[str] | Sequence[bytes]", [program.payload for program in programs]),
            programs[0].program_format,
            num_shots,
            custom_parameters=custom_parameters,
        )

    class FakeContext:
        def __init__(self, device: Device) -> None:
            self.device = device
            self.environment = TargetEnvironment.from_device(device)
            self.parameters: QDMIJobParameters | None = None

        def with_parameters(self, custom_parameters: QDMIJobParameters) -> FakeContext:
            context = copy(self)
            context.parameters = dict(custom_parameters)
            return context

        def prepare(self, programs: tuple[CompiledProgram, ...]) -> dict[ProgramFormat, TargetEnvironment]:
            destinations: dict[ProgramFormat, TargetEnvironment] = {}
            for program in programs:
                program_format = program.program_format
                if program_format not in destinations:
                    # Doubles compile for their own snapshot, so only other formats need a fresh one.
                    own, requested = (
                        (payload.format_id, payload.version, payload.profile, payload.encoding)
                        for payload in (
                            self.environment.payload_specification.format,
                            PayloadSpecification.from_program_format(program_format).format,
                        )
                    )
                    destinations[program_format] = (
                        self.environment
                        if own == requested
                        else TargetEnvironment.from_device(self.device, program_format=program_format)
                    )
                program._validate_environment(destinations[program_format])  # ruff:ignore[private-member-access] Exercise the native compatibility check for device doubles.
            return destinations

        def try_submit(
            self,
            programs: Sequence[CompiledProgram],
            num_shots: int,
            *,
            destination: TargetEnvironment | None = None,
            seed: int | None = None,
        ) -> Job | None:
            assert seed is None
            return submit_programs(
                self.device, programs, num_shots, destination=destination, custom_parameters=self.parameters
            )

        @staticmethod
        def supports(_program_format: ProgramFormat, count: int, _num_shots: int, **_parameters: object) -> bool:
            # Device doubles decline every program list before submission.
            return count == 1

    monkeypatch.setattr(
        backend_module,
        "Context",
        lambda device: native_context(device) if isinstance(device, Device) else FakeContext(device),
    )
    native_readout = job_module.readout

    def readout(
        job: Job | MockQDMIDevice.MockJob | MagicMock,
        width: int,
        shots: int,
        program_index: int,
        layout: ResultLayout | None,
        *,
        memory: bool,
    ) -> dict[str, Any]:
        if isinstance(job, Job):
            return native_readout(job, width, shots, program_index, layout, memory=memory)
        if not width:
            return {"counts": {}, "memory": []} if memory else {"counts": {}}
        if memory:
            samples = job.get_shots(program_index)
            try:
                decoded_shots = decode_shots(samples, width, shots, layout)
            except (ValueError, RuntimeError) as exc:
                raise job_module.ResultDecodingError(str(exc)) from exc
            encoded = [hex(int(bits, 2)) for bits in decoded_shots]
            return {"memory": encoded, "counts": dict(Counter(encoded))}
        counts = job.get_counts(program_index)
        if any(not isinstance(count, Integral) or count < 0 for count in counts.values()):
            msg = "Invalid QDMI histogram: counts must be nonnegative integers."
            raise job_module.ResultDecodingError(msg)
        try:
            decoded_counts = decode_counts(counts, width, shots, layout)
        except (ValueError, RuntimeError) as exc:
            raise job_module.ResultDecodingError(str(exc)) from exc
        return {"counts": {hex(int(bits, 2)): count for bits, count in decoded_counts.items()}}

    monkeypatch.setattr(job_module, "readout", readout)
