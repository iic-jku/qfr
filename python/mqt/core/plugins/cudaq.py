# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Run CUDA-Q kernels on QDMI devices."""

from __future__ import annotations

__lazy_modules__ = {"functools", "io", "weakref"}

from functools import lru_cache
from io import BytesIO
from typing import TYPE_CHECKING, cast
from weakref import finalize

if TYPE_CHECKING:
    from cudaq._experimental import CustomTarget
    from cudaq._experimental.runtime_endpoint import CompiledModule, KernelArgs, SampleResult

    from mqt.core.mlir import CompiledProgram
    from mqt.core.mlir._qdmi import Context
    from mqt.core.typing import QDMIJobParameters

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


class _Endpoint:
    is_simulator = False
    supports_jit = False

    def __init__(self, execution: Context, job_parameters: QDMIJobParameters) -> None:
        self._execution = execution
        self._job_parameters = job_parameters

        # Retain two specializations on this target snapshot for alternating inputs.
        @lru_cache(maxsize=2)
        def compile_quake(source: bytes) -> CompiledProgram:
            from mqt.core.mlir import QCProgram, compile_program  # ruff: ignore[import-outside-top-level]

            return compile_program(QCProgram.from_quake(source), target=execution.environment)

        self._compile = compile_quake
        # CUDA-Q can retain the endpoint until after Python extension shutdown.
        finalize(self, vars(self).clear)

    def sample(
        self,
        module: CompiledModule,
        _args: KernelArgs,
        *,
        shots_count: int,
        explicit_measurements: bool,
    ) -> SampleResult:
        from cudaq import SampleResult  # ruff: ignore[import-outside-top-level]

        from mqt.core.mlir._qdmi import Readout  # ruff: ignore[import-outside-top-level]
        from mqt.core.qdmi import Job  # ruff: ignore[import-outside-top-level]

        if explicit_measurements:
            msg = "QDMI sampling through a Python endpoint supports terminal measurements only."
            raise ValueError(msg)
        mlir_module = module.mlir_module
        if not module.is_fully_specialized or mlir_module is None:
            msg = "QDMI sampling requires a fully specialized CUDA-Q kernel."
            raise ValueError(msg)
        bytecode = BytesIO()
        # Version 4 exposes Quake's inherent attributes without loading its dialect.
        mlir_module.operation.write_bytecode(bytecode, desired_version=4)
        program = self._compile(bytecode.getvalue())
        width = program.result_width
        if width is None:
            msg = "QDMI sampling requires a compiled program with binary measurement results."
            raise RuntimeError(msg)
        job = self._execution.try_submit((program,), shots_count, **self._job_parameters)
        if job is None:
            msg = "The QDMI device declined the compiled program."
            raise RuntimeError(msg)
        if not job.wait():
            msg = "QDMI job did not finish."
            raise RuntimeError(msg)
        status = job.check()
        if status != Job.Status.DONE:
            msg = f"QDMI job did not complete successfully (status: {status.name})."
            raise RuntimeError(msg)
        return SampleResult(Readout(job, width, shots_count, result_layout=program.result_layout).counts())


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
        TypeError: A target option is unknown or has the wrong type.
        ValueError: The device identifier or program format is invalid.
    """
    if not isinstance(device, str) or not device:
        msg = "A stable QDMI device identifier is required."
        raise ValueError(msg)
    if not isinstance(program_format, str) or program_format not in _PROGRAM_FORMATS:
        msg = f"Unknown QDMI program format {program_format!r}. Expected one of {', '.join(sorted(_PROGRAM_FORMATS))}."
        raise ValueError(msg)
    for name, value in job_options.items():
        if name not in _JOB_OPTIONS:
            msg = f"Unknown QDMI target option {name!r}."
            raise TypeError(msg)
        if not isinstance(value, str):
            msg = f"QDMI target option {name!r} must be a string."
            raise TypeError(msg)

    try:
        import cudaq  # ruff: ignore[import-outside-top-level]
    except ImportError as exc:
        msg = "The QDMI target requires CUDA-Q. Install the 'mqt-core[cudaq]' extra."
        raise ImportError(msg) from exc

    if cudaq.has_target("qdmi"):
        cudaq.set_target("qdmi", device=device, program_format=program_format, **job_options)
        return None

    try:
        from cudaq._experimental import (  # ruff: ignore[import-outside-top-level, import-private-name]
            Codegen,
            CompileTarget,
            CustomTarget,
            NoiseSupport,
            QuakeReferenceSemanticsProfile,
        )
    except ImportError as exc:
        msg = "The QDMI Python endpoint requires CUDA-Q's experimental CustomTarget interface."
        raise ImportError(msg) from exc

    # Keep compiler and driver discovery behind the native-target check.
    from mqt.core.mlir._qdmi import Context  # ruff: ignore[import-outside-top-level]
    from mqt.core.qdmi import ProgramFormat, builtin_driver  # ruff: ignore[import-outside-top-level]

    # Reference lowering also removes temporary storage from specialized vector arguments.
    compile_target = CompileTarget(ir_output_profile=QuakeReferenceSemanticsProfile(), codegen=Codegen(""))
    compile_target.fully_specialize = True
    compile_target.argument_synth_change_semantics = True
    compile_target.noise_support = NoiseSupport.unsupported
    compile_target.support_conditionals_on_measure_results = False
    compile_target.support_explicit_measurements = False
    compile_target.support_sample_without_measurements = False
    requested_format = None if program_format == "auto" else ProgramFormat[program_format.upper().replace("-", "_")]
    execution = Context(builtin_driver.open_device(device), program_format=requested_format)
    parameters = cast("QDMIJobParameters", {name.removeprefix("job_"): value for name, value in job_options.items()})
    target = CustomTarget(
        compile_target=compile_target,
        runtime_endpoint=_Endpoint(execution, parameters),
    )
    cudaq.set_target(target)
    return target
