# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Sample CUDA-Q kernels through the experimental Python endpoint."""

from __future__ import annotations

__lazy_modules__ = {
    "contextlib",
    "cudaq",
    "functools",
    "io",
    "mqt.core",
    "mqt.core.mlir._qdmi",
    "mqt.core.qdmi",
    "weakref",
}

from contextlib import suppress
from functools import lru_cache
from io import BytesIO
from typing import TYPE_CHECKING
from weakref import finalize

import cudaq

from mqt.core import mlir
from mqt.core.mlir._qdmi import Context, Readout
from mqt.core.qdmi import CustomJobParameter, Job, ProgramFormat, builtin_driver

if TYPE_CHECKING:
    from cudaq._experimental import CustomTarget
    from cudaq._experimental.runtime_endpoint import CompiledModule, KernelArgs, SampleResult

    from mqt.core.mlir import CompiledProgram


def _quake_bytecode(module: CompiledModule) -> bytes | None:
    # Version 4 exposes Quake's inherent attributes without loading its dialect.
    if hasattr(module, "get_mlir_bytecode"):
        return module.get_mlir_bytecode(desired_version=4)

    # CUDA-Q 0.17 exposes only a Python-owned copy of the module.
    mlir_module = module.mlir_module
    if mlir_module is None:
        return None
    bytecode = BytesIO()
    mlir_module.operation.write_bytecode(bytecode, desired_version=4)
    return bytecode.getvalue()


class _Endpoint:
    is_simulator = False
    supports_jit = False

    def __init__(self, execution: Context) -> None:
        self._execution = execution

        # Retain two specializations on this target snapshot for alternating inputs.
        @lru_cache(maxsize=2)
        def compile_quake(source: bytes) -> CompiledProgram:
            return mlir.compile_program(mlir.QCProgram.from_quake(source), target=execution.environment)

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
        # CUDA-Q checks the target capability before invoking the endpoint.
        del explicit_measurements
        bytecode = _quake_bytecode(module) if module.is_fully_specialized else None
        if bytecode is None:
            msg = "QDMI sampling requires a fully specialized CUDA-Q kernel."
            raise ValueError(msg)
        program = self._compile(bytecode)
        width = program.result_width
        if width is None:
            msg = "QDMI sampling requires a compiled program with binary measurement results."
            raise RuntimeError(msg)
        job = self._execution.try_submit((program,), shots_count)
        if job is None:
            msg = "The QDMI device declined the compiled program."
            raise RuntimeError(msg)
        finished = False
        try:
            finished = job.wait()
        finally:
            # Synchronous sampling gives the caller no handle for unfinished work.
            if not finished:
                with suppress(Exception):
                    job.cancel()
        if not finished:
            msg = "QDMI job did not finish."
            raise RuntimeError(msg)
        status = job.check()
        if status != Job.Status.DONE:
            msg = f"QDMI job did not complete successfully (status: {status.name})."
            raise RuntimeError(msg)
        return cudaq.SampleResult(Readout(job, width, shots_count, result_layout=program.result_layout).counts())


def set_python_target(device: str, program_format: str, job_options: dict[str, str]) -> CustomTarget:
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

    # Reference lowering also removes temporary storage from specialized vector arguments.
    compile_target = CompileTarget(ir_output_profile=QuakeReferenceSemanticsProfile(), codegen=Codegen(""))
    compile_target.fully_specialize = True
    compile_target.argument_synth_change_semantics = True
    compile_target.noise_support = NoiseSupport.unsupported
    compile_target.support_conditionals_on_measure_results = False
    compile_target.support_explicit_measurements = False
    compile_target.support_sample_without_measurements = False
    requested_format = None if program_format == "auto" else ProgramFormat[program_format.upper().replace("-", "_")]
    parameters = {CustomJobParameter[name.removeprefix("job_").upper()]: value for name, value in job_options.items()}
    execution = Context(
        builtin_driver.open_device(device), program_format=requested_format, custom_parameters=parameters
    )
    target = CustomTarget(
        compile_target=compile_target,
        runtime_endpoint=_Endpoint(execution),
    )
    cudaq.set_target(target)
    return target
