# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""CUDA-Q kernel artifacts consumed by the QDMI sampling endpoint."""

from typing import Protocol

from cudaq import SampleResult as SampleResult

class _Operation:
    def write_bytecode(self, file: object, desired_version: int | None = None) -> None: ...

class _Module:
    operation: _Operation

class CompiledModule:
    is_fully_specialized: bool
    mlir_module: _Module | None
    def get_mlir_bytecode(self, *, desired_version: int | None = None) -> bytes | None: ...

class KernelArgs: ...

class SupportsSample(Protocol):
    def sample(
        self, module: CompiledModule, args: KernelArgs, /, *, shots_count: int, explicit_measurements: bool
    ) -> SampleResult: ...
