# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""CUDA-Q compile target options used by the QDMI adapter."""

from enum import Enum

from cudaq._experimental.runtime_endpoint import SupportsSample

class Codegen:
    def __init__(self, emission_format: str, /) -> None: ...

class CustomPipelineLowering:
    mid_level: str
    mid_level_pipeline: str

class NoiseSupport(Enum):
    unsupported = ...

class CompileTarget:
    def __init__(self, *, custom_pipeline: CustomPipelineLowering, codegen: Codegen) -> None: ...
    fully_specialize: bool
    argument_synth_change_semantics: bool
    noise_support: NoiseSupport
    support_conditionals_on_measure_results: bool
    support_explicit_measurements: bool
    support_sample_without_measurements: bool

class CustomTarget:
    def __init__(self, *, compile_target: CompileTarget, runtime_endpoint: SupportsSample) -> None: ...
