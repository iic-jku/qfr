# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""CUDA-Q frontend calls used by the QDMI adapter."""

from collections.abc import Callable, Iterable

from cudaq._experimental import CustomTarget

class PyKernelDecorator:
    name: str

class _QVector:
    def __init__(self, size: int, /) -> None: ...
    def __getitem__(self, index: int, /) -> object: ...

class SampleResult:
    def __init__(self, counts: dict[str, int], /) -> None: ...
    def items(self) -> Iterable[tuple[str, int]]: ...

qvector = _QVector

def kernel(function: Callable[..., object], /) -> PyKernelDecorator: ...
def sample(
    kernel: PyKernelDecorator, /, *args: object, shots_count: int = 1000, explicit_measurements: bool = False
) -> SampleResult: ...
def reset_target() -> None: ...
def has_target(name: str, /) -> bool: ...
def set_target(target: str | CustomTarget, /, **options: str | int) -> None: ...
