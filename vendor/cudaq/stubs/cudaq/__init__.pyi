# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""CUDA-Q frontend calls used by the QDMI adapter."""

from cudaq._experimental import CustomTarget

class SampleResult:
    def __init__(self, counts: dict[str, int], /) -> None: ...

def has_target(name: str, /) -> bool: ...
def set_target(target: str | CustomTarget, /, **options: str) -> None: ...
