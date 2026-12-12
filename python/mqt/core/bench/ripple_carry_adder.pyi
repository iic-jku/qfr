# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Ripple-carry adder benchmark instances and options."""

import enum
from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Method(enum.Enum):
    """Ripple-carry circuit construction."""

    CDKM = 0

    VBE = 1

class Kind(enum.Enum):
    """Carry behavior of the adder."""

    FULL = 0

    HALF = 1

    FIXED = 2

class Options:
    """Parameters for a ripple-carry adder."""

    def __init__(
        self,
        *,
        addend: str,
        accumulator: str,
        method: Method = Method.CDKM,
        kind: Kind = Kind.FULL,
        carry_in: bool = False,
    ) -> None: ...
    @property
    def addend(self) -> str:
        """Big-endian binary addend."""

    @property
    def accumulator(self) -> str:
        """Big-endian binary accumulator of the same width."""

    @property
    def method(self) -> Method:
        """CDKM or VBE carry propagation."""

    @property
    def kind(self) -> Kind:
        """Full, half, or fixed-width addition."""

    @property
    def carry_in(self) -> bool:
        """Initial carry bit for full addition."""

class RippleCarryAdder:
    """Add two basis-state operands and measure their sum."""

    def __init__(self, options: Options) -> None: ...
    @property
    def options(self) -> Options:
        """The resolved benchmark parameters."""

    @property
    def output(self) -> mqt.core.bench.Output:
        """The logical sum register."""

    @property
    def expected_result(self) -> str:
        """The ideal sum bitstring."""

    def probability(self, outcome: str) -> float:
        """Return the ideal probability of an outcome."""

    def evaluate(self, counts: Mapping[str, int]) -> mqt.core.bench.Evaluation:
        """Compare sampled counts with the expected sum."""

    def generate(self) -> mqt.core.mlir.QCProgram:
        """Generate the benchmark as a QC program."""

    @property
    def instance_specification_json(self) -> str:
        """The canonical instance specification JSON."""

    @property
    def manifest_json(self) -> str:
        """The canonical manifest JSON."""

    @property
    def case_id(self) -> str:
        """The stable semantic case ID."""

    @staticmethod
    def from_instance_specification_json(json: str, *, source: str = "<instance-specification>") -> RippleCarryAdder:
        """Parse a strict benchmark instance specification."""

    @staticmethod
    def from_manifest_json(json: str, *, source: str = "<manifest>") -> RippleCarryAdder:
        """Parse a strict benchmark manifest."""
