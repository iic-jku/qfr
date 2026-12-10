# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QFT benchmark instances and options."""

import enum
from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Method(enum.Enum):
    """Full-register or semiclassical measurement-and-feed-forward method."""

    STANDARD = 0

    SEMICLASSICAL = 1

class Input(enum.Enum):
    """State prepared before the QFT."""

    PERIODIC = 0

    GHZ = 1

class Options:
    """Parameters for a QFT benchmark."""

    def __init__(self, *, qubits: int, period_exponent: int, method: Method = Method.STANDARD) -> None: ...
    @staticmethod
    def ghz(*, qubits: int) -> Options:
        """Configure the full-register QFT with a GHZ input."""

    @property
    def input(self) -> Input:
        """The input preparation."""

    @property
    def qubits(self) -> int:
        """The transform width and number of output bits, independent of qubit reuse."""

    @property
    def period_exponent(self) -> int:
        """The exponent :math:`k` of the periodic input, or zero for a GHZ input. The period is :math:`2^k`."""

    @property
    def method(self) -> Method:
        """The circuit method."""

class QFT:
    """A validated QFT benchmark.

    The semiclassical method uses measurements and classical feedback in place of
    controlled gates before readout. For periodic inputs it also
    prepares each input bit as needed and reuses one measured and reset qubit.
    The standard method uses a full register. Both methods return the same number
    of bits; qubit reuse is an implementation choice in addition to the
    semiclassical transform.
    """

    def __init__(self, options: Options) -> None: ...
    @property
    def options(self) -> Options:
        """The resolved benchmark parameters."""

    @property
    def output(self) -> mqt.core.bench.Output:
        """The logical output register."""

    def probability(self, outcome: str) -> float:
        """Return the ideal probability of an outcome."""

    def evaluate(self, counts: Mapping[str, int]) -> mqt.core.bench.Evaluation:
        """Compare sampled counts with the ideal distribution."""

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
    def from_instance_specification_json(json: str, *, source: str = "<instance-specification>") -> QFT:
        """Parse a strict benchmark instance specification."""

    @staticmethod
    def from_manifest_json(json: str, *, source: str = "<manifest>") -> QFT:
        """Parse a strict benchmark manifest."""
