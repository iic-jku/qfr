# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QAE benchmark instances and options."""

from collections.abc import Mapping, Sequence

import mqt.core.bench
import mqt.core.mlir

class Problem:
    """A set of good states and their total probability."""

    def __init__(self, *, good_states: Sequence[str], amplitude: float) -> None: ...
    @property
    def good_states(self) -> list[str]:
        """The distinct big-endian bitstrings that identify good states.

        Each bitstring has the same width, from 1 through 1023 bits. At least one
        basis state must remain outside the good set.
        """

    @property
    def amplitude(self) -> float:
        """The probability of a good outcome before amplification, from 0 to 1."""

class Evaluation(mqt.core.bench.Evaluation):
    """Reference scores and an optional probability estimate."""

    @property
    def estimate(self) -> float | None:
        """The probability estimate for canonical QAE, otherwise ``None``.

        The most frequent pair of opposite phase bins determines the estimate.
        Ties favor the lower probability.
        """

class Canonical:
    """Estimate the probability with a phase register."""

    def __init__(self, precision: int) -> None: ...
    @property
    def precision(self) -> int:
        """The number of measured phase bits, from 1 to 31."""

class MaximumLikelihood:
    """Select one round of the maximum-likelihood schedule."""

    def __init__(self, round_index: int) -> None: ...
    @property
    def round_index(self) -> int:
        """The round index, from 0 to 31.

        Round zero measures the prepared state directly. Round one applies one
        Grover iteration. Each subsequent round doubles that count.
        """

class Iterative:
    """Select a Grover power for iterative amplitude estimation."""

    def __init__(self, iterations: int = 0) -> None: ...
    @property
    def iterations(self) -> int:
        """The number of Grover iterations, from 0 to :math:`2^{31}-1`."""

class Options:
    """Parameters for a QAE benchmark."""

    def __init__(self, *, problem: Problem, method: Canonical | MaximumLikelihood | Iterative) -> None: ...
    @property
    def problem(self) -> Problem:
        """The state preparation and good-state set."""

    @property
    def method(self) -> Canonical | MaximumLikelihood | Iterative:
        """The selected QAE method and its circuit parameter."""

class QAE:
    """A validated QAE benchmark."""

    def __init__(self, options: Options) -> None: ...
    @property
    def options(self) -> Options:
        """The resolved benchmark parameters."""

    @property
    def output(self) -> mqt.core.bench.Output:
        """The logical output register."""

    def probability(self, outcome: str) -> float:
        """Return the ideal probability of an outcome."""

    def evaluate(self, counts: Mapping[str, int]) -> Evaluation:
        """Compare sampled counts with the ideal distribution.

        Canonical QAE also returns a probability estimate.
        """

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
    def from_instance_specification_json(json: str, *, source: str = "<instance-specification>") -> QAE:
        """Parse a strict benchmark instance specification."""

    @staticmethod
    def from_manifest_json(json: str, *, source: str = "<manifest>") -> QAE:
        """Parse a strict benchmark manifest."""

    @staticmethod
    def estimate_maximum_likelihood(batches: Sequence[tuple[QAE, Mapping[str, int]]]) -> float:
        """Estimate the good-state probability from maximum-likelihood rounds.

        All rounds must use :class:`MaximumLikelihood` and the same problem.
        Pass ``(round, counts)`` pairs in any order. Include each round once,
        starting at zero and leaving no gaps.

        The fit returns one of the maximizing probabilities if several tie.
        The search cost grows exponentially with the number of rounds.
        """

class IterativeEstimation:
    """Choose successive iQAE rounds from measured counts.

    Use independent batches of equal size. On success the interval is at most
    twice ``epsilon`` wide.
    """

    def __init__(
        self, problem: Problem, *, epsilon: float, confidence: float = 0.95, max_batches: int = 100
    ) -> None: ...
    @property
    def next_round(self) -> QAE | None:
        """The next iQAE circuit, or ``None`` when estimation has ended."""

    @property
    def interval(self) -> tuple[float, float]:
        """The current confidence interval for the good-state probability."""

    def observe(self, counts: Mapping[str, int]) -> tuple[float, float]:
        """Update and return the confidence interval for the current iQAE round.

        Raises:
            ValueError: The counts are invalid or estimation has already ended.
                Disjoint intervals and batch exhaustion also raise this error and
                end estimation.
            OverflowError: A batch or pooled shot count exceeds the supported range.
        """
