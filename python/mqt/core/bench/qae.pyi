# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QAE benchmark instances and options."""

import enum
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
        """The probability estimate for ``Method.CANONICAL``, otherwise ``None``.

        The most frequent pair of opposite phase bins determines the estimate.
        Ties favor the lower probability.
        """

class Method(enum.Enum):
    """The circuit method for QAE."""

    CANONICAL = 0

    MAXIMUM_LIKELIHOOD = 1

    ITERATIVE = 2

class Options:
    """Parameters for a QAE benchmark."""

    def __init__(
        self,
        *,
        problem: Problem,
        method: Method = Method.CANONICAL,
        precision: int | None = None,
        round_index: int | None = None,
        iterations: int | None = None,
    ) -> None: ...
    @property
    def problem(self) -> Problem:
        """The state preparation and good-state set."""

    @property
    def method(self) -> Method:
        """The circuit method."""

    @property
    def precision(self) -> int | None:
        """The number of phase bits for ``Method.CANONICAL`` only, from 1 to 31."""

    @property
    def round_index(self) -> int | None:
        """The round index for ``Method.MAXIMUM_LIKELIHOOD`` only, from 0 to 30.

        Round zero applies one Grover iteration. Each round doubles that number.
        """

    @property
    def iterations(self) -> int | None:
        """The number of Grover iterations for ``Method.ITERATIVE`` only.

        Defaults to zero and accepts values up to :math:`2^{31}-1`.
        """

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

        Only ``Method.CANONICAL`` also returns a probability estimate.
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

        All rounds must use ``Method.MAXIMUM_LIKELIHOOD`` and the same problem.
        Pass ``(round, counts)`` pairs in any order. Include each round once,
        starting at zero and leaving no gaps.

        The fit returns one of the maximizing probabilities if several tie.
        The search cost grows exponentially with the number of rounds.
        """

class IterativeEstimation:
    """Choose successive iQAE rounds from measured counts.

    This class is specific to ``Method.ITERATIVE``. Use independent batches of
    equal size. On success the interval is at most twice ``epsilon`` wide.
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
        """
