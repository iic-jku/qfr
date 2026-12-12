# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Statistical postprocessing of amplitude estimation rounds."""

from __future__ import annotations

import pytest

from mqt.core.bench import qae
from mqt.core.mlir import sample


def test_estimation_workflows() -> None:
    """Fit saved rounds and use sampled counts to choose the next iterative circuit."""
    problem = qae.Problem(good_states=["10"], amplitude=0.25)
    rounds = [qae.QAE(qae.Options(problem=problem, method=qae.MaximumLikelihood(i))) for i in range(2)]
    batches = [(r, sample(r.generate(), shots=512, seed=17 + i)) for i, r in enumerate(rounds)]
    assert qae.QAE.estimate_maximum_likelihood(batches) == pytest.approx(0.25, abs=0.04)

    estimation = qae.IterativeEstimation(problem, epsilon=0.02)
    seed = 17
    while (experiment := estimation.next_round) is not None:
        assert isinstance(experiment.options.method, qae.Iterative)
        estimation.observe(sample(experiment.generate(), shots=512, seed=seed))
        seed += 1
    low, high = estimation.interval
    assert low <= 0.25 <= high
    assert high - low <= 0.04
