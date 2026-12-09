/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QAEUtils.hpp"

#include "bench/Evaluation.hpp"
#include "bench/QAE.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string_view>
#include <system_error>

namespace mqt::bench::detail {

llvm::Error normalizeQAEProblem(QAEProblem& problem) {
  auto& [states, amplitude] = problem;
  if (!std::isfinite(amplitude) || amplitude < 0. || amplitude > 1.) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "amplitude must be a probability in [0, 1]");
  }
  // Both signs of zero describe the same experiment and case ID.
  amplitude = std::abs(amplitude);
  if (states.empty() || states.front().empty() ||
      states.front().size() > QAEProblem::MAX_QUBITS) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "good_states must contain bitstrings of width 1 through 1023");
  }
  const auto width = states.front().size();
  for (const auto& state : states) {
    if (auto error = detail::validateOutcome(state, width)) {
      return error;
    }
  }
  std::ranges::sort(states);
  if (std::ranges::adjacent_find(states) != states.end() ||
      (width < std::numeric_limits<size_t>::digits &&
       states.size() == (size_t{1} << width))) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "good_states must be distinct and leave at least one bad state");
  }
  return llvm::Error::success();
}

double amplifiedOutcomeProbability(const QAEProblem& problem, size_t iterations,
                                   std::string_view outcome) {
  const auto amplitude = problem.amplitude;
  const auto reflected = amplitude > 0.5;
  const auto theta =
      std::asin(std::sqrt(reflected ? 1. - amplitude : amplitude));
  const auto good = std::ranges::binary_search(problem.goodStates, outcome);
  const auto count = good ? static_cast<double>(problem.goodStates.size())
                          : std::ldexp(1., static_cast<int>(outcome.size())) -
                                static_cast<double>(problem.goodStates.size());
  const auto angle = ((2. * static_cast<double>(iterations)) + 1.) * theta;
  const auto mass =
      amplitude == 0.5
          ? 0.5
          : std::pow(good != reflected ? std::sin(angle) : std::cos(angle), 2);
  return mass / count;
}

size_t countGoodShots(const QAEProblem& problem, const Counts& counts) {
  size_t good = 0;
  for (const auto& [bits, count] : counts) {
    if (std::ranges::binary_search(problem.goodStates, bits)) {
      good += count;
    }
  }
  return good;
}

} // namespace mqt::bench::detail
