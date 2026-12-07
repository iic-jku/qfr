/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "bench/Evaluation.hpp"
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bench {

/// A QAE problem with uniform probabilities within each group of states.
struct QAEProblem {
  /// Largest width for which the number of basis states fits in a double.
  static constexpr size_t MAX_QUBITS =
      std::numeric_limits<double>::max_exponent - 1;
  /// Distinct big-endian bitstrings that identify the good states.
  ///
  /// All bitstrings must have the same width in `[1, MAX_QUBITS]`.
  /// At least one basis state must remain outside the good set.
  std::vector<std::string> goodStates;
  /// Total probability of the good states before amplification, in `[0, 1]`.
  double amplitude = std::numeric_limits<double>::quiet_NaN();
};

/// Estimate the probability from the Grover eigenphases.
struct QAECanonical {
  /// Number of measured phase bits in `[1, QAEOptions::MAX_PRECISION]`.
  size_t precision = 0;
};

/// Fit a probability from independent amplification rounds.
struct QAEMaximumLikelihood {
  /// Round index in `[0, QAEOptions::MAX_ROUND]`.
  ///
  /// Round zero measures the initial state. Later rounds apply 1, 2, 4,
  /// and successively higher powers of two Grover iterations.
  size_t roundIndex = 0;
};

/// Choose each amplification round from previous measurements.
struct QAEIterative {
  /// Number of Grover iterations in `[0, QAEOptions::MAX_ITERATIONS]`.
  size_t iterations = 0;
};

/// Parameters of the selected QAE circuit method.
using QAEMethod =
    std::variant<QAECanonical, QAEMaximumLikelihood, QAEIterative>;

/// Parameters for one QAE benchmark instance.
struct QAEOptions {
  static constexpr size_t MAX_PRECISION = 31;
  static constexpr size_t MAX_ROUND = 31;
  static constexpr size_t MAX_ITERATIONS = std::numeric_limits<int32_t>::max();

  /// State preparation and good-state set.
  QAEProblem problem;
  /// Circuit method and its parameters.
  QAEMethod method = QAECanonical{};
};

/// Reference scores and an optional probability estimate.
struct QAEEvaluation : Evaluation {
  /// Estimated probability for `QAECanonical` only.
  ///
  /// Opposite phase bins count together. Ties favor the lower probability.
  std::optional<double> estimate;
};

/// A validated QAE benchmark.
class MQT_CORE_BENCH_EXPORT QAE final {
public:
  [[nodiscard]] static llvm::Expected<QAE> create(QAEOptions options);

  [[nodiscard]] const QAEOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the Grover iteration count for an amplification round.
  ///
  /// Only `QAEMaximumLikelihood` and `QAEIterative` have one.
  [[nodiscard]] std::optional<size_t> groverIterations() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled counts with the ideal distribution.
  ///
  /// Only canonical QAE also returns a probability estimate.
  [[nodiscard]] llvm::Expected<QAEEvaluation>
  evaluate(const Counts& counts) const;

  /// Estimate the good-state probability from maximum-likelihood rounds.
  ///
  /// All rounds must use `QAEMaximumLikelihood` and the same problem.
  /// Pair each round with its counts and supply consecutive rounds starting
  /// at zero in any order. Several probabilities can maximize the likelihood.
  [[nodiscard]] static llvm::Expected<double>
  estimateMaximumLikelihood(const std::vector<std::pair<QAE, Counts>>& batches);

private:
  friend class IQAEEstimation;
  explicit QAE(QAEOptions options);
  QAEOptions options_;
  Output output_;
};

/// Select successive iQAE rounds from measured counts.
///
/// Only for `QAEIterative`. Use independent batches of equal size.
/// On success the confidence interval has width at most twice `epsilon`.
class MQT_CORE_BENCH_EXPORT IQAEEstimation final {
public:
  [[nodiscard]] static llvm::Expected<IQAEEstimation>
  create(QAEProblem problem, double epsilon, double confidence = 0.95,
         size_t maxBatches = 100);

  /// Return the next iQAE circuit, or no circuit once estimation has ended.
  [[nodiscard]] std::optional<QAE> nextRound() const;
  /// Update the confidence interval with counts from the current iQAE round.
  ///
  /// Disjoint intervals and budget exhaustion end estimation with an error.
  [[nodiscard]] llvm::Expected<std::pair<double, double>>
  observe(const Counts& counts);
  /// Current lower and upper bounds on the good-state probability.
  [[nodiscard]] std::pair<double, double> interval() const;

private:
  IQAEEstimation(QAE round, double epsilon, double logBound, size_t maxBatches);
  QAE round_;
  double epsilon_;
  double logBound_;
  size_t remaining_;
  double low_ = 0.;
  double high_;
  int64_t lobe_ = 0;
  size_t good_ = 0;
  size_t total_ = 0;
  size_t batchSize_ = 0;
};

} // namespace mqt::bench
