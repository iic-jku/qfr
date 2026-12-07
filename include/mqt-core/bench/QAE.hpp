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
  double amplitude;
};

/// Circuit method used for QAE.
enum class QAEMethod : uint8_t {
  /// Estimate the probability from the Grover eigenphases.
  Canonical,
  /// Fit a probability from independent amplification rounds.
  MaximumLikelihood,
  /// Choose each amplification round from previous measurements.
  Iterative,
};

/// Parameters for one QAE benchmark instance.
///
/// Set only the parameter for the selected method.
struct QAEOptions {
  static constexpr size_t MAX_PRECISION = 31;
  static constexpr size_t MAX_ROUND = 30;
  static constexpr size_t MAX_ITERATIONS = std::numeric_limits<int32_t>::max();

  /// State preparation and good-state set.
  QAEProblem problem;
  /// Circuit method.
  QAEMethod method = QAEMethod::Canonical;
  /// Number of measured phase bits for `QAEMethod::Canonical`.
  ///
  /// Must be in `[1, MAX_PRECISION]`.
  std::optional<size_t> precision = std::nullopt;
  /// Round index for `QAEMethod::MaximumLikelihood`.
  ///
  /// Must be in `[0, MAX_ROUND]`.
  /// Round zero applies one Grover iteration. Each round doubles that number.
  std::optional<size_t> roundIndex = std::nullopt;
  /// Number of Grover iterations for `QAEMethod::Iterative`.
  ///
  /// Defaults to zero and must be in `[0, MAX_ITERATIONS]`.
  std::optional<size_t> iterations = std::nullopt;
};

/// Reference scores and an optional probability estimate.
struct QAEEvaluation : Evaluation {
  /// Estimated probability for `QAEMethod::Canonical` only.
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
  /// Only `QAEMethod::MaximumLikelihood` and `QAEMethod::Iterative` have one.
  [[nodiscard]] std::optional<size_t> groverIterations() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled counts with the ideal distribution.
  ///
  /// Only `QAEMethod::Canonical` also returns a probability estimate.
  [[nodiscard]] llvm::Expected<QAEEvaluation>
  evaluate(const Counts& counts) const;

  /// Estimate the good-state probability from maximum-likelihood rounds.
  ///
  /// All rounds must use `QAEMethod::MaximumLikelihood` and the same problem.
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
/// Only for `QAEMethod::Iterative`. Use independent batches of equal size.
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
