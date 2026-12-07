/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Evaluation.hpp"
#include "bench/QAE.hpp"

#include "EvaluationUtils.hpp"
#include "QAEUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <system_error>
#include <utility>

namespace mqt::bench {

namespace {

// Allow for rounding in the count ratio, inverse rotation and squared sine
// before intersecting intervals or testing their width.
constexpr double ROUNDING_MARGIN = 8. * std::numeric_limits<double>::epsilon();

} // namespace

IQAEEstimation::IQAEEstimation(QAE round, double epsilon, double logBound,
                               size_t maxBatches)
    : round_(std::move(round)), epsilon_(epsilon), logBound_(logBound),
      remaining_(maxBatches), high_(std::numbers::pi / 2.) {}

llvm::Expected<IQAEEstimation> IQAEEstimation::create(QAEProblem problem,
                                                      double epsilon,
                                                      double confidence,
                                                      size_t maxBatches) {
  if (!std::isfinite(epsilon) || epsilon <= 0. || epsilon >= 0.5) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "iQAE requires 0 < epsilon < 0.5");
  }
  if (!std::isfinite(confidence) || confidence <= 0. || confidence >= 1.) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "iQAE requires 0 < confidence < 1");
  }
  if (maxBatches == 0) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "iQAE requires a positive batch budget");
  }
  // Budget one Hoeffding interval for every possible start and length of a
  // sequence of batches at a fixed power, including repeated looks at its
  // counts.
  const auto batches = static_cast<double>(maxBatches);
  const auto logBound = std::log(batches * (batches + 1.) / (1. - confidence));

  auto round =
      QAE::create({.problem = std::move(problem), .method = QAEIterative{}});
  if (!round) {
    return round.takeError();
  }
  return IQAEEstimation(std::move(*round), epsilon, logBound, maxBatches);
}

std::pair<double, double> IQAEEstimation::interval() const {
  return {detail::amplitudeAt(low_) * (1. - ROUNDING_MARGIN),
          std::min(1., detail::amplitudeAt(high_) * (1. + ROUNDING_MARGIN))};
}

std::optional<QAE> IQAEEstimation::nextRound() const {
  if (remaining_ == 0) {
    return std::nullopt;
  }
  return round_;
}

llvm::Expected<std::pair<double, double>>
IQAEEstimation::observe(const Counts& counts) {
  if (remaining_ == 0) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "iQAE has no pending round");
  }
  auto shots = detail::validateCounts(counts, round_.output().width);
  if (!shots) {
    return shots.takeError();
  }
  if (batchSize_ != 0 && *shots != batchSize_) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "iQAE requires the same shot count in each batch");
  }
  if (*shots > std::numeric_limits<size_t>::max() - total_) {
    return llvm::createStringError(std::errc::value_too_large,
                                   "pooled iQAE shot count exceeds size_t");
  }
  const auto total = total_ + *shots;
  const auto good =
      good_ + detail::countGoodShots(round_.options().problem, counts);
  const auto fraction = static_cast<double>(good) / static_cast<double>(total);
  const auto radius = std::sqrt(logBound_ / (2. * static_cast<double>(total))) +
                      ROUNDING_MARGIN;
  auto& iterations = std::get<QAEIterative>(round_.options_.method).iterations;
  const auto frequency = (2 * static_cast<int64_t>(iterations)) + 1;
  const auto unamplify = [&](double probability) {
    const auto angle =
        std::atan2(std::sqrt(probability), std::sqrt(1. - probability));
    const auto offset =
        lobe_ % 2 == 0 ? angle : (std::numbers::pi / 2.) - angle;
    return std::fma(static_cast<double>(lobe_), std::numbers::pi / 2., offset) /
           static_cast<double>(frequency);
  };
  const auto [lower, upper] = std::minmax({
      unamplify(std::max(0., fraction - radius)),
      unamplify(std::min(1., fraction + radius)),
  });
  const auto low = std::max(low_, lower * (1. - ROUNDING_MARGIN));
  const auto high = std::min(high_, upper * (1. + ROUNDING_MARGIN));
  if (low > high) {
    remaining_ = 0;
    return llvm::createStringError(
        std::errc::invalid_argument,
        "iQAE observations give disjoint confidence intervals");
  }

  low_ = low;
  high_ = high;
  batchSize_ = *shots;
  --remaining_;
  const auto bounds = interval();
  if (bounds.second - bounds.first <= 2. * epsilon_) {
    remaining_ = 0;
    return bounds;
  }
  if (remaining_ == 0) {
    return llvm::createStringError(std::errc::result_out_of_range,
                                   "iQAE exhausted its batch budget before "
                                   "reaching the requested accuracy");
  }
  total_ = total;
  good_ = good;
  // Find the largest odd frequency that at least doubles the previous one
  // and keeps the amplified interval on one monotone branch of sin².
  constexpr auto maxFrequency =
      (2 * static_cast<int64_t>(QAEOptions::MAX_ITERATIONS)) + 1;
  auto candidate =
      static_cast<int64_t>(std::min(static_cast<double>(maxFrequency),
                                    (std::numbers::pi / 2.) / (high - low)));
  if (candidate % 2 == 0) {
    --candidate;
  }
  for (; candidate >= 2 * frequency; candidate -= 2) {
    const auto scale = static_cast<double>(candidate);
    const auto branch =
        static_cast<int64_t>(std::floor(scale * low / (std::numbers::pi / 2.)));
    if (scale * high <=
        static_cast<double>(branch + 1) * (std::numbers::pi / 2.)) {
      iterations = static_cast<size_t>(candidate / 2);
      lobe_ = branch;
      good_ = 0;
      total_ = 0;
      break;
    }
  }
  return bounds;
}

} // namespace mqt::bench
