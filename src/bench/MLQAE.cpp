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
#include <limits>
#include <numbers>
#include <numeric>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bench {

namespace {

struct LikelihoodTerm {
  double frequency = 0.;
  size_t good = 0;
  size_t total = 0;
  // Next multiple of π/2 in this term's amplified angle.
  size_t boundary = 1;
};

// Each class contributes x log(x / μ) + μ - x to the loss from the
// best possible fit for its round. The linear terms cancel between classes.
double devianceTerm(size_t observed, double expected) {
  if (observed == 0) {
    return expected;
  }
  const auto count = static_cast<double>(observed);
  const auto delta = expected - count;
  if (expected < 0.5 * count) {
    return (count * (std::log(count) - std::log(expected))) + delta;
  }
  return std::fma(-count, std::log1p(delta / count), delta);
}

double fitLikelihood(std::vector<LikelihoodTerm>& terms) {
  if (terms.size() == 1) {
    const auto& base = terms.front();
    return static_cast<double>(base.good) / static_cast<double>(base.total);
  }
  if (std::ranges::all_of(terms, [](const auto& t) { return t.good == 0; })) {
    return 0.;
  }
  if (std::ranges::all_of(terms,
                          [](const auto& t) { return t.good == t.total; })) {
    return 1.;
  }
  double bestLoss = std::numeric_limits<double>::infinity();
  double bestAngle = 0.;
  double left = 0.;
  while (left < 1.) {
    double right = 1.;
    for (const auto& t : terms) {
      right = std::min(right, static_cast<double>(t.boundary) / t.frequency);
    }
    // Between consecutive zeros of sine and cosine the joint log likelihood
    // is concave. Its decreasing derivative locates the maximum on this
    // interval.
    double low = left;
    double high = right;
    for (size_t step = 0; step < std::numeric_limits<double>::digits; ++step) {
      const auto mid = std::midpoint(low, high);
      if (mid == low || mid == high) {
        break;
      }
      double slope = 0.;
      for (const auto& t : terms) {
        const auto tangent = std::tan((std::numbers::pi / 2.) *
                                      std::remainder(mid * t.frequency, 2.));
        if (t.good != 0) {
          slope += t.frequency * static_cast<double>(t.good) / tangent;
        }
        if (t.total != t.good) {
          slope -=
              t.frequency * static_cast<double>(t.total - t.good) * tangent;
        }
      }
      if (slope > 0.) {
        low = mid;
      } else {
        high = mid;
      }
    }
    const auto candidate = std::midpoint(low, high);
    double loss = 0.;
    for (auto& t : terms) {
      const auto angle =
          (std::numbers::pi / 2.) * std::remainder(candidate * t.frequency, 2.);
      const auto total = static_cast<double>(t.total);
      const auto sine = std::sin(angle);
      const auto cosine = std::cos(angle);
      loss += devianceTerm(t.good, total * sine * sine) +
              devianceTerm(t.total - t.good, total * cosine * cosine);
      if (static_cast<double>(t.boundary) / t.frequency == right) {
        ++t.boundary;
      }
    }
    if (loss < bestLoss) {
      bestLoss = loss;
      bestAngle = candidate;
    }
    left = right;
  }
  return detail::amplitudeAt((std::numbers::pi / 2.) * bestAngle);
}

} // namespace

llvm::Expected<double> QAE::estimateMaximumLikelihood(
    const std::vector<std::pair<QAE, Counts>>& batches) {
  if (batches.empty() || batches.size() > QAEOptions::MAX_ROUND + 1) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "MLQAE requires counts for 1 through 32 rounds");
  }
  const auto& problem = batches.front().first.options_.problem;
  std::vector<LikelihoodTerm> terms(batches.size());
  for (const auto& [round, counts] : batches) {
    const auto* likelihood =
        std::get_if<QAEMaximumLikelihood>(&round.options_.method);
    if (likelihood == nullptr) {
      return llvm::createStringError(std::errc::invalid_argument,
                                     "expected a maximum-likelihood QAE round");
    }
    const auto index = likelihood->roundIndex;
    const auto& preparation = round.options_.problem;
    if (preparation.amplitude != problem.amplitude ||
        preparation.goodStates != problem.goodStates) {
      return llvm::createStringError(std::errc::invalid_argument,
                                     "MLQAE rounds must use the same problem");
    }
    if (index >= terms.size()) {
      return llvm::createStringError(
          std::errc::invalid_argument,
          "MLQAE rounds must be consecutive from zero");
    }
    if (terms[index].total != 0) {
      return llvm::createStringError(std::errc::invalid_argument,
                                     "duplicate MLQAE round index");
    }
    auto shots = detail::validateCounts(counts, round.output_.width);
    if (!shots) {
      return shots.takeError();
    }
    terms[index] = {
        .frequency = (2. * static_cast<double>(*round.groverIterations())) + 1.,
        .good = detail::countGoodShots(problem, counts),
        .total = *shots,
    };
  }
  return fitLikelihood(terms);
}

} // namespace mqt::bench
