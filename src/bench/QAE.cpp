/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QAE.hpp"

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"
#include "QAEUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

namespace mqt::bench {

namespace {

double squared(double x) { return x * x; }

// Squared Fourier amplitude at a distance measured in phase bins.
double phasePeak(double peak, double bin, double bins) {
  const auto distance = std::remainder(peak - bin, bins);
  if (distance == 0.) {
    return 1.;
  }
  return squared(std::sin(std::numbers::pi * std::remainder(peak, 1.)) /
                 (bins * std::sin(std::numbers::pi * distance / bins)));
}

} // namespace

QAE::QAE(QAEOptions options)
    : options_(std::move(options)),
      output_{
          .name = "result",
          .width = options_.problem.goodStates.front().size(),
      } {
  if (const auto* canonical = std::get_if<QAECanonical>(&options_.method)) {
    output_.width = canonical->precision;
  }
}

llvm::Expected<QAE> QAE::create(QAEOptions options) {
  if (auto error = detail::normalizeQAEProblem(options.problem)) {
    return error;
  }
  if (const auto* canonical = std::get_if<QAECanonical>(&options.method);
      canonical != nullptr &&
      (canonical->precision == 0 ||
       canonical->precision > QAEOptions::MAX_PRECISION)) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "canonical QAE requires precision from 1 "
                                   "through 31");
  }
  if (const auto* likelihood =
          std::get_if<QAEMaximumLikelihood>(&options.method);
      likelihood != nullptr && likelihood->roundIndex > QAEOptions::MAX_ROUND) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "maximum-likelihood QAE requires "
                                   "round_index from 0 through 31");
  }
  if (const auto* iterative = std::get_if<QAEIterative>(&options.method);
      iterative != nullptr &&
      iterative->iterations > QAEOptions::MAX_ITERATIONS) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "iterative QAE requires iterations from 0 through 2147483647");
  }
  return QAE(std::move(options));
}

const QAEOptions& QAE::options() const noexcept { return options_; }

const Output& QAE::output() const noexcept { return output_; }

std::optional<size_t> QAE::groverIterations() const noexcept {
  if (const auto* likelihood =
          std::get_if<QAEMaximumLikelihood>(&options_.method)) {
    const auto index = likelihood->roundIndex;
    return index == 0 ? 0 : size_t{1} << (index - 1);
  }
  if (const auto* iterative = std::get_if<QAEIterative>(&options_.method)) {
    return iterative->iterations;
  }
  return std::nullopt;
}

double QAE::probability(std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  if (const auto iterations = groverIterations()) {
    return detail::amplifiedOutcomeProbability(options_.problem, *iterations,
                                               outcome);
  }
  const auto amplitude = options_.problem.amplitude;
  // Work with the smaller class probability to retain precision near either
  // endpoint.
  const auto reflected = amplitude > 0.5;
  const auto theta =
      std::asin(std::sqrt(reflected ? 1. - amplitude : amplitude));

  const auto bins = uint64_t{1} << output_.width;
  const auto index =
      *detail::parseBinaryValue(outcome) ^ (reflected ? bins / 2 : 0);
  // Fold the integer bin before subtracting a nearby, off-grid peak.
  const auto bin = static_cast<double>(std::min(index, bins - index));
  const auto scale = static_cast<double>(bins);
  const auto peak =
      amplitude == 0.5 ? scale / 4. : scale * (theta / std::numbers::pi);
  return 0.5 * (phasePeak(peak, bin, scale) + phasePeak(peak, -bin, scale));
}

llvm::Expected<QAEEvaluation> QAE::evaluate(const Counts& counts) const {
  auto scores = detail::evaluate(*this, counts);
  if (!scores) {
    return scores.takeError();
  }
  if (!std::holds_alternative<QAECanonical>(options_.method)) {
    return QAEEvaluation{*scores, std::nullopt};
  }
  const auto bins = uint64_t{1} << output_.width;
  std::map<uint64_t, size_t> folded;
  for (const auto& [outcome, count] : counts) {
    const auto index = *detail::parseBinaryValue(outcome);
    folded[std::min(index, bins - index)] += count;
  }
  const auto peak = std::ranges::max_element(
      folded, {}, [](const auto& bin) { return bin.second; });
  return QAEEvaluation{
      *scores,
      detail::amplitudeAt(std::numbers::pi * static_cast<double>(peak->first) /
                          static_cast<double>(bins)),
  };
}

} // namespace mqt::bench
