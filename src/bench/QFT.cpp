/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QFT.hpp"

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string_view>
#include <system_error>

namespace mqt::bench {

QFT::QFT(QFTOptions options)
    : options_(options), output_{.name = "result", .width = options_.qubits} {}

llvm::Expected<QFT> QFT::create(QFTOptions options) {
  if (options.qubits == 0 || options.qubits > QFTOptions::MAX_QUBITS) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "QFT qubits must be between 1 and 1000000");
  }
  if (options.input != QFTInput::Periodic && options.input != QFTInput::GHZ) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "unknown QFT input");
  }
  if (options.input == QFTInput::GHZ) {
    if (options.qubits > QFTOptions::MAX_GHZ_QUBITS) {
      return llvm::createStringError(
          std::errc::invalid_argument,
          "GHZ-input QFT supports at most 359 qubits");
    }
    if (options.method != QFTMethod::Standard || options.periodExponent != 0) {
      return llvm::createStringError(
          std::errc::invalid_argument,
          "GHZ-input QFT requires the standard method and no period exponent");
    }
  }
  if (options.periodExponent > options.qubits ||
      options.periodExponent > QFTOptions::MAX_PERIOD_EXPONENT) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "QFT period exponent must be at most the qubit count and 1074");
  }
  if (options.method != QFTMethod::Standard &&
      options.method != QFTMethod::Semiclassical) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "unknown QFT method");
  }
  return QFT(options);
}

const QFTOptions& QFT::options() const noexcept { return options_; }

const Output& QFT::output() const noexcept { return output_; }

double QFT::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  if (options_.input == QFTInput::GHZ) {
    // At N/2 the Fourier amplitudes cancel exactly. Accumulate the distance
    // |2k/N - 1| from the low bits to preserve the neighboring small bins.
    // Below N/2, complementing the suffix and adding one gives N/2 - k.
    double distance = outcome.front() == '0' ? 1. : 0.;
    for (size_t i = outcome.size() - 1; i > 0; --i) {
      distance = 0.5 * (distance + (outcome[i] == outcome.front() ? 1. : 0.));
    }
    const auto amplitude = std::sin((std::numbers::pi / 2.) * distance);
    return std::ldexp(amplitude * amplitude,
                      1 - static_cast<int>(outcome.size()));
  }
  if (!std::ranges::all_of(outcome.substr(options_.periodExponent),
                           [](const char bit) { return bit == '0'; })) {
    return 0.;
  }
  return std::ldexp(1., -static_cast<int>(options_.periodExponent));
}

llvm::Expected<Evaluation> QFT::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts);
}

} // namespace mqt::bench
