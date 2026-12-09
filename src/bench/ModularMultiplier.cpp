/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/ModularMultiplier.hpp"

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {
namespace {

static_assert(ModularMultiplierOptions::MAX_BITS <
              static_cast<size_t>(std::numeric_limits<uint64_t>::digits));

[[nodiscard]] uint64_t multiplyModulo(const uint64_t multiplier,
                                      uint64_t multiplicand,
                                      const uint64_t modulus) {
  uint64_t result = 0;
  auto addend = multiplier;
  while (multiplicand != 0) {
    if ((multiplicand & uint64_t{1}) != 0) {
      result = (result + addend) % modulus;
    }
    addend = (addend + addend) % modulus;
    multiplicand >>= 1U;
  }
  return result;
}

} // namespace

ModularMultiplier::ModularMultiplier(ModularMultiplierOptions options)
    : options_(std::move(options)),
      output_{
          .name = "result",
          .width = (2U * options_.multiplier.size()) + 2U,
      } {}

llvm::Expected<ModularMultiplier>
ModularMultiplier::create(ModularMultiplierOptions options) {
  const auto width = options.multiplier.size();
  if (width < 2U || width > ModularMultiplierOptions::MAX_BITS) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "modular multiplier inputs must contain between 2 and "
        "63 bits");
  }
  if (options.modulus.size() != width) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "modular multiplier inputs must have equal widths");
  }
  const auto multiplier = detail::parseBinaryValue(options.multiplier);
  const auto modulus = detail::parseBinaryValue(options.modulus);
  if (!multiplier || !modulus) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "modular multiplier inputs must contain only '0' and "
        "'1'");
  }
  if (options.modulus.front() != '1') {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "modular multiplier modulus must be canonical");
  }
  if (*multiplier == 0 || *multiplier >= *modulus) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "modular multiplier multiplier must satisfy 0 < a < "
        "N");
  }
  if (options.multiplicand.size() != width ||
      options.multiplicand.find_first_not_of("01+") != std::string::npos ||
      std::string_view("01+").find(options.control) == std::string_view::npos) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "modular multiplier multiplicand must match the input width and "
        "multiplicand and control must contain only '0', '1', or '+'");
  }
  ModularMultiplier benchmark(std::move(options));
  if (benchmark.options_.control != '+' &&
      benchmark.options_.multiplicand.find('+') == std::string::npos) {
    const auto product =
        benchmark.options_.control == '0'
            ? uint64_t{0}
            : multiplyModulo(
                  *multiplier,
                  detail::parseBinaryValue(benchmark.options_.multiplicand)
                      .value(),
                  *modulus);
    benchmark.expectedResult_ =
        benchmark.options_.control + benchmark.options_.multiplicand +
        std::bitset<64>(product).to_string().substr(63U - width);
  }
  benchmark.multiplierValue_ = *multiplier;
  benchmark.modulusValue_ = *modulus;
  return benchmark;
}

const ModularMultiplierOptions& ModularMultiplier::options() const noexcept {
  return options_;
}

const Output& ModularMultiplier::output() const noexcept { return output_; }

const std::optional<std::string>&
ModularMultiplier::expectedResult() const noexcept {
  return expectedResult_;
}

double ModularMultiplier::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  const auto width = options_.multiplier.size();
  const auto control = outcome.front();
  const auto multiplicand = outcome.substr(1U, width);
  const auto accumulator = outcome.substr(width + 1U);
  if (options_.control != '+' && control != options_.control) {
    return 0.;
  }
  for (size_t i = 0; i < width; ++i) {
    if (options_.multiplicand[i] != '+' &&
        options_.multiplicand[i] != multiplicand[i]) {
      return 0.;
    }
  }
  const auto expected =
      control == '0'
          ? uint64_t{0}
          : multiplyModulo(multiplierValue_,
                           detail::parseBinaryValue(multiplicand).value(),
                           modulusValue_);
  if (detail::parseBinaryValue(accumulator).value() != expected) {
    return 0.;
  }
  return std::ldexp(
      1., -static_cast<int>(std::ranges::count(options_.multiplicand, '+') +
                            (options_.control == '+' ? 1 : 0)));
}

llvm::Expected<Evaluation>
ModularMultiplier::evaluate(const Counts& counts) const {
  size_t successShots = 0;
  auto result =
      detail::evaluate(counts, output_.width,
                       [&](const std::string_view outcome, const size_t count) {
                         const auto ideal = probability(outcome);
                         if (ideal > 0.) {
                           successShots += count;
                         }
                         return ideal;
                       });
  if (!result) {
    return result.takeError();
  }
  result->successProbability =
      static_cast<double>(successShots) / static_cast<double>(result->shots);
  return result;
}

} // namespace mqt::bench
