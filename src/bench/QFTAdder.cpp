/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QFTAdder.hpp"

#include "bench/Evaluation.hpp"

#include "AdderUtils.hpp"
#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {

QFTAdder::QFTAdder(QFTAdderOptions options)
    : options_(std::move(options)), output_{.name = "result", .width = 0} {}

llvm::Expected<QFTAdder> QFTAdder::create(QFTAdderOptions options) {
  if (options.method != QFTAdderMethod::Register &&
      options.method != QFTAdderMethod::Constant) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "QFT adder method must be register or constant");
  }
  if (options.overflow != QFTAdderOverflow::Wrap &&
      options.overflow != QFTAdderOverflow::Carry) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "QFT adder overflow must be wrap or carry");
  }
  const auto width = options.addend.size();
  const auto carry = options.overflow == QFTAdderOverflow::Carry;
  if (width == 0 ||
      width > QFTAdderOptions::MAX_QUBITS - static_cast<size_t>(carry) ||
      options.accumulator.size() != width) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "QFT adder operands must have equal nonzero "
                                   "width, with at most 1024 sum bits");
  }
  const auto isRegister = options.method == QFTAdderMethod::Register;
  if (options.addend.find_first_not_of(isRegister ? "01+" : "01") !=
          std::string::npos ||
      options.accumulator.find_first_not_of("01") != std::string::npos) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "QFT adder operands must be binary; only "
                                   "register addends may contain '+'");
  }
  QFTAdder benchmark(std::move(options));
  benchmark.output_.width =
      width + static_cast<size_t>(carry) + (isRegister ? width : 0U);
  if (benchmark.options_.addend.find('+') == std::string::npos) {
    benchmark.expectedResult_ =
        (isRegister ? benchmark.options_.addend : std::string{}) +
        detail::sumBits(benchmark.options_.addend,
                        benchmark.options_.accumulator, carry);
  }
  return benchmark;
}

const QFTAdderOptions& QFTAdder::options() const noexcept { return options_; }

const Output& QFTAdder::output() const noexcept { return output_; }

const std::optional<std::string>& QFTAdder::expectedResult() const noexcept {
  return expectedResult_;
}

double QFTAdder::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  if (expectedResult_) {
    return outcome == *expectedResult_ ? 1. : 0.;
  }
  const auto addend = outcome.substr(0, options_.addend.size());
  for (size_t i = 0; i < addend.size(); ++i) {
    if (options_.addend[i] != '+' && options_.addend[i] != addend[i]) {
      return 0.;
    }
  }
  if (outcome.substr(addend.size()) !=
      detail::sumBits(addend, options_.accumulator,
                      options_.overflow == QFTAdderOverflow::Carry)) {
    return 0.;
  }
  return std::ldexp(
      1., -static_cast<int>(std::ranges::count(options_.addend, '+')));
}

llvm::Expected<Evaluation> QFTAdder::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, expectedResult_);
}

} // namespace mqt::bench
