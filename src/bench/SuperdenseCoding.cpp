/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/SuperdenseCoding.hpp"

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {

SuperdenseCoding::SuperdenseCoding(SuperdenseCodingOptions options)
    : options_(std::move(options)),
      output_{.name = "result", .width = options_.message.size()} {}

llvm::Expected<SuperdenseCoding>
SuperdenseCoding::create(SuperdenseCodingOptions options) {
  const auto width = options.message.size();
  if (width < 2 || width > SuperdenseCodingOptions::MAX_BITS) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "superdense coding requires a message of width 2 through 1000000");
  }
  if (auto error = detail::validateOutcome(options.message, width)) {
    return error;
  }
  return SuperdenseCoding(std::move(options));
}

const SuperdenseCodingOptions& SuperdenseCoding::options() const noexcept {
  return options_;
}

const Output& SuperdenseCoding::output() const noexcept { return output_; }

double SuperdenseCoding::probability(std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return outcome == options_.message ? 1. : 0.;
}

llvm::Expected<Evaluation>
SuperdenseCoding::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, options_.message);
}

} // namespace mqt::bench
