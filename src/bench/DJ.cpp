/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/DJ.hpp"

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {

DJ::DJ(DJOptions options)
    : options_(std::move(options)),
      output_{.name = "result", .width = options_.mask.size()} {}

llvm::Expected<DJ> DJ::create(DJOptions options) {
  const auto width = options.mask.size();
  if (width == 0 || width > DJOptions::MAX_BITS) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "Deutsch-Jozsa requires a mask of width 1 through 1000000");
  }
  if (auto error = detail::validateOutcome(options.mask, width)) {
    return error;
  }
  return DJ(std::move(options));
}

const DJOptions& DJ::options() const noexcept { return options_; }

const Output& DJ::output() const noexcept { return output_; }

double DJ::probability(std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return outcome == options_.mask ? 1. : 0.;
}

llvm::Expected<Evaluation> DJ::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, options_.mask);
}

} // namespace mqt::bench
