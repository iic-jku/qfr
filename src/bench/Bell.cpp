/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Bell.hpp"

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <system_error>

namespace mqt::bench {

Bell::Bell(BellOptions options)
    : options_(options),
      output_{.name = "result", .width = 2 * options_.pairs} {}

llvm::Expected<Bell> Bell::create(BellOptions options) {
  if (options.pairs == 0 || options.pairs > BellOptions::MAX_PAIRS) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "Bell pairs must be between 1 and 1074");
  }
  return Bell(options);
}

const BellOptions& Bell::options() const noexcept { return options_; }

const Output& Bell::output() const noexcept { return output_; }

double Bell::probability(std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  for (size_t i = 0; i < outcome.size(); i += 2) {
    if (outcome[i] != outcome[i + 1]) {
      return 0.;
    }
  }
  return std::ldexp(1., -static_cast<int>(options_.pairs));
}

llvm::Expected<Evaluation> Bell::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts);
}

} // namespace mqt::bench
