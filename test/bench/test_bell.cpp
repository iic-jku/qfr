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

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <limits>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(Bell, MeasuresIndependentAdjacentPairs) {
  const auto bell = llvm::cantFail(Bell::create({.pairs = 2}));
  EXPECT_EQ(bell.output(), (Output{"result", 4}));
  EXPECT_DOUBLE_EQ(bell.probability("0011"), 0.25);
  EXPECT_DOUBLE_EQ(bell.probability("0110"), 0.);
  const auto evaluation = llvm::cantFail(
      bell.evaluate({{"0000", 1}, {"0011", 1}, {"1100", 1}, {"1111", 1}}));
  EXPECT_DOUBLE_EQ(evaluation.totalVariationDistance, 0.);
  EXPECT_FALSE(evaluation.successProbability.has_value());
}

TEST(Bell, LimitsPairsToRepresentableProbabilities) {
  test::expectError(Bell::create({.pairs = 0}), std::errc::invalid_argument);
  test::expectError(Bell::create({.pairs = BellOptions::MAX_PAIRS + 1}),
                    std::errc::invalid_argument);
  const auto bell =
      llvm::cantFail(Bell::create({.pairs = BellOptions::MAX_PAIRS}));
  EXPECT_EQ(bell.probability(std::string(2 * BellOptions::MAX_PAIRS, '1')),
            std::numeric_limits<double>::denorm_min());
}

} // namespace mqt::bench
