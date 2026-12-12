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
#include "bench/SuperdenseCoding.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <string>
#include <system_error>

namespace mqt::bench {

TEST(SuperdenseCoding, ScoresTheDecodedMessageInBigEndianOrder) {
  const auto benchmark =
      llvm::cantFail(SuperdenseCoding::create({.message = "001"}));
  EXPECT_EQ(benchmark.output(), (Output{"result", 3}));
  EXPECT_DOUBLE_EQ(benchmark.probability("001"), 1.);
  EXPECT_DOUBLE_EQ(benchmark.probability("100"), 0.);
  const auto evaluation =
      llvm::cantFail(benchmark.evaluate({{"001", 1}, {"100", 3}}));
  EXPECT_EQ(evaluation.successProbability, 0.25);
  EXPECT_DOUBLE_EQ(evaluation.totalVariationDistance, 0.75);
}

TEST(SuperdenseCoding, RequiresAtLeastTwoBinaryDigits) {
  test::expectError(SuperdenseCoding::create({.message = "1"}),
                    std::errc::invalid_argument);
  test::expectError(SuperdenseCoding::create({.message = "0x"}),
                    std::errc::invalid_argument);
  test::expectError(
      SuperdenseCoding::create(
          {.message = std::string(SuperdenseCodingOptions::MAX_BITS + 1, '1')}),
      std::errc::invalid_argument);
  const auto pair = llvm::cantFail(SuperdenseCoding::create({.message = "10"}));
  EXPECT_DOUBLE_EQ(pair.probability("10"), 1.);
}

} // namespace mqt::bench
