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

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <string>
#include <system_error>

namespace mqt::bench {

TEST(DJ, ReturnsTheMaskForConstantAndBalancedOracles) {
  const auto constant =
      llvm::cantFail(DJ::create({.mask = "000", .offset = true}));
  EXPECT_DOUBLE_EQ(constant.probability("000"), 1.);
  for (const bool offset : {false, true}) {
    const auto balanced =
        llvm::cantFail(DJ::create({.mask = "110", .offset = offset}));
    EXPECT_EQ(balanced.output(), (Output{"result", 3}));
    EXPECT_DOUBLE_EQ(balanced.probability("110"), 1.);
    EXPECT_DOUBLE_EQ(balanced.probability("000"), 0.);
    const auto evaluation =
        llvm::cantFail(balanced.evaluate({{"110", 3}, {"011", 1}}));
    EXPECT_EQ(evaluation.successProbability, 0.75);
    EXPECT_DOUBLE_EQ(evaluation.totalVariationDistance, 0.25);
  }
}

TEST(DJ, RejectsInvalidMasks) {
  test::expectError(DJ::create({.mask = ""}), std::errc::invalid_argument);
  test::expectError(DJ::create({.mask = "1x"}), std::errc::invalid_argument);
  test::expectError(
      DJ::create({.mask = std::string(DJOptions::MAX_BITS + 1, '0')}),
      std::errc::invalid_argument);
}

} // namespace mqt::bench
