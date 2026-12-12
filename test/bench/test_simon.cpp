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
#include "bench/Simon.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <limits>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(Simon, SamplesUniformlyFromTheOrthogonalSubspace) {
  const auto simon = llvm::cantFail(Simon::create({.hiddenBitstring = "110"}));
  EXPECT_EQ(simon.output(), (Output{"result", 3}));
  EXPECT_DOUBLE_EQ(simon.probability("001"), 0.25);
  EXPECT_DOUBLE_EQ(simon.probability("100"), 0.);
  const auto evaluation = llvm::cantFail(
      simon.evaluate({{"000", 1}, {"001", 1}, {"110", 1}, {"111", 1}}));
  EXPECT_DOUBLE_EQ(evaluation.totalVariationDistance, 0.);
  EXPECT_FALSE(evaluation.successProbability.has_value());

  const auto oneBit = llvm::cantFail(Simon::create({.hiddenBitstring = "1"}));
  EXPECT_DOUBLE_EQ(oneBit.probability("0"), 1.);
  EXPECT_DOUBLE_EQ(oneBit.probability("1"), 0.);
}

TEST(Simon, RequiresANonzeroPeriodAndRepresentableProbabilities) {
  for (const auto* hidden : {"", "000", "10x"}) {
    test::expectError(Simon::create({.hiddenBitstring = hidden}),
                      std::errc::invalid_argument);
  }
  const std::string tooLong(SimonOptions::MAX_BITS + 1, '1');
  test::expectError(Simon::create({.hiddenBitstring = tooLong}),
                    std::errc::invalid_argument);
  const auto largest = llvm::cantFail(Simon::create(
      {.hiddenBitstring = std::string(SimonOptions::MAX_BITS, '1')}));
  EXPECT_EQ(largest.probability(std::string(SimonOptions::MAX_BITS, '0')),
            std::numeric_limits<double>::denorm_min());
}

} // namespace mqt::bench
