/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/GHZ.hpp"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/Support/Error.h"

namespace mqt::bench {

TEST(GenerateProgramTest, SamplesEveryGHZVariantAgainstReference) {
  for (const auto topology :
       {GHZTopology::Linear, GHZTopology::Star, GHZTopology::DynamicLinear}) {
    for (const auto basis : {GHZBasis::Z, GHZBasis::X}) {
      SCOPED_TRACE(static_cast<int>(topology));
      SCOPED_TRACE(static_cast<int>(basis));
      test::expectSamplingMatchesReference(llvm::cantFail(
          GHZ::create({.qubits = 3, .topology = topology, .basis = basis})));
    }
  }
}

TEST(GenerateProgramTest, KeepsLargestGHZStructured) {
  for (const auto topology :
       {GHZTopology::Linear, GHZTopology::Star, GHZTopology::DynamicLinear}) {
    auto program = generate(llvm::cantFail(GHZ::create({
        .qubits = GHZOptions::MAX_QUBITS,
        .topology = topology,
    })));
    ASSERT_TRUE(mlir::succeeded(program));
    EXPECT_LT(test::countOperations(program->module()), 100U);
    if (topology == GHZTopology::DynamicLinear) {
      EXPECT_GT(test::countOps<mlir::scf::IfOp>(program->module()), 0U);
    }
  }
}

} // namespace mqt::bench
