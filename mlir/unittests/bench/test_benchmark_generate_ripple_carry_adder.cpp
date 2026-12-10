/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/JSON.hpp"
#include "bench/RippleCarryAdder.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <array>
#include <cstddef>
#include <string>

namespace mqt::bench {

TEST(GenerateProgramTest, KeepsRippleCarryPropagationInStructuredLoops) {
  for (const auto method :
       {RippleCarryAdderMethod::CDKM, RippleCarryAdderMethod::VBE}) {
    const auto generateAdder = [method](size_t width) {
      std::string mixed(width, '0');
      for (size_t i = 1; i < width; i += 2) {
        mixed[i] = '1';
      }
      return generate(llvm::cantFail(RippleCarryAdder::create({
          .addend = mixed,
          .accumulator = mixed,
          .method = method,
      })));
    };
    auto small = generateAdder(64);
    auto wide = generateAdder(1024);
    ASSERT_TRUE(mlir::succeeded(small));
    ASSERT_TRUE(mlir::succeeded(wide));
    EXPECT_GT(test::countOps<mlir::scf::ForOp>(wide->module()), 0U);
    EXPECT_EQ(test::countOperations(wide->module()),
              test::countOperations(small->module()));
  }
}

TEST(GenerateProgramTest, RippleCarryAdderRestoresInputsAndWorkspace) {
  for (const auto method :
       {RippleCarryAdderMethod::CDKM, RippleCarryAdderMethod::VBE}) {
    for (const auto kind : {
             RippleCarryAdderKind::Full,
             RippleCarryAdderKind::Half,
             RippleCarryAdderKind::Fixed,
         }) {
      const bool full = kind == RippleCarryAdderKind::Full;
      for (const bool carryIn : {false, true}) {
        if (carryIn && !full) {
          continue;
        }
        for (const auto& [width, a, b] : {
                 std::array<size_t, 3>{1, 1, 1},
                 {2, 2, 1},
                 {3, 3, 5},
                 {3, 5, 2},
             }) {
          const auto benchmark = llvm::cantFail(RippleCarryAdder::create({
              .addend = dd::intToBinaryString(a, width),
              .accumulator = dd::intToBinaryString(b, width),
              .method = method,
              .kind = kind,
              .carryIn = carryIn,
          }));
          SCOPED_TRACE(toInstanceSpecificationJSON(benchmark));
          auto program = test::generateQCO(benchmark);
          ASSERT_TRUE(mlir::succeeded(program));
          auto package = llvm::cantFail(dd::Package::create(0));
          auto state = mlir::qco::simulateStatevector(
              mlir::mqt::getEntryPoint(program->module()), *package);
          ASSERT_TRUE(mlir::succeeded(state));

          auto sum = a + b + static_cast<size_t>(carryIn);
          if (kind == RippleCarryAdderKind::Fixed) {
            sum %= size_t{1} << width;
          }
          // In increasing wire order: optional cin, a, b, optional cout,
          // helpers.
          const auto expected = (sum << (width + static_cast<size_t>(full))) |
                                (a << static_cast<size_t>(full)) |
                                static_cast<size_t>(carryIn);
          EXPECT_NEAR(
              llvm::cantFail(dd::getValueByIndex(*state, expected)).real(), 1.,
              1e-12);
        }
      }
    }
  }
}

} // namespace mqt::bench
