/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QFT.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

TEST(GenerateProgramTest, EmitsStandardQFTWithoutSwaps) {
  const auto benchmark =
      llvm::cantFail(QFT::create({.qubits = 4, .periodExponent = 2}));
  auto program = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(program));
  auto moduleOp = program->module();
  EXPECT_EQ(test::countOps<qc::SWAPOp>(moduleOp), 0U);
}

TEST(GenerateProgramTest, KeepsLargeQFTStructured) {
  for (const auto method : {QFTMethod::Standard, QFTMethod::Semiclassical}) {
    SCOPED_TRACE(static_cast<int>(method));
    auto program = generate(llvm::cantFail(
        QFT::create({.qubits = 1025, .periodExponent = 10, .method = method})));
    ASSERT_TRUE(mlir::succeeded(program));
    EXPECT_LT(test::countOperations(program->module()), 100U);
    program->module().walk([&](arith::ConstantOp op) {
      if (const auto value = dyn_cast<FloatAttr>(op.getValue())) {
        EXPECT_TRUE(std::isfinite(value.getValueAsDouble()));
      }
    });
  }
}

TEST(GenerateProgramTest, PreservesEntangledQFTAmplitudesInWireOrder) {
  constexpr size_t qubits = 3;
  constexpr size_t dimension = 1U << qubits;
  auto program =
      test::generateQCO(llvm::cantFail(QFT::create(QFTOptions::ghz(qubits))));
  ASSERT_TRUE(succeeded(program));
  auto package = llvm::cantFail(dd::Package::create(0));
  auto state = qco::simulateStatevector(
      mlir::mqt::getEntryPoint(program->module()), *package);
  ASSERT_TRUE(succeeded(state));
  for (size_t k = 0; k < dimension; ++k) {
    const auto angle =
        -2. * std::numbers::pi * static_cast<double>(k) / dimension;
    const auto expected =
        (1. + std::polar(1., angle)) / std::sqrt(2. * dimension);
    const auto actual = llvm::cantFail(dd::getValueByIndex(*state, k));
    EXPECT_NEAR(std::abs(actual - expected), 0., 1e-10) << k;
  }
}

TEST(GenerateProgramTest, SamplesQFTAgainstReference) {
  for (const auto method : {QFTMethod::Standard, QFTMethod::Semiclassical}) {
    SCOPED_TRACE(static_cast<int>(method));
    test::expectSamplingMatchesReference(llvm::cantFail(
        QFT::create({.qubits = 8, .periodExponent = 4, .method = method})));
  }
}

} // namespace mqt::bench
