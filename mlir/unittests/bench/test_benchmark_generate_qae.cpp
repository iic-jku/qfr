/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QAE.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <string>

namespace mqt::bench {

TEST(GenerateProgramTest, SamplesQAEStateBeforeAndAfterAmplification) {
  const QAEProblem problem{
      .goodStates = {"001", "100", "110"},
      .amplitude = 0.25,
  };
  test::expectSamplingMatchesReference(llvm::cantFail(
      QAE::create({.problem = problem, .method = QAEMethod::Iterative})));
  test::expectSamplingMatchesReference(llvm::cantFail(QAE::create({
      .problem = problem,
      .method = QAEMethod::MaximumLikelihood,
      .roundIndex = 0,
  })));
  const std::string wideState(100, '1');
  auto wide = test::generateQCO(llvm::cantFail(QAE::create({
      .problem = {.goodStates = {wideState}, .amplitude = 0.6},
      .method = QAEMethod::Iterative,
  })));
  ASSERT_TRUE(mlir::succeeded(wide));
  auto counts =
      mlir::qco::sample(mlir::mqt::getEntryPoint(wide->module()), 2048, 17);
  ASSERT_TRUE(mlir::succeeded(counts));
  EXPECT_NEAR(static_cast<double>((*counts)[wideState]) / 2048., 0.6, 0.08);
}

TEST(GenerateProgramTest, PreservesQAEGroverPowersInJeff) {
  auto benchmark = llvm::cantFail(QAE::create({
      .problem = {.goodStates = {"0"}, .amplitude = 0.6},
      .precision = QAEOptions::MAX_PRECISION,
  }));
  auto program = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(program));
  EXPECT_LT(test::countOperations(program->module()), 200U);
  test::expectJeffRoundTrip(std::move(*program));
}

} // namespace mqt::bench
