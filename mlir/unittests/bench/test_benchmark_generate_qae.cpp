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
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <string>
#include <utility>

namespace mqt::bench {

TEST(GenerateProgramTest, SamplesQAEStateBeforeAndAfterAmplification) {
  const QAEProblem problem{
      .goodStates = {"001", "100", "110"},
      .amplitude = 0.25,
  };
  test::expectSamplingMatchesReference(llvm::cantFail(QAE::create({
      .problem = problem,
      .method = QAEIterative{},
  })));
  test::expectSamplingMatchesReference(llvm::cantFail(QAE::create({
      .problem = problem,
      .method = QAEMaximumLikelihood{.roundIndex = 1},
  })));
}

TEST(GenerateProgramTest, PreparesWideQAEStateWithLinearMaskSize) {
  const std::string wideState(100, '0');
  auto pairedState = wideState;
  pairedState.back() = '1';
  auto program = generate(llvm::cantFail(QAE::create({
      .problem = {.goodStates = {wideState, pairedState}, .amplitude = 0.6},
      .method = QAEIterative{},
  })));
  ASSERT_TRUE(mlir::succeeded(program));
  EXPECT_LE(test::countOps<mlir::qc::XOp>(program->module()),
            2 * wideState.size());
  auto wide = std::move(*program).intoQCO();
  ASSERT_TRUE(mlir::succeeded(wide));
  auto counts =
      mlir::qco::sample(mlir::mqt::getEntryPoint(wide->module()), 2048, 17);
  ASSERT_TRUE(mlir::succeeded(counts));
  const auto good = (*counts)[wideState] + (*counts)[pairedState];
  EXPECT_NEAR(static_cast<double>(good) / 2048., 0.6, 0.08);
}

TEST(GenerateProgramTest, SamplesSingletonQAEWithLocalStatePreparation) {
  const QAEProblem problem{.goodStates = {"10101"}, .amplitude = 0.37};
  const auto initial = llvm::cantFail(
      QAE::create({.problem = problem, .method = QAEIterative{}}));
  auto program = generate(initial);
  ASSERT_TRUE(mlir::succeeded(program));
  program->module().walk([](mlir::qc::CtrlOp op) {
    EXPECT_EQ(op.getNumControls(), 1U);
    EXPECT_EQ(op.getTargets().size(), 1U);
  });
  test::expectSamplingMatchesReference(initial);
  test::expectSamplingMatchesReference(llvm::cantFail(QAE::create({
      .problem = problem,
      .method = QAEIterative{.iterations = 2},
  })));
  test::expectSamplingMatchesReference(llvm::cantFail(QAE::create({
      .problem = problem,
      .method = QAECanonical{.precision = 4},
  })));
}

TEST(GenerateProgramTest, PreservesQAEGroverPowersInJeff) {
  auto benchmark = llvm::cantFail(QAE::create({
      .problem = {.goodStates = {"0"}, .amplitude = 0.6},
      .method = QAECanonical{.precision = QAEOptions::MAX_PRECISION},
  }));
  auto program = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(program));
  EXPECT_LT(test::countOperations(program->module()), 200U);
  test::expectJeffRoundTrip(std::move(*program));
}

} // namespace mqt::bench
