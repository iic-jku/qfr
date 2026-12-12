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
#include "bench/JSON.hpp"
#include "bench/QFT.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cmath>
#include <limits>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(QFT, UsesTheStandardMethodByDefault) {
  const auto benchmark =
      llvm::cantFail(QFT::create({.qubits = 3, .periodExponent = 1}));
  EXPECT_EQ(benchmark.options().method, QFTMethod::Standard);
  EXPECT_EQ(benchmark.output(), (Output{"result", 3}));
}

TEST(QFT, ValidatesTheConfiguredInstance) {
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  constexpr auto invalidMethod = static_cast<QFTMethod>(2);
  test::expectError(QFT::create({.qubits = 0, .periodExponent = 0}),
                    std::errc::invalid_argument);
  test::expectError(
      QFT::create({.qubits = QFTOptions::MAX_QUBITS + 1, .periodExponent = 0}),
      std::errc::invalid_argument);
  test::expectError(QFT::create({.qubits = 3, .periodExponent = 4}),
                    std::errc::invalid_argument);
  test::expectError(QFT::create({.qubits = 1075, .periodExponent = 1075}),
                    std::errc::invalid_argument);
  test::expectError(
      QFT::create({.qubits = 3, .periodExponent = 1, .method = invalidMethod}),
      std::errc::invalid_argument);
}

TEST(QFT, GivesTwoPeaksForPeriodTwo) {
  const auto benchmark =
      llvm::cantFail(QFT::create({.qubits = 3, .periodExponent = 1}));
  EXPECT_DOUBLE_EQ(benchmark.probability("000"), 0.5);
  EXPECT_DOUBLE_EQ(benchmark.probability("100"), 0.5);
  EXPECT_DOUBLE_EQ(benchmark.probability("010"), 0.);
}

TEST(QFT, GivesFourPeaksForPeriodFour) {
  const auto benchmark = llvm::cantFail(QFT::create(
      {.qubits = 4, .periodExponent = 2, .method = QFTMethod::Semiclassical}));
  for (const auto* outcome : {"0000", "0100", "1000", "1100"}) {
    EXPECT_DOUBLE_EQ(benchmark.probability(outcome), 0.25);
  }
  EXPECT_DOUBLE_EQ(benchmark.probability("0001"), 0.);

  const auto evaluation = llvm::cantFail(benchmark.evaluate(
      {{"0000", 25}, {"0100", 25}, {"1000", 25}, {"1100", 25}}));
  EXPECT_DOUBLE_EQ(evaluation.totalVariationDistance, 0.);
  EXPECT_DOUBLE_EQ(evaluation.squaredHellingerFidelity, 1.);
  EXPECT_FALSE(evaluation.successProbability);
}

TEST(QFT, GivesTheGHZInterferencePattern) {
  const auto qft = llvm::cantFail(QFT::create(QFTOptions::ghz(3)));
  EXPECT_DOUBLE_EQ(qft.probability("000"), 0.25);
  EXPECT_EQ(qft.probability("100"), 0.);
  EXPECT_NEAR(qft.probability("001"), (1. + std::sqrt(0.5)) / 8., 1e-15);
  EXPECT_NEAR(qft.probability("101"), (1. - std::sqrt(0.5)) / 8., 1e-15);
  EXPECT_DOUBLE_EQ(qft.probability("011"), qft.probability("101"));
}

TEST(QFT, ResolvesTheBinsNextToDestructiveInterference) {
  constexpr auto width = QFTOptions::MAX_GHZ_QUBITS;
  const auto benchmark = llvm::cantFail(QFT::create(QFTOptions::ghz(width)));
  auto above = std::string(width, '0');
  above.front() = '1';
  EXPECT_EQ(benchmark.probability(above), 0.);
  above.back() = '1';
  auto below = std::string(width, '1');
  below.front() = '0';
  EXPECT_EQ(benchmark.probability(above),
            2 * std::numeric_limits<double>::denorm_min());
  EXPECT_EQ(benchmark.probability(below), benchmark.probability(above));
  test::expectError(QFT::create(QFTOptions::ghz(width + 1)),
                    std::errc::invalid_argument);
}

TEST(QFT, ResolvesGHZInputSpecifications) {
  const auto benchmark = llvm::cantFail(qftFromInstanceSpecificationJSON(
      R"({"schema_version":1,"benchmark":"qft","parameters":{"qubits":3,"input":"ghz"}})"));
  EXPECT_EQ(benchmark.options().input, QFTInput::GHZ);
  EXPECT_EQ(caseId(benchmark),
            caseId(llvm::cantFail(QFT::create(QFTOptions::ghz(3)))));
  EXPECT_NE(
      caseId(benchmark),
      caseId(llvm::cantFail(QFT::create({.qubits = 3, .periodExponent = 0}))));
  for (
      const auto* json : {
          R"({"schema_version":1,"benchmark":"qft","parameters":{"qubits":3,"input":"ghz","period_exponent":0}})",
          R"({"schema_version":1,"benchmark":"qft","parameters":{"qubits":3,"input":"ghz","method":"semiclassical"}})",
          R"({"schema_version":1,"benchmark":"qft","parameters":{"qubits":3}})",
      }) {
    test::expectInvalidJSON(
        [&] { return qftFromInstanceSpecificationJSON(json); }, "$/parameters");
  }
}

TEST(QFT, RoundTripsJSON) {
  const auto defaults = llvm::cantFail(qftFromInstanceSpecificationJSON(
      R"({"schema_version":1,"benchmark":"qft","parameters":{"qubits":4,"period_exponent":2}})"));
  EXPECT_EQ(defaults.options().method, QFTMethod::Standard);
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"qft","parameters":{"method":"standard","period_exponent":2,"qubits":4},"schema_version":1})");

  const auto benchmark = llvm::cantFail(QFT::create(
      {.qubits = 4, .periodExponent = 2, .method = QFTMethod::Semiclassical}));
  const auto manifest = toManifestJSON(benchmark);
  EXPECT_EQ(toManifestJSON(llvm::cantFail(qftFromManifestJSON(manifest))),
            manifest);
  EXPECT_EQ(llvm::cantFail(benchmarkIdFromManifestJSON(manifest)), "qft");
}

TEST(QFT, UsesSemanticCaseIds) {
  EXPECT_NE(
      caseId(llvm::cantFail(QFT::create({.qubits = 3, .periodExponent = 1}))),
      caseId(
          llvm::cantFail(QFT::create({.qubits = 3,
                                      .periodExponent = 1,
                                      .method = QFTMethod::Semiclassical}))));
}

TEST(QFT, DescribesJSONSchema) {
  EXPECT_NE(
      llvm::cantFail(describeBenchmarkJSON("qft")).find("\"period_exponent\""),
      std::string::npos);
}

} // namespace mqt::bench
