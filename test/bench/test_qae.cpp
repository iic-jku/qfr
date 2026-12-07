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
#include "bench/QAE.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mqt::bench {
namespace {

QAEProblem problem() { return {.goodStates = {"10", "01"}, .amplitude = 0.25}; }

QAE makeRound(size_t index, QAEProblem preparation = problem()) {
  return llvm::cantFail(QAE::create({
      .problem = std::move(preparation),
      .method = QAEMaximumLikelihood{.roundIndex = index},
  }));
}

} // namespace

TEST(QAE, ScoresBothGroverEigenphasesAndAmplifiedData) {
  const auto phase = llvm::cantFail(QAE::create(
      {.problem = problem(), .method = QAECanonical{.precision = 2}}));
  EXPECT_NEAR(phase.probability("00"), 3. / 16., 1e-14);
  EXPECT_NEAR(phase.probability("01"), 3. / 8., 1e-14);
  EXPECT_NEAR(phase.probability("10"), 1. / 16., 1e-14);
  EXPECT_NEAR(phase.probability("11"), 3. / 8., 1e-14);
  // An off-grid peak close to bin 1 splits its mass between conjugate bins.
  const auto nearBin = llvm::cantFail(QAE::create({
      .problem = {.goodStates = {"0"}, .amplitude = 0.038060233744357005},
      .method = QAECanonical{.precision = 4},
  }));
  EXPECT_NEAR(nearBin.probability("0001"), 0.5, 1e-14);
  EXPECT_DOUBLE_EQ(nearBin.probability("1111"), nearBin.probability("0001"));
  // A single query bit measures a Bernoulli variable with probability a.
  const auto tiny = llvm::cantFail(QAE::create({
      .problem = {.goodStates = {"0"}, .amplitude = 1e-34},
      .method = QAECanonical{.precision = 1},
  }));
  EXPECT_NEAR(tiny.probability("1"), 1e-34, 1e-49);
  const auto amplified = llvm::cantFail(QAE::create({
      .problem = problem(),
      .method = QAEMaximumLikelihood{.roundIndex = 1},
  }));
  EXPECT_NEAR(amplified.probability("01"), 0.5, 1e-14);
  const auto scores =
      llvm::cantFail(amplified.evaluate({{"01", 17}, {"10", 17}}));
  EXPECT_NEAR(scores.totalVariationDistance, 0., 1e-14);
  EXPECT_FALSE(scores.estimate);
  for (const auto amplitude : {0., 1.}) {
    const auto exact = llvm::cantFail(QAE::create({
        .problem = {.goodStates = {"0"}, .amplitude = amplitude},
        .method = QAECanonical{.precision = 3},
    }));
    EXPECT_DOUBLE_EQ(exact.probability(amplitude == 0. ? "000" : "100"), 1.);
  }
}

TEST(QAE, CanonicalizesTheGoodSetAndDistinguishesExperimentPowers) {
  const auto parsed = llvm::cantFail(qaeFromInstanceSpecificationJSON(
      R"({"schema_version":1,"benchmark":"qae","parameters":{"iterations":0,"good_states":["10","01"],"amplitude":0.25}})"));
  test::expectInvalidJSON(
      [] {
        return qaeFromInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"qae","parameters":{"precision":2,"iterations":0,"good_states":["1"],"amplitude":0.25}})");
      },
      "unknown key");
  const auto sorted = llvm::cantFail(QAE::create({
      .problem = {.goodStates = {"01", "10"}, .amplitude = 0.25},
      .method = QAEIterative{},
  }));
  EXPECT_EQ(caseId(parsed), caseId(sorted));
  const auto oneIteration = llvm::cantFail(QAE::create({
      .problem = problem(),
      .method = QAEIterative{.iterations = 1},
  }));
  EXPECT_NE(caseId(parsed), caseId(oneIteration));
  EXPECT_NE(caseId(makeRound(1)), caseId(oneIteration));
  EXPECT_EQ(toManifestJSON(
                llvm::cantFail(qaeFromManifestJSON(toManifestJSON(parsed)))),
            toManifestJSON(sorted));
}

TEST(QAE, RejectsInvalidProblemsAndRoundParameters) {
  for (const auto& states : std::vector<std::vector<std::string>>{
           {},
           {""},
           {"1", "00"},
           {"x"},
           {"01", "01"},
           {"0", "1"},
           {std::string(QAEProblem::MAX_QUBITS + 1, '0')},
       }) {
    test::expectError(QAE::create({
                          .problem = {.goodStates = states, .amplitude = 0.4},
                          .method = QAECanonical{.precision = 1},
                      }),
                      std::errc::invalid_argument);
  }
  for (const auto amplitude :
       {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
    test::expectError(
        QAE::create({
            .problem = {.goodStates = {"0"}, .amplitude = amplitude},
            .method = QAECanonical{.precision = 1},
        }),
        std::errc::invalid_argument);
  }
  for (const auto precision : {0U, 32U}) {
    test::expectError(QAE::create({
                          .problem = problem(),
                          .method = QAECanonical{.precision = precision},
                      }),
                      std::errc::invalid_argument);
  }
  test::expectError(
      QAE::create({
          .problem = problem(),
          .method =
              QAEMaximumLikelihood{.roundIndex = QAEOptions::MAX_ROUND + 1},
      }),
      std::errc::invalid_argument);
  test::expectError(
      QAE::create({
          .problem = problem(),
          .method = QAEIterative{.iterations = QAEOptions::MAX_ITERATIONS + 1},
      }),
      std::errc::invalid_argument);
}

TEST(QAE, ScoresSparseWideStates) {
  const std::string good(QAEProblem::MAX_QUBITS, '1');
  const auto round = llvm::cantFail(QAE::create({
      .problem = {.goodStates = {good}, .amplitude = 0.25},
      .method = QAEIterative{},
  }));
  EXPECT_DOUBLE_EQ(round.probability(good), 0.25);
  EXPECT_DOUBLE_EQ(round.probability(std::string(good.size(), '0')),
                   std::ldexp(0.75, -static_cast<int>(good.size())));
}

TEST(QAE, EstimatesFromMeasurementCounts) {
  const auto phase = llvm::cantFail(QAE::create(
      {.problem = problem(), .method = QAECanonical{.precision = 3}}));
  const auto estimate =
      llvm::cantFail(phase.evaluate({{"001", 5}, {"111", 5}, {"100", 9}}))
          .estimate;
  ASSERT_TRUE(estimate);
  EXPECT_NEAR(*estimate, (2. - std::sqrt(2.)) / 4., 1e-14);
  const auto base = makeRound(0);
  EXPECT_EQ(base.groverIterations(), 0U);
  EXPECT_EQ(makeRound(1).groverIterations(), 1U);
  EXPECT_EQ(makeRound(2).groverIterations(), 2U);
  EXPECT_EQ(makeRound(QAEOptions::MAX_ROUND).groverIterations(),
            size_t{1} << 30U);
  EXPECT_DOUBLE_EQ(llvm::cantFail(QAE::estimateMaximumLikelihood(
                       {{base, {{"01", 1}, {"00", 3}}}})),
                   0.25);
  // Supply data for a different probability to detect use of the preparation
  // parameter.
  constexpr double measured = 0.78;
  const auto countsAt = [&](size_t power) {
    const auto angle = ((2. * static_cast<double>(power)) + 1.) *
                       std::asin(std::sqrt(measured));
    const auto good =
        static_cast<size_t>(std::round(4096. * std::pow(std::sin(angle), 2)));
    return Counts{
        {"01", good / 2},
        {"10", good - (good / 2)},
        {"00", 4096 - good},
    };
  };
  EXPECT_NEAR(llvm::cantFail(QAE::estimateMaximumLikelihood(
                  {{makeRound(2), countsAt(2)},
                   {base, countsAt(0)},
                   {makeRound(1), countsAt(1)}})),
              measured, 1e-4);
  auto estimation =
      llvm::cantFail(IQAEEstimation::create(problem(), 0.001, 0.99, 50));
  size_t lastPower = 0;
  ASSERT_EQ(estimation.nextRound()->groverIterations(), 0U);
  while (const auto round = estimation.nextRound()) {
    lastPower = *round->groverIterations();
    llvm::cantFail(estimation.observe(countsAt(lastPower)));
  }
  EXPECT_GT(lastPower, 0U);
  const auto [low, high] = estimation.interval();
  EXPECT_LE(low, measured);
  EXPECT_GE(high, measured);
  EXPECT_LE(high - low, 0.002);
}

TEST(QAE, ReportsExhaustedBudgetAndInvalidCounts) {
  auto estimation =
      llvm::cantFail(IQAEEstimation::create(problem(), 0.01, 0.95, 1));
  test::expectError(estimation.observe({{"1", 1}}),
                    std::errc::invalid_argument);
  EXPECT_TRUE(estimation.nextRound());
  test::expectError(estimation.observe({{"01", 1}}),
                    std::errc::result_out_of_range);
  EXPECT_FALSE(estimation.nextRound());
  auto disjoint =
      llvm::cantFail(IQAEEstimation::create(problem(), 1e-7, 0.95, 2));
  llvm::cantFail(disjoint.observe({{"01", 4096}}));
  test::expectError(disjoint.observe({{"00", 4096}}),
                    std::errc::invalid_argument);
  EXPECT_FALSE(disjoint.nextRound());
  test::expectError(
      QAE::estimateMaximumLikelihood({{makeRound(0), {{"1", 1}}}}),
      std::errc::invalid_argument);
}

TEST(QAE, ResolvesEstimatesFromLargeBalancedCounts) {
  // Both likelihood terms attain their maximum at 1/2. Even the two-shot
  // batch distinguishes this from the other peaks of the large batch.
  constexpr size_t half = size_t{1}
                          << (std::numeric_limits<size_t>::digits - 5U);
  const Counts balanced{{"01", half}, {"00", half}};
  EXPECT_NEAR(
      llvm::cantFail(QAE::estimateMaximumLikelihood(
          {{makeRound(1), balanced}, {makeRound(0), {{"01", 1}, {"00", 1}}}})),
      0.5, 1e-14);

  // At every odd Grover frequency the ideal proportions remain equal.
  auto estimation =
      llvm::cantFail(IQAEEstimation::create(problem(), 1e-9, 0.95, 8));
  while (estimation.nextRound()) {
    llvm::cantFail(estimation.observe(balanced));
  }
  const auto [low, high] = estimation.interval();
  EXPECT_LT(low, 0.5);
  EXPECT_GT(high, 0.5);
  EXPECT_LE(high - low, 2e-9);
}

TEST(QAE, LikelihoodFitRequiresConsecutiveRoundsOfTheSameProblem) {
  const Counts counts{{"01", 1}};
  const auto iterative = llvm::cantFail(
      QAE::create({.problem = problem(), .method = QAEIterative{}}));
  test::expectError(QAE::estimateMaximumLikelihood({{iterative, counts}}),
                    std::errc::invalid_argument);
  const auto first = makeRound(0);
  test::expectError(QAE::estimateMaximumLikelihood({}),
                    std::errc::invalid_argument);
  test::expectError(
      QAE::estimateMaximumLikelihood({{first, counts}, {first, counts}}),
      std::errc::invalid_argument);
  test::expectError(
      QAE::estimateMaximumLikelihood({{first, counts}, {makeRound(2), counts}}),
      std::errc::invalid_argument);
  for (auto other : {
           QAEProblem{.goodStates = {"01"}, .amplitude = 0.25},
           QAEProblem{.goodStates = {"10", "01"}, .amplitude = 0.5},
       }) {
    test::expectError(
        QAE::estimateMaximumLikelihood(
            {{first, counts}, {makeRound(1, std::move(other)), counts}}),
        std::errc::invalid_argument);
  }
}

} // namespace mqt::bench
