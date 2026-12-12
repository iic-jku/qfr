/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Bell.hpp"
#include "bench/DJ.hpp"
#include "bench/GHZ.hpp"
#include "bench/JSON.hpp"
#include "bench/ModularMultiplier.hpp"
#include "bench/QAE.hpp"
#include "bench/QFTAdder.hpp"
#include "bench/QPE.hpp"
#include "bench/Shor.hpp"
#include "bench/Simon.hpp"
#include "bench/SuperdenseCoding.hpp"
#include "bench/WState.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <variant>

using mqt::test::value;

namespace mqt::bench {

using namespace mlir;

TEST(GenerateProgramTest, ResolvesInstanceMetadata) {
  const auto benchmark = llvm::cantFail(GHZ::create({.qubits = 3}));
  auto generated = generate(
      R"({"schema_version":1,"benchmark":"ghz","parameters":{"qubits":3}})");
  ASSERT_TRUE(mlir::succeeded(generated));
  EXPECT_EQ(generated->benchmarkId, "ghz");
  EXPECT_EQ(generated->caseId, caseId(benchmark));
  EXPECT_EQ(generated->manifestJSON, toManifestJSON(benchmark));
  EXPECT_EQ(
      llvm::cantFail(ghzFromManifestJSON(generated->manifestJSON)).output(),
      benchmark.output());
}

TEST(GenerateProgramTest, RejectsInvalidInstanceSpecifications) {
  for (
      const auto* specification : {
          R"({"schema_version":1,"benchmark":"ghz","parameters":{"qubits":0}})",
          R"({"schema_version":1,"benchmark":"unknown","parameters":{}})",
      }) {
    EXPECT_TRUE(mlir::failed(generate(specification)));
  }
}

template <class Benchmark>
static void expectReference(const Benchmark& benchmark, const Counts& counts) {
  EXPECT_LT(llvm::cantFail(benchmark.evaluate(counts)).totalVariationDistance,
            0.08);
}

static void expectReference(const Shor& benchmark, const Counts& counts) {
  const auto result = llvm::cantFail(benchmark.evaluate(counts));
  ASSERT_TRUE(result.factors);
  EXPECT_EQ(result.factors->first * result.factors->second,
            benchmark.options().number);
  for (const auto& [outcome, count] : counts) {
    EXPECT_TRUE(outcome == "00000000" || outcome == "01000000" ||
                outcome == "10000000" || outcome == "11000000");
  }
}

template <class Benchmark>
static void expectQIRSampling(const Benchmark& benchmark, QIRProgram qirProgram,
                              size_t shots) {
  const auto bitcode = std::move(qirProgram).intoBitcode();
  ASSERT_TRUE(mlir::succeeded(bitcode));
  ASSERT_FALSE(bitcode->empty());
  auto session = value(qir::JitSession::create(
      llvm::StringRef(reinterpret_cast<const char*>(bitcode->data()),
                      bitcode->size()),
      "benchmark-bitcode", qir::Execution::Sampling, 17));
  Counts recordedCounts;
  ASSERT_EQ(value(session->sampleCounts(shots, recordedCounts)), 0);
  Counts qirCounts;
  size_t recordedShots = 0;
  for (const auto& [outcome, count] : recordedCounts) {
    // QIR records bit zero first; benchmark evaluators use big-endian strings.
    qirCounts.emplace(std::string(outcome.rbegin(), outcome.rend()), count);
    recordedShots += count;
  }
  ASSERT_EQ(recordedShots, shots);
  expectReference(benchmark, qirCounts);
}

template <class Benchmark>
static void expectPortableExecution(const Benchmark& benchmark, size_t shots) {
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  auto compiled =
      runDefaultPipeline(CompilerInput{qc->copy()}, ProgramFormat::Jeff);
  MQT_ASSERT_SUCCESS(compiled);
  auto& jeff = std::get<JeffProgram>(*compiled);
  const auto bytes = jeff.toBytes();
  ASSERT_FALSE(bytes.empty());
  auto restored = JeffProgram::fromBytes(bytes);
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), shots, 17);
  ASSERT_TRUE(succeeded(counts));
  expectReference(benchmark, *counts);

  compiled = runDefaultPipeline(CompilerInput{std::move(*qc)},
                                ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(compiled);
  expectQIRSampling(benchmark, std::get<QIRProgram>(std::move(*compiled)),
                    shots);
}

TEST(GenerateProgramTest,
     SamplesIndependentBellPairsThroughJeffAndAdaptiveQIR) {
  expectPortableExecution(llvm::cantFail(Bell::create({.pairs = 2})), 2048);
}

TEST(GenerateProgramTest, DecodesConstantAndBalancedDeutschJozsaOracles) {
  expectPortableExecution(
      llvm::cantFail(DJ::create({.mask = "000", .offset = true})), 1);
  expectPortableExecution(llvm::cantFail(DJ::create({.mask = "011"})), 1);
}

TEST(GenerateProgramTest, DeutschJozsaOffsetChangesTheOraclePhase) {
  // For a zero mask the state is (-1)^offset |0>|->. Counts lose the sign.
  for (const bool offset : {false, true}) {
    SCOPED_TRACE(offset);
    auto program = test::generateQCO(
        llvm::cantFail(DJ::create({.mask = "0", .offset = offset})));
    ASSERT_TRUE(succeeded(program));
    auto package = llvm::cantFail(dd::Package::create(0));
    auto state = qco::simulateStatevector(
        mlir::mqt::getEntryPoint(program->module()), *package);
    ASSERT_TRUE(succeeded(state));
    const auto amplitude = llvm::cantFail(state->getValueByPath(2, "00"));
    EXPECT_NEAR(amplitude.real(), (offset ? -1. : 1.) / std::numbers::sqrt2,
                1e-10);
  }
}

TEST(GenerateProgramTest,
     SamplesSimonsOrthogonalSubspaceThroughJeffAndAdaptiveQIR) {
  expectPortableExecution(
      llvm::cantFail(Simon::create({.hiddenBitstring = "110"})), 2048);
}

TEST(GenerateProgramTest, SimonUsesLowestSetBitAsOracleControl) {
  auto program = test::generateQCO(
      llvm::cantFail(Simon::create({.hiddenBitstring = "110"})));
  ASSERT_TRUE(succeeded(program));
  auto package = llvm::cantFail(dd::Package::create(0));
  auto state = qco::simulateStatevector(
      mlir::mqt::getEntryPoint(program->module()), *package);
  ASSERT_TRUE(succeeded(state));
  // For s=110 the oracle clears output bit 1. With query 000, output 100
  // is possible and 010 is forbidden. Output wires occupy odd positions.
  EXPECT_NEAR(llvm::cantFail(dd::getValueByIndex(*state, 0b10'00'00)).real(),
              0.25, 1e-10);
  EXPECT_NEAR(llvm::cantFail(dd::getValueByIndex(*state, 0b00'10'00)).real(),
              0., 1e-10);
}

TEST(GenerateProgramTest, KeepsSimonsDecisionDiagramCompact) {
  const std::string hidden(10, '1');
  auto program = test::generateQCO(
      llvm::cantFail(Simon::create({.hiddenBitstring = hidden})));
  ASSERT_TRUE(succeeded(program));
  auto package = llvm::cantFail(dd::Package::create(0));
  auto state = qco::simulateStatevector(
      mlir::mqt::getEntryPoint(program->module()), *package);
  ASSERT_TRUE(succeeded(state));
  // Even a dense period needs only a few nodes per interleaved pair.
  EXPECT_LE(state->size(), 8 * hidden.size());
}

TEST(GenerateProgramTest, RecoversTwoBitAndMultipartiteSuperdenseMessages) {
  for (const auto* message : {"01", "1010", "0111"}) {
    SCOPED_TRACE(message);
    expectPortableExecution(
        llvm::cantFail(SuperdenseCoding::create({.message = message})), 1);
  }
}

TEST(GenerateProgramTest, KeepsPairAndBitstringCircuitsStructured) {
  const auto expectCompact = [](const auto& benchmark) {
    auto program = generate(benchmark);
    ASSERT_TRUE(mlir::succeeded(program));
    EXPECT_GT(test::countOps<scf::ForOp>(program->module()), 0U);
    EXPECT_LT(test::countOperations(program->module()), 100U);
  };
  std::string bits(512, '0');
  for (size_t index = 0; index < bits.size(); index += 2) {
    bits[index] = '1';
  }
  expectCompact(llvm::cantFail(Bell::create({.pairs = 256})));
  expectCompact(llvm::cantFail(DJ::create({.mask = bits})));
  expectCompact(llvm::cantFail(Simon::create({.hiddenBitstring = bits})));
  expectCompact(llvm::cantFail(SuperdenseCoding::create({.message = bits})));
}

TEST(GenerateProgramTest, ExecutesRuntimePhasesThroughJeffAndAdaptiveQIR) {
  for (auto method : {QPEMethod::Standard, QPEMethod::Iterative}) {
    for (auto phase : {
             llvm::cantFail(Phase::create(1, 3)),
             llvm::cantFail(Phase::create(
                 uint64_t{1} << 63U, std::numeric_limits<uint64_t>::max())),
         }) {
      SCOPED_TRACE(static_cast<int>(method));
      SCOPED_TRACE(phase.numerator());
      expectPortableExecution(
          llvm::cantFail(
              QPE::create({.precision = 3, .phase = phase, .method = method})),
          2048);
    }
  }
  expectPortableExecution(
      llvm::cantFail(QAE::create({
          .problem = {.goodStates = {"001", "100", "110"}, .amplitude = 0.25},
          .method = QAECanonical{.precision = 3},
      })),
      2048);
  expectPortableExecution(llvm::cantFail(QFTAdder::create({
                              .addend = "101",
                              .accumulator = "011",
                              .method = QFTAdderMethod::Constant,
                              .overflow = QFTAdderOverflow::Carry,
                          })),
                          2048);
  expectPortableExecution(llvm::cantFail(ModularMultiplier::create({
                              .multiplier = "011",
                              .modulus = "101",
                              .multiplicand = "+++",
                              .control = '+',
                          })),
                          2048);
  expectPortableExecution(llvm::cantFail(Shor::create({.number = 15})), 64);
}

template <class Benchmark>
static void expectOpenQASMRoundTrip(const Benchmark& benchmark, size_t shots) {
  SCOPED_TRACE(toManifestJSON(benchmark));
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  const bool hasLoop = test::countOps<scf::ForOp>(qc->module()) != 0;
  for (const bool optimize : {false, true}) {
    SCOPED_TRACE(optimize);
    FailureOr<OpenQASMProgram> qasm = failure();
    if (optimize) {
      auto compiled = runDefaultPipeline(CompilerInput{qc->copy()},
                                         ProgramFormat::OpenQASM3);
      MQT_ASSERT_SUCCESS(compiled);
      qasm = std::get<OpenQASMProgram>(std::move(*compiled));
    } else {
      qasm = qc->copy().intoOpenQASM3();
    }
    ASSERT_TRUE(mlir::succeeded(qasm));
    auto restored = QCProgram::fromOpenQASMString(qasm->source());
    MQT_ASSERT_SUCCESS(restored);
    if (hasLoop) {
      EXPECT_GT(test::countOps<scf::ForOp>(restored->module()), 0);
    }
    auto qco = std::move(*restored).intoQCO();
    ASSERT_TRUE(mlir::succeeded(qco));
    auto counts =
        qco::sample(mlir::mqt::getEntryPoint(qco->module()), shots, 17);
    ASSERT_TRUE(succeeded(counts));
    expectReference(benchmark, *counts);
  }
}

TEST(GenerateProgramTest,
     RoundTripsStructuredOpenQASMThroughBothCompilerPaths) {
  expectOpenQASMRoundTrip(
      llvm::cantFail(QPE::create({
          .precision = 8,
          .phase = llvm::cantFail(Phase::create(
              uint64_t{1} << 63U, std::numeric_limits<uint64_t>::max())),
      })),
      2048);
  expectOpenQASMRoundTrip(llvm::cantFail(QPE::create({
                              .precision = 8,
                              .phase = llvm::cantFail(Phase::create(3, 8)),
                              .method = QPEMethod::Iterative,
                          })),
                          2048);
  expectOpenQASMRoundTrip(llvm::cantFail(QFTAdder::create({
                              .addend = "101",
                              .accumulator = "011",
                              .method = QFTAdderMethod::Register,
                          })),
                          2048);
  expectOpenQASMRoundTrip(llvm::cantFail(Shor::create({.number = 15})), 64);
}

template <class Benchmark>
static void expectStaticTargetExecution(const Benchmark& benchmark) {
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  auto target =
      CompilerTarget::create(16, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted());
  MQT_ASSERT_SUCCESS(target);
  auto basePayload = PayloadSpecification::create(
      {.id = "qir", .version = "2.1", .profile = "base"});
  MQT_ASSERT_SUCCESS(basePayload);
  const TargetEnvironment baseTarget(*target, std::move(*basePayload));
  auto compiled = runDefaultPipeline(CompilerInput{qc->copy()}, baseTarget);
  MQT_ASSERT_SUCCESS(compiled);
  auto& qirProgram = std::get<QIRProgram>(*compiled);
  EXPECT_EQ(qirProgram.profile(), QIRProfile::Base);
  expectQIRSampling(benchmark, std::move(qirProgram), 2048);

  auto qasmPayload =
      PayloadSpecification::create({.id = "openqasm", .version = "3.1"});
  MQT_ASSERT_SUCCESS(qasmPayload);
  const TargetEnvironment qasmTarget(*target, std::move(*qasmPayload));
  compiled = runDefaultPipeline(CompilerInput{std::move(*qc)}, qasmTarget);
  MQT_ASSERT_SUCCESS(compiled);
  auto restored = QCProgram::fromOpenQASMString(
      std::get<OpenQASMProgram>(*compiled).source());
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto sampled = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 2048, 17);
  ASSERT_TRUE(succeeded(sampled));
  expectReference(benchmark, *sampled);
}

TEST(GenerateProgramTest, CompilesRuntimePhasesForStaticTargets) {
  expectStaticTargetExecution(llvm::cantFail(QPE::create(
      {.precision = 3, .phase = llvm::cantFail(Phase::create(1, 3))})));
  expectStaticTargetExecution(llvm::cantFail(QFTAdder::create({
      .addend = "101",
      .accumulator = "011",
      .method = QFTAdderMethod::Constant,
      .overflow = QFTAdderOverflow::Carry,
  })));
  expectStaticTargetExecution(llvm::cantFail(ModularMultiplier::create({
      .multiplier = "011",
      .modulus = "101",
      .multiplicand = "+++",
      .control = '+',
  })));
}

TEST(GenerateProgramTest, RoundTripsWStateThroughOpenQASM) {
  const auto benchmark = llvm::cantFail(WState::create({.qubits = 3}));
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  auto qasm = std::move(*qc).intoOpenQASM3();
  ASSERT_TRUE(mlir::succeeded(qasm));
  auto restored = QCProgram::fromOpenQASMString(qasm->source());
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 2048, 17);
  ASSERT_TRUE(succeeded(counts));
  expectReference(benchmark, *counts);
}

} // namespace mqt::bench
