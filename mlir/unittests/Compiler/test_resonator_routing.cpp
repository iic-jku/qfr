/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Support/Passes.h"

#include "gtest/gtest.h"

#include "mlir/IR/Verifier.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace mlir;

namespace {

using Interactions = std::multiset<std::pair<llvm::StringRef, llvm::StringRef>>;

struct Scenario {
  const char* name;
  std::vector<int64_t> qubits;
  std::vector<std::vector<int64_t>> moves;
  std::vector<std::vector<int64_t>> czs;
  const char* source;
  size_t expectedMoves = 2;
  bool reversed = false;
  size_t expectedCZs = 1;
  Interactions expectedInteractions;
};

constexpr const char* BELL_SOURCE =
    "OPENQASM 3; include \"stdgates.inc\"; qubit[2] q; bit[2] c; "
    "h q[0]; h q[1]; cz q[0],q[1]; c=measure q;";
constexpr const char* EARLY_MEASUREMENT_SOURCE =
    "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit[3] c; "
    "h q[0]; c[0]=measure q[0]; h q[1]; h q[2]; cz q[1],q[2]; "
    "c[1]=measure q[1]; c[2]=measure q[2];";

// Reserving QB1 for the end of the first patch lets it stay in the resonator
// through the rotation and the final CZ. Choosing QB1 first by degree leaves
// the CZ between QB3 and QB4 to run before QB1 can be loaded again.
const Scenario PATCH_BRIDGE{
    "PatchBridge",
    {5, 17, 19, 23},
    {{5, 2}, {17, 2}, {19, 2}, {23, 2}},
    {{2, 5}, {2, 17}, {2, 19}, {2, 23}},
    "OPENQASM 3; bit[4] c; cz $5,$17; cz $5,$19; cz $5,$23; "
    "cz $19,$23; r(1,0) $19; cz $5,$19; "
    "c[0]=measure $5; c[1]=measure $17; c[2]=measure $19; "
    "c[3]=measure $23;",
    4,
    true,
    5,
    {
        {"QB1", "QB2"},
        {"QB1", "QB3"},
        {"QB1", "QB4"},
        {"QB3", "QB4"},
        {"QB1", "QB3"},
    },
};

const std::vector<Scenario> SCENARIOS{
    {"Star", {5, 17}, {{5, 2}, {17, 2}}, {{5, 2}, {17, 2}}, BELL_SOURCE},
    {
        "Reversed",
        {5, 17},
        {{5, 2}, {17, 2}},
        {{2, 5}, {2, 17}},
        BELL_SOURCE,
        2,
        true,
    },
    {"SingleMove", {5, 17}, {{5, 2}}, {{5, 2}, {17, 2}}, BELL_SOURCE},
    // The first two CZs can share QB1 on CR. The route through CR2 keeps
    // multi-resonator targets on the per-CZ lowering path.
    {
        "TwoResonators",
        {5, 17, 19, 23},
        {{5, 2}, {17, 2}, {19, 2}, {19, 3}},
        {{5, 2}, {17, 2}, {19, 2}, {23, 3}},
        "OPENQASM 3; bit[4] c; cz $5,$17; cz $5,$19; cz $19,$23; "
        "c[0]=measure $5; c[1]=measure $17; c[2]=measure $19; "
        "c[3]=measure $23;",
        6,
        false,
        3,
        {{"QB1", "QB2"}, {"QB1", "QB3"}, {"QB3", "QB4"}},
    },
    {
        "Swap",
        {5, 17},
        {{5, 2}, {17, 2}},
        {{5, 2}, {17, 2}},
        "OPENQASM 3; include \"stdgates.inc\"; bit[2] c; h $5; swap $5,$17; "
        "c[0]=measure $5; c[1]=measure $17;",
        6,
        false,
        3,
    },
    {
        "EarlyMeasurement",
        {5, 17, 19},
        {{5, 2}, {17, 3}},
        {{17, 2}, {19, 3}},
        EARLY_MEASUREMENT_SOURCE,
    },
    {
        "Isolated",
        {5, 17, 19},
        {{5, 2}, {17, 2}},
        {{5, 2}, {17, 2}},
        BELL_SOURCE,
    },
    PATCH_BRIDGE,
    // Both the first pair and the last pair of CZs have disjoint endpoints.
    // Emitting them in input order takes at least three load/unload pairs.
    {
        "ReorderCycle",
        {5, 17, 19, 23},
        {{5, 2}, {17, 2}, {19, 2}, {23, 2}},
        {{5, 2}, {17, 2}, {19, 2}, {23, 2}},
        "OPENQASM 3; bit[4] c; cz $5,$17; cz $19,$23; cz $5,$19; "
        "cz $17,$23; c[0]=measure $5; c[1]=measure $17; "
        "c[2]=measure $19; c[3]=measure $23;",
        4,
        false,
        4,
        {{"QB1", "QB2"}, {"QB3", "QB4"}, {"QB1", "QB3"}, {"QB2", "QB4"}},
    },
};

} // namespace

static CompilerTarget starTarget(const Scenario& scenario,
                                 bool directCoupling = false,
                                 const char* czName = "cz") {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  std::vector<Tuple> unary;
  unary.reserve(scenario.qubits.size());
  for (const auto site : scenario.qubits) {
    unary.push_back(llvm::cantFail(Tuple::create({site})));
  }
  const auto tuples = [](const auto& pairs) {
    std::vector<Tuple> result;
    result.reserve(pairs.size());
    for (const auto& pair : pairs) {
      result.push_back(llvm::cantFail(Tuple::create(pair)));
    }
    return result;
  };
  std::vector<CompilerTarget::Coupling> couplings{
      {5, 2}, {17, 2}, {19, 2}, {23, 2}, {17, 3}, {19, 3}, {23, 3}, {4, 2},
  };
  if (directCoupling) {
    couplings.emplace_back(5, 17);
  }
  return llvm::cantFail(CompilerTarget::create(
      "star",
      {
          llvm::cantFail(CompilerTarget::Site::create(2, "CR")),
          llvm::cantFail(CompilerTarget::Site::create(3, "CR2")),
          llvm::cantFail(CompilerTarget::Site::create(4, "UNCALIBRATED")),
          llvm::cantFail(CompilerTarget::Site::create(5, "QB1")),
          llvm::cantFail(CompilerTarget::Site::create(17, "QB2")),
          llvm::cantFail(CompilerTarget::Site::create(19, "QB3")),
          llvm::cantFail(CompilerTarget::Site::create(23, "QB4")),
      },
      CompilerTarget::Connectivity::fromCouplings(couplings),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2, unary)),
          llvm::cantFail(Capability::create("measure", 1, 0, unary)),
          llvm::cantFail(Capability::create(czName, 2, 0, tuples(scenario.czs),
                                            std::nullopt, std::nullopt, {},
                                            "cz")),
          llvm::cantFail(
              Capability::create("move", 2, 0, tuples(scenario.moves))),
          llvm::cantFail(
              Capability::create("barrier", Capability::Arity::variadic(1), 0)),
      })));
}

namespace {

class ResonatorRouting : public testing::TestWithParam<Scenario> {};

TEST_P(ResonatorRouting,
       CompilesThroughVirtualConnectivityAndKeepsReadoutOnQubits) {
  const auto& scenario = GetParam();
  const auto target = starTarget(scenario);
  EXPECT_EQ(target.placeableSites(), scenario.qubits);
  TargetEnvironment environment(
      target, llvm::cantFail(
                  PayloadSpecification::create({.id = "iqm-json"}, {}, true)));
  auto output = runDefaultPipeline(
      CompilerInput(OpenQASMProgram(scenario.source)), environment);
  ASSERT_TRUE(static_cast<bool>(output)) << llvm::toString(output.takeError());
  const auto value = llvm::cantFail(
      llvm::json::parse(std::get<IQMJSONProgram>(*output).source()));
  const auto& instructions = *value.getAsObject()->getArray("instructions");
  const bool checkBridgeOrder = StringRef(scenario.name) == PATCH_BRIDGE.name;
  bool sawBridgeRotation = false;
  size_t moves = 0;
  size_t czs = 0;
  Interactions interactions;
  bool measured = false;
  const llvm::json::Array* resident = nullptr;
  for (const auto& entry : instructions) {
    const auto& instruction = *entry.getAsObject();
    const auto name = instruction.getString("name");
    const auto& locus = *instruction.getArray("locus");
    if (name == "move") {
      EXPECT_FALSE(measured);
      ++moves;
      ASSERT_EQ(locus.size(), 2U);
      EXPECT_TRUE(locus.back() == "CR" || locus.back() == "CR2");
      if (resident == nullptr) {
        resident = &locus;
      } else {
        EXPECT_EQ(*resident, locus);
        resident = nullptr;
      }
    }
    if (name == "cz") {
      ++czs;
      ASSERT_NE(resident, nullptr);
      ASSERT_EQ(locus.size(), 2U);
      EXPECT_EQ(scenario.reversed ? locus.front() : locus.back(),
                resident->back());
      const auto& stationary = scenario.reversed ? locus.back() : locus.front();
      EXPECT_NE(stationary, resident->front());
      const auto moving = resident->front().getAsString();
      const auto other = stationary.getAsString();
      ASSERT_TRUE(moving && other);
      interactions.insert(std::minmax(*moving, *other));
    }
    if (checkBridgeOrder && name == "prx") {
      ASSERT_FALSE(sawBridgeRotation);
      EXPECT_EQ(locus, (llvm::json::Array{"QB3"}));
      const auto* args = instruction.getObject("args");
      ASSERT_NE(args, nullptr);
      EXPECT_EQ(args->getNumber("angle"), 1.0);
      EXPECT_EQ(args->getNumber("phase"), 0.0);
      // The QB3 rotation separates the two QB1-QB3 CZs and follows QB3-QB4.
      EXPECT_EQ(interactions.count({"QB1", "QB3"}), 1U);
      EXPECT_EQ(interactions.count({"QB3", "QB4"}), 1U);
      sawBridgeRotation = true;
    }
    if (name == "measure") {
      EXPECT_EQ(resident, nullptr);
      measured = true;
    }
    if (name == "measure" || name == "prx") {
      for (const auto& site : locus) {
        EXPECT_TRUE(site == "QB1" || site == "QB2" || site == "QB3" ||
                    site == "QB4");
        if (resident != nullptr) {
          EXPECT_NE(site, resident->front());
        }
      }
    }
  }
  EXPECT_EQ(resident, nullptr);
  EXPECT_EQ(moves, scenario.expectedMoves);
  EXPECT_EQ(czs, scenario.expectedCZs);
  if (!scenario.expectedInteractions.empty()) {
    EXPECT_EQ(interactions, scenario.expectedInteractions);
  }
  EXPECT_EQ(sawBridgeRotation, checkBridgeOrder);
}

INSTANTIATE_TEST_SUITE_P(Placements, ResonatorRouting,
                         testing::ValuesIn(SCENARIOS),
                         [](const testing::TestParamInfo<Scenario>& info) {
                           return info.param.name;
                         });

TEST(ResonatorRouting, ExportsTargetCompiledCheckpointsThroughQC) {
  const auto& scenario = PATCH_BRIDGE;
  const TargetEnvironment environment(
      starTarget(scenario), llvm::cantFail(PayloadSpecification::create(
                                {.id = "iqm-json"}, {}, true)));
  for (const bool staged : {false, true}) {
    SCOPED_TRACE(staged);
    auto source =
        llvm::cantFail(QCProgram::fromOpenQASMString(scenario.source));
    auto program = std::move(source).intoQCO();
    ASSERT_TRUE(succeeded(program));
    if (staged) {
      ASSERT_TRUE(succeeded(program->runPassPipeline("mqt-target-prepare", {},
                                                     &environment, true)));
      *program = llvm::cantFail(QCOProgram::fromMLIRString(program->str()));
      ASSERT_TRUE(succeeded(program->runPassPipeline(
          "place-qubits,place-and-route,mqt-target-finalize", {}, nullptr,
          true)));
    } else {
      ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
    }
    auto checkpoint =
        llvm::cantFail(QCOProgram::fromMLIRString(program->str()));
    auto qc = std::move(checkpoint).intoQC();
    ASSERT_TRUE(succeeded(qc));
    auto payload = CompiledProgram::serialize(std::move(*qc), environment);
    ASSERT_TRUE(static_cast<bool>(payload))
        << llvm::toString(payload.takeError());
    auto json = llvm::cantFail(llvm::json::parse(payload->payload()));
    size_t moves = 0;
    for (const auto& instruction :
         *json.getAsObject()->getArray("instructions")) {
      if (instruction.getAsObject()->getString("name") == "move") {
        ++moves;
      }
    }
    EXPECT_EQ(moves, scenario.expectedMoves);
  }
}

TEST(ResonatorRouting, PreservesNativeCZSpellingWithVirtualConnections) {
  constexpr auto source =
      "OPENQASM 3; include \"stdgates.inc\"; bit[3] c; "
      "h $5; cz $5,$17; cz $17,$19; "
      "c[0]=measure $5; c[1]=measure $17; c[2]=measure $19;";
  for (const bool implicitPlacements : {false, true}) {
    SCOPED_TRACE(implicitPlacements);
    auto scenario = SCENARIOS[3];
    if (implicitPlacements) {
      scenario.czs.clear();
    } else {
      scenario.czs.push_back({5, 17});
    }
    const TargetEnvironment environment(
        starTarget(scenario, true, "controlled_phase"),
        llvm::cantFail(
            PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3)));
    auto result =
        runDefaultPipeline(CompilerInput(OpenQASMProgram(source)), environment);
    ASSERT_TRUE(static_cast<bool>(result))
        << llvm::toString(result.takeError());
    const StringRef qasm = std::get<OpenQASMProgram>(*result).source();
    EXPECT_EQ(qasm.count("controlled_phase $"), 2U) << qasm.str();
    EXPECT_EQ(qasm.count("move $"), 2U) << qasm.str();
  }
}

TEST(ResonatorRouting, RawAdaptiveQIRSchedulesReadoutAfterMoves) {
  const TargetEnvironment environment(
      starTarget(SCENARIOS[5]),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive)));
  auto output = runDefaultPipeline(
      CompilerInput(OpenQASMProgram(EARLY_MEASUREMENT_SOURCE)),
      ProgramFormat::QIRAdaptive, environment);
  ASSERT_TRUE(static_cast<bool>(output)) << llvm::toString(output.takeError());
  auto ir = std::move(std::get<QIRProgram>(*output)).intoLLVMIR();
  ASSERT_TRUE(succeeded(ir));
  const auto lastMove = ir->rfind("call void @__quantum__qis__move__body");
  const auto firstMeasure =
      ir->find("call void @__quantum__qis__measure__body");
  ASSERT_NE(lastMove, std::string::npos);
  ASSERT_NE(firstMeasure, std::string::npos) << *ir;
  EXPECT_LT(lastMove, firstMeasure);
}

TEST(ResonatorRouting, LowersStaticQCThroughTextualPassPipeline) {
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; bit[2] c; cz $5,$17; "
      "c[0]=measure $5; c[1]=measure $17;"));
  ASSERT_TRUE(succeeded(verify(program.module())));
  registerTargetCompilationPasses();
  const auto source = program.str();
  ASSERT_TRUE(
      succeeded(runPassPipeline(program.module(), "mqt-lower-resonator-cz")));
  EXPECT_EQ(program.str(), source);

  auto reverse = program.copy();
  auto scenario = SCENARIOS.front();
  scenario.czs = {{17, 5}};
  const TargetEnvironment reversedTarget(
      starTarget(scenario, true),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::IQMJSON)));
  ASSERT_TRUE(succeeded(runPassPipeline(
      reverse.module(), "mqt-lower-resonator-cz", {}, &reversedTarget, true)));
  auto direct = CompiledProgram::serialize(std::move(reverse), reversedTarget);
  ASSERT_TRUE(static_cast<bool>(direct)) << llvm::toString(direct.takeError());
  const auto native = llvm::cantFail(llvm::json::parse(direct->payload()));
  const auto& directCZ =
      *native.getAsObject()->getArray("instructions")->front().getAsObject();
  EXPECT_EQ(directCZ.getString("name"), "cz");
  EXPECT_EQ(*directCZ.getArray("locus"), (llvm::json::Array{"QB2", "QB1"}));

  scenario.czs.clear(); // CZ is native on every physical coupling.
  const TargetEnvironment environment(
      starTarget(scenario),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::IQMJSON)));
  ASSERT_TRUE(succeeded(runPassPipeline(
      program.module(), "mqt-lower-resonator-cz", {}, &environment, true)));
  ASSERT_TRUE(succeeded(verify(program.module())));
  auto compiled = CompiledProgram::serialize(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(compiled))
      << llvm::toString(compiled.takeError());
  const auto json = llvm::cantFail(llvm::json::parse(compiled->payload()));
  const auto& instructions = *json.getAsObject()->getArray("instructions");
  ASSERT_EQ(instructions.size(), 5U);
  EXPECT_EQ(instructions[0].getAsObject()->getString("name"), "move");
  EXPECT_EQ(*instructions[0].getAsObject()->getArray("locus"),
            (llvm::json::Array{"QB1", "CR"}));
  EXPECT_EQ(instructions[1].getAsObject()->getString("name"), "cz");
  EXPECT_EQ(*instructions[1].getAsObject()->getArray("locus"),
            (llvm::json::Array{"QB2", "CR"}));
  EXPECT_EQ(instructions[2], instructions[0]);
  EXPECT_EQ(instructions[3].getAsObject()->getString("name"), "measure");
  EXPECT_EQ(instructions[4].getAsObject()->getString("name"), "measure");
}

TEST(ResonatorRouting, PreservesCZMultiplicityAndRotationDependencies) {
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; cz $5,$17; cz $17,$5; barrier $5,$17; "
      "cz $5,$19; cz $17,$19; r(1,0) $17; cz $17,$19;"));
  const TargetEnvironment environment(
      starTarget(PATCH_BRIDGE),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3)));
  registerTargetCompilationPasses();
  ASSERT_TRUE(succeeded(runPassPipeline(
      program.module(), "mqt-lower-resonator-cz", {}, &environment, true)));
  auto compiled = CompiledProgram::serialize(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(compiled))
      << llvm::toString(compiled.takeError());
  const auto [before, after] =
      StringRef(compiled->payload()).split("barrier $");
  ASSERT_FALSE(after.empty()) << compiled->payload();
  EXPECT_EQ(before.count("move $"), 2U) << before.str();
  EXPECT_EQ(before.count("cz $"), 2U) << before.str();
  EXPECT_EQ(after.count("move $"), 2U) << after.str();
  EXPECT_EQ(after.count("cz $"), 3U) << after.str();
  // Site 19 occupies the bus. The two CZs involving site 17 must straddle
  // its rotation, regardless of where the independent CZ on site 5 runs.
  const auto [preRotation, postRotation] = after.split("r(");
  EXPECT_EQ(preRotation.count("cz $2, $17;"), 1U) << preRotation.str();
  EXPECT_EQ(postRotation.count("cz $2, $17;"), 1U) << postRotation.str();
}

TEST(ResonatorPlacement, PlacementRequiresGateAndMeasurement) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  for (const bool global : {false, true}) {
    const auto target = llvm::cantFail(CompilerTarget::create(
        3, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create(
                "x", 1, 0,
                global ? std::vector<Tuple>{}
                       : std::vector{llvm::cantFail(Tuple::create({0})),
                                     llvm::cantFail(Tuple::create({1})),})),
            llvm::cantFail(
                Capability::create("measure", 1, 0,
                                   {llvm::cantFail(Tuple::create({0})),
                                    llvm::cantFail(Tuple::create({2})),})),
            llvm::cantFail(Capability::create("reset", 1, 0)),
            llvm::cantFail(Capability::create(
                "barrier", Capability::Arity::variadic(1), 0)),
        })));
    EXPECT_EQ(target.placeableSites(), global ? (std::vector<int64_t>{0, 2})
                                              : (std::vector<int64_t>{0}));
  }
}

TEST(ResonatorPlacement, RejectsDisjointGateAndReadoutSites) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create(
              "u", 1, 3, {llvm::cantFail(Tuple::create({0}))})),
          llvm::cantFail(Capability::create(
              "measure", 1, 0, {llvm::cantFail(Tuple::create({1}))})),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive)));
  auto output = runDefaultPipeline(CompilerInput(OpenQASMProgram(BELL_SOURCE)),
                                   ProgramFormat::QIRAdaptive, environment);
  ASSERT_FALSE(static_cast<bool>(output));
  EXPECT_TRUE(
      llvm::StringRef(llvm::toString(output.takeError()))
          .contains(
              "no site supports the operations required for qubit placement"));
}

TEST(ResonatorPlacement, KeepsLargestConnectedComponentAndDropsOversizedGates) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  const auto sitesExcept = [](std::initializer_list<int64_t> missing) {
    std::vector<Tuple> tuples;
    for (int64_t site = 0; site < 6; ++site) {
      if (!llvm::is_contained(missing, site)) {
        tuples.push_back(llvm::cantFail(Tuple::create({site})));
      }
    }
    return tuples;
  };
  // Without readout on 3, the first projection selects 0–2. With global
  // readout, all six sites qualify. Only 4 and 5 form a calibrated pair.
  for (const bool globalReadout : {false, true}) {
    SCOPED_TRACE(globalReadout);
    const auto target = llvm::cantFail(CompilerTarget::create(
        6,
        CompilerTarget::Connectivity::fromCouplings(
            {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("rz", 1, 1)),
            llvm::cantFail(Capability::create(
                "sx", 1, 0,
                globalReadout ? sitesExcept({1, 3}) : sitesExcept({1}))),
            llvm::cantFail(Capability::create("cx", 2, 0)),
            llvm::cantFail(Capability::create("ccx", 3, 0)),
            llvm::cantFail(Capability::create(
                "measure", 1, 0,
                globalReadout ? std::vector<Tuple>{} : sitesExcept({3}))),
        })));
    TargetEnvironment environment(
        target, llvm::cantFail(
                    PayloadSpecification::create({.id = "qasm3"}, {}, true)));
    auto output = runDefaultPipeline(
        CompilerInput(OpenQASMProgram(
            "OPENQASM 3; include \"stdgates.inc\"; "
            "qubit[2] q; bit[2] c; h q[0]; cx q[0],q[1]; c=measure q;")),
        ProgramFormat::QC, environment);
    ASSERT_TRUE(static_cast<bool>(output))
        << llvm::toString(output.takeError());
    EXPECT_EQ(std::get<QCProgram>(*output).inspect().staticQubits,
              (std::vector<uint64_t>{4, 5}));
  }
}

TEST(ResonatorPlacement, RequiresCompilerTargetableUnarySignature) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create(
              "x", 1, 0, {llvm::cantFail(Tuple::create({0}))})),
          llvm::cantFail(Capability::create(
              "h", 1, 0, {llvm::cantFail(Tuple::create({1}))})),
          llvm::cantFail(Capability::create(
              "vendor", 1, 0, {llvm::cantFail(Tuple::create({2}))})),
          llvm::cantFail(
              Capability::create("rx", 1, 0,
                                 {
                                     llvm::cantFail(Tuple::create({3})),
                                 })),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  EXPECT_EQ(target.placeableSites(), (std::vector<int64_t>{0, 1}));
}

} // namespace
