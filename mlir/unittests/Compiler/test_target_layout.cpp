/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Passes.h"
#include "mqt/Support/RandomSeed.h"

#include "CompilerPipelineTest.h"
#include "Support/IRVerification.h"
#include "qasm_programs.h"
#include "qco_programs.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mqt::test::compiler::target_layout {

using namespace mlir;
using namespace mlir::qco;

[[nodiscard]] static std::string makeAdjacentSwapChain(const size_t qubits) {
  std::string gates;
  llvm::raw_string_ostream stream(gates);
  for (size_t qubit = 0; qubit < qubits; ++qubit) {
    const auto wire = "q[" + std::to_string(qubit) + "]";
    stream << "h " << wire << "; rz("
           << std::to_string(0.017 * static_cast<double>(qubit + 1)) << ") "
           << wire << ";";
  }
  for (size_t round = 0; round < 8; ++round) {
    for (size_t qubit = 0; qubit + 1 < qubits; ++qubit) {
      const auto first = "q[" + std::to_string(qubit) + "]";
      const auto pair = first + ", q[" + std::to_string(qubit + 1) + "]";
      stream << "swap " << pair << "; cx " << pair << "; rz("
             << std::to_string(0.11 + 0.013 * static_cast<double>(round))
             << ") " << first << ";";
    }
  }
  return gates;
}

TEST_F(CompilerPipelineTest, CompilationOptionsInvalidatePlacementMetadata) {
  auto input = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 1 : !qco.qubit
      qco.sink %a : !qco.qubit
      qco.sink %b : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(input);
  Builder builder(input->module().getContext());
  const Attribute layout =
      mlir::mqt::QubitLayout{
          .initial = {1, 0},
          .routing = std::nullopt,
          .inputCount = 2,
          .sites = std::vector<int64_t>{0, 1},
      }
          .toAttr(builder.getContext());
  const Attribute order = builder.getDenseI64ArrayAttr({1, 0});
  for (const bool preservesLayout : {false, true}) {
    SCOPED_TRACE(preservesLayout);
    auto program = input->copy();
    auto moduleOp = program.module();
    moduleOp->setAttr("mqt.layout", layout);
    moduleOp->setAttr(mlir::mqt::kPlacementOrderAttr, order);
    PassManager pm(moduleOp.getContext());
    pm.addPass(createCSEPass());
    ASSERT_TRUE(succeeded(
        runWithCompilationOptions(pm, moduleOp, {}, preservesLayout)));
    EXPECT_EQ(moduleOp->getAttr("mqt.layout"),
              preservesLayout ? layout : Attribute{});
    EXPECT_EQ(moduleOp->getAttr(mlir::mqt::kPlacementOrderAttr),
              preservesLayout ? order : Attribute{});
  }
}

TEST_F(CompilerPipelineTest, RankedPlacementsPreserveSparseRoutingProvenance) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  for (const llvm::StringRef model :
       {"variable", "uniform", "missing", "alias"}) {
    SCOPED_TRACE(model.str());
    std::vector<CompilerTarget::Site> sites;
    for (const auto id : {0, 2, 4, 6}) {
      sites.push_back(llvm::cantFail(CompilerTarget::Site::create(id)));
    }
    const bool uniform = model == "uniform";
    std::vector<Tuple> tuples;
    for (const auto [a, b, fidelity] :
         std::array<std::tuple<int64_t, int64_t, std::optional<double>>, 6>{
             {
                 {0, 2, 0.0},
                 {2, 0, 0.0},
                 {2, 4, std::nullopt},
                 {4, 2, std::nullopt},
                 {4, 6, 0.99},
                 {6, 4, 0.98},
             },
         }) {
      tuples.push_back(llvm::cantFail(Tuple::create(
          {a, b}, std::nullopt, uniform ? std::nullopt : fidelity)));
    }
    const auto target = llvm::cantFail(CompilerTarget::create(
        std::move(sites),
        CompilerTarget::Connectivity::fromCouplings({{0, 2}, {2, 4}, {4, 6}}),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(
                Capability::create(model == "alias" ? "device_u" : "u", 1, 3,
                                   {}, std::nullopt, std::nullopt, {}, "u")),
            llvm::cantFail(Capability::create("gphase", 0, 1)),
            llvm::cantFail(Capability::create(
                "cz", 2, 0, std::move(tuples), std::nullopt,
                model == "missing" ? std::nullopt
                                   : std::optional{uniform ? 0.9 : 0.75})),
        })));
    if (model == "variable") {
      auto qc = QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.0;
        include "stdgates.inc"; qubit[2] q; cz q[0], q[1];)qasm");
      MQT_ASSERT_SUCCESS(qc);
      auto pending = std::move(*qc).intoQCO();
      ASSERT_TRUE(succeeded(pending));
      const TargetEnvironment environment(target, makePayloadSpecification());
      ASSERT_TRUE(succeeded(pending->runPassPipeline(
          "mqt-target-prepare,place-qubits{ntrials=1 niterations=0}", {},
          &environment, true)));
      ASSERT_EQ(
          pending->module()
              ->getAttrOfType<DenseI64ArrayAttr>(mlir::mqt::kPlacementOrderAttr)
              .asArrayRef(),
          (ArrayRef<int64_t>{0, 1}));
      auto invalid = pending->copy();
      invalid.module()->setAttr(
          mlir::mqt::kPlacementOrderAttr,
          Builder(invalid.module().getContext()).getDenseI64ArrayAttr({4, 1}));
      const auto before = invalid.str();
      {
        ScopedDiagnosticHandler handler(invalid.module().getContext(),
                                        [](Diagnostic&) { return success(); });
        EXPECT_TRUE(failed(invalid.runPassPipeline("rank-qubit-placements", {},
                                                   nullptr, true)));
      }
      EXPECT_EQ(invalid.str(), before);

      ASSERT_TRUE(succeeded(pending->runPassPipeline("rank-qubit-placements",
                                                     {}, nullptr, true)));
      EXPECT_EQ(
          pending->module()
              ->getAttrOfType<DenseI64ArrayAttr>(mlir::mqt::kPlacementOrderAttr)
              .asArrayRef(),
          (ArrayRef<int64_t>{2, 3}));
      auto restored = QCOProgram::fromMLIRString(pending->str());
      MQT_ASSERT_SUCCESS(restored);
      ASSERT_TRUE(succeeded(restored->runPassPipeline(
          "place-and-route{ntrials=1 niterations=0}", {}, nullptr, true)));
      EXPECT_FALSE(restored->module()->hasAttr(mlir::mqt::kPlacementOrderAttr));
      EXPECT_TRUE(succeeded(verify(restored->module())));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(restored->module())));
    }
    std::string unranked;
    for (const llvm::StringRef mode : {"none", "direct", "patterns"}) {
      SCOPED_TRACE(mode.str());
      auto qc = QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.0;
        include "stdgates.inc"; qubit[3] q;
        h q[0]; rz(0.2) q[1]; x q[2];
        cz q[0], q[1]; swap q[0], q[1];)qasm");
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      ASSERT_TRUE(succeeded(program));
      auto package = llvm::cantFail(dd::Package::create(0));
      const auto reference = qco::buildFunctionality(
          mlir::mqt::getEntryPoint(program->module()), *package);
      ASSERT_TRUE(succeeded(reference));
      const auto expected = llvm::cantFail(dd::getMatrix(*reference, 3));
      package->decRef(*reference);
      ASSERT_TRUE(succeeded(program->compileForTarget(
          TargetEnvironment(target, makePayloadSpecification()),
          {.seed = 7,
           .mapping = {.trials = 1,
                       .iterations = 0,
                       .placementRanking = mode.str()}})));
      ASSERT_TRUE(succeeded(verify(program->module())));
      ASSERT_TRUE(succeeded(qco::verifyLinearity(program->module())));
      if (mode == "none") {
        unranked = program->str();
      } else if (model != "variable") {
        EXPECT_EQ(program->str(), unranked);
      }
      const auto layout = mlir::mqt::QubitLayout::fromAttr(
          program->module()->getAttr("mqt.layout"),
          [&] { return program->module().emitError(); });
      ASSERT_TRUE(succeeded(layout));
      ASSERT_TRUE(layout->sites);
      ASSERT_TRUE(layout->routing);
      EXPECT_EQ(layout->inputCount, 3);
      EXPECT_EQ(*layout->sites, (std::vector<int64_t>{0, 2, 4, 6}));
      const bool moved = model == "variable" && mode != "none";
      EXPECT_EQ(layout->initial, moved ? (std::vector<int64_t>{2, 3, 0, 1})
                                       : (std::vector<int64_t>{0, 1, 2, 3}));
      EXPECT_EQ(*layout->routing, moved ? (std::vector<int64_t>{0, 1, 3, 2})
                                        : (std::vector<int64_t>{1, 0, 2, 3}));
      const auto actual = qco::buildFunctionality(
          mlir::mqt::getEntryPoint(program->module()), *package);
      ASSERT_TRUE(succeeded(actual));
      const auto physical = [&](size_t basis, bool output) {
        size_t result = 0;
        for (size_t qubit = 0; qubit < 3; ++qubit) {
          auto position = layout->initial[qubit];
          if (output) {
            position = (*layout->routing)[position];
          }
          result |= ((basis >> qubit) & 1U)
                    << static_cast<size_t>((*layout->sites)[position]);
        }
        return result;
      };
      for (size_t row = 0; row < 8; ++row) {
        for (size_t column = 0; column < 8; ++column) {
          EXPECT_LE(
              std::abs(llvm::cantFail(dd::getValueByIndex(
                           *actual, package->qubits(), physical(row, true),
                           physical(column, false))) -
                       expected[row][column]),
              1e-12);
        }
      }
      package->decRef(*actual);
    }
  }
}

TEST_F(CompilerPipelineTest, TargetPipelineForwardsMappingControls) {
  EXPECT_EQ(MappingOptions{}.iterations, 2U);
  EXPECT_EQ(MappingOptions{}.placementRanking, "none");
  const TargetEnvironment environment(makeSparseUCZTarget(true),
                                      makePayloadSpecification());
  for (const auto& options : {
           MappingOptions{},
           MappingOptions{
               .trials = 3,
               .iterations = 1,
               .lookahead = 0,
               .searchMemoryLimit = 1024,
               .placementRanking = "patterns",
           },
       }) {
    OpPassManager pm("builtin.module");
    populateTargetCompilationPipeline(pm, environment, options);
    std::string pipeline;
    llvm::raw_string_ostream stream(pipeline);
    pm.printAsTextualPipeline(stream);
    EXPECT_NE(
        pipeline.find("ntrials=" + std::to_string(options.trials.value_or(
                                       qco::MappingPassOptions{}.ntrials))),
        std::string::npos);
    EXPECT_NE(
        pipeline.find("niterations=" + std::to_string(options.iterations)),
        std::string::npos);
    EXPECT_NE(pipeline.find("nlookahead=" + std::to_string(options.lookahead)),
              std::string::npos);
    EXPECT_NE(pipeline.find("search-memory-limit=" +
                            std::to_string(options.searchMemoryLimit)),
              std::string::npos);
    EXPECT_EQ(pipeline.find("rank-qubit-placements") != std::string::npos,
              options.placementRanking != "none");
  }
}

TEST_F(CompilerPipelineTest, TargetPipelineOverridesStoredSeed) {
  auto qc = QCProgram::fromOpenQASMString(R"(OPENQASM 3.0;
include "stdgates.inc";
qubit[6] q;
bit[6] c;
h q;
cx q[4], q[0];
cx q[2], q[0];
cx q[3], q[4];
cx q[1], q[3];
cx q[1], q[3];
cx q[4], q[3];
cx q[1], q[3];
cx q[3], q[1];
cx q[0], q[1];
cx q[4], q[3];
cx q[5], q[2];
cx q[3], q[5];
cx q[3], q[2];
cx q[0], q[2];
cx q[0], q[1];
cx q[5], q[3];
cx q[3], q[5];
cx q[3], q[5];
cx q[4], q[5];
cx q[1], q[0];
cx q[1], q[5];
cx q[0], q[4];
cx q[2], q[1];
cx q[1], q[5];
c = measure q;
)");
  MQT_ASSERT_SUCCESS(qc);
  auto input = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(input));
  const auto target = llvm::cantFail(
      CompilerTarget::create(6,
                             CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  for (const auto seed : {7ULL, 99ULL}) {
    SCOPED_TRACE(seed);
    const CompilationOptions options{.seed = seed, .mapping = {.trials = 2}};
    auto expected = input->copy();
    ASSERT_TRUE(
        mlir::succeeded(expected.compileForTarget(environment, options)));
    for (const bool lowLevel : {false, true}) {
      SCOPED_TRACE(lowLevel);
      auto program = input->copy();
      auto moduleOp = program.module();
      const auto previousSeed =
          Builder(moduleOp.getContext()).getI64IntegerAttr(99);
      moduleOp->setAttr(COMPILATION_SEED_ATTR, previousSeed);
      if (lowLevel) {
        PassManager pm(moduleOp.getContext());
        populateTargetCompilationPipeline(pm, environment, options.mapping);
        ASSERT_TRUE(
            succeeded(runWithCompilationOptions(pm, moduleOp, options)));
      } else {
        ASSERT_TRUE(
            mlir::succeeded(program.compileForTarget(environment, options)));
      }
      EXPECT_EQ(moduleOp->getAttr(COMPILATION_SEED_ATTR), previousSeed);
      moduleOp->removeAttr(COMPILATION_SEED_ATTR);
      // Different seeds may select the same layout; compare equal seeds only.
      EXPECT_EQ(program.str(), expected.str());
    }
  }
}

TEST_F(CompilerPipelineTest, ElidesTensorBackedSwapsBeforeFusionAndRouting) {
  for (const auto& [gates, expectedTwoQubitGates, expectedBits] : {
           std::tuple{R"qasm(x q[0];
             swap q[0], q[1]; swap q[1], q[2]; swap q[0], q[1];)qasm",
                      0U, "100"},
           std::tuple{R"qasm(x q[1];
             cx q[0], q[1]; rz(0.13) q[0];
             cx q[0], q[1]; rz(0.27) q[0];
             cx q[0], q[1]; swap q[0], q[1];)qasm",
                      1U, "001"},
       }) {
    SCOPED_TRACE(gates);
    auto qc = QCProgram::fromOpenQASMString(
        std::string(R"qasm(OPENQASM 3.0; include "stdgates.inc";
          qubit[3] q; bit[3] c;)qasm") +
        gates + "c = measure q;");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
        makeSparseUCZTarget(true), makePayloadSpecification()))));
    size_t twoQubitGates = 0;
    program->module().walk([&](qco::UnitaryOpInterface unitary) {
      twoQubitGates += unitary.isTwoQubit();
    });
    EXPECT_EQ(twoQubitGates, expectedTwoQubitGates);
    const auto counts =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->begin()->first, expectedBits);
  }
}

TEST_F(CompilerPipelineTest, SwapElisionFollowsTargetTopology) {
  constexpr llvm::StringLiteral qft = R"qasm(
h q[0]; cp(pi/2) q[1], q[0]; cp(pi/4) q[2], q[0];
h q[1]; cp(pi/2) q[2], q[1]; h q[2];)qasm";
  for (const bool line : {false, true}) {
    SCOPED_TRACE(line);
    const auto countTwoQubitGates = [&](const std::string& gates, size_t qubits,
                                        size_t& count) {
      std::vector<CompilerTarget::Coupling> couplings;
      for (size_t site = 0; site + 1 < qubits; ++site) {
        couplings.emplace_back(site, site + 1);
      }
      const auto target = llvm::cantFail(CompilerTarget::create(
          qubits,
          line ? CompilerTarget::Connectivity::fromCouplings(couplings)
               : CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::fromOperations(
              makeSparseUCZTarget(true).operations())));
      auto qc = QCProgram::fromOpenQASMString(
          "OPENQASM 3.0; include \"stdgates.inc\"; qubit[" +
          std::to_string(qubits) + "] q;" + gates);
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      ASSERT_TRUE(succeeded(program));
      ASSERT_TRUE(succeeded(program->compileForTarget(
          TargetEnvironment(target, makePayloadSpecification()),
          {.seed = 42, .mapping = {.trials = 4, .iterations = 1}})));
      count = 0;
      program->module().walk([&](qco::UnitaryOpInterface unitary) {
        count += unitary.isTwoQubit();
      });
    };
    // A terminal SWAP only relabels outputs on every topology.
    std::array<size_t, 2> qftGates{};
    ASSERT_NO_FATAL_FAILURE(countTwoQubitGates(qft.str(), 3, qftGates[0]));
    ASSERT_NO_FATAL_FAILURE(
        countTwoQubitGates(qft.str() + "swap q[0], q[2];", 3, qftGates[1]));
    EXPECT_EQ(qftGates[0], qftGates[1]);
    // Each adjacent SWAP+CX needs two CZ gates when executed. All-to-all
    // targets elide the SWAPs; lines keep source SWAPs that already route.
    size_t chainGates = 0;
    ASSERT_NO_FATAL_FAILURE(
        countTwoQubitGates(makeAdjacentSwapChain(8), 8, chainGates));
    EXPECT_LE(chainGates, (line ? 2U : 1U) * 7U * 8U);
  }
}

TEST_F(CompilerPipelineTest, TerminalSwapElisionLeavesStructuredPackingIntact) {
  for (const auto* tail : {
           R"mlir(
             %a, %b = scf.for %i = %c0 to %index step %c1
                 iter_args(%a = %s0, %b = %s1) -> (!qco.qubit, !qco.qubit) {
               %x, %y = qco.swap %a, %b : !qco.qubit, !qco.qubit
               scf.yield %x, %y : !qco.qubit, !qco.qubit
             }
             %packed0 = qtensor.insert %a into %rest1[%c0] : tensor<2x!qco.qubit>
             %packed1 = qtensor.insert %b into %packed0[%c1] : tensor<2x!qco.qubit>
           )mlir",
           R"mlir(
             %other = arith.subi %c1, %index : index
             %packed0 = qtensor.insert %s0 into %rest1[%index] : tensor<2x!qco.qubit>
             %packed1 = qtensor.insert %s1 into %packed0[%other] : tensor<2x!qco.qubit>
           )mlir",
       }) {
    SCOPED_TRACE(tail);
    auto program = QCOProgram::fromMLIRString(
        std::string(
            R"mlir(module attributes {mqt.source_qubit_count = 2 : i64} {
          func.func @main(%index: index) attributes {mqt.entry_point} {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %tensor = qtensor.alloc(%c2) {mqt.source_qubit_indices = array<i64: 0, 1>}
                : tensor<2x!qco.qubit>
            %rest0, %q0 = qtensor.extract %tensor[%c0] : tensor<2x!qco.qubit>
            %rest1, %q1 = qtensor.extract %rest0[%c1] : tensor<2x!qco.qubit>
            %s0, %s1 = qco.swap %q0, %q1 : !qco.qubit, !qco.qubit
        )mlir") +
        tail + R"mlir(
            qtensor.dealloc %packed1 : tensor<2x!qco.qubit>
            return
          }
        })mlir");
    MQT_ASSERT_SUCCESS(program);
    const auto before = program->str();
    PassManager pm(program->module().getContext());
    pm.addPass(qco::createElidePermutations({.terminalOnly = true}));
    ASSERT_TRUE(succeeded(pm.run(program->module())));
    EXPECT_EQ(program->str(), before);
  }
}

TEST_F(CompilerPipelineTest, TerminalSwapElisionAcrossRegisters) {
  constexpr llvm::StringLiteral source = R"mlir(
    module attributes {mqt.source_qubit_count = 2 : i64} {
      func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %a = qtensor.alloc(%c1) {mqt.source_qubit_indices = array<i64: 0>}
            : tensor<1x!qco.qubit>
        %b = qtensor.alloc(%c1) {mqt.source_qubit_indices = array<i64: 1>}
            : tensor<1x!qco.qubit>
        %ar, %x = qtensor.extract %a[%c0] : tensor<1x!qco.qubit>
        %br, %y = qtensor.extract %b[%c0] : tensor<1x!qco.qubit>
        %xp = qco.x %x : !qco.qubit
        %s0, %s1 = qco.swap %xp, %y : !qco.qubit, !qco.qubit
        %ap = qtensor.insert %s0 into %ar[%c0] : tensor<1x!qco.qubit>
        %bp = qtensor.insert %s1 into %br[%c0] : tensor<1x!qco.qubit>
        qtensor.dealloc %ap : tensor<1x!qco.qubit>
        %bt, %q = qtensor.extract %bp[%c0] : tensor<1x!qco.qubit>
        %qm, %m = qco.measure %q : !qco.qubit
        cbit.store %m, %bits[%c0] : !cbit.reg<1>
        %bf = qtensor.insert %qm into %bt[%c0] : tensor<1x!qco.qubit>
        qtensor.dealloc %bf : tensor<1x!qco.qubit>
        return %bits : !cbit.reg<1>
      }
    })mlir";
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  for (const bool terminalOnly : {false, true}) {
    SCOPED_TRACE(terminalOnly);
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    PassManager pm(program->module().getContext());
    pm.addPass(qco::createElidePermutations({.terminalOnly = terminalOnly}));
    ASSERT_TRUE(succeeded(pm.run(program->module())));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    for (const llvm::StringRef boundary :
         {"qtensor.dealloc %ap", "%bt, %q", "return %bits"}) {
      SCOPED_TRACE(boundary.str());
      auto withCall = source.str();
      withCall.insert(withCall.find(boundary.str()),
                      "func.call @opaque() : () -> ()\n        ");
      withCall.insert(withCall.find("func.func @main"),
                      "func.func private @opaque()\n      ");
      auto fenced = QCOProgram::fromMLIRString(withCall);
      MQT_ASSERT_SUCCESS(fenced);
      ASSERT_TRUE(succeeded(pm.run(fenced->module())));
      ASSERT_TRUE(succeeded(qco::verifyLinearity(fenced->module())));
      EXPECT_EQ(fenced->module()
                    .walk([](qco::SWAPOp) { return WalkResult::interrupt(); })
                    .wasInterrupted(),
                boundary == "%bt, %q");
    }
    ASSERT_TRUE(succeeded(program->runPassPipeline("canonicalize,place-qubits",
                                                   {}, &environment, true)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    EXPECT_FALSE(program->module()
                     .walk([](qco::SWAPOp) { return WalkResult::interrupt(); })
                     .wasInterrupted());
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        program->module()->getAttr("mqt.layout"),
        [&] { return program->module()->emitError(); });
    ASSERT_TRUE(succeeded(layout));
    ASSERT_TRUE(layout->routing);
    EXPECT_EQ(*layout->routing, (std::vector<int64_t>{1, 0}));
    auto outcomes =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(outcomes));
    ASSERT_EQ(outcomes->size(), 1);
    EXPECT_EQ(outcomes->begin()->first, "1");
  }
}

TEST_F(CompilerPipelineTest, TargetLayoutRecoversRoutedUnitary) {
  for (const llvm::StringRef mode :
       {"routed", "placed", "indexed", "synthesis"}) {
    SCOPED_TRACE(mode.str());
    for (const auto* gates : {
             "h q[0]; rx(0.3) q[1]; rz(0.7) q[3]; "
             "cx q[0], q[3]; cx q[1], q[3];",
             "h q[0]; rx(0.3) q[1]; rz(0.7) q[3]; "
             "swap q[0], q[2]; cx q[0], q[3]; cx q[1], q[3];",
             "h q[0]; rx(0.3) q[2]; rz(0.7) q[3]; "
             "cx q[0], q[3]; cx q[2], q[3]; cx q[0], q[2]; "
             "swap q[0], q[2]; ry(0.41) q[0]; "
             "swap q[2], q[3]; h q[2];",
         }) {
      SCOPED_TRACE(gates);
      const auto source =
          std::string("OPENQASM 3.1; include \"stdgates.inc\"; qubit[4] q; ") +
          gates;
      const auto target = llvm::cantFail(CompilerTarget::create(
          4,
          mode == "routed" ? CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {1, 2}, {2, 3}})
                           : CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::unrestricted()));
      auto qc = QCProgram::fromOpenQASMString(source);
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      ASSERT_TRUE(mlir::succeeded(program));
      auto package = llvm::cantFail(dd::Package::create(4));
      const auto expectedDD = qco::buildFunctionality(
          mlir::mqt::getEntryPoint(program->module()), *package);
      ASSERT_TRUE(succeeded(expectedDD));
      const auto expected = llvm::cantFail(dd::getMatrix(*expectedDD, 4));
      package->decRef(*expectedDD);

      const auto payload = llvm::cantFail(PayloadSpecification::create(
          {
              .id = "qir",
              .version = "2.1.0",
              .profile = mode == "indexed" ? "adaptive" : "base",
              .encoding = PayloadEncoding::Binary,
          },
          {}, true));
      const TargetEnvironment environment(target, payload);
      ASSERT_TRUE(mlir::succeeded(
          mode == "synthesis" ? program->synthesizeForTarget(environment)
                              : program->compileForTarget(environment)));
      auto layout = mlir::mqt::QubitLayout::fromAttr(
          program->module()->getAttr("mqt.layout"),
          [&] { return program->module().emitError(); });
      ASSERT_TRUE(succeeded(layout));
      EXPECT_EQ(layout->initial.size(), 4);
      // Explicit graphs may route with the source SWAPs instead.
      if (mode != "routed" && llvm::StringRef(gates).contains("swap")) {
        ASSERT_TRUE(layout->routing);
      }
      const auto actualDD = qco::buildFunctionality(
          mlir::mqt::getEntryPoint(program->module()), *package);
      ASSERT_TRUE(succeeded(actualDD));
      const auto actual = llvm::cantFail(dd::getMatrix(*actualDD, 4));
      package->decRef(*actualDD);
      const auto physicalIndex = [](size_t basis,
                                    const std::vector<int64_t>& sites) {
        size_t physical = 0;
        for (auto [qubit, site] : llvm::enumerate(sites)) {
          physical |= ((basis >> qubit) & 1U) << static_cast<size_t>(site);
        }
        return physical;
      };
      std::vector<int64_t> final;
      for (const auto site : layout->initial) {
        final.push_back(layout->routing ? (*layout->routing)[site] : site);
      }
      for (size_t row = 0; row < 16; ++row) {
        for (size_t column = 0; column < 16; ++column) {
          EXPECT_LE(std::abs(actual[physicalIndex(row, final)]
                                   [physicalIndex(column, layout->initial)] -
                             expected[row][column]),
                    1e-12);
        }
      }
      EXPECT_EQ(program->str().find("source_qubit_"), std::string::npos);
    }
  }
}

TEST_F(CompilerPipelineTest, TargetCompilationComposesCircuitLayout) {
  // Program qubit i starts on circuit wire initial[i]; the circuit leaves it on
  // wire routing[initial[i]], as for an imported Qiskit layout.
  const mlir::mqt::QubitLayout circuit{
      .initial = {1, 2, 0},
      .routing = std::vector<int64_t>{2, 0, 1},
      .inputCount = 3,
  };
  const auto finalPosition = [](const mlir::mqt::QubitLayout& layout,
                                size_t qubit) {
    const auto position = layout.initial[qubit];
    return layout.routing ? (*layout.routing)[position] : position;
  };
  for (const bool line : {false, true}) {
    SCOPED_TRACE(line);
    // The fourth site stays idle, so placement chooses among free sites.
    const auto target = llvm::cantFail(CompilerTarget::create(
        4,
        line ? CompilerTarget::Connectivity::fromCouplings(
                   {{0, 1}, {1, 2}, {2, 3}})
             : CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::unrestricted()));
    std::array<mlir::mqt::QubitLayout, 2> layouts;
    for (const bool imported : {false, true}) {
      auto qc = QCProgram::fromOpenQASMString(
          R"qasm(OPENQASM 3.1; include "stdgates.inc"; qubit[3] q;
          h q[0]; swap q[0], q[1]; cx q[1], q[2]; swap q[0], q[2];)qasm");
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      ASSERT_TRUE(succeeded(program));
      if (imported) {
        program->module()->setAttr(
            "mqt.layout", circuit.toAttr(program->module().getContext()));
      }
      const TargetEnvironment environment(target, makePayloadSpecification());
      if (imported) {
        auto encoded = std::move(*program).intoJeff();
        ASSERT_TRUE(succeeded(encoded));
        auto input = JeffProgram::fromBytes(encoded->toBytes());
        MQT_ASSERT_SUCCESS(input);
        auto compiled = runDefaultPipeline(
            std::move(*input), ProgramFormat::Jeff, environment, {.seed = 42});
        MQT_ASSERT_SUCCESS(compiled);
        auto received =
            JeffProgram::fromBytes(std::get<JeffProgram>(*compiled).toBytes());
        MQT_ASSERT_SUCCESS(received);
        program = std::move(*received).intoQCO();
        ASSERT_TRUE(succeeded(program));
      } else {
        ASSERT_TRUE(
            succeeded(program->compileForTarget(environment, {.seed = 42})));
      }
      auto layout = mlir::mqt::QubitLayout::fromAttr(
          program->module()->getAttr("mqt.layout"),
          [&] { return program->module().emitError(); });
      ASSERT_TRUE(succeeded(layout));
      layouts[imported ? 1 : 0] = std::move(*layout);
    }
    // Compilation is identical; only the published layout composes the input.
    const auto& [plain, composed] = layouts;
    EXPECT_EQ(composed.inputCount, circuit.inputCount);
    for (size_t qubit = 0; qubit < 3; ++qubit) {
      const auto wire = static_cast<size_t>(circuit.initial[qubit]);
      EXPECT_EQ(composed.initial[qubit], plain.initial[wire]);
      EXPECT_EQ(
          finalPosition(composed, qubit),
          finalPosition(plain, static_cast<size_t>((*circuit.routing)[wire])));
    }
  }
}

TEST_F(CompilerPipelineTest, JeffExchangePreservesLayoutUntilOptimization) {
  auto program = QCOProgram::fromMLIRString(R"mlir(
    module attributes {mqt.layout = {
      initial = array<i64: 1, 2, 0>, routing = array<i64: 1, 0, 2>,
      sites = array<i64: 7, 19, 9007199254740993>, input_count = 2 : i64
    }} {
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.static 19 : !qco.qubit
        %x = qco.x %q : !qco.qubit
        %r = qco.reset %x : !qco.qubit
        qco.sink %r : !qco.qubit
        return
      }
    })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto exchange = std::move(*program).intoJeff();
  ASSERT_TRUE(succeeded(exchange));
  ASSERT_TRUE(succeeded(exchange->cleanup()));
  auto received = JeffProgram::fromBytes(exchange->toBytes());
  MQT_ASSERT_SUCCESS(received);
  auto restored = received->copy().intoQCO();
  ASSERT_TRUE(succeeded(restored));
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      restored->module()->getAttr("mqt.layout"),
      [&] { return restored->module().emitError(); });
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->inputCount, 2);
  ASSERT_TRUE(layout->sites && layout->routing);
  EXPECT_EQ(layout->sites->at(layout->initial.at(0)), 19);
  EXPECT_EQ(layout->sites->at(layout->routing->at(layout->initial.at(0))), 7);
  EXPECT_EQ(layout->sites->at(layout->routing->at(layout->initial.at(1))),
            9007199254740993LL);

  // A second exchange after untargeted optimization must not revive the layout.
  auto optimized =
      runDefaultPipeline(std::move(*received), ProgramFormat::Jeff);
  MQT_ASSERT_SUCCESS(optimized);
  auto after = std::move(std::get<JeffProgram>(*optimized)).intoQCO();
  ASSERT_TRUE(succeeded(after));
  EXPECT_FALSE(after->module()->hasAttr("mqt.layout"));
}

TEST_F(CompilerPipelineTest, TargetLayoutRejectsInvalidInputRoots) {
  for (const auto& [body, expected] : {
           std::pair{R"mlir(
             %q = qco.alloc {mqt.source_qubit_indices = array<i64: 0>} : !qco.qubit
             qco.sink %q : !qco.qubit
           )mlir",
                     "layout preparation requires input without source tags"},
           std::pair{R"mlir(
             %q = qco.static 1 : !qco.qubit
             qco.sink %q : !qco.qubit
           )mlir",
                     "target does not contain static site 1"},
       }) {
    SCOPED_TRACE(body);
    auto program = QCOProgram::fromMLIRString(
        std::string(
            "module { func.func @main() attributes {mqt.entry_point} {") +
        body + "return } }");
    MQT_ASSERT_SUCCESS(program);
    std::string diagnostics;
    EXPECT_FALSE(compileForTargetWithDiagnostics(
        *program, makePayloadSpecification(), diagnostics));
    EXPECT_TRUE(StringRef(diagnostics).contains(expected)) << diagnostics;
    EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
  }
}

TEST_F(CompilerPipelineTest,
       TargetCompilationRejectsInvalidLayoutOrPlacementOrder) {
  for (const StringRef name : {"mqt.layout", "mqt.placement_order"}) {
    SCOPED_TRACE(name.str());
    auto qc = QCProgram::fromOpenQASMString("OPENQASM 3.1; qubit q;");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    if (name == mlir::mqt::kPlacementOrderAttr) {
      program->module()->setAttr(
          name,
          Builder(program->module().getContext()).getDenseI64ArrayAttr({0}));
    } else {
      program->module()->setAttr(name,
                                 mlir::mqt::QubitLayout{
                                     .initial = {1, 0},
                                     .routing = std::nullopt,
                                     .inputCount = 1,
                                     .sites = std::nullopt,
                                 }
                                     .toAttr(program->module().getContext()));
    }
    const auto target = llvm::cantFail(CompilerTarget::create(
        1, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::unrestricted()));
    const TargetEnvironment environment(target, makePayloadSpecification());
    EXPECT_TRUE(mlir::failed(program->compileForTarget(environment)));
    EXPECT_TRUE(mlir::failed(program->synthesizeForTarget(environment)));
    EXPECT_TRUE(program->module()->hasAttr(name));
  }
}

TEST_F(CompilerPipelineTest, TargetSynthesisRecordsInitialLayout) {
  auto qc = QCProgram::fromOpenQASMString("OPENQASM 3.1; qubit q; x q;");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  ASSERT_TRUE(mlir::succeeded(program->synthesizeForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      program->module()->getAttr("mqt.layout"),
      [&] { return program->module().emitError(); });
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->initial, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(layout->inputCount, 1);
}

// Test: target compilation decomposes, maps, synthesizes, and verifies.
TEST_F(CompilerPipelineTest, QCOProgramCompilesForTarget) {
  auto qc = QCProgram::fromOpenQASMString(qasm::multipleControlledX);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));

  const auto target = makeSparseUCZTarget(true);
  const auto payload = makePayloadSpecification();
  const TargetEnvironment targetEnvironment(target, payload);
  // The supplied environment must replace stale metadata before all passes.
  attachTargetEnvironment(
      qco->module(), TargetEnvironment(makeSparseUCZTarget(false), payload));
  ASSERT_TRUE(mlir::succeeded(qco->compileForTarget(targetEnvironment)));

  auto compiled = qco->module();
  EXPECT_TRUE(verify(compiled).succeeded());
  const auto environment = compiled->getAttrOfType<mlir::mqt::TargetEnvAttr>(
      mlir::mqt::TargetEnvAttr::name);
  ASSERT_TRUE(environment);
  EXPECT_EQ(environment.getPayloadSpecification(),
            payload.materialize(*compiled.getContext()));

  size_t numStatic = 0;
  size_t numDynamic = 0;
  size_t numSwaps = 0;
  size_t numHigherArity = 0;
  compiled.walk([&](Operation* operation) {
    if (auto staticOp = dyn_cast<qco::StaticOp>(operation)) {
      ++numStatic;
      EXPECT_TRUE(llvm::is_contained(
          target.siteIds(),
          static_cast<CompilerTarget::SiteId>(staticOp.getIndex())));
    }
    numDynamic += isa<qco::AllocOp, qtensor::AllocOp>(operation);
    numSwaps += isa<qco::SWAPOp>(operation);
    if (auto unitary = dyn_cast<qco::UnitaryOpInterface>(operation);
        unitary && unitary.getNumQubits() > 2) {
      ++numHigherArity;
    }
  });
  EXPECT_EQ(numStatic, 3);
  EXPECT_EQ(numDynamic, 0);
  EXPECT_EQ(numSwaps, 0);
  EXPECT_EQ(numHigherArity, 0);

  auto unsupportedQC = QCProgram::fromOpenQASMString(qasm::multipleControlledX);
  MQT_ASSERT_SUCCESS(unsupportedQC);
  auto unsupportedQCO = std::move(*unsupportedQC).intoQCO();
  ASSERT_TRUE(mlir::succeeded(unsupportedQCO));
  EXPECT_TRUE(mlir::failed(unsupportedQCO->compileForTarget(
      TargetEnvironment(makeSparseUCZTarget(false), payload))));
}

TEST_F(CompilerPipelineTest, TargetCompilationShrinksTensorAfterUnrolling) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
qubit[8] q;
bit[2] c;
for int i in [2:3] { x q[i]; }
c[0] = measure q[2];
c[1] = measure q[3];
)qasm";
  for (const bool routing : {false, true}) {
    SCOPED_TRACE(routing);
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    const auto target = llvm::cantFail(CompilerTarget::create(
        2,
        routing ? CompilerTarget::Connectivity::fromCouplings({{0, 1}})
                : CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::unrestricted()));
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
        TargetEnvironment(target, makeControlPayloadSpecification({})))));
    EXPECT_TRUE(succeeded(verify(program->module())));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    size_t qubits = 0;
    program->module().walk([&](qco::StaticOp) { ++qubits; });
    EXPECT_EQ(qubits, 2);
    const auto outcomes =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(outcomes));
    ASSERT_EQ(outcomes->size(), 1);
    EXPECT_EQ(outcomes->begin()->first, "11");
  }
}

TEST_F(CompilerPipelineTest, OverCapacityInputsCompileWithoutLayout) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %tensor = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %rest, %q = qtensor.extract %tensor[%c0] : tensor<2x!qco.qubit>
      %out = qco.x %q : !qco.qubit
      qco.sink %out : !qco.qubit
      qtensor.dealloc %rest : tensor<2x!qco.qubit>
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  ASSERT_TRUE(mlir::succeeded(
      program->compileForTarget(TargetEnvironment(target, payload))));
  EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
  EXPECT_TRUE(succeeded(verify(program->module())));
}

TEST_F(CompilerPipelineTest, PreplacedQubitWithoutIndexedPlacementHasNoLayout) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.static 1 : !qco.qubit
      %out = qco.x %q : !qco.qubit
      qco.sink %out : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
  EXPECT_EQ(program->str().find("source_qubit_"), std::string::npos);
}

TEST_F(CompilerPipelineTest, StaticQubitsKeepTheirSitesOnExplicitTopology) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::unrestricted()));
  for (const bool synthesisOnly : {false, true}) {
    for (const int secondSite : {1, 2}) {
      SCOPED_TRACE(synthesisOnly);
      SCOPED_TRACE(secondSite);
      auto program = QCOProgram::fromMLIRString(
          "module { func.func @main() attributes {mqt.entry_point} { "
          "%a = qco.static 0 : !qco.qubit "
          "%b = qco.static " +
          std::to_string(secondSite) +
          " : !qco.qubit "
          "%x, %y = qco.swap %a, %b : !qco.qubit, !qco.qubit "
          "qco.sink %x : !qco.qubit "
          "qco.sink %y : !qco.qubit return } }");
      MQT_ASSERT_SUCCESS(program);
      const TargetEnvironment environment(target, makePayloadSpecification());
      const CompilationOptions ranking{
          .mapping = {.placementRanking = "patterns"},
      };
      EXPECT_EQ(
          succeeded(synthesisOnly
                        ? program->synthesizeForTarget(environment, ranking)
                        : program->compileForTarget(environment, ranking)),
          secondSite == 1);
      if (secondSite == 1) {
        EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
        size_t sites = 0;
        program->module().walk([&](qco::StaticOp) { ++sites; });
        EXPECT_EQ(sites, 2);
      }
    }
  }
}

TEST_F(CompilerPipelineTest, BorrowingPreservesPreplacedExplicitTopology) {
  std::vector<CompilerTarget::Coupling> couplings{{0, 6}};
  for (size_t first = 0; first < 6; ++first) {
    for (size_t second = first + 1; second < 6; ++second) {
      couplings.emplace_back(first, second);
    }
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      7, CompilerTarget::Connectivity::fromCouplings(couplings),
      CompilerTarget::NativeOperations::fromOperations(
          makeSparseUCZTarget(true).operations())));
  const TargetEnvironment environment(target, makePayloadSpecification());
  auto moduleOp =
      QCOProgramBuilder::build(context.get(), [](QCOProgramBuilder& builder) {
        SmallVector<Value> data;
        for (size_t site = 0; site < 6; ++site) {
          data.push_back(builder.staticQubit(site));
        }
        auto ancilla = builder.h(builder.staticQubit(6));
        builder.mcx(ValueRange(data).drop_back(), data.back());
        // Keep the leaf-site ancilla live across the controlled gate.
        return SmallVector<Value>{builder.measure(ancilla).second};
      });
  auto input = QCOProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(succeeded(input));
  EXPECT_TRUE(succeeded(input->compileForTarget(environment)));
}

TEST_F(CompilerPipelineTest, StaticNativeThreeQubitGateSurvives) {
  const auto native =
      llvm::cantFail(CompilerTarget::OperationCapability::create(
          "rccx", 3, 0,
          {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1, 2}))}));
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("measure", 1, 0)),
          native,
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("u", 1, 3)),
      })));
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main(%limit: index) attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 1 : !qco.qubit
      %c = qco.static 2 : !qco.qubit
      %h = qco.h %a : !qco.qubit
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %loop:3 = scf.for %i = %zero to %limit step %one
          iter_args(%u = %h, %v = %b, %w = %c)
          -> (!qco.qubit, !qco.qubit, !qco.qubit) {
        %x, %y, %z = qco.rccx %u, %v, %w : !qco.qubit, !qco.qubit, !qco.qubit
        scf.yield %x, %y, %z : !qco.qubit, !qco.qubit, !qco.qubit
      }
      qco.sink %loop#0 : !qco.qubit
      qco.sink %loop#1 : !qco.qubit
      qco.sink %loop#2 : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive))))));
  EXPECT_TRUE(program->str().find("qco.rccx") != std::string::npos);
  EXPECT_TRUE(StringRef(program->str()).contains("scf.for"));
  EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));

  auto whileProgram = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main(%continue: i1) attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 1 : !qco.qubit
      %c = qco.static 2 : !qco.qubit
      %result:3 = scf.while (%u = %a, %v = %b, %w = %c)
          : (!qco.qubit, !qco.qubit, !qco.qubit)
          -> (!qco.qubit, !qco.qubit, !qco.qubit) {
        %x, %y, %z = qco.rccx %u, %v, %w : !qco.qubit, !qco.qubit, !qco.qubit
        scf.condition(%continue) %x, %y, %z
            : !qco.qubit, !qco.qubit, !qco.qubit
      } do {
      ^bb0(%u: !qco.qubit, %v: !qco.qubit, %w: !qco.qubit):
        %x, %y, %z = qco.rccx %u, %v, %w : !qco.qubit, !qco.qubit, !qco.qubit
        scf.yield %x, %y, %z : !qco.qubit, !qco.qubit, !qco.qubit
      }
      qco.sink %result#0 : !qco.qubit
      qco.sink %result#1 : !qco.qubit
      qco.sink %result#2 : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(whileProgram);
  ASSERT_TRUE(mlir::succeeded(whileProgram->compileForTarget(TargetEnvironment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive))))));
  EXPECT_TRUE(StringRef(whileProgram->str()).contains("scf.while"));
  EXPECT_NE(StringRef(whileProgram->str()).count("qco.rccx"), 0U);

  const auto allocatedTarget = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("measure", 1, 0)),
          llvm::cantFail(CompilerTarget::OperationCapability::create(
              "rccx", 3, 0,
              {
                  llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1, 2})),
                  llvm::cantFail(CompilerTarget::SiteTuple::create({1, 0, 2})),
              })),
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("u", 1, 3)),
      })));
  const TargetEnvironment allocatedEnvironment(
      allocatedTarget, llvm::cantFail(PayloadSpecification::forProgramFormat(
                           ProgramFormat::QIRAdaptive)));
  EXPECT_FALSE(allocatedEnvironment.supportsIndexedQubits());
  auto allocated = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; "
      "h q[0]; for int i in [0:1] { rccx q[i], q[1-i], q[2]; h q[2]; }");
  MQT_ASSERT_SUCCESS(allocated);
  auto allocatedQCO = std::move(*allocated).intoQCO();
  ASSERT_TRUE(succeeded(allocatedQCO));
  ASSERT_TRUE(succeeded(allocatedQCO->compileForTarget(allocatedEnvironment)));
  size_t nativeGates = 0;
  allocatedQCO->module().walk([&](qco::RCCXOp) { ++nativeGates; });
  EXPECT_EQ(nativeGates, 2U);
  EXPECT_FALSE(StringRef(allocatedQCO->str()).contains("scf.for"));
}

TEST_F(CompilerPipelineTest, RestrictedNativeExtraDoesNotBlockDecomposition) {
  using Capability = CompilerTarget::OperationCapability;
  using Connectivity = CompilerTarget::Connectivity;
  const auto native = llvm::cantFail(Capability::create(
      "rccx", 3, 0,
      {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1, 2}))}));
  for (const auto& connectivity : {
           Connectivity::allToAll(),
           Connectivity::fromCouplings({{0, 1}, {1, 2}}),
       }) {
    const auto target = llvm::cantFail(CompilerTarget::create(
        3, connectivity,
        CompilerTarget::NativeOperations::fromOperations({
            native,
            llvm::cantFail(Capability::create("u", 1, 3)),
            llvm::cantFail(Capability::create("cz", 2, 0)),
            llvm::cantFail(Capability::create("measure", 1, 0)),
        })));
    auto result = runDefaultPipeline(
        CompilerInput{OpenQASMProgram(
            "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit[3] c; "
            "h q[0]; rccx q[2], q[1], q[0]; c = measure q;")},
        TargetEnvironment(target,
                          llvm::cantFail(PayloadSpecification::forProgramFormat(
                              ProgramFormat::OpenQASM3))));
    MQT_ASSERT_SUCCESS(result);
    EXPECT_FALSE(StringRef(std::get<OpenQASMProgram>(*result).source())
                     .contains("rccx"));
  }
}

TEST_F(CompilerPipelineTest, IndexedPlacementDecomposesRestrictedNativeExtras) {
  using Capability = CompilerTarget::OperationCapability;
  std::vector<CompilerTarget::SiteTuple> allSites;
  std::vector<CompilerTarget::SiteTuple> allPairs;
  std::vector<CompilerTarget::SiteTuple> forwardPairs;
  for (CompilerTarget::SiteId first = 0; first < 4; ++first) {
    allSites.push_back(
        llvm::cantFail(CompilerTarget::SiteTuple::create({first})));
    for (CompilerTarget::SiteId second = 0; second < 4; ++second) {
      if (first != second) {
        allPairs.push_back(
            llvm::cantFail(CompilerTarget::SiteTuple::create({first, second})));
        if (first < second) {
          forwardPairs.push_back(allPairs.back());
        }
      }
    }
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3, allSites)),
          llvm::cantFail(Capability::create("rxx", 2, 1, forwardPairs)),
          llvm::cantFail(Capability::create("cz", 2, 0, allPairs)),
          llvm::cantFail(Capability::create("measure", 1, 0, allSites)),
          llvm::cantFail(Capability::create(
              "rccx", 3, 0,
              {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 2, 3}))})),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive)));
  ASSERT_EQ(target.synthesisBasis()->entangler->gate,
            CompilerTarget::GateKind::RXX);
  ASSERT_TRUE(environment.supportsIndexedQubits());
  auto placed = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 2 : !qco.qubit
      %c = qco.static 3 : !qco.qubit
      %x, %y, %z = qco.rccx %a, %b, %c : !qco.qubit, !qco.qubit, !qco.qubit
      qco.sink %x : !qco.qubit
      qco.sink %y : !qco.qubit
      qco.sink %z : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(placed);
  ASSERT_TRUE(succeeded(placed->compileForTarget(environment)));
  EXPECT_TRUE(StringRef(placed->str()).contains("qco.rccx"));
  auto placedQC = std::move(*placed).intoQC();
  MQT_ASSERT_SUCCESS(placedQC);
  auto placedQIR = std::move(*placedQC).intoQIR(QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(placedQIR);
  EXPECT_TRUE(succeeded(verify(placedQIR->module())));
  auto input = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[4] q; bit[4] c; "
      "h q[0]; for int repeat in [0:100000] { "
      "for int i in [0:1] { rccx q[i], q[2], q[3]; } } c = measure q;");
  MQT_ASSERT_SUCCESS(input);
  auto program = std::move(*input).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  size_t loops = 0;
  size_t nativeExtras = 0;
  program->module().walk([&](scf::ForOp) { ++loops; });
  program->module().walk([&](qco::RCCXOp) { ++nativeExtras; });
  EXPECT_EQ(loops, 2U);
  EXPECT_EQ(nativeExtras, 0U);
  auto qc = std::move(*program).intoQC();
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(qir);
  auto llvmIR = std::move(*qir).intoLLVMIR();
  MQT_ASSERT_SUCCESS(llvmIR);
  EXPECT_TRUE(StringRef(*llvmIR).contains("!\"backwards_branching\", i2 1"));
}

TEST_F(CompilerPipelineTest,
       PlacedRuntimePauliApproximationExportsAdaptiveQIR) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::fromCouplings({{0, 1}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cx", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %limit = arith.constant 10 : index
      %factor = arith.constant 1.e-6 : f64
      %q0 = qco.static 0 : !qco.qubit
      %q1 = qco.static 1 : !qco.qubit
      %r:2 = scf.for %i = %c0 to %limit step %c1
          iter_args(%a = %q0, %b = %q1) -> (!qco.qubit, !qco.qubit) {
        %n = arith.index_cast %i : index to i64
        %f = arith.sitofp %n : i64 to f64
        %angle = arith.mulf %f, %factor : f64
        %x, %y = qco.rzz(%angle) %a, %b : !qco.qubit, !qco.qubit
        scf.yield %x, %y : !qco.qubit, !qco.qubit
      }
      qco.sink %r#0 : !qco.qubit
      qco.sink %r#1 : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  const TargetEnvironment environment(target, payload);
  EXPECT_FALSE(environment.supportsIndexedQubits());
  ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  size_t branches = 0;
  program->module().walk([&](qco::IfOp) { ++branches; });
  EXPECT_EQ(branches, 1U);
  auto qc = std::move(*program).intoQC();
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(qir);
  auto llvmIR = std::move(*qir).intoLLVMIR();
  MQT_ASSERT_SUCCESS(llvmIR);
  EXPECT_TRUE(StringRef(*llvmIR).contains("fcmp"));
}

TEST_F(CompilerPipelineTest, RuntimePauliApproximationExportsOpenQASM3) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
      })));
  constexpr auto source = R"mlir(module {
    func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
      %q0 = qco.static 0 : !qco.qubit
      %q1 = qco.static 1 : !qco.qubit
      %r0, %r1 = qco.rzz(%theta) %q0, %q1 : !qco.qubit, !qco.qubit
      qco.sink %r0 : !qco.qubit
      qco.sink %r1 : !qco.qubit
      return
    }
  })mlir";
  for (const bool branching : {false, true}) {
    std::vector<ProgramCapability> capabilities;
    if (branching) {
      capabilities.push_back(
          {.id = ProgramCapability::FORWARD_BRANCHING.str()});
    }
    auto payload = llvm::cantFail(PayloadSpecification::create(
        {.id = "openqasm", .version = "3.0"}, capabilities));
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    ASSERT_TRUE(succeeded(
        program->compileForTarget(TargetEnvironment(target, payload))));
    EXPECT_TRUE(succeeded(verify(program->module())));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    size_t branches = 0;
    program->module().walk([&](qco::IfOp) { ++branches; });
    EXPECT_EQ(branches, branching ? 1U : 0U);
    auto qc = std::move(*program).intoQC();
    MQT_ASSERT_SUCCESS(qc);
    auto output = std::move(*qc).intoOpenQASM3();
    MQT_ASSERT_SUCCESS(output);
    EXPECT_TRUE(StringRef(output->source()).contains("theta"));
    EXPECT_EQ(StringRef(output->source()).contains("theta >="), branching);
    EXPECT_TRUE(StringRef(output->source()).contains("cz "));
    if (branching) {
      EXPECT_TRUE(StringRef(output->source()).contains("if ("));
    }
    auto reparsed = QCProgram::fromOpenQASMString(output->source());
    MQT_ASSERT_SUCCESS(reparsed);
    EXPECT_TRUE(succeeded(verify(reparsed->module())));
  }
}

TEST_F(CompilerPipelineTest, IndexedPlacementPreservesSparseSitesAndLoopBody) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %limit = arith.constant 100001 : index
      %tensor = qtensor.alloc(%c2) {mqt.register_name = "qubits"} : tensor<2x!qco.qubit>
      %result = scf.for %i = %c0 to %limit step %c1
          iter_args(%t = %tensor) -> tensor<2x!qco.qubit> {
        %slot = arith.remui %i, %c2 : index
        %rest, %q = qtensor.extract %t[%slot] : tensor<2x!qco.qubit>
        %out = qco.x %q : !qco.qubit
        %updated = qtensor.insert %out into %rest[%slot] : tensor<2x!qco.qubit>
        scf.yield %updated : tensor<2x!qco.qubit>
      }
      %rest, %q = qtensor.extract %result[%c0] : tensor<2x!qco.qubit>
      %out, %bit = qco.measure %q : !qco.qubit
      qco.sink %out : !qco.qubit
      qtensor.dealloc %rest : tensor<2x!qco.qubit>
      return %bit : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(CompilerTarget::create(
      {
          llvm::cantFail(CompilerTarget::Site::create(7)),
          llvm::cantFail(CompilerTarget::Site::create(19)),
          llvm::cantFail(CompilerTarget::Site::create(42)),
      },
      CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::unrestricted()));
  auto qasmProgram = program->copy();
  // OpenQASM expands the loop. A short odd trip count checks the same parity.
  qasmProgram.module().walk([](scf::ForOp loop) {
    OpBuilder builder(loop);
    loop.setUpperBound(
        arith::ConstantIndexOp::create(builder, loop.getLoc(), 5));
  });
  const auto qasmPayload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3));
  ASSERT_TRUE(mlir::succeeded(
      qasmProgram.compileForTarget(TargetEnvironment(target, qasmPayload))));
  const auto outcomes =
      qco::sample(mlir::mqt::getEntryPoint(qasmProgram.module()), 1, 42);
  ASSERT_TRUE(succeeded(outcomes));
  ASSERT_EQ(outcomes->size(), 1);
  EXPECT_EQ(outcomes->begin()->first, "1");
  auto qasmQC = std::move(qasmProgram).intoQC();
  ASSERT_TRUE(mlir::succeeded(qasmQC));
  auto qasm = std::move(*qasmQC).intoOpenQASM3();
  ASSERT_TRUE(mlir::succeeded(qasm));
  EXPECT_TRUE(StringRef(qasm->source()).contains("$7"));
  EXPECT_FALSE(StringRef(qasm->source()).contains("$42"));
  EXPECT_FALSE(StringRef(qasm->source()).contains("for int"));
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
      TargetEnvironment(target, payload),
      {.mapping = {.placementRanking = "patterns"}})));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  SmallVector<uint64_t> sites;
  size_t loops = 0;
  size_t gates = 0;
  program->module().walk(
      [&](qco::StaticOp op) { sites.push_back(op.getIndex()); });
  program->module().walk([&](scf::ForOp) { ++loops; });
  program->module().walk([&](qco::XOp) { ++gates; });
  EXPECT_EQ(sites, (SmallVector<uint64_t>{7, 19}));
  EXPECT_EQ(loops, 1);
  EXPECT_EQ(gates, 1);
  auto qc = std::move(*program).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  EXPECT_TRUE(StringRef(qc->str()).contains("mqt.register_name = \"qubits\""));
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto llvmIR = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR));
  EXPECT_TRUE(StringRef(*llvmIR).contains("\"required_num_qubits\"=\"20\""));
}

TEST_F(CompilerPipelineTest, IndexedPlacementRetainsTargetAndPayloadChecks) {
  constexpr auto source = "OPENQASM 3.0; include \"stdgates.inc\"; "
                          "qubit[2] q; bit[2] c; "
                          "for int i in [0:1] { x q[i]; } c = measure q;";
  using OperationCapability = CompilerTarget::OperationCapability;
  using Native = CompilerTarget::NativeOperations;
  const auto u = llvm::cantFail(OperationCapability::create("u", 1, 3));
  const auto measure =
      llvm::cantFail(OperationCapability::create("measure", 1, 0));
  const auto localMeasure = llvm::cantFail(OperationCapability::create(
      "measure", 1, 0,
      {llvm::cantFail(CompilerTarget::SiteTuple::create({0}))}));
  const auto targetWith =
      [](size_t capacity, const std::vector<OperationCapability>& operations) {
        return llvm::cantFail(CompilerTarget::create(
            capacity, CompilerTarget::Connectivity::allToAll(),
            Native::fromOperations(operations)));
      };
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  for (const auto& [target, expected] : {
           std::pair{targetWith(1, {u, measure}), "target site count"},
           std::pair{targetWith(2, {u, localMeasure}), "target site count"},
           std::pair{targetWith(2, {u}), "measure"},
       }) {
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    std::string diagnostics;
    ScopedDiagnosticHandler handler(program->module().getContext(),
                                    [&](Diagnostic& diagnostic) {
                                      diagnostics += diagnostic.str();
                                      return success();
                                    });
    EXPECT_TRUE(mlir::failed(
        program->compileForTarget(TargetEnvironment(target, payload))));
    EXPECT_TRUE(StringRef(diagnostics).contains(expected)) << diagnostics;
  }
  const auto target = targetWith(2, {u, measure});
  for (const auto format :
       {ProgramFormat::QIRAdaptive, ProgramFormat::OpenQASM3}) {
    auto result = runDefaultPipeline(
        CompilerInput{OpenQASMProgram(source)},
        TargetEnvironment(
            target,
            llvm::cantFail(PayloadSpecification::forProgramFormat(format))));
    MQT_ASSERT_SUCCESS(result);
    if (format == ProgramFormat::OpenQASM3) {
      EXPECT_TRUE(static_cast<bool>(QCProgram::fromOpenQASMString(
          std::get<OpenQASMProgram>(*result).source())));
    } else {
      EXPECT_TRUE(mlir::succeeded(
          std::get<QIRProgram>(std::move(*result)).intoLLVMIR()));
    }
  }
}

// Test: target passes use the canonical environment in textual form.
TEST_F(CompilerPipelineTest, TargetPassesRunFromTextualPipeline) {
  constexpr llvm::StringLiteral source = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
x q;
)";
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));

  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::fromCouplings({}),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  EXPECT_TRUE(mlir::succeeded(
      qco->runPassPipeline("place-and-route{ntrials=1},target-native-synthesis,"
                           "verify-target-conformance",
                           {}, &environment)));
  EXPECT_NE(qco->str().find("qco.static"), std::string::npos);
}

TEST_F(CompilerPipelineTest, StagedPreparationRetainsIdleSourceWireOrder) {
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit[4] q; x q[1];");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  const auto target = llvm::cantFail(
      CompilerTarget::create(4, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-prepare", {}, &environment, true)));
  auto moduleOp = program->module();
  const auto sourceCount =
      moduleOp->getAttrOfType<IntegerAttr>(mlir::mqt::kSourceQubitCountAttr);
  ASSERT_TRUE(sourceCount);
  EXPECT_EQ(sourceCount.getInt(), 4);

  const auto prepared = program->str();
  EXPECT_TRUE(failed(
      program->runPassPipeline("mqt-target-prepare", {}, nullptr, true)));
  EXPECT_EQ(program->str(), prepared);
  ASSERT_TRUE(succeeded(program->runPassPipeline(
      "place-qubits,mqt-target-finalize", {}, nullptr, true)));
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      moduleOp->getAttr("mqt.layout"), [&] { return moduleOp.emitError(); });
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->inputCount, 4);
  EXPECT_EQ(layout->initial.size(), 4);
  auto gates = mlir::mqt::getEntryPoint(moduleOp).getOps<qco::XOp>();
  ASSERT_TRUE(llvm::hasSingleElement(gates));
  auto x = *gates.begin();
  auto site = x.getQubitIn().getDefiningOp<qco::StaticOp>();
  ASSERT_TRUE(site);
  EXPECT_EQ(layout->initial[1], site.getIndex());
  EXPECT_EQ(program->str().find("source_qubit_"), std::string::npos);
}

TEST_F(CompilerPipelineTest, StagedCompilationRestoresExecutionTarget) {
  using Capability = CompilerTarget::OperationCapability;
  using SiteTuple = CompilerTarget::SiteTuple;
  const std::vector sites{
      llvm::cantFail(SiteTuple::create({0})),
      llvm::cantFail(SiteTuple::create({1})),
  };
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3, sites)),
          llvm::cantFail(Capability::create("measure", 1, 0, sites)),
          llvm::cantFail(Capability::create(
              "cz", 2, 0, {llvm::cantFail(SiteTuple::create({0, 1}))})),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit[2] q; "
      "h q[0]; cx q[0], q[1];");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-prepare", {}, &environment, true)));
  const auto original =
      environment.materialize(*program->module().getContext());
  const auto staged =
      program->module()->getAttrOfType<mlir::mqt::TargetEnvAttr>(
          mlir::mqt::TargetEnvAttr::name);
  ASSERT_TRUE(staged);
  EXPECT_EQ(staged.getCompilationTarget(), original.getCompilationTarget());
  const TargetEnvironmentAnalysis prepared(program->module());
  ASSERT_TRUE(prepared);
  EXPECT_EQ(prepared.environment().target().numSites(), 2);

  auto unplaced = program->copy();
  EXPECT_TRUE(failed(
      unplaced.runPassPipeline("mqt-target-finalize", {}, nullptr, true)));
  EXPECT_EQ(unplaced.module()->getAttr(mlir::mqt::TargetEnvAttr::name), staged);

  auto replayed = QCOProgram::fromMLIRString(program->str());
  MQT_ASSERT_SUCCESS(replayed);
  ASSERT_TRUE(succeeded(replayed->runPassPipeline(
      "place-qubits,mqt-target-finalize,verify-target-conformance", {}, nullptr,
      true)));
  auto moduleOp = replayed->module();
  EXPECT_EQ(moduleOp->getAttr(mlir::mqt::TargetEnvAttr::name),
            environment.materialize(*moduleOp.getContext()));
  EXPECT_TRUE(succeeded(verify(moduleOp)));
}

TEST_F(CompilerPipelineTest, ExplicitRetargetAbandonsStagedTargetRestoration) {
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit q; x q;");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  const auto first = llvm::cantFail(CompilerTarget::SiteTuple::create({0}));
  const auto u = llvm::cantFail(
      CompilerTarget::OperationCapability::create("u", 1, 3, {first}));
  const auto originalTarget = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({u})));
  const TargetEnvironment original(originalTarget, makePayloadSpecification());
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-prepare", {}, &original, true)));
  ASSERT_EQ(TargetEnvironmentAnalysis(program->module())
                .environment()
                .target()
                .numSites(),
            1);
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment replacement(target, makePayloadSpecification());
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("place-qubits", {}, &replacement, true)));
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-finalize", {}, nullptr, true)));
  EXPECT_EQ(program->module()->getAttr(mlir::mqt::TargetEnvAttr::name),
            replacement.materialize(*program->module().getContext()));
}

// Test: all-to-all target compilation uses compact placement.
TEST_F(CompilerPipelineTest, QCOProgramUsesCompactAllToAllPlacement) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
)";
  auto qc = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));

  std::vector sites{
      llvm::cantFail(CompilerTarget::Site::create(2472)),
      llvm::cantFail(CompilerTarget::Site::create(18449)),
      llvm::cantFail(CompilerTarget::Site::create(65535)),
  };
  const auto target = llvm::cantFail(CompilerTarget::create(
      std::move(sites), CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::unrestricted()));
  ASSERT_TRUE(mlir::succeeded(qco->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));

  auto compiled = qco->module();
  EXPECT_TRUE(verify(compiled).succeeded());

  llvm::SmallVector<int64_t> staticSites;
  size_t numDynamic = 0;
  size_t numSwaps = 0;
  compiled.walk([&](Operation* operation) {
    if (auto staticOp = dyn_cast<qco::StaticOp>(operation)) {
      staticSites.emplace_back(staticOp.getIndex());
    }
    numDynamic += isa<qco::AllocOp, qtensor::AllocOp>(operation);
    numSwaps += isa<qco::SWAPOp>(operation);
  });
  EXPECT_EQ(staticSites, (llvm::SmallVector<int64_t>{2472, 18449}));
  EXPECT_EQ(numDynamic, 0);
  EXPECT_EQ(numSwaps, 0);
}

} // namespace mqt::test::compiler::target_layout
