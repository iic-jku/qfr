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
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"

#include "CompilerPipelineTest.h"
#include "Support/IRVerification.h"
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
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::test::compiler::payload_control {

using namespace mlir;

constexpr llvm::StringLiteral QCO_INDEX_SWITCH_SOURCE = R"mlir(
  module {
    func.func @main(%selector: index) -> i64 attributes {mqt.entry_point} {
      %q0 = qco.alloc : !qco.qubit
      %state, %q1 = qco.index_switch %selector -> (i64, !qco.qubit)
      case 0 args(%arg0 = %q0) {
        %q2 = qco.x %arg0 : !qco.qubit
        %value = arith.constant 0 : i64
        qco.yield %value, %q2 : i64, !qco.qubit
      }
      case 1 args(%arg0 = %q0) {
        %q2 = qco.h %arg0 : !qco.qubit
        %value = arith.constant 1 : i64
        qco.yield %value, %q2 : i64, !qco.qubit
      }
      default args(%arg0 = %q0) {
        %value = arith.constant 2 : i64
        qco.yield %value, %arg0 : i64, !qco.qubit
      }
      qco.sink %q1 : !qco.qubit
      return %state : i64
    }
  }
)mlir";

[[nodiscard]] static std::string
makePayloadSwitchSource(size_t cases, bool quantum,
                        StringRef lastCaseBody = {}) {
  std::string source = "module {\n";
  if (!lastCaseBody.empty()) {
    source += "func.func private @effect()\n";
  }
  source += "func.func @select(%selector: index, %condition: i1) -> i64 "
            "attributes {mqt.entry_point} {\n";
  if (quantum) {
    source += "%q = qco.alloc : !qco.qubit\n";
  }
  source +=
      quantum
          ? "%result, %out = qco.index_switch %selector -> (i64, !qco.qubit)\n"
          : "%result = scf.index_switch %selector -> i64\n";
  for (size_t i = 0; i <= cases; ++i) {
    source += i == cases ? "default" : "case " + std::to_string(i);
    source += quantum ? " args(%arg = %q) {\n" : " {\n";
    if (i + 1 == cases) {
      source += lastCaseBody.str();
    }
    source += "%value = arith.constant " +
              (i == cases ? "-1" : std::to_string(i)) + " : i64\n";
    source += quantum ? "qco.yield %value, %arg : i64, !qco.qubit\n}\n"
                      : "scf.yield %value : i64\n}\n";
  }
  if (quantum) {
    source += "qco.sink %out : !qco.qubit\n";
  }
  return source + "return %result : i64\n}\n}\n";
}

TEST_F(CompilerPipelineTest, PayloadControlRequiresValidSpecification) {
  auto qc = QCProgram::fromMLIRString(
      "module { func.func @main() attributes {mqt.entry_point} { return } }");
  MQT_ASSERT_SUCCESS(qc);
  for (const auto* pass : {
           "unroll-loops-for-payload",
           "legalize-control-flow",
           "legalize-qco-control-flow",
       }) {
    for (const auto* option : {"", "{payload-spec=unit}"}) {
      EXPECT_TRUE(
          failed(runPassPipeline(qc->module(), std::string(pass) + option)));
    }
  }
}

// Handwritten MLIR isolates unsupported-input and capability-boundary behavior.
// Frontend-backed cases below are named FromOpenQASM.
TEST_F(CompilerPipelineTest,
       PayloadControlRejectsUnsupportedResidualOperations) {
  constexpr llvm::StringLiteral forwardBranch = R"mlir(
    module {
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.if %condition args(%arg0 = %q0) -> (!qco.qubit) {
          %q2 = qco.x %arg0 : !qco.qubit
          qco.yield %q2 : !qco.qubit
        } else args(%arg0 = %q0) {
          qco.yield %arg0 : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral countedLoop = R"mlir(
    module {
      func.func @main(%upper: index) attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = scf.for %index = %c0 to %upper step %c1
            iter_args(%arg0 = %q0) -> (!qco.qubit) {
          %q2 = qco.x %arg0 : !qco.qubit
          scf.yield %q2 : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral conditionalLoop = R"mlir(
    module {
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        %q0 = qco.alloc : !qco.qubit
        %q1 = scf.while (%arg0 = %q0) : (!qco.qubit) -> !qco.qubit {
          scf.condition(%condition) %arg0 : !qco.qubit
        } do {
        ^bb0(%arg0: !qco.qubit):
          %q2 = qco.x %arg0 : !qco.qubit
          scf.yield %q2 : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";

  const auto payload = makeControlPayloadSpecification({}, true);
  const std::vector<std::pair<llvm::StringRef, llvm::StringRef>> cases{
      {forwardBranch, "qco.if"},
      {countedLoop, "scf.for"},
      {conditionalLoop, "scf.while"},
      {QCO_INDEX_SWITCH_SOURCE, "qco.index_switch"},
  };
  for (const auto& [source, operation] : cases) {
    SCOPED_TRACE(operation.str());
    auto program = QCOProgram::fromMLIRString(source.str());
    MQT_ASSERT_SUCCESS(program);
    std::string diagnostics;
    EXPECT_FALSE(
        compileForTargetWithDiagnostics(*program, payload, diagnostics));
    EXPECT_TRUE(StringRef(diagnostics).contains(operation)) << diagnostics;
  }

  const std::vector<ProgramCapability> invalid{
      {.id = "forward-branching", .value = 1},
      {
          .id = "forward-branching",
          .constraints = {{.id = "max-case-count", .value = 1}},
      },
      {
          .id = "forward-branching",
          .constraints = {{.id = "max-control-flow-nesting-depth", .value = 0}},
      },
  };
  for (const auto& capability : invalid) {
    SCOPED_TRACE(capability.id);
    auto program = QCOProgram::fromMLIRString(forwardBranch.str());
    MQT_ASSERT_SUCCESS(program);
    std::string diagnostics;
    EXPECT_FALSE(compileForTargetWithDiagnostics(
        *program, makeControlPayloadSpecification({capability}), diagnostics));
    EXPECT_TRUE(StringRef(diagnostics).contains("qco.if")) << diagnostics;
  }
}

TEST_F(CompilerPipelineTest,
       PayloadControlFromOpenQASMUsesInclusiveIterationConstraint) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
for int i in [0:2] { x q; }
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto input = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(input));
  ASSERT_TRUE(StringRef(input->str()).contains("scf.for"));
  const auto payload = [](const uint64_t maximum) {
    return makeControlPayloadSpecification({
        {
            .id = "counted-iteration",
            .constraints = {{.id = "max-iteration-count", .value = maximum}},
        },
    });
  };

  auto atBoundary = input->copy();
  ASSERT_TRUE(mlir::succeeded(atBoundary.compileForTarget(
      TargetEnvironment(makeUnrestrictedTarget(), payload(3)))));
  EXPECT_TRUE(StringRef(atBoundary.str()).contains("scf.for"));

  auto aboveBoundary = std::move(*input);
  ASSERT_TRUE(mlir::succeeded(aboveBoundary.compileForTarget(
      TargetEnvironment(makeUnrestrictedTarget(), payload(2)))));
  EXPECT_FALSE(StringRef(aboveBoundary.str()).contains("scf.for"));
}

TEST_F(CompilerPipelineTest,
       PayloadControlFromOpenQASMUnrollsNewlyStaticNestedLoops) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
for int outer in [0:2] {
  for int inner in [0:outer - 1] {
    if (inner == 0) { x q; }
    else { h q; }
  }
}
)qasm";

  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  ASSERT_EQ(StringRef(program->str()).count("scf.for"), 2U);
  ASSERT_TRUE(StringRef(program->str()).contains("qco.if"));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
      makeUnrestrictedTarget(), makeControlPayloadSpecification({}, true)))));
  EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
  EXPECT_FALSE(StringRef(program->str()).contains("qco.if"));
}

TEST_F(CompilerPipelineTest,
       PayloadControlFromOpenQASMUnrollsStatePermutation) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
int a = 0;
int b = 1;
for int i in [0:2] {
  int tmp = a;
  a = b;
  b = tmp;
}
rx(a) q;
bit c;
c = measure q;
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
      makeUnrestrictedTarget(), makeControlPayloadSpecification({})))));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
  auto entry = program->module().lookupSymbol<func::FuncOp>("main");
  auto result = cast<func::ReturnOp>(entry.getBody().front().getTerminator());
  for (auto [operand, expected] :
       llvm::zip_equal(result.getOperands().take_front(2), std::array{1, 0})) {
    IntegerAttr value;
    ASSERT_TRUE(matchPattern(operand, m_Constant(&value)));
    EXPECT_EQ(value.getInt(), expected);
  }
}

TEST_F(CompilerPipelineTest, PayloadControlFromOpenQASMRecoversCountedWhile) {
  auto qc = QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.1;
    include "stdgates.inc";
    qubit q;
    int i = 2;
    while (i < 10) { x q; i += 3; }
  )qasm");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(StringRef(program->str()).contains("scf.while"));
  ASSERT_TRUE(succeeded(program->compileForTarget(TargetEnvironment(
      makeUnrestrictedTarget(), makeControlPayloadSpecification({})))));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  EXPECT_FALSE(StringRef(program->str()).contains("scf.while"));
  EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
  auto entry = program->module().lookupSymbol<func::FuncOp>("main");
  auto result = cast<func::ReturnOp>(entry.getBody().front().getTerminator());
  ASSERT_EQ(result.getNumOperands(), 1U);
  IntegerAttr value;
  ASSERT_TRUE(matchPattern(result.getOperand(0), m_Constant(&value)));
  EXPECT_EQ(value.getInt(), 11);
}

TEST_F(CompilerPipelineTest, PayloadControlRecoversStaticWhileState) {
  struct LoopCase {
    StringRef type;
    int64_t lower;
    int64_t upper;
    int64_t step;
    int64_t exit;
    int64_t sum;
    size_t iterations;
  };
  for (const auto& test : {
           LoopCase{"index", 0, 3, 1, 3, 3, 3},
           LoopCase{"i64", 2, 10, 3, 11, 15, 3},
           LoopCase{"i64", 8, 2, 3, 8, 0, 0},
           LoopCase{"i64", -4, 4, 3, 5, -3, 3},
           LoopCase{"i8", -128, -2, 63, -2, 63, 2},
       }) {
    for (StringRef capability : {"", "counted-iteration", "conditional-loop"}) {
      SCOPED_TRACE(llvm::formatv("{0}: {1}:{2}:{3}, capability={4}", test.type,
                                 test.lower, test.upper, test.step, capability)
                       .str());
      auto program = QCOProgram::fromMLIRString(
          llvm::formatv(R"mlir(module {{
            func.func @main() -> ({0}, {0}) attributes {{mqt.entry_point} {{
              %q = qco.alloc : !qco.qubit
              %lb = arith.constant {1} : {0}
              %ub = arith.constant {2} : {0}
              %step = arith.constant {3} : {0}
              %zero = arith.constant 0 : {0}
              %out:3 = scf.while (%sum = %zero, %i = %lb, %wire = %q)
                  : ({0}, {0}, !qco.qubit) -> ({0}, {0}, !qco.qubit) {{
                %condition = arith.cmpi {4} : {0}
                scf.condition(%condition) %sum, %i, %wire
                    : {0}, {0}, !qco.qubit
              } do {{
              ^bb0(%sum: {0}, %i: {0}, %wire: !qco.qubit):
                %next = arith.addi %i, %step : {0}
                %total = arith.addi %sum, %i : {0}
                %updated = qco.x %wire : !qco.qubit
                scf.yield %total, %next, %updated : {0}, {0}, !qco.qubit
              }
              qco.sink %out#2 : !qco.qubit
              return %out#1, %out#0 : {0}, {0}
            }
          })mlir",
                        test.type, test.lower, test.upper, test.step,
                        test.lower < 0 ? "sgt, %ub, %i" : "slt, %i, %ub")
              .str());
      MQT_ASSERT_SUCCESS(program);
      ASSERT_TRUE(succeeded(verify(program->module())));
      ASSERT_TRUE(succeeded(qco::verifyLinearity(program->module())));
      attachTargetEnvironment(
          program->module(),
          TargetEnvironment(makeUnrestrictedTarget(),
                            makeControlPayloadSpecification(
                                capability.empty()
                                    ? std::vector<ProgramCapability>{}
                                    : std::vector<ProgramCapability>{
                                          {.id = capability.str()},
                                      })));
      if (capability == "conditional-loop") {
        ASSERT_TRUE(succeeded(program->runPassPipeline(
            "unroll-loops-for-payload{max-operations=0},"
            "legalize-qco-control-flow")));
        EXPECT_TRUE(succeeded(verify(program->module())));
        EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
        EXPECT_TRUE(StringRef(program->str()).contains("scf.while"));
        EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
        continue;
      }
      ASSERT_TRUE(succeeded(program->runPassPipeline(
          "unroll-loops-for-payload,legalize-qco-control-flow")));
      EXPECT_TRUE(succeeded(verify(program->module())));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
      EXPECT_FALSE(StringRef(program->str()).contains("scf.while"));
      auto entry = program->module().lookupSymbol<func::FuncOp>("main");
      auto result =
          cast<func::ReturnOp>(entry.getBody().front().getTerminator());
      IntegerAttr exit;
      ASSERT_TRUE(matchPattern(result.getOperand(0), m_Constant(&exit)));
      EXPECT_EQ(exit.getInt(), test.exit);
      if (capability.empty()) {
        EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
        IntegerAttr sum;
        ASSERT_TRUE(matchPattern(result.getOperand(1), m_Constant(&sum)));
        EXPECT_EQ(sum.getInt(), test.sum);
        size_t gates = 0;
        program->module().walk([&](qco::XOp) { ++gates; });
        EXPECT_EQ(gates, test.iterations);
      } else {
        size_t loops = 0;
        program->module().walk([&](scf::ForOp loop) {
          ++loops;
          ASSERT_TRUE(loop.getStaticTripCount());
          EXPECT_EQ(loop.getStaticTripCount()->getZExtValue(), test.iterations);
        });
        if (test.iterations > 0) {
          EXPECT_EQ(loops, 1U);
        }
      }
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadControlLeavesUnprovenWhileLoops) {
  for (const auto& [predicate, lower, upper, step] : {
           std::tuple{"slt", 0, 3, 0},
           std::tuple{"slt", 0, 3, -1},
           std::tuple{"slt", 125, 127, 3},
           std::tuple{"sle", 125, 127, 1},
           std::tuple{"ult", 0, 3, 1},
       }) {
    auto source = llvm::formatv(R"mlir(module {{
      func.func @main() -> i8 attributes {{mqt.entry_point} {{
        %q = qco.alloc : !qco.qubit
        %lb = arith.constant {1} : i8
        %ub = arith.constant {2} : i8
        %step = arith.constant {3} : i8
        %out:2 = scf.while (%i = %lb, %wire = %q)
            : (i8, !qco.qubit) -> (i8, !qco.qubit) {{
          %condition = arith.cmpi {0}, %i, %ub : i8
          scf.condition(%condition) %i, %wire : i8, !qco.qubit
        } do {{
        ^bb0(%i: i8, %wire: !qco.qubit):
          %next = arith.addi %i, %step : i8
          %updated = qco.x %wire : !qco.qubit
          scf.yield %next, %updated : i8, !qco.qubit
        }
        qco.sink %out#1 : !qco.qubit
        return %out#0 : i8
      }
    })mlir",
                                predicate, lower, upper, step)
                      .str();
    SCOPED_TRACE(source);
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    attachTargetEnvironment(
        program->module(),
        TargetEnvironment(makeUnrestrictedTarget(),
                          makeControlPayloadSpecification({})));
    ASSERT_TRUE(
        succeeded(program->runPassPipeline("unroll-loops-for-payload")));
    EXPECT_TRUE(succeeded(verify(program->module())));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    EXPECT_TRUE(StringRef(program->str()).contains("scf.while"));
    EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
    ScopedDiagnosticHandler handler(program->module()->getContext(),
                                    [](Diagnostic&) { return success(); });
    EXPECT_TRUE(failed(program->runPassPipeline("legalize-qco-control-flow")));
  }
}

TEST_F(CompilerPipelineTest,
       PayloadControlUnrollsTerminatorOnlyInductionValue) {
  constexpr llvm::StringLiteral source = R"mlir(
    module {
      func.func @main() -> index attributes {mqt.entry_point} {
        %lb = arith.constant 2 : index
        %ub = arith.constant 10 : index
        %step = arith.constant 3 : index
        %out = scf.for %i = %lb to %ub step %step
            iter_args(%value = %lb) -> (index) {
          scf.yield %i : index
        }
        return %out : index
      }
    }
  )mlir";
  auto program = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(program);
  attachTargetEnvironment(
      program->module(),
      TargetEnvironment(makeUnrestrictedTarget(),
                        makeControlPayloadSpecification({})));
  ASSERT_TRUE(
      mlir::succeeded(program->runPassPipeline("unroll-loops-for-payload")));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
  auto entry = program->module().lookupSymbol<func::FuncOp>("main");
  auto result = cast<func::ReturnOp>(entry.getBody().front().getTerminator());
  IntegerAttr value;
  ASSERT_TRUE(matchPattern(result.getOperand(0), m_Constant(&value)));
  EXPECT_EQ(value.getInt(), 8);
}

TEST_F(CompilerPipelineTest, PayloadControlPromotesNestedSingleIterationState) {
  constexpr llvm::StringLiteral source = R"mlir(
    module {
      func.func private @observe(index, index)
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %large = arith.constant 70000 : index
        %result = scf.for %outer = %c2 to %c3 step %c1
            iter_args(%arg = %q) -> (!qco.qubit) {
          %condition = arith.cmpi ne, %outer, %c2 : index
          scf.if %condition {
            scf.for %unused = %c0 to %large step %c1 {
              func.call @observe(%unused, %unused) : (index, index) -> ()
            }
          }
          %next = scf.for %inner = %outer to %c3 step %c1
              iter_args(%innerArg = %arg) -> (!qco.qubit) {
            func.call @observe(%outer, %inner) : (index, index) -> ()
            %x = qco.x %innerArg : !qco.qubit
            scf.yield %x : !qco.qubit
          }
          scf.yield %next : !qco.qubit
        }
        qco.sink %result : !qco.qubit
        return
      }
    }
  )mlir";
  auto program = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(program);
  attachTargetEnvironment(
      program->module(),
      TargetEnvironment(makeUnrestrictedTarget(),
                        makeControlPayloadSpecification({})));
  ASSERT_TRUE(
      mlir::succeeded(program->runPassPipeline("unroll-loops-for-payload")));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
  auto entry = program->module().lookupSymbol<func::FuncOp>("main");
  auto calls = entry.getOps<func::CallOp>();
  ASSERT_TRUE(llvm::hasSingleElement(calls));
  auto call = *calls.begin();
  for (Value operand : call.getOperands()) {
    IntegerAttr value;
    ASSERT_TRUE(matchPattern(operand, m_Constant(&value)));
    EXPECT_EQ(value.getInt(), 2);
  }
  auto sinks = entry.getOps<qco::SinkOp>();
  ASSERT_TRUE(llvm::hasSingleElement(sinks));
  auto sink = *sinks.begin();
  auto gate = sink.getQubit().getDefiningOp<qco::XOp>();
  ASSERT_TRUE(gate);
  EXPECT_TRUE(gate.getQubitIn().getDefiningOp<qco::AllocOp>());
}

TEST_F(CompilerPipelineTest,
       PayloadWithoutIndexedQubitsSpecializesTensorLoops) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %tensor = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %result = scf.for %i = %c0 to %c2 step %c1
          iter_args(%t = %tensor) -> tensor<2x!qco.qubit> {
        %rest, %q = qtensor.extract %t[%i] : tensor<2x!qco.qubit>
        %out = qco.x %q : !qco.qubit
        %updated = qtensor.insert %out into %rest[%i] : tensor<2x!qco.qubit>
        scf.yield %updated : tensor<2x!qco.qubit>
      }
      qtensor.dealloc %result : tensor<2x!qco.qubit>
      %q = qco.alloc : !qco.qubit
      %out = scf.for %i = %c0 to %c2 step %c1
          iter_args(%arg = %q) -> !qco.qubit {
        %next = qco.x %arg : !qco.qubit
        scf.yield %next : !qco.qubit
      }
      qco.sink %out : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  attachTargetEnvironment(
      program->module(),
      TargetEnvironment(
          makeUnrestrictedTarget(),
          makeControlPayloadSpecification(
              {{.id = ProgramCapability::COUNTED_ITERATION.str()}})));
  ASSERT_TRUE(
      mlir::succeeded(program->runPassPipeline("unroll-loops-for-payload")));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  size_t loops = 0;
  program->module().walk([&](scf::ForOp loop) {
    ++loops;
    EXPECT_TRUE(isa<qco::QubitType>(loop.getResult(0).getType()));
  });
  EXPECT_EQ(loops, 1);
}

TEST_F(CompilerPipelineTest, PayloadSpecializesInnerTensorSweepWithinBudget) {
  for (const uint64_t budget : {5U, 6U}) {
    auto program = QCOProgram::fromMLIRString(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c3 = arith.constant 3 : index
        %c100 = arith.constant 100 : index
        %tensor = qtensor.alloc(%c3) : tensor<3x!qco.qubit>
        %result = scf.for %i = %c0 to %c100 step %c1
            iter_args(%outer = %tensor) -> tensor<3x!qco.qubit> {
          %middle = scf.for %k = %c0 to %c100 step %c1
              iter_args(%middleTensor = %outer) -> tensor<3x!qco.qubit> {
            %sweep = scf.for %j = %c0 to %c3 step %c1
                iter_args(%inner = %middleTensor) -> tensor<3x!qco.qubit> {
              %rest, %q = qtensor.extract %inner[%j] : tensor<3x!qco.qubit>
              %out = qco.x %q : !qco.qubit
              %updated = qtensor.insert %out into %rest[%j]
                  : tensor<3x!qco.qubit>
              scf.yield %updated : tensor<3x!qco.qubit>
            }
            scf.yield %sweep : tensor<3x!qco.qubit>
          }
          scf.yield %middle : tensor<3x!qco.qubit>
        }
        qtensor.dealloc %result : tensor<3x!qco.qubit>
        return
      }
    })mlir");
    MQT_ASSERT_SUCCESS(program);
    attachTargetEnvironment(
        program->module(),
        TargetEnvironment(
            makeUnrestrictedTarget(),
            makeControlPayloadSpecification(
                {{.id = ProgramCapability::COUNTED_ITERATION.str()}})));
    ScopedDiagnosticHandler handler(program->module()->getContext(),
                                    [](Diagnostic&) { return success(); });
    EXPECT_EQ(succeeded(program->runPassPipeline(
                  "unroll-loops-for-payload{max-operations=" +
                  std::to_string(budget) + "}")),
              budget == 6U);
    EXPECT_TRUE(succeeded(verify(program->module())));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    if (budget == 6U) {
      size_t loops = 0;
      program->module().walk([&](scf::ForOp loop) {
        ++loops;
        EXPECT_EQ(loop.getStaticTripCount()->getZExtValue(), 100U);
        EXPECT_TRUE(llvm::all_of(loop.getResultTypes(), [](Type type) {
          return isa<qco::QubitType>(type);
        }));
      });
      EXPECT_EQ(loops, 2U);
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadSpecializationRemovesIdentityRepetition) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c100 = arith.constant 100 : index
      %a = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
      %b = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
      %out:2 = scf.for %i = %c0 to %c100 step %c1
          iter_args(%x = %a, %y = %b)
          -> (tensor<1x!qco.qubit>, tensor<1x!qco.qubit>) {
        %inner:2 = scf.for %j = %c0 to %c2 step %c1
            iter_args(%u = %x, %v = %y)
            -> (tensor<1x!qco.qubit>, tensor<1x!qco.qubit>) {
          scf.yield %u, %v : tensor<1x!qco.qubit>, tensor<1x!qco.qubit>
        }
        scf.yield %inner#0, %inner#1
            : tensor<1x!qco.qubit>, tensor<1x!qco.qubit>
      }
      qtensor.dealloc %out#0 : tensor<1x!qco.qubit>
      qtensor.dealloc %out#1 : tensor<1x!qco.qubit>
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  attachTargetEnvironment(
      program->module(),
      TargetEnvironment(
          makeUnrestrictedTarget(),
          makeControlPayloadSpecification(
              {{.id = ProgramCapability::COUNTED_ITERATION.str()}})));
  ASSERT_TRUE(succeeded(program->runPassPipeline("unroll-loops-for-payload")));
  EXPECT_TRUE(succeeded(verify(program->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
  EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
}

TEST_F(CompilerPipelineTest, PayloadSpecializesDependentOuterLoops) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  for (const auto& [body, retainsLoop] : {
           std::pair{
               StringRef(
                   "for int i in [0:2] { for int j in [0:i] { x q[j]; } }"),
               false},
           std::pair{
               StringRef(
                   "float theta = 0.13; for int i in [0:2] { "
                   "for int j in [0:2] { rx(theta) q[j]; } "
                   "ctrl(2) @ p(theta) q[0], q[1], q[2]; theta *= 0.5; }"),
               true},
       }) {
    SCOPED_TRACE(body.str());
    const std::string source =
        "OPENQASM 3.1; include \"stdgates.inc\"; qubit[3] q; " + body.str();
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    ASSERT_TRUE(StringRef(program->str()).contains("scf.for"));
    auto package = llvm::cantFail(dd::Package::create(3));
    const auto expectedDD = qco::buildFunctionality(
        mlir::mqt::getEntryPoint(program->module()), *package);
    ASSERT_TRUE(succeeded(expectedDD));
    const auto expected = llvm::cantFail(dd::getMatrix(*expectedDD, 3));
    package->decRef(*expectedDD);
    ASSERT_TRUE(succeeded(program->compileForTarget(TargetEnvironment(
        target, makeControlPayloadSpecification(
                    {{.id = ProgramCapability::COUNTED_ITERATION.str()}})))));
    EXPECT_EQ(StringRef(program->str()).contains("scf.for"), retainsLoop);
    EXPECT_TRUE(succeeded(verify(program->module())));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        program->module()->getAttr("mqt.layout"),
        [&] { return program->module().emitError(); });
    ASSERT_TRUE(succeeded(layout));
    const auto actualDD = qco::buildFunctionality(
        mlir::mqt::getEntryPoint(program->module()), *package);
    ASSERT_TRUE(succeeded(actualDD));
    const auto actual = llvm::cantFail(dd::getMatrix(*actualDD, 3));
    package->decRef(*actualDD);
    const auto physicalIndex = [&](size_t basis, bool output) {
      size_t physical = 0;
      for (auto [qubit, initial] : llvm::enumerate(layout->initial)) {
        const auto site =
            output && layout->routing ? (*layout->routing)[initial] : initial;
        physical |= ((basis >> qubit) & 1U) << static_cast<size_t>(site);
      }
      return physical;
    };
    for (size_t row = 0; row < 8; ++row) {
      for (size_t column = 0; column < 8; ++column) {
        EXPECT_LE(
            std::abs(
                actual[physicalIndex(row, true)][physicalIndex(column, false)] -
                expected[row][column]),
            1e-12);
      }
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadControlBoundsFullUnrolling) {
  constexpr llvm::StringLiteral source = R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %limit = arith.constant 1000000002 : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = scf.for %index = %c0 to %limit step %c1
            iter_args(%arg0 = %q0) -> (!qco.qubit) {
          %q2 = qco.x %arg0 : !qco.qubit
          scf.yield %q2 : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";
  auto program = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(program);
  std::string diagnostics;
  EXPECT_FALSE(compileForTargetWithDiagnostics(
      *program, makeControlPayloadSpecification({}, true), diagnostics));
  EXPECT_TRUE(
      StringRef(diagnostics).contains("1000000000 loop-body operations"))
      << diagnostics;

  constexpr llvm::StringLiteral nonconstantBounds = R"mlir(
    module {
      func.func @main(%lower: index) attributes {mqt.entry_point} {
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %upper = arith.addi %lower, %c2 overflow<nsw> : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = scf.for %index = %lower to %upper step %c1
            iter_args(%arg0 = %q0) -> (!qco.qubit) {
          %q2 = qco.x %arg0 : !qco.qubit
          scf.yield %q2 : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";
  auto unsafe = QCOProgram::fromMLIRString(nonconstantBounds.str());
  MQT_ASSERT_SUCCESS(unsafe);
  EXPECT_FALSE(compileForTargetWithDiagnostics(
      *unsafe, makeControlPayloadSpecification({}, true), diagnostics));
  EXPECT_TRUE(StringRef(diagnostics).contains("scf.for")) << diagnostics;

  constexpr llvm::StringLiteral overflowingRange = R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %min = arith.constant -9223372036854775808 : index
        %max = arith.constant 9223372036854775807 : index
        %c1 = arith.constant 1 : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = scf.for %index = %min to %max step %c1
            iter_args(%arg0 = %q0) -> (!qco.qubit) {
          %q2 = qco.x %arg0 : !qco.qubit
          scf.yield %q2 : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";
  auto overflowing = QCOProgram::fromMLIRString(overflowingRange.str());
  MQT_ASSERT_SUCCESS(overflowing);
  diagnostics.clear();
  ASSERT_TRUE(compileForTargetWithDiagnostics(
      *overflowing,
      makeControlPayloadSpecification({{.id = "counted-iteration"}}),
      diagnostics));
  size_t largeLoops = 0U;
  overflowing->module().walk([&](scf::ForOp loop) {
    const auto trips = loop.getStaticTripCount();
    ASSERT_TRUE(trips);
    EXPECT_EQ(trips->getZExtValue(), std::numeric_limits<uint64_t>::max());
    ++largeLoops;
  });
  EXPECT_EQ(largeLoops, 1U);
}

TEST_F(CompilerPipelineTest, PayloadControlChecksUnrolledStepWidth) {
  struct LoopCase {
    int64_t lower;
    int64_t upper;
    int64_t step;
    bool unsignedComparison;
    bool safe;
  };
  for (const auto& test : {
           LoopCase{
               .lower = -120,
               .upper = 110,
               .step = 80,
               .unsignedComparison = false,
               .safe = false,
           },
           LoopCase{
               .lower = -120,
               .upper = -10,
               .step = 40,
               .unsignedComparison = false,
               .safe = true,
           },
           LoopCase{
               .lower = -120,
               .upper = -120,
               .step = 40,
               .unsignedComparison = false,
               .safe = true,
           },
           LoopCase{
               .lower = -120,
               .upper = -119,
               .step = 40,
               .unsignedComparison = false,
               .safe = true,
           },
           LoopCase{
               .lower = 128,
               .upper = 160,
               .step = 10,
               .unsignedComparison = true,
               .safe = true,
           },
           LoopCase{
               .lower = 0,
               .upper = 110,
               .step = 80,
               .unsignedComparison = true,
               .safe = true,
           },
       }) {
    std::string source;
    llvm::raw_string_ostream stream(source);
    stream << "module {\n"
           << "  func.func private @observe(i8)\n"
           << "  func.func @main() "
              "attributes {mqt.entry_point} {\n"
           << "    %lower = arith.constant " << test.lower << " : i8\n"
           << "    %upper = arith.constant " << test.upper << " : i8\n"
           << "    %step = arith.constant " << test.step << " : i8\n"
           << "    %q = qco.alloc : !qco.qubit\n"
           << "    %result = scf.for "
           << (test.unsignedComparison ? "unsigned " : "")
           << "%i = %lower to %upper step %step "
              "iter_args(%state = %q) -> (!qco.qubit) : i8 {\n"
           << "      func.call @observe(%i) : (i8) -> ()\n"
           << "      %next = qco.x %state : !qco.qubit\n"
           << "      scf.yield %next : !qco.qubit\n"
           << "    }\n    qco.sink %result : !qco.qubit\n    return\n  }\n}\n";
    SCOPED_TRACE(source);
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    attachTargetEnvironment(
        program->module(),
        TargetEnvironment(makeUnrestrictedTarget(),
                          makeControlPayloadSpecification({})));
    const auto before = program->str();
    std::string diagnostics;
    ScopedDiagnosticHandler handler(program->module()->getContext(),
                                    [&](Diagnostic& diagnostic) {
                                      diagnostics += diagnostic.str();
                                      return success();
                                    });
    const bool transformed =
        succeeded(program->runPassPipeline("unroll-loops-for-payload"));
    ASSERT_EQ(transformed, test.safe) << diagnostics;
    if (!test.safe) {
      EXPECT_TRUE(StringRef(diagnostics).contains("cannot safely apply MLIR"));
      EXPECT_EQ(program->str(), before);
      continue;
    }
    EXPECT_TRUE(succeeded(verify(program->module())));
    std::vector<int64_t> observed;
    program->module().walk([&](func::CallOp call) {
      IntegerAttr value;
      ASSERT_TRUE(matchPattern(call.getOperand(0), m_Constant(&value)));
      observed.push_back(
          test.unsignedComparison
              ? static_cast<int64_t>(value.getValue().getZExtValue())
              : value.getInt());
    });
    std::vector<int64_t> expected;
    for (auto value = test.lower; value < test.upper; value += test.step) {
      expected.push_back(value);
    }
    EXPECT_EQ(observed, expected);
    EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
  }
}

TEST_F(CompilerPipelineTest, PayloadControlBoundsTotalLoopCloning) {
  for (const auto [trips, budget] : {
           std::pair{33, uint64_t{64}},
           {34, 64},
           {2, 0},
           {2, std::numeric_limits<uint64_t>::max()},
       }) {
    const bool accepted = 2U * static_cast<uint64_t>(trips - 1) <= budget;
    SCOPED_TRACE(trips);
    std::string source;
    llvm::raw_string_ostream stream(source);
    stream << "module {\n"
           << "  func.func @main() "
              "attributes {mqt.entry_point} {\n"
           << "    %q = qco.alloc : !qco.qubit\n"
           << "    %c0 = arith.constant 0 : index\n"
           << "    %c1 = arith.constant 1 : index\n"
           << "    %limit = arith.constant " << trips << " : index\n";
    for (const auto index : {0, 1}) {
      stream << "    %out" << index << " = scf.for %i" << index
             << " = %c0 to %limit step %c1 iter_args(%state" << index << " = "
             << (index == 0 ? "%q" : "%out0") << ") -> (!qco.qubit) {\n"
             << "      %next" << index << " = qco.x %state" << index
             << " : !qco.qubit\n"
             << "      scf.yield %next" << index << " : !qco.qubit\n    }\n";
    }
    stream << "    qco.sink %out1 : !qco.qubit\n    return\n  }\n}\n";
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    attachTargetEnvironment(
        program->module(),
        TargetEnvironment(makeUnrestrictedTarget(),
                          makeControlPayloadSpecification({})));
    std::string diagnostics;
    ScopedDiagnosticHandler handler(program->module()->getContext(),
                                    [&](Diagnostic& diagnostic) {
                                      diagnostics += diagnostic.str();
                                      return success();
                                    });
    EXPECT_EQ(succeeded(program->runPassPipeline(
                  "unroll-loops-for-payload{max-operations=" +
                  std::to_string(budget) + "}")),
              accepted)
        << diagnostics;
    EXPECT_TRUE(succeeded(verify(program->module())));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    if (!accepted) {
      EXPECT_TRUE(
          StringRef(diagnostics)
              .contains(std::to_string(budget) + " loop-body operations"));
    } else {
      EXPECT_FALSE(StringRef(program->str()).contains("scf.for"));
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadControlRejectsUnrepresentableTripCount) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %zero = arith.constant 0 : i128
      %one = arith.constant 1 : i128
      %limit = arith.constant 18446744073709551616 : i128
      %out = scf.for %i = %zero to %limit step %one
          iter_args(%state = %q) -> !qco.qubit : i128 {
        %next = qco.x %state : !qco.qubit
        scf.yield %next : !qco.qubit
      }
      qco.sink %out : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  attachTargetEnvironment(
      program->module(),
      TargetEnvironment(makeUnrestrictedTarget(),
                        makeControlPayloadSpecification({})));
  std::string diagnostics;
  ScopedDiagnosticHandler handler(program->module()->getContext(),
                                  [&](Diagnostic& diagnostic) {
                                    diagnostics += diagnostic.str();
                                    return success();
                                  });
  EXPECT_TRUE(mlir::failed(program->runPassPipeline(
      "unroll-loops-for-payload{max-operations=18446744073709551615}")));
  EXPECT_TRUE(StringRef(diagnostics).contains("cannot safely apply MLIR"));
}

TEST_F(CompilerPipelineTest,
       PayloadControlFromOpenQASMPreservesOrLowersSwitchAtBoundaries) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit[2] bits;
h q;
bits[0] = measure q;
h q;
bits[1] = measure q;
uint[2] selector = uint[2](bits);
output int result;
switch (selector) {
  case 0 { x q; result = 0; }
  case 1 { h q; result = 1; }
  default { result = 2; }
}
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto input = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(input));
  ASSERT_TRUE(StringRef(input->str()).contains("qco.index_switch"));
  const auto target = makeUnrestrictedTarget();
  const auto multiway = [](const uint64_t maximum) {
    return ProgramCapability{
        .id = "multiway-branching",
        .constraints = {{.id = "max-case-count", .value = maximum}},
    };
  };
  const auto forward = [](const uint64_t maximum) {
    return ProgramCapability{
        .id = "forward-branching",
        .constraints =
            {
                {.id = "max-control-flow-nesting-depth", .value = maximum},
            },
    };
  };

  auto preserved = input->copy();
  ASSERT_TRUE(mlir::succeeded(preserved.compileForTarget(TargetEnvironment(
      target, makeControlPayloadSpecification({multiway(2)})))));
  EXPECT_TRUE(StringRef(preserved.str()).contains("qco.index_switch"));

  auto lowered = input->copy();
  ASSERT_TRUE(mlir::succeeded(lowered.compileForTarget(TargetEnvironment(
      target, makeControlPayloadSpecification({multiway(1), forward(2)})))));
  EXPECT_FALSE(StringRef(lowered.str()).contains("qco.index_switch"));
  EXPECT_EQ(StringRef(lowered.str()).count("qco.if"), 2U);

  auto tooDeep = std::move(*input);
  std::string diagnostics;
  EXPECT_FALSE(compileForTargetWithDiagnostics(
      tooDeep, makeControlPayloadSpecification({multiway(1), forward(1)}),
      diagnostics));
  EXPECT_TRUE(StringRef(diagnostics).contains("qco.index_switch"))
      << diagnostics;
}

TEST_F(CompilerPipelineTest, OpenQASM2TargetPreservesSimpleFeedback) {
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM2));
  auto input = QCProgram::fromOpenQASMString(R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
x q[0];
measure q[0] -> c[0];
if (c == 1) x q[0];
measure q[0] -> c[0];
)qasm");
  MQT_ASSERT_SUCCESS(input);
  auto output =
      runDefaultPipeline(CompilerInput{std::move(*input)},
                         TargetEnvironment(makeUnrestrictedTarget(), payload));
  MQT_ASSERT_SUCCESS(output);
  ASSERT_TRUE(std::holds_alternative<OpenQASMProgram>(*output));
  const StringRef text = std::get<OpenQASMProgram>(*output).source();
  EXPECT_TRUE(text.contains("if (")) << text.str();
  auto reparsed = QCProgram::fromOpenQASMString(text);
  MQT_ASSERT_SUCCESS(reparsed);
  auto restored = std::move(*reparsed).intoQCO();
  ASSERT_TRUE(succeeded(restored));
  auto counts =
      qco::sample(mlir::mqt::getEntryPoint(restored->module()), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "0");
}

TEST_F(CompilerPipelineTest, OpenQASMPayloadVersionControlsSwitchEmission) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
output bit c;
h q;
c = measure q;
switch (int(c)) {
  case 0 { x q; }
  default { z q; }
}
c = measure q;
)qasm";
  for (const bool supportsSwitch : {false, true}) {
    auto input = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(input);
    std::vector<ProgramCapability> capabilities{{.id = "forward-branching"}};
    if (supportsSwitch) {
      capabilities.push_back({
          .id = "multiway-branching",
          .constraints = {{.id = "max-case-count", .value = 1}},
      });
    }
    const auto payload = llvm::cantFail(PayloadSpecification::create(
        {.id = "openqasm", .version = supportsSwitch ? "3.1" : "3"},
        std::move(capabilities)));
    if (!supportsSwitch) {
      auto direct = input->copy();
      attachTargetEnvironment(
          direct.module(),
          TargetEnvironment(makeUnrestrictedTarget(), payload));
      std::string diagnostics;
      ScopedDiagnosticHandler handler(direct.module().getContext(),
                                      [&](Diagnostic& diagnostic) {
                                        diagnostics += diagnostic.str();
                                        return success();
                                      });
      EXPECT_TRUE(failed(std::move(direct).intoOpenQASM3()));
      EXPECT_TRUE(
          StringRef(diagnostics).contains("control flow is not supported"))
          << diagnostics;
    }
    auto output = runDefaultPipeline(
        CompilerInput{std::move(*input)},
        TargetEnvironment(makeUnrestrictedTarget(), payload));
    MQT_ASSERT_SUCCESS(output);
    ASSERT_TRUE(std::holds_alternative<OpenQASMProgram>(*output));
    const StringRef text = std::get<OpenQASMProgram>(*output).source();
    EXPECT_EQ(text.contains("switch ("), supportsSwitch) << text.str();
    EXPECT_TRUE(
        text.starts_with(supportsSwitch ? "OPENQASM 3.1;" : "OPENQASM 3;"))
        << text.str();
    auto reparsed = QCProgram::fromOpenQASMString(text);
    MQT_ASSERT_SUCCESS(reparsed);
  }
}

TEST_F(CompilerPipelineTest, TableSwitchCountsExplicitLabelsAgainstPayload) {
  auto program = QCProgram::fromMLIRString(R"mlir(module {
    func.func @main() -> i64 attributes {mqt.entry_point} {
      %q = qc.static 0 : !qc.qubit
      %bit = qc.measure %q : !qc.qubit -> i1
      %index = arith.index_castui %bit : i1 to index
      %table = arith.constant dense<[7, 8, 7, 8, 7]> : tensor<5xi64>
      %value = tensor.extract %table[%index] : tensor<5xi64>
      return %value : i64
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  for (const uint64_t limit : {1U, 2U}) {
    const TargetEnvironment environment(
        makeUnrestrictedTarget(),
        llvm::cantFail(PayloadSpecification::create(
            {.id = "openqasm", .version = "3.1"},
            {
                {
                    .id = "multiway-branching",
                    .constraints = {{.id = "max-case-count", .value = limit}},
                },
            })));
    auto copy = program->copy();
    attachTargetEnvironment(copy.module(), environment);
    auto source = std::move(copy).intoOpenQASM3();
    ASSERT_EQ(succeeded(source), limit == 2);
    if (succeeded(source)) {
      EXPECT_TRUE(StringRef(source->source()).contains("case 1, 3"));
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadControlBoundsSwitchLowering) {
  for (bool quantum : {false, true}) {
    SCOPED_TRACE(quantum);
    for (const auto& [cases, native, depth, expected] :
         std::vector<std::tuple<size_t, bool, uint64_t, bool>>{
             {256, false, 0, true},
             {257, false, 0, false},
             {257, true, 0, true},
             {2, false, 1, false},
             {2, false, 2, true},
         }) {
      SCOPED_TRACE(cases);
      SCOPED_TRACE(native);
      SCOPED_TRACE(depth);
      auto program =
          QCOProgram::fromMLIRString(makePayloadSwitchSource(cases, quantum));
      MQT_ASSERT_SUCCESS(program);
      ProgramCapability capability{
          .id = native ? "multiway-branching" : "forward-branching",
      };
      if (depth != 0) {
        capability.constraints.push_back(
            {.id = "max-control-flow-nesting-depth", .value = depth});
      }
      attachTargetEnvironment(
          program->module(),
          TargetEnvironment(makeUnrestrictedTarget(),
                            makeControlPayloadSpecification({capability})));
      const auto before = program->str();
      ScopedDiagnosticHandler handler(program->module()->getContext(),
                                      [](Diagnostic&) { return success(); });
      EXPECT_EQ(
          succeeded(program->runPassPipeline("legalize-qco-control-flow")),
          expected);
      EXPECT_TRUE(succeeded(verify(program->module())));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
      if (expected) {
        EXPECT_EQ(StringRef(program->str()).contains("index_switch"), native);
      } else {
        EXPECT_EQ(program->str(), before);
      }
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadControlChecksMovedCaseDepthByCapability) {
  constexpr llvm::StringLiteral nestedBranch = R"mlir(
    scf.if %condition {
      func.call @effect() : () -> ()
    }
  )mlir";
  constexpr llvm::StringLiteral nestedLoop = R"mlir(
    scf.while : () -> () {
      scf.condition(%condition)
    } do {
      func.call @effect() : () -> ()
      scf.yield
    }
  )mlir";
  for (bool quantum : {false, true}) {
    for (bool loop : {false, true}) {
      SCOPED_TRACE(quantum);
      SCOPED_TRACE(loop);
      auto program = QCOProgram::fromMLIRString(makePayloadSwitchSource(
          2, quantum, loop ? nestedLoop : nestedBranch));
      MQT_ASSERT_SUCCESS(program);
      attachTargetEnvironment(
          program->module(),
          TargetEnvironment(
              makeUnrestrictedTarget(),
              makeControlPayloadSpecification({
                  {
                      .id = "forward-branching",
                      .constraints =
                          {
                              {
                                  .id = "max-control-flow-nesting-depth",
                                  .value = 2,
                              },
                          },
                  },
                  {
                      .id = "conditional-loop",
                      .constraints =
                          {
                              {
                                  .id = "max-control-flow-nesting-depth",
                                  .value = 3,
                              },
                          },
                  },
              })));
      const auto before = program->str();
      ScopedDiagnosticHandler handler(program->module()->getContext(),
                                      [](Diagnostic&) { return success(); });
      EXPECT_EQ(
          succeeded(program->runPassPipeline("legalize-qco-control-flow")),
          loop);
      EXPECT_TRUE(succeeded(verify(program->module())));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
      if (!loop) {
        EXPECT_EQ(program->str(), before);
      }
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadControlPreservesSwitchSelectionAndState) {
  for (bool quantum : {false, true}) {
    for (int64_t selector : {0, 1, 2, 99}) {
      SCOPED_TRACE(quantum);
      SCOPED_TRACE(selector);
      auto program =
          QCOProgram::fromMLIRString(makePayloadSwitchSource(3, quantum));
      MQT_ASSERT_SUCCESS(program);
      attachTargetEnvironment(
          program->module(),
          TargetEnvironment(
              makeUnrestrictedTarget(),
              makeControlPayloadSpecification({{.id = "forward-branching"}})));
      ASSERT_TRUE(mlir::succeeded(
          program->runPassPipeline("legalize-qco-control-flow")));
      EXPECT_FALSE(StringRef(program->str()).contains("index_switch"));
      auto function = program->module().lookupSymbol<func::FuncOp>("select");
      OpBuilder builder(function.getContext());
      builder.setInsertionPointToStart(&function.getBody().front());
      auto value =
          arith::ConstantIndexOp::create(builder, function.getLoc(), selector);
      function.getArgument(0).replaceAllUsesWith(value.getResult());
      ASSERT_TRUE(mlir::succeeded(program->runPassPipeline("canonicalize")));
      auto result =
          cast<func::ReturnOp>(function.getBody().front().getTerminator());
      IntegerAttr returned;
      ASSERT_TRUE(matchPattern(result.getOperand(0), m_Constant(&returned)));
      EXPECT_EQ(returned.getInt(), selector == 99 ? -1 : selector);
      EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
      if (quantum) {
        auto allocations = function.getOps<qco::AllocOp>();
        auto sinks = function.getOps<qco::SinkOp>();
        ASSERT_TRUE(llvm::hasSingleElement(allocations));
        ASSERT_TRUE(llvm::hasSingleElement(sinks));
        auto allocation = *allocations.begin();
        auto sink = *sinks.begin();
        EXPECT_EQ(sink.getQubit(), allocation.getResult());
      }
    }
  }
}

TEST_F(CompilerPipelineTest, PayloadControlBoundsMovedCaseDepth) {
  for (bool quantum : {false, true}) {
    for (size_t cases : {255U, 256U}) {
      SCOPED_TRACE(quantum);
      SCOPED_TRACE(cases);
      auto program = QCOProgram::fromMLIRString(
          makePayloadSwitchSource(cases, quantum, R"mlir(
            scf.if %condition {
              func.call @effect() : () -> ()
            }
          )mlir"));
      MQT_ASSERT_SUCCESS(program);
      attachTargetEnvironment(
          program->module(),
          TargetEnvironment(
              makeUnrestrictedTarget(),
              makeControlPayloadSpecification({{.id = "forward-branching"}})));
      const auto before = program->str();
      ScopedDiagnosticHandler handler(program->module()->getContext(),
                                      [](Diagnostic&) { return success(); });
      EXPECT_EQ(
          succeeded(program->runPassPipeline("legalize-qco-control-flow")),
          cases == 255);
      EXPECT_TRUE(succeeded(verify(program->module())));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(program->module())));
      if (cases == 256) {
        EXPECT_EQ(program->str(), before);
      }
    }
  }
}

TEST_F(CompilerPipelineTest,
       PayloadControlRejectsLinearStateInGenericSCFControl) {
  constexpr llvm::StringLiteral ifResult = R"mlir(
    module {
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        %left = qco.alloc : !qco.qubit
        %right = qco.alloc : !qco.qubit
        %result = scf.if %condition -> !qco.qubit {
          %x = qco.x %left : !qco.qubit
          scf.yield %x : !qco.qubit
        } else {
          %h = qco.h %right : !qco.qubit
          scf.yield %h : !qco.qubit
        }
        qco.sink %result : !qco.qubit
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral switchResult = R"mlir(
    module {
      func.func @main(%selector: index) attributes {mqt.entry_point} {
        %c1 = arith.constant 1 : index
        %left = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
        %right = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
        %result = scf.index_switch %selector -> tensor<1x!qco.qubit>
        case 0 {
          scf.yield %left : tensor<1x!qco.qubit>
        }
        default {
          scf.yield %right : tensor<1x!qco.qubit>
        }
        qtensor.dealloc %result : tensor<1x!qco.qubit>
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral forCapture = R"mlir(
    module {
      func.func @main(%upper: index) attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %q = qco.alloc : !qco.qubit
        scf.for %index = %c0 to %upper step %c1 {
          %next = qco.x %q : !qco.qubit
          qco.sink %next : !qco.qubit
        }
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral whileCapture = R"mlir(
    module {
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        scf.while : () -> () {
          scf.condition(%condition)
        } do {
          %next = qco.x %q : !qco.qubit
          qco.sink %next : !qco.qubit
          scf.yield
        }
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral nestedForCapture = R"mlir(
    module {
      func.func @main(%upper: index) attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %q = qco.alloc : !qco.qubit
        scf.for %outer = %c0 to %upper step %c1 {
          scf.for %inner = %c0 to %c1 step %c1 {
            %next = qco.x %q : !qco.qubit
            qco.sink %next : !qco.qubit
          }
        }
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral tensorForCapture = R"mlir(
    module {
      func.func private @consume(tensor<1x!qco.qubit>) -> tensor<1x!qco.qubit>
      func.func @main(%upper: index) attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %q = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
        scf.for %index = %c0 to %upper step %c1 {
          %returned = func.call @consume(%q)
              : (tensor<1x!qco.qubit>) -> tensor<1x!qco.qubit>
          qtensor.dealloc %returned : tensor<1x!qco.qubit>
        }
        return
      }
    }
  )mlir";

  const auto payload = makeControlPayloadSpecification({
      {.id = "forward-branching"},
      {.id = "counted-iteration"},
      {.id = "conditional-loop"},
      {.id = "multiway-branching"},
  });
  const std::vector<std::pair<llvm::StringRef, llvm::StringRef>> cases{
      {ifResult, "scf.if"},
      {switchResult, "scf.index_switch"},
      {forCapture, "iteration arguments"},
      {whileCapture, "scf.while"},
  };
  for (const auto& [source, expected] : cases) {
    SCOPED_TRACE(expected.str());
    auto program = QCOProgram::fromMLIRString(source.str());
    MQT_ASSERT_SUCCESS(program);
    std::string diagnostics;
    EXPECT_FALSE(
        compileForTargetWithDiagnostics(*program, payload, diagnostics));
    EXPECT_TRUE(StringRef(diagnostics).contains(expected)) << diagnostics;
  }

  for (StringRef source : {
           forCapture,
           whileCapture,
           nestedForCapture,
           tensorForCapture,
       }) {
    SCOPED_TRACE(source.str());
    for (const auto* pass :
         {"unroll-loops-for-payload", "legalize-qco-control-flow"}) {
      SCOPED_TRACE(pass);
      auto program = QCOProgram::fromMLIRString(source.str());
      MQT_ASSERT_SUCCESS(program);
      attachTargetEnvironment(
          program->module(),
          TargetEnvironment(makeUnrestrictedTarget(),
                            makeControlPayloadSpecification({})));
      const auto before = program->str();
      std::string diagnostics;
      ScopedDiagnosticHandler handler(program->module()->getContext(),
                                      [&](Diagnostic& diagnostic) {
                                        diagnostics += diagnostic.str();
                                        return success();
                                      });
      EXPECT_TRUE(mlir::failed(program->runPassPipeline(pass)));
      EXPECT_TRUE(StringRef(diagnostics).contains("iteration arguments"))
          << diagnostics;
      EXPECT_EQ(program->str(), before);
    }
  }
}

TEST_F(CompilerPipelineTest,
       PayloadControlDiagnosesIllegalControlNestedInLegalBranch) {
  constexpr llvm::StringLiteral source = R"mlir(
    module {
      func.func private @effect()
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        scf.if %condition {
          scf.while : () -> () {
            scf.condition(%condition)
          } do {
            func.call @effect() : () -> ()
            scf.yield
          }
        }
        return
      }
    }
  )mlir";
  auto program = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(program);
  std::string diagnostics;
  EXPECT_FALSE(compileForTargetWithDiagnostics(
      *program,
      makeControlPayloadSpecification(
          {{.id = "forward-branching",
            .constraints = {{.id = "max-control-flow-nesting-depth",
                             .value = 2}}}}),
      diagnostics));
  EXPECT_TRUE(StringRef(diagnostics).contains("scf.while")) << diagnostics;
}

TEST_F(CompilerPipelineTest, PayloadControlRejectsUnstructuredCFG) {
  constexpr llvm::StringLiteral source = R"mlir(
    module {
      func.func @main(%condition: i1) -> i64 attributes {mqt.entry_point} {
        cf.cond_br %condition, ^then, ^otherwise
      ^then:
        %one = arith.constant 1 : i64
        cf.br ^merge(%one : i64)
      ^otherwise:
        %two = arith.constant 2 : i64
        cf.br ^merge(%two : i64)
      ^merge(%value: i64):
        return %value : i64
      }
    }
  )mlir";
  const auto payload = makeControlPayloadSpecification({
      {
          .id = "forward-branching",
          .constraints =
              {
                  {.id = "max-control-flow-nesting-depth", .value = 1},
              },
      },
  });
  std::string diagnostics;
  auto program = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(program);
  EXPECT_FALSE(compileForTargetWithDiagnostics(*program, payload, diagnostics));
  EXPECT_TRUE(StringRef(diagnostics).contains("structured QCO/SCF input"))
      << diagnostics;
}

TEST_F(CompilerPipelineTest, PayloadControlRejectsConstantCFGBeforeCleanup) {
  auto program = QCOProgram::fromMLIRString(R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} {
        cf.br ^exit
      ^exit:
        return
      }
    }
  )mlir");
  MQT_ASSERT_SUCCESS(program);
  std::string diagnostics;
  EXPECT_FALSE(compileForTargetWithDiagnostics(
      *program, makeControlPayloadSpecification({}), diagnostics));
  EXPECT_TRUE(StringRef(diagnostics).contains("structured QCO/SCF input"))
      << diagnostics;
}

TEST_F(CompilerPipelineTest, PayloadControlPreservesSingleCaseNativeSwitches) {
  constexpr llvm::StringLiteral quantum = R"mlir(
    module {
      func.func @main(%selector: index) attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        %r = qco.index_switch %selector -> (!qco.qubit)
        case 0 args(%a = %q) {
          %x = qco.x %a : !qco.qubit
          qco.yield %x : !qco.qubit
        }
        default args(%a = %q) {
          %h = qco.h %a : !qco.qubit
          qco.yield %h : !qco.qubit
        }
        qco.sink %r : !qco.qubit
        return
      }
    }
  )mlir";
  constexpr llvm::StringLiteral classical = R"mlir(
    module {
      func.func @main(%selector: index) -> i64 attributes {mqt.entry_point} {
        %r = scf.index_switch %selector -> i64
        case 0 {
          %one = arith.constant 1 : i64
          scf.yield %one : i64
        }
        default {
          %two = arith.constant 2 : i64
          scf.yield %two : i64
        }
        return %r : i64
      }
    }
  )mlir";
  for (auto source : {quantum, classical}) {
    auto program = QCOProgram::fromMLIRString(source.str());
    MQT_ASSERT_SUCCESS(program);
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
        makeUnrestrictedTarget(),
        makeControlPayloadSpecification(
            {{.id = "multiway-branching",
              .constraints = {{.id = "max-case-count", .value = 1}}}})))));
    EXPECT_TRUE(StringRef(program->str()).contains("index_switch"));
  }
}

TEST_F(CompilerPipelineTest,
       PayloadControlRequiresProofForConstrainedConditionalLoop) {
  constexpr llvm::StringLiteral source = R"mlir(
    module {
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        %q0 = qco.alloc : !qco.qubit
        %q1 = scf.while (%arg0 = %q0) : (!qco.qubit) -> !qco.qubit {
          scf.condition(%condition) %arg0 : !qco.qubit
        } do {
        ^bb0(%arg0: !qco.qubit):
          %q2 = qco.x %arg0 : !qco.qubit
          scf.yield %q2 : !qco.qubit
        }
        qco.sink %q1 : !qco.qubit
        return
      }
    }
  )mlir";
  auto unconstrained = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(unconstrained);
  ASSERT_TRUE(mlir::succeeded(unconstrained->compileForTarget(TargetEnvironment(
      makeUnrestrictedTarget(),
      makeControlPayloadSpecification({{.id = "conditional-loop"}})))));
  EXPECT_TRUE(StringRef(unconstrained->str()).contains("scf.while"));

  auto constrained = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(constrained);
  std::string diagnostics;
  EXPECT_FALSE(compileForTargetWithDiagnostics(
      *constrained,
      makeControlPayloadSpecification(
          {{.id = "conditional-loop",
            .constraints = {{.id = "max-iteration-count", .value = 4}}}}),
      diagnostics));
  EXPECT_TRUE(StringRef(diagnostics).contains("scf.while")) << diagnostics;
}

} // namespace mqt::test::compiler::payload_control
