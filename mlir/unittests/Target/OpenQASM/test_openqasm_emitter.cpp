/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Target/OpenQASM/Frontend.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "OpenQASMTestUtils.h"
#include "qasm_programs.h"

#include "gtest/gtest.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace mlir;
using namespace mlir::openqasm::test;

namespace {

TEST(OpenQASMTargetTest, KeepsWholeRegisterSlicesWithinTheEmissionBudget) {
  constexpr llvm::StringLiteral source =
      "OPENQASM 3.1; bit[50000] a = 0; bit[50000] b = a[:]; b[:] = a;";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed);
  // Whole-register slices must stay compact during analysis as well as
  // emission.
  EXPECT_LT(analyzed.program->expressions.size(), 16);
  MLIRContext context;
  auto moduleOp =
      qc::translateOpenQASMToQC(source, &context, {.maxOperations = 16});
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, PreservesOneBarrierForConstantSelections) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[4] q;
qubit[3] r;
const int first = 3;
const int step = -2;
barrier q[first:step:0], r[1:2];
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  PassManager manager(&context);
  manager.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(manager.run(*moduleOp)));
  size_t barriers = 0;
  moduleOp->walk([&](qc::BarrierOp barrier) {
    ++barriers;
    ASSERT_EQ(barrier.getQubits().size(), 4);
    const auto expected = std::to_array<uint64_t>({3, 1, 1, 2});
    for (auto [qubit, index] : llvm::zip_equal(barrier.getQubits(), expected)) {
      auto load = qubit.getDefiningOp<memref::LoadOp>();
      ASSERT_TRUE(load);
      APInt value;
      ASSERT_TRUE(
          matchPattern(load.getIndices().front(), m_ConstantInt(&value)));
      EXPECT_EQ(value.getZExtValue(), index);
    }
  });
  EXPECT_EQ(barriers, 1);
}

TEST(OpenQASMTargetTest, ArrayIterationDoesNotCopyOrUnrollTheArray) {
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(
      "OPENQASM 3.0; array[int, 3] a = {1, 2, 3}; "
      "int sum = 0; for int x in a[:-1:] { sum += x; }",
      &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t arrays = 0, loops = 0, loads = 0;
  moduleOp->walk([&](memref::AllocaOp) { ++arrays; });
  moduleOp->walk([&](scf::ForOp) { ++loops; });
  moduleOp->walk([&](memref::LoadOp) { ++loads; });
  EXPECT_EQ(arrays, 1);
  EXPECT_EQ(loops, 1);
  EXPECT_EQ(loads, 1);
}

TEST(OpenQASMTargetTest, RangeCopiesReuseScratchOutsideLoops) {
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(
      "OPENQASM 3.0; array[int, 4] a = {1, 2, 3, 4}; "
      "for int i in [0:2] { a[i+1:] = a[:2-i]; } a[1:] = a[:2];",
      &context, {.maxOperations = 256});
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  size_t allocations = 0;
  moduleOp->walk([&](memref::AllocaOp alloc) {
    ++allocations;
    EXPECT_FALSE(alloc->getParentOfType<scf::ForOp>());
    EXPECT_EQ(alloc.getType().getShape(), ArrayRef<int64_t>{4});
  });
  EXPECT_EQ(allocations, 2); // Original array and reused scratch.
}

TEST(OpenQASMTargetTest, RuntimeArraySizeQueriesDoNotReadOrCopyElements) {
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(
      "OPENQASM 3.0; array[int, 2, 4] a; int row = 1; int step = -2; "
      "output uint n; n = sizeof(a[row, :step:]);",
      &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  size_t arrays = 0;
  moduleOp->walk([&](memref::AllocaOp) { ++arrays; });
  EXPECT_EQ(arrays, 1);
  moduleOp->walk([&](Operation* operation) {
    EXPECT_FALSE(
        (isa<memref::LoadOp, memref::CopyOp, memref::SubViewOp>(operation)));
  });
}

TEST(OpenQASMTargetTest,
     ConcatenationCopiesEachOperandWithoutIntermediateArrays) {
  std::string source =
      "OPENQASM 3.0; array[int, 1] a = {1}; array[int, 128] b = a";
  for (size_t i = 1; i < 128; ++i) {
    source += " ++ a";
  }
  source += ';';
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  size_t arrays = 0;
  moduleOp->walk([&](memref::AllocaOp) { ++arrays; });
  EXPECT_EQ(arrays, 2);
  size_t copies = 0;
  moduleOp->walk([&](memref::CopyOp) { ++copies; });
  EXPECT_EQ(copies, 128);
}

TEST(OpenQASMTargetTest, ImportsNonNullTerminatedSourceView) {
  std::string storage = "OPENQASM 3.1; qubit q; U(0, 0, 0) q;invalid suffix";
  const auto source = StringRef(storage).take_front(storage.find("invalid"));
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  storage.assign(storage.size(), 'x');
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, LoopLocalBitStorageHasNoGlobalRegisterName) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
output bit result;
for int i in [0:1] {
  bit local = true;
  result = local;
}
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  size_t localRegisters = 0;
  moduleOp->walk([&](cbit::AllocOp allocation) {
    if (!isa<func::FuncOp>(allocation->getParentOp())) {
      ++localRegisters;
      EXPECT_FALSE(allocation->hasAttr("mqt.register_name"));
      const auto name = dyn_cast<NameLoc>(allocation.getLoc());
      ASSERT_TRUE(name);
      EXPECT_EQ(name.getName().getValue(), "local");
      const auto sourceLocation = dyn_cast<FileLineColLoc>(name.getChildLoc());
      ASSERT_TRUE(sourceLocation);
      EXPECT_EQ(sourceLocation.getLine(), 5);
    }
  });
  EXPECT_EQ(localRegisters, 1);
}

TEST(OpenQASMTargetTest, FirstIterationInitializationHasRepresentableState) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
output bit result;
bool value;
for int i in [0:0] {
  value = true;
  continue;
}
result = value;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  moduleOp->walk([&](Operation* operation) {
    EXPECT_NE(operation->getName().getStringRef(), "ub.poison");
  });
}

TEST(OpenQASMTargetTest, ContinueSkipsUnreachableQuantumOperations) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
qubit q;
for int i in [0:2] {
  x q;
  continue;
  h q;
}
bool again = true;
while (again) {
  again = false;
  continue;
  h q;
}
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  size_t unreachableGates = 0;
  moduleOp->walk([&](qc::HOp) { ++unreachableGates; });
  EXPECT_EQ(unreachableGates, 0);
}

TEST(OpenQASMTargetTest, EmitsVerifiedQCDirectly) {
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(BROADCAST_PROGRAM, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t gates = 0;
  moduleOp->walk([&](qc::HOp) { ++gates; });
  EXPECT_EQ(gates, 2);
}

TEST(OpenQASMTargetTest, EmitsScalarMathFunctions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
float value = 0.5;
qubit q;
rx(sin(value) + cos(value) + tan(value) + exp(value) + log(value) +
   sqrt(value)) q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t functions = 0;
  moduleOp->walk([&](Operation* operation) {
    functions += isa<math::SinOp, math::CosOp, math::TanOp, math::ExpOp,
                     math::LogOp, math::SqrtOp>(operation);
  });
  EXPECT_EQ(functions, 6);
}

TEST(OpenQASMTargetTest, EmitsInverseTrigFunctionsWithNumericConversions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
uint unsigned_value = 1;
int signed_value = 1;
float float_value = 0.5;
qubit q;
rx(arccos(unsigned_value) + arcsin(signed_value) + arctan(float_value)) q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t arcCosines = 0;
  size_t arcSines = 0;
  size_t arcTangents = 0;
  moduleOp->walk([&](Operation* operation) {
    arcCosines += isa<math::AcosOp>(operation);
    arcSines += isa<math::AsinOp>(operation);
    arcTangents += isa<math::AtanOp>(operation);
  });
  EXPECT_EQ(arcCosines, 1);
  EXPECT_EQ(arcSines, 1);
  EXPECT_EQ(arcTangents, 1);
}

TEST(OpenQASMTargetTest, EmitsRuntimeScalarConversionMatrix) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
float source_float = 2.5;
uint uint_from_float = source_float;
int int_from_float = source_float;
bool source_bool = true;
float float_from_bool = source_bool;
int int_from_bool = source_bool;
uint source_uint = 2;
float float_from_uint = source_uint;
int source_int = 2;
float float_from_int = source_int;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t floatToUnsigned = 0;
  size_t floatToSigned = 0;
  size_t boolToInteger = 0;
  moduleOp->walk([&](Operation* operation) {
    floatToUnsigned += isa<arith::FPToUIOp>(operation);
    floatToSigned += isa<arith::FPToSIOp>(operation);
    boolToInteger += isa<arith::ExtUIOp>(operation);
  });
  EXPECT_EQ(floatToUnsigned, 1);
  EXPECT_EQ(floatToSigned, 1);
  EXPECT_EQ(boolToInteger, 1);
}

TEST(OpenQASMTargetTest, EmitsEveryRuntimeComparisonPredicate) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
float float_left = 1.0;
float float_right = 2.0;
bool float_equal = float_left == float_right;
bool float_not_equal = float_left != float_right;
bool float_less = float_left < float_right;
bool float_less_equal = float_left <= float_right;
bool float_greater = float_left > float_right;
bool float_greater_equal = float_left >= float_right;
int signed_left = 1;
int signed_right = 2;
bool signed_equal = signed_left == signed_right;
bool signed_not_equal = signed_left != signed_right;
bool signed_less = signed_left < signed_right;
bool signed_less_equal = signed_left <= signed_right;
bool signed_greater = signed_left > signed_right;
bool signed_greater_equal = signed_left >= signed_right;
uint unsigned_left = 1;
uint unsigned_right = 2;
bool unsigned_equal = unsigned_left == unsigned_right;
bool unsigned_not_equal = unsigned_left != unsigned_right;
bool unsigned_less = unsigned_left < unsigned_right;
bool unsigned_less_equal = unsigned_left <= unsigned_right;
bool unsigned_greater = unsigned_left > unsigned_right;
bool unsigned_greater_equal = unsigned_left >= unsigned_right;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  std::array<size_t, 6> floatPredicates{};
  std::array<size_t, 10> integerPredicates{};
  moduleOp->walk([&](Operation* operation) {
    if (auto comparison = dyn_cast<arith::CmpFOp>(operation)) {
      switch (comparison.getPredicate()) {
      case arith::CmpFPredicate::OEQ:
        ++floatPredicates[0];
        break;
      case arith::CmpFPredicate::UNE:
        ++floatPredicates[1];
        break;
      case arith::CmpFPredicate::OLT:
        ++floatPredicates[2];
        break;
      case arith::CmpFPredicate::OLE:
        ++floatPredicates[3];
        break;
      case arith::CmpFPredicate::OGT:
        ++floatPredicates[4];
        break;
      case arith::CmpFPredicate::OGE:
        ++floatPredicates[5];
        break;
      default:
        break;
      }
    }
    if (auto comparison = dyn_cast<arith::CmpIOp>(operation)) {
      switch (comparison.getPredicate()) {
      case arith::CmpIPredicate::eq:
        ++integerPredicates[0];
        break;
      case arith::CmpIPredicate::ne:
        ++integerPredicates[1];
        break;
      case arith::CmpIPredicate::slt:
        ++integerPredicates[2];
        break;
      case arith::CmpIPredicate::sle:
        ++integerPredicates[3];
        break;
      case arith::CmpIPredicate::sgt:
        ++integerPredicates[4];
        break;
      case arith::CmpIPredicate::sge:
        ++integerPredicates[5];
        break;
      case arith::CmpIPredicate::ult:
        ++integerPredicates[6];
        break;
      case arith::CmpIPredicate::ule:
        ++integerPredicates[7];
        break;
      case arith::CmpIPredicate::ugt:
        ++integerPredicates[8];
        break;
      case arith::CmpIPredicate::uge:
        ++integerPredicates[9];
        break;
      default:
        break;
      }
    }
  });
  EXPECT_EQ(floatPredicates, (std::array<size_t, 6>{1, 1, 1, 1, 1, 1}));
  EXPECT_EQ(integerPredicates,
            (std::array<size_t, 10>{2, 2, 1, 1, 1, 1, 1, 1, 1, 1}));
}

TEST(OpenQASMTargetTest, FoldsAndEmitsCeilingAndFloor) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
gate rounded(theta) q {
  rx(sin(theta) + cos(theta)) q;
}
float runtime_value = 0.5;
qubit q;
rx(ceiling(1.25) + floor(-1.25)) q;
rx(ceiling(runtime_value) + floor(runtime_value)) q;
rounded(0.5) q;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  const auto& constantApplication =
      std::get<openqasm::frontend::GateApplication>(
          analyzed.program->statements[analyzed.program->body[2]].data);
  const auto& parameter =
      analyzed.program->expressions.at(constantApplication.parameters.front());
  ASSERT_EQ(parameter.kind, openqasm::frontend::ExpressionKind::Cast);
  EXPECT_EQ(parameter.type, openqasm::frontend::ScalarType::Angle);
  const auto& constant = analyzed.program->expressions.at(parameter.lhs);
  ASSERT_EQ(constant.kind, openqasm::frontend::ExpressionKind::Constant);
  EXPECT_DOUBLE_EQ(std::get<double>(constant.constant), 0.0);

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t ceilings = 0;
  size_t floors = 0;
  moduleOp->walk([&](Operation* operation) {
    ceilings += isa<math::CeilOp>(operation);
    floors += isa<math::FloorOp>(operation);
  });
  EXPECT_EQ(ceilings, 1);
  EXPECT_EQ(floors, 1);
}

TEST(OpenQASMTargetTest, NestsAlternatingControlsAndFlipsPolarityOutside) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
qubit[5] q;
ctrl(2) @ negctrl @ inv @ ctrl @ x q[0], q[1], q[2], q[3], q[4];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);

  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  SmallVector<size_t> controlArities;
  size_t outerPolarityFlips = 0;
  moduleOp->walk([&](Operation* operation) {
    if (auto control = dyn_cast<qc::CtrlOp>(operation)) {
      controlArities.push_back(control.getNumControls());
    }
    if (isa<qc::XOp>(operation) &&
        operation->getParentOfType<qc::CtrlOp>() == nullptr &&
        operation->getParentOfType<qc::InvOp>() == nullptr) {
      ++outerPolarityFlips;
    }
  });
  llvm::sort(controlArities);
  EXPECT_EQ(controlArities, (SmallVector<size_t>{1, 1, 2}));
  EXPECT_EQ(outerPolarityFlips, 2);
}

TEST(OpenQASMTargetTest, EmitsOneControlRegionForNegCtrlArity) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[4] q;
negctrl(3) @ x q[0], q[1], q[2], q[3];
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t controlRegions = 0;
  size_t polarityFlips = 0;
  moduleOp->walk([&](qc::CtrlOp control) {
    ++controlRegions;
    EXPECT_EQ(control.getNumControls(), 3);
  });
  moduleOp->walk([&](qc::XOp operation) {
    polarityFlips += operation->getParentOfType<qc::CtrlOp>() == nullptr;
  });
  EXPECT_EQ(controlRegions, 1);
  EXPECT_EQ(polarityFlips, 6);
}

TEST(OpenQASMTargetTest, LowersDynamicPowerModifiersToQC) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
float exponent = 0.5;
qubit q;
pow(exponent) @ x q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  SmallVector<qc::PowOp> powers;
  moduleOp->walk([&](qc::PowOp op) { powers.push_back(op); });
  ASSERT_EQ(powers.size(), 1U);
  ASSERT_TRUE(powers.front().getExponentValue().has_value());
  EXPECT_DOUBLE_EQ(*powers.front().getExponentValue(), 0.5);
}

TEST(OpenQASMTargetTest,
     LowersCustomGatesConditionalsAndQuantumRuntimeOperations) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate pair(theta) left, right {
  rx(theta) left;
  cx left, right;
}
qubit[2] q;
bit c = measure q[0];
if (!c) {
  pair(0.5) q[0], q[1];
} else {
  reset q[1];
}
barrier q;
output bit[2] out;
out = measure q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t conditionals = 0;
  moduleOp->walk([&](Operation* operation) {
    conditionals += operation->getName().getStringRef() == "scf.if";
  });
  EXPECT_EQ(conditionals, 1);

  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t resets = 0;
  size_t barriers = 0;
  moduleOp->walk([&](Operation* operation) {
    auto name = operation->getName().getStringRef();
    resets += name == "qc.reset";
    barriers += name == "qc.barrier";
  });
  EXPECT_EQ(resets, 1);
  EXPECT_EQ(barriers, 1);

  auto pair = moduleOp->lookupSymbol<func::FuncOp>("pair");
  ASSERT_TRUE(pair);
  EXPECT_TRUE(pair.isPrivate());
  EXPECT_TRUE(mlir::mqt::isUnitaryFunction(pair));
  const std::array<Type, 3> expectedTypes{
      Float64Type::get(&context),
      qc::QubitType::get(&context),
      qc::QubitType::get(&context),
  };
  EXPECT_TRUE(llvm::equal(pair.getArgumentTypes(), expectedTypes));
  EXPECT_EQ(std::distance(pair.getOps<qc::CallOp>().begin(),
                          pair.getOps<qc::CallOp>().end()),
            0);
  auto entry = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(entry);
  size_t pairCalls = 0;
  entry.walk([&](qc::CallOp) { ++pairCalls; });
  EXPECT_EQ(pairCalls, 1);
}

TEST(OpenQASMTargetTest, BindsGateCallsAtTheirDeclarations) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[3] q;
x q[0];
gate x a {}
x q[1];
mcx q[0], q[1], q[2];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto entry = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(entry);
  EXPECT_EQ(llvm::range_size(entry.getOps<qc::XOp>()), 1);
  EXPECT_EQ(llvm::range_size(entry.getOps<qc::CallOp>()), 1);
  auto controls = entry.getOps<qc::CtrlOp>();
  ASSERT_EQ(llvm::range_size(controls), 1);
  auto control = *controls.begin();
  EXPECT_EQ(control.getNumControls(), 2);
  EXPECT_EQ(llvm::range_size(control.getRegion().getOps<qc::XOp>()), 1);
}

TEST(OpenQASMTargetTest, LowersOpenQASM2ControlledGateCompatibilityPrefixes) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
cccx q[0], q[1], q[2], q[3];
measure q -> c;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t controls = 0;
  moduleOp->walk(
      [&](Operation* operation) { controls += isa<qc::CtrlOp>(operation); });
  EXPECT_EQ(controls, 1);
}

TEST(OpenQASMTargetTest, LowersLanguageBuiltinsOnHardwareQubits) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
gphase(pi / 2);
x $3;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t globalPhases = 0;
  size_t xGates = 0;
  moduleOp->walk([&](Operation* operation) {
    globalPhases += isa<qc::GPhaseOp>(operation);
    xGates += isa<qc::XOp>(operation);
  });
  EXPECT_EQ(globalPhases, 1);
  EXPECT_EQ(xGates, 1);
}

TEST(OpenQASMTargetTest, RejectsMixedQubitAllocationAtTheQCTarget) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
x q;
x $0;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;

  MLIRContext context;
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& value) {
    diagnostic = value.str();
    return success();
  });
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  EXPECT_FALSE(moduleOp);
  EXPECT_NE(diagnostic.find("mixing physical and declared qubits"),
            std::string::npos)
      << diagnostic;
  EXPECT_NE(diagnostic.find("QC translation"), std::string::npos) << diagnostic;
}

TEST(OpenQASMTargetTest, AllocatesCBitStorageForAllBitRegisters) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit local = measure q;
if (local) {
  x q;
}
output bit result;
result = measure q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t classicalAllocations = 0;
  size_t classicalLoads = 0;
  size_t classicalStores = 0;
  moduleOp->walk([&](cbit::AllocOp allocation) {
    ++classicalAllocations;
    EXPECT_EQ(allocation.getInitialization(), cbit::Initialization::Undefined);
  });
  moduleOp->walk([&](cbit::LoadOp) { ++classicalLoads; });
  moduleOp->walk([&](cbit::StoreOp) { ++classicalStores; });
  EXPECT_EQ(classicalAllocations, 2);
  EXPECT_EQ(classicalLoads, 1);
  EXPECT_EQ(classicalStores, 2);
}

TEST(OpenQASMTargetTest, PreservesOrderedScalarAndRegisterOutputs) {
  constexpr llvm::StringLiteral implicitSource = R"qasm(
OPENQASM 3.1;
int count = 1;
bit[2] bits;
bits[0] = true;
bits[1] = false;
float ratio = 2.0;
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(implicitSource);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->outputs.size(), 3);
  EXPECT_EQ(analyzed.program->outputs[0].kind,
            openqasm::frontend::OutputKind::Scalar);
  EXPECT_EQ(analyzed.program->scalars[analyzed.program->outputs[0].symbol].name,
            "count");
  EXPECT_EQ(analyzed.program->outputs[1].kind,
            openqasm::frontend::OutputKind::BitRegister);
  EXPECT_EQ(
      analyzed.program->registers[analyzed.program->outputs[1].symbol].name,
      "bits");
  EXPECT_EQ(analyzed.program->outputs[2].kind,
            openqasm::frontend::OutputKind::Scalar);
  EXPECT_EQ(analyzed.program->scalars[analyzed.program->outputs[2].symbol].name,
            "ratio");

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(implicitSource, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  func::ReturnOp result;
  moduleOp->walk([&](func::ReturnOp operation) { result = operation; });
  ASSERT_TRUE(result);
  ASSERT_EQ(result.getNumOperands(), 3);
  EXPECT_TRUE(result.getOperand(0).getType().isInteger(64));
  const auto bitType =
      dyn_cast<cbit::RegisterType>(result.getOperand(1).getType());
  ASSERT_TRUE(bitType);
  EXPECT_EQ(bitType.getWidth(), 2);
  EXPECT_TRUE(result.getOperand(2).getType().isF64());

  constexpr llvm::StringLiteral explicitSource = R"qasm(
OPENQASM 3.1;
int internal = 1;
output int result;
result = internal + 1;
)qasm";
  auto explicitAnalysis = openqasm::frontend::analyzeOpenQASM(explicitSource);
  ASSERT_TRUE(explicitAnalysis) << explicitAnalysis.diagnostics.front().message;
  ASSERT_EQ(explicitAnalysis.program->outputs.size(), 1);
  EXPECT_EQ(explicitAnalysis.program->outputs.front().kind,
            openqasm::frontend::OutputKind::Scalar);
  EXPECT_EQ(explicitAnalysis.program
                ->scalars[explicitAnalysis.program->outputs.front().symbol]
                .name,
            "result");
}

TEST(OpenQASMTargetTest, SupportsLargeDirectDynamicQubitAccess) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[3163] q;
qubit[3163] aux;
int i = 0;
int j = 1;
cx q[i], aux[j];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t loads = 0;
  size_t controls = 0;
  size_t switches = 0;
  moduleOp->walk([&](memref::LoadOp load) {
    loads += isa<qc::QubitType>(load.getType());
  });
  moduleOp->walk([&](qc::CtrlOp) { ++controls; });
  moduleOp->walk([&](scf::IndexSwitchOp) { ++switches; });
  EXPECT_EQ(loads, 2);
  EXPECT_EQ(controls, 1);
  EXPECT_EQ(switches, 0);
}

TEST(OpenQASMTargetTest, PreservesCompactCustomGateGraph) {
  std::string source = "OPENQASM 3.1;\n"
                       "include \"stdgates.inc\";\n"
                       "gate g0 q { x q; }\n";
  for (size_t level = 1; level <= 24; ++level) {
    source += "gate g" + std::to_string(level) + " q { g" +
              std::to_string(level - 1) + " q; g" + std::to_string(level - 1) +
              " q; }\n";
  }
  source += "qubit q;\ng24 q;\n";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_EQ(std::distance(moduleOp->getOps<func::FuncOp>().begin(),
                          moduleOp->getOps<func::FuncOp>().end()),
            26);
  size_t calls = 0;
  size_t xGates = 0;
  moduleOp->walk([&](Operation* operation) {
    calls += isa<qc::CallOp>(operation);
    xGates += isa<qc::XOp>(operation);
  });
  EXPECT_EQ(calls, 49);
  EXPECT_EQ(xGates, 1);
}

TEST(OpenQASMTargetTest, KeepsEntryPointDistinctFromSourceGateNames) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate main q { x q; }
gate _mqt_entry q { main q; }
gate _mqt_entry0 q { _mqt_entry q; }
qubit q;
_mqt_entry0 q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto entry = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(entry);
  for (const auto* const name : {"main", "_mqt_entry", "_mqt_entry0"}) {
    auto gate = moduleOp->lookupSymbol<func::FuncOp>(name);
    ASSERT_TRUE(gate);
    EXPECT_TRUE(mlir::mqt::isUnitaryFunction(gate));
    EXPECT_NE(entry, gate);
  }
}

TEST(OpenQASMTargetTest, DoesNotMultiplyCustomGatesByRegisterWidth) {
  std::string source = "OPENQASM 3.1;\n"
                       "include \"stdgates.inc\";\n"
                       "gate expanded a, b {\n";
  for (size_t operation = 0; operation < 25; ++operation) {
    source += operation % 2 == 0 ? "  x a;\n" : "  x b;\n";
  }
  source += "}\n"
            "qubit[640] q;\n"
            "qubit[640] aux;\n"
            "int i = 0;\n"
            "int j = 1;\n"
            "expanded q[i], aux[j];\n";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t loads = 0;
  size_t xGates = 0;
  moduleOp->walk([&](memref::LoadOp load) {
    loads += isa<qc::QubitType>(load.getType());
  });
  moduleOp->walk([&](qc::XOp) { ++xGates; });
  EXPECT_EQ(loads, 2);
  EXPECT_EQ(xGates, 25);
}

TEST(OpenQASMTargetTest, LowersGateBodyLoopsAndBuiltinConstants) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate repeated(theta) q {
  for int i in [0:2] { rx(theta + pi + i) q; }
  while (false) { x q; }
}
gate wrapper(theta) q { repeated(theta) q; }
qubit q;
wrapper(0.5) q;
bit result = measure q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t forLoops = 0;
  size_t whileLoops = 0;
  moduleOp->walk([&](Operation* operation) {
    forLoops += isa<scf::ForOp>(operation);
    whileLoops += isa<scf::WhileOp>(operation);
  });
  EXPECT_EQ(forLoops, 1);
  EXPECT_EQ(whileLoops, 1);

  auto repeated = moduleOp->lookupSymbol<func::FuncOp>("repeated");
  ASSERT_TRUE(repeated);
  EXPECT_FALSE(mlir::mqt::isUnitaryFunction(repeated));
  auto wrapper = moduleOp->lookupSymbol<func::FuncOp>("wrapper");
  ASSERT_TRUE(wrapper);
  EXPECT_FALSE(mlir::mqt::isUnitaryFunction(wrapper));
  EXPECT_EQ(std::distance(repeated.getOps<scf::ForOp>().begin(),
                          repeated.getOps<scf::ForOp>().end()),
            1);
  auto entry = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(entry);
  auto calls = entry.getOps<func::CallOp>();
  ASSERT_EQ(std::distance(calls.begin(), calls.end()), 1);
  EXPECT_EQ((*calls.begin()).getCallee(), "wrapper");

  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, GateDefinitionsCaptureGlobalConstants) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
const float theta = pi / 2;
gate g q { rx(theta) q; }
qubit q;
g q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  qc::RXOp rotation;
  moduleOp->walk([&](qc::RXOp application) { rotation = application; });
  ASSERT_TRUE(rotation);
  FloatAttr angle;
  EXPECT_TRUE(matchPattern(rotation.getParameter(0), m_Constant(&angle)));
  EXPECT_DOUBLE_EQ(angle.getValueAsDouble(), std::numbers::pi / 2);
}

TEST(OpenQASMTargetTest, SupportsWholeBitRegisterAssignment) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
bit[2] source = measure q;
output bit[2] target;
target = source;
if (target[0] || target[1]) { x q[0]; }
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  const openqasm::frontend::BitVectorAssignmentStatement* assignment = nullptr;
  for (const auto& statement : analyzed.program->statements) {
    if (const auto* current =
            std::get_if<openqasm::frontend::BitVectorAssignmentStatement>(
                &statement.data)) {
      ASSERT_EQ(assignment, nullptr);
      assignment = current;
    }
  }
  ASSERT_NE(assignment, nullptr);
  ASSERT_EQ(analyzed.program->registers.size(), 3);
  EXPECT_EQ(analyzed.program->registers[assignment->target].name, "target");
  const auto& value =
      analyzed.program->bitVectorExpressions.at(assignment->value);
  EXPECT_EQ(value.kind, openqasm::frontend::BitVectorExpressionKind::Register);
  EXPECT_EQ(analyzed.program->registers[value.reg].name, "source");
  EXPECT_EQ(value.width, 2);

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));

  SmallVector<cbit::WriteOp> writes;
  moduleOp->walk([&](cbit::WriteOp write) { writes.push_back(write); });
  ASSERT_EQ(writes.size(), 1);
  auto read = writes.front().getValue().getDefiningOp<cbit::ReadOp>();
  ASSERT_TRUE(read);
  EXPECT_NE(read.getReg(), writes.front().getReg());
}

TEST(OpenQASMTargetTest, LowersTypedBitVectorBuiltins) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
output bit[5] value;
value[0] = true;
value[1] = false;
value[2] = true;
value[3] = false;
value[4] = true;
uint count = popcount(value);
value = rotl(value, 0);
value = rotr(value, -7);
qubit q;
if (count == 3) { x q; }
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_FALSE(analyzed.program->bitVectorExpressions.empty());
  EXPECT_TRUE(
      llvm::any_of(analyzed.program->expressions, [](const auto& expression) {
        return expression.kind ==
                   openqasm::frontend::ExpressionKind::PopCount &&
               expression.type == openqasm::frontend::ScalarType::Uint;
      }));

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t populationCounts = 0;
  size_t funnelShifts = 0;
  moduleOp->walk([&](Operation* operation) {
    populationCounts += isa<math::CtPopOp>(operation);
    funnelShifts += isa<LLVM::FshlOp, LLVM::FshrOp>(operation);
  });
  EXPECT_EQ(populationCounts, 1);
  EXPECT_EQ(funnelShifts, 1);
}

TEST(OpenQASMTargetTest, LowersRuntimeBitRegisterExpressions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[3] q;
bit[3] value = measure q;
output bit[3] result;
result = (~value & 6) | (value ^ 1);
if ((result >> 1) < (result << 2)) { x q[0]; }
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  EXPECT_TRUE(llvm::any_of(analyzed.program->conditions, [](const auto& value) {
    return value.kind == openqasm::frontend::ConditionKind::BitVectorComparison;
  }));

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, FoldsBitRegisterOvershiftsToZero) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[3] q;
bit[3] value = measure q;
output bit[3] result;
result = value << 3;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  bool hasLeftShift = false;
  moduleOp->walk([&](arith::ShLIOp) { hasLeftShift = true; });
  EXPECT_FALSE(hasLeftShift);
  cbit::WriteOp write;
  moduleOp->walk([&](cbit::WriteOp candidate) { write = candidate; });
  ASSERT_TRUE(write);
  EXPECT_TRUE(matchPattern(write.getValue(), m_Zero()));
}

TEST(OpenQASMTargetTest, LowersQiskitCompatibleBitRegisterShiftDistances) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[3] q;
bit[3] value = measure q;
if ((value << (value & 1)) == 0) {}
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  bool hasShift = false;
  moduleOp->walk([&](arith::ShLIOp) { hasShift = true; });
  EXPECT_TRUE(hasShift);
}

TEST(OpenQASMTargetTest, WidensSizedIntegerBuiltinAndIndexOperands) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"qasm(OPENQASM 3.1;
bit[3] c = 1;
int[3] distance = -1;
c = rotl(c, distance);
c = rotr(c, distance);
)qasm",
      R"qasm(OPENQASM 3.1;
bit[3] c = 0;
uint[2] positive = 2;
int[2] negative = -1;
c[positive] = true;
c[negative] = false;
)qasm",
      R"qasm(OPENQASM 3.1;
qubit q;
int[3] signedExponent = -1;
uint[3] unsignedExponent = 7;
pow(signedExponent) @ x q;
pow(unsignedExponent) @ x q;
)qasm",
  });
  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
  }
}

TEST(OpenQASMTargetTest, SupportsWidthOneBitVectorBuiltins) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
output bit[1] value;
value[0] = measure q;
int distance = -3;
value = rotl(value, distance);
value = rotr(value, 4);
uint count = popcount(value);
rx(count) q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t populationCounts = 0;
  size_t leftShifts = 0;
  size_t rightShifts = 0;
  moduleOp->walk([&](Operation* operation) {
    populationCounts += isa<math::CtPopOp>(operation);
    leftShifts += isa<LLVM::FshlOp>(operation);
    rightShifts += isa<LLVM::FshrOp>(operation);
  });
  EXPECT_EQ(populationCounts, 1);
  EXPECT_EQ(leftShifts, 1);
  EXPECT_EQ(rightShifts, 0);
}

TEST(OpenQASMTargetTest, SupportsWideBitVectorBuiltins) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[65] q;
bit[65] value = measure q;
int distance = 3;
value = rotl(value, distance);
uint count = popcount(value);
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t wideFunnelShifts = 0;
  size_t populationCounts = 0;
  size_t narrowedCounts = 0;
  moduleOp->walk([&](Operation* operation) {
    if (auto shift = dyn_cast<LLVM::FshlOp>(operation)) {
      wideFunnelShifts += shift.getResult().getType().isInteger(65);
    }
    if (auto count = dyn_cast<math::CtPopOp>(operation)) {
      populationCounts += count.getResult().getType().isInteger(65);
    }
    if (auto truncation = dyn_cast<arith::TruncIOp>(operation)) {
      narrowedCounts += truncation.getIn().getType().isInteger(65) &&
                        truncation.getOut().getType().isInteger(64);
    }
  });
  EXPECT_EQ(wideFunnelShifts, 1);
  EXPECT_EQ(populationCounts, 1);
  EXPECT_EQ(narrowedCounts, 1);
}

TEST(OpenQASMTargetTest, SupportsOpenQASM2RegisterConditions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
measure q -> c;
if (c == 1) x q[0];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t conditionals = 0;
  size_t comparisons = 0;
  moduleOp->walk([&](scf::IfOp) { ++conditionals; });
  moduleOp->walk([&](arith::CmpIOp) { ++comparisons; });
  EXPECT_EQ(conditionals, 1);
  EXPECT_EQ(comparisons, 1);
}

TEST(OpenQASMTargetTest, EmitsAllRegisterComparisonPredicates) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
bit[3] c;
c[0] = true;
c[1] = false;
c[2] = true;
qubit q;
if (c == 5) { x q; }
if (c != 5) { x q; }
if (c < 5) { x q; }
if (c <= 5) { x q; }
if (c > 5) { x q; }
if (c >= 5) { x q; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  std::vector<arith::CmpIPredicate> predicates;
  moduleOp->walk([&](arith::CmpIOp comparison) {
    predicates.emplace_back(comparison.getPredicate());
    EXPECT_EQ(
        cast<IntegerAttr>(
            comparison.getRhs().getDefiningOp<arith::ConstantOp>().getValue())
            .getValue(),
        llvm::APInt(3, 5));
  });
  EXPECT_EQ(
      predicates,
      (std::vector{arith::CmpIPredicate::eq, arith::CmpIPredicate::ne,
                   arith::CmpIPredicate::ult, arith::CmpIPredicate::ule,
                   arith::CmpIPredicate::ugt, arith::CmpIPredicate::uge}));
}

TEST(OpenQASMTargetTest, PreservesWideRegisterComparisons) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[65];
if (c == 18446744073709551616) x q[0];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  arith::CmpIOp comparison;
  moduleOp->walk([&](arith::CmpIOp op) { comparison = op; });
  ASSERT_TRUE(comparison);
  EXPECT_EQ(
      cast<IntegerAttr>(
          comparison.getRhs().getDefiningOp<arith::ConstantOp>().getValue())
          .getValue(),
      llvm::APInt(65, 1).shl(64));
}

TEST(OpenQASMTargetTest, EmitsSizedBitRegisterCastCondition) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.0;
include "stdgates.inc";

bit[2] syndrome;
qubit[2] q;

syndrome[0] = measure q[0];
syndrome[1] = measure q[1];

if (uint[2](syndrome) == 3) {
  x q[0];
}
if (uint[2](syndrome) < 3) {
  x q[0];
}
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t conditionalGates = 0;
  moduleOp->walk([&](qc::XOp operation) {
    conditionalGates += operation->getParentOfType<scf::IfOp>() != nullptr;
  });
  EXPECT_EQ(conditionalGates, 2);
  std::vector<arith::CmpIPredicate> predicates;
  moduleOp->walk([&](arith::CmpIOp comparison) {
    predicates.emplace_back(comparison.getPredicate());
    EXPECT_EQ(
        cast<IntegerAttr>(
            comparison.getRhs().getDefiningOp<arith::ConstantOp>().getValue())
            .getInt(),
        3);
  });
  EXPECT_EQ(predicates,
            (std::vector{arith::CmpIPredicate::eq, arith::CmpIPredicate::slt}));
}

TEST(OpenQASMTargetTest, EmitsSignedBitRegisterCastComparisons) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";

bit[2] syndrome;
qubit[2] q;

syndrome[0] = measure q[0];
syndrome[1] = measure q[1];

if (int[2](syndrome) < -1) { x q[0]; }
if (int[2](syndrome) <= -1) { x q[0]; }
if (-1 < int[2](syndrome)) { x q[0]; }
if (-1 <= int[2](syndrome)) { x q[0]; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  std::vector<arith::CmpIPredicate> predicates;
  moduleOp->walk([&](arith::CmpIOp comparison) {
    predicates.emplace_back(comparison.getPredicate());
    EXPECT_TRUE(comparison.getLhs().getType().isInteger(64));
  });
  EXPECT_EQ(
      predicates,
      (std::vector{arith::CmpIPredicate::slt, arith::CmpIPredicate::sle,
                   arith::CmpIPredicate::slt, arith::CmpIPredicate::sle}));
}

TEST(OpenQASMTargetTest, PreservesBitRegisterCastSignedness) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
bit[3] unsigned_bits;
unsigned_bits[0] = true;
unsigned_bits[1] = true;
unsigned_bits[2] = false;
bit[3] signed_bits;
signed_bits[0] = true;
signed_bits[1] = false;
signed_bits[2] = true;
output uint unsigned_value;
unsigned_value = uint[3](unsigned_bits);
output int signed_value;
signed_value = int[3](signed_bits);
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  func::ReturnOp result;
  moduleOp->walk([&](func::ReturnOp operation) { result = operation; });
  ASSERT_TRUE(result);
  ASSERT_EQ(result.getNumOperands(), 2);
  auto unsignedCast = result.getOperand(0).getDefiningOp<arith::ExtUIOp>();
  auto signedCast = result.getOperand(1).getDefiningOp<arith::ExtSIOp>();
  ASSERT_TRUE(unsignedCast);
  ASSERT_TRUE(signedCast);
  EXPECT_TRUE(unsignedCast.getIn().getDefiningOp<cbit::ReadOp>());
  EXPECT_TRUE(signedCast.getIn().getDefiningOp<cbit::ReadOp>());
}

TEST(OpenQASMTargetTest, ZeroInitializesUnmeasuredOpenQASM2Registers) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[2];
if (c == 0) x q[0];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));

  const auto returned = returnedBitValues(*moduleOp);
  ASSERT_EQ(returned.size(), 2);
  EXPECT_TRUE(llvm::none_of(
      returned, [](const auto& value) { return value.has_value(); }));
  size_t xGates = 0;
  moduleOp->walk([&](cbit::AllocOp alloc) {
    EXPECT_EQ(alloc.getInitialization(), cbit::Initialization::Zero);
  });
  moduleOp->walk([&](qc::XOp) { ++xGates; });
  EXPECT_EQ(xGates, 1);
}

TEST(OpenQASMTargetTest, ZeroInitializesUntouchedOpenQASM2RegisterBits) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[2];
h q[0];
measure q[0] -> c[0];
if (c == 1) x q[0];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));

  const auto returned = returnedBitValues(*moduleOp);
  ASSERT_EQ(returned.size(), 2);
  EXPECT_FALSE(returned[1]);

  size_t conditionals = 0;
  moduleOp->walk([&](scf::IfOp) { ++conditionals; });
  EXPECT_GT(conditionals, 0);
}

TEST(OpenQASMTargetTest, SelectsFloatingPowForNegativeSignedExponent) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
int base = 4;
float result = pow(base, -2);
qubit q;
if (result == 0.0625) { x q; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  bool foundResult = false;
  moduleOp->walk([&](arith::ConstantFloatOp constant) {
    foundResult |= constant.value().convertToDouble() == 0.0625;
  });
  EXPECT_TRUE(foundResult);
}

TEST(OpenQASMTargetTest, PreservesSignedPowResultWithUnsignedExponent) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
int base = -2;
uint exponent = 3;
output int result;
result = pow(base, exponent);
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  const openqasm::frontend::ScalarAssignmentStatement* assignment = nullptr;
  for (const auto& statement : analyzed.program->statements) {
    if (const auto* current =
            std::get_if<openqasm::frontend::ScalarAssignmentStatement>(
                &statement.data);
        current != nullptr &&
        analyzed.program->scalars[current->scalar].name == "result") {
      assignment = current;
    }
  }
  ASSERT_NE(assignment, nullptr);
  ASSERT_TRUE(assignment->value);
  const auto& power = analyzed.program->expressions[*assignment->value];
  EXPECT_EQ(power.kind, openqasm::frontend::ExpressionKind::Power);
  EXPECT_EQ(power.type, openqasm::frontend::ScalarType::Int);
  EXPECT_EQ(analyzed.program->expressions[power.lhs].type,
            openqasm::frontend::ScalarType::Int);
  EXPECT_EQ(analyzed.program->expressions[power.rhs].type,
            openqasm::frontend::ScalarType::Uint);

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t integerPowers = 0;
  size_t floatConversions = 0;
  moduleOp->walk([&](scf::WhileOp) { ++integerPowers; });
  moduleOp->walk([&](Operation* operation) {
    floatConversions += isa<arith::SIToFPOp, arith::UIToFPOp>(operation);
  });
  EXPECT_EQ(integerPowers, 1);
  EXPECT_EQ(floatConversions, 0);
}

TEST(OpenQASMTargetTest, SupportsBitMeasurementReassignment) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
bit measured;
measured = measure q;
if (measured) { x q; }
measured = measure q;
if (!measured) { h q; }
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t measurements = 0;
  moduleOp->walk([&](qc::MeasureOp) { ++measurements; });
  EXPECT_EQ(measurements, 2);
}

TEST(OpenQASMTargetTest, EmitsStructuredDiagnosticsWithIncludeStacks) {
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "OPENQASM 3.1;\ninclude \"stdgates.inc\";\n"
                                   "include \"outer.inc\";\n",
                                   "main.qasm"),
                               llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "include \"nested.inc\";\n", "outer.inc"),
                               llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "qubit q;\npow(9007199254740993) @ x q;\n", "nested.inc"),
      llvm::SMLoc());

  MLIRContext context;
  std::string message;
  Location location = UnknownLoc::get(&context);
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    message = diagnostic.str();
    location = diagnostic.getLocation();
    return success();
  });
  auto moduleOp = qc::translateOpenQASMToQC(sourceMgr, &context);
  EXPECT_FALSE(moduleOp);
  EXPECT_NE(message.find("cannot be represented exactly"), std::string::npos);
  const auto mainCall = dyn_cast<CallSiteLoc>(location);
  ASSERT_TRUE(mainCall);
  const auto mainLocation = dyn_cast<FileLineColLoc>(mainCall.getCaller());
  ASSERT_TRUE(mainLocation);
  EXPECT_EQ(mainLocation.getFilename(), "main.qasm");
  EXPECT_EQ(mainLocation.getLine(), 3);
  const auto outerCall = dyn_cast<CallSiteLoc>(mainCall.getCallee());
  ASSERT_TRUE(outerCall);
  const auto outerLocation = dyn_cast<FileLineColLoc>(outerCall.getCaller());
  ASSERT_TRUE(outerLocation);
  EXPECT_EQ(outerLocation.getFilename(), "outer.inc");
  EXPECT_EQ(outerLocation.getLine(), 1);
  const auto nestedLocation = dyn_cast<FileLineColLoc>(outerCall.getCallee());
  ASSERT_TRUE(nestedLocation);
  EXPECT_EQ(nestedLocation.getFilename(), "nested.inc");
  EXPECT_EQ(nestedLocation.getLine(), 2);
}

TEST(OpenQASMTargetTest,
     NormalizesKnownScalarIndicesAndRejectsDuplicateQubits) {
  constexpr llvm::StringLiteral indexSource = R"qasm(
OPENQASM 3.1;
qubit[3] q;
x q[-1];
bit[3] c = measure q;
if (c[-1]) { h q[-1]; }
int i = -1;
x q[i];
c[i] = measure q[i];
if (c[i]) { x q[0]; }
output bit[3] result;
result = measure q;
)qasm";
  MLIRContext indexContext;
  auto indexed = qc::translateOpenQASMToQC(indexSource, &indexContext);
  ASSERT_TRUE(indexed);
  EXPECT_TRUE(succeeded(verify(*indexed)));

  constexpr llvm::StringLiteral aliasSource = R"qasm(
OPENQASM 3.1;
qubit[2] q;
int i = 0;
cx q[i], q[i];
bit[2] result = measure q;
)qasm";
  MLIRContext aliasContext;
  auto aliased = qc::translateOpenQASMToQC(aliasSource, &aliasContext);
  EXPECT_FALSE(aliased);
}

TEST(OpenQASMTargetTest, LoadsDynamicQubitGatesDirectly) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
int i = 0;
x q[i];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t switches = 0;
  size_t loads = 0;
  moduleOp->walk([&](scf::IndexSwitchOp) { ++switches; });
  moduleOp->walk([&](memref::LoadOp load) {
    if (!isa<qc::QubitType>(load.getType())) {
      return;
    }
    ++loads;
    EXPECT_TRUE(load.getIndices().front().getType().isIndex());
  });
  EXPECT_EQ(switches, 0);
  EXPECT_EQ(loads, 1);
}

TEST(OpenQASMTargetTest, LowersNativeSwitchWithCasesAndCarriedState) {
  for (auto [selector, expected] : std::to_array<std::pair<int, int>>(
           {{1, 10}, {3, 10}, {2, 20}, {0, 30}})) {
    SCOPED_TRACE(selector);
    const auto source =
        "OPENQASM 3.1; int selector = " + std::to_string(selector) + R"qasm(;
include "stdgates.inc";
qubit q;
output int result;
result = 0;
switch (selector) {
  case 1, 3 {
    result = 10;
    x q;
  }
  case 2 {
    result = 20;
    h q;
  }
  default {
    result = 30;
  }
}
)qasm";

    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    moduleOp->walk([&](scf::IndexSwitchOp switchOp) {
      // Qiskit accepts unsigned casts of the normalized 64-bit selector.
      EXPECT_TRUE(switchOp.getArg().getDefiningOp<arith::IndexCastUIOp>());
    });
    // A multi-label branch must emit its quantum body only once.
    size_t xGates = 0;
    size_t hGates = 0;
    moduleOp->walk([&](qc::XOp) { ++xGates; });
    moduleOp->walk([&](qc::HOp) { ++hGates; });
    EXPECT_EQ(xGates, 1);
    EXPECT_EQ(hGates, 1);
    PassManager canonicalizer(&context);
    canonicalizer.addPass(createCanonicalizerPass());
    ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));
    auto function = *moduleOp->getOps<func::FuncOp>().begin();
    auto returned =
        cast<func::ReturnOp>(function.getBody().front().getTerminator());
    APInt value;
    ASSERT_TRUE(matchPattern(returned.getOperand(0), m_ConstantInt(&value)));
    EXPECT_EQ(value.getSExtValue(), expected);
  }
}

TEST(OpenQASMTargetTest, RestoresLocalScalarsWhenEmittingSwitchBodies) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
bit choose = measure q;
output int result;
result = 0;
switch (int(choose)) {
  case 0, 1 {
    if (choose) { int local = 1; result = local; }
    else { int local = 2; result = local; }
    for int i in [0:1] {
      int local = i;
      if (choose) { result = local; continue; }
      result += local;
    }
    while (choose) {
      int local = 3;
      if (choose) { result = local; break; }
      choose = false;
    }
  }
  default { result = 4; }
}
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t switches = 0;
  moduleOp->walk([&](scf::IndexSwitchOp switchOp) {
    ++switches;
    // Only the enclosing result is carried; branch locals must not escape.
    EXPECT_EQ(switchOp.getNumResults(), 1);
  });
  EXPECT_EQ(switches, 2);
}

TEST(OpenQASMTargetTest, PreservesLoopExitSwitchLabelsAndDefault) {
  constexpr auto selectors =
      std::to_array<std::pair<llvm::StringLiteral, int64_t>>({
          {"int selector = -1;", 7},
          {"int selector = 4294967296;", 7},
          {"uint[3] selector = 7;", 13},
          {"int selector = 3;", 9},
          {"int selector = 0;", 2},
          {"int selector = 11;", 5},
          {"int selector = 15;", 17},
          {"uint[64] selector = 18446744073709551615;", 7},
      });
  for (auto [declaration, expected] : selectors) {
    SCOPED_TRACE(declaration.str());
    const auto source = "OPENQASM 3.1; " + declaration.str() + R"qasm(
output int result;
result = 0;
while (true) {
  switch (selector) {
    case -1, 4294967296 { int local = 7; result = local; break; }
    case 7 { int local = 13; result = local; break; }
    case 0 { int local = 2; result = local; break; }
    case 11 { int local = 5; result = local; break; }
    case 15 { int local = 17; result = local; break; }
    default { int local = 9; result = local; break; }
  }
}
)qasm";
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    PassManager canonicalizer(&context);
    canonicalizer.addPass(createCanonicalizerPass());
    ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));
    auto function = *moduleOp->getOps<func::FuncOp>().begin();
    auto returned =
        cast<func::ReturnOp>(function.getBody().front().getTerminator());
    ASSERT_EQ(returned.getNumOperands(), 1);
    APInt value;
    ASSERT_TRUE(matchPattern(returned.getOperand(0), m_ConstantInt(&value)));
    EXPECT_EQ(value.getSExtValue(), expected);
  }
}

TEST(OpenQASMTargetTest, PreservesNarrowUnsignedSwitchValues) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
uint[3] selector = 7;
output int result;
result = 0;
switch (selector) {
  case 7 { result = 42; }
  default { result = -1; }
}
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));

  auto function = *moduleOp->getOps<func::FuncOp>().begin();
  auto result =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  ASSERT_EQ(result.getNumOperands(), 1);
  APInt value;
  ASSERT_TRUE(matchPattern(result.getOperand(0), m_ConstantInt(&value)));
  EXPECT_EQ(value.getSExtValue(), 42);
}

TEST(OpenQASMTargetTest, HandlesWidthOneAndMultipleDynamicQubitLoads) {
  constexpr llvm::StringLiteral widthOneSource = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[1] q;
int i = 0;
x q[i];
)qasm";
  MLIRContext widthOneContext;
  auto widthOneModule =
      qc::translateOpenQASMToQC(widthOneSource, &widthOneContext);
  ASSERT_TRUE(widthOneModule);
  size_t widthOneSwitches = 0;
  size_t widthOneLoads = 0;
  widthOneModule->walk([&](scf::IndexSwitchOp) { ++widthOneSwitches; });
  widthOneModule->walk([&](memref::LoadOp load) {
    widthOneLoads += isa<qc::QubitType>(load.getType());
  });
  EXPECT_EQ(widthOneSwitches, 0);
  EXPECT_EQ(widthOneLoads, 1);

  constexpr llvm::StringLiteral nestedSource = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] left;
qubit[2] right;
int i = 0;
int j = 1;
cx left[i], right[j];
)qasm";
  MLIRContext nestedContext;
  auto nestedModule = qc::translateOpenQASMToQC(nestedSource, &nestedContext);
  ASSERT_TRUE(nestedModule);
  ASSERT_TRUE(succeeded(verify(*nestedModule)));
  size_t switches = 0;
  size_t controls = 0;
  nestedModule->walk([&](scf::IndexSwitchOp) { ++switches; });
  nestedModule->walk([&](qc::CtrlOp) { ++controls; });
  size_t loads = 0;
  nestedModule->walk([&](memref::LoadOp load) {
    loads += isa<qc::QubitType>(load.getType());
  });
  EXPECT_EQ(switches, 0);
  EXPECT_EQ(controls, 1);
  EXPECT_EQ(loads, 2);
}

TEST(OpenQASMTargetTest, LoadsEveryDynamicQuantumStatementDirectly) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[4] q;
int i = 0;
int j = 1;
negctrl @ x q[i], q[j];
bit measured = measure q[i];
reset q[j];
barrier q[i], q[j];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t switches = 0;
  size_t loads = 0;
  size_t measurements = 0;
  size_t resets = 0;
  size_t barriers = 0;
  moduleOp->walk([&](scf::IndexSwitchOp) { ++switches; });
  moduleOp->walk([&](memref::LoadOp load) {
    if (isa<qc::QubitType>(load.getType())) {
      ++loads;
      EXPECT_TRUE(load.getIndices().front().getType().isIndex());
    }
  });
  moduleOp->walk([&](qc::MeasureOp measurement) {
    ++measurements;
    auto load = measurement.getQubit().getDefiningOp<memref::LoadOp>();
    ASSERT_TRUE(load);
    EXPECT_TRUE(load.getIndices().front().getType().isIndex());
  });
  moduleOp->walk([&](qc::ResetOp) { ++resets; });
  moduleOp->walk([&](qc::BarrierOp) { ++barriers; });
  EXPECT_EQ(switches, 0);
  EXPECT_EQ(loads, 6);
  EXPECT_EQ(measurements, 1);
  EXPECT_EQ(resets, 1);
  EXPECT_EQ(barriers, 1);
}

TEST(OpenQASMTargetTest, QuantumEmissionDoesNotScaleWithRegisterWidth) {
  const auto operationCount = [](const int64_t width) {
    const auto source = "OPENQASM 3.1;\ninclude \"stdgates.inc\";\nqubit[" +
                        std::to_string(width) + "] q;\nint i = 0;\nh q[i];\n";
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    EXPECT_TRUE(moduleOp);
    if (!moduleOp) {
      return size_t{0};
    }
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    size_t operations = 0;
    moduleOp->walk([&](Operation*) { ++operations; });
    return operations;
  };

  EXPECT_EQ(operationCount(2),
            operationCount(std::numeric_limits<int64_t>::max()));
}

TEST(OpenQASMTargetTest, ImportsLargeQuantumAndClassicalRegisters) {
  constexpr llvm::StringLiteral source =
      "OPENQASM 3.1; include \"stdgates.inc\"; "
      "qubit[2000001] q; bit[2000000] c; x q[2000000]; "
      "c[1999999] = measure q[2000000]; "
      "output bit result; result = c[1999999];";
  MLIRContext context;
  auto moduleOp =
      qc::translateOpenQASMToQC(source, &context, {.maxOperations = 32});
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t quantumRegisters = 0;
  moduleOp->walk([&](memref::AllocOp alloc) {
    if (isa<qc::QubitType>(alloc.getType().getElementType())) {
      ++quantumRegisters;
      EXPECT_EQ(alloc.getType().getDimSize(0), 2'000'001);
    }
  });
  EXPECT_EQ(quantumRegisters, 1);
  size_t classicalRegisters = 0;
  moduleOp->walk([&](cbit::AllocOp alloc) {
    if (alloc.getType().getWidth() == 2'000'000) {
      ++classicalRegisters;
    }
  });
  EXPECT_EQ(classicalRegisters, 1);
}

TEST(OpenQASMTargetTest, LargeStaticBarrierAvoidsAliasChecks) {
  constexpr size_t width = 10'000;
  const auto source =
      "OPENQASM 3.1;\nqubit[" + std::to_string(width) + "] q;\nbarrier q;\n";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t loads = 0;
  size_t barriers = 0;
  moduleOp->walk([&](memref::LoadOp load) {
    if (isa<qc::QubitType>(load.getType())) {
      ++loads;
    }
  });
  moduleOp->walk([&](qc::BarrierOp) { ++barriers; });
  EXPECT_EQ(loads, width);
  EXPECT_EQ(barriers, 1);
}

TEST(OpenQASMTargetTest, SupportsOrdinaryBitInitializationAndAssignment) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit enabled = false;
enabled = true;
bit[2] flags;
flags[0] = enabled;
flags[1] = !enabled;
if (flags[0] && !flags[1]) { x q; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t xGates = 0;
  moduleOp->walk([&](qc::XOp) { ++xGates; });
  EXPECT_EQ(xGates, 1);
}

TEST(OpenQASMTargetTest, SupportsTargetlessMeasurements) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
measure q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t measurements = 0;
  moduleOp->walk([&](qc::MeasureOp) { ++measurements; });
  EXPECT_EQ(measurements, 1);
}

TEST(OpenQASMTargetTest, PromotesMixedRangeEndpointsBeforeIteration) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
const uint start = 0;
const int stop = -1;
qubit q;
for uint i in [start:-1:stop] { x q; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));
  size_t loops = 0;
  size_t xGates = 0;
  moduleOp->walk([&](Operation* operation) {
    loops += isa<scf::ForOp>(operation);
    xGates += isa<qc::XOp>(operation);
  });
  EXPECT_EQ(loops, 0);
  EXPECT_EQ(xGates, 0);
}

TEST(OpenQASMTargetTest, PreservesMixedPositiveRangeEndpointPromotion) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
const uint stop = 1;
qubit q;
for int i in [-1:stop] { x q; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));
  size_t loops = 0;
  size_t xGates = 0;
  moduleOp->walk([&](Operation* operation) {
    loops += isa<scf::ForOp>(operation);
    xGates += isa<qc::XOp>(operation);
  });
  EXPECT_EQ(loops, 0);
  EXPECT_EQ(xGates, 0);
}

TEST(OpenQASMTargetTest, ThreadsGateParametersIntoWhileConditions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate conditional(theta) q {
  while (theta > 0.0) { x q; }
}
qubit q;
conditional(0.0) q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t loops = 0;
  moduleOp->walk([&](scf::WhileOp) { ++loops; });
  EXPECT_EQ(loops, 1);
}

TEST(OpenQASMTargetTest, RejectsModifiersOnStructuredCustomGatesAtQCTarget) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate looped(theta) q {
  for int i in [0:0] { p(theta) q; }
}
qubit q;
inv @ looped(pi / 2) q;
)qasm";

  MLIRContext context;
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& value) {
    diagnostic = value.str();
    return success();
  });
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  EXPECT_FALSE(moduleOp);
  EXPECT_NE(diagnostic.find("structured control flow"), std::string::npos);
}

TEST(OpenQASMTargetTest,
     RejectsModifiersOnTransitivelyStructuredCustomGatesAtQCTarget) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate looped q { for int i in [0:0] { x q; } }
gate wrapper q { looped q; }
qubit q;
inv @ wrapper q;
)qasm";

  MLIRContext context;
  std::string diagnostic;
  Location location = UnknownLoc::get(&context);
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& value) {
    diagnostic = value.str();
    location = value.getLocation();
    return success();
  });
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  EXPECT_FALSE(moduleOp);
  const auto fileLocation = dyn_cast<FileLineColLoc>(location);
  ASSERT_TRUE(fileLocation);
  EXPECT_EQ(fileLocation.getFilename(), "<input>");
  EXPECT_EQ(fileLocation.getLine(), 7);
  EXPECT_EQ(fileLocation.getColumn(), 1);
  EXPECT_NE(diagnostic.find("structured control flow"), std::string::npos);
}

TEST(OpenQASMTargetTest, PreservesUnreachableStructuredCustomGates) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate looped q { for int i in [0:0] { x q; } }
gate wrapper q { looped q; }
qubit q;
x q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  auto looped = moduleOp->lookupSymbol<func::FuncOp>("looped");
  auto wrapper = moduleOp->lookupSymbol<func::FuncOp>("wrapper");
  ASSERT_TRUE(looped);
  ASSERT_TRUE(wrapper);
  EXPECT_TRUE(mlir::mqt::isUnitaryFunction(looped));
  EXPECT_TRUE(mlir::mqt::isUnitaryFunction(wrapper));
  EXPECT_EQ(std::distance(wrapper.getOps<qc::CallOp>().begin(),
                          wrapper.getOps<qc::CallOp>().end()),
            1);
}

TEST(OpenQASMTargetTest, RejectsMutableRuntimeQuantumIndices) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
int i = 0;
bit choose = measure q[0];
if (choose) { i = 1; }
x q[i];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  EXPECT_FALSE(moduleOp);
}

TEST(OpenQASMTargetTest, LowersRuntimeIndicesAcrossStatementKinds) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"qasm(OPENQASM 3.1; include "stdgates.inc"; qubit[2] q;
bit[2] c = measure q;
int i = 0; bit choose = measure q[0]; if (choose) { i = 1; }
if (c[i]) { x q[0]; })qasm",
      "OPENQASM 3.1; qubit[2] q; bit[2] c = measure q; int i = 0; "
      "bit choose = measure q[0]; if (choose) { i = 1; } bool value = c[i];",
      "OPENQASM 3.1; qubit[2] q; bit[2] c = measure q; int i = 0; "
      "bool value = false; "
      "bit choose = measure q[0]; if (choose) { i = 1; } value = c[i];",
      "OPENQASM 3.1; qubit[2] q; bit[2] c = measure q; int i = 0; "
      "bit choose = measure q[0]; if (choose) { i = 1; } c[i] = true;",
      "OPENQASM 3.1; qubit[2] q; bit[2] c = measure q; int i = 0; "
      "bit choose = measure q[0]; if (choose) { i = 1; } "
      "c[i] = measure q[0];",
  });

  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
  }

  constexpr auto rejectedQuantumSources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; qubit[2] q; int i = 0; "
      "bit choose = measure q[0]; if (choose) { i = 1; } reset q[i];",
      "OPENQASM 3.1; qubit[2] q; int i = 0; "
      "bit choose = measure q[0]; if (choose) { i = 1; } barrier q[i];",
  });
  for (const auto source : rejectedQuantumSources) {
    SCOPED_TRACE(source.str());
    MLIRContext context;
    EXPECT_FALSE(qc::translateOpenQASMToQC(source, &context));
  }
}

TEST(OpenQASMTargetTest, RejectsLoopVariantQuantumIndicesAtQCTarget) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
int i = 0;
bit repeat = measure q[0];
while (repeat) { x q[i]; i = 1; repeat = measure q[0]; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  EXPECT_FALSE(moduleOp);
}

TEST(OpenQASMTargetTest, LowersMultiIterationInductionIndicesAtQCTarget) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[4] q;
for uint i in [0:2] { int x = i + 1; h q[x]; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, LowersProvenAffineIndicesWithoutRuntimeGuards) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[8] q;
qubit[8] left;
qubit[8] right;
int last = 7;
for int i in [0:6] {
  cx q[i], q[i + 1];
  h q[last - i];
  for int j in [i + 1:last] {
    cx q[j], q[i];
    for int step in [0:j] {
      cx left[j - step], right[j];
    }
  }
}
int stride = 2;
for int i in [0:stride:6] { x q[i]; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t forLoops = 0;
  size_t whileLoops = 0;
  size_t selections = 0;
  moduleOp->walk([&](scf::ForOp) { ++forLoops; });
  moduleOp->walk([&](scf::WhileOp) { ++whileLoops; });
  moduleOp->walk([&](arith::SelectOp) { ++selections; });
  EXPECT_EQ(forLoops, 4);
  EXPECT_EQ(whileLoops, 0);
  EXPECT_EQ(selections, 0);
  std::string text;
  llvm::raw_string_ostream stream(text);
  moduleOp->print(stream);
  EXPECT_EQ(text.find("i128"), std::string::npos);
}

TEST(OpenQASMTargetTest, LowersIntegerArithmeticAtItsMachineWidth) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
int turns = 0;
for int i in [0:2] { turns += 1; }
rx(turns) q;
)qasm",
      "OPENQASM 3.1; int value = 1; int derived = value + 1;",
      R"qasm(OPENQASM 3.1; include "stdgates.inc"; qubit q; int value = 1;
if (value + 1 > 0) { x q; })qasm",
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit q; int value = 1; "
      "rx(value + 1) q;",
      "OPENQASM 3.1; int value = 1; bool result = value + 1 > 0;",
      "OPENQASM 3.1; int value = 1; bit result; result = value + 1 > 0;",
  });

  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    moduleOp->walk([&](arith::AddIOp add) {
      EXPECT_TRUE(add.getType().isInteger(64) || add.getType().isIndex());
    });
  }
}

TEST(OpenQASMTargetTest, LowersRuntimeSignedAndUnsignedIntegerOperators) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
int signedValue = 7;
int signedOperand = 2;
signedValue = -signedValue;
signedValue = signedValue + signedOperand;
signedValue = signedValue - signedOperand;
signedValue = signedValue * signedOperand;
signedValue = signedValue / signedOperand;
signedValue = signedValue % signedOperand;
signedValue = signedValue ** signedOperand;
uint unsignedValue = 7;
uint unsignedOperand = 2;
unsignedValue = -unsignedValue;
unsignedValue = unsignedValue + unsignedOperand;
unsignedValue = unsignedValue - unsignedOperand;
unsignedValue = unsignedValue * unsignedOperand;
unsignedValue = unsignedValue / unsignedOperand;
unsignedValue = unsignedValue % unsignedOperand;
unsignedValue = unsignedValue ** unsignedOperand;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t powerLoops = 0;
  moduleOp->walk([&](scf::WhileOp) { ++powerLoops; });
  EXPECT_EQ(powerLoops, 2);
}

TEST(OpenQASMTargetTest, AllocatesGlobalQubitsAfterLoopWithBreak) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
for int i in [0:2] {
  x q;
  if (i == 1) { break; }
}
qubit later;
qubit[2] reg;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, UsesConstantBoundsForStaticInclusiveRanges) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; qubit q; for int i in [0:1:2] { x q; }",
      "OPENQASM 3.1; qubit q; for int i in [int[8](0):uint[8](1):int[8](2)] { "
      "x q; }",
      "OPENQASM 3.1; qubit q; for int i in [2:-1:0] { x q; }",
      "OPENQASM 3.1; qubit q; for int i in [3:1:0] { x q; }",
      "OPENQASM 3.1; qubit q; for int i in [7:1:7] { x q; }",
      "OPENQASM 3.1; qubit q; for int i in [0:2:3] { x q; }",
      R"qasm(OPENQASM 3.1; qubit q;
for int i in [9223372036854775806:1:9223372036854775807] { x q; })qasm",
  });
  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    size_t forLoops = 0;
    size_t whileLoops = 0;
    size_t divisions = 0;
    moduleOp->walk([&](scf::ForOp) { ++forLoops; });
    moduleOp->walk([&](scf::WhileOp) { ++whileLoops; });
    moduleOp->walk([&](arith::DivUIOp) { ++divisions; });
    EXPECT_EQ(forLoops, 1);
    EXPECT_EQ(whileLoops, 0);
    EXPECT_EQ(divisions, 0);
  }
}

TEST(OpenQASMTargetTest, UsesComparisonDrivenDynamicInclusiveRanges) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
int[8] start = 0;
int[8] step = 1;
uint[8] stop = 2;
bit choose = measure q;
if (choose) { start = 1; }
for int i in [start:step:stop] { x q; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t whileLoops = 0;
  size_t divisions = 0;
  moduleOp->walk([&](scf::WhileOp) { ++whileLoops; });
  moduleOp->walk([&](arith::DivUIOp) { ++divisions; });
  EXPECT_EQ(whileLoops, 1);
  EXPECT_EQ(divisions, 0);
}

TEST(OpenQASMTargetTest, PreservesStaticallySelectedIndexState) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
int i = 0;
if (false) { i = 1; pow(2) @ x q[1]; }
for int outer in [0:0] { for int inner in [1:0] { i = 1; } }
x q[i];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t conditionals = 0;
  size_t indexSwitches = 0;
  size_t xGates = 0;
  size_t qubitLoads = 0;
  size_t powers = 0;
  moduleOp->walk([&](scf::IfOp) { ++conditionals; });
  moduleOp->walk([&](scf::IndexSwitchOp) { ++indexSwitches; });
  moduleOp->walk([&](qc::XOp) { ++xGates; });
  moduleOp->walk([&](memref::LoadOp load) {
    qubitLoads += isa<qc::QubitType>(load.getType());
  });
  moduleOp->walk([&](qc::PowOp) { ++powers; });
  EXPECT_EQ(conditionals, 0);
  EXPECT_EQ(indexSwitches, 0);
  EXPECT_EQ(xGates, 1);
  EXPECT_EQ(qubitLoads, 1);
  EXPECT_EQ(powers, 0);
}

TEST(OpenQASMTargetTest, PreservesEqualConstantIndexJoins) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
int i = 0;
bit choose = measure q[0];
if (choose) { i = 1; } else { i = 1; }
x q[i];
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, LowersShortCircuitBooleanEvaluation) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[2] q;
bit[2] measured = measure q;
float negative = -1.0;
float notANumber = sqrt(negative);
if ((measured[0] && measured[1]) || notANumber != notANumber) { x q[0]; }
output bit[2] result;
result = measure q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  SmallVector<int64_t> firstMeasuredIndices;
  bool sawUnorderedInequality = false;
  size_t shortCircuitOperations = 0;
  size_t eagerLogicalOperations = 0;
  moduleOp->walk([&](Operation* operation) {
    if (auto comparison = dyn_cast<arith::CmpFOp>(operation)) {
      sawUnorderedInequality |=
          comparison.getPredicate() == arith::CmpFPredicate::UNE;
    }
    if (auto conditional = dyn_cast<scf::IfOp>(operation)) {
      shortCircuitOperations += conditional.getNumResults() == 1;
    }
    eagerLogicalOperations += isa<arith::AndIOp, arith::OrIOp>(operation);
    auto measurement = dyn_cast<qc::MeasureOp>(operation);
    if (!measurement || firstMeasuredIndices.size() == 2) {
      return;
    }
    auto load = measurement.getQubit().getDefiningOp<memref::LoadOp>();
    if (!load || load.getIndices().empty()) {
      return;
    }
    APInt index;
    if (matchPattern(load.getIndices().front(), m_ConstantInt(&index))) {
      firstMeasuredIndices.push_back(index.getSExtValue());
    }
  });
  EXPECT_EQ(firstMeasuredIndices, (SmallVector<int64_t>{0, 1}));
  EXPECT_EQ(shortCircuitOperations, 2);
  EXPECT_EQ(eagerLogicalOperations, 0);
  EXPECT_TRUE(sawUnorderedInequality);
}

TEST(OpenQASMTargetTest, EmitsStructuredLoopsWithCarriedMutableState) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
float theta = 0.0;
for int i in [0:2] {
  theta += 0.125;
  h q;
}
bit repeat = measure q;
while (repeat) {
  theta += 0.25;
  rx(theta) q;
  repeat = measure q;
}
rx(theta) q;
bit result = measure q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  scf::ForOp forLoop;
  scf::WhileOp whileLoop;
  moduleOp->walk([&](Operation* operation) {
    if (auto loop = dyn_cast<scf::ForOp>(operation)) {
      forLoop = loop;
    }
    if (auto loop = dyn_cast<scf::WhileOp>(operation)) {
      whileLoop = loop;
    }
  });
  ASSERT_TRUE(forLoop);
  ASSERT_TRUE(whileLoop);
  EXPECT_EQ(forLoop.getInitArgs().size(), 1);
  EXPECT_EQ(forLoop.getNumResults(), 1);
  EXPECT_EQ(forLoop.getBody()->getTerminator()->getNumOperands(), 1);
  EXPECT_EQ(whileLoop.getInits().size(), 1);
  EXPECT_EQ(whileLoop.getNumResults(), 1);
  EXPECT_EQ(whileLoop.getBeforeBody()->getTerminator()->getNumOperands(), 2);
  EXPECT_EQ(whileLoop.getAfterBody()->getTerminator()->getNumOperands(), 1);
  EXPECT_FALSE(whileLoop.getBeforeBody()->getOps<cbit::LoadOp>().empty());
  EXPECT_FALSE(whileLoop.getAfterBody()->getOps<cbit::StoreOp>().empty());
  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));
  forLoop = {};
  moduleOp->walk([&](scf::ForOp loop) { forLoop = loop; });
  ASSERT_TRUE(forLoop);
  APInt lower;
  APInt upper;
  APInt step;
  ASSERT_TRUE(matchPattern(forLoop.getLowerBound(), m_ConstantInt(&lower)));
  ASSERT_TRUE(matchPattern(forLoop.getUpperBound(), m_ConstantInt(&upper)));
  ASSERT_TRUE(matchPattern(forLoop.getStep(), m_ConstantInt(&step)));
  EXPECT_EQ(lower.getSExtValue(), 0);
  EXPECT_EQ(upper.getSExtValue(), 3);
  EXPECT_EQ(step.getSExtValue(), 1);

  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST(OpenQASMTargetTest, UsesCBitAcrossBranchesAndWhileLoops) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
bool choose = true;
bit branch;
if (choose) {
  branch = measure q[0];
} else {
  branch = measure q[1];
}
while (branch) {
  h q[0];
  branch = measure q[0];
}
if (branch) { x q[1]; }
output bit[2] result;
result = measure q;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  bool branchStoresBit = false;
  bool whileLoadsAndStoresBit = false;
  moduleOp->walk([&](Operation* operation) {
    if (auto conditional = dyn_cast<scf::IfOp>(operation)) {
      size_t thenStores = 0;
      size_t elseStores = 0;
      conditional.getThenRegion().walk([&](cbit::StoreOp) { ++thenStores; });
      conditional.getElseRegion().walk([&](cbit::StoreOp) { ++elseStores; });
      branchStoresBit |= conditional.getNumResults() == 0 && thenStores == 1 &&
                         elseStores == 1;
    }
    if (auto loop = dyn_cast<scf::WhileOp>(operation)) {
      size_t loads = 0;
      size_t stores = 0;
      loop.getBefore().walk([&](cbit::LoadOp) { ++loads; });
      loop.getAfter().walk([&](cbit::StoreOp) { ++stores; });
      whileLoadsAndStoresBit |=
          loop.getNumResults() == 0 && loads != 0 && stores != 0;
    }
  });
  EXPECT_TRUE(branchStoresBit);
  EXPECT_TRUE(whileLoadsAndStoresBit);
}

TEST(OpenQASMTargetTest, StoresDynamicBitsWithoutLoopCarriedState) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
uint index = 0;
h q;
bit selector = measure q;
if (selector) {
  index = 1;
}
bit[2] state;
state[0] = false;
state[1] = false;
h q;
bit choose = measure q;
if (choose) {
  state[index] = measure q;
} else {
  state[index] = true;
}
if (state[0]) { x q; }
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  scf::IfOp indexSelection;
  scf::IfOp stateUpdate;
  moduleOp->walk([&](scf::IfOp conditional) {
    if (conditional.getNumResults() == 1) {
      indexSelection = conditional;
    }
    size_t thenStores = 0;
    size_t elseStores = 0;
    conditional.getThenRegion().walk([&](cbit::StoreOp) { ++thenStores; });
    conditional.getElseRegion().walk([&](cbit::StoreOp) { ++elseStores; });
    if (thenStores == 1 && elseStores == 1) {
      stateUpdate = conditional;
    }
  });
  ASSERT_TRUE(indexSelection);
  ASSERT_TRUE(stateUpdate);
  EXPECT_EQ(stateUpdate.getNumResults(), 0);
  EXPECT_EQ(
      stateUpdate.getThenRegion().front().getTerminator()->getNumOperands(), 0);
  EXPECT_EQ(
      stateUpdate.getElseRegion().front().getTerminator()->getNumOperands(), 0);
  stateUpdate->walk([&](cbit::StoreOp store) {
    llvm::SetVector<Operation*> dependencies;
    ASSERT_TRUE(succeeded(getBackwardSlice(store.getIndex(), &dependencies)));
    EXPECT_TRUE(dependencies.contains(indexSelection.getOperation()));
  });
}

TEST(OpenQASMTargetTest, HandlesTheMaximumUnsignedSingletonRange) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
const uint maximum = 18446744073709551615;
qubit q;
for uint i in [maximum:maximum] { if (i == maximum) { x q; } }
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  scf::ForOp loop;
  moduleOp->walk([&](scf::ForOp current) { loop = current; });
  ASSERT_TRUE(loop);
  APInt lower;
  APInt step;
  ASSERT_TRUE(matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)));
  ASSERT_TRUE(matchPattern(loop.getStep(), m_ConstantInt(&step)));
  EXPECT_EQ(lower.getSExtValue(), 0);
  EXPECT_EQ(step.getSExtValue(), 1);

  PassManager canonicalizer(&context);
  canonicalizer.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));
  size_t remainingLoops = 0;
  size_t xApplications = 0;
  moduleOp->walk([&](Operation* operation) {
    remainingLoops += isa<scf::ForOp>(operation);
    xApplications += isa<qc::XOp>(operation);
  });
  EXPECT_EQ(remainingLoops, 0);
  EXPECT_EQ(xApplications, 1);
}

TEST(OpenQASMTargetTest, ExpandsAnOperandlessBarrierToAllDeclaredQubits) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[3] q;
barrier;
bit[3] result = measure q;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t barriers = 0;
  moduleOp->walk([&](qc::BarrierOp barrier) {
    ++barriers;
    EXPECT_EQ(barrier.getNumQubits(), 3);
  });
  EXPECT_EQ(barriers, 1);
}

TEST(OpenQASMTargetTest, CanonicalizesVariadicCompatibilityGates) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[10] q;
mcx q[0], q[1], q[2], q[3];
mcphase(0.5) q[0], q[1], q[2];
mcx_vchain q[0], q[1], q[2], q[3], q[4], q[8], q[9];
mcx_recursive q[0], q[1], q[2], q[3], q[4], q[9];
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t controls = 0;
  size_t xGates = 0;
  size_t phaseGates = 0;
  moduleOp->walk([&](Operation* operation) {
    controls += isa<qc::CtrlOp>(operation);
    xGates += isa<qc::XOp>(operation);
    phaseGates += isa<qc::POp>(operation);
  });
  EXPECT_EQ(controls, 4);
  EXPECT_EQ(xGates, 3);
  EXPECT_EQ(phaseGates, 1);
}

TEST(OpenQASMTargetTest, BroadcastsRegistersAlongsideScalarQubits) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[3] controls;
qubit target;
cx controls, target;
bit[3] left = measure controls;
bit right = measure target;
)qasm";

  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  size_t controls = 0;
  moduleOp->walk([&](qc::CtrlOp) { ++controls; });
  EXPECT_EQ(controls, 3);
}

TEST(OpenQASMTargetTest, PreservesImportedWhileBehavior) {
  struct Fixture {
    llvm::StringRef name;
    llvm::StringRef source;
    size_t hGates;
    size_t measurements;
    size_t conditionals;
  };
  const auto fixtures = std::to_array<Fixture>({
      {
          .name = "simple-while",
          .source = qasm::simpleWhileReset,
          .hGates = 2,
          .measurements = 3,
          .conditionals = 0,
      },
      {
          .name = "condition-while-and",
          .source = qasm::conditionWhileAnd,
          .hGates = 3,
          .measurements = 6,
          .conditionals = 1,
      },
  });

  for (const auto& fixture : fixtures) {
    SCOPED_TRACE(fixture.name.str());
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(fixture.source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));

    PassManager canonicalizer(&context);
    canonicalizer.addPass(createCanonicalizerPass());
    ASSERT_TRUE(succeeded(canonicalizer.run(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    size_t hGates = 0;
    size_t xGates = 0;
    size_t measurements = 0;
    size_t controls = 0;
    size_t conditionals = 0;
    size_t forLoops = 0;
    size_t whileLoops = 0;
    bool hasQubitSelect = false;
    scf::WhileOp whileLoop;
    moduleOp->walk([&](Operation* operation) {
      hGates += isa<qc::HOp>(operation);
      xGates += isa<qc::XOp>(operation);
      measurements += isa<qc::MeasureOp>(operation);
      controls += isa<qc::CtrlOp>(operation);
      conditionals += isa<scf::IfOp>(operation);
      forLoops += isa<scf::ForOp>(operation);
      if (auto loop = dyn_cast<scf::WhileOp>(operation)) {
        whileLoop = loop;
        ++whileLoops;
      }
      if (auto select = dyn_cast<arith::SelectOp>(operation)) {
        hasQubitSelect |= isa<qc::QubitType>(select.getType());
      }
    });
    EXPECT_EQ(hGates, fixture.hGates);
    EXPECT_EQ(xGates, 0);
    EXPECT_EQ(measurements, fixture.measurements);
    EXPECT_EQ(controls, 0);
    EXPECT_EQ(conditionals, fixture.conditionals);
    EXPECT_EQ(forLoops, 0);
    EXPECT_FALSE(hasQubitSelect);

    ASSERT_EQ(whileLoops, 1);
    size_t conditionMeasurements = 0;
    size_t bodyGates = 0;
    whileLoop.getBefore().walk([&](qc::MeasureOp) { ++conditionMeasurements; });
    whileLoop.getAfter().walk([&](Operation* operation) {
      bodyGates += isa<qc::HOp, qc::XOp>(operation);
    });
    EXPECT_EQ(conditionMeasurements, 0);
    EXPECT_GT(bodyGates, 0)
        << "each imported while-loop body must retain its gate behavior";
  }
}

TEST(OpenQASMTargetTest, StopsEmissionAtEveryOperationBudgetBoundary) {
  constexpr std::array sources{
      R"qasm(OPENQASM 3.1; array[int, 4] a; int n = 1; output uint result; result = sizeof(a[:sizeof(a[:n])]);)qasm",
      R"qasm(OPENQASM 3.1; array[int, 4] a = {0, 1, 2, 3}; int n = 1; a = a[n:] ++ a[:n-1];)qasm",
      R"qasm(OPENQASM 3.1; output int result; int x = 2; result = (x + x) ** 3;)qasm",
      R"qasm(OPENQASM 3.1; output bool result; int x = 2; result = !(x == 1) && (x < 3 || x > 4);)qasm",
      R"qasm(OPENQASM 3.1; bit[4] c = "0000"; int i = 1; c[i] = true; output bool result; result = c[i];)qasm",
      R"qasm(OPENQASM 3.1; output int result; result = 0; for int i in [0:2] { result += i; })qasm",
      R"qasm(OPENQASM 3.1; output int result; result = 0; for int i in [0:2] { if (i == 1) { continue; } result += i; })qasm",
      R"qasm(OPENQASM 3.1; output int result; result = 0; while (result < 2) { result += 1; })qasm",
      R"qasm(OPENQASM 3.1; output int result; result = 0; while (result < 2) { result += 1; if (result == 1) { continue; } break; })qasm",
      R"qasm(OPENQASM 3.1; output int result; int i = 1; switch(i) { case 1, 2 { result = i + 1; } default { result = 0; } })qasm",
      R"qasm(OPENQASM 3.1; output int result; result = 0; for int i in [0:2] { switch(i) { case 0 { result = 1; break; } case 1, 2 { result = 2; break; } case 3 { result = 3; break; } default { result = 4; break; } } })qasm",
      R"qasm(OPENQASM 3.1; qubit[3] q; for int i in [0:2] { x q[i]; })qasm",
      R"qasm(OPENQASM 3.1; qubit[3] q; for int i in [0:2] { x q[i]; if (i == 1) { break; } })qasm",
      R"qasm(OPENQASM 3.1; qubit[3] q; negctrl(2) @ x q[0], q[1], q[2]; bit[3] c = measure q;)qasm",
      R"qasm(OPENQASM 3.1; qubit[8] q; barrier q; reset q;)qasm",
      R"qasm(OPENQASM 3.1; gate custom(a) q { inv @ U(a, 0.2, 0.3) q; } qubit[2] q; ctrl @ pow(2) @ custom(0.1) q[0], q[1];)qasm",
      R"qasm(OPENQASM 3.1; gate repeated(a) q { for int i in [0:2] { rx(a) q; } } qubit q; repeated(0.1) q;)qasm",
      R"qasm(OPENQASM 3.1; qubit[4] q; for int i in [0:3] { x q[-i * 1 + 3]; })qasm",
      R"qasm(OPENQASM 3.1; bit[8] c = "00000001"; int n = 1; c = (~c & c) | (c ^ c); c = (c << uint(n + 1)) >> uint(n); c = rotl(~c, n + 1); c = rotr(c, 2);)qasm",
      R"qasm(OPENQASM 3.1; output uint[8] result; uint[8] n = 1; result = (~n & n) | (n ^ n); result = (result << uint(n + 1)) >> n; result = uint[8](-int(sin(float(n + 1))));)qasm",
      R"qasm(OPENQASM 3.1; bit[6] b = "110101"; bit[3] a = b[5:-2:0]; b[1:3] = a;)qasm",
      R"qasm(OPENQASM 3.1; qubit[4] q; bit[4] b = 0; for int i in [0:3] { x q[i:i]; b[i:i] = measure q[i:i]; })qasm",
  };
  MLIRContext context;
  for (const auto* source : sources) {
    SCOPED_TRACE(source);
    bool succeededOnce = false;
    for (size_t limit = 0; limit <= 256; ++limit) {
      SCOPED_TRACE(limit);
      size_t diagnostics = 0;
      ScopedDiagnosticHandler handler(&context, [&](Diagnostic&) {
        ++diagnostics;
        return success();
      });
      auto moduleOp =
          qc::translateOpenQASMToQC(source, &context, {.maxOperations = limit});
      if (moduleOp) {
        EXPECT_TRUE(succeeded(verify(*moduleOp)));
        EXPECT_EQ(diagnostics, 0);
        size_t operations = 0;
        moduleOp->walk([&](Operation* operation) {
          operations += static_cast<size_t>(!isa<ModuleOp>(operation));
        });
        EXPECT_LE(operations, limit);
        succeededOnce = true;
        break;
      }
      EXPECT_EQ(diagnostics, 1);
    }
    EXPECT_TRUE(succeededOnce);
  }
}

TEST(OpenQASMTargetTest, DynamicStoresDoNotChargeForEveryRegisterBit) {
  std::string source = "OPENQASM 3.1; bit[99999] c; output int i; i = 0;";
  for (size_t i = 0; i < 40; ++i) {
    source += "c[i] = false;";
  }
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  size_t stores = 0;
  moduleOp->walk([&](cbit::StoreOp) { ++stores; });
  EXPECT_EQ(stores, 40);
}

} // namespace
