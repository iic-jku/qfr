/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qco_quantum_argument_promotion.cpp
/// Tests for the `quantum-argument-promotion` pass.

#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "IPOTestFixture.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"

#include <gtest/gtest.h>

namespace {

using QCOQuantumArgumentPromotionTest = ::mqt::test::IPOTestBase;
using namespace mlir;
using namespace mlir::qco;

// A scalar callee can continue the extracted wire at its argument position.
TEST_F(QCOQuantumArgumentPromotionTest, promotesThroughScalarCall) {
  auto module = parseModule(R"mlir(
func.func private @gate(%a: !qco.qubit, %b: !qco.qubit)
    -> (!qco.qubit, !qco.qubit) {
  %h = qco.h %b : !qco.qubit
  return %a, %h : !qco.qubit, !qco.qubit
}
func.func private @callee(%flag: i1 {qco.keep}, %a: !qco.qubit,
                          %t: tensor<2x!qco.qubit>)
    -> (!qco.qubit, tensor<2x!qco.qubit>) {
  %c0 = arith.constant 0 : index
  %rest, %q = qtensor.extract %t[%c0] : tensor<2x!qco.qubit>
  %first, %second = func.call @gate(%a, %q)
      : (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
  %restored = qtensor.insert %second into %rest[%c0] : tensor<2x!qco.qubit>
  return %first, %restored : !qco.qubit, tensor<2x!qco.qubit>
}
func.func @main(%flag: i1, %q: !qco.qubit, %t: tensor<2x!qco.qubit>)
    -> (!qco.qubit, tensor<2x!qco.qubit>) {
  %first, %second = func.call @callee(%flag, %q, %t) {no_inline}
      : (i1, !qco.qubit, tensor<2x!qco.qubit>)
        -> (!qco.qubit, tensor<2x!qco.qubit>)
  return %first, %second : !qco.qubit, tensor<2x!qco.qubit>
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createQuantumArgumentPromotion()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());

  auto callee = module->lookupSymbol<func::FuncOp>("callee");
  EXPECT_TRUE(isa<QubitType>(callee.getArgumentTypes()[2]));
  EXPECT_TRUE(callee.getArgAttr(0, "qco.keep"));
  auto main = module->lookupSymbol<func::FuncOp>("main");
  auto call = *main.getBody().front().getOps<func::CallOp>().begin();
  EXPECT_TRUE(call.getNoInline());
}

TEST_F(QCOQuantumArgumentPromotionTest, RespectsSymbolReferences) {
  auto input = parseModule(R"mlir(
func.func private @gate(%t: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %c0 = arith.constant 0 : index
  %rest, %q = qtensor.extract %t[%c0] : tensor<2x!qco.qubit>
  %h = qco.h %q : !qco.qubit
  %out = qtensor.insert %h into %rest[%c0] : tensor<2x!qco.qubit>
  return %out : tensor<2x!qco.qubit>
}
func.func @main(%t: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %out = func.call @gate(%t)
      : (tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit>
  return %out : tensor<2x!qco.qubit>
}
module @nested {
  func.func @gate() { return }
}
)mlir");
  ASSERT_TRUE(input);
  auto gateRef = FlatSymbolRefAttr::get(&context, "gate");
  auto nestedRef = SymbolRefAttr::get(&context, "nested", {gateRef});
  struct Alias {
    SymbolRefAttr symbol;
    bool onCall;
    bool promotes;
  };
  for (auto [symbol, onCall, promotes] : {
           Alias{gateRef, true, false},
           Alias{gateRef, false, false},
           Alias{nestedRef, true, true},
       }) {
    OwningOpRef<ModuleOp> moduleOp(input->clone());
    auto* owner = moduleOp->getOperation();
    if (onCall) {
      auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
      owner = &main.getBody().front().front();
    }
    // A symbol-use walk reports identical attribute values only once.
    owner->setDiscardableAttr("qco.alias", ArrayAttr::get(&context, {symbol}));
    ASSERT_TRUE(
        succeeded(runStage(*moduleOp, createQuantumArgumentPromotion())));
    ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    auto gate = moduleOp->lookupSymbol<func::FuncOp>("gate");
    EXPECT_EQ(isa<QubitType>(gate.getArgumentTypes().front()), promotes);
  }
}

// Calls at multiple sites would copy each extract and insert pair.
TEST_F(QCOQuantumArgumentPromotionTest, skipsMultipleCallSites) {
  auto module = parseModule(R"mlir(
func.func private @gate(%t: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %c0 = arith.constant 0 : index
  %rest, %q = qtensor.extract %t[%c0] : tensor<2x!qco.qubit>
  %h = qco.h %q : !qco.qubit
  %restored = qtensor.insert %h into %rest[%c0] : tensor<2x!qco.qubit>
  return %restored : tensor<2x!qco.qubit>
}
func.func @main(%t: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %first = func.call @gate(%t) : (tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit>
  %second = func.call @gate(%first) : (tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit>
  return %second : tensor<2x!qco.qubit>
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createQuantumArgumentPromotion()).succeeded());
  auto callee = module->lookupSymbol<func::FuncOp>("gate");
  EXPECT_TRUE(isa<RankedTensorType>(callee.getArgumentTypes()[0]));
}

TEST_F(QCOQuantumArgumentPromotionTest, preservesResultOrderAndUntouchedSlots) {
  auto module = parseModule(R"mlir(
func.func private @slots(%r: tensor<3x!qco.qubit>, %q: !qco.qubit)
    -> (i1, tensor<3x!qco.qubit>, !qco.qubit) {
  %zero = arith.constant 0 : index
  %two = arith.constant 2 : index
  %r0, %first = qtensor.extract %r[%two] : tensor<3x!qco.qubit>
  %r1, %second = qtensor.extract %r0[%zero] : tensor<3x!qco.qubit>
  %h = qco.h %first : !qco.qubit
  %x = qco.x %second : !qco.qubit
  %r2 = qtensor.insert %x into %r1[%zero] : tensor<3x!qco.qubit>
  %out = qtensor.insert %h into %r2[%two] : tensor<3x!qco.qubit>
  %false = arith.constant false
  return %false, %out, %q : i1, tensor<3x!qco.qubit>, !qco.qubit
}
func.func @main(%t: tensor<3x!qco.qubit>, %q: !qco.qubit)
    -> (i1, tensor<3x!qco.qubit>, !qco.qubit) {
  %a, %b, %c = func.call @slots(%t, %q)
      : (tensor<3x!qco.qubit>, !qco.qubit) -> (i1, tensor<3x!qco.qubit>, !qco.qubit)
  return %a, %b, %c : i1, tensor<3x!qco.qubit>, !qco.qubit
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createQuantumArgumentPromotion()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  auto callee = module->lookupSymbol<func::FuncOp>("slots");
  EXPECT_EQ(callee.getNumArguments(), 3U);
  EXPECT_EQ(callee.getNumResults(), 4U);
  EXPECT_TRUE(callee.getResultTypes().front().isInteger(1));
  EXPECT_TRUE(callee.getBody().front().getOps<qtensor::ExtractOp>().empty());

  auto main = module->lookupSymbol<func::FuncOp>("main");
  auto call = *main.getBody().front().getOps<func::CallOp>().begin();
  auto first = call.getOperand(0).getDefiningOp<qtensor::ExtractOp>();
  auto second = call.getOperand(1).getDefiningOp<qtensor::ExtractOp>();
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  EXPECT_EQ(getConstantIntValue(first.getIndex()), 2);
  EXPECT_EQ(getConstantIntValue(second.getIndex()), 0);
}

TEST_F(QCOQuantumArgumentPromotionTest, promotesTwoInteractingRegisters) {
  auto parsed = parseModule(R"mlir(
func.func private @gate(%a: tensor<2x!qco.qubit>, %flag: i1 {qco.keep},
                        %b: tensor<2x!qco.qubit>)
    -> (i1 {qco.keep}, tensor<2x!qco.qubit>, tensor<2x!qco.qubit>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %a0, %qa = qtensor.extract %a[%zero] : tensor<2x!qco.qubit>
  %b0, %qb = qtensor.extract %b[%one] : tensor<2x!qco.qubit>
  %left, %right = qco.swap %qa, %qb : !qco.qubit, !qco.qubit
  %a1 = qtensor.insert %left into %a0[%zero] : tensor<2x!qco.qubit>
  %b1 = qtensor.insert %right into %b0[%one] : tensor<2x!qco.qubit>
  return %flag, %a1, %b1 : i1, tensor<2x!qco.qubit>, tensor<2x!qco.qubit>
}
func.func @main(%a: tensor<2x!qco.qubit>, %flag: i1, %b: tensor<2x!qco.qubit>)
    -> (i1, tensor<2x!qco.qubit>, tensor<2x!qco.qubit>) {
  %r:3 = func.call @gate(%a, %flag, %b)
      : (tensor<2x!qco.qubit>, i1, tensor<2x!qco.qubit>)
        -> (i1, tensor<2x!qco.qubit>, tensor<2x!qco.qubit>)
  return %r#0, %r#1, %r#2 : i1, tensor<2x!qco.qubit>, tensor<2x!qco.qubit>
}
)mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(
      runStage(parsed.get(), createQuantumArgumentPromotion()).succeeded());
  ASSERT_TRUE(verifyLinearity(*parsed).succeeded());

  auto gate = parsed->lookupSymbol<func::FuncOp>("gate");
  EXPECT_TRUE(gate.getArgAttr(1, "qco.keep"));
  EXPECT_TRUE(gate.getResultAttr(0, "qco.keep"));
  EXPECT_TRUE(isa<QubitType>(gate.getArgumentTypes()[0]));
  EXPECT_TRUE(isa<QubitType>(gate.getArgumentTypes()[2]));
  auto main = parsed->lookupSymbol<func::FuncOp>("main");
  auto call = *main.getBody().front().getOps<func::CallOp>().begin();
  auto first = call.getOperand(0).getDefiningOp<qtensor::ExtractOp>();
  auto second = call.getOperand(2).getDefiningOp<qtensor::ExtractOp>();
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  EXPECT_EQ(first.getTensor(), main.getArgument(0));
  EXPECT_EQ(second.getTensor(), main.getArgument(2));
  EXPECT_EQ(getConstantIntValue(first.getIndex()), 0);
  EXPECT_EQ(getConstantIntValue(second.getIndex()), 1);
}

TEST_F(QCOQuantumArgumentPromotionTest, promotesRepeatedAccessAtTwoCallSites) {
  auto module = parseModule(R"mlir(
func.func private @callee(%t: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %c0 = arith.constant 0 : index
  %t1, %q0 = qtensor.extract %t[%c0] : tensor<2x!qco.qubit>
  %q0h = qco.h %q0 : !qco.qubit
  %t2 = qtensor.insert %q0h into %t1[%c0] : tensor<2x!qco.qubit>
  %t3, %q1 = qtensor.extract %t2[%c0] : tensor<2x!qco.qubit>
  %q1x = qco.x %q1 : !qco.qubit
  %t4 = qtensor.insert %q1x into %t3[%c0] : tensor<2x!qco.qubit>
  return %t4 : tensor<2x!qco.qubit>
}
func.func @main(%t: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %r = func.call @callee(%t)
      : (tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit>
  %s = func.call @callee(%r)
      : (tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit>
  return %s : tensor<2x!qco.qubit>
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createQuantumArgumentPromotion()).succeeded());
  auto callee = module->lookupSymbol<func::FuncOp>("callee");
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  ASSERT_TRUE(isa<QubitType>(callee.getArgumentTypes()[0]));
  auto ret = cast<func::ReturnOp>(callee.getBody().front().getTerminator());
  auto x = ret.getOperand(0).getDefiningOp<XOp>();
  ASSERT_TRUE(x);
  auto h = x.getOperand().getDefiningOp<HOp>();
  ASSERT_TRUE(h);
  EXPECT_EQ(h.getOperand(), callee.getArgument(0));
}

} // namespace
