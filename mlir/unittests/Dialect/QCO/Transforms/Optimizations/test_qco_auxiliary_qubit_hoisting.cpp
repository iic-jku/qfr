/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qco_auxiliary_qubit_hoisting.cpp
/// Tests for the `quantum-auxiliary-qubit-hoisting` pass.

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "IPOTestFixture.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"

#include <gtest/gtest.h>
#include <string>

using QCOAuxiliaryQubitHoistingTest = ::mqt::test::IPOTestBase;
using namespace mlir;
using namespace mlir::qco;

static unsigned countScratchAllocations(ModuleOp input, StringRef name) {
  unsigned count = 0;
  input.lookupSymbol<func::FuncOp>(name).walk([&](AllocOp) { ++count; });
  return count;
}

namespace {

// The scratch wire is second at the nested call and follows a classical result.
TEST_F(QCOAuxiliaryQubitHoistingTest, followsScratchThroughQuantumOperations) {
  auto module = parseModule(R"mlir(
func.func private @measure(%q: !qco.qubit, %scratch: !qco.qubit)
    -> (i1, !qco.qubit, !qco.qubit) {
  %m, %bit = qco.measure %scratch : !qco.qubit
  return %bit, %q, %m : i1, !qco.qubit, !qco.qubit
}
func.func private @helper(%q: !qco.qubit) -> (i1, !qco.qubit) {
  %scratch = qco.alloc : !qco.qubit
  %h = qco.h %scratch : !qco.qubit
  %bit, %out, %m = func.call @measure(%q, %h)
      : (!qco.qubit, !qco.qubit) -> (i1, !qco.qubit, !qco.qubit)
  qco.sink %m : !qco.qubit
  return %bit, %out : i1, !qco.qubit
}
func.func @main() -> i1 attributes {mqt.entry_point} {
  %q = qco.alloc : !qco.qubit
  %bit, %out = func.call @helper(%q) : (!qco.qubit) -> (i1, !qco.qubit)
  qco.sink %out : !qco.qubit
  return %bit : i1
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "helper"), 0U);
  EXPECT_EQ(countScratchAllocations(module.get(), "main"), 2U);

  auto helper = module->lookupSymbol<func::FuncOp>("helper");
  auto nested = *helper.getBody().front().getOps<func::CallOp>().begin();
  auto ret = cast<func::ReturnOp>(helper.getBody().front().getTerminator());
  EXPECT_TRUE(llvm::equal(ret.getOperands(), nested.getResults()));
  auto main = module->lookupSymbol<func::FuncOp>("main");
  auto call = *main.getBody().front().getOps<func::CallOp>().begin();
  EXPECT_TRUE(isa<SinkOp>(*call.getResults().back().user_begin()));
}

/// A recursive function keeps its auxiliary qubit, because hoisting it would
/// have to thread the qubit through every level of the recursion.
TEST_F(QCOAuxiliaryQubitHoistingTest, noHoistingOutOfRecursiveFunction) {
  auto module = parseModule(R"mlir(
func.func private @recursive(%q: !qco.qubit) -> !qco.qubit {
  %aux = qco.alloc : !qco.qubit
  %h = qco.h %aux : !qco.qubit
  qco.sink %h : !qco.qubit
  %r = func.call @recursive(%q) : (!qco.qubit) -> !qco.qubit
  return %r : !qco.qubit
}
func.func @main(%q: !qco.qubit) -> !qco.qubit {
  %r = func.call @recursive(%q) : (!qco.qubit) -> !qco.qubit
  return %r : !qco.qubit
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "recursive"), 1U);
}

/// An auxiliary qubit passed through a recursive callee is still hoisted.
///
/// Every callee returns its quantum arguments in argument order, so the call
/// hands the qubit back however deep the recursion goes.
TEST_F(QCOAuxiliaryQubitHoistingTest,
       hoistAuxiliaryQubitThroughRecursiveCallee) {
  auto module = parseModule(R"mlir(
func.func private @recursive(%q: !qco.qubit) -> !qco.qubit {
  %r = func.call @recursive(%q) : (!qco.qubit) -> !qco.qubit
  return %r : !qco.qubit
}
func.func private @outer(%q: !qco.qubit) -> !qco.qubit {
  %aux = qco.alloc : !qco.qubit
  %r = func.call @recursive(%aux) : (!qco.qubit) -> !qco.qubit
  qco.sink %r : !qco.qubit
  return %q : !qco.qubit
}
func.func @main(%q: !qco.qubit) -> !qco.qubit {
  %r = func.call @outer(%q) : (!qco.qubit) -> !qco.qubit
  return %r : !qco.qubit
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "outer"), 0U);
  EXPECT_EQ(countScratchAllocations(module.get(), "main"), 1U);
}

/// An allocation nested inside a region is not hoisted, because it is not
/// executed on every path through the function.
TEST_F(QCOAuxiliaryQubitHoistingTest, noHoistingForAllocInsideRegion) {
  // The builder only allocates in function entry blocks.
  auto module = parseModule(R"mlir(
func.func private @f(%q: !qco.qubit, %c: i1) -> !qco.qubit {
  %r = qco.if %c args(%a = %q) -> (!qco.qubit) {
    %aux = qco.alloc : !qco.qubit
    %auxOut, %aOut = qco.ctrl(%aux) targets(%t = %a) {
      %x = qco.x %t : !qco.qubit
      qco.yield %x : !qco.qubit
    } : ({!qco.qubit}, {!qco.qubit})
    qco.sink %auxOut : !qco.qubit
    qco.yield %aOut : !qco.qubit
  } else args(%a = %q) {
    qco.yield %a : !qco.qubit
  }
  return %r : !qco.qubit
}
func.func @main(%q: !qco.qubit, %c: i1) -> !qco.qubit {
  %r = func.call @f(%q, %c) : (!qco.qubit, i1) -> !qco.qubit
  return %r : !qco.qubit
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "f"), 1U);
}

/// A call site inside a loop body receives the hoisted qubit in that body, so
/// the new allocation is released in the block that allocates it.
TEST_F(QCOAuxiliaryQubitHoistingTest, hoistAuxiliaryQubitIntoLoopBody) {
  context.loadDialect<scf::SCFDialect>();
  auto module = parseModule(R"mlir(
func.func private @f(%q: !qco.qubit) -> !qco.qubit {
  %aux = qco.alloc : !qco.qubit
  %auxOut, %qOut = qco.ctrl(%aux) targets(%t = %q) {
    %x = qco.x %t : !qco.qubit
    qco.yield %x : !qco.qubit
  } : ({!qco.qubit}, {!qco.qubit})
  qco.sink %auxOut : !qco.qubit
  return %qOut : !qco.qubit
}
func.func @main(%q: !qco.qubit, %n: index) -> !qco.qubit {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %q) -> (!qco.qubit) {
    %b = func.call @f(%a) : (!qco.qubit) -> !qco.qubit
    scf.yield %b : !qco.qubit
  }
  return %r : !qco.qubit
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());

  auto f = module->lookupSymbol<func::FuncOp>("f");
  ASSERT_TRUE(f);
  EXPECT_EQ(f.getNumArguments(), 2U);
  EXPECT_EQ(f.getNumResults(), 2U);
  EXPECT_EQ(countScratchAllocations(module.get(), "f"), 0U);

  func::CallOp call;
  module->walk([&](func::CallOp op) { call = op; });
  ASSERT_TRUE(call);
  auto alloc = call.getOperands().back().getDefiningOp<AllocOp>();
  ASSERT_TRUE(alloc);
  EXPECT_EQ(alloc->getBlock(), call->getBlock());
  ASSERT_TRUE(call.getResults().back().hasOneUse());
  auto* release = *call.getResults().back().getUsers().begin();
  EXPECT_TRUE(isa<SinkOp>(release));
  EXPECT_EQ(release->getBlock(), call->getBlock());
}

// Processing callees first moves the allocation through the entire chain.
TEST_F(QCOAuxiliaryQubitHoistingTest, hoistsThroughCallChain) {
  auto module = parseModule(R"mlir(
func.func @main() { func.call @mid() : () -> () return }
func.func private @mid() { func.call @leaf() : () -> () return }
func.func private @leaf() {
  %q = qco.alloc : !qco.qubit
  %h = qco.h %q : !qco.qubit
  qco.sink %h : !qco.qubit
  return
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "leaf"), 0U);
  EXPECT_EQ(countScratchAllocations(module.get(), "mid"), 0U);
  EXPECT_EQ(countScratchAllocations(module.get(), "main"), 1U);
}

TEST_F(QCOAuxiliaryQubitHoistingTest, keepsSequentialScratchInHelper) {
  auto module = parseModule(R"mlir(
func.func private @leaf() -> i1 {
  %q = qco.alloc : !qco.qubit
  %x = qco.x %q : !qco.qubit
  %out, %first = qco.measure %x : !qco.qubit
  qco.sink %out : !qco.qubit
  return %first : i1
}
func.func private @helper() -> (i1, i1) {
  %first = func.call @leaf() : () -> i1
  %fresh = qco.alloc : !qco.qubit
  %out, %bit = qco.measure %fresh : !qco.qubit
  qco.sink %out : !qco.qubit
  return %first, %bit : i1, i1
}
func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
  %first, %bit = func.call @helper() : () -> (i1, i1)
  return %first, %bit : i1, i1
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "leaf"), 0U);
  EXPECT_EQ(countScratchAllocations(module.get(), "helper"), 2U);
  EXPECT_EQ(countScratchAllocations(module.get(), "main"), 0U);
}

TEST_F(QCOAuxiliaryQubitHoistingTest, hoistsOverlappingScratch) {
  auto module = parseModule(R"mlir(
func.func private @helper() {
  %a = qco.alloc : !qco.qubit
  %b = qco.alloc : !qco.qubit
  %size = arith.constant 2 : index
  %register = qtensor.alloc(%size) : tensor<2x!qco.qubit>
  qco.sink %a : !qco.qubit
  qtensor.dealloc %register : tensor<2x!qco.qubit>
  qco.sink %b : !qco.qubit
  return
}
func.func @main() attributes {mqt.entry_point} {
  func.call @helper() : () -> ()
  return
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "helper"), 0U);
  EXPECT_EQ(countScratchAllocations(module.get(), "main"), 2U);
}

TEST_F(QCOAuxiliaryQubitHoistingTest, avoidsInterferenceWithNestedScratch) {
  context.loadDialect<scf::SCFDialect>();
  auto module = parseModule(R"mlir(
func.func private @helper(%condition: i1) {
  %q = qco.alloc : !qco.qubit
  qco.sink %q : !qco.qubit
  scf.if %condition {
    %other = qco.alloc : !qco.qubit
    qco.sink %other : !qco.qubit
  }
  return
}
func.func @main(%condition: i1) attributes {mqt.entry_point} {
  func.call @helper(%condition) : (i1) -> ()
  return
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "helper"), 2U);
  EXPECT_EQ(countScratchAllocations(module.get(), "main"), 0U);
}

TEST_F(QCOAuxiliaryQubitHoistingTest, avoidsInterferenceWithTensorScratch) {
  auto module = parseModule(R"mlir(
func.func private @helper() {
  %q = qco.alloc : !qco.qubit
  qco.sink %q : !qco.qubit
  %size = arith.constant 2 : index
  %register = qtensor.alloc(%size) : tensor<2x!qco.qubit>
  qtensor.dealloc %register : tensor<2x!qco.qubit>
  return
}
func.func @main() attributes {mqt.entry_point} {
  func.call @helper() : () -> ()
  return
}
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "helper"), 1U);
  EXPECT_EQ(countScratchAllocations(module.get(), "main"), 0U);
}

TEST_F(QCOAuxiliaryQubitHoistingTest, skipsFunctionWithoutReturn) {
  context.loadDialect<ub::UBDialect>();
  auto module = parseModule(R"mlir(
func.func private @helper() {
  %q = qco.alloc : !qco.qubit
  qco.sink %q : !qco.qubit
  ub.unreachable
}
func.func @main() { func.call @helper() : () -> () return }
)mlir");
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  EXPECT_EQ(countScratchAllocations(module.get(), "helper"), 1U);
}

TEST_F(QCOAuxiliaryQubitHoistingTest, boundsGrowthAcrossRepeatedCalls) {
  constexpr unsigned depth = 6;
  std::string source = R"mlir(
func.func private @f0() {
  %q = qco.alloc : !qco.qubit
  %h = qco.h %q : !qco.qubit
  qco.sink %h : !qco.qubit
  return
}
)mlir";
  for (unsigned index = 1; index <= depth; ++index) {
    if (index == depth) {
      source.append("func.func @main");
    } else {
      source.append("func.func private @f").append(std::to_string(index));
    }
    auto callee = std::to_string(index - 1);
    source.append("() { func.call @f")
        .append(callee)
        .append("() : () -> () func.call @f")
        .append(callee)
        .append("() : () -> () return }");
  }
  auto module = parseModule(source.c_str());
  ASSERT_TRUE(module);
  ASSERT_TRUE(
      runStage(module.get(), createAuxiliaryQubitHoisting()).succeeded());
  ASSERT_TRUE(verifyLinearity(*module).succeeded());
  unsigned addedOperands = 0;
  module->walk([&](func::CallOp op) { addedOperands += op.getNumOperands(); });
  EXPECT_GT(addedOperands, 0U);
  EXPECT_LE(addedOperands, 2 * depth + 1);
}

} // namespace
