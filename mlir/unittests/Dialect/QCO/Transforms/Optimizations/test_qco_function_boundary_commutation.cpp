/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qco_function_boundary_commutation.cpp
/// Tests for the `quantum-function-boundary-commutation` pass.

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "IPOTestFixture.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"

#include <gtest/gtest.h>

namespace {

using QCOFunctionBoundaryCommutationTest = ::mqt::test::IPOTestBase;
using namespace mlir;
using namespace mlir::qco;

TEST_F(QCOFunctionBoundaryCommutationTest, CancelsAtRepeatedCalls) {
  auto input = parseModule(R"mlir(
    module {
      func.func private @f(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        %z = qco.z %x : !qco.qubit
        %h = qco.h %z : !qco.qubit
        %y = qco.y %h : !qco.qubit
        return %y : !qco.qubit
      }
      func.func @g(%a: !qco.qubit) -> !qco.qubit {
        %z = qco.z %a : !qco.qubit
        %x = qco.x %z : !qco.qubit
        %r = func.call @f(%x) : (!qco.qubit) -> !qco.qubit
        %v = qco.y %r : !qco.qubit
        %u = qco.z %v : !qco.qubit
        %y = qco.x %u : !qco.qubit
        %s = func.call @f(%y) : (!qco.qubit) -> !qco.qubit
        %out = qco.y %s : !qco.qubit
        return %out : !qco.qubit
      }
    })mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  EXPECT_TRUE(succeeded(verifyLinearity(*input)));
  EXPECT_EQ(llvm::range_size(input->getOps<func::FuncOp>()), 2U);
  auto callee = input->lookupSymbol<func::FuncOp>("f");
  ASSERT_TRUE(callee);
  EXPECT_TRUE(llvm::hasSingleElement(callee.getOps<HOp>()));
  input->walk([](XOp) { ADD_FAILURE() << "all X gates should cancel"; });
  input->walk([](YOp) { ADD_FAILURE() << "all Y gates should cancel"; });
  input->walk([](ZOp) { ADD_FAILURE() << "all Z gates should cancel"; });
}

TEST_F(QCOFunctionBoundaryCommutationTest, CancelsExactInverses) {
  auto input = parseModule(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%theta: f64, %a: !q, %b: !q, %c: !q)
        -> (!q, !q, !q) attributes {mqt.unitary} {
      %u, %v = qco.dcx %b, %a : !q, !q
      %s = qco.s %v : !q
      %r = qco.rz(%theta) %s : !q
      %z = qco.tdg %c : !q
      %p, %q = qco.ecr %r, %u : !q, !q
      return %p, %q, %z : !q, !q, !q
    }
    func.func @caller(%theta: f64, %a: !q, %b: !q, %c: !q)
        -> (!q, !q, !q) {
      %neg = arith.negf %theta : f64
      %c0 = qco.t %c : !q
      %a0 = qco.rz(%neg) %a : !q
      %a1 = qco.sdg %a0 : !q
      %a2, %b0 = qco.dcx %a1, %b : !q, !q
      %r:3 = qco.call @gate(%theta, %a2, %b0, %c0)
          : (f64, !q, !q, !q) -> (!q, !q, !q)
      %u, %v = qco.ecr %r#0, %r#1 : !q, !q
      return %u, %v, %r#2 : !q, !q, !q
    }
  )mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(succeeded(verifyLinearity(*input)));
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  ASSERT_TRUE(succeeded(verifyLinearity(*input)));
  auto gate = input->lookupSymbol<func::FuncOp>("gate");
  auto caller = input->lookupSymbol<func::FuncOp>("caller");
  ASSERT_TRUE(gate);
  ASSERT_TRUE(caller);
  EXPECT_EQ(llvm::range_size(gate.getBody().front()), 1);
  auto calls = caller.getOps<CallOp>();
  ASSERT_TRUE(llvm::hasSingleElement(calls));
  EXPECT_EQ((*calls.begin()).getArgOperands(), caller.getArguments());
  EXPECT_TRUE(caller.getOps<DCXOp>().empty());
  EXPECT_TRUE(caller.getOps<ECROp>().empty());
  EXPECT_TRUE(caller.getOps<SdgOp>().empty());
  EXPECT_TRUE(caller.getOps<RZOp>().empty());
  EXPECT_TRUE(caller.getOps<TOp>().empty());
}

TEST_F(QCOFunctionBoundaryCommutationTest, KeepsPairsWithDifferentActions) {
  auto input = parseModule(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%a: !q, %b: !q, %c: !q)
        -> (!q, !q, !q) attributes {mqt.unitary} {
      %pi = arith.constant 3.141592653589793 : f64
      %a0, %b0 = qco.dcx %a, %b : !q, !q
      %c0 = qco.rz(%pi) %c : !q
      return %a0, %b0, %c0 : !q, !q, !q
    }
    func.func @caller(%a: !q, %b: !q, %c: !q) -> (!q, !q, !q) {
      %pi = arith.constant 3.141592653589793 : f64
      %a0, %b0 = qco.dcx %a, %b : !q, !q
      %c0 = qco.rz(%pi) %c : !q
      %r:3 = qco.call @gate(%a0, %b0, %c0)
          : (!q, !q, !q) -> (!q, !q, !q)
      return %r#0, %r#1, %r#2 : !q, !q, !q
    }
  )mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(succeeded(verifyLinearity(*input)));
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  EXPECT_TRUE(succeeded(verifyLinearity(*input)));
  for (auto function : input->getOps<func::FuncOp>()) {
    EXPECT_TRUE(llvm::hasSingleElement(function.getOps<DCXOp>()));
    EXPECT_TRUE(llvm::hasSingleElement(function.getOps<RZOp>()));
  }
}

TEST_F(QCOFunctionBoundaryCommutationTest, KeepsGateInAnotherBlock) {
  context.getOrLoadDialect<cf::ControlFlowDialect>();
  auto input = parseModule(R"mlir(
    module {
      func.func private @f(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        return %x : !qco.qubit
      }
      func.func @g() attributes {mqt.entry_point} {
        %a = qco.static 0 : !qco.qubit
        %x = qco.x %a : !qco.qubit
        cf.br ^invoke
      ^invoke:
        %r = func.call @f(%x) : (!qco.qubit) -> !qco.qubit
        qco.sink %r : !qco.qubit
        return
      }
    })mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(succeeded(verifyLinearity(*input)));
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  unsigned gates = 0;
  input->walk([&](XOp) { ++gates; });
  EXPECT_EQ(gates, 2U);
}

// A mixed calling context can still cancel gates on the arguments it shares.
TEST_F(QCOFunctionBoundaryCommutationTest, CancelsOnlySharedArguments) {
  auto input = parseModule(R"mlir(
    module {
      func.func private @f(%a: !qco.qubit, %b: !qco.qubit)
          -> (!qco.qubit, !qco.qubit) attributes {mqt.unitary} {
        %x = qco.x %a : !qco.qubit
        %y = qco.y %b : !qco.qubit
        return %x, %y : !qco.qubit, !qco.qubit
      }
      func.func @g(%a: !qco.qubit, %b: !qco.qubit)
          -> (!qco.qubit, !qco.qubit) {
        %x = qco.x %a : !qco.qubit
        %y = qco.y %b : !qco.qubit
        %r:2 = func.call @f(%x, %y) : (!qco.qubit, !qco.qubit)
            -> (!qco.qubit, !qco.qubit)
        return %r#0, %r#1 : !qco.qubit, !qco.qubit
      }
      func.func @h(%a: !qco.qubit, %b: !qco.qubit)
          -> (!qco.qubit, !qco.qubit) {
        %x = qco.x %a : !qco.qubit
        %r:2 = qco.call @f(%x, %b) : (!qco.qubit, !qco.qubit)
            -> (!qco.qubit, !qco.qubit)
        return %r#0, %r#1 : !qco.qubit, !qco.qubit
      }
    })mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  EXPECT_TRUE(succeeded(verifyLinearity(*input)));
  EXPECT_EQ(llvm::range_size(input->getOps<func::FuncOp>()), 3U);
  input->walk([](XOp) { ADD_FAILURE() << "all X gates should cancel"; });
  auto callee = input->lookupSymbol<func::FuncOp>("f");
  auto caller = input->lookupSymbol<func::FuncOp>("g");
  ASSERT_TRUE(callee);
  ASSERT_TRUE(caller);
  EXPECT_TRUE(llvm::hasSingleElement(callee.getOps<YOp>()));
  EXPECT_TRUE(llvm::hasSingleElement(caller.getOps<YOp>()));
}

TEST_F(QCOFunctionBoundaryCommutationTest, CancelsInsideInverseRegion) {
  auto input = parseModule(R"mlir(module {
    func.func private @gate(%a: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %x = qco.x %a : !qco.qubit
      %s = qco.s %x : !qco.qubit
      return %s : !qco.qubit
    }
    func.func @g(%a: !qco.qubit) -> !qco.qubit {
      %result = qco.inv (%q = %a) {
        %x = qco.x %q : !qco.qubit
        %out = qco.call @gate(%x) : (!qco.qubit) -> !qco.qubit
        qco.yield %out : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      return %result : !qco.qubit
    }
  })mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  EXPECT_TRUE(succeeded(verifyLinearity(*input)));
  input->walk([](XOp) { ADD_FAILURE() << "both X gates should cancel"; });
  auto caller = input->lookupSymbol<func::FuncOp>("g");
  auto inverse = *caller.getOps<InvOp>().begin();
  EXPECT_TRUE(llvm::hasSingleElement(inverse.getBody()->getOps<CallOp>()));
}

TEST_F(QCOFunctionBoundaryCommutationTest, RespectsSymbolScope) {
  auto input = parseModule(R"mlir(
    module {
      func.func private @f(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        return %x : !qco.qubit
      }
      module @nested {
        func.func private @f(%a: !qco.qubit) -> !qco.qubit {
          %y = qco.y %a : !qco.qubit
          return %y : !qco.qubit
        }
        func.func @g(%a: !qco.qubit) -> !qco.qubit {
          %x = qco.x %a : !qco.qubit
          %r = func.call @f(%x) : (!qco.qubit) -> !qco.qubit
          return %r : !qco.qubit
        }
      }
    })mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  EXPECT_EQ(llvm::range_size(input->getOps<func::FuncOp>()), 1U);
  auto nested = *input->getOps<ModuleOp>().begin();
  auto caller = nested.lookupSymbol<func::FuncOp>("g");
  ASSERT_TRUE(caller);
  auto calls = caller.getOps<func::CallOp>();
  ASSERT_TRUE(llvm::hasSingleElement(calls));
  auto call = *calls.begin();
  EXPECT_EQ(call.getCallee(), "f");
  EXPECT_TRUE(call.getArgOperands().front().getDefiningOp<XOp>());
}

TEST_F(QCOFunctionBoundaryCommutationTest, KeepsGatesInPublicFunctions) {
  auto input = parseModule(R"mlir(
    module {
      func.func @f(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        return %x : !qco.qubit
      }
      func.func @g(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        %r = func.call @f(%x) : (!qco.qubit) -> !qco.qubit
        return %r : !qco.qubit
      }
    })mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(succeeded(verifyLinearity(*input)));
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  EXPECT_TRUE(succeeded(verifyLinearity(*input)));
  EXPECT_EQ(llvm::range_size(input->getOps<func::FuncOp>()), 2U);
  unsigned gates = 0;
  input->walk([&](XOp) { ++gates; });
  EXPECT_EQ(gates, 2U);
}

TEST_F(QCOFunctionBoundaryCommutationTest, LeavesIndirectlyUsedFunction) {
  auto input = parseModule(R"mlir(
    module {
      func.func private @f(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        return %x : !qco.qubit
      }
      func.func private @h(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        return %x : !qco.qubit
      }
      func.func @g(%a: !qco.qubit) -> !qco.qubit {
        %x = qco.x %a : !qco.qubit
        %r = func.call @f(%x) : (!qco.qubit) -> !qco.qubit
        %y = qco.x %r : !qco.qubit
        %s = func.call @h(%y) {alias = [@h]} : (!qco.qubit) -> !qco.qubit
        return %s : !qco.qubit
      }
      func.func @escape() -> ((!qco.qubit) -> !qco.qubit) {
        %f = func.constant @f : (!qco.qubit) -> !qco.qubit
        return %f : (!qco.qubit) -> !qco.qubit
      }
    })mlir");
  ASSERT_TRUE(input);
  ASSERT_TRUE(
      succeeded(runStage(*input, createQuantumFunctionBoundaryCommutation())));
  unsigned gates = 0;
  input->walk([&](XOp) { ++gates; });
  EXPECT_EQ(gates, 4U);
}

// ==========================================================================

} // namespace
