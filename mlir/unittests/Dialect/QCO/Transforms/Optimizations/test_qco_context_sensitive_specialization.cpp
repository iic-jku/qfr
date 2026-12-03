/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "IPOTestFixture.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include <gtest/gtest.h>
#include <utility>

namespace {

using QCOContextSensitiveSpecializationTest = ::mqt::test::IPOTestBase;

TEST_F(QCOContextSensitiveSpecializationTest, SharesCopiesForMixedContexts) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @helper(%a : !qco.qubit, %b : !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1 = qco.z %a : !qco.qubit
      %b1 = qco.x %b : !qco.qubit
      return %a1, %b1 : !qco.qubit, !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.alloc : !qco.qubit
      %q2 = qco.alloc : !qco.qubit
      %q3 = qco.alloc : !qco.qubit
      %q4 = qco.alloc : !qco.qubit
      %q5 = qco.alloc : !qco.qubit
      %q6 = qco.alloc : !qco.qubit
      %q7 = qco.alloc : !qco.qubit
      %p2 = qco.h %q2 : !qco.qubit
      %p3 = qco.h %q3 : !qco.qubit
      %p7 = qco.h %q7 : !qco.qubit
      %a:2 = func.call @helper(%q0, %q1) :
          (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
      %b:2 = func.call @helper(%p2, %p3) :
          (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
      %c:2 = func.call @helper(%q4, %q5) :
          (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
      %d:2 = func.call @helper(%q6, %p7) :
          (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
      qco.sink %a#0 : !qco.qubit
      qco.sink %a#1 : !qco.qubit
      qco.sink %b#0 : !qco.qubit
      qco.sink %b#1 : !qco.qubit
      qco.sink %c#0 : !qco.qubit
      qco.sink %c#1 : !qco.qubit
      qco.sink %d#0 : !qco.qubit
      qco.sink %d#1 : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(parsed.get())));
  SmallVector<func::FuncOp> callees;
  parsed->walk([&](func::CallOp call) {
    callees.push_back(parsed->lookupSymbol<func::FuncOp>(call.getCalleeAttr()));
  });
  ASSERT_EQ(callees.size(), 4);
  EXPECT_EQ(callees[0], callees[2]);
  EXPECT_NE(callees[0], callees[1]);
  EXPECT_EQ(callees[3].getName(), "helper");

  const auto countGates = [](func::FuncOp function) {
    unsigned x = 0;
    unsigned z = 0;
    function.walk([&](qco::XOp) { ++x; });
    function.walk([&](qco::ZOp) { ++z; });
    return std::pair{x, z};
  };
  EXPECT_EQ(countGates(callees[0]), (std::pair{1U, 0U}));
  EXPECT_EQ(countGates(callees[1]), (std::pair{0U, 1U}));
  EXPECT_EQ(countGates(callees[3]), (std::pair{1U, 1U}));
}

TEST_F(QCOContextSensitiveSpecializationTest, PreservesRZPhaseOnZero) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @helper(%q : !qco.qubit, %phase : f64)
        -> !qco.qubit {
      %r = qco.rz(%phase) %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %phase = arith.constant 1.0 : f64
      %r = func.call @helper(%q, %phase) : (!qco.qubit, f64) -> !qco.qubit
      qco.sink %r : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  parsed->walk(
      [&](func::CallOp call) { EXPECT_EQ(call.getCallee(), "helper"); });
}

TEST_F(QCOContextSensitiveSpecializationTest, PreservesEagerControlBody) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @helper(%control : !qco.qubit, %target : !qco.qubit,
                              %divisor : i64) -> (!qco.qubit, !qco.qubit) {
      %c, %t = qco.ctrl(%control) targets(%arg = %target) {
        %one = arith.constant 1 : i64
        %n = arith.divsi %one, %divisor : i64
        %angle = arith.sitofp %n : i64 to f64
        %r = qco.rz(%angle) %arg : !qco.qubit
        qco.yield %r : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      return %c, %t : !qco.qubit, !qco.qubit
    }
    func.func @main(%divisor: i64) {
      %control = qco.alloc : !qco.qubit
      %target = qco.alloc : !qco.qubit
      %c, %t = func.call @helper(%control, %target, %divisor) :
          (!qco.qubit, !qco.qubit, i64) -> (!qco.qubit, !qco.qubit)
      qco.sink %c : !qco.qubit
      qco.sink %t : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  parsed->walk(
      [&](func::CallOp call) { EXPECT_EQ(call.getCallee(), "helper"); });
}

TEST_F(QCOContextSensitiveSpecializationTest, DoesNotTreatTargetAsControl) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @helper(%control : !qco.qubit, %target : !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %c, %t = qco.ctrl(%control) targets(%arg = %target) {
        %x = qco.x %arg : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      return %c, %t : !qco.qubit, !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %fresh = qco.alloc : !qco.qubit
      %control = qco.x %fresh : !qco.qubit
      %target = qco.alloc : !qco.qubit
      %c, %t = func.call @helper(%control, %target) :
          (!qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit)
      qco.sink %c : !qco.qubit
      qco.sink %t : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  parsed->walk(
      [&](func::CallOp call) { EXPECT_EQ(call.getCallee(), "helper"); });
}

TEST_F(QCOContextSensitiveSpecializationTest, SpecializesForwardUnitaryCall) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @gate(%q : !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %h = qco.h %q : !qco.qubit
      %z = qco.z %h : !qco.qubit
      return %z : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %plus = qco.h %a : !qco.qubit
      %f = qco.call @gate(%plus) : (!qco.qubit) -> !qco.qubit
      %i = qco.inv (%arg = %b) {
        %r = qco.call @gate(%arg) : (!qco.qubit) -> !qco.qubit
        qco.yield %r : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      qco.sink %f : !qco.qubit
      qco.sink %i : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*parsed)));
  auto entry = mlir::mqt::getEntryPoint(*parsed);
  auto directCall = *entry.getOps<qco::CallOp>().begin();
  auto specialized = parsed->lookupSymbol<func::FuncOp>(directCall.getCallee());
  ASSERT_TRUE(specialized);
  EXPECT_TRUE(mlir::mqt::isUnitaryFunction(specialized));
  EXPECT_TRUE(specialized.getOps<qco::ZOp>().empty());
  auto inverse = *entry.getOps<qco::InvOp>().begin();
  auto inverseCall = *inverse.getRegion().front().getOps<qco::CallOp>().begin();
  EXPECT_EQ(inverseCall.getCallee(), "gate");
}

} // namespace
