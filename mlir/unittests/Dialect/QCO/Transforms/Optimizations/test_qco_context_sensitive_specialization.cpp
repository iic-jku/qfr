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
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "IPOTestFixture.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"

#include <complex>
#include <gtest/gtest.h>

namespace {

using QCOContextSensitiveSpecializationTest = ::mqt::test::IPOTestBase;

TEST_F(QCOContextSensitiveSpecializationTest, SharesCopiesForMixedContexts) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @helper(%a : !qco.qubit, %b : !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %zero = qco.reset %a : !qco.qubit
      %a1 = qco.z %zero : !qco.qubit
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

  EXPECT_TRUE(callees[0].getOps<qco::ResetOp>().empty());
  EXPECT_TRUE(callees[0].getOps<qco::ZOp>().empty());
  EXPECT_FALSE(callees[0].getOps<qco::XOp>().empty());
  EXPECT_TRUE(callees[1].getOps<qco::XOp>().empty());
  EXPECT_FALSE(callees[1].getOps<qco::ZOp>().empty());
}

TEST_F(QCOContextSensitiveSpecializationTest,
       FollowsCliffordStatesAndKeepsPhase) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @helper(%zero: !qco.qubit, %one: !qco.qubit,
                              %plus: !qco.qubit, %minus: !qco.qubit,
                              %plusI: !qco.qubit, %minusI: !qco.qubit)
        -> (!qco.qubit, !qco.qubit, !qco.qubit,
            !qco.qubit, !qco.qubit, !qco.qubit) {
      %left, %right = qco.swap %zero, %one : !qco.qubit, !qco.qubit
      %idle = qco.barrier %right : !qco.qubit
      %a = qco.z %idle : !qco.qubit
      %b0 = qco.y %left : !qco.qubit
      %b = qco.z %b0 : !qco.qubit
      %c = qco.x %plus : !qco.qubit
      %d0 = qco.x %minus : !qco.qubit
      %d1 = qco.z %d0 : !qco.qubit
      %d = qco.x %d1 : !qco.qubit
      %e = qco.y %plusI : !qco.qubit
      %f0 = qco.y %minusI : !qco.qubit
      %f1 = qco.sxdg %f0 : !qco.qubit
      %f = qco.z %f1 : !qco.qubit
      return %b, %a, %c, %d, %e, %f :
          !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.alloc : !qco.qubit
      %q2 = qco.alloc : !qco.qubit
      %q3 = qco.alloc : !qco.qubit
      %q4 = qco.alloc : !qco.qubit
      %q5 = qco.alloc : !qco.qubit
      %one = qco.x %q1 : !qco.qubit
      %plus = qco.h %q2 : !qco.qubit
      %q3x = qco.x %q3 : !qco.qubit
      %minus = qco.h %q3x : !qco.qubit
      %q4h = qco.h %q4 : !qco.qubit
      %plusI = qco.s %q4h : !qco.qubit
      %q5h = qco.h %q5 : !qco.qubit
      %minusI = qco.sdg %q5h : !qco.qubit
      %r:6 = func.call @helper(%q0, %one, %plus, %minus, %plusI, %minusI) :
          (!qco.qubit, !qco.qubit, !qco.qubit,
           !qco.qubit, !qco.qubit, !qco.qubit) ->
          (!qco.qubit, !qco.qubit, !qco.qubit,
           !qco.qubit, !qco.qubit, !qco.qubit)
      qco.sink %r#0 : !qco.qubit
      qco.sink %r#1 : !qco.qubit
      qco.sink %r#2 : !qco.qubit
      qco.sink %r#3 : !qco.qubit
      qco.sink %r#4 : !qco.qubit
      qco.sink %r#5 : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  auto entry = mlir::mqt::getEntryPoint(*parsed);
  auto package = llvm::cantFail(dd::Package::create(6));
  auto expected = qco::simulateStatevector(entry, *package);
  ASSERT_TRUE(succeeded(expected));
  const auto expectedVector = llvm::cantFail(dd::getVector(*expected));

  ASSERT_TRUE(succeeded(
      runStage(*parsed, qco::createContextSensitiveSpecialization())));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*parsed)));
  auto call = *entry.getOps<func::CallOp>().begin();
  auto callee = parsed->lookupSymbol<func::FuncOp>(call.getCalleeAttr());
  ASSERT_TRUE(callee);
  EXPECT_EQ(llvm::range_size(callee.getOps<qco::XOp>()), 1U);
  EXPECT_EQ(llvm::range_size(callee.getOps<qco::YOp>()), 2U);
  EXPECT_EQ(llvm::range_size(callee.getOps<qco::ZOp>()), 1U);

  auto actual = qco::simulateStatevector(entry, *package);
  ASSERT_TRUE(succeeded(actual));
  const auto actualVector = llvm::cantFail(dd::getVector(*actual));
  ASSERT_EQ(actualVector.size(), expectedVector.size());
  for (const auto& [before, after] :
       llvm::zip_equal(expectedVector, actualVector)) {
    EXPECT_NEAR(std::abs(before - after), 0.0, 1e-12);
  }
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
      %zero = qco.reset %c : !qco.qubit
      %one = qco.x %zero : !qco.qubit
      %c1, %t1 = func.call @helper(%one, %t, %divisor) :
          (!qco.qubit, !qco.qubit, i64) -> (!qco.qubit, !qco.qubit)
      qco.sink %c1 : !qco.qubit
      qco.sink %t1 : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  auto main = parsed->lookupSymbol<func::FuncOp>("main");
  auto call = main.getOps<func::CallOp>().begin();
  EXPECT_EQ((*call).getCallee(), "helper");
  auto enabled = parsed->lookupSymbol<func::FuncOp>((*(++call)).getCallee());
  ASSERT_TRUE(enabled);
  EXPECT_TRUE(enabled.getOps<qco::CtrlOp>().empty());
  EXPECT_FALSE(enabled.getOps<arith::DivSIOp>().empty());
  EXPECT_FALSE(enabled.getOps<qco::RZOp>().empty());
}

TEST_F(QCOContextSensitiveSpecializationTest, RemovesOnlyKnownOneControls) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @helper(%a : !qco.qubit, %b : !qco.qubit, %target : !qco.qubit)
        -> (!qco.qubit, !qco.qubit, !qco.qubit) {
      %c:2, %t = qco.ctrl(%a, %b) targets(%arg = %target) {
        %x = qco.x %arg : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit, !qco.qubit}, {!qco.qubit})
      return %c#0, %c#1, %t : !qco.qubit, !qco.qubit, !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %fresh = qco.alloc : !qco.qubit
      %control = qco.h %fresh : !qco.qubit
      %zero = qco.alloc : !qco.qubit
      %one = qco.x %zero : !qco.qubit
      %target = qco.alloc : !qco.qubit
      %a, %b, %t = func.call @helper(%one, %control, %target) :
          (!qco.qubit, !qco.qubit, !qco.qubit) -> (!qco.qubit, !qco.qubit, !qco.qubit)
      qco.sink %a : !qco.qubit
      qco.sink %b : !qco.qubit
      qco.sink %t : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  auto call = *mlir::mqt::getEntryPoint(*parsed).getOps<func::CallOp>().begin();
  auto helper = parsed->lookupSymbol<func::FuncOp>(call.getCallee());
  ASSERT_TRUE(helper);
  auto controls = helper.getOps<qco::CtrlOp>();
  ASSERT_FALSE(controls.empty());
  auto ctrl = *controls.begin();
  ASSERT_EQ(ctrl.getNumControls(), 1U);
  EXPECT_EQ(ctrl.getControlsIn().front(), helper.getArgument(1));
  EXPECT_EQ(ctrl.getTargetsIn().front(), helper.getArgument(2));
}

TEST_F(QCOContextSensitiveSpecializationTest, SpecializesForwardUnitaryCall) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @gate(%q : !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %z = qco.z %q : !qco.qubit
      %h = qco.h %z : !qco.qubit
      return %h : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %f = qco.call @gate(%a) : (!qco.qubit) -> !qco.qubit
      %i = qco.inv (%arg = %b) {
        %r = qco.call @gate(%arg) : (!qco.qubit) -> !qco.qubit
        qco.yield %r : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      %one = arith.constant 1.0 : f64
      %two = arith.constant 2.0 : f64
      %target = qco.alloc : !qco.qubit
      %c, %t = qco.ctrl(%f) targets(%arg = %target) {
        %p = qco.pow(%one) (%v = %arg) {
          %r = qco.call @gate(%v) : (!qco.qubit) -> !qco.qubit
          qco.yield %r : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.yield %p : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %fresh = qco.alloc : !qco.qubit
      %p = qco.pow(%two) (%v = %fresh) {
        %r = qco.call @gate(%v) : (!qco.qubit) -> !qco.qubit
        qco.yield %r : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      qco.sink %c : !qco.qubit
      qco.sink %t : !qco.qubit
      qco.sink %p : !qco.qubit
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
  entry.walk([&](qco::PowOp power) {
    auto call = *power.getBody()->getOps<qco::CallOp>().begin();
    EXPECT_EQ(call.getCallee(),
              power.getExponentValue() == 1. ? specialized.getName() : "gate");
  });
}

TEST_F(QCOContextSensitiveSpecializationTest, FollowsReinsertedTensorSlots) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @gate(%q : !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %r = qco.z %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %tensor = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %hole, %q0 = qtensor.extract %tensor[%c0] : tensor<2x!qco.qubit>
      %one = qco.x %q0 : !qco.qubit
      %updated = qtensor.insert %one into %hole[%c0] : tensor<2x!qco.qubit>
      %rest, %q1 = qtensor.extract %updated[%c1] : tensor<2x!qco.qubit>
      %empty, %q2 = qtensor.extract %rest[%c0] : tensor<2x!qco.qubit>
      %left = qco.call @gate(%q1) : (!qco.qubit) -> !qco.qubit
      %right = qco.call @gate(%q2) : (!qco.qubit) -> !qco.qubit
      %inserted = qtensor.insert %left into %empty[%c1] : tensor<2x!qco.qubit>
      %full = qtensor.insert %right into %inserted[%c0] : tensor<2x!qco.qubit>
      qtensor.dealloc %full : tensor<2x!qco.qubit>
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*parsed)));
  auto calls = mlir::mqt::getEntryPoint(*parsed).getOps<qco::CallOp>();
  auto call = calls.begin();
  auto specialized = parsed->lookupSymbol<func::FuncOp>((*call).getCallee());
  ASSERT_TRUE(specialized);
  EXPECT_TRUE(specialized.getOps<qco::ZOp>().empty());
  EXPECT_EQ((*(++call)).getCallee(), "gate");
}

TEST_F(QCOContextSensitiveSpecializationTest,
       FollowsExactDynamicSlotsAndConservativelyHandlesAliases) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @gate(%q : !qco.qubit) -> !qco.qubit {
      %r = qco.z %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @main(%i : index, %j : index) {
      %c1 = arith.constant 1 : index
      %raw = qco.alloc : !qco.qubit
      %first = qco.x %raw : !qco.qubit
      %second = qco.alloc : !qco.qubit
      %tensor = qtensor.from_elements %first, %second : tensor<2x!qco.qubit>
      %remainder, %initial = qtensor.extract %tensor[%c1] : tensor<2x!qco.qubit>
      %s = func.call @gate(%initial) : (!qco.qubit) -> !qco.qubit
      %seeded = qtensor.insert %s into %remainder[%c1] : tensor<2x!qco.qubit>
      %hole, %q = qtensor.extract %seeded[%i] : tensor<2x!qco.qubit>
      %zero = qco.reset %q : !qco.qubit
      %updated = qtensor.insert %zero into %hole[%i] : tensor<2x!qco.qubit>
      %next, %known = qtensor.extract %updated[%i] : tensor<2x!qco.qubit>
      %a = func.call @gate(%known) : (!qco.qubit) -> !qco.qubit
      %restored = qtensor.insert %a into %next[%i] : tensor<2x!qco.qubit>
      %rest, %maybe = qtensor.extract %restored[%j] : tensor<2x!qco.qubit>
      %b = func.call @gate(%maybe) : (!qco.qubit) -> !qco.qubit
      qco.sink %b : !qco.qubit
      qtensor.dealloc %rest : tensor<2x!qco.qubit>
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(parsed.get(), qco::createContextSensitiveSpecialization())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*parsed)));
  auto main = parsed->lookupSymbol<func::FuncOp>("main");
  auto calls = main.getOps<func::CallOp>();
  auto call = calls.begin();
  auto specialized = (*call).getCalleeAttr();
  EXPECT_NE(specialized.getValue(), "gate");
  EXPECT_EQ((*(++call)).getCalleeAttr(), specialized);
  EXPECT_EQ((*(++call)).getCallee(), "gate");
}

TEST_F(QCOContextSensitiveSpecializationTest, KeepsPhysicalSitesUnique) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @gate(%q : !qco.qubit) -> !qco.qubit {
      %site = qco.static 0 : !qco.qubit
      qco.sink %site : !qco.qubit
      %z = qco.z %q : !qco.qubit
      return %z : !qco.qubit
    }
    func.func @caller() {
      %q = qco.alloc : !qco.qubit
      %z = func.call @gate(%q) : (!qco.qubit) -> !qco.qubit
      qco.sink %z : !qco.qubit
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(*parsed, qco::createContextSensitiveSpecialization())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*parsed)));
}

TEST_F(QCOContextSensitiveSpecializationTest, HandlesCyclicTensorGraphs) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    func.func private @gate(%q : !qco.qubit) -> !qco.qubit {
      %z = qco.z %q : !qco.qubit
      return %z : !qco.qubit
    }
    %i = arith.constant 0 : index
    %tensor = qtensor.insert %out into %hole[%i] : tensor<1x!qco.qubit>
    %hole, %q = qtensor.extract %tensor[%i] : tensor<1x!qco.qubit>
    %out = func.call @gate(%q) : (!qco.qubit) -> !qco.qubit
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(succeeded(
      runStage(*parsed, qco::createContextSensitiveSpecialization())));
  EXPECT_EQ((*parsed->getOps<func::CallOp>().begin()).getCallee(), "gate");
}

} // namespace
