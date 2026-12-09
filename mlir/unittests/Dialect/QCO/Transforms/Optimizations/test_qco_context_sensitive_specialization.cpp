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
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"

#include <complex>
#include <gtest/gtest.h>

namespace {

class QCOContextSensitiveSpecializationTest : public ::mqt::test::IPOTestBase {
protected:
  static bool specialize(
      mlir::ModuleOp moduleOp,
      const mlir::qco::ContextSensitiveSpecializationOptions& options = {}) {
    return succeeded(runStage(
               moduleOp,
               mlir::qco::createContextSensitiveSpecialization(options))) &&
           succeeded(mlir::qco::verifyLinearity(moduleOp));
  }

  mlir::OwningOpRef<mlir::ModuleOp> parseAndSpecialize(const char* source) {
    auto parsed = parseModule(source);
    if (!parsed || !specialize(*parsed)) {
      return {};
    }
    return parsed;
  }
};

TEST_F(QCOContextSensitiveSpecializationTest, SharesCopiesForMixedContexts) {
  using namespace mlir;
  constexpr auto* source = R"mlir(
    !q = !qco.qubit
    func.func @main() attributes {mqt.entry_point} {
      %left = qco.alloc : !q
      %right = qco.alloc : !q
      %tz = qco.t %left : !q
      %a:2 = func.call @helper(%tz, %right) : (!q, !q) -> (!q, !q)
      %az = qco.reset %a#0 : !q
      %ah = qco.h %az : !q
      %tplus = qco.t %ah : !q
      %bz = qco.reset %a#1 : !q
      %plus = qco.h %bz : !q
      %b:2 = func.call @helper(%tplus, %plus) : (!q, !q) -> (!q, !q)
      %zero = qco.reset %b#0 : !q
      %c:2 = func.call @helper(%zero, %b#1) : (!q, !q) -> (!q, !q)
      %cz = qco.reset %c#0 : !q
      %dz = qco.reset %c#1 : !q
      %dh = qco.h %dz : !q
      %d:2 = func.call @helper(%cz, %dh) : (!q, !q) -> (!q, !q)
      qco.sink %d#0 : !q
      qco.sink %d#1 : !q
      return
    }
    func.func private @helper(%a : !q, %b : !q)
        -> (!q, !q) {
      %zero = qco.reset %a : !q
      %a1 = qco.z %zero : !q
      %b1 = qco.x %b : !q
      %nested = func.call @inner(%a1) : (!q) -> !q
      return %nested, %b1 : !q, !q
    }
    func.func private @inner(%q : !q) -> !q {
      %z = qco.z %q : !q
      return %z : !q
    }
  )mlir";
  using Options = qco::ContextSensitiveSpecializationOptions;
  EXPECT_EQ(Options{}.maxSpecializations, 2U);
  for (const auto& options : {
           Options{},
           Options{.maxSpecializations = 0},
           Options{.maxSpecializations = 3},
       }) {
    SCOPED_TRACE(options.maxSpecializations);
    auto parsed = parseModule(source);
    ASSERT_TRUE(parsed);
    ASSERT_TRUE(specialize(*parsed, options));

    auto entry = mlir::mqt::getEntryPoint(*parsed);
    auto callees =
        llvm::map_to_vector(entry.getOps<func::CallOp>(), [&](auto call) {
          return parsed->lookupSymbol<func::FuncOp>(call.getCalleeAttr());
        });
    ASSERT_EQ(callees.size(), 4);
    auto original = parsed->lookupSymbol<func::FuncOp>("helper");
    if (options.maxSpecializations == 0) {
      EXPECT_TRUE(llvm::all_of(
          callees, [original](auto callee) { return callee == original; }));
      EXPECT_EQ(llvm::range_size(parsed->getOps<func::FuncOp>()), 3U);
      continue;
    }

    auto nested = (*original.getOps<func::CallOp>().begin()).getCallee();
    EXPECT_NE(nested, "inner");
    EXPECT_EQ((*callees[0].getOps<func::CallOp>().begin()).getCallee(), nested);
    EXPECT_EQ(callees[0], callees[2]);
    EXPECT_NE(callees[0], callees[1]);
    EXPECT_TRUE(callees[0].getOps<qco::ResetOp>().empty());
    EXPECT_TRUE(callees[0].getOps<qco::ZOp>().empty());
    EXPECT_FALSE(callees[0].getOps<qco::XOp>().empty());
    EXPECT_TRUE(callees[1].getOps<qco::XOp>().empty());
    EXPECT_FALSE(callees[1].getOps<qco::ZOp>().empty());
    if (options.maxSpecializations == 3) {
      EXPECT_NE(callees[3], original);
      EXPECT_TRUE(callees[3].getOps<qco::ResetOp>().empty());
      EXPECT_TRUE(callees[3].getOps<qco::XOp>().empty());
      EXPECT_TRUE(callees[3].getOps<qco::ZOp>().empty());
    } else {
      EXPECT_EQ(callees[3], original);
    }
  }
}

TEST_F(QCOContextSensitiveSpecializationTest, PreservesExactAngleArguments) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%a: f64, %q: !q) -> (f64, !q) {
      %r = qco.rz(%a) %q : !q
      return %a, %r : f64, !q
    }
    func.func @caller(%q: !q) -> (f64, !q) {
      %half = arith.constant 1.5707963267948966 : f64
      %near = arith.constant 1.5707963269 : f64
      %pi = arith.constant 3.141592653589793 : f64
      %pos = arith.constant 0.0 : f64
      %neg = arith.constant -0.0 : f64
      %a, %q0 = func.call @gate(%half, %q) : (f64, !q) -> (f64, !q)
      %b, %q1 = func.call @gate(%near, %q0) : (f64, !q) -> (f64, !q)
      %c, %q2 = func.call @gate(%pi, %q1) : (f64, !q) -> (f64, !q)
      %d, %q3 = func.call @gate(%half, %q2) : (f64, !q) -> (f64, !q)
      %e, %q4 = func.call @gate(%pos, %q3) : (f64, !q) -> (f64, !q)
      %f, %q5 = func.call @gate(%neg, %q4) : (f64, !q) -> (f64, !q)
      return %b, %q5 : f64, !q
    }
  )mlir");
  ASSERT_TRUE(parsed);
  ASSERT_TRUE(specialize(*parsed, {.maxSpecializations = 4}));
  auto caller = parsed->lookupSymbol<func::FuncOp>("caller");
  auto generic = parsed->lookupSymbol<func::FuncOp>("gate");
  for (auto [i, call] : llvm::enumerate(caller.getOps<func::CallOp>())) {
    auto callee = parsed->lookupSymbol<func::FuncOp>(call.getCalleeAttr());
    ASSERT_TRUE(callee);
    if (i == 1) {
      EXPECT_EQ(callee, generic);
      continue;
    }
    auto returned =
        cast<func::ReturnOp>(callee.front().getTerminator()).getOperand(0);
    auto angle = returned.getDefiningOp<arith::ConstantOp>();
    ASSERT_TRUE(angle);
    EXPECT_EQ(angle.getValue(),
              call.getOperand(0).getDefiningOp<arith::ConstantOp>().getValue());
    EXPECT_EQ((*callee.getOps<qco::RZOp>().begin()).getTheta(), returned);
  }
  EXPECT_EQ(llvm::range_size(parsed->getOps<func::FuncOp>()), 6U);
}

TEST_F(QCOContextSensitiveSpecializationTest,
       FollowsCliffordStatesAndKeepsPhase) {
  using namespace mlir;
  auto parsed = parseModule(R"mlir(
    !q = !qco.qubit
    func.func private @helper(%zero: !q, %one: !q,
                              %plus: !q, %minus: !q,
                              %plusI: !q, %minusI: !q)
        -> (!q, !q, !q, !q, !q, !q) {
      %left, %right = qco.swap %zero, %one : !q, !q
      %idle = qco.barrier %right : !q
      %angle = arith.constant 1.0 : f64
      %phase = qco.rz(%angle) %idle : !q
      %a = qco.z %phase : !q
      %b0 = qco.y %left : !q
      %b = qco.z %b0 : !q
      %c = qco.x %plus : !q
      %d0 = qco.x %minus : !q
      %d1 = qco.z %d0 : !q
      %d = qco.x %d1 : !q
      %e = qco.y %plusI : !q
      %f0 = qco.y %minusI : !q
      %f1 = qco.sxdg %f0 : !q
      %f = qco.z %f1 : !q
      return %b, %a, %c, %d, %e, %f : !q, !q, !q, !q, !q, !q
    }
    func.func @main() attributes {mqt.entry_point} {
      %q0 = qco.alloc : !q
      %q1 = qco.alloc : !q
      %q2 = qco.alloc : !q
      %q3 = qco.alloc : !q
      %q4 = qco.alloc : !q
      %q5 = qco.alloc : !q
      %one = qco.x %q1 : !q
      %plus = qco.h %q2 : !q
      %q3x = qco.x %q3 : !q
      %minus = qco.h %q3x : !q
      %q4h = qco.h %q4 : !q
      %plusI = qco.s %q4h : !q
      %q5h = qco.h %q5 : !q
      %minusI = qco.sdg %q5h : !q
      %r:6 = func.call @helper(%q0, %one, %plus, %minus, %plusI, %minusI) :
          (!q, !q, !q, !q, !q, !q) -> (!q, !q, !q, !q, !q, !q)
      qco.sink %r#0 : !q
      qco.sink %r#1 : !q
      qco.sink %r#2 : !q
      qco.sink %r#3 : !q
      qco.sink %r#4 : !q
      qco.sink %r#5 : !q
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  auto entry = mlir::mqt::getEntryPoint(*parsed);
  auto package = llvm::cantFail(dd::Package::create(6));
  auto expected = qco::simulateStatevector(entry, *package);
  ASSERT_TRUE(succeeded(expected));
  const auto expectedVector = llvm::cantFail(dd::getVector(*expected));

  ASSERT_TRUE(specialize(*parsed));
  auto call = *entry.getOps<func::CallOp>().begin();
  auto callee = parsed->lookupSymbol<func::FuncOp>(call.getCalleeAttr());
  ASSERT_TRUE(callee);
  EXPECT_FALSE(callee.getOps<qco::RZOp>().empty());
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

TEST_F(QCOContextSensitiveSpecializationTest, PreservesControlBodyEvaluation) {
  using namespace mlir;
  auto parsed = parseAndSpecialize(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%a : !q, %b : !q, %q : !q,
                            %divisor : i64) -> (!q, !q, !q) {
      %c:2, %t = qco.ctrl(%a, %b) targets(%arg = %q) {
        %one = arith.constant 1 : i64
        %n = arith.divsi %one, %divisor : i64
        %angle = arith.sitofp %n : i64 to f64
        %r = qco.rz(%angle) %arg : !q
        qco.yield %r : !q
      } : ({!q, !q}, {!q})
      return %c#0, %c#1, %t : !q, !q, !q
    }
    func.func @main(%divisor : i64) attributes {mqt.entry_point} {
      %q0 = qco.alloc : !q
      %q1 = qco.alloc : !q
      %target = qco.alloc : !q
      %zero:3 = func.call @gate(%q0, %q1, %target, %divisor) : (!q, !q, !q, i64) -> (!q, !q, !q)
      %a0 = qco.reset %zero#0 : !q
      %b0 = qco.reset %zero#1 : !q
      %a = qco.x %a0 : !q
      %b = qco.h %b0 : !q
      %partial:3 = func.call @gate(%a, %b, %zero#2, %divisor) : (!q, !q, !q, i64) -> (!q, !q, !q)
      %c0 = qco.reset %partial#0 : !q
      %d0 = qco.reset %partial#1 : !q
      %c = qco.x %c0 : !q
      %d = qco.x %d0 : !q
      %enabled:3 = func.call @gate(%c, %d, %partial#2, %divisor) : (!q, !q, !q, i64) -> (!q, !q, !q)
      qco.sink %enabled#0 : !q
      qco.sink %enabled#1 : !q
      qco.sink %enabled#2 : !q
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  auto calls = mlir::mqt::getEntryPoint(*parsed).getOps<func::CallOp>();
  auto call = calls.begin();
  EXPECT_EQ((*call).getCallee(), "gate");

  auto partial = parsed->lookupSymbol<func::FuncOp>((*(++call)).getCallee());
  ASSERT_TRUE(partial);
  auto controls = partial.getOps<qco::CtrlOp>();
  ASSERT_FALSE(controls.empty());
  auto ctrl = *controls.begin();
  ASSERT_EQ(ctrl.getNumControls(), 1U);
  EXPECT_EQ(ctrl.getControlsIn().front(), partial.getArgument(1));
  EXPECT_EQ(ctrl.getTargetsIn().front(), partial.getArgument(2));

  auto enabled = parsed->lookupSymbol<func::FuncOp>((*(++call)).getCallee());
  ASSERT_TRUE(enabled);
  EXPECT_TRUE(enabled.getOps<qco::CtrlOp>().empty());
  EXPECT_FALSE(enabled.getOps<arith::DivSIOp>().empty());
  EXPECT_FALSE(enabled.getOps<qco::RZOp>().empty());
}

TEST_F(QCOContextSensitiveSpecializationTest,
       SpecializesAnglesAcrossModifiers) {
  using namespace mlir;
  auto parsed = parseAndSpecialize(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%angle : f64, %q : !q) -> !q
        attributes {mqt.unitary} {
      %z = qco.z %q : !q
      %h = qco.h %z : !q
      %r = qco.rz(%angle) %h : !q
      return %r : !q
    }
    func.func @main() attributes {mqt.entry_point} {
      %a = qco.alloc : !q
      %b = qco.alloc : !q
      %angle = arith.constant 0.0 : f64
      %f = qco.call @gate(%angle, %a) : (f64, !q) -> !q
      %i = qco.inv (%arg = %b) {
        %r = qco.call @gate(%angle, %arg) : (f64, !q) -> !q
        qco.yield %r : !q
      } : {!q} -> {!q}
      %one = arith.constant 1.0 : f64
      %two = arith.constant 2.0 : f64
      %target = qco.alloc : !q
      %c, %t = qco.ctrl(%f) targets(%arg = %target) {
        %p = qco.pow(%one) (%v = %arg) {
          %r = qco.call @gate(%angle, %v) : (f64, !q) -> !q
          qco.yield %r : !q
        } : {!q} -> {!q}
        qco.yield %p : !q
      } : ({!q}, {!q})
      %fresh = qco.alloc : !q
      %p = qco.pow(%two) (%v = %fresh) {
        %r = qco.call @gate(%angle, %v) : (f64, !q) -> !q
        qco.yield %r : !q
      } : {!q} -> {!q}
      qco.sink %c : !q
      qco.sink %t : !q
      qco.sink %p : !q
      qco.sink %i : !q
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  auto entry = mlir::mqt::getEntryPoint(*parsed);
  auto directCall = *entry.getOps<qco::CallOp>().begin();
  auto specialized = parsed->lookupSymbol<func::FuncOp>(directCall.getCallee());
  ASSERT_TRUE(specialized);
  EXPECT_TRUE(mlir::mqt::isUnitaryFunction(specialized));
  EXPECT_TRUE(specialized.getOps<qco::ZOp>().empty());
  auto inverse = *entry.getOps<qco::InvOp>().begin();
  auto inverseCall = *inverse.getRegion().front().getOps<qco::CallOp>().begin();
  auto angleOnly = parsed->lookupSymbol<func::FuncOp>(inverseCall.getCallee());
  ASSERT_TRUE(angleOnly);
  EXPECT_NE(angleOnly.getName(), "gate");
  EXPECT_FALSE(angleOnly.getOps<qco::ZOp>().empty());
  EXPECT_TRUE((*angleOnly.getOps<qco::RZOp>().begin())
                  .getTheta()
                  .getDefiningOp<arith::ConstantOp>());
  entry.walk([&](qco::PowOp power) {
    auto call = *power.getBody()->getOps<qco::CallOp>().begin();
    EXPECT_EQ(call.getCallee(), power.getExponentValue() == 1.
                                    ? specialized.getName()
                                    : angleOnly.getName());
  });
}

TEST_F(QCOContextSensitiveSpecializationTest, FollowsReinsertedTensorSlots) {
  using namespace mlir;
  auto parsed = parseAndSpecialize(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%q : !q) -> !q
        attributes {mqt.unitary} {
      %r = qco.z %q : !q
      return %r : !q
    }
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %tensor = qtensor.alloc(%c2) : tensor<2x!q>
      %hole, %q0 = qtensor.extract %tensor[%c0] : tensor<2x!q>
      %one = qco.x %q0 : !q
      %updated = qtensor.insert %one into %hole[%c0] : tensor<2x!q>
      %rest, %q1 = qtensor.extract %updated[%c1] : tensor<2x!q>
      %empty, %q2 = qtensor.extract %rest[%c0] : tensor<2x!q>
      %left = qco.call @gate(%q1) : (!q) -> !q
      %right = qco.call @gate(%q2) : (!q) -> !q
      %inserted = qtensor.insert %left into %empty[%c1] : tensor<2x!q>
      %full = qtensor.insert %right into %inserted[%c0] : tensor<2x!q>
      qtensor.dealloc %full : tensor<2x!q>
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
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
  auto parsed = parseAndSpecialize(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%q : !q) -> !q {
      %r = qco.z %q : !q
      return %r : !q
    }
    func.func @main(%i : index, %j : index) {
      %c1 = arith.constant 1 : index
      %raw = qco.alloc : !q
      %first = qco.x %raw : !q
      %second = qco.alloc : !q
      %tensor = qtensor.from_elements %first, %second : tensor<2x!q>
      %remainder, %initial = qtensor.extract %tensor[%c1] : tensor<2x!q>
      %s = func.call @gate(%initial) : (!q) -> !q
      %seeded = qtensor.insert %s into %remainder[%c1] : tensor<2x!q>
      %hole, %q = qtensor.extract %seeded[%i] : tensor<2x!q>
      %zero = qco.reset %q : !q
      %updated = qtensor.insert %zero into %hole[%i] : tensor<2x!q>
      %next, %known = qtensor.extract %updated[%i] : tensor<2x!q>
      %a = func.call @gate(%known) : (!q) -> !q
      %restored = qtensor.insert %a into %next[%i] : tensor<2x!q>
      %rest, %maybe = qtensor.extract %restored[%j] : tensor<2x!q>
      %b = func.call @gate(%maybe) : (!q) -> !q
      qco.sink %b : !q
      qtensor.dealloc %rest : tensor<2x!q>
      return
    }
  )mlir");
  ASSERT_TRUE(parsed);
  auto main = parsed->lookupSymbol<func::FuncOp>("main");
  auto calls = main.getOps<func::CallOp>();
  auto call = calls.begin();
  auto specialized = (*call).getCalleeAttr();
  EXPECT_NE(specialized.getValue(), "gate");
  EXPECT_EQ((*(++call)).getCalleeAttr(), specialized);
  EXPECT_EQ((*(++call)).getCallee(), "gate");
}

TEST_F(QCOContextSensitiveSpecializationTest, HandlesCyclicTensorGraphs) {
  using namespace mlir;
  auto parsed = parseAndSpecialize(R"mlir(
    !q = !qco.qubit
    func.func private @gate(%q : !q) -> !q {
      %z = qco.z %q : !q
      return %z : !q
    }
    %i = arith.constant 0 : index
    %tensor = qtensor.insert %out into %hole[%i] : tensor<1x!q>
    %hole, %q = qtensor.extract %tensor[%i] : tensor<1x!q>
    %out = func.call @gate(%q) : (!q) -> !q
  )mlir");
  ASSERT_TRUE(parsed);
  EXPECT_EQ((*parsed->getOps<func::CallOp>().begin()).getCallee(), "gate");
}

} // namespace
