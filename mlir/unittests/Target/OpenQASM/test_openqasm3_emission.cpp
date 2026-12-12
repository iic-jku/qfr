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
#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/MeasurementStores.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Support/Passes.h"
#include "mqt/Target/OpenQASM/Frontend.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"
#include "mqt/Target/OpenQASM/TranslateQCToOpenQASM.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

namespace mqt::test::openqasm3_emission {
using namespace mlir;

static DialectRegistry emissionDialects() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, cbit::CBitDialect,
                  cf::ControlFlowDialect, func::FuncDialect, math::MathDialect,
                  memref::MemRefDialect, mlir::mqt::MQTDialect, qc::QCDialect,
                  scf::SCFDialect, tensor::TensorDialect>();
  return registry;
}

static void prepareForOpenQASM(ModuleOp moduleOp, bool version2 = false) {
  PassManager manager(moduleOp.getContext());
  manager.addPass(mlir::mqt::createPromoteClassicalMemory());
  manager.addPass(qc::createPrepareOpenQASMExport({.openqasm2 = version2}));
  ASSERT_TRUE(succeeded(manager.run(moduleOp)));
}

static void expectOneSample(ModuleOp moduleOp, StringRef expected = "1",
                            bool sampleQubits = false) {
  if (sampleQubits) {
    // Output-free sources may acquire unused implicit classical outputs.
    auto entry = moduleOp.lookupSymbol<func::FuncOp>("main");
    cast<func::ReturnOp>(entry.getBody().front().getTerminator())
        .getOperandsMutable()
        .clear();
    entry.removeResAttrsAttr();
    entry.setFunctionType(FunctionType::get(moduleOp.getContext(), {}, {}));
  }
  PassManager manager(moduleOp.getContext());
  manager.addPass(createQCToQCO());
  ASSERT_TRUE(succeeded(manager.run(moduleOp)));
  auto entry = mlir::mqt::getEntryPoint(moduleOp);
  ASSERT_TRUE(entry);
  const auto samples = qco::sample(entry, 1, 1);
  ASSERT_TRUE(succeeded(samples));
  ASSERT_EQ(samples->size(), 1U);
  EXPECT_EQ(samples->begin()->first, expected);
}

static void expectSubroutineRoundTrip(StringRef source,
                                      bool expectNoArrayCopies) {
  SCOPED_TRACE(source.str());
  MLIRContext context;
  auto original = qc::translateOpenQASMToQC(
      std::string("OPENQASM 3.1; ") + source.str(), &context);
  ASSERT_TRUE(original);
  size_t calls = 0;
  original->walk([&](func::CallOp) { ++calls; });
  EXPECT_GT(calls, 0);
  if (expectNoArrayCopies) {
    original->walk([](memref::CopyOp) {
      ADD_FAILURE() << "array arguments must borrow storage, not copy it";
    });
  }

  // Function boundaries and argument semantics survive both conversions.
  expectOneSample(*original);
  PassManager manager(&context);
  manager.addPass(createQCOToQC());
  ASSERT_TRUE(succeeded(manager.run(*original)));
  prepareForOpenQASM(*original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  size_t restoredCalls = 0;
  restored->walk([&](func::CallOp) { ++restoredCalls; });
  EXPECT_EQ(restoredCalls, calls);
  expectOneSample(*restored);
}

namespace {

constexpr llvm::StringLiteral BELL = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
h q[0];
ctrl @ x q[0], q[1];
bit[2] c = measure q;
)qasm";

TEST(OpenQASM3EmissionTest, RoundTripsClassicalSubroutines) {
  constexpr std::array sources{
      R"qasm(
const int offset = 1;
def increment(int[8] x) -> int[8] {
  x += int[8](offset);
  return x;
}
def sum(int n) -> int {
  int total = 0;
  for int i in [0:n-1] { total += int(increment(int[8](i))); }
  return total;
}
def negative(float x, bool enabled) -> float {
  float value = x;
  if (enabled) { value = -value; }
  return value;
}
def ignore(int x) { x += 1; return; }
def equal(int x, int y) -> bool { return x == y; }
ignore(4);
sum(0);
output bool correct;
correct = equal(sum(4), 10) &&
    increment(int[8](127)) == int[8](-128) && negative(2.5, true) == -2.5;
)qasm",
      R"qasm(
def invert(bit[65] value) -> bit[65] { value = ~value; return value; }
def set(bit[1] value) -> bit[1] { value[0] = true; return value; }
bit[65] original = 0;
bit[65] changed = invert(original);
bit[1] single = 0;
bit[1] changedSingle = set(single);
int changedInteger = set(single);
output bool correct;
correct = popcount(original) == 0 && popcount(changed) == 65 &&
    !bool(single) && bool(changedSingle) && changedInteger == 1;
)qasm",
      R"qasm(
int global = 9;
def identity(uint[1] value) -> uint[1] { return value; }
def countdown(int value) -> int {
  int global = 0;
  while (value > 0) {
    value -= 1;
    if (value == 2) { continue; }
    global += 1;
  }
  return global;
}
output bool correct;
correct = identity(uint[1](1)) == 1 && countdown(4) == 3 && global == 9;
)qasm",
      R"qasm(
def main(bit value) -> bool { return bool(value); }
def under(int value) -> bool { return value < 3; }
def flag() -> bit { return true; }
def truth(bool value) -> bool { return value; }
def nonzero() -> bool { return 2; }
def scalarBit(bit value) -> bit { return value; }
def nonzeroBit() -> bit { return 2; }
bit[8] bits = 2;
int count = 0;
while (under(count)) { count += 1; }
if (flag()) { count += 1; }
output bool correct;
correct = main(true) && count == 4 && truth(2) && nonzero() &&
    scalarBit(bits) && nonzeroBit();
)qasm",
      R"qasm(
def total(readonly array[int[8], 3] values) -> int {
  const uint length = sizeof(values);
  int result = 0;
  for int i in [0:length-1] { result += int(values[i]); }
  return result;
}
def update(mutable array[int[8], 3] values, int[8] delta) -> int {
  values[1] += delta;
  return total(values);
}
def next(mutable array[int, 1] counter) -> int {
  int old = counter[0];
  counter[0] += 1;
  return old;
}
array[int[8], 3] values = {1, 2, 3};
array[int, 1] counter = {0};
int result = update(values, int[8](4));
values[next(counter)] += int[8](10);
output bool correct;
correct = result == 10 && counter[0] == 1 &&
    values[0] == 11 && values[1] == 6 && values[2] == 3;
)qasm",
      R"qasm(
def add(mutable array[int, #dim = 1] row, int delta) {
  for int i in [0:sizeof(row)-1] { row[i] += delta; }
}
def update(mutable array[int, #dim = 2] values, int row, int stride) -> uint {
  add(values[row, 3:-stride:0], 10);
  return sizeof(values, 1) + sizeof(values[row]);
}
array[int, 2, 4] values = {{1, 2, 3, 4}, {5, 6, 7, 8}};
int row = 1;
uint dimensions = update(values, row, 2);
add(values[0, 0:2:3], 20);
add(values[0, 1:1], 30);
output bool correct;
correct = dimensions == 8 && values[0, 0] == 21 && values[0, 1] == 32 &&
    values[0, 2] == 23 && values[0, 3] == 4 && values[1, 0] == 5 &&
    values[1, 1] == 16 && values[1, 2] == 7 && values[1, 3] == 18;
)qasm",
      R"qasm(
def enabled(readonly array[bool, #dim = 1] flags) -> bool {
  return flags[0] && !flags[sizeof(flags)-1];
}
def scale(mutable array[float, #dim = 1] values,
          readonly array[bool, 2] flags, float factor) {
  if (enabled(flags)) {
    for int i in [0:sizeof(values)-1] { values[i] *= factor; }
  }
}
array[float, 2] values = {0.5, 1.5};
array[bool, 2] flags = {true, false};
scale(values, flags, 2.0);
output bool correct;
correct = values[0] == 1.0 && values[1] == 3.0 && flags[0] && !flags[1];
)qasm",
      R"qasm(
def size(readonly array[int, #dim = 1] row) -> uint { return sizeof(row); }
def forwardedSize(readonly array[int, #dim = 1] row) -> uint {
  return size(row);
}
def endpoints(readonly array[uint[8], #dim = 1] values, uint index) -> bool {
  return values[uint(0)] == 2 && values[index] == 4 && values[-1] == 6;
}
array[int, 2, 0] empty = {{}, {}};
array[uint[8], 3] values = {2, 4, 6};
output bool correct;
correct = forwardedSize(empty[1]) == 0 && endpoints(values, 1);
)qasm",
      R"qasm(
def set(mutable array[angle[8], 2] angles) { angles[0] = angle[8](pi); }
def valid(readonly array[angle[8], #dim = 1] angles) -> bool {
  return angles[0] == angle[8](pi) && angles[1] == angle[8](pi / 2);
}
array[angle[8], 2] angles = {angle[8](0.0), angle[8](pi / 2)};
set(angles);
output bool correct;
correct = valid(angles);
)qasm",
      R"qasm(
def last(readonly array[int[8], #dim = 1] values) -> int {
  return values[sizeof(values)-1];
}
array[int[8], 17] values = {0, 1, 2, 3, 4, 5, 6, 7, 8,
                           9, 10, 11, 12, 13, 14, -1, -128};
output bool correct;
correct = last(values) == -128 && values[15] == -1;
)qasm",
  };
  for (const auto* source : sources) {
    expectSubroutineRoundTrip(source, /*expectNoArrayCopies=*/true);
  }
}

TEST(OpenQASM3EmissionTest, RoundTripsBorrowedArrayAssignments) {
  constexpr std::array sources{
      R"qasm(
def copy(mutable array[int, #dim = 1] target,
         readonly array[int, #dim = 1] source) {
  target = source;
}
def same(readonly array[int, 4] a, readonly array[int, 4] b) -> bool {
  return a[0] == b[3] && a[2] == b[1];
}
array[int, 4] values = {1, 2, 3, 4};
copy(values[0:2:2], values[3:-2:1]);
output bool correct;
correct = same(values, values) && values[0] == 4 && values[2] == 2;
)qasm",
      R"qasm(
def shift(mutable array[int, 4] values) {
  values[1:3] = values[0:2];
  values = values[3:3] ++ values[0:2];
}
array[int, 4] values = {1, 2, 3, 4};
shift(values);
output bool correct;
correct = values[0] == 3 && values[1] == 1 && values[2] == 1 && values[3] == 2;
)qasm",
      R"qasm(
def reverse(mutable array[int, #dim = 1] values) {
  values = values[:-1:];
}
def rotate(mutable array[int, #dim = 1] values) {
  uint last = sizeof(values) - 1;
  values = values[last:last] ++ values[:last-1];
}
def copy(mutable array[int, #dim = 1] target,
         readonly array[int, #dim = 1] source) {
  target = source;
}
array[int, 2, 4] values = {{1, 2, 3, 4}, {5, 6, 7, 8}};
reverse(values[0]);
reverse(values[1, 0:2:3]);
rotate(values[0]);
copy(values[0, 0:1], values[1, 1:2]);
output bool correct;
correct = values[0, 0] == 6 && values[0, 1] == 5 && values[0, 2] == 3 &&
    values[0, 3] == 2 && values[1, 0] == 7 && values[1, 1] == 6 &&
    values[1, 2] == 5 && values[1, 3] == 8;
)qasm",
  };
  for (const auto* source : sources) {
    expectSubroutineRoundTrip(source, /*expectNoArrayCopies=*/false);
  }
}

TEST(OpenQASM3EmissionTest, InlinesCallsThatCannotBorrowArrays) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @write_read(%a: memref<1xi64>, %b: memref<1xi64>) -> i64 {
      %i = arith.constant 0 : index
      %seven = arith.constant 7 : i64
      memref.store %seven, %a[%i] : memref<1xi64>
      %value = memref.load %b[%i] : memref<1xi64>
      return %value : i64
    }
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %a = memref.alloca() : memref<1xi64>
      %b = memref.alloca() : memref<1xi64>
      %fresh = memref.alloca() : memref<1xi64>
      %i = arith.constant 0 : index
      %zero = arith.constant 0 : i64
      %seven = arith.constant 7 : i64
      memref.store %zero, %a[%i] : memref<1xi64>
      memref.store %zero, %b[%i] : memref<1xi64>
      %alias = func.call @write_read(%a, %a) : (memref<1xi64>, memref<1xi64>) -> i64
      %init = func.call @write_read(%fresh, %b) : (memref<1xi64>, memref<1xi64>) -> i64
      %safe = func.call @write_read(%b, %a) : (memref<1xi64>, memref<1xi64>) -> i64
      %stored = memref.load %fresh[%i] : memref<1xi64>
      %x = arith.cmpi eq, %alias, %seven : i64
      %y = arith.cmpi eq, %init, %zero : i64
      %z = arith.cmpi eq, %safe, %stored : i64
      %xy = arith.andi %x, %y : i1
      %ok = arith.andi %xy, %z : i1
      return %ok : i1
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto original = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(original);
  OwningOpRef<ModuleOp> blocked(original->clone());
  blocked->lookupSymbol<func::FuncOp>("write_read").setNoInline(true);
  prepareForOpenQASM(*blocked);
  EXPECT_TRUE(failed(qc::emitOpenQASM(*blocked, ProgramFormat::OpenQASM3)));

  prepareForOpenQASM(*original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  EXPECT_TRUE(restored->lookupSymbol<func::FuncOp>("write_read"));
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest, RenamesSubroutinesThatCollideWithBuiltins) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @sin() { return }
    func.func private @ordinary() { return }
    func.func @main() attributes {mqt.entry_point} {
      func.call @sin() : () -> ()
      func.call @ordinary() : () -> ()
      return
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto original = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(original);
  prepareForOpenQASM(*original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  EXPECT_TRUE(restored->lookupSymbol<func::FuncOp>("ordinary"));
}

TEST(OpenQASM3EmissionTest, PreservesScalarHelpersOnlyInVersionThree) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @identity(%value: f64) -> f64 { return %value : f64 }
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.static 0 : !qc.qubit
      %value = arith.constant 0.125 : f64
      %angle = func.call @identity(%value) : (f64) -> f64
      qc.rx(%angle) %q : !qc.qubit
      return
    }
  })mlir";
  for (const bool version2 : {false, true}) {
    SCOPED_TRACE(version2);
    MLIRContext context(emissionDialects());
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    prepareForOpenQASM(*moduleOp, version2);
    auto emitted =
        qc::emitOpenQASM(*moduleOp, version2 ? ProgramFormat::OpenQASM2
                                             : ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    if (version2) {
      EXPECT_EQ(emitted->find("def "), std::string::npos);
      EXPECT_NE(emitted->find("rx(0.125)"), std::string::npos);
    }
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    EXPECT_EQ(
        static_cast<bool>(restored->lookupSymbol<func::FuncOp>("identity")),
        !version2);
  }
}

TEST(OpenQASM3EmissionTest, RenamesSubroutinesThatCollideWithOpaqueGates) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @external(!qc.qubit) attributes {mqt.source_name = "helper"}
    func.func private @helper() { return }
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.static 0 : !qc.qubit
      func.call @helper() : () -> ()
      func.call @external(%q) : (!qc.qubit) -> ()
      return
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  prepareForOpenQASM(*moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("def helper("), std::string::npos);
  EXPECT_NE(emitted->find("helper "), std::string::npos);
  const auto declarations = emitted->find("def ");
  ASSERT_NE(declarations, std::string::npos);
  // Supply the external gate as the receiving environment would.
  emitted->insert(declarations, "gate helper q { x q; }\n");
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
}

TEST(OpenQASM3EmissionTest, SelectsVersionForSwitchInsideSubroutine) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @choose(%value: i8) -> i1 {
      %index = arith.index_castui %value : i8 to index
      %yes = arith.constant true
      %no = arith.constant false
      %result = scf.index_switch %index -> i1
      case 0 { scf.yield %yes : i1 }
      default { scf.yield %no : i1 }
      return %result : i1
    }
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %zero = arith.constant 0 : i8
      %result = func.call @choose(%zero) : (i8) -> i1
      return %result : i1
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  prepareForOpenQASM(*moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(emitted->starts_with("OPENQASM 3.1;"));
  EXPECT_NE(emitted->find("switch ("), std::string::npos);
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  EXPECT_TRUE(restored->lookupSymbol<func::FuncOp>("choose"));
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest, PreservesOpaqueGateSignatureAndOperands) {
  MLIRContext context(emissionDialects());
  auto moduleOp = qc::translateOpenQASMToQC(
      "OPENQASM 2.0; opaque hop(theta) a,b; qreg q[2]; hop(0.125) q[1],q[0];",
      &context);
  ASSERT_TRUE(moduleOp);
  auto gate = moduleOp->lookupSymbol<func::FuncOp>("hop");
  ASSERT_TRUE(gate);
  EXPECT_TRUE(gate.isPrivate());
  EXPECT_TRUE(gate.isExternal());
  ASSERT_EQ(gate.getNumArguments(), 3);
  EXPECT_TRUE(gate.getArgumentTypes()[0].isF64());
  EXPECT_TRUE(isa<qc::QubitType>(gate.getArgumentTypes()[1]));
  EXPECT_TRUE(isa<qc::QubitType>(gate.getArgumentTypes()[2]));
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("hop(0.125) q[1], q[0];"), std::string::npos);
  EXPECT_EQ(emitted->find("gate hop"), std::string::npos);
}

TEST(OpenQASM3EmissionTest, ValidatesExternalGateNames) {
  for (const auto* declarations : {
           "func.func private @a(!qc.qubit) attributes {mqt.source_name = "
           "\"pulse\"} "
           "func.func private @b(f64, !qc.qubit) attributes {mqt.source_name = "
           "\"pulse\"}",
           "func.func private @x(f64, !qc.qubit)",
           "func.func private @a(!qc.qubit) attributes {mqt.source_name = "
           "\"if\"}",
       }) {
    SCOPED_TRACE(declarations);
    MLIRContext context(emissionDialects());
    auto moduleOp = parseSourceString<ModuleOp>(
        std::string("module { ") + declarations +
            " func.func @main() attributes {mqt.entry_point} { return } }",
        &context);
    ASSERT_TRUE(moduleOp);
    EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
  }
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @x(!qc.qubit)
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.static 0 : !qc.qubit
      func.call @x(%q) : (!qc.qubit) -> ()
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest, RejectsOpaqueNameUsedByGeneratedGate) {
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @ecr(!qc.qubit)
    func.func @main() attributes {mqt.entry_point} {
      %a = qc.static 0 : !qc.qubit
      %b = qc.static 1 : !qc.qubit
      func.call @ecr(%a) : (!qc.qubit) -> ()
      qc.ecr %a, %b : !qc.qubit, !qc.qubit
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest, PreservesIndexCastBitPatterns) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<9> attributes {mqt.entry_point} {
      %byte = arith.constant -1 : i8
      %unsigned = arith.index_castui %byte : i8 to index
      %signed = arith.index_cast %byte : i8 to index
      %expectedUnsigned = arith.constant 255 : index
      %expectedSigned = arith.constant -1 : index
      %u = arith.cmpi eq, %unsigned, %expectedUnsigned : index
      %s = arith.cmpi eq, %signed, %expectedSigned : index
      %high = arith.constant -9223372036854775808 : i64
      %index = arith.index_castui %high : i64 to index
      %restored = arith.index_castui %index : index to i64
      %h = arith.cmpi eq, %restored, %high : i64
      %even = arith.constant 2 : index
      %unsignedBit = arith.index_castui %even : index to i1
      %signedBit = arith.index_cast %even : index to i1
      %true = arith.constant true
      %signedBool = arith.index_cast %true : i1 to index
      %unsignedBool = arith.index_castui %true : i1 to index
      %sb = arith.cmpi eq, %signedBool, %expectedSigned : index
      %oneIndex = arith.constant 1 : index
      %ub = arith.cmpi eq, %unsignedBool, %oneIndex : index
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<9>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %three = arith.constant 3 : index
      %four = arith.constant 4 : index
      cbit.store %u, %bits[%zero] : !cbit.reg<9>
      cbit.store %s, %bits[%one] : !cbit.reg<9>
      cbit.store %h, %bits[%two] : !cbit.reg<9>
      cbit.store %unsignedBit, %bits[%three] : !cbit.reg<9>
      cbit.store %signedBit, %bits[%four] : !cbit.reg<9>
      %five = arith.constant 5 : index
      %six = arith.constant 6 : index
      cbit.store %sb, %bits[%five] : !cbit.reg<9>
      cbit.store %ub, %bits[%six] : !cbit.reg<9>
      %negativeOdd = arith.constant -3 : index
      %negativeBit = arith.index_cast %negativeOdd : index to i1
      %highBit = arith.trunci %high : i64 to i1
      %seven = arith.constant 7 : index
      %eight = arith.constant 8 : index
      cbit.store %negativeBit, %bits[%seven] : !cbit.reg<9>
      cbit.store %highBit, %bits[%eight] : !cbit.reg<9>
      return %bits : !cbit.reg<9>
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto original = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored, "011100111");
}

TEST(OpenQASM3EmissionTest, PreservesOverflowingIndexArithmetic) {
  constexpr std::array fixtures{
      std::array{"addi", "9223372036854775807", "1", "-9223372036854775808"},
      std::array{"subi", "-9223372036854775808", "1", "9223372036854775807"},
      std::array{"muli", "-9223372036854775808", "-1", "-9223372036854775808"},
  };
  for (const auto& [operation, lhs, rhs, expected] : fixtures) {
    SCOPED_TRACE(operation);
    const auto source = std::string(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %q = qc.alloc : !qc.qubit
        %bits = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<64>
        %initial = arith.constant )mlir") +
                        lhs + R"mlir( : i64
        cbit.write %initial, %bits : i64, !cbit.reg<64>
        %read = cbit.read %bits : !cbit.reg<64> -> i64
        %lhs = arith.index_castui %read : i64 to index
        %rhs = arith.constant )mlir" +
                        rhs + R"mlir( : index
        %expected = arith.constant )mlir" +
                        expected + R"mlir( : index
        %result = arith.)mlir" +
                        operation + R"mlir( %lhs, %rhs : index
        %correct = arith.cmpi eq, %result, %expected : index
        scf.if %correct { qc.x %q : !qc.qubit }
        qc.dealloc %q : !qc.qubit
        return
      }
    })mlir";
    MLIRContext context(emissionDialects());
    auto original = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(original);
    auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    expectOneSample(*restored, "1", true);
  }
}

TEST(OpenQASM3EmissionTest, PreservesBoundsAcrossEmptyNestedIndexLoops) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit[4] q;
for int i in [0:3] {
  int last = 2 - i;
  for int j in [0:last] { x q[last - j]; }
}
output bit[4] result;
result = measure q;
)qasm";
  MLIRContext context;
  auto original = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  size_t loops = 0;
  restored->walk([&](scf::ForOp) { ++loops; });
  EXPECT_EQ(loops, 2);
  expectOneSample(*restored, "0101");
}

TEST(OpenQASM3EmissionTest, InlinesClassicalHelpersAndPreservesGates) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @flip(%q: !qc.qubit) attributes {mqt.unitary} {
      qc.x %q : !qc.qubit
      return
    }
    func.func private @helper(%q: !qc.qubit, %count: index) -> i1 {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      scf.for %i = %zero to %count step %one {
        qc.call @flip(%q) : !qc.qubit
      }
      %bit = qc.measure %q : !qc.qubit -> i1
      return %bit : i1
    }
    func.func private @wrapper(%q: !qc.qubit) {
      %three = arith.constant 3 : index
      %bit = func.call @helper(%q, %three) : (!qc.qubit, index) -> i1
      scf.if %bit {
        qc.reset %q : !qc.qubit
        qc.x %q : !qc.qubit
      }
      return
    }
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      func.call @wrapper(%q) : (!qc.qubit) -> ()
      %bit = qc.measure %q : !qc.qubit -> i1
      qc.dealloc %q : !qc.qubit
      return %bit : i1
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto original = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(original);
  prepareForOpenQASM(*original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("gate flip"), std::string::npos) << *emitted;
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  size_t loops = 0;
  restored->walk([&](scf::ForOp) { ++loops; });
  EXPECT_EQ(loops, 1);
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest, EmitsStrictPortableBellProgram) {
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(BELL, &context);
  ASSERT_TRUE(moduleOp);

  auto source = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(source));
  std::string streamedSource;
  llvm::raw_string_ostream stream(streamedSource);
  EXPECT_TRUE(
      succeeded(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3, stream)));
  stream.flush();
  EXPECT_EQ(streamedSource, *source);
  EXPECT_TRUE(source->starts_with("OPENQASM 3;\n"));
  EXPECT_NE(source->find("include \"stdgates.inc\";"), std::string::npos);
  EXPECT_NE(source->find("cx q[0], q[1];"), std::string::npos);
  EXPECT_NE(source->find("bit[2] c;"), std::string::npos);
  EXPECT_EQ(source->find("output "), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *source, openqasm::frontend::GatePolicy::Strict));
  EXPECT_TRUE(qc::translateOpenQASMToQC(*source, &context));
}

TEST(OpenQASM3EmissionTest, PreservesStandardControlledGates) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit[3] q;
ctrl @ x q[0], q[1];
ctrl @ y q[0], q[1];
ctrl @ z q[0], q[1];
ctrl @ h q[0], q[1];
ctrl @ p(0.2) q[0], q[1];
ctrl @ rx(0.2) q[0], q[1];
ctrl @ ry(0.2) q[0], q[1];
ctrl @ rz(0.2) q[0], q[1];
ctrl @ swap q[0], q[1], q[2];
ctrl(2) @ x q[0], q[1], q[2];
ctrl(2) @ z q[0], q[1], q[2];
)qasm";
  MLIRContext context;
  auto original = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  for (const auto* gate : {
           "cx q[0]",
           "cy q[0]",
           "cz q[0]",
           "ch q[0]",
           "cp(",
           "crx(",
           "cry(",
           "crz(",
           "cswap q[0], q[1], q[2]",
           "ccx q[0], q[1], q[2]",
       }) {
    EXPECT_NE(emitted->find(gate), std::string::npos) << gate << "\n"
                                                      << *emitted;
  }
  EXPECT_NE(emitted->find("ctrl(2) @ z"), std::string::npos);
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  PassManager manager(&context);
  manager.addPass(createQCToQCO());
  ASSERT_TRUE(succeeded(manager.run(*original)));
  ASSERT_TRUE(succeeded(manager.run(*restored)));
  auto packageOwner = llvm::cantFail(dd::Package::create(3));
  auto& package = *packageOwner;
  auto expected =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(*original), package);
  ASSERT_TRUE(succeeded(expected));
  const auto expectedMatrix = llvm::cantFail(dd::getMatrix(*expected, 3));
  auto actual =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(*restored), package);
  ASSERT_TRUE(succeeded(actual));
  const auto actualMatrix = llvm::cantFail(dd::getMatrix(*actual, 3));
  for (size_t row = 0; row < 8; ++row) {
    for (size_t column = 0; column < 8; ++column) {
      EXPECT_NEAR(
          std::abs(actualMatrix[row][column] - expectedMatrix[row][column]), 0.,
          1e-12);
    }
  }
}

TEST(OpenQASM3EmissionTest, ReusesInternalClassicalRegisterNames) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
qubit q;
bit scratch = measure q;
output bit result;
result = scratch;
)qasm";
  MLIRContext context;
  auto original = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("bit[1] scratch;"), std::string::npos) << *emitted;
  EXPECT_NE(emitted->find("output bit[1] result;"), std::string::npos)
      << *emitted;
  EXPECT_TRUE(qc::translateOpenQASMToQC(*emitted, &context));
}

TEST(OpenQASM3EmissionTest, NormalizesSliceImportExtensions) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
qubit[6] q;
x q[:-2:];
output bit[6] c;
c[0] = measure q[0:0];
c[1:1] = measure q[1];
c[2:] = measure q[2:];
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find(':'), std::string::npos);
  EXPECT_NE(emitted->find("c[0] = measure q[0];"), std::string::npos);
  EXPECT_NE(emitted->find("c[1] = measure q[1];"), std::string::npos);
  ASSERT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored);
  expectOneSample(*moduleOp, "101010");
  expectOneSample(*restored, "101010");
}

TEST(OpenQASM3EmissionTest, RoundTripsAffineAndOverlappingClassicalSlices) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
qubit[4] q;
for int i in [0:2] { x q[i:i+1]; }
bit[4] c = measure q;
for int i in [0:1] { c[i+1:i+2] = c[i:i+1]; }
bit[2] reversed = c[3:-1:2];
output bit result;
result = (c == "0111") && (reversed == "10");
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  ASSERT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored);
  expectOneSample(*moduleOp);
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest, RoundTripsClassicalArrayStorageAndCopies) {
  for (const auto* body : {
           R"qasm(array[int, 1] a = {1};
             for int i in [0:1] {
               bit result = 0;
               if (result) { x q; }
               result = 1;
             }
             if (a[0] == 1) { x q; })qasm",
           R"qasm(array[int, 4] a = {1, 2, 3, 4};
             x q; bit choice = measure q; reset q;
             int i = int(choice);
             a = a[i:] ++ a[:i-1];
             a[0:i+1:i+1] = a[1:1] ++ a[0:0];
             if (a[0] == 3 && a[2] == 2 && a[i] == 3 &&
                 a[-i] == 1 && sizeof(a[:i]) == 2) { x q; })qasm",
           R"qasm(array[int, 4] a = {1, 2, 3, 4};
             x q; bit choice = measure q; reset q;
             int i = int(choice);
             a[i:] = a[:2*i];
             a = a[3:-i:0];
             if (a[0] == 3 && a[1] == 2 && a[3] == 1) { x q; })qasm",
           R"qasm(array[int, 2, 4] a = {{1, 2, 3, 4}, {5, 6, 7, 8}};
             x q; bit choice = measure q; reset q;
             int i = int(choice);
             a[i] = a[i, i:] ++ a[i, :i-1];
             if (a[1, 0] == 6 && a[1, 3] == 5 && a[0, 0] == 1) { x q; })qasm",
           R"qasm(array[int, 4] a = {1, 2, 3, 4};
             array[int, 3] saved = a[:-1:1];
             a[1:] = a[:2];
             int digits = 0;
             for int x in saved { digits = 10 * digits + x; }
             if (digits == 432 && a[3] == 3) { x q; })qasm",
           R"qasm(array[int[8], 2, 3] a = {{1, -2, 3}, {-4, 5, -6}};
             array[int[8], 3] b = a[1];
             b = b[2:2] ++ b[:1];
             int sum = 0;
             for int x in b { sum += x; }
             if (sum == -5) { x q; })qasm",
           R"qasm(array[float, 2] a = {0.5, 1.5};
             array[bool, 2] flags = {true, false};
             float old = a[0];
             a[0] = 9.0;
             bool flag = flags[0];
             flags[0] = false;
             if (flag && !flags[0] && old == 0.5 && a[0] == 9.0) { x q; })qasm",
           R"qasm(array[int, 2, 0] empty = {{}, {}};
             array[int, 400, 400, 0] emptyTable;
             array[int, 400, 400, 0] emptyCopy = emptyTable[:, :, :];
             array[int, 0] row = empty[1];
             for int v in row { x q; }
             x q;)qasm",
           R"qasm(array[int, 60000] a;
             a[0] = 1; a[1] = 2;
             a[1:2] = a[0:1];
             if (a[1] == 1 && a[2] == 2) { x q; })qasm",
           R"qasm(array[int, 60000] a;
             a[0] = 1; a[1] = 2;
             a[0:1] = a[1:1] ++ a[0:0];
             if (a[0] == 2 && a[1] == 1) { x q; })qasm",
           R"qasm(array[int, 4] a;
             a[3] = 4;
             array[int, 3] b = {1, 2, 3};
             x q; bit choice = measure q; reset q;
             int i = int(choice);
             a[0:3] = b[i:2] ++ b[:i-1] ++ a[3:3];
             if (a[0] == 2 && a[1] == 3 && a[2] == 1 && a[3] == 4) { x q; })qasm",
           R"qasm(array[int, 20000, 3] a;
             a[0, 0] = 1; a[0, 1] = 2; a[0, 2] = 3;
             for int i in [0:1] { a[0] = a[0, 2:2] ++ a[0, 0:1]; }
             if (a[0, 0] == 2 && a[0, 2] == 1) { x q; })qasm",
       }) {
    SCOPED_TRACE(body);
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(
        std::string("OPENQASM 3.0; qubit q; output bit result; ") + body +
            "result = measure q;",
        &context);
    ASSERT_TRUE(moduleOp);
    prepareForOpenQASM(*moduleOp);
    auto source = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(source));
    auto restored = qc::translateOpenQASMToQC(*source, &context);
    ASSERT_TRUE(restored) << *source;
    ASSERT_TRUE(succeeded(verify(*restored)));
    expectOneSample(*restored);
  }
}

TEST(OpenQASM3EmissionTest, ArrayExportPreservesInputParameters) {
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(
      "OPENQASM 3.1; input float theta; array[float, 2] angles = {theta, 0.0}; "
      "qubit q; for float value in angles { U(value, 0, 0) q; } "
      "output bit result; result = measure q;",
      &context);
  ASSERT_TRUE(moduleOp);
  auto source = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(source));
  EXPECT_NE(source->find("input float[64] theta;"), std::string::npos);
  EXPECT_NE(source->find("array["), std::string::npos);
  auto restored = qc::translateOpenQASMToQC(*source, &context);
  ASSERT_TRUE(restored) << *source;
  EXPECT_TRUE(succeeded(verify(*restored)));
  auto entry = restored->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(entry);
  EXPECT_EQ(entry.getNumArguments(), 1U);
}

TEST(OpenQASM3EmissionTest, RejectsAssertingArrayCastBeforeFolding) {
  MLIRContext context(emissionDialects());
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
        func.func @main() -> index attributes {mqt.entry_point} {
          %zero = arith.constant 0 : index
          %memory = memref.alloca() : memref<2xi1>
          %dynamic = memref.cast %memory : memref<2xi1> to memref<?xi1>
          %narrow = memref.cast %dynamic : memref<?xi1> to memref<3xi1>
          %size = memref.dim %narrow, %zero : memref<3xi1>
          return %size : index
        }
      })mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& error) {
    diagnostic += error.str();
    return success();
  });
  PassManager manager(&context);
  manager.addPass(qc::createPrepareOpenQASMExport());
  EXPECT_TRUE(failed(manager.run(*program)));
  EXPECT_NE(diagnostic.find("array casts that assert shape or layout"),
            std::string::npos);
}

TEST(OpenQASM3EmissionTest, RejectsUnsupportedArrayStorage) {
  MLIRContext context(emissionDialects());
  for (const auto* type : {
           "memref<2xf32>",
           "memref<i64>",
           "memref<1x1x1x1x1x1x1x1xi64>",
           "memref<100001xi64>",
           "memref<400x400xi64>",
           "memref<60000xi64>",
       }) {
    SCOPED_TRACE(type);
    auto program = parseSourceString<ModuleOp>(
        std::string("module { func.func @main() -> (") + type + ", " + type +
            ") attributes {mqt.entry_point} { %a = memref.alloca() : " + type +
            " %b = memref.alloca() : " + type + " return %a, %b : " + type +
            ", " + type + " } }",
        &context);
    ASSERT_TRUE(program);
    std::string diagnostic;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& error) {
      diagnostic += error.str();
      return success();
    });
    EXPECT_TRUE(failed(qc::emitOpenQASM(*program, ProgramFormat::OpenQASM3)));
    EXPECT_NE(diagnostic.find("array storage"), std::string::npos);
  }
}

TEST(OpenQASM3EmissionTest, ExportsPackedSlicesWithEquivalentBounds) {
  MLIRContext context(emissionDialects());
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> i64 attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %bit = qc.measure %q : !qc.qubit -> i1
      %index = arith.index_castui %bit : i1 to index
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %n = arith.addi %index, %one : index
      %end = arith.muli %n, %two : index
      %a = memref.alloca() : memref<60000xi64>
      %scratch = memref.alloca() : memref<60000xi64>
      %value = arith.constant 37 : i64
      memref.store %value, %a[%zero] : memref<60000xi64>
      memref.store %value, %a[%one] : memref<60000xi64>
      %input = memref.subview %a[0] [%n] [1] : memref<60000xi64> to memref<?xi64, strided<[1]>>
      %first = memref.subview %scratch[0] [%n] [1] : memref<60000xi64> to memref<?xi64, strided<[1]>>
      %second = memref.subview %scratch[%n] [%n] [1] : memref<60000xi64> to memref<?xi64, strided<[1], offset: ?>>
      %packed = memref.subview %scratch[0] [%end] [1] : memref<60000xi64> to memref<?xi64, strided<[1]>>
      %dest = memref.subview %a[0] [%end] [1] : memref<60000xi64> to memref<?xi64, strided<[1]>>
      memref.copy %input, %first : memref<?xi64, strided<[1]>> to memref<?xi64, strided<[1]>>
      memref.copy %input, %second : memref<?xi64, strided<[1]>> to memref<?xi64, strided<[1], offset: ?>>
      memref.copy %packed, %dest : memref<?xi64, strided<[1]>> to memref<?xi64, strided<[1]>>
      %result = memref.load %a[%one] : memref<60000xi64>
      qc.dealloc %q : !qc.qubit
      return %result : i64
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  prepareForOpenQASM(*program);
  // Emission must express the packed copy as one assignment to stay within
  // the storage limit.
  EXPECT_TRUE(succeeded(qc::emitOpenQASM(*program, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest, KeepsSnapshotAcrossSourceWrites) {
  MLIRContext context(emissionDialects());
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @read(%a: memref<1xi1>) -> i1 {
      %zero = arith.constant 0 : index
      %value = memref.load %a[%zero] : memref<1xi1>
      return %value : i1
    }
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %yes = arith.constant true
      %no = arith.constant false
      %a = memref.alloca() : memref<2xi1>
      %saved = memref.alloca() : memref<2xi1>
      %q = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      memref.store %yes, %a[%zero] : memref<2xi1>
      memref.store %no, %a[%one] : memref<2xi1>
      memref.copy %a, %saved : memref<2xi1> to memref<2xi1>
      memref.store %no, %a[%zero] : memref<2xi1>
      memref.copy %saved, %a : memref<2xi1> to memref<2xi1>
      %view = memref.subview %a[0] [1] [1] : memref<2xi1> to memref<1xi1>
      %result = func.call @read(%view) : (memref<1xi1>) -> i1
      %tail = memref.subview %a[1] [1] [1] : memref<2xi1> to memref<1xi1, strided<[1], offset: 1>>
      memref.copy %tail, %view : memref<1xi1, strided<[1], offset: 1>> to memref<1xi1>
      memref.copy %view, %tail : memref<1xi1> to memref<1xi1, strided<[1], offset: 1>>
      %last = memref.load %a[%one] : memref<2xi1>
      %cleared = arith.xori %last, %yes : i1
      %correct = arith.andi %result, %cleared : i1
      scf.if %correct { qc.x %q : !qc.qubit }
      %measured = qc.measure %q : !qc.qubit -> i1
      cbit.store %measured, %bits[%zero] : !cbit.reg<1>
      qc.dealloc %q : !qc.qubit
      return %bits : !cbit.reg<1>
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  prepareForOpenQASM(*program);
  auto emitted = qc::emitOpenQASM(*program, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest, RoundTripsSwitchBreakContinueAndFallthrough) {
  constexpr auto fixtures =
      std::to_array<std::tuple<const char*, const char*, const char*>>({
          {"", "0", "6"},
          {"x seed[0];", "0", "7"},
          {"x seed[1];", "0", "309"},
          {"", "4294967296", "11"},
          {"", "-1", "11"},
      });
  for (auto [prepare, offset, expected] : fixtures) {
    SCOPED_TRACE(expected);
    const auto source = std::string("OPENQASM 3.1; qubit[2] seed; ") + prepare +
                        " bit[2] code = measure seed; "
                        "int selector = int(uint[2](code)) + " +
                        offset +
                        R"qasm(;
qubit q;
output bit result;
int accumulated = 0;
for int i in [0:2] {
  switch (selector) {
    case 0 { int local = 2; accumulated += local; continue; }
    case 1 { accumulated += 7; break; }
    case -1, 4294967296 { accumulated += 11; break; }
    default { accumulated += 3; }
  }
  accumulated += 100;
}
if (accumulated == )qasm" +
                        expected + R"qasm() { x q; }
result = measure q;
)qasm";
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    ASSERT_TRUE(openqasm::frontend::analyzeOpenQASM(
        *emitted, openqasm::frontend::GatePolicy::Strict));
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    ASSERT_TRUE(succeeded(verify(*restored)));
    expectOneSample(*moduleOp);
    expectOneSample(*restored);
  }
}

TEST(OpenQASM3EmissionTest, PreservesMeasurementOrderBeforeDelayedStore) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<1>
        attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %qubit = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "c"}
          : !cbit.reg<1>
      %measured = qc.measure %qubit : !qc.qubit -> i1
      qc.x %qubit : !qc.qubit
      cbit.store %measured, %bits[%zero] : !cbit.reg<1>
      qc.dealloc %qubit : !qc.qubit
      return %bits : !cbit.reg<1>
    }
  })mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  const auto measurement = emitted->find("c[0] = measure _mqt_q0;");
  const auto gate = emitted->find("x _mqt_q0;");
  ASSERT_NE(measurement, std::string::npos) << *emitted;
  ASSERT_NE(gate, std::string::npos) << *emitted;
  EXPECT_LT(measurement, gate);
  EXPECT_EQ(emitted->find("_mqt_b"), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, PreservesGroupedMeasurementRegisterAndBitOrder) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %q = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "result"}
          : !cbit.reg<2>
      qc.x %q : !qc.qubit
      %first = qc.measure %q : !qc.qubit -> i1
      qc.x %q : !qc.qubit
      %second = qc.measure %q : !qc.qubit -> i1
      cbit.store %first, %bits[%one] : !cbit.reg<2>
      cbit.store %second, %bits[%zero] : !cbit.reg<2>
      qc.dealloc %q : !qc.qubit
      return %bits : !cbit.reg<2>
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("bit[2] result;"), std::string::npos);
  EXPECT_EQ(emitted->find("_mqt_b"), std::string::npos) << *emitted;
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*moduleOp, "10");
  expectOneSample(*restored, "10");
}

TEST(OpenQASM3EmissionTest, KeepsTemporariesForConflictingMeasurementStores) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %q = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "result"}
          : !cbit.reg<2>
      qc.x %q : !qc.qubit
      %measured = qc.measure %q : !qc.qubit -> i1
      %prior = cbit.load %bits[%zero] : !cbit.reg<2>
      cbit.store %prior, %bits[%one] : !cbit.reg<2>
      cbit.store %measured, %bits[%zero] : !cbit.reg<2>
      qc.dealloc %q : !qc.qubit
      return %bits : !cbit.reg<2>
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("_mqt_b"), std::string::npos) << *emitted;
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*moduleOp, "01");
  expectOneSample(*restored, "01");
}

TEST(OpenQASM3EmissionTest, ReusesMeasurementBitForControlFlow) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %q = qc.alloc : !qc.qubit
      %other = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      qc.x %q : !qc.qubit
      %measured = qc.measure %q : !qc.qubit -> i1
      cbit.store %measured, %bits[%zero] : !cbit.reg<2>
      scf.if %measured { qc.x %other : !qc.qubit }
      %last = qc.measure %other : !qc.qubit -> i1
      cbit.store %last, %bits[%one] : !cbit.reg<2>
      qc.dealloc %q : !qc.qubit
      qc.dealloc %other : !qc.qubit
      return %bits : !cbit.reg<2>
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("_mqt_b"), std::string::npos) << *emitted;
  EXPECT_EQ(emitted->find("output "), std::string::npos) << *emitted;
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored, "11");
}

TEST(OpenQASM3EmissionTest, OmitsOnlyOverwrittenRegisterInitialization) {
  for (const auto mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    std::string source = R"mlir(module {
      func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %q = qc.static 0 : !qc.qubit
        %bits = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
            : !cbit.reg<2>
    )mlir";
    if (mode == 2) {
      source += R"mlir(
        %initial = cbit.load %bits[%one] : !cbit.reg<2>
        scf.if %initial { qc.x %q : !qc.qubit }
      )mlir";
    }
    source += R"mlir(
        %measured = qc.measure %q : !qc.qubit -> i1
        cbit.store %measured, %bits[%zero] : !cbit.reg<2>
        %assigned = cbit.load %bits[%zero] : !cbit.reg<2>
        scf.if %assigned { qc.x %q : !qc.qubit }
    )mlir";
    if (mode != 1) {
      source += "cbit.store %measured, %bits[%one] : !cbit.reg<2>";
    }
    source += "return %bits : !cbit.reg<2> } }";
    MLIRContext context(emissionDialects());
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    EXPECT_EQ(emitted->find("c = \"00\";") == std::string::npos, mode == 0)
        << *emitted;
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    expectOneSample(*restored, "00");
  }
}

TEST(OpenQASM3EmissionTest, InlinesAdjacentRegisterConditions) {
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(
      "OPENQASM 3; include \"stdgates.inc\"; bit[2] flag; bit[2] out; "
      "x $3; flag[0] = measure $0; flag[1] = measure $3; "
      "if (flag == 2) { x $4; } else { x $2; } "
      "out[0] = measure $4; out[1] = measure $2;",
      &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("output "), std::string::npos) << *emitted;
  EXPECT_EQ(emitted->find("_mqt_v"), std::string::npos) << *emitted;
  EXPECT_NE(emitted->find("flag == 2"), std::string::npos) << *emitted;
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored, "0110");
}

TEST(OpenQASM3EmissionTest, KeepsMeasuredSnapshotWhenRegisterEscapes) {
  for (const bool escapes : {false, true}) {
    SCOPED_TRACE(escapes);
    std::string source = R"mlir(module {
      func.func private @retain(!cbit.reg<1>)
      func.func private @mutate_retained()
      func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %q = qc.alloc : !qc.qubit
        %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
    )mlir";
    if (escapes) {
      source += "func.call @retain(%bits) : (!cbit.reg<1>) -> ()";
    }
    source += R"mlir(
        %measured = qc.measure %q : !qc.qubit -> i1
        cbit.store %measured, %bits[%zero] : !cbit.reg<1>
        func.call @mutate_retained() : () -> ()
        scf.if %measured { qc.x %q : !qc.qubit }
        qc.dealloc %q : !qc.qubit
        return %bits : !cbit.reg<1>
      }
    })mlir";
    MLIRContext context(emissionDialects());
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    auto function = moduleOp->lookupSymbol<func::FuncOp>("main");
    EXPECT_EQ(qc::findMeasurementStores(function).empty(), escapes);
  }
}

TEST(OpenQASM3EmissionTest, ReusesMeasurementAcrossOpaqueQuantumCalls) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @opaque_x(!qc.qubit) attributes {mqt.source_name = "x"}
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %q = qc.static 3 : !qc.qubit
      %other = qc.static 4 : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %measured = qc.measure %q : !qc.qubit -> i1
      cbit.store %measured, %bits[%zero] : !cbit.reg<1>
      scf.if %measured { func.call @opaque_x(%other) : (!qc.qubit) -> () }
      return %bits : !cbit.reg<1>
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("output "), std::string::npos) << *emitted;
  EXPECT_EQ(emitted->find("_mqt_b"), std::string::npos) << *emitted;
}

TEST(OpenQASM3EmissionTest, KeepsMeasuredSnapshotAcrossNestedWrites) {
  for (const bool nestedWrite : {false, true}) {
    SCOPED_TRACE(nestedWrite);
    std::string source = R"mlir(module {
      func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %false = arith.constant false
        %true = arith.constant true
        %q = qc.alloc : !qc.qubit
        %other = qc.alloc : !qc.qubit
        %bits = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "result"}
            : !cbit.reg<2>
        qc.x %q : !qc.qubit
        %measured = qc.measure %q : !qc.qubit -> i1
        cbit.store %measured, %bits[%zero] : !cbit.reg<2>
        %condition = arith.xori %measured, %false : i1
    )mlir";
    if (nestedWrite) {
      source += "scf.if %true {";
    }
    source += "cbit.store %false, %bits[%zero] : !cbit.reg<2>";
    if (nestedWrite) {
      source += '}';
    }
    source += R"mlir(
        scf.if %condition { qc.x %other : !qc.qubit }
        %last = qc.measure %other : !qc.qubit -> i1
        cbit.store %last, %bits[%one] : !cbit.reg<2>
        qc.dealloc %q : !qc.qubit
        qc.dealloc %other : !qc.qubit
        return %bits : !cbit.reg<2>
      }
    })mlir";
    MLIRContext context(emissionDialects());
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    EXPECT_NE(emitted->find("_mqt_b"), std::string::npos) << *emitted;
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    expectOneSample(*moduleOp, "10");
    expectOneSample(*restored, "10");
  }
}

TEST(OpenQASM3EmissionTest, PreservesStaleClassicalSnapshots) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %result = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<1>
      %index = arith.constant 0 : index
      %one = arith.constant 1 : i2
      %zero = arith.constant 0 : i2
      %bits = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "c"}
          : !cbit.reg<2>
      cbit.write %one, %bits : i2, !cbit.reg<2>
      %old = cbit.read %bits : !cbit.reg<2> -> i2
      cbit.write %zero, %bits : i2, !cbit.reg<2>
      %condition = arith.cmpi eq, %old, %one : i2
      scf.if %condition { qc.x %q : !qc.qubit }
      %measured = qc.measure %q : !qc.qubit -> i1
      cbit.store %measured, %result[%index] : !cbit.reg<1>
      qc.dealloc %q : !qc.qubit
      return %result : !cbit.reg<1>
    }
  })mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest, CanonicalizesFixedAnglesToPortableFloats) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
angle[8] theta = angle[8](pi / 2);
qubit q;
rx(theta) q;
output bit result;
result = measure q;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("angle"), std::string::npos);
  EXPECT_EQ(emitted->find("mqt.openqasm"), std::string::npos);
  EXPECT_NE(emitted->find("rx(1.5707963267948966)"), std::string::npos)
      << *emitted;
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, UsesCanonicalOutputTypes) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
output bit measured;
output bit[1] vector;
output bool flag;
output int signed_value;
output uint unsigned_value;
output float real;
qubit q;
measured = measure q;
vector[0] = measured;
flag = true;
signed_value = 1;
unsigned_value = 2;
real = 3.0;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  auto function = *moduleOp->getOps<func::FuncOp>().begin();
  ASSERT_EQ(function.getNumResults(), 6U);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("bit[1] measured;"), std::string::npos);
  EXPECT_NE(emitted->find("bit[1] vector;"), std::string::npos);
  EXPECT_NE(emitted->find("bool _mqt_out"), std::string::npos);
  EXPECT_NE(emitted->find("int _mqt_out"), std::string::npos);
  EXPECT_NE(emitted->find("float _mqt_out"), std::string::npos);
  EXPECT_EQ(emitted->find("output uint "), std::string::npos);
  EXPECT_TRUE(qc::translateOpenQASMToQC(*emitted, &context)) << *emitted;
}

TEST(OpenQASM3EmissionTest, RenamesOutputsThatCollideWithCompatibilityHelpers) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
output bit r;
qubit q;
r(0.5, 0.25) q;
r = measure q;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("gate r("), std::string::npos);
  EXPECT_NE(emitted->find("bit[1] _mqt_out0;"), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, EmitsStatementOnlyStructuredControl) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit condition = measure q;
int selector = 1;
if (condition) {
  for int i in [0:2] {
    x q;
  }
} else {
  y q;
}
while (condition) {
  z q;
}
switch (selector) {
  case 1 {
    h q;
  }
  default {
    sx q;
  }
}
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("if ("), std::string::npos);
  EXPECT_NE(emitted->find("for int "), std::string::npos);
  EXPECT_NE(emitted->find("while ("), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, RoundTripsRegisterComparisonInWhileCondition) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit[1] c = measure q;
while (c == 1) {
  c[0] = measure q;
}
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("while ("), std::string::npos) << *emitted;
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, EmitsRegisterComparisonsDirectly) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
        : !cbit.reg<3>
    %eq_read = cbit.read %c : !cbit.reg<3> -> i3
    %eq_rhs = arith.constant 5 : i3
    %eq = arith.cmpi eq, %eq_read, %eq_rhs : i3
    %ne_read = cbit.read %c : !cbit.reg<3> -> i3
    %ne_rhs = arith.constant 5 : i3
    %ne = arith.cmpi ne, %ne_read, %ne_rhs : i3
    %ult_read = cbit.read %c : !cbit.reg<3> -> i3
    %ult_rhs = arith.constant 5 : i3
    %ult = arith.cmpi ult, %ult_read, %ult_rhs : i3
    %ule_read = cbit.read %c : !cbit.reg<3> -> i3
    %ule_rhs = arith.constant 5 : i3
    %ule = arith.cmpi ule, %ule_read, %ule_rhs : i3
    %ugt_read = cbit.read %c : !cbit.reg<3> -> i3
    %ugt_rhs = arith.constant 5 : i3
    %ugt = arith.cmpi ugt, %ugt_read, %ugt_rhs : i3
    %uge_read = cbit.read %c : !cbit.reg<3> -> i3
    %uge_rhs = arith.constant 5 : i3
    %uge = arith.cmpi uge, %uge_read, %uge_rhs : i3
    %slt_read = cbit.read %c : !cbit.reg<3> -> i3
    %slt_rhs = arith.constant -3 : i3
    %slt = arith.cmpi slt, %slt_read, %slt_rhs : i3
    %sle_read = cbit.read %c : !cbit.reg<3> -> i3
    %sle_rhs = arith.constant -3 : i3
    %sle = arith.cmpi sle, %sle_read, %sle_rhs : i3
    %sgt_read = cbit.read %c : !cbit.reg<3> -> i3
    %sgt_rhs = arith.constant -3 : i3
    %sgt = arith.cmpi sgt, %sgt_read, %sgt_rhs : i3
    %sge_read = cbit.read %c : !cbit.reg<3> -> i3
    %sge_rhs = arith.constant -3 : i3
    %sge = arith.cmpi sge, %sge_read, %sge_rhs : i3
    scf.if %eq {
      qc.x %q : !qc.qubit
    }
    scf.if %ne {
      qc.x %q : !qc.qubit
    }
    scf.if %ult {
      qc.x %q : !qc.qubit
    }
    scf.if %ule {
      qc.x %q : !qc.qubit
    }
    scf.if %ugt {
      qc.x %q : !qc.qubit
    }
    scf.if %uge {
      qc.x %q : !qc.qubit
    }
    scf.if %slt {
      qc.x %q : !qc.qubit
    }
    scf.if %sle {
      qc.x %q : !qc.qubit
    }
    scf.if %sgt {
      qc.x %q : !qc.qubit
    }
    scf.if %sge {
      qc.x %q : !qc.qubit
    }
    return %c : !cbit.reg<3>
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, PreservesComparisonBeforeInterveningRegisterWrite) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
    %zero = arith.constant 0 : index
    %true = arith.constant true
    %q = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
        : !cbit.reg<3>
    %condition_read = cbit.read %c : !cbit.reg<3> -> i3
    %condition_rhs = arith.constant 0 : i3
    %condition = arith.cmpi eq, %condition_read, %condition_rhs : i3
    %false = arith.constant false
    %forwarded = arith.xori %condition, %false : i1
    cbit.store %true, %c[%zero] : !cbit.reg<3>
    scf.if %forwarded {
      qc.x %q : !qc.qubit
    }
    %measured = qc.measure %q : !qc.qubit -> i1
    cbit.store %measured, %c[%zero] : !cbit.reg<3>
    qc.dealloc %q : !qc.qubit
    return %c : !cbit.reg<3>
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored, "001");
}

TEST(OpenQASM3EmissionTest, EmitsFixedWidthRegisterExpressions) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
        : !cbit.reg<3>
    %value = cbit.read %c : !cbit.reg<3> -> i3
    %four = arith.constant 4 : i3
    %biased = arith.xori %value, %four : i3
    %one = arith.constant 1 : i3
    %distance = arith.andi %value, %one : i3
    %shifted = arith.shli %biased, %distance : i3
    cbit.write %shifted, %c : i3, !cbit.reg<3>
    %updated = cbit.read %c : !cbit.reg<3> -> i3
    %three = arith.constant 3 : i3
    %condition = arith.cmpi ult, %updated, %three : i3
    scf.if %condition {
      qc.x %q : !qc.qubit
    }
    return %c : !cbit.reg<3>
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, RejectsWideBitRegisterShiftDistance) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> !cbit.reg<65> attributes {mqt.entry_point} {
    %a = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "a"}
        : !cbit.reg<65>
    %b = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "b"}
        : !cbit.reg<65>
    %av = cbit.read %a : !cbit.reg<65> -> i65
    %bv = cbit.read %b : !cbit.reg<65> -> i65
    %shifted = arith.shli %av, %bv : i65
    cbit.write %shifted, %a : i65, !cbit.reg<65>
    return %a : !cbit.reg<65>
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest, RoundTripsExtendedBooleanShiftDistance) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> !cbit.reg<64> attributes {mqt.entry_point} {
    %zero = arith.constant 0 : index
    %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
        : !cbit.reg<64>
    %bit = cbit.load %c[%zero] : !cbit.reg<64>
    %distance = arith.extui %bit : i1 to i64
    %value = cbit.read %c : !cbit.reg<64> -> i64
    %shifted = arith.shli %value, %distance : i64
    cbit.write %shifted, %c : i64, !cbit.reg<64>
    return %c : !cbit.reg<64>
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(qc::translateOpenQASMToQC(*emitted, &context)) << *emitted;
}

TEST(OpenQASM3EmissionTest, EmitsScalarWidthOneRegisterWrites) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
    %true = arith.constant true
    %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
        : !cbit.reg<1>
    cbit.write %true, %c : i1, !cbit.reg<1>
    return %c : !cbit.reg<1>
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, RoundTripsWholeRegisterRotations) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
output bit[5] result;
result = "00111";
int[8] distance = -1;
result = rotl(result, distance);
result = rotr(result, 7);
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored, "11100");
}

TEST(OpenQASM3EmissionTest, RoundTripsWideBitVectorBuiltins) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
output bit[65] c;
c = 18446744073709551617;
int distance = int(bool(c));
c = rotl(c, distance);
c = rotr(c, 2);
output bit[64] count;
count = bit[64](uint[64](popcount(c)));
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("0x10000000000000001"), std::string::npos);
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  EXPECT_TRUE(succeeded(verify(*restored)));
  expectOneSample(*restored,
                  std::string(62, '0') + "1011" + std::string(63, '0'));
}

TEST(OpenQASM3EmissionTest, RejectsWideScalarIntegerExpressions) {
  constexpr auto expressions = std::to_array<llvm::StringLiteral>({
      R"mlir(%sum = arith.addi %value, %zero : i80
             %condition = arith.cmpi eq, %sum, %zero : i80)mlir",
      R"mlir(%condition = arith.cmpi slt, %value, %zero : i80)mlir",
      R"mlir(%narrow = arith.trunci %value : i80 to i64
             %zero64 = arith.constant 0 : i64
             %condition = arith.cmpi eq, %narrow, %zero64 : i64)mlir",
  });
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  for (const auto expression : expressions) {
    SCOPED_TRACE(expression.str());
    const auto source = R"mlir(module {
      func.func @main() -> i1 attributes {mqt.entry_point} {
        %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<80>
        %value = cbit.read %bits : !cbit.reg<80> -> i80
        %zero = arith.constant 0 : i80
    )mlir" + expression.str() +
                        R"mlir(
        return %condition : i1
      }
    })mlir";
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
  }
}

TEST(OpenQASM3EmissionTest, EmitsIndexArithmetic) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> index attributes {mqt.entry_point} {
      %one = arith.constant 1 : index
      %sum = arith.addi %one, %one : index
      return %sum : index
    }
  })mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(qc::translateOpenQASMToQC(*emitted, &context)) << *emitted;
}

TEST(OpenQASM3EmissionTest, EmitsNativeIndexSwitch) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %qubit = qc.alloc : !qc.qubit
    %index = arith.constant 1 : index
    scf.index_switch %index
    case 1 {
      qc.x %qubit : !qc.qubit
      scf.yield
    }
    default {
      qc.y %qubit : !qc.qubit
      scf.yield
    }
    qc.dealloc %qubit : !qc.qubit
    return
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(emitted->starts_with("OPENQASM 3.1;\n"));
  EXPECT_NE(emitted->find("switch (1)"), std::string::npos);
  EXPECT_NE(emitted->find("case 1 {"), std::string::npos);
  EXPECT_NE(emitted->find("default {"), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, EmitsCatalogHelpersUnderTheirNativeNames) {
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  const auto qubits = builder.allocQubitRegister(3);
  auto q0 = qubits[0];
  auto q1 = qubits[1];
  auto q2 = qubits[2];

  builder.sxdg(q0)
      .r(0.1, 0.2, q0)
      .u2(0.2, 0.3, q0)
      .u(0.1, 0.2, 0.3, q0)
      .iswap(q0, q1)
      .dcx(q0, q1)
      .ecr(q0, q1)
      .rxx(0.1, q0, q1)
      .ryy(0.2, q0, q1)
      .rzx(0.3, q0, q1)
      .rzz(0.4, q0, q1)
      .xx_plus_yy(0.5, 0.6, q0, q1)
      .xx_minus_yy(0.7, 0.8, q0, q1)
      .rccx(q0, q1, q2);
  builder.ctrl(q0, q1, [&](Value target) { builder.h(target).x(target); });
  builder.pow(0.5, q2, [&](Value target) { builder.z(target); });
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("inv @ sx"), std::string::npos);
  EXPECT_NE(emitted->find("_mqt_u(pi / 2,"), std::string::npos);
  EXPECT_NE(emitted->find("U("), std::string::npos);
  constexpr std::array helperNames{
      "r",   "iswap", "dcx",        "ecr",         "rxx",  "ryy",
      "rzx", "rzz",   "xx_plus_yy", "xx_minus_yy", "rccx",
  };
  for (const auto* const helper : helperNames) {
    const auto declaration = "gate " + std::string(helper);
    const auto prefixedDeclaration = "gate _mqt_" + std::string(helper);
    EXPECT_NE(emitted->find(declaration), std::string::npos) << helper;
    EXPECT_EQ(emitted->find(prefixedDeclaration), std::string::npos) << helper;
  }
  EXPECT_NE(emitted->find("gate _mqt_gate"), std::string::npos);
  EXPECT_NE(emitted->find("pow(0.5) @ z"), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;

  auto roundTripped = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(roundTripped);
  for (const auto* const helper : helperNames) {
    bool found = false;
    roundTripped->walk([&](Operation* operation) {
      if (operation->getName().getStringRef() ==
          ("qc." + std::string(helper))) {
        found = true;
      }
    });
    EXPECT_TRUE(found) << helper;
  }
}

TEST(OpenQASM3EmissionTest, ForwardsCompositeModifierParameters) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
gate pair(p0) q {
  inv @ rx(p0) q;
  z q;
}
qubit q;
float theta = 0.25;
inv @ pair(theta) q;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("gate pair(p0) q0"), std::string::npos);
  EXPECT_NE(emitted->find("inv @ pair("), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
  auto roundTripped = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(roundTripped);
  EXPECT_TRUE(roundTripped->lookupSymbol<func::FuncOp>("pair"));
}

TEST(OpenQASM3EmissionTest, CapturesFinalParametersInCompositeGates) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @rotate(%angle: f64, %q: !qc.qubit)
        attributes {mqt.unitary} {
      qc.rx(%angle) %q : !qc.qubit
      return
    }
    func.func @main() attributes {mqt.entry_point} {
      %control = qc.alloc : !qc.qubit
      %q = qc.alloc : !qc.qubit
      %one = arith.constant 1 : i64
      %six = arith.constant 6 : i64
      %value = arith.addi %one, %six : i64
      %tau = arith.constant 6.283185307179586 : f64
      %four = arith.constant 4.0 : f64
      %exponent = arith.addf %four, %four : f64
      qc.ctrl(%control) targets (%target = %q) {
        qc.inv(%inner = %target) {
          %bits = arith.andi %value, %one : i64
          %float = arith.uitofp %bits : i64 to f64
          %angle = arith.mulf %float, %tau : f64
          qc.call @rotate(%angle, %inner) : f64, !qc.qubit
          qc.h %inner : !qc.qubit
          qc.yield
        } : !qc.qubit
        qc.pow(%exponent) (%inner = %target) {
          qc.z %inner : !qc.qubit
          qc.yield
        } : !qc.qubit
        qc.yield
      } : {!qc.qubit}, {!qc.qubit}
      qc.dealloc %q : !qc.qubit
      qc.dealloc %control : !qc.qubit
      return
    }
  })mlir";
  auto registry = emissionDialects();
  func::registerInlinerExtension(registry);
  LLVM::registerInlinerInterface(registry);
  MLIRContext context(registry);
  auto original = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  for (auto function : restored->getOps<func::FuncOp>()) {
    if (mlir::mqt::isUnitaryFunction(function)) {
      function.walk([&](arith::AndIOp) {
        ADD_FAILURE() << "integer computation must precede the gate boundary\n"
                      << *emitted;
      });
    }
  }
  PassManager manager(&context);
  manager.addPass(createInlinerPass());
  manager.addPass(createCanonicalizerPass());
  manager.addPass(createQCToQCO());
  ASSERT_TRUE(succeeded(manager.run(*original)));
  ASSERT_TRUE(succeeded(manager.run(*restored)));
  auto packageOwner = llvm::cantFail(dd::Package::create(2));
  auto& package = *packageOwner;
  auto before =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(*original), package);
  auto after =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(*restored), package);
  ASSERT_TRUE(succeeded(before));
  ASSERT_TRUE(succeeded(after));
  const auto expected = llvm::cantFail(dd::getMatrix(*before, 2));
  const auto actual = llvm::cantFail(dd::getMatrix(*after, 2));
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      EXPECT_NEAR(std::abs(actual[row][column] - expected[row][column]), 0.,
                  1e-12);
    }
  }
}

TEST(OpenQASM3EmissionTest, PreservesGateNamesAcrossInternalCollisions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate main q { x q; }
gate _mqt_entry q { main q; }
gate _mqt_entry0 q { _mqt_entry q; }
gate _mqt_u q { _mqt_entry0 q; }
gate _mqt_u0 q { _mqt_u q; }
qubit q;
_mqt_u0 q;
U(0.4, -0.2, 0.7) q;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto roundTrip = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(roundTrip);
  ASSERT_TRUE(succeeded(verify(*roundTrip)));
  for (const auto* const name :
       {"main", "_mqt_entry", "_mqt_entry0", "_mqt_u", "_mqt_u0"}) {
    auto gate = roundTrip->lookupSymbol<func::FuncOp>(name);
    ASSERT_TRUE(gate) << name << "\n" << *emitted;
    EXPECT_NE(gate, mlir::mqt::getEntryPoint(*roundTrip));
  }
  PassManager manager(&context);
  manager.addPass(createQCToQCO());
  ASSERT_TRUE(succeeded(manager.run(*moduleOp)));
  ASSERT_TRUE(succeeded(manager.run(*roundTrip)));
  auto packageOwner = llvm::cantFail(dd::Package::create(1));
  auto& package = *packageOwner;
  auto before =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(*moduleOp), package);
  auto after =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(*roundTrip), package);
  ASSERT_TRUE(succeeded(before));
  ASSERT_TRUE(succeeded(after));
  const auto expected = llvm::cantFail(dd::getMatrix(*before, 1));
  const auto actual = llvm::cantFail(dd::getMatrix(*after, 1));
  for (size_t row = 0; row < 2; ++row) {
    for (size_t column = 0; column < 2; ++column) {
      EXPECT_NEAR(std::abs(actual[row][column] - expected[row][column]), 0.,
                  1e-12);
    }
  }
}

TEST(OpenQASM3EmissionTest, OrdersNestedGateFunctionsBeforeTheirCallers) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @outer(%theta: f64, %qubit: !qc.qubit)
        attributes {mqt.unitary} {
      qc.call @x(%theta, %qubit) : f64, !qc.qubit
      return
    }
    func.func @entry() attributes {mqt.entry_point} {
      %theta = arith.constant 0.25 : f64
      %qubit = qc.alloc : !qc.qubit
      qc.call @outer(%theta, %qubit) : f64, !qc.qubit
      qc.dealloc %qubit : !qc.qubit
      return
    }
    func.func private @x(%theta: f64, %qubit: !qc.qubit)
        attributes {mqt.unitary} {
      qc.rx(%theta) %qubit : !qc.qubit
      return
    }
  })mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  const auto inner = emitted->find("gate _mqt_gate0");
  const auto outer = emitted->find("gate outer");
  const auto call = emitted->find("outer(0.25)");
  ASSERT_NE(inner, std::string::npos) << *emitted;
  ASSERT_NE(outer, std::string::npos) << *emitted;
  ASSERT_NE(call, std::string::npos) << *emitted;
  EXPECT_LT(inner, outer);
  EXPECT_LT(outer, call);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, PreservesBoundedUnitaryLoopsThroughQCO) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate repeated(theta) q {
  for int i in [2:-1:0] {
    for int j in [0:1] {
      rx(theta) q;
      rx(float(i) / float(j + 2)) q;
    }
  }
}
gate wrapper(theta) q { repeated(theta) q; }
qubit q;
wrapper(0.25) q;
)qasm";
  MLIRContext context;
  auto original = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  const auto checkGateStructure = [](ModuleOp moduleOp) {
    for (const auto* const name : {"repeated", "wrapper"}) {
      auto gate = moduleOp.lookupSymbol<func::FuncOp>(name);
      ASSERT_TRUE(gate);
      EXPECT_TRUE(mlir::mqt::isUnitaryFunction(gate));
    }
    size_t loops = 0;
    moduleOp.walk([&](scf::ForOp) { ++loops; });
    EXPECT_EQ(loops, 2);
  };
  for (auto* ownedModule : {&original, &restored}) {
    auto moduleOp = **ownedModule;
    checkGateStructure(moduleOp);
    EXPECT_FALSE(
        mlir::mqt::getEntryPoint(moduleOp).getOps<qc::CallOp>().empty());
    PassManager manager(&context);
    manager.addPass(createQCToQCO());
    ASSERT_TRUE(succeeded(manager.run(moduleOp)));
    ASSERT_TRUE(succeeded(verify(moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
    checkGateStructure(moduleOp);
    auto packageOwner = llvm::cantFail(dd::Package::create(1));
    auto& package = *packageOwner;
    auto functionality =
        qco::buildFunctionality(mlir::mqt::getEntryPoint(moduleOp), package);
    ASSERT_TRUE(succeeded(functionality));
    const auto matrix = llvm::cantFail(dd::getMatrix(*functionality, 1));
    // The six iterations sum to RX(6 * 0.25 + 3 * (1/2 + 1/3)) = RX(4).
    for (size_t row = 0; row < 2; ++row) {
      for (size_t column = 0; column < 2; ++column) {
        const auto expected = row == column
                                  ? std::complex<double>{std::cos(2.), 0.}
                                  : std::complex<double>{0., -std::sin(2.)};
        EXPECT_NEAR(std::abs(matrix[row][column] - expected), 0., 1e-12);
      }
    }
    PassManager back(&context);
    back.addPass(createQCOToQC());
    ASSERT_TRUE(succeeded(back.run(moduleOp)));
    ASSERT_TRUE(succeeded(verify(moduleOp)));
    checkGateStructure(moduleOp);
    EXPECT_TRUE(
        succeeded(qc::emitOpenQASM(**ownedModule, ProgramFormat::OpenQASM3)));
  }
}

TEST(OpenQASM3EmissionTest, DoesNotInlineLoopBodiesIntoQuantumModifiers) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @looped(%q: !qc.qubit) attributes {mqt.unitary} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        qc.x %q : !qc.qubit
      }
      return
    }
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      qc.inv(%a = %q) {
        qc.call @looped(%a) : !qc.qubit
        qc.yield
      } : !qc.qubit
      qc.dealloc %q : !qc.qubit
      return
    }
  })mlir";
  for (const bool valueSemantics : {false, true}) {
    SCOPED_TRACE(valueSemantics);
    auto registry = emissionDialects();
    func::registerInlinerExtension(registry);
    MLIRContext context(registry);
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    if (valueSemantics) {
      PassManager conversion(&context);
      conversion.addPass(createQCToQCO());
      ASSERT_TRUE(succeeded(conversion.run(*moduleOp)));
    }
    PassManager manager(&context);
    manager.addPass(createInlinerPass());
    ASSERT_TRUE(succeeded(manager.run(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(moduleOp->lookupSymbol<func::FuncOp>("looped"));
  }
}

TEST(OpenQASM3EmissionTest, PreservesStructuredGateFunctions) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
gate repeated(theta) q {
  for int i in [0:2] { rx(theta) q; rx(float(i)) q; }
  while (false) { x q; }
}
gate wrapper(theta) q { repeated(theta) q; }
qubit q;
wrapper(0.5) q;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  const auto repeated = emitted->find("gate repeated");
  const auto wrapper = emitted->find("gate wrapper");
  ASSERT_NE(repeated, std::string::npos) << *emitted;
  ASSERT_NE(wrapper, std::string::npos) << *emitted;
  EXPECT_LT(repeated, wrapper);
  EXPECT_NE(emitted->find("for int ", repeated), std::string::npos);
  EXPECT_NE(emitted->find("while (false)", repeated), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
  auto roundTripped = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(roundTripped);
  EXPECT_TRUE(roundTripped->lookupSymbol<func::FuncOp>("repeated"));
  EXPECT_TRUE(roundTripped->lookupSymbol<func::FuncOp>("wrapper"));
}

TEST(OpenQASM3EmissionTest, OrdersLongReverseDeclaredGateGraph) {
  std::string source;
  llvm::raw_string_ostream stream(source);
  stream << "module {\n";
  for (size_t index = 0; index < 100; ++index) {
    stream << "func.func private @gate" << index << "(%qubit: !qc.qubit) {\n";
    if (index != 99) {
      stream << "func.call @gate" << index + 1
             << "(%qubit) : (!qc.qubit) -> ()\n";
    }
    stream << "return\n}\n";
  }
  stream << "func.func @entry() attributes {mqt.entry_point} {\n"
            "%qubit = qc.alloc : !qc.qubit\n"
            "func.call @gate0(%qubit) : (!qc.qubit) -> ()\n"
            "qc.dealloc %qubit : !qc.qubit\n"
            "return\n}\n}\n";
  stream.flush();
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto repeated = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(repeated));
  EXPECT_EQ(*emitted, *repeated);
  auto roundTripped = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(roundTripped) << *emitted;
  EXPECT_TRUE(succeeded(verify(*roundTripped)));
  EXPECT_EQ(std::distance(roundTripped->getOps<func::FuncOp>().begin(),
                          roundTripped->getOps<func::FuncOp>().end()),
            101);
  size_t calls = 0;
  roundTripped->walk([&](qc::CallOp) { ++calls; });
  EXPECT_EQ(calls, 100);
}

TEST(OpenQASM3EmissionTest, DropsUnreachableGateFunctions) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @unused(%qubit: !qc.qubit) attributes {mqt.unitary} {
      qc.x %qubit : !qc.qubit
      return
    }
    func.func @entry() attributes {mqt.entry_point} { return }
  })mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("gate unused"), std::string::npos) << *emitted;
}

TEST(OpenQASM3EmissionTest, InlinesNonGateBodies) {
  constexpr std::array sources{
      llvm::StringLiteral{R"mlir(module {
        func.func private @partly_dynamic(%values: memref<?x1xi1>) -> i1 {
          %zero = arith.constant 0 : index
          %value = memref.load %values[%zero, %zero] : memref<?x1xi1>
          return %value : i1
        }
        func.func @main() attributes {mqt.entry_point} {
          %zero = arith.constant 0 : index
          %true = arith.constant true
          %values = memref.alloca() : memref<1x1xi1>
          memref.store %true, %values[%zero, %zero] : memref<1x1xi1>
          %view = memref.cast %values : memref<1x1xi1> to memref<?x1xi1>
          %value = func.call @partly_dynamic(%view) : (memref<?x1xi1>) -> i1
          %qubit = qc.alloc : !qc.qubit
          scf.if %value { qc.x %qubit : !qc.qubit }
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
      llvm::StringLiteral{R"mlir(module {
        func.func private @condition_effect(%qubit: !qc.qubit) {
          scf.while : () -> () {
            qc.x %qubit : !qc.qubit
            %false = arith.constant false
            scf.condition(%false)
          } do { scf.yield }
          return
        }
        func.func @main() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          func.call @condition_effect(%qubit) : (!qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
      llvm::StringLiteral{R"mlir(module {
        func.func private @dynamic(%qubit: !qc.qubit) {
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %upper = arith.addi %one, %one : index
          scf.for %i = %zero to %upper step %one {
            qc.x %qubit : !qc.qubit
          }
          return
        }
        func.func @main() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          func.call @dynamic(%qubit) : (!qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
      llvm::StringLiteral{R"mlir(module {
        func.func private @integer_parameter(%value: f64, %qubit: !qc.qubit) {
          %integer = arith.fptoui %value : f64 to i64
          %one = arith.constant 1 : i64
          %bit = arith.andi %integer, %one : i64
          %float = arith.uitofp %bit : i64 to f64
          %pi = arith.constant 3.141592653589793 : f64
          %angle = arith.mulf %float, %pi : f64
          qc.rx(%angle) %qubit : !qc.qubit
          return
        }
        func.func @main() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          %four = arith.constant 4.0 : f64
          %five = arith.constant 5.0 : f64
          %value = arith.addf %four, %five : f64
          func.call @integer_parameter(%value, %qubit) : (f64, !qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
      llvm::StringLiteral{R"mlir(module {
        func.func private @power(%exponent: f64, %qubit: !qc.qubit) {
          qc.pow(%exponent) (%target = %qubit) {
            qc.x %target : !qc.qubit
            qc.yield
          } : !qc.qubit
          return
        }
        func.func @main() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          %exponent = arith.constant 9.0 : f64
          func.call @power(%exponent, %qubit) : (f64, !qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
      llvm::StringLiteral{R"mlir(module {
        func.func private @multiply(%left: f64, %right: f64, %qubit: !qc.qubit) {
          %angle = arith.mulf %left, %right : f64
          qc.rx(%angle) %qubit : !qc.qubit
          return
        }
        func.func @main() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          %left = arith.constant 3.141592653589793 : f64
          %right = arith.constant 1.0 : f64
          func.call @multiply(%left, %right, %qubit) : (f64, f64, !qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
  };
  constexpr std::array expected{"1", "1", "0", "1", "1", "1"};
  for (size_t index = 0; index < sources.size(); ++index) {
    SCOPED_TRACE(index);
    MLIRContext context(emissionDialects());
    auto original = parseSourceString<ModuleOp>(sources[index], &context);
    ASSERT_TRUE(original);
    OwningOpRef<ModuleOp> prepared(original->clone());
    prepareForOpenQASM(*prepared);
    auto emitted = qc::emitOpenQASM(*prepared, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    expectOneSample(*restored, expected[index], true);
    for (auto function : original->getOps<func::FuncOp>()) {
      if (function.getName() != "main") {
        function.setNoInline(true);
      }
    }
    prepareForOpenQASM(*original);
    EXPECT_TRUE(failed(qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3)));
  }
}

TEST(OpenQASM3EmissionTest, RejectsInvalidGateFunctions) {
  constexpr std::array sources{
      llvm::StringLiteral{R"mlir(module {
        func.func private @left(%qubit: !qc.qubit) {
          func.call @right(%qubit) : (!qc.qubit) -> ()
          return
        }
        func.func @entry() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          func.call @left(%qubit) : (!qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
        func.func private @right(%qubit: !qc.qubit) {
          func.call @left(%qubit) : (!qc.qubit) -> ()
          return
        }
      })mlir"},
      llvm::StringLiteral{R"mlir(module {
        func.func private @invalid(%qubit: !qc.qubit) attributes {no_inline} {
          %true = arith.constant true
          %angle = arith.sitofp %true : i1 to f64
          qc.rx(%angle) %qubit : !qc.qubit
          return
        }
        func.func @entry() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          func.call @invalid(%qubit) : (!qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
      llvm::StringLiteral{R"mlir(module {
        func.func private @pair(%left: !qc.qubit, %right: !qc.qubit) {
          qc.swap %left, %right : !qc.qubit, !qc.qubit
          return
        }
        func.func @entry() attributes {mqt.entry_point} {
          %qubit = qc.alloc : !qc.qubit
          func.call @pair(%qubit, %qubit) : (!qc.qubit, !qc.qubit) -> ()
          qc.dealloc %qubit : !qc.qubit
          return
        }
      })mlir"},
  };
  for (const auto source : sources) {
    DialectRegistry registry = emissionDialects();
    MLIRContext context(registry);
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
  }
}

TEST(OpenQASM3EmissionTest, EmitsSignedBooleanAndFloatingExpressions) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> (i64, i1, f64, f64, i1, f64, i1, i1)
      attributes {mqt.entry_point} {
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %sum = arith.addi %one, %two : i64
    %signed = arith.divsi %sum, %two : i64
    %comparison = arith.cmpi sge, %sum, %two : i64
    %angle = arith.constant 0.25 : f64
    %negated = arith.negf %angle : f64
    %magnitude = math.absf %negated : f64
    %sine = math.sin %negated : f64
    %remainder = arith.remf %angle, %sine : f64
    %converted = arith.fptosi %sine : f64 to i64
    %zero = arith.constant 0 : i64
    %nonzero = arith.cmpi ne, %converted, %zero : i64
    %half = arith.addf %angle, %angle : f64
    %negativeHalf = arith.negf %half : f64
    %unsignedBit = arith.fptoui %half : f64 to i1
    %signedBit = arith.fptosi %negativeHalf : f64 to i1
    return %signed, %comparison, %sine, %remainder, %nonzero, %magnitude,
           %unsignedBit, %signedBit : i64, i1, f64, f64, i1, f64, i1, i1
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("sin("), std::string::npos);
  EXPECT_NE(emitted->find("mod(0.25,"), std::string::npos);
  EXPECT_NE(emitted->find("int[64]("), std::string::npos) << *emitted;
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  PassManager manager(&context);
  manager.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(manager.run(*restored)));
  auto entry = restored->lookupSymbol<func::FuncOp>("main");
  auto returned = cast<func::ReturnOp>(entry.getBody().front().getTerminator());
  for (auto bit : returned.getOperands().take_back(2)) {
    APInt result;
    ASSERT_TRUE(matchPattern(bit, m_ConstantInt(&result)));
    EXPECT_TRUE(result.isZero());
  }
  APFloat magnitude(0.);
  ASSERT_TRUE(
      matchPattern(returned.getOperand(5), m_ConstantFloat(&magnitude)));
  EXPECT_EQ(magnitude.convertToDouble(), 0.25);
}

TEST(OpenQASM3EmissionTest, EmitsFloatingRemainderAsStrictOpenQASMMod) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> f64 attributes {mqt.entry_point} {
    %lhs = arith.constant 5.5 : f64
    %rhs = arith.constant 2.0 : f64
    %remainder = arith.remf %lhs, %rhs : f64
    return %remainder : f64
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("mod(5.5, 2.0)"), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, EmitsSignedAndFloatingComparisonFamilies) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> (i1, i1, i1, i1, i1, i1,
                        i1, i1, i1, i1, i1, i1, f64)
      attributes {mqt.entry_point} {
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %one_float = arith.sitofp %one : i64 to f64
    %two_float = arith.constant 2.0 : f64
    %ieq = arith.cmpi eq, %one, %two : i64
    %ine = arith.cmpi ne, %one, %two : i64
    %ilt = arith.cmpi slt, %one, %two : i64
    %ile = arith.cmpi sle, %one, %two : i64
    %igt = arith.cmpi sgt, %one, %two : i64
    %ige = arith.cmpi sge, %one, %two : i64
    %feq = arith.cmpf oeq, %one_float, %two_float : f64
    %fne = arith.cmpf une, %one_float, %two_float : f64
    %flt = arith.cmpf olt, %one_float, %two_float : f64
    %fle = arith.cmpf ole, %one_float, %two_float : f64
    %fgt = arith.cmpf ogt, %one_float, %two_float : f64
    %fge = arith.cmpf oge, %one_float, %two_float : f64
    return %ieq, %ine, %ilt, %ile, %igt, %ige,
           %feq, %fne, %flt, %fle, %fgt, %fge, %one_float
        : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, f64
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("int[64]("), std::string::npos) << *emitted;
}

TEST(OpenQASM3EmissionTest, EmitsCanonicalConstantRangeBoundaries) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %qubit = qc.alloc : !qc.qubit
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %five = arith.constant 5 : index
    scf.for %i = %zero to %five step %two {
      qc.x %qubit : !qc.qubit
    }
    scf.for %i = %one to %zero step %one {
      qc.y %qubit : !qc.qubit
    }
    scf.index_switch %zero
    default {
      qc.z %qubit : !qc.qubit
      scf.yield
    }
    qc.dealloc %qubit : !qc.qubit
    return
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("in [0:2:4]"), std::string::npos);
  EXPECT_EQ(emitted->find("y _mqt_q0;"), std::string::npos);
  EXPECT_EQ(emitted->find("switch ("), std::string::npos);
  EXPECT_NE(emitted->find("z _mqt_q0;"), std::string::npos);
}

TEST(OpenQASM3EmissionTest, RoundTripsNestedDynamicBoundsAndCarriedScalars) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %a = arith.constant -3 : i64
      %b = arith.constant -7 : i64
      %zeroInt = arith.constant 0 : i64
      %zeroFloat = arith.constant 0.0 : f64
      %qubit = qc.alloc : !qc.qubit
      %result:2 = scf.for %i = %zero to %two step %one
          iter_args(%x = %a, %y = %b) -> (i64, i64) {
        %upper = arith.shli %one, %i : index
        %inner:2 = scf.for %j = %zero to %upper step %one
            iter_args(%u = %x, %v = %y) -> (i64, i64) {
          %negative = arith.cmpi slt, %u, %zeroInt : i64
          %floating = arith.sitofp %u : i64 to f64
          %negativeFloat = arith.cmpf olt, %floating, %zeroFloat : f64
          %both = arith.andi %negative, %negativeFloat : i1
          scf.if %both {} else { qc.x %qubit : !qc.qubit }
          scf.yield %v, %u : i64, i64
        }
        scf.yield %inner#0, %inner#1 : i64, i64
      }
      %first = arith.cmpi eq, %result#0, %b : i64
      %second = arith.cmpi eq, %result#1, %a : i64
      %correct = arith.andi %first, %second : i1
      scf.if %correct {
        qc.x %qubit : !qc.qubit
      }
      qc.dealloc %qubit : !qc.qubit
      return
    }
  })mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find(" << "), std::string::npos) << *emitted;
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  ASSERT_TRUE(succeeded(verify(*restored)));
  EXPECT_TRUE(succeeded(qc::emitOpenQASM(*restored, ProgramFormat::OpenQASM3)));
  expectOneSample(*restored, "1", true);
}

TEST(OpenQASM3EmissionTest, PreservesDynamicRangeBoundaries) {
  const auto fixtures = std::to_array<std::array<const char*, 5>>({
      {"0", "5", "2", "3", "index"},
      {"-3", "2", "2", "3", "index"},
      {"3", "3", "1", "0", "index"},
      {"3", "-1", "1", "0", "index"},
      {"-9223372036854775808", "-9223372036854775808", "1", "0", "index"},
      {"-9223372036854775808", "-9223372036854775805", "1", "3", "index"},
      {"9223372036854775804", "9223372036854775807", "1", "3", "index"},
      {"-3", "2", "2", "3", "i8"},
      {"-3", "2", "2", "3", "i64"},
  });
  for (const auto& [lower, upper, step, iterations, type] : fixtures) {
    SCOPED_TRACE(lower);
    SCOPED_TRACE(upper);
    const auto source =
        std::string(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %lower = arith.constant )mlir") +
        lower + " : " + type + R"mlir(
        %upper = arith.constant )mlir" +
        upper + " : " + type + R"mlir(
        %zero_bound = arith.constant 0 : )mlir" +
        type + R"mlir(
        %start = arith.addi %lower, %zero_bound : )mlir" +
        type + R"mlir(
        %stop = arith.addi %upper, %zero_bound : )mlir" +
        type + R"mlir(
        %step = arith.constant )mlir" +
        step + " : " + type + R"mlir(
        %zero = arith.constant 0 : i64
        %one = arith.constant 1 : i64
        %expected = arith.constant )mlir" +
        iterations + R"mlir( : i64
        %qubit = qc.alloc : !qc.qubit
        %count = scf.for %i = %start to %stop step %step
            iter_args(%n = %zero) -> i64)mlir" +
        (std::string(type) == "index" ? "" : " : " + std::string(type)) +
        R"mlir( {
          %next = arith.addi %n, %one : i64
          scf.yield %next : i64
        }
        %correct = arith.cmpi eq, %count, %expected : i64
        scf.if %correct {
          qc.x %qubit : !qc.qubit
        }
        qc.dealloc %qubit : !qc.qubit
        return
      }
    })mlir";
    DialectRegistry registry = emissionDialects();
    MLIRContext context(registry);
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);

    auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

    ASSERT_TRUE(succeeded(emitted));
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    expectOneSample(*restored, "1", true);
  }
}

TEST(OpenQASM3EmissionTest, SnapshotsDynamicBoundsBeforeClassicalWrites) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %three = arith.constant 3 : i2
      %empty = arith.constant 0 : i2
      %qubit = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      %result = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      cbit.write %three, %bits : i2, !cbit.reg<2>
      %read = cbit.read %bits : !cbit.reg<2> -> i2
      %wide = arith.extui %read : i2 to i64
      %upper = arith.index_cast %wide : i64 to index
      %count = scf.for %i = %zero to %upper step %one
          iter_args(%n = %zero) -> index {
        cbit.write %empty, %bits : i2, !cbit.reg<2>
        %next = arith.addi %n, %one : index
        scf.yield %next : index
      }
      %expected = arith.constant 3 : index
      %correct = arith.cmpi eq, %count, %expected : index
      scf.if %correct { qc.x %qubit : !qc.qubit }
      %measured = qc.measure %qubit : !qc.qubit -> i1
      cbit.store %measured, %result[%zero] : !cbit.reg<1>
      qc.dealloc %qubit : !qc.qubit
      return %result : !cbit.reg<1>
    }
  })mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest,
     RoundTripsSignedInclusiveRangesWithoutWideIntegers) {
  const auto fixtures = std::to_array<std::array<const char*, 4>>({
      {"0", "4", "2", "3"},
      {"-2", "2", "3", "2"},
      {"3", "1", "1", "0"},
      {"9223372036854775805", "9223372036854775807", "2", "2"},
      {"9223372036854775807", "9223372036854775807", "1", "1"},
      {"-9223372036854775808", "-9223372036854775806", "2", "2"},
      {"-9223372036854775808", "1", "9223372036854775807", "2"},
      {"9223372036854775807", "-9223372036854775808", "1", "0"},
  });
  for (const auto& [start, stop, step, iterations] : fixtures) {
    const auto source = std::string(R"qasm(OPENQASM 3.1;
      include "stdgates.inc";
      qubit q;
      output bit result;
      int start = )qasm") +
                        start + R"qasm(;
      int stop = )qasm" +
                        stop + R"qasm(;
      bit choose = measure q;
      if (choose) { start = 0; }
      int count = 0;
      for int i in [start:)qasm" +
                        step + R"qasm(:stop] {
        count += 1;
        start = 0;
        stop = 0;
      }
      if (count == )qasm" +
                        iterations + R"qasm() { x q; }
      result = measure q;
    )qasm";
    SCOPED_TRACE(source);
    MLIRContext context;
    auto moduleOp = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    moduleOp->walk([&](Operation* operation) {
      for (auto type : operation->getResultTypes()) {
        if (auto integer = dyn_cast<IntegerType>(type)) {
          EXPECT_LE(integer.getWidth(), 64U);
        }
      }
    });

    auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

    ASSERT_TRUE(succeeded(emitted));
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    EXPECT_TRUE(
        succeeded(qc::emitOpenQASM(*restored, ProgramFormat::OpenQASM3)));
    expectOneSample(*restored);
  }
}

TEST(OpenQASM3EmissionTest, PreservesManyLoopCarriedParameters) {
  std::string input = R"mlir(module {
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %pi = arith.constant 3.141592653589793 : f64
      %q = qc.alloc : !qc.qubit
      qc.h %q : !qc.qubit
  )mlir";
  for (size_t i = 0; i < 96; ++i) {
    input += "%r" + std::to_string(i) +
             R"mlir( = scf.for %i = %zero to %one step %one
        iter_args(%angle = %pi) -> f64 {
      qc.p(%angle) %q : !qc.qubit
      scf.yield %angle : f64
    }
    )mlir";
  }
  input += R"mlir(qc.h %q : !qc.qubit
    %bit = qc.measure %q : !qc.qubit -> i1
    qc.dealloc %q : !qc.qubit
    return %bit : i1
  } })mlir";
  MLIRContext context(emissionDialects());
  auto original = parseSourceString<ModuleOp>(input, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored);
  expectOneSample(*restored, "0");
}

TEST(OpenQASM3EmissionTest, PreservesIndexedLogicalQubitLoops) {
  constexpr llvm::StringLiteral input = R"qasm(OPENQASM 3.1;
    include "stdgates.inc";
    qubit[8] q;
    output bit[8] c;
    for int i in [0:7] { x q[i]; }
    c = measure q;
  )qasm";
  MLIRContext context;
  auto original = qc::translateOpenQASMToQC(input, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("for int "), std::string::npos);
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored, "11111111");
}

TEST(OpenQASM3EmissionTest, RejectsPhysicalReferenceArrays) {
  constexpr llvm::StringLiteral input = R"mlir(module {
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %refs = memref.alloca() : memref<2x!qc.qubit>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %true = arith.constant true
      %a = qc.static 7 : !qc.qubit
      %b = qc.static 19 : !qc.qubit
      memref.store %a, %refs[%zero] : memref<2x!qc.qubit>
      memref.store %b, %refs[%one] : memref<2x!qc.qubit>
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      scf.for %i = %zero to %two step %one {
        %q = memref.load %refs[%i] : memref<2x!qc.qubit>
        qc.x %q : !qc.qubit
        %bit = qc.measure %q : !qc.qubit -> i1
        %flipped = arith.andi %bit, %true : i1
        cbit.store %flipped, %bits[%i] : !cbit.reg<2>
        qc.reset %q : !qc.qubit
      }
      return %bits : !cbit.reg<2>
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto original = parseSourceString<ModuleOp>(input, &context);
  ASSERT_TRUE(original);
  std::string output = "unchanged";
  llvm::raw_string_ostream stream(output);
  EXPECT_TRUE(
      failed(qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3, stream)));
  EXPECT_EQ(output, "unchanged");
}

TEST(OpenQASM3EmissionTest, PreservesControlledGatesAndAngleTables) {
  constexpr llvm::StringLiteral input = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %refs = memref.alloc() : memref<2x!qc.qubit>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %four = arith.constant 4 : index
      %angles = arith.constant dense<[1.5707963267948966, 1.5707963267948966, 0.0, 0.0]> : tensor<4xf64>
      %control = memref.load %refs[%zero] : memref<2x!qc.qubit>
      %target = memref.load %refs[%one] : memref<2x!qc.qubit>
      %alias = memref.load %refs[%one] : memref<2x!qc.qubit>
      qc.barrier %target, %control, %alias : !qc.qubit, !qc.qubit, !qc.qubit
      scf.for %i = %zero to %four step %one {
        %angle = tensor.extract %angles[%i] : tensor<4xf64>
        qc.ctrl(%control) targets (%q = %target) {
          qc.p(%angle) %q : !qc.qubit
          qc.yield
        } : {!qc.qubit}, {!qc.qubit}
      }
      memref.dealloc %refs : memref<2x!qc.qubit>
      return
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto original = parseSourceString<ModuleOp>(input, &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_TRUE(emitted->starts_with("OPENQASM 3.1;\n"));
  EXPECT_NE(emitted->find("barrier _mqt_q0[1], _mqt_q0[0];"),
            std::string::npos);
  EXPECT_NE(emitted->find("for int "), std::string::npos);
  EXPECT_EQ(emitted->find("array["), std::string::npos);
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  PassManager manager(&context);
  manager.addPass(createQCToQCO());
  ASSERT_TRUE(succeeded(manager.run(*restored)));
  auto packageOwner = llvm::cantFail(dd::Package::create(2));
  auto& package = *packageOwner;
  auto functionality = qco::buildFunctionality(
      restored->lookupSymbol<func::FuncOp>("main"), package);
  ASSERT_TRUE(succeeded(functionality));
  const auto matrix = llvm::cantFail(dd::getMatrix(*functionality, 2));
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      const auto expected = row != column ? 0.0 : row == 3 ? -1.0 : 1.0;
      EXPECT_NEAR(std::abs(matrix[row][column] - expected), 0., 1e-12);
    }
  }
}

TEST(OpenQASM3EmissionTest, RoundTripsDenseBooleanInputLookups) {
  MLIRContext context(emissionDialects());
  context.loadAllAvailableDialects();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %bits = arith.constant dense<[false, true]> : tensor<2xi1>
      %q = qc.alloc : !qc.qubit
      %result = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      scf.for %index = %zero to %two step %one {
        %bit = tensor.extract %bits[%index] : tensor<2xi1>
        scf.if %bit { qc.x %q : !qc.qubit }
      }
      %measured = qc.measure %q : !qc.qubit -> i1
      cbit.store %measured, %result[%zero] : !cbit.reg<1>
      qc.dealloc %q : !qc.qubit
      return %result : !cbit.reg<1>
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto source = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(source));
  auto restored = qc::translateOpenQASMToQC(*source, &context);
  ASSERT_TRUE(restored);
  expectOneSample(*restored);
}

TEST(OpenQASM3EmissionTest, EmitsLargeConstantTables) {
  MLIRContext context(emissionDialects());
  context.loadAllAvailableDialects();
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  std::vector<double> values(65538);
  std::iota(values.begin(), values.end(), 0.);
  auto type = RankedTensorType::get({static_cast<int64_t>(values.size())},
                                    builder.getF64Type());
  auto table = arith::ConstantOp::create(
      builder, DenseElementsAttr::get(type, ArrayRef<double>(values)));
  auto qubit = builder.allocQubit();
  builder.scfFor(0, 1, 1, [&](Value index) {
    auto angle = tensor::ExtractOp::create(builder, table, ValueRange{index});
    builder.rx(angle, qubit);
  });
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  auto output = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(output));
  EXPECT_LT(output->size(), values.size() * 64);
}

TEST(OpenQASM3EmissionTest, EmitsPhysicalQubitOperations) {
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto qubit = builder.staticQubit(7);
  builder.h(qubit).reset(qubit).barrier(qubit);
  std::ignore = builder.measure(qubit);
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("h $7;"), std::string::npos);
  EXPECT_NE(emitted->find("reset $7;"), std::string::npos);
  EXPECT_NE(emitted->find("barrier $7;"), std::string::npos);
  EXPECT_NE(emitted->find("measure $7;"), std::string::npos);
}

TEST(OpenQASM3EmissionTest, ReusesClassicalRegisterNamesForOutputs) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> (!cbit.reg<1>, !cbit.reg<2>, i1) attributes {mqt.entry_point} {
    %single = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "single"}
        : !cbit.reg<1>
    %bits = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "bits"}
        : !cbit.reg<2>
    %qubit = qc.alloc : !qc.qubit
    %measured = qc.measure %qubit : !qc.qubit -> i1
    qc.dealloc %qubit : !qc.qubit
    return %single, %bits, %measured : !cbit.reg<1>, !cbit.reg<2>, i1
  }
}
)mlir";
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("output bit[1] single;"), std::string::npos);
  EXPECT_NE(emitted->find("output bit[2] bits;"), std::string::npos);
  EXPECT_NE(emitted->find("output bit _mqt_out"), std::string::npos);
}

TEST(OpenQASM3EmissionTest, ReusesQubitRegisterNames) {
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  std::ignore = builder.allocQubitRegister(2, "named_qubits");
  std::ignore = builder.allocQubitRegister(2, "not-valid");
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("qubit[2] named_qubits;"), std::string::npos);
  EXPECT_EQ(emitted->find("qubit[2] not-valid;"), std::string::npos);
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      *emitted, openqasm::frontend::GatePolicy::Strict))
      << *emitted;
}

TEST(OpenQASM3EmissionTest, PreservesScopedClassicalStorage) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit flag;
bit result;
for int i in [0:1] {
  bit result = 0;
  if (result) { x flag; }
  result = 1;
}
result = measure flag;
)qasm";
  MLIRContext context;
  auto moduleOp = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(moduleOp);
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("qubit flag;"), std::string::npos);
  EXPECT_NE(emitted->find("bit[1] result;"), std::string::npos);
  EXPECT_EQ(emitted->find("output "), std::string::npos);
  EXPECT_LT(emitted->find("for "), emitted->find("bit[1] _mqt_c"));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored) << *emitted;
  expectOneSample(*restored, "0");
}

TEST(OpenQASM3EmissionTest, DefinesECRWithOneEntanglingGate) {
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  const auto qubits = builder.allocQubitRegister(2);
  builder.ecr(qubits[0], qubits[1]);
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);

  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);

  ASSERT_TRUE(succeeded(emitted));
  EXPECT_NE(emitted->find("gate ecr"), std::string::npos);
  EXPECT_NE(emitted->find("gphase(-pi / 4);"), std::string::npos);
  EXPECT_NE(emitted->find("cx q0, q1;"), std::string::npos);
}

TEST(OpenQASM3EmissionTest, RoundTripsRuntimeIndicesAndIntegerPowers) {
  constexpr std::array sources{
      R"qasm(OPENQASM 3.1;
        include "stdgates.inc";
        qubit q;
        bit[3] bits = "000";
        int index = -1;
        int exponent = 3;
        int value = 3 ** exponent;
        bits[index] = true;
        if (bits[index] && value == 27) { pow(exponent) @ x q; }
        output bit[2] result; result = "00";
        result[0] = measure q;
        result[1] = bits[index];
      )qasm",
      R"qasm(OPENQASM 3.1;
        include "stdgates.inc";
        qubit q;
        int base = 2;
        int exponent = 63;
        int value = base ** exponent;
        if (value == -9223372036854775808) { x q; }
        output bit[2] result; result = "10";
        result[0] = measure q;
      )qasm",
  };
  for (const auto* source : sources) {
    MLIRContext context;
    auto original = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(original);
    original->walk([](Operation* operation) {
      EXPECT_NE(operation->getName().getDialectNamespace(), "cf");
    });
    auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    expectOneSample(*restored, "11");
  }
}

TEST(OpenQASM3EmissionTest, MaterializesDeepAndSharedScalarExpressions) {
  for (const auto& [shared, depth, sizeLimit, expected] : {
           std::tuple{false, 256U, 100000U, 257},
           std::tuple{true, 16U, 10000U, 65536},
       }) {
    SCOPED_TRACE(shared ? "shared" : "deep");
    MLIRContext context(emissionDialects());
    context.loadAllAvailableDialects();
    OpBuilder builder(&context);
    const auto location = builder.getUnknownLoc();
    OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(location);
    auto function = func::FuncOp::create(
        builder, location, "main",
        builder.getFunctionType({}, {builder.getI64Type()}));
    mlir::mqt::setEntryPoint(function);
    moduleOp->push_back(function);
    Block* body = function.addEntryBlock();
    builder.setInsertionPointToStart(body);
    Value one = arith::ConstantOp::create(builder, location,
                                          builder.getI64IntegerAttr(1));
    Value value = one;
    for (size_t i = 0; i < depth; ++i) {
      value =
          arith::AddIOp::create(builder, location, value, shared ? value : one);
    }
    func::ReturnOp::create(builder, location, value);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));

    auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    EXPECT_LT(emitted->size(), sizeLimit);
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    PassManager manager(&context);
    manager.addPass(createCanonicalizerPass());
    ASSERT_TRUE(succeeded(manager.run(*restored)));
    auto entry = restored->lookupSymbol<func::FuncOp>("main");
    auto returned =
        cast<func::ReturnOp>(entry.getBody().front().getTerminator());
    APInt result;
    ASSERT_TRUE(matchPattern(returned.getOperand(0), m_ConstantInt(&result)));
    EXPECT_EQ(result.getSExtValue(), expected);
  }
}

TEST(OpenQASM3EmissionTest, RejectsExcessiveClassicalRegisterWidth) {
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  constexpr StringLiteral source = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1073741824>
      return
    }
  })mlir";
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest, LimitsWideSubroutineResultSnapshots) {
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @wide() -> i524288 {
      %zero = arith.constant 0 : i524288
      return %zero : i524288
    }
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %a = func.call @wide() : () -> i524288
      %b = func.call @wide() : () -> i524288
      %c = func.call @wide() : () -> i524288
      %ab = arith.cmpi eq, %a, %b : i524288
      %ac = arith.cmpi eq, %a, %c : i524288
      %equal = arith.andi %ab, %ac : i1
      return %equal : i1
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnosed |= diagnostic.str().find("classical snapshots exceed") !=
                 std::string::npos;
    return success();
  });
  EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
  EXPECT_TRUE(diagnosed);
}

// Export requires verified IR; the verifier rejects the first and third body.
TEST(OpenQASM3EmissionTest, RejectsInvalidModifierBodies) {
  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  qc::QCProgramBuilder nonUnitaryBuilder(&context);
  nonUnitaryBuilder.initialize();
  auto nonUnitaryQubit = nonUnitaryBuilder.allocQubit();
  nonUnitaryBuilder.inv(nonUnitaryQubit,
                        [&](Value target) { nonUnitaryBuilder.reset(target); });
  auto nonUnitaryModule = nonUnitaryBuilder.finalize();
  ASSERT_TRUE(nonUnitaryModule);
  EXPECT_TRUE(failed(verify(*nonUnitaryModule)));

  qc::QCProgramBuilder emptyBuilder(&context);
  emptyBuilder.initialize();
  auto emptyQubit = emptyBuilder.allocQubit();
  emptyBuilder.inv(emptyQubit, [](Value) {});
  auto emptyModule = emptyBuilder.finalize();
  ASSERT_TRUE(emptyModule);
  EXPECT_TRUE(failed(qc::emitOpenQASM(*emptyModule, ProgramFormat::OpenQASM3)));

  qc::QCProgramBuilder capturedQubitBuilder(&context);
  capturedQubitBuilder.initialize();
  auto target = capturedQubitBuilder.allocQubit();
  auto captured = capturedQubitBuilder.allocQubit();
  capturedQubitBuilder.inv(target, [&](Value argument) {
    capturedQubitBuilder.x(argument).x(captured);
  });
  auto capturedQubitModule = capturedQubitBuilder.finalize();
  ASSERT_TRUE(capturedQubitModule);
  EXPECT_TRUE(failed(verify(*capturedQubitModule)));

  qc::QCProgramBuilder zeroTargetBuilder(&context);
  zeroTargetBuilder.initialize();
  zeroTargetBuilder.inv(ValueRange{}, [&](ValueRange) {
    zeroTargetBuilder.gphase(0.25).gphase(0.5);
  });
  auto zeroTargetModule = zeroTargetBuilder.finalize();
  ASSERT_TRUE(zeroTargetModule);
  EXPECT_TRUE(
      failed(qc::emitOpenQASM(*zeroTargetModule, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest, RejectsExplicitRuntimeAssertionsWithoutOutput) {
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %condition = arith.constant false
      cf.assert %condition, "unsupported runtime precondition"
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  std::string output;
  llvm::raw_string_ostream stream(output);
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnosed |= diagnostic.str().find("unsupported operation 'cf.assert'") !=
                 std::string::npos;
    return success();
  });
  EXPECT_TRUE(
      failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3, stream)));
  EXPECT_TRUE(diagnosed);
  EXPECT_TRUE(output.empty());
}

TEST(OpenQASM3EmissionTest, RejectsUnsupportedSubsetConcerns) {
  struct Fixture {
    llvm::StringLiteral name;
    llvm::StringLiteral source;
  };
  constexpr std::array fixtures{
      Fixture{
          .name = "function-call",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          func.call @main() : () -> ()
          return
        }
      })mlir",
      },
      Fixture{
          .name = "nested-multiblock-region",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          scf.execute_region {
            cf.br ^next
          ^next:
            scf.yield
          }
          return
        }
      })mlir",
      },
      Fixture{
          .name = "multiblock-entry",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          cf.br ^next
        ^next:
          return
        }
      })mlir",
      },
      Fixture{
          .name = "extra-module-scope-operation",
          .source = R"mlir(module {
        module @extra {}
        func.func @main() attributes {mqt.entry_point} {
          return
        }
      })mlir",
      },
      Fixture{
          .name = "unsupported-memory-element",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %memory = memref.alloc() : memref<1xi64>
          return
        }
      })mlir",
      },
      Fixture{
          .name = "returned-memory-view",
          .source = R"mlir(module {
        func.func @main() -> memref<?xi1> attributes {mqt.entry_point} {
          %memory = memref.alloc() : memref<1xi1>
          %view = memref.cast %memory : memref<1xi1> to memref<?xi1>
          return %view : memref<?xi1>
        }
      })mlir",
      },
      Fixture{
          .name = "unordered-float-comparison",
          .source = R"mlir(module {
        func.func @main() -> i1 attributes {mqt.entry_point} {
          %one = arith.constant 1.0 : f64
          %value = arith.cmpf uno, %one, %one : f64
          return %value : i1
        }
      })mlir",
      },
      Fixture{
          .name = "non-finite-float",
          .source = R"mlir(module {
        func.func @main() -> f64 attributes {mqt.entry_point} {
          %value = arith.constant 0x7FF0000000000000 : f64
          return %value : f64
        }
      })mlir",
      },
      Fixture{
          .name = "while-condition-side-effect",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %memory = memref.alloc() : memref<1xi1>
          %zero = arith.constant 0 : index
          %condition = arith.constant true
          scf.while : () -> () {
            memref.store %condition, %memory[%zero] : memref<1xi1>
            scf.condition(%condition)
          } do {
            scf.yield
          }
          return
        }
      })mlir",
      },
      Fixture{
          .name = "out-of-bounds-qubit",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %memory = memref.alloc() : memref<1x!qc.qubit>
          %one = arith.constant 1 : index
          %qubit = memref.load %memory[%one] : memref<1x!qc.qubit>
          qc.x %qubit : !qc.qubit
          return
        }
      })mlir",
      },
      Fixture{
          .name = "out-of-bounds-measurement",
          .source = R"mlir(module {
        func.func @main() -> i1 attributes {mqt.entry_point} {
          %memory = memref.alloc() : memref<1x!qc.qubit>
          %one = arith.constant 1 : index
          %qubit = memref.load %memory[%one] : memref<1x!qc.qubit>
          %result = qc.measure %qubit : !qc.qubit -> i1
          return %result : i1
        }
      })mlir",
      },
      Fixture{
          .name = "out-of-bounds-store",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %memory = memref.alloc() : memref<1xi1>
          %one = arith.constant 1 : index
          %value = arith.constant false
          memref.store %value, %memory[%one] : memref<1xi1>
          return
        }
      })mlir",
      },
      Fixture{
          .name = "unsupported-output",
          .source = R"mlir(module {
        func.func @main() -> f32 attributes {mqt.entry_point} {
          %value = arith.constant 1.0 : f32
          return %value : f32
        }
      })mlir",
      },
      Fixture{
          .name = "dynamic-index",
          .source = R"mlir(module {
        func.func @main() -> i1 attributes {mqt.entry_point} {
          %bits = memref.alloc() : memref<2xi1>
          %index = arith.constant 0 : i64
          %dynamic = arith.index_cast %index : i64 to index
          %value = memref.load %bits[%dynamic] : memref<2xi1>
          return %value : i1
        }
      })mlir",
      },
      Fixture{
          .name = "dynamic-loop-step",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %zero = arith.constant 0 : index
          %integer = arith.constant 1 : i64
          %upper = arith.index_cast %integer : i64 to index
          %one = arith.constant 1 : index
          scf.for %i = %zero to %one step %upper {
          }
          return
        }
      })mlir",
      },
      Fixture{
          .name = "unsigned-loop",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %zero = arith.constant 0 : i64
          %one = arith.constant 1 : i64
          scf.for unsigned %i = %zero to %one step %one : i64 {
          }
          return
        }
      })mlir",
      },
      Fixture{
          .name = "wide-loop",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %zero = arith.constant 0 : i128
          %one = arith.constant 1 : i128
          scf.for %i = %zero to %one step %one : i128 {
          }
          return
        }
      })mlir",
      },
      Fixture{
          .name = "rank-two-memory",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %memory = memref.alloc() : memref<2x2xi1>
          return
        }
      })mlir",
      },
      Fixture{
          .name = "nested-dynamic-power-in-composite-gate",
          .source = R"mlir(module {
        func.func @main(%exponent: f64 {mqt.input_name = "exponent"}) attributes {mqt.entry_point} {
          %q = qc.alloc : !qc.qubit
          qc.inv(%target = %q) {
            qc.pow(%exponent) (%inner = %target) {
              qc.z %inner : !qc.qubit
              qc.yield
            } : !qc.qubit
            qc.h %target : !qc.qubit
            qc.yield
          } : !qc.qubit
          qc.dealloc %q : !qc.qubit
          return
        }
      })mlir",
      },
      Fixture{
          .name = "function-argument",
          .source = R"mlir(module {
        func.func @main(%value: i64) attributes {mqt.entry_point} {
          return
        }
      })mlir",
      },
  };

  DialectRegistry registry = emissionDialects();
  MLIRContext context(registry);
  for (const auto& fixture : fixtures) {
    SCOPED_TRACE(fixture.name.str());
    auto moduleOp = parseSourceString<ModuleOp>(fixture.source, &context);
    ASSERT_TRUE(moduleOp);
    std::string buffered = "existing output";
    llvm::raw_string_ostream stream(buffered);
    EXPECT_TRUE(
        failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3, stream)));
    EXPECT_EQ(buffered, "existing output");
  }
}

TEST(OpenQASM3EmissionTest, SupportsScalarRegionResults) {
  struct Fixture {
    llvm::StringLiteral name;
    llvm::StringLiteral source;
  };
  constexpr std::array fixtures{
      Fixture{
          .name = "if-result",
          .source = R"mlir(module {
        func.func @main() -> i64 attributes {mqt.entry_point} {
          %condition = arith.constant true
          %one = arith.constant 1 : i64
          %value = scf.if %condition -> i64 {
            scf.yield %one : i64
          } else {
            scf.yield %one : i64
          }
          return %value : i64
        }
      })mlir",
      },
      Fixture{
          .name = "for-iterated-state",
          .source = R"mlir(module {
        func.func @main() -> i64 attributes {mqt.entry_point} {
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %initial = arith.constant 0 : i64
          %value = scf.for %i = %zero to %one step %one
              iter_args(%state = %initial) -> i64 {
            scf.yield %state : i64
          }
          return %value : i64
        }
      })mlir",
      },
      Fixture{
          .name = "while-state",
          .source = R"mlir(module {
        func.func @main() attributes {mqt.entry_point} {
          %initial = arith.constant 0 : i64
          %value = scf.while (%state = %initial) : (i64) -> i64 {
            %condition = arith.constant false
            scf.condition(%condition) %state : i64
          } do {
          ^bb0(%state: i64):
            scf.yield %state : i64
          }
          return
        }
      })mlir",
      },
      Fixture{
          .name = "switch-result",
          .source = R"mlir(module {
        func.func @main() -> i64 attributes {mqt.entry_point} {
          %index = arith.constant 0 : index
          %one = arith.constant 1 : i64
          %value = scf.index_switch %index -> i64
          default {
            scf.yield %one : i64
          }
          return %value : i64
        }
      })mlir",
      },
  };
  auto registry = emissionDialects();
  MLIRContext context(registry);
  for (const auto& fixture : fixtures) {
    SCOPED_TRACE(fixture.name.str());
    auto moduleOp = parseSourceString<ModuleOp>(fixture.source, &context);
    ASSERT_TRUE(moduleOp);
    auto source = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(source));
    EXPECT_TRUE(qc::translateOpenQASMToQC(*source, &context));
  }
}

TEST(OpenQASM3EmissionTest, CanonicalDoWhileBreakRoundTrip) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit q;
output int count;
int i = 0;
while (true) {
  x q;
  i += 1;
  count = i;
  if (!(i < 3)) { break; }
}
)qasm";
  MLIRContext context;
  auto imported = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(imported);
  size_t loops = 0;
  size_t conditionals = 0;
  imported->walk([&](scf::WhileOp loop) {
    ++loops;
    EXPECT_TRUE(loop.getAfter().front().without_terminator().empty());
  });
  imported->walk([&](scf::IfOp) { ++conditionals; });
  EXPECT_EQ(loops, 1);
  EXPECT_EQ(conditionals, 0);
  auto exported = qc::emitOpenQASM(*imported, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(exported));
  auto roundTrip = qc::translateOpenQASMToQC(*exported, &context);
  ASSERT_TRUE(roundTrip);
  loops = 0;
  conditionals = 0;
  roundTrip->walk([&](scf::WhileOp) { ++loops; });
  roundTrip->walk([&](scf::IfOp) { ++conditionals; });
  EXPECT_EQ(loops, 1);
  EXPECT_EQ(conditionals, 0);
}

TEST(OpenQASM3EmissionTest, MultipleAndNestedBreaks) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.1;
output int result;
result = 0;
for int i in [0:5] {
  if (i == 1) { result = 10; break; }
  while (true) {
    result += 1;
    switch (result) {
      case 1 { break; }
      default { result += 2; break; }
    }
    result = 100;
  }
  if (result > 9) { break; }
}
)qasm";
  MLIRContext context;
  auto imported = qc::translateOpenQASMToQC(source, &context);
  ASSERT_TRUE(imported);
  EXPECT_TRUE(succeeded(verify(*imported)));
}

TEST(OpenQASM3EmissionTest, PreservesZeroAndMixedOutputResults) {
  constexpr std::array sources{
      "OPENQASM 3.1; output int answer; answer = 0;",
      "OPENQASM 3.1; output int a; output bit b; a = 1; b = false;",
  };
  for (const auto* source : sources) {
    MLIRContext context;
    auto original = qc::translateOpenQASMToQC(source, &context);
    ASSERT_TRUE(original);
    auto originalType =
        original->lookupSymbol<func::FuncOp>("main").getFunctionType();
    auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    auto restored = qc::translateOpenQASMToQC(*emitted, &context);
    ASSERT_TRUE(restored) << *emitted;
    EXPECT_EQ(originalType.getResults(),
              restored->lookupSymbol<func::FuncOp>("main").getResultTypes());
  }
}

TEST(OpenQASM3EmissionTest, RejectsRepeatedRegisterResults) {
  auto registry = emissionDialects();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> (!cbit.reg<1>, !cbit.reg<1>) attributes {mqt.entry_point} {
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      return %c, %c : !cbit.reg<1>, !cbit.reg<1>
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(failed(qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest, UsesFrontendIdentifierRulesForOutputNames) {
  for (const auto* name : {
           "void",
           "im",
           "pragma",
           "pi",
           "tau",
           "euler",
           "sin",
           "x",
           "valid_name",
       }) {
    SCOPED_TRACE(name);
    auto registry = emissionDialects();
    MLIRContext context(registry);
    const auto input =
        std::string(
            R"mlir(module { func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = ")mlir") +
        name + R"mlir("} : !cbit.reg<1>
      return %c : !cbit.reg<1>
    } })mlir";
    auto moduleOp = parseSourceString<ModuleOp>(input, &context);
    ASSERT_TRUE(moduleOp);
    auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
    ASSERT_TRUE(succeeded(emitted));
    const auto* expected =
        StringRef(name) == "valid_name" || StringRef(name) == "sin"
            ? name
            : "_mqt_out0";
    EXPECT_NE(emitted->find(std::string("bit[1] ") + expected + ";"),
              std::string::npos);
    EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
        *emitted, openqasm::frontend::GatePolicy::Strict))
        << *emitted;
    EXPECT_TRUE(qc::translateOpenQASMToQC(*emitted, &context)) << *emitted;
  }
}

TEST(OpenQASM3EmissionTest, DoesNotIntroduceOutputsForUnusedMeasurements) {
  MLIRContext context;
  auto original =
      qc::translateOpenQASMToQC("OPENQASM 3.1; qubit q; measure q;", &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("\nbit "), std::string::npos);
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored);
  EXPECT_TRUE(
      restored->lookupSymbol<func::FuncOp>("main").getResultTypes().empty());
  size_t measurements = 0;
  restored->walk([&](qc::MeasureOp) { ++measurements; });
  EXPECT_EQ(measurements, 1);
}

TEST(OpenQASM3EmissionTest,
     RoundTripsFloatingInequalityAndRejectsOrderedNotEqual) {
  MLIRContext context;
  auto original =
      qc::translateOpenQASMToQC("OPENQASM 3.1; qubit q; bit value = measure q; "
                                "float f = float(bool(value)); "
                                "output bool b; b = f != 2.0;",
                                &context);
  ASSERT_TRUE(original);
  auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  auto restored = qc::translateOpenQASMToQC(*emitted, &context);
  ASSERT_TRUE(restored);
  size_t comparisons = 0;
  restored->walk([&](arith::CmpFOp comparison) {
    EXPECT_EQ(comparison.getPredicate(), arith::CmpFPredicate::UNE);
    ++comparisons;
  });
  EXPECT_EQ(comparisons, 1);
  restored->walk([&](arith::CmpFOp comparison) {
    comparison.setPredicate(arith::CmpFPredicate::ONE);
  });
  EXPECT_TRUE(failed(qc::emitOpenQASM(*restored, ProgramFormat::OpenQASM3)));
}

TEST(OpenQASM3EmissionTest,
     StrictCatalogDefinitionsPreserveControlledUnitaries) {
  struct Gate {
    const char* call;
    size_t arity;
  };
  constexpr std::array gates{
      Gate{.call = "r(0.1, 0.2)", .arity = 1},
      Gate{.call = "u2(0.2, 0.3)", .arity = 1},
      Gate{.call = "U(0.1, 0.2, 0.3)", .arity = 1},
      Gate{.call = "u3(0.1, 0.2, 0.3)", .arity = 1},
      Gate{.call = "rxx(0.1)", .arity = 2},
      Gate{.call = "ryy(0.2)", .arity = 2},
      Gate{.call = "rzx(0.3)", .arity = 2},
      Gate{.call = "rzz(0.4)", .arity = 2},
      Gate{.call = "iswap", .arity = 2},
      Gate{.call = "dcx", .arity = 2},
      Gate{.call = "ecr", .arity = 2},
      Gate{.call = "xx_plus_yy(0.5, 0.6)", .arity = 2},
      Gate{.call = "xx_minus_yy(0.7, 0.8)", .arity = 2},
      Gate{.call = "rccx", .arity = 3},
  };
  for (const auto& gate : gates) {
    for (bool controlled : {false, true}) {
      SCOPED_TRACE(gate.call);
      SCOPED_TRACE(controlled);
      const auto width = gate.arity + static_cast<size_t>(controlled);
      std::string input = "OPENQASM 3.1; include \"stdgates.inc\"; ";
      for (size_t i = 0; i < width; ++i) {
        input += "qubit q" + std::to_string(i) + "; ";
      }
      if (controlled) {
        input += "ctrl @ ";
      }
      input += std::string(gate.call) + " ";
      for (size_t i = 0; i < width; ++i) {
        input += "q" + std::to_string(i) + (i + 1 == width ? ";" : ",");
      }
      DialectRegistry registry;
      func::registerInlinerExtension(registry);
      LLVM::registerInlinerInterface(registry);
      MLIRContext context(registry);
      auto original = qc::translateOpenQASMToQC(input, &context);
      ASSERT_TRUE(original);
      auto emitted = qc::emitOpenQASM(*original, ProgramFormat::OpenQASM3);
      ASSERT_TRUE(succeeded(emitted));
      auto restored = qc::translateOpenQASMToQC(
          *emitted, &context,
          {.gatePolicy = openqasm::frontend::GatePolicy::Strict});
      ASSERT_TRUE(restored);
      auto packageOwner = llvm::cantFail(dd::Package::create(width));
      auto& package = *packageOwner;
      PassManager manager(&context);
      manager.addPass(createInlinerPass());
      manager.addPass(createCanonicalizerPass());
      manager.addPass(createQCToQCO());
      ASSERT_TRUE(succeeded(manager.run(*original)));
      ASSERT_TRUE(succeeded(manager.run(*restored)));
      auto lhs = qco::buildFunctionality(
          original->lookupSymbol<func::FuncOp>("main"), package);
      ASSERT_TRUE(succeeded(lhs));
      const auto expected = llvm::cantFail(dd::getMatrix(*lhs, width));
      auto rhs = qco::buildFunctionality(
          restored->lookupSymbol<func::FuncOp>("main"), package);
      ASSERT_TRUE(succeeded(rhs));
      const auto actual = llvm::cantFail(dd::getMatrix(*rhs, width));
      bool nonIdentity = false;
      for (size_t row = 0; row < expected.size(); ++row) {
        for (size_t column = 0; column < expected.size(); ++column) {
          nonIdentity |= std::abs(expected[row][column] -
                                  (row == column ? 1.0 : 0.0)) > 1e-10;
          EXPECT_LT(std::abs(expected[row][column] - actual[row][column]),
                    1e-10);
        }
      }
      EXPECT_TRUE(nonIdentity);
    }
  }
}

TEST(OpenQASM3EmissionTest, ReusesMeasurementBeforeLaterOverwrite) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %false = arith.constant false
      %q = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %measured = qc.measure %q : !qc.qubit -> i1
      cbit.store %measured, %bits[%zero] : !cbit.reg<1>
      scf.if %measured { qc.x %q : !qc.qubit }
      cbit.store %false, %bits[%zero] : !cbit.reg<1>
      qc.dealloc %q : !qc.qubit
      return %bits : !cbit.reg<1>
    }
  })mlir";
  MLIRContext context(emissionDialects());
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  EXPECT_FALSE(
      qc::findMeasurementStores(moduleOp->lookupSymbol<func::FuncOp>("main"))
          .empty());
  auto emitted = qc::emitOpenQASM(*moduleOp, ProgramFormat::OpenQASM3);
  ASSERT_TRUE(succeeded(emitted));
  EXPECT_EQ(emitted->find("output "), std::string::npos) << *emitted;
}

} // namespace

} // namespace mqt::test::openqasm3_emission
