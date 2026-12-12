/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Target/OpenQASM/Frontend.h"
#include "mqt/Target/OpenQASM/GateCatalog.h"

#include "OpenQASMTestUtils.h"

#include "gtest/gtest.h"

#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace mlir;
using namespace mlir::openqasm::test;

namespace {

TEST(OpenQASMFrontendTest, RejectsInvalidScalarSubroutines) {
  for (const auto* source : {
           "def f(int x) -> int {}",
           "def f() -> int { return; }",
           "def f() { return 1; }",
           "def f(int x) -> int { return x; } int y = f();",
           "def f(int x) -> int { return x; } int y = f(1, 2);",
           "def f(int x) -> int { return x; } int x; int y = f(x);",
           "def f() {} int y = f();",
           "def f() -> int { return f(); }",
           R"(def f() -> int { return 1; }
              def g() -> int { int f = 2; return f(); })",
           "def f() -> int { return g(); } def g() -> int { return 1; }",
           "int x = 1; def f() -> int { return x; }",
           "bit[2] x = 0; def f() -> bit[2] { return x; }",
           "array[int, 1] x = {1}; def f() -> int { return x[0]; }",
           "def f(int x, int x) {}",
           "def f() {} def f() {}",
           "def f() { def g() {} }",
           "def f() { array[int, 1] x; }",
           "def f() { qubit q; }",
           "def f() { delay[1ns] $0; }",
           "def f(qubit q) {}",
           "def f(angle x) {}",
           "def f() -> angle { return pi; }",
           "def f(float[32] x) {}",
           "def f(bit[0] x) {}",
           "def f(bit[2] x) {} bit[3] x = 0; f(x);",
           "def f(bit[1] x) {} f(2);",
           "def f() -> bit[1] { return 2; }",
           "def f() -> int { return 1; } if (f()) {}",
           "def f() -> float { return 1.0; } if (f()) {}",
           "def f() -> bit[2] { return \"01\"; } if (f()) {}",
           "def f(bool x) -> int { if (x) { return 1; } return 0; }",
           "def f() -> int { for int i in [0:1] { return i; } return 0; }",
           "def f() { return; int x = 1; }",
           "def f() { for int i in [0:1] { break; return; } }",
           "def f() { for int i in [0:1] { break; gphase(pi); } }",
           "return;",
       }) {
    SCOPED_TRACE(source);
    auto analyzed = openqasm::frontend::analyzeOpenQASM(
        std::string("OPENQASM 3.1; ") + source);
    EXPECT_FALSE(analyzed);
    EXPECT_FALSE(analyzed.diagnostics.empty());
  }
}

TEST(OpenQASMFrontendTest, ResolvesBorrowedArraySubroutines) {
  using namespace openqasm::frontend;
  auto analyzed = analyzeOpenQASM(R"(OPENQASM 3.1;
    def read(readonly array[int[8], #dim = 1] a) -> int[8] {
      return a[sizeof(a) - 1];
    }
    def update(mutable array[int[8], #dim = 2] a) -> int[8] {
      a[0, 0] = read(a[1, :]);
      return a[0, 0];
    }
    array[int[8], 2, 3] a = {{1, 2, 3}, {4, 5, 6}};
    int[8] result = update(a);
  )");
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->subroutines.size(), 2);
  const auto& read = analyzed.program->subroutines[0];
  ASSERT_TRUE(read.parameters[0].type.array);
  EXPECT_TRUE(read.parameters[0].type.array->readonly);
  EXPECT_EQ(read.parameters[0].type.array->shape, std::vector<int64_t>({-1}));
  const auto& update = analyzed.program->subroutines[1];
  EXPECT_FALSE(update.parameters[0].type.array->readonly);
  EXPECT_EQ(update.parameters[0].type.array->shape,
            std::vector<int64_t>({-1, -1}));
  ASSERT_EQ(analyzed.program->calls.size(), 2);
  ASSERT_TRUE(analyzed.program->calls[0].arguments[0].array);
  const auto& selected = *analyzed.program->calls[0].arguments[0].array;
  EXPECT_EQ(selected.array, update.parameters[0].symbol);
  EXPECT_TRUE(selected.indices[0].isScalar());
  EXPECT_TRUE(selected.indices[1].runtime);
  ASSERT_EQ(analyzed.program->arraySizeQueries.size(), 1);
  EXPECT_EQ(analyzed.program->arraySizeQueries[0].extent, -1);
  EXPECT_EQ(analyzed.program->arraySizeQueries[0].array,
            read.parameters[0].symbol);
}

TEST(OpenQASMFrontendTest, ValidatesArrayReferenceArguments) {
  using namespace openqasm::frontend;
  for (const auto* source : {
           R"(def f(readonly array[int, 2] a, readonly array[int, 2] b) {}
              array[int, 2] a = {1, 2}; f(a, a);)",
           R"(def f(mutable array[int, 2] a, mutable array[int, 2] b) {}
              array[int, 4] a = {1, 2, 3, 4}; f(a[0:2:3], a[1:2:3]);)",
           R"(def f(mutable array[int, 1] a, readonly array[int, 1] b) {}
              array[int, 2] a = {1, 2}; f(a[0:0], a[1:1]);)",
           R"(def f(readonly array[int, 1] a) {}
              array[int, 2] a; a[1] = 1; f(a[1:1]);)",
           R"(def f(mutable array[int, 1] a) { a[0] = 2; }
              array[int, 2] a; a[1] = 1; f(a[1:1]); int x = a[1];)",
           R"(def f(readonly array[bool, #dim = 1] a) -> bool { return a[0]; }
              def g(mutable array[bool, 1] a) { a[0] = f(a); }
              array[bool, 1] a = {true}; g(a);)",
           R"(def f(mutable array[angle[32], #dim = 1] a) { a[0] = pi; }
              array[angle[32], 1] a = {0.0}; f(a);)",
           R"(def f(mutable array[int, 0] a, mutable array[int, 0] b) {}
              array[int, 0] a = {}; f(a, a);)",
       }) {
    SCOPED_TRACE(source);
    auto analyzed = analyzeOpenQASM(std::string("OPENQASM 3.1; ") + source);
    EXPECT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  }

  for (const auto* source : {
           "def f(array[int, 1] a) {}",
           "def f(readonly array[int, #dim = 0] a) {}",
           "def f(readonly array[int, #dim = 8] a) {}",
           "input int n; def f(readonly array[int, #dim = n] a) {}",
           "def f() -> readonly array[int, 1] {}",
           "def f(readonly array[int, 1] a) -> int { return a; }",
           "def f(readonly array[int, 1] a) { a[0] = 1; }",
           "def f(readonly array[int, 1] a) { a[:] = a[:]; }",
           R"(def f(mutable array[int, #dim = 1] a) {}
              def g(readonly array[int, 1] a) { f(a); })",
           R"(def f(readonly array[int, 1] a) {}
              array[uint, 1] a = {1}; f(a);)",
           R"(def f(readonly array[int[8], 1] a) {}
              array[int[16], 1] a = {1}; f(a);)",
           R"(def f(readonly array[int, 1] a) {}
              array[int, 1, 1] a = {{1}}; f(a);)",
           R"(def f(readonly array[int, 1] a) {}
              array[int, 2] a = {1, 2}; f(a);)",
           R"(def f(readonly array[int, 1] a) {}
              def g(readonly array[int, #dim = 1] a) { f(a); })",
           "def f(readonly array[int, 1] a) {} f(1);",
           R"(def f(readonly array[int, 1] a) {}
              array[int, 1] a; f(a);)",
           R"(def f(mutable array[int, 1] a) { a[0] = 1; }
              array[int, 1] a; f(a);)",
           R"(def f(readonly array[int, 1] a) {}
              array[int, 2] a; a[1] = 1; f(a[0:0]);)",
           R"(def f(mutable array[int, #dim = 1] a) {}
              array[int, 2] a; a[1] = 1; int i = 1; f(a[i:i]);)",
           R"(def f(mutable array[int, 1] a) { a[0] = 2; }
              array[int, 2] a; a[1] = 1; f(a[1:1]); int x = a[0];)",
           R"(def f(mutable array[int, 2] a, mutable array[int, 2] b) {}
              array[int, 2] a = {1, 2}; f(a, a);)",
           R"(def f(readonly array[int, 2] a, mutable array[int, 2] b) {}
              array[int, 2] a = {1, 2}; f(a, a);)",
           R"(def f(mutable array[int, #dim = 1] a,
                    mutable array[int, #dim = 1] b) {}
              def g(mutable array[int, #dim = 1] a, int i) {
                f(a[:i], a[i:]);
              })",
           R"(def f(mutable array[int, #dim = 1] a,
                    mutable array[int, #dim = 1] b) {}
              def g(mutable array[int, #dim = 2] a) {
                f(a[-1, :], a[0, :]);
              })",
       }) {
    SCOPED_TRACE(source);
    auto analyzed = analyzeOpenQASM(std::string("OPENQASM 3.1; ") + source);
    EXPECT_FALSE(analyzed);
    EXPECT_FALSE(analyzed.diagnostics.empty());
  }
}

TEST(OpenQASMFrontendTest, OpaqueGateDeclarations) {
  auto result = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 2.0; opaque hop(theta) a,b; qreg q[2]; hop(0.125) q[1],q[0];");
  ASSERT_TRUE(result);
  ASSERT_EQ(result.program->gates.size(), 1);
  const auto& gate = result.program->gates.front();
  EXPECT_TRUE(gate.opaque);
  EXPECT_TRUE(gate.body.empty());
  EXPECT_EQ(gate.parameterCount, 1);
  EXPECT_EQ(gate.qubitCount, 2);
  for (const auto* name : {"sx", "cx"}) {
    auto custom = openqasm::frontend::analyzeOpenQASM(
        std::string("OPENQASM 2.0; opaque ") + name + "(theta) q; qreg q[1]; " +
        name + "(0.125) q[0];");
    ASSERT_TRUE(custom);
    ASSERT_EQ(custom.program->gates.size(), 1);
    EXPECT_TRUE(custom.program->gates.front().opaque);
    EXPECT_EQ(custom.program->gates.front().parameterCount, 1);
  }
  for (const auto* source : {
           "OPENQASM 3.1; opaque hop a;",
           "OPENQASM 2.0; include \"qelib1.inc\"; opaque cx a,b;",
           "OPENQASM 2.0; opaque hop(a,a) q;",
           "OPENQASM 2.0; opaque hop(a) a;",
           "OPENQASM 2.0; opaque hop(a) q; qreg q[1]; hop q[0];",
           "OPENQASM 2.0; opaque hop a,b; qreg q[1]; hop q[0];",
       }) {
    SCOPED_TRACE(source);
    EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(source));
  }
}

TEST(OpenQASMFrontendTest, ResolvesRegisterSlicesInSelectionOrder) {
  using namespace openqasm::frontend;
  const auto cases =
      std::to_array<std::pair<StringRef, std::vector<uint64_t>>>({
          {"0:2", {0, 1, 2}},
          {"1::5", {1, 2, 3, 4, 5}},
          {"::2", {0, 1, 2}},
          {"1:2:5", {1, 3, 5}},
          {"5:-2:0", {5, 3, 1}},
          {"-3:-1", {3, 4, 5}},
          {":", {0, 1, 2, 3, 4, 5}},
          {":-2:", {5, 3, 1}},
          {"2:2", {2}},
          {"0:9223372036854775807:5", {0}},
          {"5:(-9223372036854775807 - 1):0", {5}},
          {"0:uint(-1):5", {0}},
      });
  for (const auto& [slice, expected] : cases) {
    SCOPED_TRACE(slice.str());
    auto analyzed =
        analyzeOpenQASM("OPENQASM 3.1; qubit[6] q; x q[" + slice.str() +
                        "]; "
                        "reset q[" +
                        slice.str() + "]; barrier q[" + slice.str() +
                        "]; "
                        "bit[6] c = 0; measure q[" +
                        slice.str() + "] -> c[" + slice.str() + "];");
    ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
    std::vector<uint64_t> actual;
    for (const auto& statement : analyzed.program->statements) {
      if (const auto* gate = std::get_if<GateApplication>(&statement.data)) {
        actual.push_back(gate->qubits.front().index);
      }
      if (const auto* measure =
              std::get_if<MeasurementStatement>(&statement.data)) {
        ASSERT_EQ(measure->qubits.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
          EXPECT_EQ(measure->qubits[i].index, expected[i]);
          EXPECT_EQ(measure->targets[i].index, expected[i]);
        }
      }
    }
    EXPECT_EQ(actual, expected);
  }
}

TEST(OpenQASMFrontendTest, RejectsInvalidRegisterSlices) {
  const auto cases = std::to_array<std::pair<StringRef, StringRef>>({
      {"if (c[0:1]) { x q[0]; }", "condition must have bool type"},
      {"x q[0:0:2];", "step must not be zero"},
      {"x q[2:0];", "must not be empty"},
      {"x q[0:-1:2];", "must not be empty"},
      {"x q[-4:1];", "out of bounds"},
      {"x q[0:3];", "out of bounds"},
      {"x q[0:1.5];", "integer expression"},
      {"x q[0:true:2];", "integer expression"},
      {"cx q[0:1], q[0:1];", "distinct qubits"},
      {"cx q[0:1], r[0:2];", "same width"},
      {"cx q[0:0], r[0:2];", "same width"},
      {"cx q[0:2], r[0:0];", "same width"},
      {"measure q[0:1] -> c;", "same width"},
      {"qubit scalar; x scalar[:];", "scalar qubit"},
      {"bit scalar = 0; measure q[0:0] -> scalar[:];", "scalar bit"},
      {"c[0:1] = c[0:2];", "widths must match"},
      {"c[0:0:2] = 0;", "step must not be zero"},
      {"bit scalar = 0; scalar[:] = 0;", "scalar bit"},
      {"float last = 2; x q[0:last];", "integer expression"},
      {"for int i in [0:2] { x q[0:i]; }", "length must be statically known"},
      {
          "bit selector = measure q[0]; int i = int(selector); x q[i:i];",
          "index is in bounds",
      },
      {"int step = int(c[0]); x q[0:step:2];", "step must be statically known"},
      {"for int i in [0:2] { x q[i:i+1]; }", "index is in bounds"},
      {"for int i in [0:1] { cx q[i:i+1], q[i:i+1]; }", "distinct qubits"},
      {"c[2:-1:0] ^= \"001\";", "indexed compound assignments"},
      {"int step = 0; x q[0:step:2];", "step must not be zero"},
      {"c[:] = c[:, 0];", "only arrays support multiple indices"},
      {"int first = 2; x q[first:0];", "must not be empty"},
      {"int last = 2; bit[2] out = measure q[0:last];", "same width"},
      {"int last = 1; c[0:last] = \"111\";", "width must match"},
      {"int last = 1; c[0:last] = 4;", "must be nonnegative and fit"},
      {"int last = 1; uint[3] v = uint[3](c[0:last]);", "width must match"},
      {"gate local a { x a[:]; }", "cannot be indexed"},
      {"ctrl(2) @ x q[0:1], r[0];", "qubit operands"},
  });
  for (const auto& [statement, diagnostic] : cases) {
    SCOPED_TRACE(statement.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(
        "OPENQASM 3.1; qubit[3] q; qubit[3] r; bit[3] c = 0; " +
        statement.str());
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(diagnostic.str()),
              std::string::npos)
        << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest, KnownMeasurementSlicesInitializeSelectedBits) {
  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; qubit[3] q; int last = 2; bit[3] c; "
      "c[0:last] = measure q[0:last]; bit[3] copy = c;",
      openqasm::frontend::GatePolicy::Strict);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, ClassicalArrays) {
  for (const auto* source : {
           "array[int, 1] a; a[0] = 1; array[int[64], 1] b = a; b = b;",
           "array[angle, 1] a = {pi}; array[angle[52], 1] b = a;",
           "array[int, 2, 1] a; a[1, 0] = 2; array[int, 1] row = a[-1]; "
           "array[int, 2, 1] b; bool c = true; "
           "if (c) { b[1] = row; } else { b[1] = a[1]; } int x = b[1, 0];",
           "array[int, 1] a = {1}; array[int, 1] b; "
           "for int i in [0:1] { b = a; } int x = b[0];",
           "array[int, 2, 3] a; a[1, 2] = 4; int result = a[-1, -1];",
           "input float selector; int i = int(selector); "
           "array[int, 2] a = {1, 2}; "
           "if (selector > 0) { a[0] = 3; } else { a[1] = 4; } "
           "int result = a[i];",
           "input float selector; int i = int(selector); "
           "array[int, 2] a; a[0] = 1; "
           "if (selector > 0) { a[0] = 2; a[1] = 3; } "
           "else { a[1] = 4; } int result = a[i];",
           "array[int, 1] a; for int i in [0:1] { a[0] = 1; } "
           "int result = a[0];",
           "array[int, 400, 400, 0] a;",
           "array[int, 2] a = {1, 2}; array[int, 2] b = a[::]; "
           "b[::1] = a[0::1];",
           "array[int, 2, 3] a; a[0, 1] = 1; a[1, 1] = 2; "
           "array[int, 2] b = a[:-1:, 1]; a[0, 2:-2:0] = b; int x = a[0, 0];",
           "array[int, 2] a = {1, 2}; "
           "array[int, 1] b = a[0:9223372036854775807:1]; "
           "b = a[1:-9223372036854775807-1:0];",
           "array[int, 2, 3] a; a[1, 2] = 7; int result; "
           "for int x in a[1, 2:2] { result = x; } int copy = result;",
           "array[int, 1, 1, 1, 1, 1, 1, 1,] a = {{{{{{{7,},},},},},},}; "
           "int result = a[0, 0, 0, 0, 0, 0, -1,];",
       }) {
    SCOPED_TRACE(source);
    auto analyzed = openqasm::frontend::analyzeOpenQASM(
        std::string("OPENQASM 3.0; ") + source);
    ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  }
  const auto sizes = std::to_array<std::pair<llvm::StringLiteral, int64_t>>({
      {"sizeof(a, sizeof(a) - 1)", 3},
      {"sizeof(a[i])", 3},
      {"sizeof(a[:i], 1)", 3},
      {"sizeof(a[:, i])", 2},
      {"sizeof(a[:, 0:2:2], 1)", 2},
  });
  for (const auto& [query, expected] : sizes) {
    SCOPED_TRACE(query.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(
        "OPENQASM 3.0; array[int, 2, 3] a; int i = 0; const uint n = " +
        query.str() + "; array[bool, n] result;");
    ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
    ASSERT_EQ(analyzed.program->arrays.size(), 2);
    EXPECT_EQ(analyzed.program->arrays.back().shape,
              (std::vector<int64_t>{expected}));
  }
}

TEST(OpenQASMFrontendTest, RejectsInvalidClassicalArrays) {
  const auto cases =
      std::to_array<std::pair<llvm::StringLiteral, llvm::StringLiteral>>({
          {"array[int, -1] a;", "non-negative"},
          {"array[int, 1, 1] a = {{1}}; for int x in a {}", "one-dimensional"},
          {"array[int, 1] a = {1}; for int x in a[0] {}", "one-dimensional"},
          {"int a = 1; for int x in a {}", "one-dimensional"},
          {"array[int, 1] a; for int x in a {}", "uninitialized"},
          {"array[int, 1] a; a[0] += 1;", "uninitialized"},
          {
              "array[int, 2] a; a[0] = 1; int i = 0; for int x in a[:i] {}",
              "uninitialized",
          },
          {
              "array[int, 0] a; int result; "
              "for int x in a { result = 1; } int y = result;",
              "uninitialized",
          },
          {
              "array[int, 1] a = {1}; int result; "
              "for int x in a { break; result = 1; } int y = result;",
              "uninitialized",
          },
          {"array[int, 1] a = {1}; for int x in a {} int y = x;", "unknown"},
          {"array[int, 1] a = {1}; for bool x in a {}", "cannot be converted"},
          {"array[int, 1] a = {1}; for float[32] x in a {}", "float[64]"},
          {"array[int, 1] a = {1}; for int[0] x in a {}", "width"},
          {
              "array[angle[8], 1] a = {pi}; for angle[4] x in a {}",
              "cannot be converted",
          },
          {
              "array[float, 1] a = {1.0}; for angle x in a {}",
              "cannot be converted",
          },
          {
              "array[angle[8], 1] a = {pi}; for angle[8] x in a { x += pi; }",
              "compile-time",
          },
          {
              "array[int, 1] a = {1}; gate g q { for int x in a {} }",
              "cannot capture",
          },
          {
              "uint n = sizeof(missing) + sizeof(missing);",
              "array or subarray",
          },
          {"uint n = sizeof(1);", "array or subarray"},
          {
              "array[int, 2, 3] a; uint n = sizeof(a[0, 0]);",
              "array or subarray",
          },
          {
              "array[int, 2, 3] a; uint n = sizeof(a, -1);",
              "dimension is out of bounds",
          },
          {
              "array[int, 2, 3] a; uint n = sizeof(a[0], 1);",
              "dimension is out of bounds",
          },
          {
              "array[int, 2] a; uint n = sizeof(a, 18446744073709551615);",
              "integer that fits in i64",
          },
          {"array[int, 2] a; uint n = sizeof(a, true);", "must be an integer"},
          {
              "array[int, 2] a; int i = 0; uint n = sizeof(a, i);",
              "compile-time integer",
          },
          {
              "array[int, 2] a; int i = 0; "
              "uint n = sizeof(a[:i], sizeof(a[:i]));",
              "compile-time integer",
          },
          {
              "array[int, 2] a; int i; uint n = sizeof(a[:i]);",
              "uninitialized",
          },
          {
              "array[int, 2] a; int i = 1; const uint n = sizeof(a[:i]) + 1;",
              "constant",
          },
          {
              "array[int, 2] a; int i = 1; array[int, sizeof(a[:i])] b;",
              "constant",
          },
          {
              "array[int, 2] a; int i = 1; int[sizeof(a[:i])] n;",
              "constant",
          },
          {
              "array[int, 2] a; uint n = sizeof(a); int x = a[0];",
              "uninitialized",
          },
          {"array[int, 2] a = {1, 2}; a = a ++ a;", "matching shapes"},
          {
              "array[int, 1] a = {1}; array[uint, 2] b = a ++ a;",
              "element types",
          },
          {
              "array[int[8], 1] a = {1}; array[int[16], 2] b = a ++ a;",
              "element types",
          },
          {
              "array[int, 1, 2] a = {{1, 2}}; array[int, 2, 1] b = a ++ a;",
              "matching shapes",
          },
          {
              "array[int, 1] a = {1}; array[int, 2] b = a ++ 2;",
              "array or subarray",
          },
          {
              "array[int, 1] a = {1}; array[int, 2] b = a[0] ++ a;",
              "matching shapes",
          },
          {"array[int, 2] a; a[0] = 1; a = a[0:0] ++ a[1:1];", "uninitialized"},
          {"int a = 1 ++ 2;", "scalar arithmetic expression"},
          {"array[int, 2] a = {1, 2}; a = a[1:0];", "must not be empty"},
          {"array[int, 2] a = {1, 2}; a = a[0:-1:1];", "must not be empty"},
          {"array[int, 2] a = {1, 2}; a = a[0:0:1];", "must not be zero"},
          {"array[int, 2] a = {1, 2}; a = a[0:2];", "out of bounds"},
          {"array[int, 2] a = {1, 2}; a = a[-3:1];", "out of bounds"},
          {"array[int, 2] a = {1, 2}; a = a[0.0:1];", "requires integers"},
          {
              "array[int, 2] a = {1, 2}; float n = 1.0; a = a[0:n:1];",
              "step must be an integer",
          },
          {
              "array[int, 2] a = {1, 2}; int n = 1; a = a[0:0:n];",
              "step must not be zero",
          },
          {
              "array[int, 2] a; a[0] = 1; int n = 0; "
              "array[int, 1] b = a[:n];",
              "uninitialized",
          },
          {
              "array[int, 2] a; array[int, 2] b = {1, 2}; int n = 1; "
              "a[:n] = b; int x = a[0];",
              "uninitialized",
          },
          {"array[int, 2] a = {1, 2}; int n = a[0:0];", "not a scalar"},
          {
              "array[int, 2] a = {1, 2}; a[:] += a;",
              "indexed compound assignments",
          },
          {
              "array[int, 3] a; a[0] = 1; a[2] = 2; a[0:1] = a[1:2];",
              "uninitialized",
          },
          {
              "array[int, 3] a; a[0] = 1; a[2] = 2; a[0:2:2] = a[0:2:2]; "
              "int x = a[1];",
              "uninitialized",
          },
          {"array[int, 0] a; a[0] = 1;", "out of bounds"},
          {"array[int, 100001] a;", "exceeds the limit"},
          {"array[int, 60000] a; array[int, 60000] b;", "exceed the limit"},
          {"int n = 2; array[int, n] a;", "constant integer"},
          {"array[int, 2] a = {1};", "initializer length"},
          {"array[bool[2], 1] a;", "do not have a width"},
          {"array[float[32], 1] a;", "only width 64"},
          {"array[angle, 1] a = {0.0}; a[0] = a[0];", "compile-time values"},
          {"array[angle, 1] a = {1};", "float or angle"},
          {
              "array[angle, 1] a = {pi}; qubit q; U(-a[0], 0, 0) q;",
              "runtime fixed-width angle arithmetic",
          },
          {
              "array[angle, 1] a = {pi}; qubit q; U(a[0] + a[0], 0, 0) q;",
              "runtime fixed-width angle arithmetic",
          },
          {"array[angle, 1] a = {pi}; int b = int(a[0]);", "to float"},
          {"array[angle, 1] a = {pi}; bool b = a[0] == pi;", "to float"},
          {"int i = 0; array[int, 1] a = {a[i]};", "uninitialized"},
          {"array[int, 1] a; int b = a[0];", "uninitialized"},
          {
              "array[int, 2] a; a[0] = 1; int i = 0; int b = a[i];",
              "uninitialized",
          },
          {
              "array[int, 1] a; int i = 0; a[i] = 1; int b = a[0];",
              "uninitialized",
          },
          {
              "input float selector; int i = int(selector); "
              "array[int, 2] a; a[0] = 1; "
              "if (selector > 0) { a[1] = 2; int value = a[i]; } "
              "int result = a[i];",
              "uninitialized",
          },
          {
              "input float selector; int i = int(selector); "
              "array[int, 2] a; array[int, 1] b = {1}; "
              "if (selector > 0) { a[0:0] = b; } else { a[1:1] = b; } "
              "int result = a[i];",
              "uninitialized",
          },
          {
              "array[int, 1] a; while (false) { a[0] = 1; } int b = a[0];",
              "uninitialized",
          },
          {
              "array[int, 1] a; for int i in [0:1] { continue; a[0] = 1; } "
              "int b = a[0];",
              "uninitialized",
          },
          {"array[int, 1] a = {0}; int b = a[1];", "out of bounds"},
          {"array[int, 1] a = {0}; a[-2] = 1;", "out of bounds"},
          {
              "array[int, 1] a = {0}; float i = 0; int b = a[i];",
              "integer expression",
          },
          {"array[int, 1] a = {0}; if (a[0]) {}", "bool type"},
          {"array[int, 4] a; int i = 1; if (sizeof(a[:i])) {}", "bool type"},
          {"array[int, 1] a; if (a ++ missing) {}", "bool type"},
          {"array[int, 1] a = {0}; a = 1;", "array or subarray source"},
          {
              "int value = 1; array[int, 1] a = value;",
              "array or subarray source",
          },
          {"array[int, 1] a = missing;", "array or subarray source"},
          {"array[int, 1] a = a;", "uninitialized"},
          {"array[int, 1] a = {1}; array[int, 1] b = a[0];", "matching shapes"},
          {"array[int, 2] a; a[0] = 1; array[int, 2] b = a;", "uninitialized"},
          {
              "array[int, 1, 2] a = {{1, 2}}; array[int, 2, 1] b = a;",
              "matching shapes",
          },
          {
              "array[int[8], 1] a = {1}; array[int[16], 1] b = a;",
              "element types",
          },
          {
              "array[int, 1, 1] a = {{1}}; array[uint, 1] b = a[0];",
              "element types",
          },
          {"array[float, 1] a = {1}; array[angle, 1] b = a;", "element types"},
          {
              "array[int, 1] a = {1}; array[int, 1] b; b += a;",
              "array or subarray source",
          },
          {
              "array[int, 1] a = {1}; array[int, 1] b; bool c = true; "
              "if (c) { b = a; } int x = b[0];",
              "uninitialized",
          },
          {
              "array[int, 1] a = {1}; array[int, 1] b; "
              "while (false) { b = a; } int x = b[0];",
              "uninitialized",
          },
          {"array[int, 1] a = {0}; int b = a;", "not a scalar"},
          {"if (true) { array[int, 1] a; }", "global scope"},
          {
              "array[float, 1] a = {0}; gate g q { U(a[0], 0, 0) q; }",
              "cannot capture",
          },
          {"array[int, 0, -1] a;", "non-negative"},
          {"array[int, 100000, 100000] a;", "element count exceeds"},
          {"array[int, 1, 1, 1, 1, 1, 1, 1, 1] a;", "at most 7"},
          {"array[int, 2, 2] a = {{1, 2}, {3}};", "initializer length"},
          {"array[int, 2, 2] a = {1, 2};", "initializer length"},
          {"array[int, 2] a = {{1}, {2}};", "scalar element"},
          {"array[int, 1] a = {{{{{{{{1}}}}}}}};", "nesting exceeds"},
          {"array[int, 2, 2] a; a[0] = 1;", "array or subarray source"},
          {
              "array[int, 2, 2] a; a[1, 0] = 1; array[int, 2] b = a[1];",
              "uninitialized",
          },
          {
              "array[int, 2] a = {1, 2}; array[int, 2, 2] b; "
              "b[1] = a; int x = b[0, 0];",
              "uninitialized",
          },
          {
              "array[int, 2] a = {1, 2}; array[int, 2, 2] b; int i = 1; "
              "b[i] = a; int x = b[1, 0];",
              "uninitialized",
          },
          {
              "array[int, 2] a = {1, 2}; array[int, 2, 2] b; b[1] = a; "
              "int i = 1; a = b[i];",
              "uninitialized",
          },
          {
              "array[int, 2, 2] a = {{1, 2}, {3, 4}}; array[int, 3] b = a[0];",
              "matching shapes",
          },
          {
              "array[int, 2, 2] a = {{1, 2}, {3, 4}}; array[int, 2] b = a[2];",
              "out of bounds",
          },
          {
              "array[int, 2, 0] a; array[int, 0] b = a[2, :];",
              "out of bounds",
          },
          {
              "array[int, 2, 2] a = {{1, 2}, {3, 4}}; "
              "array[int, 2] b; b = a[-3];",
              "out of bounds",
          },
          {
              "array[int, 2, 2] a = {{1, 2}, {3, 4}}; array[int, 2] b; "
              "float i = 0; b = a[i];",
              "integer expression",
          },
          {"array[int, 2] a; a[0, 0] = 1;", "one index per dimension"},
          {"array[int, 2, 2] a; a[0, 2] = 1;", "out of bounds"},
          {"array[int, 2, 2] a; a[-3, 0] = 1;", "out of bounds"},
          {"array[int, 2, 2] a; a[0, 0.5] = 1;", "integer expression"},
          {
              "array[int, 2, 2] a; a[0, 1] = 1; int b = a[1, 0];",
              "uninitialized",
          },
          {
              "array[int, 1, 2] a; a[0, 0] = 1; int i = 0; int b = a[0, i];",
              "uninitialized",
          },
          {"array[int, 2, 2] a; a[0, 0, 0, 0, 0, 0, 0, 0] = 1;", "at most 7"},
          {"bit[2] c = 0; c[0, 1] = true;", "only arrays"},
          {"bit[2] c = 0; bool b = c[0, 1];", "only arrays"},
          {"bit[2] c = 0; if (c[0, 1]) {}", "only arrays"},
          {"array[bit, 1] a;", "unsupported array element type"},
      });
  for (const auto& [source, diagnostic] : cases) {
    SCOPED_TRACE(source.str());
    auto analyzed =
        openqasm::frontend::analyzeOpenQASM("OPENQASM 3.0; " + source.str());
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(diagnostic),
              std::string::npos)
        << analyzed.diagnostics.front().message;
  }
  EXPECT_FALSE(
      openqasm::frontend::analyzeOpenQASM("OPENQASM 2.0; array[int, 1] a;"));
  EXPECT_FALSE(openqasm::frontend::parseOpenQASM(
      "OPENQASM 3.0; output array[int, 1] a;"));
}

TEST(OpenQASMFrontendTest, LoopExitsPreserveDefiniteInitialization) {
  for (const auto* source : {
           "OPENQASM 3.0; continue;",
           "OPENQASM 3.0; if (true) { continue; }",
           "OPENQASM 3.0; if (true) { break; }",
           "OPENQASM 3.0; int x; for int i in [0:1] { "
           "continue; x = 1; } int y = x;",
           "OPENQASM 3.0; bool c = true; int x; while (c) { c "
           "= false; continue; x = 1; } int y = x;",
       }) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    EXPECT_FALSE(analyzed);
  }
  for (const auto* source : {
           "OPENQASM 3.0; int x; for int i in [0:1] "
           "{ x = 1; continue; } int y = x;",
           "OPENQASM 3.1; output bit c; output int x; for int i in [0:0] { "
           "switch (i) { case 0 { c = true; x = 1; break; } "
           "default { c = false; x = 2; break; } } }",
       }) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest, SemanticAnalysisIsIndependentOfMLIR) {
  auto parsed = openqasm::frontend::parseOpenQASM(BROADCAST_PROGRAM);
  ASSERT_TRUE(parsed) << parsed.diagnostics.front().message;

  auto analyzed = openqasm::frontend::analyzeOpenQASM(*parsed.program);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->registers.size(), 2);
  EXPECT_EQ(analyzed.program->body.size(), 5);
  EXPECT_EQ(analyzed.program->outputs.size(), 1);
}

TEST(OpenQASMFrontendTest, TreatsOpenQASM30AsTheOpenQASM3Mode) {
  constexpr llvm::StringLiteral v31 = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
x q;
)qasm";
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(BROADCAST_PROGRAM));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(v31));
}

TEST(OpenQASMFrontendTest, AcceptsSizedIntegerDeclarations) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
int[32] counter = 0;
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed);
  EXPECT_EQ(analyzed.program->scalars.front().integerWidth, 32);
}

TEST(OpenQASMFrontendTest, RejectsTooFewVariadicControlOperands) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
mcx q;
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("qubit operands"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsDuplicateGateQubits) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
cx q, q;
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("distinct qubits"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, ProvesNestedAffineQuantumIndices) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[8] q;
qubit[8] left;
qubit[8] right;
int last = 7;
x q[-1];
for int i in [0:6] {
  x q[i];
  cx q[i], q[i + 1];
  h q[last - i];
  barrier q[i], q[i + 1];
  for int j in [i + 1:last] {
    cx q[j], q[i];
    for int step in [0:j] {
      cx left[j - step], right[j];
    }
  }
}
for int i in [0:2:6] { x q[i]; }
for int i in [0:3] {
  uint even = 2 * i;
  h q[even];
}
int stride = 2;
for int i in [0:stride:6] { x q[i]; }
for int i in [1:0] { x q[i - i + 8]; }
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, PreservesEquivalentAffineScalarJoins) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
int i = 0;
bit choose = measure q[0];
if (choose) { i = i + 1; } else { i = 1; }
x q[i];
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, PreservesStateAcrossSuccessiveLocalScopes) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[4] q;
bit choose = measure q[0];
output bit result;
int index = 0;
if (choose) {
  int local = 1; bit scratch = true;
  index = local; result = scratch;
} else {
  int local = 1; bit scratch = false;
  index = local; result = scratch;
}
int after_if = index;
x q[after_if];
for int i in [0:1] {
  int local = i; bit scratch = true;
  x q[local]; result = scratch;
}
bit after_for = result;
while (true) {
  int local = 3; bit scratch = true;
  x q[local]; result = scratch; break;
}
bit after_while = result;
switch (int(choose)) {
  case 0 { int local = 2; bit scratch = true;
           index = local; result = scratch; }
  default { int local = 2; bit scratch = false;
            index = local; result = scratch; }
}
int after_switch = index;
x q[after_switch];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, DoesNotInheritFactsFromExpiredLocalDeclarations) {
  constexpr auto bodies = std::to_array<llvm::StringLiteral>({
      "if (choose) { int old = 1; } int value; result = value;",
      "if (choose) { bit old = true; } bit value; if (value) { result = 1; }",
      "int value; if (choose) { int value = 1; } else { int value = 2; } "
      "result = value;",
      "int index; if (choose) { int local = 0; index = local; } "
      "else { int local = 1; index = local; } x q[index];",
      "for int i in [0:1] { int value = i; } "
      "int value = int(choose); x q[value];",
  });
  for (auto body : bodies) {
    SCOPED_TRACE(body.str());
    const std::string source =
        "OPENQASM 3.1; include \"stdgates.inc\"; qubit[2] q; "
        "bit choose = measure q[0]; "
        "output int result; result = 0; " +
        body.str();
    auto analyzed = openqasm::frontend::analyzeOpenQASM(
        source, openqasm::frontend::GatePolicy::Strict);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
  }
}

TEST(OpenQASMFrontendTest, RejectsUnprovedQuantumIndices) {
  constexpr auto rejections =
      std::to_array<std::pair<llvm::StringRef, llvm::StringRef>>({
          {
              "OPENQASM 3.1; qubit[2] q; int n = 0; int a = 0; "
              "for int outer in [0:0] { for int inner in [0:n] { a = 1; } } "
              "x q[a];",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[2] q; int n = 0; int a = 0; "
              "while (true) { for int inner in [0:n] { a = 1; } break; } "
              "x q[a];",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[4] q; for int i in [0:3] { for int j in "
              "[0:3] { cx q[i], q[j]; } }",
              "distinct qubits",
          },
          {
              "OPENQASM 3.1; qubit[4] q; for int i in [0:3] { x q[i + 1]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[2] q; bit b = measure q[0]; int i = b; "
              "x q[i];",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[16] q; for int i in [0:3] { x q[i * i]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[4] q; for int i in [0:3] { x q[i / 1]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[4] q; for int i in [0:3] { x q[i % 4]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[4] q; for int i in [0:1] { x q[i ** 1]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[2] q; for int i in [0:1] { "
              "x q[(i + 9223372036854775807) - 9223372036854775807]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[2] q; for int i in "
              "[9223372036854775806:9223372036854775807] { "
              "x q[i - 9223372036854775806]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[4] q; for int i in [0:1] { x q[i << 1]; }",
              "explicitly sized uint",
          },
          {
              "OPENQASM 3.1; qubit[4] q; for int i in [3:-1:0] { x q[i]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[4] q; int i = 4; if (i < 4) { x q[i]; }",
              "cannot prove that qubit index is in bounds",
          },
          {
              "OPENQASM 3.1; qubit[2] q; int i = 0; bit repeat = measure "
              "q[0]; while (repeat) { x q[i]; i = 1; repeat = measure q[0]; }",
              "cannot prove that qubit index is in bounds",
          },
      });

  for (const auto& [source, diagnostic] : rejections) {
    SCOPED_TRACE(source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(diagnostic),
              std::string::npos)
        << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest, BoundsNontrivialAffineDistinctnessProofWork) {
  std::string source =
      "OPENQASM 3.1; qubit[100] q; for int i in [0:0] { barrier ";
  for (size_t index = 0; index < 100; ++index) {
    if (index != 0) {
      source += ", ";
    }
    source +=
        "q[" + std::to_string(index) + " * i + " + std::to_string(index) + "]";
  }
  source += "; }";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("distinct qubits"),
            std::string::npos);

  constexpr llvm::StringLiteral broadcastSource = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate pair q0, q1, unused { cx q0, q1; }
qubit[2] q;
qubit[2048] other;
for int i in [0:0] { pair q[i], q[i + 1], other; }
)qasm";
  auto broadcast = openqasm::frontend::analyzeOpenQASM(broadcastSource);
  ASSERT_TRUE(broadcast) << broadcast.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, AcceptsWideBarrierWithUnrelatedAffineOperand) {
  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; qubit[64000] q; qubit[2] r; "
      "for int i in [0:1] { barrier q, r[i]; }");
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  for (const auto& statement : analyzed.program->statements) {
    if (const auto* barrier = std::get_if<openqasm::frontend::BarrierStatement>(
            &statement.data)) {
      ASSERT_EQ(barrier->qubits.size(), 64001);
      EXPECT_NE(barrier->qubits.front().symbol, barrier->qubits.back().symbol);
      EXPECT_TRUE(barrier->qubits.back().provenIndex.has_value());
      return;
    }
  }
  FAIL() << "expected a barrier";
}

TEST(OpenQASMFrontendTest, PreservesTicksInScientificAndDecimalLiterals) {
  const auto result = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3; delay[9.007199254740993e15dt] $0; delay[.5 µs] $0;");
  ASSERT_TRUE(result) << result.diagnostics.front().message;
  const auto& statements = result.program->statements;
  ASSERT_EQ(statements.size(), 2);
  const auto& ticks =
      std::get<openqasm::frontend::DelayStatement>(statements.front().data);
  const auto& time =
      std::get<openqasm::frontend::DelayStatement>(statements.back().data);
  EXPECT_EQ(std::get<uint64_t>(ticks.duration), 9007199254740993ULL);
  EXPECT_EQ(time.unit, "us");
  EXPECT_EQ(std::get<double>(time.duration), 0.5);
}

TEST(OpenQASMFrontendTest, DiagnosesUnsupportedDelayForms) {
  constexpr auto cases =
      std::to_array<std::pair<llvm::StringLiteral, llvm::StringLiteral>>({
          {"OPENQASM 2.0; qreg q[1]; delay[1dt] q[0];", "requires OpenQASM 3"},
          {"OPENQASM 3; qubit[2] q; delay[1ns] q;", "single qubit"},
          {"OPENQASM 3; delay[1ps] $0;", "literal delay duration"},
          {"OPENQASM 3; delay[1.5dt] $0;", "unsigned 64-bit integer"},
          {
              "OPENQASM 3; delay[18446744073709551616dt] $0;",
              "unsigned 64-bit integer",
          },
      });
  for (const auto& [source, diagnostic] : cases) {
    SCOPED_TRACE(source.str());
    const auto result = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(result);
    ASSERT_FALSE(result.diagnostics.empty());
    EXPECT_NE(result.diagnostics.front().message.find(diagnostic.str()),
              std::string::npos);
  }
}

TEST(OpenQASMFrontendTest, RejectsDuplicateBarrierQubits) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; qubit q; barrier q, q;",
      "OPENQASM 3.1; qubit[2] q; barrier q[0], q[0];",
      "OPENQASM 3.1; qubit[2] q; int i = 0; barrier q, q[i];",
      "OPENQASM 3.1; barrier $0, $0;",
  });

  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find("same qubit"),
              std::string::npos);
  }
}

TEST(OpenQASMFrontendTest, CompatibilityGatePolicyIsExplicit) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
qubit[2] q;
cu3(0.1, 0.2, 0.3) q[0], q[1];
)qasm";
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(source));

  const auto strict = openqasm::frontend::GatePolicy::Strict;
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source, strict);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("No OpenQASM definition"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, PreservesStandardLibraryIdentity) {
  const auto strict = openqasm::frontend::GatePolicy::Strict;

  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
phase(0.5) q[0];
u1(0.5) q[0];
CX q[0], q[1];
)qasm",
                                                  strict));
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
r(0.5, 0.25) q;
)qasm",
                                                   strict));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
include "qelib1.inc";
qubit[2] q;
crz(0.5) q[0], q[1];
cu1(0.5) q[0], q[1];
)qasm",
                                                  strict));
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
cu1(0.5) q[0], q[1];
)qasm",
                                                   strict));
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
include "qelib1.inc";
qubit[2] q;
swap q[0], q[1];
)qasm",
                                                   strict));
}

TEST(OpenQASMFrontendTest, AcceptsHybridOpenQASM2Libraries) {
  const auto strict = openqasm::frontend::GatePolicy::Strict;
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 2.0;
include "stdgates.inc";
qreg q[1];
sx q[0];
)qasm",
                                                  strict));
}

TEST(OpenQASMFrontendTest, AllowsUndeclaredStandardLibraryGateNames) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
gate x q {
  U(0, 0, 0) q;
}
qubit q;
x q;
)qasm";
  for (const auto policy : {
           openqasm::frontend::GatePolicy::Strict,
           openqasm::frontend::GatePolicy::MQTCompatibility,
       }) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source, policy);
    ASSERT_TRUE(analyzed);
    ASSERT_EQ(analyzed.program->gates.size(), 1);
    EXPECT_EQ(analyzed.program->gates.front().name, "x");
    EXPECT_FALSE(analyzed.program->gates.front().body.empty());
  }
}

TEST(OpenQASMFrontendTest, RequiresGateDefinitionScopes) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
gate unbraced q x q;
)qasm";
  auto parsed = openqasm::frontend::parseOpenQASM(source);
  ASSERT_FALSE(parsed);
  ASSERT_FALSE(parsed.diagnostics.empty());
  EXPECT_NE(parsed.diagnostics.front().message.find("expected '{'"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, AcceptsTrailingGateIdentifierCommas) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate trailing(theta,) control, target, {
  ctrl @ rx(theta) control, target;
}
qubit[2] q;
trailing(0.5) q[0], q[1];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, CanonicalGateNamesRoundTripThroughTheCatalog) {
  for (const auto& entry : openqasm::frontend::getGateCatalog()) {
    const auto& descriptor = qc::getStandardGateDescriptor(entry.gate);
    const auto canonicalName =
        openqasm::frontend::canonicalGateName(entry.gate);
    const auto* canonicalEntry = openqasm::frontend::lookupGate(canonicalName);
    ASSERT_NE(canonicalEntry, nullptr) << canonicalName.str();
    EXPECT_EQ(canonicalEntry->gate, entry.gate) << entry.name.str();
    EXPECT_EQ(canonicalEntry->parameterCount, descriptor.parameterCount)
        << entry.name.str();
    EXPECT_EQ(canonicalEntry->controlCount, descriptor.controlCount)
        << entry.name.str();
    EXPECT_EQ(canonicalEntry->targetCount, descriptor.targetCount)
        << entry.name.str();
  }
}

TEST(OpenQASMFrontendTest, RestrictsMathBuiltinsOnGateAngles) {
  for (const auto function : {
           llvm::StringRef{"exp"},
           llvm::StringRef{"log"},
           llvm::StringRef{"sqrt"},
       }) {
    const auto source = "OPENQASM 3.1; gate invalid(theta) q { rx(" +
                        function.str() + "(theta)) q; }";
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed) << function.str();
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find("angle"),
              std::string::npos)
        << function.str();
  }
}

TEST(OpenQASMFrontendTest, AcceptsLogAndRejectsLnBuiltInSpelling) {
  auto log = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; const float value = log(2.0);");
  ASSERT_TRUE(log) << log.diagnostics.front().message;

  auto qasm2Ln = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 2.0; qreg q[1]; U(ln(2.0),0,0) q[0];");
  ASSERT_TRUE(qasm2Ln) << qasm2Ln.diagnostics.front().message;

  auto nonstandardLn = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; float value = ln(2.0);");
  ASSERT_FALSE(nonstandardLn);
  ASSERT_FALSE(nonstandardLn.diagnostics.empty());
  EXPECT_NE(
      nonstandardLn.diagnostics.front().message.find("unknown subroutine 'ln'"),
      std::string::npos);
}

TEST(OpenQASMFrontendTest, ChecksUninitializedBitsAccordingToPolicy) {
  constexpr llvm::StringLiteral unmeasuredOutput = R"qasm(
OPENQASM 3.1;
qubit q;
output bit result;
)qasm";
  constexpr llvm::StringLiteral unmeasuredCondition = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit c;
if (c) { x q; }
)qasm";
  constexpr llvm::StringLiteral unmeasuredRegisterCondition = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit[2] c;
if (c >= 1) { x q; }
)qasm";

  for (const auto source :
       {unmeasuredOutput, unmeasuredCondition, unmeasuredRegisterCondition}) {
    EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(source)) << source.str();
  }
  const auto strict = openqasm::frontend::GatePolicy::Strict;
  auto uninitializedOutput =
      openqasm::frontend::analyzeOpenQASM(unmeasuredOutput, strict);
  ASSERT_FALSE(uninitializedOutput);
  ASSERT_FALSE(uninitializedOutput.diagnostics.empty());
  EXPECT_NE(uninitializedOutput.diagnostics.front().message.find(
                "not fully initialized"),
            std::string::npos);

  auto uninitializedCondition =
      openqasm::frontend::analyzeOpenQASM(unmeasuredCondition, strict);
  ASSERT_FALSE(uninitializedCondition);
  ASSERT_FALSE(uninitializedCondition.diagnostics.empty());
  EXPECT_NE(uninitializedCondition.diagnostics.front().message.find(
                "has not been initialized"),
            std::string::npos);

  auto uninitializedRegister =
      openqasm::frontend::analyzeOpenQASM(unmeasuredRegisterCondition, strict);
  ASSERT_FALSE(uninitializedRegister);
  ASSERT_FALSE(uninitializedRegister.diagnostics.empty());
  EXPECT_NE(uninitializedRegister.diagnostics.front().message.find(
                "has not been initialized"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsUninitializedScalarOutputs) {
  auto analyzed =
      openqasm::frontend::analyzeOpenQASM("OPENQASM 3.1; output int result;");
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("Output scalar 'result'"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsRecursiveCustomGates) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
gate recursive q {
  recursive q;
}
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_EQ(analyzed.diagnostics.size(), 1);
  EXPECT_EQ(analyzed.diagnostics.front().message,
            "recursive custom gate definition involving 'recursive'");
  EXPECT_EQ(analyzed.diagnostics.front().location.line, 4);
  EXPECT_EQ(analyzed.diagnostics.front().location.column, 3);
}

TEST(OpenQASMFrontendTest, RejectsInvalidGateControlAndBroadcastShapes) {
  constexpr llvm::StringLiteral zeroControl = R"qasm(
OPENQASM 3.1;
qubit[2] q;
ctrl(0) @ x q[0], q[1];
)qasm";
  constexpr llvm::StringLiteral mismatchedBroadcast = R"qasm(
OPENQASM 3.1;
qubit[2] q;
qubit[3] r;
cx q, r;
)qasm";
  constexpr llvm::StringLiteral overflowingControlCount = R"qasm(
OPENQASM 3.1;
qubit q;
ctrl(9223372036854775807) @ ctrl(9223372036854775807) @ ctrl(2) @ x q;
)qasm";
  constexpr llvm::StringLiteral excessiveDynamicDispatch = R"qasm(
OPENQASM 3.1;
qubit[16] q;
int a = 0;
int b = 1;
int c = 2;
int d = 3;
mcx q[a], q[b], q[c], q[d];
)qasm";

  auto zeroControlResult = openqasm::frontend::analyzeOpenQASM(zeroControl);
  ASSERT_FALSE(zeroControlResult);
  ASSERT_FALSE(zeroControlResult.diagnostics.empty());
  EXPECT_NE(
      zeroControlResult.diagnostics.front().message.find("must be positive"),
      std::string::npos);

  auto mismatchedBroadcastResult =
      openqasm::frontend::analyzeOpenQASM(mismatchedBroadcast);
  ASSERT_FALSE(mismatchedBroadcastResult);
  ASSERT_FALSE(mismatchedBroadcastResult.diagnostics.empty());
  EXPECT_NE(
      mismatchedBroadcastResult.diagnostics.front().message.find("same width"),
      std::string::npos);

  auto overflowingControlCountResult =
      openqasm::frontend::analyzeOpenQASM(overflowingControlCount);
  ASSERT_FALSE(overflowingControlCountResult);
  ASSERT_FALSE(overflowingControlCountResult.diagnostics.empty());
  EXPECT_NE(overflowingControlCountResult.diagnostics.front().message.find(
                "Invalid number of qubit operands"),
            std::string::npos);

  auto excessiveDispatch =
      openqasm::frontend::analyzeOpenQASM(excessiveDynamicDispatch);
  EXPECT_TRUE(excessiveDispatch);
}

TEST(OpenQASMFrontendTest, RejectsMutableGlobalCapturesInGateBodies) {
  constexpr auto fixtures =
      std::to_array<std::pair<llvm::StringLiteral, llvm::StringLiteral>>({
          {
              "mutable-capture",
              "OPENQASM 3.1; float theta = 0.5; gate g q { rx(theta) q; }",
          },
          {
              "bit-register-capture",
              "OPENQASM 3.1; bit[2] c; c[0] = true; c[1] = false; "
              "gate g q { rz(uint[2](c)) q; }",
          },
          {
              "scalar-bit-condition",
              "OPENQASM 3.1; bit flag; "
              "gate g q { while (flag) {} }",
          },
          {
              "indexed-bit-condition",
              "OPENQASM 3.1; bit[2] c; "
              "gate g q { while (c[0]) {} }",
          },
          {
              "register-condition",
              "OPENQASM 3.1; bit[2] c; "
              "gate g q { while (c == 0) {} }",
          },
          {"declaration", "OPENQASM 3.1; gate g q { int i = 0; }"},
          {"measurement", "OPENQASM 3.1; bit c; gate g q { measure q -> c; }"},
          {"reset", "OPENQASM 3.1; gate g q { reset q; }"},
          {"conditional", "OPENQASM 3.1; gate g q { if (true) { x q; } }"},
      });
  for (const auto& [name, source] : fixtures) {
    SCOPED_TRACE(name.str());
    auto parsed = openqasm::frontend::parseOpenQASM(source);
    ASSERT_TRUE(parsed) << parsed.diagnostics.front().message;
    auto analyzed = openqasm::frontend::analyzeOpenQASM(*parsed.program);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
  }
}

TEST(OpenQASMFrontendTest, RetainsScalarAndWidthOneBitTypes) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
bit scalar = true;
bit[1] vector;
vector[0] = scalar;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->registers.size(), 2);
  EXPECT_EQ(analyzed.program->registers[0].width, 1);
  EXPECT_TRUE(analyzed.program->registers[0].isScalar);
  EXPECT_EQ(analyzed.program->registers[1].width, 1);
  EXPECT_FALSE(analyzed.program->registers[1].isScalar);
}

TEST(OpenQASMFrontendTest, RejectsInvalidBitVectorBuiltinUses) {
  const std::vector<llvm::StringLiteral> invalidSources{
      "OPENQASM 3.1; qubit q; uint n = popcount(q);",
      "OPENQASM 3.1; bit value = true; uint n = popcount(value);",
      "OPENQASM 3.1; bit value = true; value = rotl(value, 1);",
      "OPENQASM 3.1; bit value = true; value = rotr(value, -1);",
      R"qasm(OPENQASM 3.1;
bit[2] value;
value[0] = false;
value[1] = true;
uint distance = 1;
value = rotl(value, distance);
)qasm",
      R"qasm(OPENQASM 3.1;
bit[2] source;
source[0] = false;
source[1] = true;
bit[3] target;
target = rotr(source, 1);
)qasm",
      R"qasm(OPENQASM 3.1;
qubit q;
bit[2] value = 1;
if (popcount(value)) { x q; }
)qasm",
      R"qasm(OPENQASM 3.1;
qubit q;
bit[2] value = 1;
if (rotl(value, 1)) { x q; }
)qasm",
      R"qasm(OPENQASM 3.1;
qubit q;
bit[2] value = 1;
if (rotr(value, 1)) { x q; }
)qasm",
  };
  for (const auto source : invalidSources) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    EXPECT_FALSE(analyzed) << source.str();
  }

  constexpr llvm::StringLiteral readBeforeWrite =
      "OPENQASM 3.1; bit[2] value; value = rotl(value, 1);";
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(
      readBeforeWrite, openqasm::frontend::GatePolicy::Strict));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(readBeforeWrite));

  EXPECT_FALSE(openqasm::frontend::parseOpenQASM(
      "OPENQASM 3.1; bit[2] value; value = rotl(value);"));
  EXPECT_FALSE(openqasm::frontend::parseOpenQASM(
      "OPENQASM 3.1; bit[2] value; uint n = popcount(value, 1);"));
}

TEST(OpenQASMFrontendTest, RequiresFullInitializationForPopcountIndices) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
bit[2] source;
source[0] = false;
source[1] = true;
bit[2] target;
target[popcount(source)] = true;
source[0] = true;
qubit q;
if (target[popcount(source)]) { x q; }
output bit out;
out = true;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      source, openqasm::frontend::GatePolicy::Strict);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("uninitialized bit"),
            std::string::npos);

  constexpr llvm::StringLiteral noMutation = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
bit[2] source;
source[0] = false;
source[1] = true;
bit[2] target;
target[popcount(source)] = true;
qubit q;
if (target[popcount(source)]) { x q; }
output bit out;
out = true;
)qasm";
  auto preserved = openqasm::frontend::analyzeOpenQASM(
      noMutation, openqasm::frontend::GatePolicy::Strict);
  EXPECT_FALSE(preserved);
}

TEST(OpenQASMFrontendTest,
     RequiresFullInitializationForBitRegisterCastIndices) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
bit[2] source;
source[0] = true;
source[1] = false;
bit[2] target;
target[uint[2](source)] = true;
source[0] = false;
qubit q;
if (target[uint[2](source)]) { x q; }
output bit out;
out = true;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      source, openqasm::frontend::GatePolicy::Strict);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("uninitialized bit"),
            std::string::npos);

  constexpr llvm::StringLiteral noMutation = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
bit[2] source;
source[0] = true;
source[1] = false;
bit[2] target;
target[uint[2](source)] = true;
qubit q;
if (target[uint[2](source)]) { x q; }
output bit out;
out = true;
)qasm";
  auto preserved = openqasm::frontend::analyzeOpenQASM(
      noMutation, openqasm::frontend::GatePolicy::Strict);
  EXPECT_FALSE(preserved);
}

TEST(OpenQASMFrontendTest, RejectsBoolMeasurementTargetsInAllSourceModes) {
  constexpr auto sourcePrograms = std::to_array<llvm::StringLiteral>({
      "qubit q; bool measured = measure q;",
      "OPENQASM 2.0; qubit q; bool measured = measure q;",
      "OPENQASM 3.0; qubit q; bool measured = measure q;",
      "OPENQASM 3.1; qubit q; bool measured = measure q;",
      "OPENQASM 3.1; qubit q; bool measured; measured = measure q;",
  });
  for (const auto source : sourcePrograms) {
    SCOPED_TRACE(source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(
                  "measurement results have type 'bit'"),
              std::string::npos);
  }

  llvm::SourceMgr sourceManager;
  sourceManager.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.1;\nqubit q;\nbool measured;\n"
          "measured = measure q;\n",
          "bool-measurement.qasm"),
      llvm::SMLoc());
  auto located = openqasm::frontend::analyzeOpenQASM(sourceManager);
  ASSERT_FALSE(located);
  ASSERT_FALSE(located.diagnostics.empty());
  EXPECT_EQ(located.diagnostics.front().location.filename,
            "bool-measurement.qasm");
  EXPECT_EQ(located.diagnostics.front().location.line, 4);
  EXPECT_EQ(located.diagnostics.front().location.column, 1);
}

TEST(OpenQASMFrontendTest, RejectsDynamicReadsOfPartiallyInitializedRegisters) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
c[0] = measure q[0];
bit selected = measure q[1];
int i = selected;
if (c[i]) { x q[0]; }
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      source, openqasm::frontend::GatePolicy::Strict);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("uninitialized bit"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsAConstantZeroRangeStep) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
for int i in [0:0:3] {}
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("must not be zero"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, LargeRegistersDoNotConsumeArrayStorageBudget) {
  for (const auto* source : {
           "OPENQASM 2.0; qreg q[80001]; creg c[80000];",
           "OPENQASM 3.1; qubit[2000001] q; bit[2000000] c = 0; "
           "array[int, 100000] a;",
       }) {
    SCOPED_TRACE(source);
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest, BoundsRegisterWidthsByTheirRepresentation) {
  const auto largestBits = "OPENQASM 3.1; bit[" +
                           std::to_string(IntegerType::kMaxWidth) + "] c = 0;";
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(largestBits));
  const auto oversizedBits = "OPENQASM 3.1; bit[" +
                             std::to_string(IntegerType::kMaxWidth + 1) +
                             "] c = 0;";
  auto analyzedBits = openqasm::frontend::analyzeOpenQASM(oversizedBits);
  ASSERT_FALSE(analyzedBits);
  ASSERT_FALSE(analyzedBits.diagnostics.empty());
  EXPECT_NE(analyzedBits.diagnostics.front().message.find(
                "bit register width exceeds the limit"),
            std::string::npos);

  auto analyzedQubits = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; qubit[9223372036854775808] q;");
  ASSERT_FALSE(analyzedQubits);
  ASSERT_FALSE(analyzedQubits.diagnostics.empty());
  EXPECT_NE(analyzedQubits.diagnostics.front().message.find("limit"),
            std::string::npos);
  EXPECT_EQ(analyzedQubits.diagnostics.front().location.filename, "<input>");
  EXPECT_EQ(analyzedQubits.diagnostics.front().location.line, 1);
}

TEST(OpenQASMFrontendTest, PreservesWideBitStringValues) {
  std::string digits(100'001, '0');
  digits.front() = digits.back() = digits[digits.size() - 65] = '1';
  digits.insert(1, "_");
  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; bit[100001] c = \"" + digits + "\";");
  ASSERT_TRUE(analyzed);
  ASSERT_EQ(analyzed.program->bitVectorExpressions.size(), 1);
  EXPECT_EQ(analyzed.program->bitVectorExpressions.front().constant,
            (llvm::APInt(100'001, 1) << 100'000) +
                (llvm::APInt(100'001, 1) << 64) + 1);
}

TEST(OpenQASMFrontendTest, BoundsLargeRegisterExpansionBeforeAllocation) {
  for (const auto* operation : {"reset q;", "reset q[:];", "barrier;"}) {
    SCOPED_TRACE(operation);
    const auto source = std::string("OPENQASM 3.1; "
                                    "qubit[9223372036854775807] q; ") +
                        operation;
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(
                  "register operand expansion exceeds"),
              std::string::npos);
  }
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; qubit[9223372036854775807] q; reset q[-2:-1];"));
}

TEST(OpenQASMFrontendTest, BoundsExpressionAndBlockDepth) {
  std::string flatExpression = "OPENQASM 3.1; int value = 1";
  for (size_t index = 0; index < 256; ++index) {
    flatExpression += " + 1";
  }
  flatExpression += ';';
  auto flat = openqasm::frontend::analyzeOpenQASM(flatExpression);
  ASSERT_FALSE(flat);
  ASSERT_FALSE(flat.diagnostics.empty());
  EXPECT_NE(flat.diagnostics.front().message.find("expression depth"),
            std::string::npos);

  std::string nestedExpression = "OPENQASM 3.1; int value = ";
  nestedExpression.append(257, '(');
  nestedExpression += '1';
  nestedExpression.append(257, ')');
  nestedExpression += ';';
  auto nested = openqasm::frontend::parseOpenQASM(nestedExpression);
  ASSERT_FALSE(nested);
  ASSERT_FALSE(nested.diagnostics.empty());
  EXPECT_NE(nested.diagnostics.front().message.find("expression nesting"),
            std::string::npos);

  std::string nestedBlocks = "OPENQASM 3.1;";
  for (size_t depth = 0; depth < 65; ++depth) {
    nestedBlocks += "if (true) {";
  }
  nestedBlocks += "int value = 0;";
  nestedBlocks.append(65, '}');
  auto blocks = openqasm::frontend::parseOpenQASM(nestedBlocks);
  ASSERT_FALSE(blocks);
  ASSERT_FALSE(blocks.diagnostics.empty());
  EXPECT_NE(blocks.diagnostics.front().message.find("block depth"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, BoundsModifierDepth) {
  std::string modifiers = "OPENQASM 3.1; qubit[66] q;";
  for (size_t depth = 0; depth < 65; ++depth) {
    modifiers += "ctrl @ ";
  }
  modifiers += "x q;";
  auto parsed = openqasm::frontend::parseOpenQASM(modifiers);
  ASSERT_FALSE(parsed);
  ASSERT_FALSE(parsed.diagnostics.empty());
  EXPECT_NE(parsed.diagnostics.front().message.find("modifier depth"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsShadowingBuiltInConstants) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; int pi = 0;",
      "OPENQASM 3.1; if (true) { int tau = 0; }",
      "OPENQASM 3.1; gate g(euler) q { U(euler, 0, 0) q; }",
  });
  for (const auto source : sources) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed) << source.str();
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find("already declared"),
              std::string::npos);
  }
}

TEST(OpenQASMFrontendTest, DynamicWritesDoNotProveWholeRegisterInitialization) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
bit selected = measure q[1];
int i = selected;
if (true) { c[i] = measure q[0]; }
if (c[i]) { x q[0]; }
output bit result;
result = measure q[0];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      source, openqasm::frontend::GatePolicy::Strict);
  ASSERT_FALSE(analyzed);
  EXPECT_NE(analyzed.diagnostics.front().message.find("uninitialized bit"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, SelectsKnownBranchStateForWideRegisters) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit q;
bit[99998] c = 0;
int i = 99997;
int selected;
if (true) {
  c[i] = measure q;
  selected = 1;
} else {
  i = 0;
}
if (c[i] && selected == 1) {}
if (false) {
  i = 0;
} else {
  c[i] = measure q;
}
if (c[i]) {}
output bit result;
result = measure q;
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, DiagnosesUnselectedKnownBranches) {
  auto analyzed = openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
if (true) {
  int valid = 1;
} else {
  int invalid = missing;
}
)qasm");
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find(
                "unknown scalar identifier 'missing'"),
            std::string::npos);
  EXPECT_EQ(analyzed.diagnostics.front().location.line, 6);
}

TEST(OpenQASMFrontendTest, ActivatesStandardGatesSequentially) {
  const auto strict = openqasm::frontend::GatePolicy::Strict;
  auto beforeInclude = openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
qubit q;
x q;
include "stdgates.inc";
)qasm",
                                                           strict);
  ASSERT_FALSE(beforeInclude);

  auto afterInclude = openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
x q;
)qasm",
                                                          strict);
  ASSERT_TRUE(afterInclude) << afterInclude.diagnostics.front().message;

  auto collision = openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
gate x q { U(0, 0, 0) q; }
include "stdgates.inc";
)qasm");
  ASSERT_FALSE(collision);
  ASSERT_FALSE(collision.diagnostics.empty());
  EXPECT_NE(collision.diagnostics.front().message.find("already declared"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, CollectsMultipleRecoverableSyntaxDiagnostics) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit ;
bit ;
)qasm";
  auto parsed = openqasm::frontend::parseOpenQASM(source);
  ASSERT_FALSE(parsed);
  EXPECT_EQ(parsed.diagnostics.size(), 2);
  EXPECT_EQ(parsed.diagnostics[0].location.line, 3);
  EXPECT_EQ(parsed.diagnostics[1].location.line, 4);
}

TEST(OpenQASMFrontendTest, FoldsTypedConstantExpressionFamilies) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
const float circle = pi + tau + euler;
const bool logic = !false && true || false;
const bool bool_equal = true == true;
const bool bool_not_equal = true != false;
const bool equal = 1 == 1;
const bool not_equal = 1 != 2;
const bool less = -1 < 9223372036854775808;
const bool less_equal = 1 <= 1;
const bool greater = 2 > 1;
const bool greater_equal = 2 >= 2;
const float float_arithmetic =
    (1.5 + 2.5) - (3.0 * 0.5) + (4.0 / 2.0) + mod(5.0, 2.0) + pow(2.0, 3.0);
const int integer_arithmetic =
    (1 + 2) - (3 * 1) + (8 / 2) + (5 % 2) + pow(2, 3);
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  EXPECT_TRUE(analyzed.program->body.empty());
}

TEST(OpenQASMFrontendTest, FoldsFixedAngleConversionsAndArithmetic) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
const float two_pi = 6.283185307179586;
angle[8] halfway = angle[8](two_pi * (127.0 / 512.0));
const angle[4] negative = angle[4](-pi / 8.0);
const angle[4] multi_turn = angle[4](tau + pi / 2.0);
const angle[1] width_one = angle[1](pi);
const angle[4] a = angle[4](7.0 * pi / 8.0);
const angle[4] b = angle[4](pi / 8.0);
const angle[8] widened = angle[8](b);
const angle[8] mixed_width = widened + b;
const angle[3] tie_even_down = angle[3](b);
const angle[3] tie_even_up = angle[3](angle[4](3.0 * pi / 8.0));
const angle[4] sum = a + b;
const angle[4] difference = b - a;
const angle[4] product = 2 * b;
const angle[4] quotient = a / 2;
const angle[4] negated = -b;
angle smallest_default = angle(tau / 4503599627370496.0);
const angle[52] huge = angle[52](1e300);
const angle[52] subnormal = angle[52](5e-324);
qubit q;
rx(halfway) q;
rx(negative) q;
rx(multi_turn) q;
rx(width_one) q;
rx(widened) q;
rx(mixed_width) q;
rx(tie_even_down) q;
rx(tie_even_up) q;
rx(sum) q;
rx(difference) q;
rx(product) q;
rx(quotient) q;
rx(negated) q;
rx(smallest_default) q;
rx(huge) q;
rx(subnormal) q;
rx(sin(a)) q;
rx(sin(angle[4](pi / 8.0))) q;
if (a > b && b < a && a == 7.0 * pi / 8.0) { x q; }
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;

  const auto defaultStep = std::ldexp(2.0 * std::numbers::pi, -52);
  const std::array expectedParameters{
      std::numbers::pi / 2.0,
      15.0 * std::numbers::pi / 8.0,
      std::numbers::pi / 2.0,
      std::numbers::pi,
      std::numbers::pi / 8.0,
      std::numbers::pi / 4.0,
      0.0,
      std::numbers::pi / 2.0,
      std::numbers::pi,
      5.0 * std::numbers::pi / 4.0,
      std::numbers::pi / 4.0,
      3.0 * std::numbers::pi / 8.0,
      15.0 * std::numbers::pi / 8.0,
      defaultStep,
      3985068968215732.0 * defaultStep,
      0.0,
      std::sin(7.0 * std::numbers::pi / 8.0),
      std::sin(std::numbers::pi / 8.0),
  };
  size_t parameterIndex = 0;
  bool sawTrueCondition = false;
  for (const auto statement : analyzed.program->body) {
    const auto& data = analyzed.program->statements[statement].data;
    if (const auto* application =
            std::get_if<openqasm::frontend::GateApplication>(&data);
        application != nullptr && !application->parameters.empty()) {
      ASSERT_LT(parameterIndex, expectedParameters.size());
      const auto& parameter =
          analyzed.program->expressions.at(application->parameters.front());
      ASSERT_EQ(parameter.type, openqasm::frontend::ScalarType::Angle);
      const auto& value =
          parameter.kind == openqasm::frontend::ExpressionKind::Cast
              ? analyzed.program->expressions.at(parameter.lhs)
              : parameter;
      ASSERT_EQ(value.kind, openqasm::frontend::ExpressionKind::Constant);
      EXPECT_DOUBLE_EQ(std::get<double>(value.constant),
                       expectedParameters[parameterIndex]);
      ++parameterIndex;
    }
    if (const auto* conditional =
            std::get_if<openqasm::frontend::IfStatement>(&data)) {
      const auto& condition =
          analyzed.program->conditions.at(conditional->condition);
      sawTrueCondition =
          condition.kind == openqasm::frontend::ConditionKind::Literal &&
          condition.literal;
    }
  }
  EXPECT_EQ(parameterIndex, expectedParameters.size());
  EXPECT_TRUE(sawTrueCondition);
  EXPECT_TRUE(analyzed.program->scalars.empty());
  EXPECT_TRUE(analyzed.program->outputs.empty());
}

TEST(OpenQASMFrontendTest, RejectsUnsupportedFixedAnglePrograms) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; angle[0] a = pi;",
      "OPENQASM 3.1; angle[53] a = pi;",
      "OPENQASM 3.1; angle a;",
      "OPENQASM 3.1; float f = 0.5; angle[8] a = f;",
      "OPENQASM 3.1; angle[8] a = pi; a = pi / 2;",
      "OPENQASM 3.1; float f = 0.5; const angle[8] a = angle[8](f);",
      "OPENQASM 3.1; const angle[8] a = angle[8](pi); const angle[8] b = a / "
      "a;",
      "OPENQASM 3.1; const angle[8] a = angle[8](pi); const angle[8] b = a * "
      "256;",
      "OPENQASM 3.1; output angle[8] result;",
      "OPENQASM 3.1; float theta = pi; qubit q; rx(angle[8](theta)) q;",
      "OPENQASM 3.1; const angle[8] a = angle[8](pi); const bool bad = a == 1;",
      "OPENQASM 3.1; const angle[8] a = angle[8](pi); const angle[8] bad = a + "
      "pi;",
  });

  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
  }
}

TEST(OpenQASMFrontendTest, UsesSpecificationTypesForRealConstantsAndArcTrig) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
const float circle = pi + tau;
const float inverse = arccos(0.5) + arcsin(0.5) + arctan(0.5);
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  EXPECT_TRUE(analyzed.program->body.empty());
}

TEST(OpenQASMFrontendTest, AppliesC99SignedUnsignedConstantPromotion) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
const uint maximum = 18446744073709551615;
const uint one = 1;
output bool result;
result = maximum + 1 == 0 && -one == maximum &&
         !(-1 < maximum) && -uint[8](1) < 0 &&
         float(-uint[8](1)) == -1.0;
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  const auto& assignment =
      std::get<openqasm::frontend::ScalarAssignmentStatement>(
          analyzed.program->statements[analyzed.program->body.back()].data);
  ASSERT_TRUE(assignment.condition);
  const auto& result = analyzed.program->conditions[*assignment.condition];
  ASSERT_EQ(result.kind, openqasm::frontend::ConditionKind::Literal);
  EXPECT_TRUE(result.literal);
}

TEST(OpenQASMFrontendTest, FoldsUnsignedAndMixedNumericConstantOperators) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
const uint operand = 9;
const uint added = operand + 4;
const uint subtracted = operand - 4;
const uint multiplied = operand * 4;
const uint divided = operand / 4;
const uint remainder = operand % 4;
const uint builtin_remainder = mod(operand, 4);
const uint powered = operand ** 2;
const uint builtin_powered = pow(operand, 2);
qubit q;
rx(added) q;
rx(subtracted) q;
rx(multiplied) q;
rx(divided) q;
rx(remainder) q;
rx(builtin_remainder) q;
rx(powered) q;
rx(builtin_powered) q;
if (1.5 < operand) { x q; }
if (operand <= 9.0) { x q; }
if (10.0 > operand) { x q; }
if (operand >= 9.0) { x q; }
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;

  constexpr std::array<uint64_t, 8> expectedParameters{
      13, 5, 36, 2, 1, 1, 81, 81,
  };
  size_t parameterIndex = 0;
  size_t trueConditions = 0;
  for (const auto statement : analyzed.program->body) {
    const auto& data = analyzed.program->statements[statement].data;
    if (const auto* application =
            std::get_if<openqasm::frontend::GateApplication>(&data);
        application != nullptr && !application->parameters.empty()) {
      ASSERT_LT(parameterIndex, expectedParameters.size());
      ASSERT_EQ(application->parameters.size(), 1);
      const auto& parameter =
          analyzed.program->expressions[application->parameters.front()];
      ASSERT_EQ(parameter.kind, openqasm::frontend::ExpressionKind::Cast);
      ASSERT_EQ(parameter.type, openqasm::frontend::ScalarType::Angle);
      const auto& operand = analyzed.program->expressions[parameter.lhs];
      ASSERT_EQ(operand.kind, openqasm::frontend::ExpressionKind::Constant);
      ASSERT_EQ(operand.type, openqasm::frontend::ScalarType::Uint);
      EXPECT_EQ(std::get<uint64_t>(operand.constant),
                expectedParameters[parameterIndex]);
      ++parameterIndex;
    }
    if (const auto* conditional =
            std::get_if<openqasm::frontend::IfStatement>(&data)) {
      const auto& condition =
          analyzed.program->conditions[conditional->condition];
      ASSERT_EQ(condition.kind, openqasm::frontend::ConditionKind::Literal);
      trueConditions += static_cast<size_t>(condition.literal);
    }
  }
  EXPECT_EQ(parameterIndex, expectedParameters.size());
  EXPECT_EQ(trueConditions, 4);
}

TEST(OpenQASMFrontendTest, PromotesReleasedConstInitializerSubset) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
const bool bool_value = true;
const bool bool_copy = bool_value;
const int int_from_bool = bool_value;
const uint uint_from_bool = bool_value;
const float float_from_bool = bool_value;
const int int_value = 4;
const int int_copy = int_value;
const uint uint_from_int = int_value;
const float float_from_int = int_value;
const uint u = 4;
const uint uint_copy = u;
const int int_from_uint = u;
const uint largest_representable_uint = 9223372036854775807;
const int largest_representable_int = largest_representable_uint;
const float float_from_uint = u;
const float float_value = 4.0;
const float float_copy = float_value;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  EXPECT_TRUE(analyzed.program->body.empty());
}

TEST(OpenQASMFrontendTest, RejectsInvalidConstInitializerPromotions) {
  struct InvalidPromotion {
    llvm::StringRef source;
    llvm::StringRef diagnostic;
  };
  constexpr auto promotions = std::to_array<InvalidPromotion>({
      {
          .source = "OPENQASM 3.1; const bool value = 1;",
          .diagnostic = "'int' cannot",
      },
      {
          .source = "OPENQASM 3.1; const bool value = 1.0;",
          .diagnostic = "'float' cannot",
      },
      {
          .source = "OPENQASM 3.1; const int value = 1.0;",
          .diagnostic = "'float' cannot",
      },
      {
          .source = "OPENQASM 3.1; const uint value = 1.0;",
          .diagnostic = "'float' cannot",
      },
      {
          .source = "OPENQASM 3.1; const uint value = -1;",
          .diagnostic = "'int' cannot",
      },
      {
          .source = "OPENQASM 3.1; const uint source = 9223372036854775808; "
                    "const int "
                    "value = source;",
          .diagnostic = "'uint' cannot",
      },
  });

  for (const auto& promotion : promotions) {
    SCOPED_TRACE(promotion.source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(promotion.source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(promotion.diagnostic),
              std::string::npos);
  }

  auto nonConstant = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; int source = 1; const int value = source;");
  ASSERT_FALSE(nonConstant);
  ASSERT_FALSE(nonConstant.diagnostics.empty());
  EXPECT_NE(nonConstant.diagnostics.front().message.find(
                "requires a constant initializer"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RecordsResolvedConversionsInTypedExpressions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
int mutable_int = 2.5;
bool mutable_bool = 3;
float mutable_float = true;
uint mutable_uint = -1;
mutable_int = mutable_float;
mutable_bool = mutable_int;
mutable_float = mutable_uint;
mutable_uint = mutable_bool;
qubit q;
rx(mutable_int + mutable_float) q;
if (mutable_bool) { x q; }
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_GE(analyzed.program->statements.size(), 5);

  const auto& declaration =
      std::get<openqasm::frontend::ScalarDeclarationStatement>(
          analyzed.program->statements[0].data);
  ASSERT_TRUE(declaration.initializer);
  EXPECT_EQ(analyzed.program->expressions[*declaration.initializer].kind,
            openqasm::frontend::ExpressionKind::Cast);

  const auto& assignment =
      std::get<openqasm::frontend::ScalarAssignmentStatement>(
          analyzed.program->statements[4].data);
  ASSERT_TRUE(assignment.value);
  EXPECT_EQ(analyzed.program->expressions[*assignment.value].kind,
            openqasm::frontend::ExpressionKind::Cast);
}

TEST(OpenQASMFrontendTest, RejectsInvalidProgramsAcrossSemanticFamilies) {
  struct InvalidSource {
    llvm::StringRef name;
    llvm::StringRef source;
  };
  const auto fixtures = std::to_array<InvalidSource>({
      {
          .name = "duplicate-scalar",
          .source = "OPENQASM 3.1; int value; int value;",
      },
      {.name = "unknown-assignment", .source = "OPENQASM 3.1; value = 1;"},
      {
          .name = "const-assignment",
          .source = "OPENQASM 3.1; const int value = 1; value = 2;",
      },
      {
          .name = "negated-signed-minimum",
          .source = "OPENQASM 3.1; const int minimum = -9223372036854775808; "
                    "const int "
                    "value = -minimum;",
      },
      {
          .name = "negation-overflow",
          .source = "OPENQASM 3.1; const int value = -9223372036854775809;",
      },
      {
          .name = "constant-bool-arithmetic",
          .source = "OPENQASM 3.1; const bool value = true + false;",
      },
      {
          .name = "mixed-bool-comparison",
          .source = "OPENQASM 3.1; const bool value = 1 < true;",
      },
      {
          .name = "non-finite-constant-math",
          .source = "OPENQASM 3.1; const float value = sqrt(-1.0);",
      },
      {
          .name = "float-division-by-zero",
          .source = "OPENQASM 3.1; const float value = 1.0 / 0.0;",
      },
      {
          .name = "float-modulo-by-zero",
          .source = "OPENQASM 3.1; const float value = 1.0 % 0.0;",
      },
      {
          .name = "float-percent",
          .source = "OPENQASM 3.1; const float value = 5.0 % 2.0;",
      },
      {
          .name = "integer-division-by-zero",
          .source = "OPENQASM 3.1; const int value = 1 / 0;",
      },
      {
          .name = "integer-division-overflow",
          .source =
              "OPENQASM 3.1; const int value = -9223372036854775808 / -1;",
      },
      {
          .name = "integer-modulo-by-zero",
          .source = "OPENQASM 3.1; const int value = 1 % 0;",
      },
      {
          .name = "integer-modulo-overflow",
          .source =
              "OPENQASM 3.1; const int value = -9223372036854775808 % -1;",
      },
      {
          .name = "negative-integer-power",
          .source = "OPENQASM 3.1; const int value = 2 ** -1;",
      },
      {
          .name = "integer-add-overflow",
          .source = "OPENQASM 3.1; const int value = 9223372036854775807 + 1;",
      },
      {
          .name = "integer-subtract-overflow",
          .source = "OPENQASM 3.1; const int value = -9223372036854775808 - 1;",
      },
      {
          .name = "integer-multiply-overflow",
          .source = "OPENQASM 3.1; const int value = 9223372036854775807 * 2;",
      },
      {
          .name = "bool-ordering",
          .source =
              "OPENQASM 3.1; bool left = true; bool right = false; if (left < "
              "right) {}",
      },
      {.name = "zero-register", .source = "OPENQASM 3.1; qubit[0] q;"},
      {.name = "negative-register", .source = "OPENQASM 3.1; qubit[-1] q;"},
      {
          .name = "dynamic-register-size",
          .source = "OPENQASM 3.1; int size = 2; qubit[size] q;",
      },
      {.name = "float-register-size", .source = "OPENQASM 3.1; qubit[1.5] q;"},
      {
          .name = "out-of-bounds-qubit",
          .source = "OPENQASM 3.1; qubit[2] q; x q[2];",
      },
      {
          .name = "float-qubit-index",
          .source = "OPENQASM 3.1; qubit[2] q; x q[1.0];",
      },
      {
          .name = "measurement-width",
          .source = "OPENQASM 3.1; qubit[2] q; bit[3] c; c = measure q;",
      },
      {.name = "unknown-reset", .source = "OPENQASM 3.1; reset missing;"},
      {.name = "unknown-barrier", .source = "OPENQASM 3.1; barrier missing;"},
      {
          .name = "duplicate-gate-parameter",
          .source = "OPENQASM 3.1; gate custom(a, a) q { U(a, 0, 0) q; }",
      },
      {
          .name = "duplicate-gate-qubit",
          .source = "OPENQASM 3.1; gate custom q, q { cx q, q; }",
      },
      {
          .name = "duplicate-custom-gate",
          .source = "OPENQASM 3.1; gate custom q {} gate custom q {}",
      },
      {
          .name = "custom-gate-conflicts-with-import",
          .source = "OPENQASM 3.1; include \"stdgates.inc\"; gate x q {}",
      },
      {
          .name = "wrong-gate-parameter-count",
          .source = "OPENQASM 3.1; qubit q; rx(1, 2) q;",
      },
      {
          .name = "wrong-gate-qubit-count",
          .source = "OPENQASM 3.1; qubit q; cx q;",
      },
      {
          .name = "negative-control-count",
          .source = "OPENQASM 3.1; qubit[2] q; ctrl(-1) @ x q[0], q[1];",
      },
      {
          .name = "dynamic-control-count",
          .source =
              "OPENQASM 3.1; int n = 1; qubit[2] q; ctrl(n) @ x q[0], q[1];",
      },
      {
          .name = "non-integer-range",
          .source = "OPENQASM 3.1; for int i in [0.0:1.0] {}",
      },
      {
          .name = "non-bool-condition",
          .source = "OPENQASM 3.1; int value = 1; if (value) {}",
      },
      {
          .name = "bool-compound-assignment",
          .source = "OPENQASM 3.1; bool value = true; value += false;",
      },
      {
          .name = "uninitialized-scalar",
          .source = "OPENQASM 3.1; int x; int y = x + 1;",
      },
      {.name = "self-initialization", .source = "OPENQASM 3.1; int x = x + 1;"},
      {
          .name = "uninitialized-condition",
          .source = "OPENQASM 3.1; bool ready; if (ready) {}",
      },
      {
          .name = "partially-initialized-branch",
          .source = "OPENQASM 3.1; qubit q; bit choose = measure q; int x; if "
                    "(choose) "
                    "{ x = 1; } int y = x;",
      },
      {
          .name = "forward-gate-call",
          .source = "OPENQASM 3.1; qubit q; later q; gate later a { x a; }",
      },
      {
          .name = "forward-gate-in-definition",
          .source =
              "OPENQASM 3.1; gate first q { second q; } gate second q { x q; }",
      },
      {
          .name = "hardware-qubit-in-gate",
          .source = "OPENQASM 3.1; gate invalid q { x $0; }",
      },
      {
          .name = "negative-index-out-of-bounds",
          .source = "OPENQASM 3.1; qubit[2] q; x q[-3];",
      },
      {
          .name = "bool-gate-parameter",
          .source = "OPENQASM 3.1; bool value = true; qubit q; rx(value) q;",
      },
      {
          .name = "local-qubit",
          .source = "OPENQASM 3.1; bool value = true; if (value) { qubit q; }",
      },
      {
          .name = "local-output",
          .source =
              "OPENQASM 3.1; bool value = true; if (value) { output bit c; }",
      },
  });

  for (const auto& fixture : fixtures) {
    SCOPED_TRACE(fixture.name.str());
    auto parsed = openqasm::frontend::parseOpenQASM(fixture.source);
    ASSERT_TRUE(parsed) << parsed.diagnostics.front().message;
    auto analyzed = openqasm::frontend::analyzeOpenQASM(*parsed.program);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_FALSE(analyzed.diagnostics.front().message.empty());
  }
}

TEST(OpenQASMFrontendTest, TracksDefiniteStateAndBlockLocalBits) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
int fromTrueBranch;
if (true) { fromTrueBranch = 1; }
int fromSelectedElse;
if (false) { fromSelectedElse = 1; } else { fromSelectedElse = 2; }
bit choose = measure q[0];
int fromBothBranches;
if (choose) { fromBothBranches = 1; } else { fromBothBranches = 2; }
int fromNonemptyLoop;
for int iteration in [0:0] { fromNonemptyLoop = iteration; }
int combined = fromTrueBranch + fromSelectedElse + fromBothBranches +
               fromNonemptyLoop;
if (true) {
  bit local = measure q[0];
  if (local) { x q[1]; }
}
bit branch;
if (true) { branch = measure q[0]; }
bit loop;
for int i in [0:0] { loop = measure q[i]; }
if (branch && loop && combined >= 4) { h q[1]; }
output bit[2] result;
result = measure q;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      source, openqasm::frontend::GatePolicy::Strict);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->outputs.size(), 1);
  EXPECT_EQ(analyzed.program->outputs.front().kind,
            openqasm::frontend::OutputKind::BitRegister);
  EXPECT_EQ(
      analyzed.program->registers[analyzed.program->outputs.front().symbol]
          .name,
      "result");
}

TEST(OpenQASMFrontendTest, RejectsSignedMinimumDivisionAndModuloOverflow) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; const int minimum = -9223372036854775808; "
      "const int value = minimum / -1;",
      "OPENQASM 3.1; const int minimum = -9223372036854775808; "
      "const int value = minimum % -1;",
  });
  for (const auto source : sources) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find("overflows"),
              std::string::npos);
  }
}

TEST(OpenQASMFrontendTest, AcceptsAllScalarOperatorsAndComparisonPredicates) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit[4] q;
int signedValue = 7;
uint unsignedValue = 8;
float realValue = 0.5;
bool enabled = true;
signedValue = -signedValue + 2 * 3 - 1;
signedValue /= 2;
signedValue %= 3;
signedValue = signedValue ** 2;
unsignedValue = unsignedValue + 1;
unsignedValue /= 2;
unsignedValue %= 3;
unsignedValue = unsignedValue ** 2;
realValue = -realValue + 2.0 * 3.0 - 1.0;
realValue /= 2.0;
realValue = mod(realValue, 3.0);
realValue = realValue ** 2.0;
float functions = arccos(realValue) + arcsin(realValue) + arctan(realValue) +
                  sin(signedValue) + cos(unsignedValue) + tan(realValue) +
                  exp(realValue) + log(realValue) + sqrt(realValue);
enabled = signedValue != 0 && realValue >= 0.0;
if (signedValue == 0) { x q[0]; }
if (signedValue != 0) { x q[0]; }
if (signedValue < 0) { x q[0]; }
if (signedValue <= 0) { x q[0]; }
if (signedValue > 0) { x q[0]; }
if (signedValue >= 0) { x q[0]; }
if (unsignedValue == 0) { x q[1]; }
if (unsignedValue != 0) { x q[1]; }
if (unsignedValue < 1) { x q[1]; }
if (unsignedValue <= 1) { x q[1]; }
if (unsignedValue > 1) { x q[1]; }
if (unsignedValue >= 1) { x q[1]; }
if (signedValue < unsignedValue) { x q[1]; }
if (realValue == 0.0) { x q[2]; }
if (realValue != 0.0) { x q[2]; }
if (realValue < 0.0) { x q[2]; }
if (realValue <= 0.0) { x q[2]; }
if (realValue > 0.0) { x q[2]; }
if (realValue >= 0.0) { x q[2]; }
bit[3] scratch;
scratch[0] = measure q[0];
scratch[1] = measure q[1];
scratch[2] = measure q[2];
for uint i in [0:2] {
  scratch[i] = measure q[i];
  if (scratch[i] || !enabled) { h q[3]; }
}
rx(functions) q[3];
output bit[4] result;
result = measure q;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, ConstantEvaluationShortCircuitsLogicalOperands) {
  auto analyzed = openqasm::frontend::analyzeOpenQASM(R"qasm(
OPENQASM 3.1;
bool andValue = false && (1 / 0 == 0);
bool orValue = true || (1 / 0 == 0);
)qasm");
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->scalars.size(), 2);
  ASSERT_EQ(analyzed.program->conditions.size(), 2);
  EXPECT_EQ(analyzed.program->conditions[0].kind,
            openqasm::frontend::ConditionKind::Literal);
  EXPECT_FALSE(analyzed.program->conditions[0].literal);
  EXPECT_EQ(analyzed.program->conditions[1].kind,
            openqasm::frontend::ConditionKind::Literal);
  EXPECT_TRUE(analyzed.program->conditions[1].literal);

  auto invalid = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; const bool value = false && (1 / 0);");
  ASSERT_FALSE(invalid);
  ASSERT_FALSE(invalid.diagnostics.empty());
  EXPECT_NE(invalid.diagnostics.front().message.find(
                "logical operators require bool operands"),
            std::string::npos);
  EXPECT_EQ(invalid.diagnostics.front().message.find("division by zero"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsMeasurementsInGeneralExpressions) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; qubit q; if (measure q) {}",
      "OPENQASM 3.1; qubit q; bool value = measure q && true;",
      "OPENQASM 3.1; qubit q; output bit value = measure q;",
      "OPENQASM 3.1; qubit q; bit value; value += measure q;",
  });
  for (const auto source : sources) {
    auto parsed = openqasm::frontend::parseOpenQASM(source);
    ASSERT_FALSE(parsed) << source.str();
    ASSERT_FALSE(parsed.diagnostics.empty());
  }
}

TEST(OpenQASMFrontendTest, AcceptsMixedPhysicalAndDeclaredQubits) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; qubit q; x q; x $0;",
      "OPENQASM 3.1; x $0; qubit q; x q;",
  });
  for (const auto source : sources) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    EXPECT_TRUE(analyzed) << source.str();
  }
}

TEST(OpenQASMFrontendTest, SkipsOpenQASM2StdlibGateRedefinition) {
  // OpenQASM 2.0 programs often repeat standard library gate definitions; keep
  // the standard-library entry and drop the duplicate body.
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
gate sx a { U(pi/2, -pi/2, pi/2) a; }
sx q[0];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  EXPECT_TRUE(llvm::none_of(analyzed.program->gates, [](const auto& gate) {
    return gate.name == "sx";
  }));
}

TEST(OpenQASMFrontendTest, RejectsOpenQASM3StdlibGateShadowing) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
gate sx a { U(pi/2, -pi/2, pi/2) a; }
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("already declared"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, PrefersMatchingCompatibilityGateCatalogEntries) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
include "stdgates.inc";
gate r(theta, phi) q {
  x q;
}
qubit q;
r(0.5, 0.25) q;
)qasm";

  auto compatible = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(compatible) << compatible.diagnostics.front().message;
  EXPECT_TRUE(llvm::none_of(compatible.program->gates,
                            [](const auto& gate) { return gate.name == "r"; }));

  auto strict = openqasm::frontend::analyzeOpenQASM(
      source, openqasm::frontend::GatePolicy::Strict);
  ASSERT_TRUE(strict) << strict.diagnostics.front().message;
  EXPECT_TRUE(llvm::any_of(strict.program->gates,
                           [](const auto& gate) { return gate.name == "r"; }));
}

TEST(OpenQASMFrontendTest, RejectsCompatibilityGateSignatureMismatch) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"qasm(OPENQASM 3.1;
gate r(theta) q {}
)qasm",
      R"qasm(OPENQASM 3.1;
gate r(theta, phi) q0, q1 {}
)qasm",
  });
  for (const auto source : sources) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed) << source.str();
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(
                  "does not match its compatibility signature"),
              std::string::npos);
  }
}

TEST(OpenQASMFrontendTest, AcceptsOpenQASM2PartialClassicalRegisterIf) {
  // Classic OpenQASM 2.0: if (c == k) after measuring only some bits of c.
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
measure q[0] -> c[0];
if(c==1) x q[1];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, AcceptsWideIntegerLiterals) {
  constexpr const char* binary = "0b1000000_00000000_00000000_00000000_"
                                 "00000000_00000000_00000000_00000000_00001001";
  for (const auto* literal : {
           "1180591620717411303433",
           "1_180_591_620_717_411_303_433",
           "01180591620717411303433",
           "0X40_0000000000000009",
           "0x40_0000000000000009",
           "0o200000000000000000000011",
           binary,
       }) {
    for (const auto& source : {
             std::string("OPENQASM 2.0; qreg q[1]; creg c[80]; if(c == ") +
                 literal + ") U(0,0,0) q[0];",
             std::string("OPENQASM 3.1; bit[80] c = ") + literal + ";",
         }) {
      SCOPED_TRACE(source);
      auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
      ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
      EXPECT_TRUE(llvm::any_of(
          analyzed.program->bitVectorExpressions, [](const auto& value) {
            return value.kind ==
                       openqasm::frontend::BitVectorExpressionKind::Constant &&
                   value.width == 80 &&
                   value.constant == ((llvm::APInt(80, 1) << 70) + 9);
          }));
    }
  }
}

TEST(OpenQASMFrontendTest, PromotesNarrowUnsignedBitRegisterCastToInt) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
qubit[2] q;
bit[2] value = measure q;
if (uint[2](value) < -1) {}
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  const auto comparison =
      llvm::find_if(analyzed.program->conditions, [](const auto& condition) {
        return condition.kind == openqasm::frontend::ConditionKind::Comparison;
      });
  ASSERT_NE(comparison, analyzed.program->conditions.end());
  EXPECT_EQ(analyzed.program->expressions[comparison->comparisonLhs].type,
            openqasm::frontend::ScalarType::Int);
  EXPECT_EQ(analyzed.program->expressions[comparison->comparisonRhs].type,
            openqasm::frontend::ScalarType::Int);
}

TEST(OpenQASMFrontendTest, RejectsUnsupportedBitRegisterExpressionOperands) {
  struct InvalidExpression {
    llvm::StringRef source;
    llvm::StringRef diagnostic;
  };
  constexpr auto invalidExpressions = std::to_array<InvalidExpression>({
      {
          .source = "OPENQASM 3.1; qubit[3] q; bit[3] value = measure q; "
                    "if ((value ^ 8) == 0) {}",
          .diagnostic = "fit the operand width",
      },
      {
          .source = "OPENQASM 3.1; qubit[3] q; bit[3] value = measure q; "
                    "int distance = 1; "
                    "if ((value << distance) == 0) {}",
          .diagnostic = "must have unsigned integer type",
      },
      {
          .source = "OPENQASM 3.1; qubit[3] q; bit[3] value = measure q; "
                    "if ((value >> -1) == 0) {}",
          .diagnostic = "must be nonnegative",
      },
  });

  for (const auto& invalid : invalidExpressions) {
    SCOPED_TRACE(invalid.source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(invalid.source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(invalid.diagnostic),
              std::string::npos)
        << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest, RejectsInvalidSizedBitRegisterCasts) {
  struct InvalidCast {
    llvm::StringRef source;
    llvm::StringRef diagnostic;
  };
  constexpr auto invalidCasts = std::to_array<InvalidCast>({
      {
          .source = "OPENQASM 3.1; qubit[2] q; bit[2] value = measure q; "
                    "uint result = uint[3](value);",
          .diagnostic = "must match the bit-register width",
      },
      {
          .source = "OPENQASM 3.1; qubit[65] q; bit[65] value = measure q; "
                    "uint result = uint[65](value);",
          .diagnostic = "supports widths from 1 through 64",
      },
      {
          .source = "OPENQASM 3.1; qubit[65] q; bit[65] value = measure q; "
                    "uint result = uint[64](uint[66](value));",
          .diagnostic = "must match the bit-register width",
      },
      {
          .source = "OPENQASM 3.1; bit[65] value; "
                    "uint result = uint[64](uint[65](value));",
          .diagnostic = "has not been initialized",
      },
      {
          .source = "OPENQASM 3.1; bit[65] value; "
                    "uint result = uint[64](uint[65](value) + 1);",
          .diagnostic = "supports widths from 1 through 64",
      },
      {
          .source = "OPENQASM 3.1; bit[2] value; "
                    "uint result = uint[2](value);",
          .diagnostic = "has not been initialized",
      },
      {
          .source = "OPENQASM 3.1; bit[2] value; "
                    "uint result = uint(value);",
          .diagnostic = "has not been initialized",
      },
      {
          .source = "OPENQASM 3.1; uint width = 2; bit[2] value; "
                    "uint result = uint[width](value);",
          .diagnostic = "must be a constant integer expression",
      },
      {
          .source = "OPENQASM 3.1; bit[2] value; "
                    "uint result = uint[true](value);",
          .diagnostic = "must be an integer expression",
      },
  });

  for (const auto& invalid : invalidCasts) {
    SCOPED_TRACE(invalid.source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(
        invalid.source, openqasm::frontend::GatePolicy::Strict);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find(invalid.diagnostic),
              std::string::npos)
        << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest,
     FoldsNonFittingWideIntegerOpenQASM2RegisterCondition) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[80];
measure q[0] -> c[0];
if(c==123456789012345678901234567890) x q[0];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  const openqasm::frontend::IfStatement* conditional = nullptr;
  for (const auto statement : analyzed.program->body) {
    conditional = std::get_if<openqasm::frontend::IfStatement>(
        &analyzed.program->statements[statement].data);
    if (conditional != nullptr) {
      break;
    }
  }
  ASSERT_NE(conditional, nullptr);
  const auto& condition = analyzed.program->conditions[conditional->condition];
  ASSERT_EQ(condition.kind, openqasm::frontend::ConditionKind::Literal);
  EXPECT_FALSE(condition.literal);
}

TEST(OpenQASMFrontendTest, AcceptsNarrowConstantAgainstWideOpenQASM2Register) {
  // Zero-extend a narrow constant across the full >64-bit register.
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[80];
measure q[0] -> c[0];
if(c==1) x q[0];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  // Truncating to 64 bits would omit the leading zero bits.
  EXPECT_TRUE(
      llvm::any_of(analyzed.program->bitVectorExpressions, [](const auto& c) {
        return c.kind ==
                   openqasm::frontend::BitVectorExpressionKind::Constant &&
               c.constant.getBitWidth() == 80U && c.constant == 1U;
      }));
}

TEST(OpenQASMFrontendTest, RejectsNegativeOpenQASM2RegisterCondition) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[2];
if(c==-1) x q[0];
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("unsigned integer"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsWideIntegerLiteralInOrdinaryConstants) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; int value = 999999999999999999999999999999;",
      "OPENQASM 3.1; int value = 999_999_999_999_999_999_999_999_999_999;",
  });
  for (const auto source : sources) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed) << source.str();
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find("exceeds 64-bit"),
              std::string::npos)
        << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest,
     RejectsWideIntegerLiteralInShortCircuitedConstantOperands) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; const bool value = false && "
      "(999999999999999999999999999999 == 0);",
      "OPENQASM 3.1; const bool value = true || "
      "(999999999999999999999999999999 == 0);",
  });
  for (const auto source : sources) {
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed) << source.str();
    ASSERT_FALSE(analyzed.diagnostics.empty());
    EXPECT_NE(analyzed.diagnostics.front().message.find("exceeds 64-bit"),
              std::string::npos)
        << analyzed.diagnostics.front().message;
  }
}

TEST(OpenQASMFrontendTest, BoundsAffineProofWorkAcrossAssignments) {
  std::string source = "OPENQASM 3.1; int a = 1;";
  for (size_t i = 0; i < 60; ++i) {
    source += "a = a + a;";
  }
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, DeduplicatesLargeStaticControlledGateOperands) {
  constexpr size_t width = 16000;
  std::string source = "OPENQASM 3.1; qubit[" + std::to_string(width) +
                       "] q; ctrl(" + std::to_string(width - 1) + ") @ x ";
  for (size_t i = 0; i < width; ++i) {
    source += "q[" + std::to_string(i) + "]" + (i + 1 == width ? ";" : ",");
  }
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(source));
  source.replace(source.rfind("q["), std::string::npos, "q[0];");
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(source));
}

TEST(OpenQASMFrontendTest, AcceptsExactWidthBitStringsAndFloatCasts) {
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; bit[5] b = \"10_001\"; float f = float(int[64](1));"));
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; bit[4] b = \"10_001\";"));
  EXPECT_FALSE(
      openqasm::frontend::analyzeOpenQASM("OPENQASM 3.1; bit[3] b = \"102\";"));
  EXPECT_FALSE(
      openqasm::frontend::analyzeOpenQASM("OPENQASM 3.1; bit b = \"_\";"));
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; float f = float[32](1);"));
}

} // namespace

TEST(OpenQASMFrontendTest, RoundsDecimalFloatLiteralsCorrectly) {
  struct Literal {
    llvm::StringLiteral spelling;
    double value;
  };
  // Compiler literals are correctly rounded; subnormals and underflow take
  // the out-of-range path of the conversion.
  constexpr auto literals = std::to_array<Literal>({
      {"0.1", 0.1},
      {".5", 0.5},
      {"5.", 5.0},
      {"1E+3", 1e3},
      {"1e-3", 1e-3},
      {"1_2.3_4e+1_0", 12.34e10},
      {"3.14159265358979323846264338327950288", std::numbers::pi},
      {"0.30000000000000004", 0.30000000000000004},
      {"1.7976931348623157e308", 1.7976931348623157e308},
      {"2.2250738585072014e-308", 2.2250738585072014e-308},
      {"4.9e-324", 4.9e-324},
      {"1e-400", 0.0},
  });
  for (const auto& literal : literals) {
    SCOPED_TRACE(literal.spelling.str());
    const std::string source = "OPENQASM 3.1; include \"stdgates.inc\"; "
                               "qubit q; rx(" +
                               literal.spelling.str() + ") q;";
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
    const auto* application = std::get_if<openqasm::frontend::GateApplication>(
        &analyzed.program->statements[analyzed.program->body.back()].data);
    ASSERT_NE(application, nullptr);
    const auto& parameter =
        analyzed.program->expressions.at(application->parameters.front());
    const auto& value =
        parameter.kind == openqasm::frontend::ExpressionKind::Cast
            ? analyzed.program->expressions.at(parameter.lhs)
            : parameter;
    ASSERT_EQ(value.kind, openqasm::frontend::ExpressionKind::Constant);
    EXPECT_EQ(std::get<double>(value.constant), literal.value);
  }
}
