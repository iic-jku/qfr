/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Target/Quake/TranslateQuakeToQC.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mqt::test::compiler {

static void expectQuakeShots(std::string_view source, const std::string& row) {
  auto context = mlir::createCompilerContext();
  auto qc = mlir::QCProgram::fromQuakeString(source, context);
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_EQ(qc->context(), context);
  auto qir = std::move(*qc).intoQIR(mlir::QIRProfile::Base);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto llvmIR = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR));
  auto session = value(::qir::JitSession::create(
      *llvmIR, "quake", ::qir::Execution::Sampling, 42, nullptr));
  std::vector<std::string> rows;
  ASSERT_EQ(value(session->sample(8, rows)), 0);
  EXPECT_EQ(rows, std::vector<std::string>(8, row));
}

TEST(QuakeImport, PreservesPrecisionAndOrdersSparseMeasurements) {
  // The angle is π modulo 2π in f64 and close to zero modulo 2π in f32.
  std::string source = R"mlir(
module {
  "func.func"() <{function_type = () -> (), sym_name = "kernel"}> ({
    %angle = "arith.constant"() <{value = 91684243.14395717 : f64}> : () -> f64
    %q = "quake.alloca"() : () -> !quake.veq<4>
    %relaxed = "quake.relax_size"(%q) : (!quake.veq<4>) -> !quake.veq<?>
    %first = "quake.extract_ref"(%q) <{rawIndex = 0 : i64}> : (!quake.veq<4>) -> !quake.ref
    %unused = "quake.extract_ref"(%q) <{rawIndex = 1 : i64}> : (!quake.veq<4>) -> !quake.ref
    %rotated = "quake.extract_ref"(%relaxed) <{rawIndex = 2 : i64}> : (!quake.veq<?>) -> !quake.ref
    %last = "quake.extract_ref"(%q) <{rawIndex = 3 : i64}> : (!quake.veq<4>) -> !quake.ref
    %targets = "quake.concat"(%unused, %last) : (!quake.ref, !quake.ref) -> !quake.veq<2>
    "quake.x"(%first, %targets) <{negated_qubit_controls = array<i1: true>, operandSegmentSizes = array<i32: 0, 1, 1>}> : (!quake.ref, !quake.veq<2>) -> ()
    "quake.rx"(%angle, %rotated) <{operandSegmentSizes = array<i32: 1, 0, 1>}> : (f64, !quake.ref) -> ()
    %m0 = "quake.mz"(%last) : (!quake.ref) -> !cc.measure_handle
    %m1 = "quake.mz"(%first) : (!quake.ref) -> !cc.measure_handle
    %m2 = "quake.mz"(%rotated) : (!quake.ref) -> !cc.measure_handle
    "quake.evince"(%q) <{compilerGenerated}> : (!quake.veq<4>) -> ()
    "quake.dealloc"(%q) : (!quake.veq<4>) -> ()
    "func.return"() : () -> ()
  }) {"cudaq-entrypoint"} : () -> ()
}
)mlir";
  expectQuakeShots(source, "011");
  mlir::MLIRContext targetContext;
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBuffer(source), {});
  auto moduleOp = mlir::qc::translateQuakeToQC(sourceMgr, &targetContext);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*moduleOp)));

  constexpr std::string_view marker = R"("cudaq-entrypoint")";
  source.insert(source.find(marker) + marker.size(),
                R"(, output_names = "[]")");
  auto combined = mlir::QCProgram::fromQuakeString(source);
  ASSERT_FALSE(static_cast<bool>(combined));
  EXPECT_NE(llvm::toString(combined.takeError())
                .find("expected one nonempty output_names map"),
            std::string::npos);
}

TEST(QuakeImport, DefersDisjointMeasurementsAndReadsTheYBasis) {
  constexpr std::string_view source = R"mlir(
module {
  func.func @kernel() attributes {"cudaq-entrypoint"} {
    %a = "quake.alloca"() : () -> !quake.ref
    %b = "quake.alloca"() : () -> !quake.ref
    "quake.x"(%a) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    %m0 = "quake.mz"(%a) : (!quake.ref) -> !cc.measure_handle
    "quake.h"(%b) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    "quake.s"(%b) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    "quake.dealloc"(%a) : (!quake.ref) -> ()
    %m1 = "quake.my"(%b) : (!quake.ref) -> !cc.measure_handle
    return
  }
}
)mlir";
  expectQuakeShots(source, "10");
  auto qc = mlir::QCProgram::fromQuakeString(source);
  MQT_ASSERT_SUCCESS(qc);
  ASSERT_TRUE(mlir::succeeded(std::move(*qc).intoOpenQASM2()));

  std::string overlap(source);
  constexpr std::string_view disjoint = R"("quake.h"(%b))";
  overlap.replace(overlap.find(disjoint), disjoint.size(), R"("quake.h"(%a))");
  auto invalid = mlir::QCProgram::fromQuakeString(overlap);
  ASSERT_FALSE(static_cast<bool>(invalid));
  EXPECT_NE(
      llvm::toString(invalid.takeError()).find("acts on a measured qubit"),
      std::string::npos);
}

TEST(QuakeImport, ProjectsCombinedMeasurementInAllocationOrder) {
  expectQuakeShots(R"mlir(
module {
  func.func @kernel() attributes {"cudaq-entrypoint", output_names = "[[[0,[2,\222\22]],[1,[0,\220\22]]]]"} {
    %q = "quake.alloca"() : () -> !quake.veq<3>
    %a = "quake.extract_ref"(%q) <{rawIndex = 0 : i64}> : (!quake.veq<3>) -> !quake.ref
    "quake.x"(%a) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    %m = "quake.mz"(%q) : (!quake.veq<3>) -> !cc.sequence<!cc.measure_handle>
    return
  }
}
)mlir",
                   "10");
}

TEST(QuakeImport, PreservesControlledPhaseWithNegativePredicate) {
  expectQuakeShots(R"mlir(
module {
  "func.func"() <{function_type = () -> (), sym_name = "kernel"}> ({
    %phase = "arith.constant"() <{value = 3.1415926535897931 : f64}> : () -> f64
    %q = "quake.alloca"() : () -> !quake.veq<2>
    %control = "quake.extract_ref"(%q) <{rawIndex = 0 : i64}> : (!quake.veq<2>) -> !quake.ref
    %anchor = "quake.extract_ref"(%q) <{rawIndex = 1 : i64}> : (!quake.veq<2>) -> !quake.ref
    "quake.h"(%control) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    "quake.phase"(%phase, %control, %anchor) <{negated_qubit_controls = array<i1: true>, operandSegmentSizes = array<i32: 1, 1, 1>}> : (f64, !quake.ref, !quake.ref) -> ()
    "quake.h"(%control) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    %m = "quake.mz"(%q) : (!quake.veq<2>) -> !cc.sequence<!cc.measure_handle>
    "func.return"() : () -> ()
  }) {"cudaq-entrypoint"} : () -> ()
}
)mlir",
                   "10");
}

TEST(QuakeImport, AppliesEachControlPolarityToItsWholeOperand) {
  expectQuakeShots(R"mlir(
module {
  func.func @kernel() attributes {"cudaq-entrypoint"} {
    %a = "quake.alloca"() : () -> !quake.ref
    %b = "quake.alloca"() : () -> !quake.ref
    %on = "quake.alloca"() : () -> !quake.ref
    %offB = "quake.alloca"() : () -> !quake.ref
    %offA = "quake.alloca"() : () -> !quake.ref
    %pair = "quake.concat"(%a, %b) : (!quake.ref, !quake.ref) -> !quake.veq<?>
    "quake.x"(%pair, %on) <{negated_qubit_controls = array<i1: true>, operandSegmentSizes = array<i32: 0, 1, 1>}> : (!quake.veq<?>, !quake.ref) -> ()
    "quake.x"(%b) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    "quake.x"(%pair, %offB) <{negated_qubit_controls = array<i1: true>, operandSegmentSizes = array<i32: 0, 1, 1>}> : (!quake.veq<?>, !quake.ref) -> ()
    "quake.swap"(%a, %b) <{operandSegmentSizes = array<i32: 0, 0, 2>}> : (!quake.ref, !quake.ref) -> ()
    "quake.x"(%pair, %offA) <{negated_qubit_controls = array<i1: true>, operandSegmentSizes = array<i32: 0, 1, 1>}> : (!quake.veq<?>, !quake.ref) -> ()
    %m0 = "quake.mz"(%on) : (!quake.ref) -> !cc.measure_handle
    %m1 = "quake.mz"(%offB) : (!quake.ref) -> !cc.measure_handle
    %m2 = "quake.mz"(%offA) : (!quake.ref) -> !cc.measure_handle
    return
  }
}
)mlir",
                   "100");
}

TEST(QuakeImport, RejectsUnsupportedEffects) {
  auto program = mlir::QCProgram::fromQuakeString(R"mlir(
module {
  "func.func"() <{function_type = () -> (), sym_name = "kernel"}> ({
    %q = "quake.alloca"() : () -> !quake.ref
    "quake.evince"(%q) <{compilerGenerated}> : (!quake.ref) -> ()
    "func.return"() : () -> ()
  }) {"cudaq-entrypoint"} : () -> ()
}
)mlir");
  ASSERT_FALSE(static_cast<bool>(program));
  EXPECT_NE(llvm::toString(program.takeError()).find("quake.evince"),
            std::string::npos);
}

TEST(QuakeImport, RejectsVectorWithDeallocatedAlias) {
  auto program = mlir::QCProgram::fromQuakeString(R"mlir(
module {
  func.func @kernel() attributes {"cudaq-entrypoint"} {
    %q = "quake.alloca"() : () -> !quake.veq<2>
    %relaxed = "quake.relax_size"(%q) : (!quake.veq<2>) -> !quake.veq<?>
    %first = "quake.extract_ref"(%q) <{rawIndex = 0 : i64}> : (!quake.veq<2>) -> !quake.ref
    "quake.dealloc"(%first) : (!quake.ref) -> ()
    %m = "quake.mz"(%relaxed) : (!quake.veq<?>) -> !cc.sequence<!cc.measure_handle>
    return
  }
}
)mlir");
  ASSERT_FALSE(static_cast<bool>(program));
  EXPECT_NE(llvm::toString(program.takeError())
                .find("requires live, statically known qubit references"),
            std::string::npos);
}

TEST(QuakeImport, RejectsGatesFromOtherDialects) {
  auto program = mlir::QCProgram::fromQuakeString(R"mlir(
  func.func @kernel() attributes {"cudaq-entrypoint"} {
    %q = "quake.alloca"() : () -> !quake.ref
    "quake.sx"(%q) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
    %m = "quake.mz"(%q) : (!quake.ref) -> !cc.measure_handle
    return
  }
)mlir");
  ASSERT_FALSE(static_cast<bool>(program));
  EXPECT_NE(llvm::toString(program.takeError()).find("unsupported Quake gate"),
            std::string::npos);
}

TEST(QuakeImport, RejectsRetainedAtomicScope) {
  auto program = mlir::QCProgram::fromQuakeString(R"mlir(
module {
  func.func @kernel() attributes {"cudaq-entrypoint"} {
    %q = "quake.alloca"() : () -> !quake.ref
    "cc.scope"() <{atomic_quantum_region}> ({
      "quake.x"(%q) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
      "cc.continue"() : () -> ()
    }) : () -> ()
    %m = "quake.mz"(%q) : (!quake.ref) -> !cc.measure_handle
    return
  }
}
)mlir");
  ASSERT_FALSE(static_cast<bool>(program));
  EXPECT_NE(
      llvm::toString(program.takeError())
          .find("'cc.scope' op retained CUDA-Q control flow is unsupported"),
      std::string::npos);
}

} // namespace mqt::test::compiler
