/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"
#include "mqt/Target/QIR/Capabilities.h"

#include "CompilerPipelineTest.h"
#include "Support/IRVerification.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mqt::test::compiler::qir_output {

using namespace mlir;
using namespace mlir::qc;
using namespace mlir::qir;

[[nodiscard]] static TargetEnvironment makeBoundedQIREnvironment() {
  const auto supported = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  std::vector<ProgramCapability> capabilities(supported.capabilities().begin(),
                                              supported.capabilities().end());
  for (auto& capability : capabilities) {
    if (capability.id == ProgramCapability::COUNTED_ITERATION) {
      capability.constraints = {
          {.id = "max-iteration-count", .value = 3},
          {.id = "max-control-flow-nesting-depth", .value = 1},
      };
    }
  }
  return {makeUnrestrictedTarget(),
          llvm::cantFail(PayloadSpecification::create(
              supported.format(), std::move(capabilities)))};
}

TEST_F(CompilerPipelineTest, ScalarSubroutinesMapToQIRAndJeff) {
  auto qc = QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.0;
    def check(bool flag, int[8] signedValue, uint[8] unsignedValue,
              bit[3] bits, float[64] value) -> bool {
      bits[0] = false;
      return flag && signedValue == -3 && unsignedValue == 255 &&
             bits == 0b100 && value == 1.5;
    }
    qubit q;
    output bit result;
    if (check(true, -3, 255, 0b101, 1.5)) { U(pi, 0, 0) q; }
    result = measure q;
  )qasm");
  MQT_ASSERT_SUCCESS(qc);
  auto qco = qc->copy().intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto jeff = std::move(*qco).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeff));
  ASSERT_TRUE(jeff->module().lookupSymbol<func::FuncOp>("check"));
  auto restored = JeffProgram::fromBytes(jeff->toBytes());
  MQT_ASSERT_SUCCESS(restored);
  auto roundTripped = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(roundTripped));
  const auto outcomes =
      qco::sample(mlir::mqt::getEntryPoint(roundTripped->module()), 1, 42);
  ASSERT_TRUE(succeeded(outcomes));
  EXPECT_EQ(*outcomes, (std::map<std::string, size_t>{{"1", 1}}));
  for (auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    auto input = qc->copy();
    const auto payload = llvm::cantFail(PayloadSpecification::forProgramFormat(
        profile == QIRProfile::Base ? ProgramFormat::QIRBase
                                    : ProgramFormat::QIRAdaptive));
    ASSERT_TRUE(succeeded(runWithPassManager(
        input.module(),
        [&](OpPassManager& pm) {
          populateQIRPreparationPipeline(
              pm, payload.materialize(*input.module().getContext()));
        },
        "failed to prepare scalar subroutines for QIR")));
    auto qir = std::move(input).intoQIR(profile);
    ASSERT_TRUE(mlir::succeeded(qir));
    auto llvmIR = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(mlir::succeeded(llvmIR));
    auto session = value(::qir::JitSession::create(
        *llvmIR, "scalar-subroutines", ::qir::Execution::Sampling, 42));
    std::vector<std::string> samples;
    ASSERT_EQ(value(session->sample(1, samples)), 0);
    EXPECT_EQ(samples, (std::vector<std::string>{"1"}));
  }
}

TEST_F(CompilerPipelineTest, BorrowedArrayViewsPreserveAliasesInQIRAndJeff) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func private @twice(%value: i8) -> i8 {
      %sum = arith.addi %value, %value : i8
      return %sum : i8
    }
    func.func private @update(
        %left: memref<?xi8, strided<[?], offset: ?>>,
        %right: memref<?xi8, strided<[?], offset: ?>>) {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %seven = arith.constant 7 : i8
      memref.store %seven, %left[%zero] : memref<?xi8, strided<[?], offset: ?>>
      %value = memref.load %right[%zero] : memref<?xi8, strided<[?], offset: ?>>
      %sum = func.call @twice(%value) : (i8) -> i8
      memref.store %sum, %right[%one] : memref<?xi8, strided<[?], offset: ?>>
      return
    }
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %two = arith.constant 2 : index
      %seven = arith.constant 7 : i8
      %fourteen = arith.constant 14 : i8
      %q = qco.alloc : !qco.qubit
      %h = qco.h %q : !qco.qubit
      %out, %bit = qco.measure %h : !qco.qubit
      qco.sink %out : !qco.qubit
      %offset = arith.index_castui %bit : i1 to index
      %array = memref.alloca() : memref<4xi8>
      %view = memref.subview %array[%offset] [2] [2]
        : memref<4xi8> to memref<2xi8, strided<[2], offset: ?>>
      %borrowed = memref.cast %view
        : memref<2xi8, strided<[2], offset: ?>> to memref<?xi8, strided<[?], offset: ?>>
      func.call @update(%borrowed, %borrowed)
        : (memref<?xi8, strided<[?], offset: ?>>,
           memref<?xi8, strided<[?], offset: ?>>) -> ()
      %last = arith.addi %offset, %two : index
      %first = memref.load %array[%offset] : memref<4xi8>
      %second = memref.load %array[%last] : memref<4xi8>
      %firstMatches = arith.cmpi eq, %first, %seven : i8
      %secondMatches = arith.cmpi eq, %second, %fourteen : i8
      %ok = arith.andi %firstMatches, %secondMatches : i1
      return %ok : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto jeff = program->copy().intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeff));
  EXPECT_FALSE(jeff->module().lookupSymbol<func::FuncOp>("update"));
  auto scalarHelper = jeff->module().lookupSymbol<func::FuncOp>("twice");
  ASSERT_TRUE(scalarHelper);
  EXPECT_FALSE(scalarHelper.getNoInline());
  auto restored = JeffProgram::fromBytes(jeff->toBytes());
  MQT_ASSERT_SUCCESS(restored);
  auto roundTripped = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(roundTripped));
  const auto outcomes =
      qco::sample(mlir::mqt::getEntryPoint(roundTripped->module()), 4, 42);
  ASSERT_TRUE(succeeded(outcomes));
  EXPECT_EQ(*outcomes, (std::map<std::string, size_t>{{"1", 4}}));
  auto qc = std::move(*program).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  ASSERT_TRUE(succeeded(runWithPassManager(
      qc->module(),
      [&](OpPassManager& pm) {
        populateQIRPreparationPipeline(
            pm, payload.materialize(*qc->module().getContext()));
      },
      "failed to prepare borrowed arrays for QIR")));
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto llvmIR = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR));
  auto session = value(::qir::JitSession::create(
      *llvmIR, "borrowed-array-views", ::qir::Execution::Sampling, 42));
  std::vector<std::string> samples;
  ASSERT_EQ(value(session->sample(4, samples)), 0);
  EXPECT_EQ(samples, (std::vector<std::string>(4, "1")));
}

TEST_F(CompilerPipelineTest, BaseMeasurementMayBeInsertedIntoFreedQTensor) {
  auto qco = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %reg = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
      %rest, %qubit = qtensor.extract %reg[%c0] : tensor<1x!qco.qubit>
      %out, %result = qco.measure %qubit : !qco.qubit
      %final = qtensor.insert %out into %rest[%c0] : tensor<1x!qco.qubit>
      qtensor.dealloc %final : tensor<1x!qco.qubit>
      return %result : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(qco);
  auto qc = std::move(*qco).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  auto qir = std::move(*qc).intoQIR(QIRProfile::Base);
  ASSERT_TRUE(mlir::succeeded(qir));
  const auto llvmIR = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR));
  EXPECT_NE(llvmIR->find("call void @__quantum__qis__mz__body"),
            std::string::npos);
}

TEST_F(CompilerPipelineTest, QCLowersFractionalAndSymbolicPowersToQIR) {
  // QC lowers power modifiers without QCO, so it needs the same folds.
  for (const auto& [source, profile, expected] : {
           std::tuple{R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
pow(0.5) @ h q[0];
pow(0.5) @ h q[0];
h q[0];
// rx(5π) = rx(π), whose principal square root is rx(π/2).
pow(0.5) @ rx(5 * pi) q[1];
pow(0.5) @ rx(5 * pi) q[1];
output bit[2] result;
result = measure q;
)qasm",
                      QIRProfile::Base, "01"},
           // The loop keeps the exponent symbolic: X^(1/2 + 1 + 3/2) = X.
           std::tuple{R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit q;
for int i in [1:3] { pow(i / 2.0) @ x q; }
output bit result;
result = measure q;
)qasm",
                      QIRProfile::Adaptive, "1"},
       }) {
    SCOPED_TRACE(source);
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto qir = std::move(*qc).intoQIR(profile);
    ASSERT_TRUE(succeeded(qir));
    const auto llvmIR = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(succeeded(llvmIR));
    auto session = value(::qir::JitSession::create(
        *llvmIR, "pow-folding", ::qir::Execution::Sampling, 42));
    std::vector<std::string> samples;
    ASSERT_EQ(value(session->sample(4, samples)), 0);
    EXPECT_EQ(samples, (std::vector<std::string>(4, expected)));
  }
}

TEST_F(CompilerPipelineTest, PreservesUnwrittenBitsAcrossAdaptiveQIRPipelines) {
  for (const auto& [body, conditional] : {
           std::pair{"out[1] = measure q[0];", false},
           std::pair{"for int i in [0:1] { out[i] = measure q[1-i]; }", false},
           std::pair{"h q[1]; bit take = measure q[1]; "
                     "if (take) { out[1] = measure q[0]; }",
                     true},
       }) {
    SCOPED_TRACE(body);
    auto qc = QCProgram::fromOpenQASMString(
        std::string("OPENQASM 3.0; include \"stdgates.inc\"; "
                    "qubit[2] q; x q[0]; output bit[3] out; ") +
        body);
    MQT_ASSERT_SUCCESS(qc);
    auto direct = qc->copy().intoQIR(QIRProfile::Adaptive);
    ASSERT_TRUE(succeeded(direct));
    auto compiled = runDefaultPipeline(CompilerInput{std::move(*qc)},
                                       ProgramFormat::QIRAdaptive);
    MQT_ASSERT_SUCCESS(compiled);
    for (auto* qir : {&*direct, &std::get<QIRProgram>(*compiled)}) {
      auto ir = std::move(*qir).intoLLVMIR();
      ASSERT_TRUE(succeeded(ir));
      EXPECT_NE(ir->find("call void @__quantum__rt__bool_record_output"),
                std::string::npos);
      auto session = value(::qir::JitSession::create(
          *ir, "unwritten-bits", ::qir::Execution::Sampling, 42));
      std::vector<std::string> samples;
      ASSERT_EQ(value(session->sample(32, samples)), 0);
      std::set<std::string> expected{"010"};
      if (conditional) {
        expected.emplace("000");
      }
      EXPECT_EQ(std::set<std::string>(samples.begin(), samples.end()),
                expected);
    }
  }
}

TEST_F(CompilerPipelineTest, KeepsUnrelatedMeasurementFusedWhenHandlesMerge) {
  const auto supported = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  for (const bool writable : {false, true}) {
    SCOPED_TRACE(writable);
    QCProgramBuilder builder(context.get());
    builder.initialize();
    auto first = builder.allocClassicalBitRegister(1, "first");
    auto independent = builder.allocClassicalBitRegister(1, "independent");
    auto unwritten = builder.allocClassicalBitRegister(1, "unwritten");
    auto qubit = builder.allocQubit();
    builder.x(qubit);
    auto measurement = builder.measure(qubit, first, 0);
    builder.storeClassicalBit(measurement, independent, 0);
    auto selected =
        arith::SelectOp::create(builder, measurement, unwritten, first);
    auto selectedBit = builder.loadClassicalBit(selected, 0);
    auto input = QCProgram::fromModule(
        context,
        builder.finalize({first, independent, unwritten, selectedBit}));
    MQT_ASSERT_SUCCESS(input);
    auto payload = llvm::cantFail(PayloadSpecification::create(
        supported.format(), supported.capabilities().vec(),
        /*optionalCapabilitiesKnown=*/writable));
    attachTargetEnvironment(input->module(),
                            {makeUnrestrictedTarget(), std::move(payload)});

    auto output = std::move(*input).intoQIR(QIRProfile::Adaptive);
    MQT_ASSERT_SUCCESS(output);
    auto ir = std::move(*output).intoLLVMIR();
    MQT_ASSERT_SUCCESS(ir);
    EXPECT_EQ(StringRef(*ir).count(
                  "call void @__quantum__rt__result_array_record_output("),
              writable ? 3U : 1U);
    EXPECT_EQ(StringRef(*ir).contains("!\"writable_results\", i1 true"),
              writable);
    if (!writable) {
      // The independent output owns the only Result slot. There is no scratch
      // slot for a measurement that failed to fuse.
      EXPECT_TRUE(StringRef(*ir).contains("\"required_num_results\"=\"1\""));
    }

    std::string recorded;
    llvm::raw_string_ostream sink(recorded);
    auto session = value(::qir::JitSession::create(
        *ir, "merged-registers", ::qir::Execution::Sampling, 42, &sink));
    std::vector<std::string> samples;
    ASSERT_EQ(value(session->sample(2, samples)), 0);
    EXPECT_EQ(samples, std::vector<std::string>(2, "1100"));
    EXPECT_TRUE(
        StringRef(recorded).contains("OUTPUT\tRESULT_ARRAY\t1\tindependent\n"));
  }
}

TEST_F(CompilerPipelineTest, QIRCleanupPromotesClassicalStorage) {
  auto qc = QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.1;
qubit q;
h q;
bit feedback = measure q;
if (feedback) { x q; }
output bit result;
result = measure q;
)qasm");
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(succeeded(qir));
  bool hasRuntimeStorage = false;
  qir->module().walk([&](LLVM::AllocaOp allocation) {
    EXPECT_FALSE(allocation.getElemType().isInteger());
    hasRuntimeStorage |= isa<LLVM::LLVMPointerType>(allocation.getElemType());
  });
  EXPECT_TRUE(hasRuntimeStorage);
  EXPECT_TRUE(succeeded(std::move(*qir).intoLLVMIR()));
}

TEST_F(CompilerPipelineTest, BaseUnrollsBoundArrayLoops) {
  auto qc = QCProgram::fromMLIRString(R"mlir(module {
    func.func @main(%angles: tensor<2xf64> {mqt.input_name = "angles"})
        -> i1 attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %counts = memref.alloca() : memref<2xindex>
      memref.store %one, %counts[%zero] : memref<2xindex>
      memref.store %two, %counts[%one] : memref<2xindex>
      %q = qc.alloc : !qc.qubit
      scf.for %layer = %zero to %two step %one {
        %angle = tensor.extract %angles[%layer] : tensor<2xf64>
        %end = memref.load %counts[%layer] : memref<2xindex>
        scf.for %iteration = %zero to %end step %one {
          qc.ry(%angle) %q : !qc.qubit
        }
      }
      %result = qc.measure %q : !qc.qubit -> i1
      qc.dealloc %q : !qc.qubit
      return %result : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(qc);
  ASSERT_TRUE(succeeded(
      qc->bindParameters({{"angles", std::vector<double>{0.25, -0.5}}})));
  for (bool replay : {false, true}) {
    auto input = qc->copy();
    attachTargetEnvironment(
        input.module(),
        TargetEnvironment(makeUnrestrictedTarget(),
                          llvm::cantFail(PayloadSpecification::forProgramFormat(
                              ProgramFormat::QIRAdaptive))));
    const auto payload = llvm::cantFail(
        PayloadSpecification::forProgramFormat(ProgramFormat::QIRBase));
    PassManager pm(input.module().getContext(), ModuleOp::getOperationName());
    populateQIRPreparationPipeline(
        pm, payload.materialize(*input.module().getContext()));
    if (replay) {
      std::string pipeline;
      llvm::raw_string_ostream stream(pipeline);
      pm.printAsTextualPipeline(stream);
      registerMQTCompilerPasses();
      auto parsed = parsePassPipeline(pipeline);
      ASSERT_TRUE(succeeded(parsed));
      static_cast<OpPassManager&>(pm) = std::move(*parsed);
    }
    ASSERT_TRUE(succeeded(runWithCompilationOptions(pm, input.module(), {})));
    EXPECT_EQ(input.inspect().controlFlowCounts.count("scf.for"), 0U);
    auto qir = std::move(input).intoQIR(QIRProfile::Base);
    ASSERT_TRUE(succeeded(qir));
    std::vector<double> angles;
    qir->module().walk([&](LLVM::CallOp call) {
      if (call.getCallee() != "__quantum__qis__ry__body") {
        return;
      }
      auto constant = call.getOperand(0).getDefiningOp<LLVM::ConstantOp>();
      ASSERT_TRUE(constant);
      angles.push_back(cast<FloatAttr>(constant.getValue()).getValueAsDouble());
    });
    EXPECT_EQ(angles, (std::vector<double>{0.25, -0.5, -0.5}));
    EXPECT_TRUE(succeeded(std::move(*qir).intoLLVMIR()));
  }
}

TEST_F(CompilerPipelineTest, BasePromotesUnrolledClassicalArrays) {
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; array[float[64], 2] angles = {0.25, -0.5}; qubit q; "
      "for int i in [0:1] { ry(angles[i]) q; } "
      "output bit result; result = measure q;");
  MQT_ASSERT_SUCCESS(qc);
  auto compiled =
      runDefaultPipeline(CompilerInput{std::move(*qc)}, ProgramFormat::QIRBase);
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_TRUE(
      succeeded(std::get<QIRProgram>(std::move(*compiled)).intoLLVMIR()));
}

TEST_F(CompilerPipelineTest, BaseRejectsDynamicAndExcessiveLoopExpansion) {
  for (const bool dynamic : {false, true}) {
    const std::string bound =
        dynamic ? "%control = qc.alloc : !qc.qubit\n"
                  "%m = qc.measure %control : !qc.qubit -> i1\n"
                  "qc.dealloc %control : !qc.qubit\n"
                  "%measured = arith.index_castui %m : i1 to index\n"
                  "%end = arith.addi %measured, %three : index"
                : "%end = arith.constant 1000000002 : index";
    auto qc = QCProgram::fromMLIRString(
        "module { func.func @main() attributes {mqt.entry_point} {\n"
        "%zero = arith.constant 0 : index\n"
        "%one = arith.constant 1 : index\n"
        "%three = arith.constant 3 : index\n"
        "%q = qc.alloc : !qc.qubit\n" +
        bound +
        "\n"
        "scf.for %i = %zero to %end step %one {\n"
        "  scf.for %j = %zero to %three step %one {\n"
        "    qc.x %q : !qc.qubit\n"
        "  }\n"
        "}\n"
        "qc.dealloc %q : !qc.qubit\n"
        "return }}");
    MQT_ASSERT_SUCCESS(qc);
    const auto payload = llvm::cantFail(
        PayloadSpecification::forProgramFormat(ProgramFormat::QIRBase));
    const auto prepared = runWithPassManager(
        qc->module(),
        [&](OpPassManager& pm) {
          populateQIRPreparationPipeline(
              pm, payload.materialize(*qc->module().getContext()));
        },
        "failed to prepare QC for QIR");
    if (dynamic) {
      ASSERT_TRUE(succeeded(prepared));
      EXPECT_TRUE(failed(std::move(*qc).intoQIR(QIRProfile::Base)));
    } else {
      EXPECT_TRUE(failed(prepared));
    }
  }
}

TEST_F(CompilerPipelineTest, DropsTemporaryStorageBeforeQIROutputFusion) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.0;
qubit q;
x q;
bit temporary = measure q;
output bit result;
result = temporary;
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source.str());
  MQT_ASSERT_SUCCESS(qc);
  auto optimized = runDefaultPipeline(CompilerInput{qc->copy()},
                                      ProgramFormat::QCOOptimized);
  MQT_ASSERT_SUCCESS(optimized);
  auto& program = std::get<QCOProgram>(*optimized);
  const auto outcomes =
      qco::sample(mlir::mqt::getEntryPoint(program.module()), 1, 42);
  ASSERT_TRUE(succeeded(outcomes));
  ASSERT_EQ(outcomes->size(), 1);
  EXPECT_EQ(outcomes->begin()->first, "1");

  for (const auto format :
       {ProgramFormat::QIRBase, ProgramFormat::QIRAdaptive}) {
    auto compiled = runDefaultPipeline(CompilerInput{qc->copy()}, format);
    MQT_ASSERT_SUCCESS(compiled);
    auto ir = std::get<QIRProgram>(std::move(*compiled)).intoLLVMIR();
    ASSERT_TRUE(succeeded(ir));
    EXPECT_NE(ir->find("call void @__quantum__qis__mz__body"),
              std::string::npos);
    EXPECT_NE(
        ir->find(format == ProgramFormat::QIRBase
                     ? "call void @__quantum__rt__result_record_output"
                     : "call void @__quantum__rt__result_array_record_output"),
        std::string::npos);
  }
}

TEST_F(CompilerPipelineTest, BaseProfileLowersCompleteTensorLifetime) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %tensor = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %rest, %q = qtensor.extract %tensor[%c0] : tensor<2x!qco.qubit>
      %out, %bit = qco.measure %q : !qco.qubit
      %complete = qtensor.insert %out into %rest[%c0] : tensor<2x!qco.qubit>
      qtensor.dealloc %complete : tensor<2x!qco.qubit>
      return %bit : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto qc = std::move(*program).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  auto qir = std::move(*qc).intoQIR(QIRProfile::Base);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto llvmIR = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR));
  EXPECT_TRUE(StringRef(*llvmIR).contains("__quantum__qis__mz__body"));
  EXPECT_FALSE(StringRef(*llvmIR).contains("qubit_release"));
}

TEST_F(CompilerPipelineTest, ClassicalArraysSurviveQCQCOAndQIR) {
  constexpr auto programs = std::to_array<llvm::StringLiteral>({
      R"qasm(OPENQASM 3.0;
        array[int, 2, 2, 1] values = {{{1}, {2}}, {{3}, {4}}};
        array[int, 1] row = values[1, 0];
        values[0, 1] = row;
        row[0] = 5;
        qubit q;
        if (values[0, 1, 0] == 3 && values[1, 0, 0] == 3 && row[0] == 5) {
          x q;
        }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        qubit probe;
        U(pi / 2, 0, 0) probe;
        bit choice = measure probe;
        array[int, 3] a = {1, 2, 3};
        int last = int(choice) + 1;
        int expected = 3 + 3 * int(choice);
        int sum = 0;
        for int x in a[:last] { sum += x; last = 0; }
        int step = 1 - 2 * int(choice);
        int first = 0;
        for int x in a[:step:] { first = x; break; }
        qubit q;
        if (sum == expected && first == 1 + 2 * int(choice)) {
          U(pi, 0, 0) q;
        }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 2, 3] a = {{1, 2, 3}, {4, 5, 6}};
        int sum = 0;
        int row = 1;
        int start = 2;
        int step = -1;
        for int x in a[row, start:step:] {
          sum = sum * 10 + x;
          row = 0; start = 0; step = 1;
          if (x == 6) { x = 0; continue; }
        }
        array[int, 0] empty;
        for int x in empty { x = 2; sum = 0; }
        for int x in empty[:step:] { sum = 0; break; }
        qubit q;
        if (sum == 654 && a[1, 2] == 6) { U(pi, 0, 0) q; }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 4] a = {1, 2, 3, 4};
        int sum = 0;
        for int x in a {
          if (x == 2) { a[2] = 5; continue; }
          int value = x;
          for int x in a[:1] {
            if (x == 2) { break; }
            sum += value;
          }
          if (x == 5) { break; }
        }
        qubit q;
        if (sum == 6) { U(pi, 0, 0) q; }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int[8], 2] signed = {127, -1};
        array[uint[8], 2] unsigned = {128, 255};
        array[bool, 2] flags = {true, false};
        array[float, 2] reals = {0.25, 0.75};
        array[angle[8], 2] angles = {0.0, pi};
        int sum = 0;
        for int[8] x in signed { sum += int(x); x = 0; }
        for uint x in unsigned { sum += int(x); }
        for int[8] x in unsigned { sum += int(x); }
        int count = 0;
        for bool flag in flags { if (flag) { count += 1; } flag = false; }
        float total = 0;
        for float[64] x in reals { total += x; }
        qubit q;
        if (sum == 380 && count == 1 && total == 1.0) {
          for angle[8] theta in angles { U(theta, 0, 0) q; theta = 0.0; }
        }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[angle[8], 2] angles = {0.0, pi};
        array[int, 0] empty;
        array[float, 0] initializedEmpty = {};
        array[int, 2, 0] emptyRows = {{}, {}};
        array[int, 0] emptyRow = emptyRows[0];
        emptyRows[1] = emptyRow;
        emptyRows[1, :] = emptyRow[::];
        empty[:] = emptyRow;
        array[int, 0, 2] noRows = {};
        array[int, 400, 400, 0] emptyTable;
        array[int, 400, 400, 0] emptyCopy = emptyTable[:, :, :];
        int stride = -2;
        empty = emptyRow[:stride:];
        empty = emptyRow[:stride:] ++ empty;
        array[int, 0, 2] concatenated = noRows ++ noRows;
        array[int, 1] one = {1};
        array[int, 1] padded = empty ++ one ++ empty;
        if (padded[0] != 1) { angles[1] = 0.0; }
        if (sizeof(empty) != 0 || sizeof(emptyRows, 1) != 0 ||
            sizeof(emptyRows[0, :]) != 0 || sizeof(empty[:stride:]) != 0) {
          angles[1] = 0.0;
        }
        qubit q;
        output bit result;
        bool zero = bool(angles[0]);
        if (zero) { U(pi, 0, 0) q; }
        if (bool(angles[1])) { U(float(angles[1]), sin(angles[0]), 0) q; }
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 2] first = {0, 1};
        array[int, 3] second = {2, 3, 4};
        array[int, 5] a = first ++ second;
        array[int, 4] b = first ++ (first[1:1] ++ first[0:0]);
        bool initial = a[0] == 0 && a[1] == 1 && a[2] == 2 &&
                       a[3] == 3 && a[4] == 4 &&
                       b[0] == 0 && b[1] == 1 && b[2] == 1 && b[3] == 0;
        a = a[3:] ++ a[:2];
        a[0:2:4] = a[0:0] ++ a[1:1] ++ a[2:2];
        qubit q;
        if (initial && a[0] == 3 && a[1] == 4 && a[2] == 4 &&
            a[3] == 1 && a[4] == 0) { U(pi, 0, 0) q; }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int[8], 6] a = {1, 2, 3, 4, 5, 6};
        qubit q;
        U(pi, 0, 0) q;
        bit measured = measure q;
        int k = int(measured) + 1;
        a = a[k:] ++ a[:k-1];
        array[int[8], 6] b = a[k:-1:0] ++ a[k+1:];
        bool reversed = b[0] == 5 && b[1] == 4 && b[2] == 3 &&
                        b[3] == 6 && b[4] == 1 && b[5] == 2;
        b[:k] = a[:k-1] ++ a[k:k];
        reset q;
        if (reversed && b[0] == 3 && b[1] == 4 && b[2] == 5) { U(pi, 0, 0) q; }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 3, 2] a = {{1, 2}, {3, 4}, {5, 6}};
        a = a[2:2, :] ++ a[:1, :];
        array[int, 6] b = a[0] ++ a[1] ++ a[2];
        bool rows = b[0] == 5 && b[1] == 6 && b[2] == 1 &&
                    b[3] == 2 && b[4] == 3 && b[5] == 4;
        qubit q;
        U(pi, 0, 0) q;
        bit measured = measure q;
        int one = int(measured);
        a[:one, :] = a[one:one, 0:one] ++ a[0:0, :];
        reset q;
        if (rows && a[0, 0] == 1 && a[0, 1] == 2 && a[1, 0] == 5 &&
            a[1, 1] == 6 && a[2, 0] == 3 && a[2, 1] == 4) { U(pi, 0, 0) q; }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 5] a = {0, 1, 2, 3, 4};
        qubit q;
        U(pi, 0, 0) q;
        bit measured = measure q;
        int start = int(measured);
        int stop = start + 2;
        a[start:] = a[:stop];
        bool right = a[1] == 0 && a[2] == 1 && a[4] == 3;
        a[:stop] = a[start:];
        a[:-start:] = a;
        int first = -5;
        int last = -1;
        array[int, 3] b = a[first:start+1:last];
        reset q;
        if (right && b[0] == 3 && b[1] == 2 && b[2] == 0) { U(pi, 0, 0) q; }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 2, 3] a = {{1, 2, 3}, {4, 5, 6}};
        qubit q;
        U(pi, 0, 0) q;
        bit measured = measure q;
        int one = int(measured);
        array[int, 2] column = a[0:one, one];
        a[:one, 0] = column;
        a[0:one, one:2] = a[one:-one:0, 0:one];
        reset q;
        if (column[0] == 2 && column[1] == 5 &&
            a[0, 1] == 5 && a[0, 2] == 5 && a[1, 1] == 2 && a[1, 2] == 2) {
          U(pi, 0, 0) q;
        }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[angle, 2] a = {0.0, pi};
        int low = -9223372036854775807-1;
        uint high = 9223372036854775807;
        array[angle, 1] b = a[1:low:0];
        array[angle, 1] c = a[0:high:1];
        qubit q;
        U(b[0], c[0], 0) q;
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[angle, 3] angles = {0.0, pi, 0.0};
        array[int, 2, 3] uninitialized;
        const uint columns = sizeof(uninitialized[0]);
        qubit q;
        for int i in [0:sizeof(angles)-1] { U(angles[i], 0, 0) q; }
        if (columns != 3 || sizeof(uninitialized[:, 0]) != 2 ||
            sizeof(angles[0:2:2]) != 2) { reset q; }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 2, 5] a;
        gate by_size(t) q {
          U(pi * float(sizeof(a[1, 0:int(t):int(t)])) / 2, 0, 0) q;
        }
        qubit q;
        U(pi, 0, 0) q;
        bit measured = measure q;
        int[8] one = int[8](measured);
        int start = -5;
        int stop = -1;
        uint[8] step = 2;
        uint n = sizeof(a[one, start:step:stop]);
        int low = -9223372036854775807-1;
        uint high = 9223372036854775807;
        uint sum = 0;
        for int i in [1:3] { sum += sizeof(a[one, :i]); }
        reset q;
        if (n == 3 && sum == 9 && sizeof(a[:one]) == 2 &&
            sizeof(a[:one, :-one:], 1) == 5 &&
            sizeof(a[one, :sizeof(a[one, :one])-1]) == 2 &&
            sizeof(a[one, 4:low:0]) == 1 &&
            sizeof(a[one, 0:high:4]) == 1) {
          by_size(float(sizeof(a[one, :one])) / 2) q;
        }
        output bit result;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int[8], 5] a = {0, 1, 2, 3, 4};
        a[1:] = a[:3];
        bool right = a[0] == 0 && a[1] == 0 && a[2] == 1 &&
                     a[3] == 2 && a[4] == 3;
        a[:3] = a[1:];
        bool left = a[0] == 0 && a[1] == 1 && a[2] == 2 &&
                    a[3] == 3 && a[4] == 3;
        a[:-1:] = a;
        array[int[8], 3] b = a[0:2:4];
        a[0] = 99;
        qubit q;
        output bit result;
        if (right && left && b[0] == 3 && b[1] == 2 && b[2] == 0 &&
            a[1] == 3 && a[2] == 2 && a[3] == 1 && a[4] == 0) {
          U(pi, 0, 0) q;
        }
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int, 2, 3] a = {{1, 2, 3}, {4, 5, 6}};
        qubit q;
        U(pi, 0, 0) q;
        bit measured = measure q;
        int column = int(measured);
        array[int, 2] b = a[:, column];
        a[:, 0] = b;
        a[0:1, 1:2] = a[1:-1:0, 0:1];
        reset q;
        output bit result;
        if (b[0] == 2 && b[1] == 5 && a[0, 0] == 2 && a[1, 0] == 5 &&
            a[0, 1] == 5 && a[0, 2] == 5 && a[1, 1] == 2 && a[1, 2] == 2) {
          U(pi, 0, 0) q;
        }
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[angle[8], 2] source = {-pi, 0.0};
        array[angle[8], 2] angles = source[:-1:];
        source[0] = 0.0;
        array[float, 1] scale = {2.0};
        array[float[64], 1] copiedScale = scale;
        array[uint[8], 1] index = {255};
        array[uint[8], 1] copiedIndex;
        copiedIndex = index;
        copiedIndex[0] += 2;
        qubit q;
        output bit result;
        U(float(angles[copiedIndex[0]]) * copiedScale[0] / 2, 0, 0) q;
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[angle[8], 2, 3] angles = {{0.0, 0.0, pi}, {0.0, 0.0, 0.0}};
        qubit q;
        output bit result;
        for int row in [-2:-1] {
          for int column in [-3:-1] { U(angles[row, column], 0, 0) q; }
        }
        result = measure q;
      )qasm",
      R"qasm(OPENQASM 3.0;
        array[int[8], 2, 1, 2] values = {{{11, 12}}, {{13, 127}}};
        array[int[8], 2, 1, 2] saved = values;
        array[bool, 2, 1] flags = {{true}, {false}};
        array[bool, 2, 1] savedFlags;
        savedFlags = flags;
        int row = -1;
        uint middle = 0;
        int column = -1;
        for int i in [0:1] {
          values[row, middle, column] += 1;
          if (i == 0) { saved = values; }
        }
        saved = saved;
        array[int[8], 1, 2] plane = saved[row];
        array[int[8], 2] copiedRow = plane[middle];
        values[0, 0] = copiedRow;
        plane[0, 0] = 0;
        flags[1, 0] = saved[-1, 0, 1] == -128 && values[-1, 0, 1] == -127 &&
                      saved[0, 0, 1] == 12 && saved[0, 0, 0] == 11 &&
                      saved[1, 0, 0] == 13 && values[0, 0, 0] == 13 &&
                      values[0, 0, 1] == -128;
        qubit q;
        output bit result;
        if (flags[row, middle] && flags[0, 0] && !savedFlags[1, 0]) {
          U(pi, 0, 0) q;
        }
        result = measure q;
      )qasm",
      // The angle table is read through runtime (including negative) indices.
      R"qasm(OPENQASM 3.0;
        array[angle[8], 2] angles = {0.0, -pi/2};
        int last = -1;
        angles[last] = -pi;
        qubit q;
        output bit result;
        for int i in [-2:-1] { U(angles[i], 0, 0) q; }
        result = measure q;
      )qasm",
      // Memory updates must remain visible across loop iterations and joins.
      R"qasm(OPENQASM 3.0;
        const int n = 2;
        array[int[8], n,] values = {127, 0,};
        array[uint[8], 1] unsignedValues = {255};
        array[bool, 1] active = {true};
        array[float[64], 1] angles = {0.0};
        output bit result;
        qubit q;
        int i = -2;
        values[i] += 1;
        uint slot = 0;
        unsignedValues[slot] += 1;
        while (active[slot]) {
          if (values[i] == -128 && unsignedValues[slot] == 0) {
            angles[slot] = pi / 2;
            angles[slot] *= 2;
          }
          active[slot] = !active[slot];
        }
        U(angles[slot], 0, 0) q;
        result = measure q;
      )qasm",
      // Measurement-derived indices remain dynamic through compilation.
      R"qasm(OPENQASM 3.0;
        array[angle[8], 2, 2] angles = {{0.0, 0.0}, {0.0, 0.0}};
        qubit q;
        U(pi, 0, 0) q;
        bit measured = measure q;
        int index = int(measured);
        angles[index, 0] = pi;
        array[angle[8], 2] copied = angles[-index];
        angles[0] = copied;
        angles[index] = angles[index];
        angles[index, 0] = 0.0;
        reset q;
        if (bool(copied[0])) { U(angles[0, 0], 0, 0) q; }
        output bit result;
        result = measure q;
      )qasm",
  });
  for (auto source : programs) {
    SCOPED_TRACE(source.str());
    auto qc = QCProgram::fromOpenQASMString(source.str());
    MQT_ASSERT_SUCCESS(qc);
    auto exported = qc->copy().intoOpenQASM3();
    ASSERT_TRUE(succeeded(exported));
    auto reimported = QCProgram::fromOpenQASMString(exported->source());
    MQT_ASSERT_SUCCESS(reimported);
    auto roundTripped = std::move(*reimported).intoQCO();
    ASSERT_TRUE(succeeded(roundTripped));
    const auto exportedOutcomes =
        qco::sample(mlir::mqt::getEntryPoint(roundTripped->module()), 4, 42);
    ASSERT_TRUE(succeeded(exportedOutcomes));
    EXPECT_EQ(*exportedOutcomes, (std::map<std::string, size_t>{{"1", 4}}));
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    const auto beforeCleanup =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 4, 42);
    ASSERT_TRUE(succeeded(beforeCleanup));
    EXPECT_EQ(*beforeCleanup, (std::map<std::string, size_t>{{"1", 4}}));
    ASSERT_TRUE(mlir::succeeded(program->cleanup()));
    const auto outcomes =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 4, 42);
    ASSERT_TRUE(succeeded(outcomes));
    EXPECT_EQ(*outcomes, (std::map<std::string, size_t>{{"1", 4}}));
    auto restored = std::move(*program).intoQC();
    ASSERT_TRUE(mlir::succeeded(restored));
    auto compiled = runDefaultPipeline(CompilerInput{std::move(*restored)},
                                       ProgramFormat::QIRAdaptive);
    MQT_ASSERT_SUCCESS(compiled);
    const auto llvmIR = std::get<QIRProgram>(std::move(*compiled)).intoLLVMIR();
    ASSERT_TRUE(mlir::succeeded(llvmIR));
    auto session = value(::qir::JitSession::create(
        *llvmIR, "classical-arrays", ::qir::Execution::Sampling, 42));
    std::vector<std::string> samples;
    ASSERT_EQ(value(session->sample(4, samples)), 0);
    EXPECT_EQ(samples, (std::vector<std::string>(4, "1")));
  }
}

TEST_F(CompilerPipelineTest, ConstantArrayInitializationPreservesValues) {
  constexpr auto source = R"qasm(OPENQASM 3.1;
    array[int[3], 2, 9] a = {{-1,0,1,2,3,-4,-3,-2,-1},
                             {-1,0,1,2,3,-4,-3,-2,-1}};
    array[int[3], 2, 9] b = {{-1,0,1,2,3,-4,-3,-2,-1},
                             {-1,0,1,2,3,-4,-3,-2,-1}};
    array[float, 18] reals = {-0.0,0.0,0.5,1.5,2.5,3.5,4.5,5.5,6.5,
                             7.5,8.5,9.5,10.5,11.5,12.5,13.5,14.5,15.5};
    qubit q;
    h q;
    bit choice = measure q;
    if (choice) { a[0,0] += 1; } else { a[1,8] += 1; }
    int totalA = 0;
    int totalB = 0;
    for int row in [0:1] {
      for int column in [0:8] {
        totalA += a[row,column];
        totalB += (row * 9 + column + 1) * b[row,column];
      }
    }
    reset q;
    if (totalA == -9 && totalB == -135 &&
        1.0 / reals[0] < 0.0 && 1.0 / reals[1] > 0.0 && reals[17] == 15.5) {
      x q;
    }
    output bit result;
    result = measure q;
  )qasm";
  for (const bool throughJeff : {false, true}) {
    SCOPED_TRACE(throughJeff);
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto qco = std::move(*qc).intoQCO();
    ASSERT_TRUE(succeeded(qco));
    if (throughJeff) {
      auto jeff = std::move(*qco).intoJeff();
      ASSERT_TRUE(succeeded(jeff));
      auto restored = JeffProgram::fromBytes(jeff->toBytes());
      MQT_ASSERT_SUCCESS(restored);
      qco = std::move(*restored).intoQCO();
      ASSERT_TRUE(succeeded(qco));
    }
    const auto samples =
        qco::sample(mlir::mqt::getEntryPoint(qco->module()), 16, 42);
    ASSERT_TRUE(succeeded(samples));
    EXPECT_EQ(*samples, (std::map<std::string, size_t>{{"1", 16}}));
    auto routed = qco->copy();
    const auto target = llvm::cantFail(CompilerTarget::create(
        3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
        CompilerTarget::NativeOperations::unrestricted()));
    const auto payload = llvm::cantFail(
        PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
    ASSERT_TRUE(
        succeeded(routed.compileForTarget(TargetEnvironment(target, payload))));
    const auto routedSamples =
        qco::sample(mlir::mqt::getEntryPoint(routed.module()), 16, 42);
    ASSERT_TRUE(succeeded(routedSamples));
    EXPECT_EQ(*routedSamples, (std::map<std::string, size_t>{{"1", 16}}));
    auto restoredQC = std::move(*qco).intoQC();
    ASSERT_TRUE(succeeded(restoredQC));
    auto exported = restoredQC->copy().intoOpenQASM3();
    ASSERT_TRUE(succeeded(exported));
    auto reimported = QCProgram::fromOpenQASMString(exported->source());
    MQT_ASSERT_SUCCESS(reimported);
    auto roundTrip = std::move(*reimported).intoQCO();
    ASSERT_TRUE(succeeded(roundTrip));
    const auto roundTripSamples =
        qco::sample(mlir::mqt::getEntryPoint(roundTrip->module()), 16, 42);
    ASSERT_TRUE(succeeded(roundTripSamples));
    EXPECT_EQ(*roundTripSamples, (std::map<std::string, size_t>{{"1", 16}}));
    auto qir = std::move(*restoredQC).intoQIR(QIRProfile::Adaptive);
    ASSERT_TRUE(succeeded(qir));
    auto llvmIR = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(succeeded(llvmIR));
    auto session = value(::qir::JitSession::create(
        *llvmIR, "constant-arrays", ::qir::Execution::Sampling, 42));
    std::vector<std::string> qirSamples;
    ASSERT_EQ(value(session->sample(16, qirSamples)), 0);
    EXPECT_EQ(qirSamples, std::vector<std::string>(16, "1"));
  }
}

TEST_F(CompilerPipelineTest, BaseRejectsResidualClassicalArrayStorage) {
  auto qc = QCProgram::fromMLIRString(R"mlir(module {
    memref.global "private" @angles : memref<1xf64> = dense<1.0>
    func.func @main() attributes {mqt.entry_point} {
      %angles = memref.get_global @angles : memref<1xf64>
      %zero = arith.constant 0 : index
      %theta = memref.load %angles[%zero] : memref<1xf64>
      %q = qc.static 0 : !qc.qubit
      qc.rx(%theta) %q : !qc.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_TRUE(mlir::failed(std::move(*qc).intoQIR(QIRProfile::Base)));
}

TEST_F(CompilerPipelineTest, ArrayRangesCheckMemrefBoundsAndShapesInDD) {
  const auto cases =
      std::to_array<std::pair<llvm::StringLiteral, llvm::StringLiteral>>({
          {"int i = 4; b = a[0:i];", "subview is out of bounds"},
          {"int i = -5; b = a[i:1];", "subview is out of bounds"},
          {"int i = 2; b = a[:i];", "matching shapes"},
          {"int i = 1; a[:i] = a;", "matching shapes"},
          {"int i = 1; b = a[:i] ++ a[0:0];", "matching shapes"},
          {"int i = 0; a = a[:i] ++ a[0:0];", "matching shapes"},
      });
  for (const auto& [body, message] : cases) {
    SCOPED_TRACE(body.str());
    auto qc = QCProgram::fromOpenQASMString(
        "OPENQASM 3.0; output bit result; result = 0; "
        "array[int, 4] a = {0, 1, 2, 3}; array[int, 2] b; " +
        body.str());
    MQT_ASSERT_SUCCESS(qc);
    auto qco = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(qco));
    std::string diagnostic;
    ScopedDiagnosticHandler handler(qco->module().getContext(),
                                    [&](Diagnostic& error) {
                                      diagnostic += error.str();
                                      return success();
                                    });
    EXPECT_TRUE(
        failed(qco::sample(mlir::mqt::getEntryPoint(qco->module()), 1, 42)));
    EXPECT_TRUE(StringRef(diagnostic).contains(message)) << diagnostic;
  }
}

TEST_F(CompilerPipelineTest, QIRTargetVersionBoundsEmittedRequirements) {
  const auto supported = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  for (const auto* version : {"2.0", "2.1"}) {
    for (const auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
      auto input = QCProgram::fromOpenQASMString(
          "OPENQASM 3; qubit q; h q; bit c = measure q;");
      MQT_ASSERT_SUCCESS(input);
      const auto payload = llvm::cantFail(PayloadSpecification::create(
          {
              .id = "qir",
              .version = version,
              .profile = profile == QIRProfile::Base ? "base" : "adaptive",
          },
          std::vector<ProgramCapability>(supported.capabilities().begin(),
                                         supported.capabilities().end())));
      EXPECT_TRUE(static_cast<bool>(payload.compilerOutput()));
      attachTargetEnvironment(
          input->module(),
          TargetEnvironment(makeUnrestrictedTarget(), payload));
      std::string diagnostics;
      ScopedDiagnosticHandler handler(input->module().getContext(),
                                      [&](Diagnostic& diagnostic) {
                                        diagnostics += diagnostic.str();
                                        return success();
                                      });
      auto output = input->copy().intoQIR(profile);
      const bool requiresNewer =
          profile == QIRProfile::Adaptive && StringRef(version) == "2.0";
      EXPECT_EQ(failed(output), requiresNewer);
      if (requiresNewer) {
        EXPECT_TRUE(StringRef(diagnostics).contains("no known QIR version"))
            << diagnostics;
      }
    }
  }
}

TEST_F(CompilerPipelineTest, QIRChecksLoopBoundsBeforeLowering) {
  const auto environment = makeBoundedQIREnvironment();
  for (const auto& [body, branchFlag] : {
           std::pair{"for int i in [0:2] { h q; }", 1},
           std::pair{"for int i in [0:3] { h q; }", 0},
           std::pair{"int i = 0; while (i < 4) { h q; i += 1; }", 0},
           std::pair{"output bit result; for int i in [0:2] { h q; } "
                     "int j = 0; while (j < 2) { h q; j += 1; } "
                     "result = measure q;",
                     0},
           // LLVM prints the two-bit measurement-feedback flag as -2.
           std::pair{"bit b = 0; while (!b) { h q; b = measure q; }", -2},
           std::pair{"array[int, 8] a = {0, 1, 2, 3, 4, 5, 6, 7}; "
                     "array[int, 4] b = a[0:2:6]; rx(b[3]) q;",
                     0},
           std::pair{"for int i in [0:1] { for int j in [0:2] { h q; } }", 0},
           std::pair{"bit b = measure q; int n = 2; if (b) { n = 3; } "
                     "for int i in [0:n] { h q; }",
                     0},
       }) {
    SCOPED_TRACE(body);
    auto input = QCProgram::fromOpenQASMString(
        std::string("OPENQASM 3; include \"stdgates.inc\"; qubit q; ") + body +
        " bit c = measure q;");
    MQT_ASSERT_SUCCESS(input);
    auto output = [&] {
      ScopedDiagnosticHandler handler(input->module().getContext(),
                                      [](Diagnostic&) { return success(); });
      auto copy = input->copy();
      attachTargetEnvironment(copy.module(), environment);
      return std::move(copy).intoQIR(QIRProfile::Adaptive);
    }();
    ASSERT_EQ(succeeded(output), branchFlag != 0);
    if (branchFlag == 0) {
      continue;
    }
    auto llvmIR = std::move(*output).intoLLVMIR();
    ASSERT_TRUE(succeeded(llvmIR));
    EXPECT_TRUE(StringRef(*llvmIR).contains("!\"backwards_branching\", i2 " +
                                            std::to_string(branchFlag)));
    auto qco = std::move(*input).intoQCO();
    ASSERT_TRUE(succeeded(qco));
    ASSERT_TRUE(succeeded(qco->compileForTarget(environment)));
    EXPECT_TRUE(StringRef(qco->str()).contains("scf."));
    auto qc = std::move(*qco).intoQC();
    ASSERT_TRUE(succeeded(qc));
    EXPECT_TRUE(succeeded(std::move(*qc).intoQIR(QIRProfile::Adaptive)));
  }
}

TEST_F(CompilerPipelineTest, WritableResultsRequireConfirmedTargetSupport) {
  for (const StringRef support :
       {"confirmed", "unknown", "absent", "constrained"}) {
    SCOPED_TRACE(support.str());
    QCProgramBuilder builder(context.get());
    builder.initialize();
    auto qubit = builder.allocQubit();
    auto bits = builder.allocClassicalBitRegister(3);
    builder.storeClassicalBit(builder.boolConstant(true), bits, 0);
    auto first = builder.measure(qubit, bits, 0);
    builder.x(qubit);
    auto last = builder.measure(qubit, bits, 1);
    auto corrected = arith::XOrIOp::create(builder, first, last);
    auto index =
        arith::IndexCastUIOp::create(builder, builder.getIndexType(), first);
    builder.storeClassicalBit(corrected, bits, index.getResult());
    auto input =
        QCProgram::fromModule(context, builder.finalize({bits, first}));
    MQT_ASSERT_SUCCESS(input);
    const auto supported = llvm::cantFail(
        PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
    std::vector<ProgramCapability> capabilities(
        supported.capabilities().begin(), supported.capabilities().end());
    if (support == "absent") {
      llvm::erase_if(capabilities, [](const auto& capability) {
        return capability.id == "qir.writable-results";
      });
    }
    if (support == "constrained") {
      for (auto& capability : capabilities) {
        if (capability.id == "qir.writable-results") {
          capability.constraints.push_back({.id = "vendor-limit", .value = 1});
        }
      }
    }
    auto payload = llvm::cantFail(PayloadSpecification::create(
        supported.format(), capabilities, support != "unknown"));
    attachTargetEnvironment(
        input->module(),
        TargetEnvironment(makeUnrestrictedTarget(), std::move(payload)));
    auto output = std::move(*input).intoQIR(QIRProfile::Adaptive);
    MQT_ASSERT_SUCCESS(output);
    if (support == "confirmed") {
      llvm::erase_if(capabilities, [](const auto& capability) {
        return capability.id == "qir.writable-results";
      });
      const auto unsupported = llvm::cantFail(PayloadSpecification::create(
          supported.format(), std::move(capabilities), true));
      const ScopedDiagnosticHandler handler(
          context.get(), [](Diagnostic&) { return success(); });
      EXPECT_TRUE(failed(
          mlir::qir::validateCapabilities(output->module(), unsupported)));
    }
    EXPECT_TRUE(succeeded(output->cleanup()));
    auto ir = std::move(*output).intoLLVMIR();
    MQT_ASSERT_SUCCESS(ir);
    EXPECT_EQ(ir->find("!\"writable_results\", i1 true") != std::string::npos,
              support == "confirmed");
    if (support == "confirmed") {
      // Model a backend whose unassigned static result starts as one.
      const auto init = ir->find("call void @__quantum__rt__initialize(");
      ASSERT_NE(init, std::string::npos);
      ir->insert(ir->find('\n', init),
                 "\n  call void @__quantum__rt__write_result(i1 true, ptr "
                 "inttoptr (i64 2 to ptr))");
    }
    std::string sinkText;
    llvm::raw_string_ostream sink(sinkText);
    auto session = value(::qir::JitSession::create(
        *ir, "computed-output", ::qir::Execution::Sampling, 17, &sink));
    std::vector<std::string> shots;
    ASSERT_EQ(value(session->sample(8, shots)), 0);
    EXPECT_EQ(shots, std::vector<std::string>(8, "1100"));
    if (support == "confirmed") {
      EXPECT_NE(sinkText.find("OUTPUT\tRESULT_ARRAY\t110"), std::string::npos);
    }
  }
}

TEST_F(CompilerPipelineTest, BoundedQIRSupportsQuantumStorage) {
  const auto environment = makeBoundedQIREnvironment();
  for (bool classicalHeap : {false, true}) {
    SCOPED_TRACE(classicalHeap);
    auto input = QCProgram::fromMLIRString(
        std::string("module { ") +
        (classicalHeap ? "func.func private @consume(memref<1xi64>) " : "") +
        "func.func @main() -> i1 attributes {mqt.entry_point} { " +
        (classicalHeap ? "%scratch = memref.alloc() : memref<1xi64> "
                         "func.call @consume(%scratch) : (memref<1xi64>) -> () "
                       : "") +
        R"mlir(
          %one = arith.constant 1 : index
          %zero = arith.constant 0 : index
          %reg = memref.alloc() : memref<1x!qc.qubit>
          %refs = memref.alloca(%one) : memref<?x!qc.qubit>
          %q = memref.load %reg[%zero] : memref<1x!qc.qubit>
          memref.store %q, %refs[%zero] : memref<?x!qc.qubit>
          %ref = memref.load %refs[%zero] : memref<?x!qc.qubit>
          qc.x %ref : !qc.qubit
          %result = qc.measure %ref : !qc.qubit -> i1
          memref.dealloc %reg : memref<1x!qc.qubit>
          return %result : i1
        } })mlir");
    MQT_ASSERT_SUCCESS(input);
    attachTargetEnvironment(input->module(), environment);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(input->module().getContext(),
                                    [&](Diagnostic& diagnostic) {
                                      diagnostics += diagnostic.str();
                                      return success();
                                    });
    auto output = input->copy().intoQIR(QIRProfile::Adaptive);
    if (classicalHeap) {
      EXPECT_TRUE(failed(output));
      EXPECT_TRUE(StringRef(diagnostics).contains("requires stack allocation"))
          << diagnostics;
      continue;
    }
    ASSERT_TRUE(succeeded(output)) << diagnostics;
    auto llvmIR = std::move(*output).intoLLVMIR();
    ASSERT_TRUE(succeeded(llvmIR));
    auto session = value(::qir::JitSession::create(
        *llvmIR, "quantum-storage", ::qir::Execution::Sampling, 42));
    std::vector<std::string> samples;
    ASSERT_EQ(value(session->sample(4, samples)), 0);
    EXPECT_EQ(samples, std::vector<std::string>(4, "1"));
  }
}

TEST_F(CompilerPipelineTest, QIRReceiverRangePromotesMinimumVersion) {
  for (const auto* version : {">=2,<3", ">=2.1,<3", "2.99"}) {
    auto input = QCProgram::fromOpenQASMString("OPENQASM 3; qubit q; h q;");
    MQT_ASSERT_SUCCESS(input);
    attachTargetEnvironment(
        input->module(),
        {makeUnrestrictedTarget(),
         llvm::cantFail(PayloadSpecification::create(
             {.id = "qir", .version = version, .profile = "base"}))});
    auto result = std::move(*input).intoQIR(QIRProfile::Base);
    MQT_ASSERT_SUCCESS(result);
    ASSERT_TRUE(succeeded(result->cleanup()));
    auto ir = std::move(*result).intoLLVMIR();
    MQT_ASSERT_SUCCESS(ir);
    EXPECT_TRUE(StringRef(*ir).contains(StringRef(version) == ">=2.1,<3"
                                            ? "!\"qir_minor_version\", i32 1"
                                            : "!\"qir_minor_version\", i32 0"));
  }
}

TEST_F(CompilerPipelineTest, ValidatesCapabilitiesAfterMemoryPromotion) {
  for (const auto* version : {"2.0", "2.1"}) {
    SCOPED_TRACE(version);
    auto qc = QCProgram::fromOpenQASMString("OPENQASM 3; bit one = true;");
    MQT_ASSERT_SUCCESS(qc);
    const TargetEnvironment environment(
        makeUnrestrictedTarget(),
        llvm::cantFail(PayloadSpecification::create(
            {.id = "qir", .version = version, .profile = "adaptive"})));
    attachTargetEnvironment(qc->module(), environment);
    auto program = std::move(*qc).intoQIR(QIRProfile::Adaptive);
    MQT_ASSERT_SUCCESS(program);
    auto ir = std::move(*program).intoLLVMIR();
    MQT_ASSERT_SUCCESS(ir);
    EXPECT_TRUE(StringRef(*ir).contains(
        "call void @__quantum__rt__bool_record_output(i1 true"));
    EXPECT_TRUE(StringRef(*ir).contains("!\"qir_minor_version\", i32 0"));
    EXPECT_FALSE(StringRef(*ir).contains("!\"arrays\""));
  }
}

TEST_F(CompilerPipelineTest, EmitsMinimumQIRVersion) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
qubit q;
bit result;
h q;
result = measure q;
)qasm";

  auto input = QCProgram::fromOpenQASMString(source.str());
  MQT_ASSERT_SUCCESS(input);
  for (const auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    auto qir = input->copy().intoQIR(profile);
    ASSERT_TRUE(mlir::succeeded(qir));
    const auto llvmIR = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(mlir::succeeded(llvmIR));
    EXPECT_NE(llvmIR->find("define i64 @main()"), std::string::npos);
    EXPECT_NE(llvmIR->find("!\"qir_major_version\", i32 2"), std::string::npos);
    EXPECT_NE(llvmIR->find(profile == QIRProfile::Adaptive
                               ? "!\"qir_minor_version\", i32 1"
                               : "!\"qir_minor_version\", i32 0"),
              std::string::npos);
    if (profile == QIRProfile::Adaptive) {
      EXPECT_NE(llvmIR->find("!\"dynamic_qubit_management\", i1 true"),
                std::string::npos);
      EXPECT_NE(llvmIR->find("!\"dynamic_result_management\", i1 false"),
                std::string::npos);
      EXPECT_NE(llvmIR->find("!\"backwards_branching\", i2 0"),
                std::string::npos);
      EXPECT_NE(llvmIR->find("!\"arrays\", i1 true"), std::string::npos);
    } else {
      EXPECT_NE(llvmIR->find("!\"dynamic_qubit_management\", i1 false"),
                std::string::npos);
      EXPECT_NE(llvmIR->find("!\"dynamic_result_management\", i1 false"),
                std::string::npos);
      EXPECT_EQ(llvmIR->find("!\"backwards_branching\""), std::string::npos);
      EXPECT_EQ(llvmIR->find("!\"arrays\""), std::string::npos);
    }
  }
}

// Explicit QIR preparation expands reusable unitary functions.
TEST_F(CompilerPipelineTest, PreparationExpandsNestedUnitaryCallsForQIR) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @phased_rotation(%q: !qc.qubit) attributes {mqt.unitary} {
      %phase = arith.constant 0.25 : f64
      %theta = arith.constant 0.3 : f64
      %phi = arith.constant 2.0 : f64
      %lambda = arith.constant 5.0 : f64
      qc.gphase(%phase)
      qc.u(%theta, %phi, %lambda) %q : !qc.qubit
      return
    }
    func.func @main() attributes {mqt.entry_point} {
      %exponent = arith.constant 4.0 : f64
      %control = qc.alloc : !qc.qubit
      %target = qc.alloc : !qc.qubit
      qc.ctrl(%control) targets(%ctrl_arg = %target) {
        qc.pow(%exponent) (%pow_arg = %ctrl_arg) {
          qc.call @phased_rotation(%pow_arg) : !qc.qubit
          qc.yield
        } : !qc.qubit
        qc.yield
      } : {!qc.qubit}, {!qc.qubit}
      qc.dealloc %target : !qc.qubit
      qc.dealloc %control : !qc.qubit
      return
    }
  })mlir";

  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, QCDialect, arith::ArithDialect,
                  func::FuncDialect, LLVM::LLVMDialect>();
  auto ownedContext = std::make_shared<MLIRContext>(registry);
  ownedContext->loadAllAvailableDialects();
  auto moduleOp = parseSourceString<ModuleOp>(source, ownedContext.get());
  ASSERT_TRUE(moduleOp);
  auto program = QCProgram::fromModule(ownedContext, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));

  for (const auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    auto input = program->copy();
    ASSERT_TRUE(succeeded(runWithPassManager(
        input.module(),
        [&](OpPassManager& pm) {
          const auto payload =
              llvm::cantFail(PayloadSpecification::forProgramFormat(
                  profile == QIRProfile::Base ? ProgramFormat::QIRBase
                                              : ProgramFormat::QIRAdaptive));
          populateQIRPreparationPipeline(
              pm, payload.materialize(*input.module().getContext()));
        },
        "failed to prepare QC for QIR")));
    auto qir = std::move(input).intoQIR(profile);
    ASSERT_TRUE(mlir::succeeded(qir));
    EXPECT_NE(qir->str().find("llvm.call @__quantum__qis__cu3__body"),
              std::string::npos);
    size_t relativePhaseCalls = 0;
    qir->module().walk([&](LLVM::CallOp call) {
      if (call.getCallee() != "__quantum__qis__p__body") {
        return;
      }
      llvm::APFloat angle(0.0);
      ASSERT_TRUE(matchPattern(call.getOperand(0), m_ConstantFloat(&angle)));
      if (angle.convertToDouble() == 1.0) {
        ++relativePhaseCalls;
      }
    });
    EXPECT_EQ(relativePhaseCalls, 1U);
  }
}

TEST_F(CompilerPipelineTest, QIRCountsPackedStaticQubits) {
  for (const auto* gate :
       {"qc.x %t : !qc.qubit", "qc.rx(%angle) %t : !qc.qubit"}) {
    SCOPED_TRACE(gate);
    auto qc = QCProgram::fromMLIRString(std::string(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %angle = arith.constant 0.25 : f64
        %q0 = qc.static 0 : !qc.qubit
        %q1 = qc.static 1 : !qc.qubit
        %q2 = qc.static 2 : !qc.qubit
        %q7 = qc.static 7 : !qc.qubit
        qc.ctrl(%q1, %q2, %q7) targets(%t = %q0) {
    )mlir") + gate + R"mlir(
          qc.yield
        } : {!qc.qubit, !qc.qubit, !qc.qubit}, {!qc.qubit}
        return
      }
    })mlir");
    MQT_ASSERT_SUCCESS(qc);
    ASSERT_TRUE(succeeded(verify(qc->module())));
    for (const auto format :
         {ProgramFormat::QIRBase, ProgramFormat::QIRAdaptive}) {
      auto output = runDefaultPipeline(CompilerInput{qc->copy()}, format);
      if (format == ProgramFormat::QIRBase) {
        EXPECT_TRUE(llvm::errorToBool(output.takeError()));
        continue;
      }
      MQT_ASSERT_SUCCESS(output);
      auto& qir = std::get<QIRProgram>(*output);
      ASSERT_TRUE(succeeded(verify(qir.module())));
      OpBuilder builder(qir.module().getContext());
      EXPECT_TRUE(llvm::is_contained(
          getMainFunction(qir.module()).getPassthroughAttr(),
          builder.getStrArrayAttr({"required_num_qubits", "8"})));
      EXPECT_TRUE(mlir::succeeded(std::move(qir).intoLLVMIR()));
    }
  }
}

TEST_F(CompilerPipelineTest, QIRPreservesSparseStaticQubitIdsAndCapacity) {
  auto qc = QCProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.static 7 : !qc.qubit
      qc.x %q : !qc.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(qc);
  ASSERT_TRUE(succeeded(verify(qc->module())));

  for (const auto format :
       {ProgramFormat::QIRBase, ProgramFormat::QIRAdaptive}) {
    auto output = runDefaultPipeline(CompilerInput{qc->copy()}, format);
    MQT_ASSERT_SUCCESS(output);
    auto moduleOp = std::get<QIRProgram>(*output).module();
    ASSERT_TRUE(succeeded(verify(moduleOp)));
    auto main = getMainFunction(moduleOp);
    ASSERT_TRUE(main);
    OpBuilder builder(moduleOp.getContext());
    EXPECT_TRUE(llvm::is_contained(
        main.getPassthroughAttr(),
        builder.getStrArrayAttr({"required_num_qubits", "8"})));

    LLVM::CallOp gate;
    main.walk([&](LLVM::CallOp call) {
      if (call.getCallee() == QIR_X) {
        gate = call;
      }
    });
    ASSERT_TRUE(gate);
    auto pointer = gate.getOperand(0).getDefiningOp<LLVM::IntToPtrOp>();
    ASSERT_TRUE(pointer);
    auto index = pointer.getArg().getDefiningOp<LLVM::ConstantOp>();
    ASSERT_TRUE(index);
    EXPECT_EQ(cast<IntegerAttr>(index.getValue()).getInt(), 7);
  }
}

TEST_F(CompilerPipelineTest, QIRPipelineHonorsAttachedGlobalPhaseRule) {
  auto program = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit q; gphase(0.25); x q;");
  MQT_ASSERT_SUCCESS(program);
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRBase));
  for (const bool keepsPhase : {false, true}) {
    SCOPED_TRACE(keepsPhase);
    using Capability = CompilerTarget::OperationCapability;
    std::vector operations{llvm::cantFail(Capability::create("x", 1, 0))};
    if (keepsPhase) {
      operations.push_back(llvm::cantFail(Capability::create("gphase", 0, 1)));
    }
    const auto target = llvm::cantFail(CompilerTarget::forGateSet(
        CompilerTarget::NativeOperations::fromOperations(operations)));
    attachTargetEnvironment(program->module(), {target, payload});
    auto compiled = runDefaultPipeline(program->copy(), ProgramFormat::QIRBase);
    MQT_ASSERT_SUCCESS(compiled);
    auto ir = std::move(std::get<QIRProgram>(*compiled)).intoLLVMIR();
    MQT_ASSERT_SUCCESS(ir);
    EXPECT_EQ(
        StringRef(*ir).contains("call void @__quantum__qis__gphase__body"),
        keepsPhase);
  }
}

TEST_F(CompilerPipelineTest, OpaqueQIRCallsPreserveSignatureAndCapacity) {
  auto input = QCProgram::fromMLIRString(R"mlir(
module {
  func.func private @gate(f64, !qc.qubit, !qc.qubit) attributes {mqt.source_name = "hop"}
  func.func private @adj(!qc.qubit) attributes {mqt.source_name = "sdg"}
  func.func private @u(f64, f64, f64, !qc.qubit) attributes {mqt.source_name = "u"}
  func.func private @u3(f64, f64, f64, !qc.qubit) attributes {mqt.source_name = "u3"}
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.static 7 : !qc.qubit
    %r = qc.static 2 : !qc.qubit
    %angle = arith.constant 0.25 : f64
    func.call @gate(%angle, %q, %r) : (f64, !qc.qubit, !qc.qubit) -> ()
    func.call @adj(%q) : (!qc.qubit) -> ()
    func.call @u(%angle, %angle, %angle, %q) : (f64, f64, f64, !qc.qubit) -> ()
    func.call @u3(%angle, %angle, %angle, %q) : (f64, f64, f64, !qc.qubit) -> ()
    return
  }
})mlir");
  MQT_ASSERT_SUCCESS(input);
  for (auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    auto qir = input->copy().intoQIR(profile);
    ASSERT_TRUE(succeeded(qir));
    auto text = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(succeeded(text));
    EXPECT_NE(text->find("@__quantum__qis__hop__body(double"),
              std::string::npos);
    EXPECT_NE(text->find("@__quantum__qis__s__adj(ptr"), std::string::npos);
    EXPECT_NE(text->find("i64 7 to ptr"), std::string::npos);
    EXPECT_NE(text->find("\"required_num_qubits\"=\"8\""), std::string::npos);
  }
}

TEST_F(CompilerPipelineTest, OpaqueQIRRejectsInvalidOrConflictingSignatures) {
  for (const auto* declaration : {
           "func.func private @gate(i64, !qc.qubit) attributes "
           "{mqt.source_name = "
           "\"hop\"}",
           "func.func private @gate(!qc.qubit) attributes {mqt.source_name = "
           "\"rx\"}",
           "func.func private @gate(!qc.qubit) attributes {mqt.source_name = "
           "\"prx\"}",
           "func.func private @gate(!qc.qubit) attributes {mqt.source_name = "
           "\"mz\"}",
           "func.func private @gate(!qc.qubit) attributes {mqt.source_name = "
           "\"x\"} "
           "func.func private @__quantum__qis__x__body(i64)",
       }) {
    auto input = QCProgram::fromMLIRString(
        std::string("module { ") + declaration +
        " func.func @main() attributes {mqt.entry_point} { return } }");
    MQT_ASSERT_SUCCESS(input);
    for (auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
      EXPECT_TRUE(failed(input->copy().intoQIR(profile)));
    }
  }
}

TEST_F(CompilerPipelineTest,
       OpaqueQIRPreservesSelfNamesAndRejectsForwardCollisions) {
  const std::string body = R"mlir(
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.static 7 : !qc.qubit
    func.call @__quantum__qis__x__body(%q) : (!qc.qubit) -> ()
    return
  }
})mlir";
  auto self = QCProgram::fromMLIRString(
      "module { func.func private @__quantum__qis__x__body(!qc.qubit) "
      "attributes {mqt.source_name = \"x\"}" +
      body);
  MQT_ASSERT_SUCCESS(self);
  auto collision = QCProgram::fromMLIRString(
      "module { func.func private @gate(!qc.qubit) attributes {mqt.source_name "
      "= \"x\"} "
      "func.func private @__quantum__qis__x__body(!qc.qubit)" +
      body);
  MQT_ASSERT_SUCCESS(collision);
  for (auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    auto qir = self->copy().intoQIR(profile);
    ASSERT_TRUE(succeeded(qir));
    auto text = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(succeeded(text));
    EXPECT_EQ(StringRef(*text).count("call void @__quantum__qis__x__body"), 1U);
    EXPECT_TRUE(failed(collision->copy().intoQIR(profile)));
  }
}

} // namespace mqt::test::compiler::qir_output
