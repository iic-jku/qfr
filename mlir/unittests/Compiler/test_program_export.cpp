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
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"

#include "CompilerPipelineTest.h"
#include "Support/IRVerification.h"
#include "support/TestSupport.hpp"

#include "capnp/message.h"
#include "capnp/serialize.h"
#include "gtest/gtest.h"
#include "jeff.capnp.h"
#include "jeff/IR/JeffDialect.h"
#include "jeff/IR/JeffOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::test::compiler::program_export {

using namespace mlir;
using namespace mlir::qco;

namespace jeff = mlir::jeff;

// Test: typed programs emit OpenQASM directly and through the pipeline.
TEST_F(CompilerPipelineTest, TypedProgramsEmitOpenQASM) {
  const std::string qasm = R"(OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
qubit idle;
h q[0];
ctrl @ x q[0], q[1];
bit[2] c = measure q;
)";
  auto directQC = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(directQC);
  auto pipelineQC = directQC->copy();
  auto direct = std::move(*directQC).intoOpenQASM3();
  ASSERT_TRUE(mlir::succeeded(direct));
  EXPECT_FALSE(directQC->isValid());
  EXPECT_TRUE(direct->source().starts_with("OPENQASM 3;\n"));
  EXPECT_EQ(direct->str(), direct->source());
  EXPECT_NE(direct->source().find("bit[2] c;"), std::string::npos);
  EXPECT_TRUE(llvm::errorToBool(
      direct->write(std::filesystem::path(testing::TempDir()) / "missing" /
                    "typed_program_output.qasm")));

  const auto path =
      std::filesystem::path(testing::TempDir()) / "typed_program_output.qasm";
  llvm::cantFail(direct->write(path));
  auto input = llvm::MemoryBuffer::getFile(path.string());
  ASSERT_TRUE(input);
  EXPECT_EQ((*input)->getBuffer(), direct->source());
  EXPECT_TRUE(static_cast<bool>(QCProgram::fromOpenQASMFile(path)));

  auto imported =
      runDefaultPipeline(CompilerInput(*direct), ProgramFormat::QCImport);
  MQT_ASSERT_SUCCESS(imported);
  ASSERT_TRUE(std::holds_alternative<QCProgram>(*imported));
  EXPECT_EQ(std::get<QCProgram>(*imported).inspect().numQubits, 3);

  auto compiled =
      runDefaultPipeline(CompilerInput(OpenQASMProgram(direct->source())),
                         ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_TRUE(std::holds_alternative<QIRProgram>(*compiled));

  auto result = runDefaultPipeline(CompilerInput(std::move(pipelineQC)),
                                   ProgramFormat::OpenQASM3);
  MQT_ASSERT_SUCCESS(result);
  ASSERT_TRUE(std::holds_alternative<OpenQASMProgram>(*result));
  const auto& optimized = std::get<OpenQASMProgram>(*result);
  EXPECT_TRUE(optimized.source().starts_with("OPENQASM 3;\n"));
  auto reparsed = QCProgram::fromOpenQASMString(optimized.source());
  MQT_ASSERT_SUCCESS(reparsed);
  EXPECT_EQ(reparsed->inspect().numQubits, 2);
  auto adaptiveQIR = std::move(*reparsed).intoQIR(QIRProfile::Adaptive);
  EXPECT_TRUE(mlir::succeeded(adaptiveQIR));
}

TEST_F(CompilerPipelineTest, OpenQASMExportPreservesConditionalArrayAngles) {
  auto program = QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.0;
    array[angle[8], 2] angles = {0.0, pi/2};
    qubit q;
    for angle[8] theta in angles {
      if (theta == angle[8](0.0)) { theta = pi/2; }
      ry(theta) q;
    }
    output bit result;
    result = measure q;
  )qasm");
  MQT_ASSERT_SUCCESS(program);
  auto exported = std::move(*program).intoOpenQASM3();
  ASSERT_TRUE(succeeded(exported));
  auto restored = QCProgram::fromOpenQASMString(exported->source());
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(succeeded(qco));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"1", 1}}));
}

TEST_F(CompilerPipelineTest, OpenQASM2UnrollsLoopsWithBoundCallArguments) {
  auto program = QCProgram::fromMLIRString(R"mlir(module {
    func.func private @repeat(%n: index, %q: !qc.qubit) {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %angle = arith.constant 1.5707963267948966 : f64
      scf.for %i = %zero to %n step %one {
        qc.ry(%angle) %q : !qc.qubit
      }
      return
    }
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %two = arith.constant 2 : index
      %q = qc.alloc : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      func.call @repeat(%two, %q) : (index, !qc.qubit) -> ()
      %bit = qc.measure %q : !qc.qubit -> i1
      cbit.store %bit, %bits[%zero] : !cbit.reg<1>
      return %bits : !cbit.reg<1>
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto direct = program->copy().intoOpenQASM2();
  MQT_ASSERT_SUCCESS(direct);
  auto compiled = runDefaultPipeline(CompilerInput(std::move(*program)),
                                     ProgramFormat::OpenQASM2);
  MQT_ASSERT_SUCCESS(compiled);

  for (const auto* output : {&*direct, &std::get<OpenQASMProgram>(*compiled)}) {
    auto restored = QCProgram::fromOpenQASMString(output->source());
    MQT_ASSERT_SUCCESS(restored);
    auto qco = std::move(*restored).intoQCO();
    MQT_ASSERT_SUCCESS(qco);
    auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 1, 42);
    MQT_ASSERT_SUCCESS(counts);
    EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"1", 1}}));
  }
}

TEST_F(CompilerPipelineTest, OpenQASM3ExportsMemoryWrittenByHelper) {
  auto program = QCProgram::fromMLIRString(R"mlir(module {
    func.func private @write(%slot: memref<f64>, %theta: f64) {
      memref.store %theta, %slot[] : memref<f64>
      return
    }
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %pi = arith.constant 3.141592653589793 : f64
      %slot = memref.alloca() : memref<f64>
      func.call @write(%slot, %pi) : (memref<f64>, f64) -> ()
      %angle = memref.load %slot[] : memref<f64>
      %q = qc.alloc : !qc.qubit
      qc.ry(%angle) %q : !qc.qubit
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %bit = qc.measure %q : !qc.qubit -> i1
      cbit.store %bit, %bits[%zero] : !cbit.reg<1>
      return %bits : !cbit.reg<1>
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto output = std::move(*program).intoOpenQASM3();
  MQT_ASSERT_SUCCESS(output);
  auto restored = QCProgram::fromOpenQASMString(output->source());
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  MQT_ASSERT_SUCCESS(qco);
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 1, 42);
  MQT_ASSERT_SUCCESS(counts);
  EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"1", 1}}));
}

TEST_F(CompilerPipelineTest, TypedOpenQASMExportReportsUnsupportedQC) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main(%value: i64) attributes {mqt.entry_point} {
      %qubit = qc.alloc : !qc.qubit
      qc.dealloc %qubit : !qc.qubit
      return
    }
  })mlir";
  auto program = QCProgram::fromMLIRString(source);
  MQT_ASSERT_SUCCESS(program);
  EXPECT_TRUE(mlir::failed(std::move(*program).intoOpenQASM3()));
  EXPECT_FALSE(program->isValid());
}

// Test: typed programs expose idempotent global-phase normalization.
TEST_F(CompilerPipelineTest, TypedProgramsNormalizeGlobalPhases) {
  const std::string qcSource = R"mlir(module {
    func.func @test() attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %a = arith.constant 0.25 : f64
      qc.gphase(%a)
      qc.x %q : !qc.qubit
      %b = arith.constant 0.5 : f64
      qc.gphase(%b)
      qc.dealloc %q : !qc.qubit
      return
    }
  })mlir";
  const std::string qcoSource = R"mlir(module {
    func.func @test() attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %a = arith.constant 0.25 : f64
      qco.gphase(%a)
      %q1 = qco.x %q : !qco.qubit
      %b = arith.constant 0.5 : f64
      qco.gphase(%b)
      qco.sink %q1 : !qco.qubit
      return
    }
  })mlir";

  auto qc = QCProgram::fromMLIRString(qcSource);
  auto qco = QCOProgram::fromMLIRString(qcoSource);
  MQT_ASSERT_SUCCESS(qc);
  MQT_ASSERT_SUCCESS(qco);
  ASSERT_TRUE(mlir::succeeded(qc->normalizeGlobalPhases()));
  ASSERT_TRUE(mlir::succeeded(qco->normalizeGlobalPhases()));
  EXPECT_EQ(StringRef(qc->str()).count("qc.gphase"), 1);
  EXPECT_EQ(StringRef(qco->str()).count("qco.gphase"), 1);

  const auto once = qco->str();
  ASSERT_TRUE(mlir::succeeded(qco->normalizeGlobalPhases()));
  EXPECT_EQ(qco->str(), once);

  auto textual = QCOProgram::fromMLIRString(qcoSource);
  MQT_ASSERT_SUCCESS(textual);
  ASSERT_TRUE(
      mlir::succeeded(textual->runPassPipeline("normalize-global-phases")));
  EXPECT_EQ(StringRef(textual->str()).count("qco.gphase"), 1);
}

// Test: typed QCO-to-jeff conversion expands reusable unitary functions.
TEST_F(CompilerPipelineTest, QCOProgramInlinesNestedUnitaryCallsIntoJeff) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @flip(%q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %out = qco.x %q : !qco.qubit
      return %out : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %two = arith.constant 2.0 : f64
      %q = qco.alloc : !qco.qubit
      %out = qco.pow(%two) (%arg = %q) {
        %called = qco.call @flip(%arg) : (!qco.qubit) -> !qco.qubit
        qco.yield %called : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      qco.sink %out : !qco.qubit
      return
    }
  })mlir";

  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, QCODialect, arith::ArithDialect,
                  func::FuncDialect, LLVM::LLVMDialect, jeff::JeffDialect>();
  auto ownedContext = std::make_shared<MLIRContext>(registry);
  ownedContext->loadAllAvailableDialects();
  auto moduleOp = parseSourceString<ModuleOp>(source, ownedContext.get());
  ASSERT_TRUE(moduleOp);
  auto qco = QCOProgram::fromModule(ownedContext, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(qco));

  auto jeffProgram = std::move(*qco).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeffProgram));
  EXPECT_EQ(jeffProgram->str().find("qco.call"), std::string::npos);
  EXPECT_TRUE(succeeded(verify(jeffProgram->module())));
  auto helper = jeffProgram->module().lookupSymbol<func::FuncOp>("flip");
  ASSERT_TRUE(helper);
  EXPECT_FALSE(mlir::mqt::isUnitaryFunction(helper));
  auto main = jeffProgram->module().lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  EXPECT_TRUE(main.getOps<func::CallOp>().empty());
  EXPECT_EQ(std::distance(main.getOps<jeff::XOp>().begin(),
                          main.getOps<jeff::XOp>().end()),
            1);
}

TEST_F(CompilerPipelineTest, JeffBinaryRoundTripPreservesReusableFunctions) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %angle = arith.constant 0.25 : f64
      %q = qco.alloc : !qco.qubit
      %a = qco.call @rotate(%angle, %q) : (f64, !qco.qubit) -> !qco.qubit
      %b = qco.call @rotate(%angle, %a) : (f64, !qco.qubit) -> !qco.qubit
      %c = qco.sx %b : !qco.qubit
      %bit, %out = func.call @read(%c) : (!qco.qubit) -> (i1, !qco.qubit)
      qco.sink %out : !qco.qubit
      return %bit : i1
    }
    func.func private @rotate(%angle: f64, %q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %out = qco.ry(%angle) %q : !qco.qubit
      return %out : !qco.qubit
    }
    func.func private @read(%q: !qco.qubit) -> (i1, !qco.qubit) {
      %out, %bit = qco.measure %q : !qco.qubit
      return %bit, %out : i1, !qco.qubit
    }
  })mlir";
  auto qco = QCOProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(qco);
  auto jeffProgram = std::move(*qco).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeffProgram));
  EXPECT_TRUE(succeeded(verify(jeffProgram->module())));
  EXPECT_EQ(jeffProgram->module()
                ->getAttrOfType<IntegerAttr>("jeff.entrypoint")
                .getUInt(),
            0);
  auto main = jeffProgram->module().lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  EXPECT_EQ(std::distance(main.getOps<func::CallOp>().begin(),
                          main.getOps<func::CallOp>().end()),
            3);
  auto helper = jeffProgram->module().lookupSymbol<func::FuncOp>("rotate");
  ASSERT_TRUE(helper);
  EXPECT_EQ(std::distance(helper.getOps<jeff::RyOp>().begin(),
                          helper.getOps<jeff::RyOp>().end()),
            1);

  auto restoredJeff = JeffProgram::fromBytes(jeffProgram->toBytes());
  MQT_ASSERT_SUCCESS(restoredJeff);
  auto restored = std::move(*restoredJeff).intoQCO();
  ASSERT_TRUE(mlir::succeeded(restored));
  EXPECT_TRUE(succeeded(verify(restored->module())));
  helper = restored->module().lookupSymbol<func::FuncOp>("rotate");
  ASSERT_TRUE(helper);
  EXPECT_TRUE(helper.isPrivate());
  EXPECT_FALSE(mlir::mqt::isUnitaryFunction(helper));
  EXPECT_EQ(std::distance(helper.getOps<qco::RYOp>().begin(),
                          helper.getOps<qco::RYOp>().end()),
            1);
  main = mlir::mqt::getEntryPoint(restored->module());
  ASSERT_TRUE(main);
  EXPECT_EQ(main.getSymName(), "main");
  EXPECT_EQ(std::distance(main.getOps<func::CallOp>().begin(),
                          main.getOps<func::CallOp>().end()),
            3);
  for (const auto format :
       {ProgramFormat::QIRBase, ProgramFormat::QIRAdaptive}) {
    auto output = runDefaultPipeline(CompilerInput{restored->copy()}, format);
    MQT_ASSERT_SUCCESS(output);
    EXPECT_TRUE(
        mlir::succeeded(std::get<QIRProgram>(std::move(*output)).intoLLVMIR()));
  }
  auto targeted = restored->copy();
  ASSERT_TRUE(mlir::succeeded(targeted.compileForTarget(TargetEnvironment(
      makeSparseUCZTarget(true), makePayloadSpecification()))));
  EXPECT_EQ(llvm::range_size(targeted.module().getOps<func::FuncOp>()), 1);
  auto qc = std::move(*restored).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  EXPECT_TRUE(succeeded(verify(qc->module())));
  helper = qc->module().lookupSymbol<func::FuncOp>("rotate");
  ASSERT_TRUE(helper);
  EXPECT_EQ(helper.getNumResults(), 0);
}

TEST_F(CompilerPipelineTest, JeffRejectsMutableClassicalHelperArguments) {
  auto qco = QCOProgram::fromMLIRString(R"mlir(module {
    func.func private @helper(%bits: !cbit.reg<1>) {
      return
    }
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      qco.sink %q : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(qco);
  EXPECT_TRUE(mlir::failed(std::move(*qco).intoJeff()));
  EXPECT_FALSE(qco->isValid());
}

TEST_F(CompilerPipelineTest, RejectsJeffModuleWithoutFunctions) {
  capnp::MallocMessageBuilder message;
  message.initRoot<::jeff::Module>().setVersionMinor(3);
  EXPECT_TRUE(llvm::errorToBool(
      (JeffProgram::fromMessage(message.getRoot<::jeff::Module>()))
          .takeError()));
  auto words = capnp::messageToFlatArray(message);
  EXPECT_TRUE(llvm::errorToBool((JeffProgram::fromBytes(std::as_bytes(
                                     std::span(words.begin(), words.size()))))
                                    .takeError()));
}

// Test: jeff programs round-trip through their binary APIs.
TEST_F(CompilerPipelineTest, JeffProgramsRoundTripThroughBytesAndFiles) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
x q;
)";
  const auto path = std::filesystem::path(testing::TempDir()) /
                    "typed_program_round_trip.jeff";

  auto qc = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto jeffResult = std::move(*qco).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeffResult));
  auto jeff = std::move(*jeffResult);
  const auto bytes = jeff.toBytes();
  ASSERT_FALSE(bytes.empty());
  ASSERT_TRUE(succeeded(jeff.write(path)));

  auto fromBytes = JeffProgram::fromBytes(bytes);
  auto fromFile = JeffProgram::fromFile(path);
  MQT_ASSERT_SUCCESS(fromBytes);
  MQT_ASSERT_SUCCESS(fromFile);
  EXPECT_EQ(fromBytes->str(), fromFile->str());
  EXPECT_EQ(fromBytes->toBytes(), bytes);
  EXPECT_EQ(jeff.copy().toBytes(), bytes);
  EXPECT_TRUE(mlir::succeeded(fromBytes->cleanup()));
  EXPECT_FALSE(fromBytes->str().empty());

  auto roundTrip = std::move(*fromFile).intoQCO();
  ASSERT_TRUE(mlir::succeeded(roundTrip));
  EXPECT_TRUE(mlir::verify(roundTrip->module()).succeeded());
  const std::vector<std::byte> invalid(1);
  EXPECT_TRUE(llvm::errorToBool((JeffProgram::fromBytes(invalid)).takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (JeffProgram::fromFile(path.parent_path() / "missing" / "input.jeff"))
          .takeError()));
  EXPECT_TRUE(
      failed(jeff.write(path.parent_path() / "missing" / "output.jeff")));
}

TEST_F(CompilerPipelineTest, JeffProgramsRoundTripThroughSegmentedMessages) {
  auto qco = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %r = qco.h %q : !qco.qubit
      qco.sink %r : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(qco);
  auto program = std::move(*qco).intoJeff();
  ASSERT_TRUE(mlir::succeeded(program));
  const auto bytes = program->toBytes();
  std::optional<JeffProgram> fromRoot;
  std::optional<JeffProgram> fromSegments;
  {
    capnp::MallocMessageBuilder message(1,
                                        capnp::AllocationStrategy::FIXED_SIZE);
    ASSERT_TRUE(succeeded(program->toMessage(message)));
    const auto segments = message.getSegmentsForOutput();
    ASSERT_GT(segments.size(), 1U);
    fromRoot = llvm::cantFail(
        JeffProgram::fromMessage(message.getRoot<::jeff::Module>()));
    capnp::SegmentArrayMessageReader reader(segments);
    fromSegments = llvm::cantFail(
        JeffProgram::fromMessage(reader.getRoot<::jeff::Module>()));
  }
  ASSERT_TRUE(fromRoot.has_value());
  ASSERT_TRUE(fromSegments.has_value());
  EXPECT_EQ(fromRoot->toBytes(), bytes);
  EXPECT_EQ(fromSegments->toBytes(), bytes);
  auto roundTrip = std::move(*fromSegments).intoQCO();
  ASSERT_TRUE(mlir::succeeded(roundTrip));
  EXPECT_TRUE(succeeded(verify(roundTrip->module())));
}

TEST_F(CompilerPipelineTest, OpenQASMDiscardsInlinedEntryPhase) {
  auto program = QCProgram::fromMLIRString(R"mlir(module {
    func.func private @phase(%theta: f64, %q: !qc.qubit) -> f64 {
      %angle = math.tanh %theta : f64
      qc.inv(%inside = %q) {
        qc.gphase(%angle)
        qc.yield
      } : !qc.qubit
      return %theta : f64
    }
    func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
      %q = qc.static 0 : !qc.qubit
      %value = func.call @phase(%theta, %q) : (f64, !qc.qubit) -> f64
      qc.rx(%value) %q : !qc.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  attachTargetEnvironment(
      program->module(), {makeCZTarget({{"rx", 1}}),
                          llvm::cantFail(PayloadSpecification::forProgramFormat(
                              ProgramFormat::OpenQASM3))});
  auto qasm = std::move(*program).intoOpenQASM3();
  ASSERT_TRUE(succeeded(qasm));
  EXPECT_TRUE(StringRef(qasm->source()).contains("rx(theta) $0;"));
  EXPECT_FALSE(StringRef(qasm->source()).contains("gphase"));
}

TEST_F(CompilerPipelineTest, OpenQASMReceiverVersionFloorAndFutureMinorInput) {
  for (const auto* version : {">=3,<4", ">=3.1,<4"}) {
    auto input = QCProgram::fromOpenQASMString(
        "OPENQASM 3.99; include \"stdgates.inc\"; qubit q; h q;");
    MQT_ASSERT_SUCCESS(input);
    const auto payload = llvm::cantFail(
        PayloadSpecification::create({.id = "openqasm", .version = version}));
    attachTargetEnvironment(
        input->module(), TargetEnvironment(makeUnrestrictedTarget(), payload));
    auto output = std::move(*input).intoOpenQASM3();
    MQT_ASSERT_SUCCESS(output);
    EXPECT_TRUE(output->source().starts_with(
        StringRef(version) == ">=3,<4" ? "OPENQASM 3;" : "OPENQASM 3.1;"));
  }
  auto qasm2 = QCProgram::fromOpenQASMString(
      "OPENQASM 2.99; include \"qelib1.inc\"; qreg q[1]; h q[0];");
  MQT_ASSERT_SUCCESS(qasm2);
  EXPECT_TRUE(succeeded(std::move(*qasm2).intoOpenQASM2()));
  auto unsupported = QCProgram::fromOpenQASMString("OPENQASM 4; qubit q;");
  EXPECT_FALSE(unsupported);
  llvm::consumeError(unsupported.takeError());
}

} // namespace mqt::test::compiler::program_export
