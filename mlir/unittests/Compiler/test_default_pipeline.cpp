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
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Support/Passes.h"

#include "CompilerPipelineTest.h"
#include "Support/IRVerification.h"
#include "TestCaseUtils.h"
#include "qasm_programs.h"
#include "qc_programs.h"
#include "qir_programs.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"
#include "jeff/IR/JeffDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::test::compiler::default_pipeline {

using namespace mlir;
using namespace mlir::qc;
using namespace mlir::qco;
using namespace mlir::qir;

namespace jeff = mlir::jeff;

using QCProgramBuilderFn = NamedMLIRBuilder<QCProgramBuilder>;
using QIRProgramBuilderFn = NamedMLIRBuilder<QIRProgramBuilder>;

namespace {

struct CompilerPipelineTestCase {
  std::string name;
  QCProgramBuilderFn qcProgramBuilder;
  QCProgramBuilderFn qcReferenceBuilder;
  QIRProgramBuilderFn qirReferenceBuilder;
  bool convertToQIR = true;
  std::string qcoPipeline = "mqt-qco-default";
};

class NativeQCProgramPipelineTest
    : public CompilerPipelineTest,
      public testing::WithParamInterface<CompilerPipelineTestCase> {
protected:
  [[nodiscard]] OwningOpRef<ModuleOp>
  buildQCReference(const QCProgramBuilderFn builder) const {
    auto moduleOp = ::mqt::test::buildMLIRProgram(context.get(), builder);
    EXPECT_TRUE(runQCCleanupPipeline(moduleOp.get()).succeeded());
    return moduleOp;
  }

  [[nodiscard]] OwningOpRef<ModuleOp>
  buildQIRReference(const QIRProgramBuilderFn builder) const {
    auto moduleOp = ::mqt::test::buildMLIRProgram(
        context.get(), builder, QIRProgramBuilder::Profile::Adaptive, true);
    EXPECT_TRUE(runQIRCleanupPipeline(moduleOp.get(), QIRProfile::Adaptive)
                    .succeeded());
    return moduleOp;
  }

  [[nodiscard]] OwningOpRef<ModuleOp>
  parseRecordedModule(const std::string& ir) const {
    return parseSourceString<ModuleOp>(ir, context.get());
  }

  static void ignoreSingleQIRResultLabel(ModuleOp moduleOp) {
    constexpr llvm::StringLiteral prefix = "qir.result_label_";
    size_t numLabels = 0;
    moduleOp.walk([&](LLVM::GlobalOp op) {
      numLabels += op.getSymName().starts_with(prefix);
    });
    if (numLabels != 1) {
      return;
    }
    moduleOp.walk([&](Operation* op) {
      if (const auto name = op->getAttrOfType<StringAttr>("sym_name");
          name && name.getValue().starts_with(prefix)) {
        op->removeAttr("sym_name");
        op->removeAttr("value");
      }
      if (const auto name = op->getAttrOfType<FlatSymbolRefAttr>("global_name");
          name && name.getValue().starts_with(prefix)) {
        op->removeAttr("global_name");
      }
    });
  }

  void expectEquivalent(const std::string& stage, const std::string& ir,
                        ModuleOp expected) const {
    auto actual = parseRecordedModule(ir);
    ASSERT_TRUE(actual) << stage << " failed to parse";
    EXPECT_TRUE(verify(*actual).succeeded());
    EXPECT_TRUE(verify(expected).succeeded());
    // Compare the same parser representation: LLVM builders can omit optional
    // default properties that the textual parser materializes (unnamed_addr).
    std::string referenceIR;
    llvm::raw_string_ostream referenceStream(referenceIR);
    expected.print(referenceStream);
    auto parsedExpected = parseRecordedModule(referenceIR);
    ASSERT_TRUE(parsedExpected);
    expected = parsedExpected.get();
    // Dedicated translation and QIR-lowering tests cover exact source labels.
    // The shared program fixtures use synthesized cN labels, so exclude labels
    // from their structural program comparison.
    ignoreSingleQIRResultLabel(actual.get());
    ignoreSingleQIRResultLabel(expected);
    EXPECT_TRUE(areModulesEquivalentWithPermutations(actual.get(), expected));
  }
};

class OpenQASMCompilerPipelineTest
    : public testing::TestWithParam<qasm::OpenQASMProgram> {};

struct EntryInfo {
  std::vector<std::string> resultTypes;
  std::vector<std::string> outputRecordings;
};

} // namespace

[[nodiscard]] static std::string
openQASMProgramName(const testing::TestParamInfo<qasm::OpenQASMProgram>& info) {
  std::string name = info.param.name.str();
  for (auto& character : name) {
    if (std::isalnum(static_cast<unsigned char>(character)) == 0) {
      character = '_';
    }
  }
  return name;
}

[[nodiscard]] static std::string printType(const Type type) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  type.print(stream);
  return text;
}

[[nodiscard]] static std::optional<EntryInfo>
inspectEntry(const llvm::StringRef ir) {
  DialectRegistry registry;
  registry.insert<cbit::CBitDialect, QCDialect, QCODialect,
                  qtensor::QTensorDialect, arith::ArithDialect,
                  cf::ControlFlowDialect, func::FuncDialect, math::MathDialect,
                  memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect,
                  ub::UBDialect, LLVM::LLVMDialect, jeff::JeffDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto moduleOp = parseSourceString<ModuleOp>(ir, &context);
  if (!moduleOp) {
    return std::nullopt;
  }

  EntryInfo info;
  if (auto main = moduleOp->lookupSymbol<func::FuncOp>("main")) {
    for (const auto type : main.getFunctionType().getResults()) {
      info.resultTypes.push_back(printType(type));
    }
    return info;
  }

  auto main = moduleOp->lookupSymbol<LLVM::LLVMFuncOp>("main");
  if (!main) {
    return std::nullopt;
  }
  const auto result = main.getFunctionType().getReturnType();
  if (!isa<LLVM::LLVMVoidType>(result)) {
    info.resultTypes.push_back(printType(result));
  }
  main.walk([&](LLVM::CallOp call) {
    const auto callee = call.getCallee();
    if (callee &&
        (*callee == QIR_RECORD_OUTPUT || *callee == QIR_ARRAY_RECORD_OUTPUT ||
         *callee == QIR_RESULT_ARRAY_RECORD_OUTPUT)) {
      info.outputRecordings.emplace_back(*callee);
    }
  });
  return info;
}

[[nodiscard]] static testing::AssertionResult throughOptimizedQCO(
    const qasm::OpenQASMProgram& source, mlir::FailureOr<QCProgram>& restored,
    std::vector<std::string>& resultTypes, bool prepareForQIR = false) {
  auto qc = QCProgram::fromOpenQASMString(source.source.str());
  if (llvm::errorToBool(qc.takeError())) {
    return testing::AssertionFailure()
           << source.name.str() << ": OpenQASM to QC";
  }
  const auto qcEntry = inspectEntry(qc->str());
  if (!qcEntry) {
    return testing::AssertionFailure()
           << source.name.str() << ": inspect QC entry";
  }
  resultTypes = qcEntry->resultTypes;
  auto qco = std::move(*qc).intoQCO();
  if (mlir::failed(qco) ||
      (prepareForQIR && mlir::failed(qco->runPassPipeline("inline"))) ||
      mlir::failed(qco->cleanup()) ||
      mlir::failed(qco->runPassPipeline("mqt-qco-default")) ||
      mlir::failed(qco->cleanup())) {
    return testing::AssertionFailure()
           << source.name.str() << ": QC/QCO optimization";
  }
  restored = std::move(*qco).intoQC();
  if (mlir::failed(restored) || mlir::failed(restored->cleanup())) {
    return testing::AssertionFailure()
           << source.name.str() << ": optimized QCO to QC";
  }
  const auto restoredEntry = inspectEntry(restored->str());
  if (!restoredEntry || restoredEntry->resultTypes != resultTypes) {
    return testing::AssertionFailure()
           << source.name.str() << ": reconstructed QC changed entry results";
  }
  return testing::AssertionSuccess();
}

[[nodiscard]] static testing::AssertionResult
roundTripThroughOptimizedJeff(const qasm::OpenQASMProgram& source,
                              mlir::FailureOr<QCProgram>& restored,
                              std::vector<std::string>& resultTypes) {
  auto qc = QCProgram::fromOpenQASMString(source.source.str());
  if (llvm::errorToBool(qc.takeError())) {
    return testing::AssertionFailure()
           << source.name.str() << ": OpenQASM to QC";
  }
  const auto qcEntry = inspectEntry(qc->str());
  if (!qcEntry) {
    return testing::AssertionFailure()
           << source.name.str() << ": inspect QC entry";
  }
  resultTypes = qcEntry->resultTypes;

  const auto matchesEntry =
      [&](const Program& program, const llvm::StringRef stage,
          const bool allowClassicalRegisterStorageConversion = false) {
        const auto entry = inspectEntry(program.str());
        if (!entry) {
          return testing::AssertionFailure()
                 << source.name.str() << ": inspect " << stage.str()
                 << " entry";
        }
        auto observedTypes = entry->resultTypes;
        auto expectedTypes = resultTypes;
        if (allowClassicalRegisterStorageConversion) {
          const auto normalizeClassicalRegister = [](std::string& type) {
            const auto text = StringRef(type);
            if (text.starts_with("!cbit.reg<") && text.ends_with(">")) {
              type = "tensor<" +
                     text.drop_front(StringRef("!cbit.reg<").size())
                         .drop_back()
                         .str() +
                     "xi1>";
            }
          };
          llvm::for_each(observedTypes, normalizeClassicalRegister);
          llvm::for_each(expectedTypes, normalizeClassicalRegister);
        }
        if (observedTypes != expectedTypes) {
          return testing::AssertionFailure()
                 << source.name.str() << ": " << stage.str()
                 << " changed entry result types";
        }
        return testing::AssertionSuccess();
      };

  auto qco = std::move(*qc).intoQCO();
  if (mlir::failed(qco) || mlir::failed(qco->cleanup()) ||
      mlir::failed(qco->runPassPipeline("mqt-qco-default")) ||
      mlir::failed(qco->cleanup())) {
    return testing::AssertionFailure()
           << source.name.str() << ": QC/QCO optimization";
  }
  if (auto result = matchesEntry(*qco, "optimized QCO"); !result) {
    return result;
  }
  const auto optimizedQCO = qco->str();
  auto jeff = std::move(*qco).intoJeff();
  if (mlir::failed(jeff) || mlir::failed(jeff->cleanup())) {
    return testing::AssertionFailure() << source.name.str() << ": QCO to jeff\n"
                                       << optimizedQCO;
  }
  if (auto result = matchesEntry(*jeff, "jeff", true); !result) {
    return result;
  }
  const auto bytes = jeff->toBytes();
  if (bytes.empty()) {
    return testing::AssertionFailure()
           << source.name.str() << ": jeff serialization";
  }
  auto restoredJeff = JeffProgram::fromBytes(bytes);
  if (llvm::errorToBool(restoredJeff.takeError()) ||
      mlir::failed(restoredJeff->cleanup())) {
    return testing::AssertionFailure()
           << source.name.str() << ": jeff deserialization";
  }
  if (auto result = matchesEntry(*restoredJeff, "restored jeff", true);
      !result) {
    return result;
  }
  auto restoredQCO = std::move(*restoredJeff).intoQCO();
  if (mlir::failed(restoredQCO) || mlir::failed(restoredQCO->cleanup())) {
    return testing::AssertionFailure()
           << source.name.str() << ": restored jeff to QCO";
  }
  if (auto result = matchesEntry(*restoredQCO, "restored QCO"); !result) {
    return result;
  }
  restored = std::move(*restoredQCO).intoQC();
  if (mlir::failed(restored) || mlir::failed(restored->cleanup())) {
    return testing::AssertionFailure()
           << source.name.str() << ": restored QCO to QC";
  }
  return matchesEntry(*restored, "restored QC");
}

namespace {

enum class OutputRecordingShape : std::uint8_t { AdaptiveArrays, BaseArrays };

} // namespace

static void expectQIRArtifacts(QIRProgram program, const llvm::StringRef name,
                               const ArrayRef<std::string> sourceResultTypes,
                               const OutputRecordingShape outputShape) {
  const auto entry = inspectEntry(program.str());
  ASSERT_TRUE(entry) << name.str() << ": QIR entry inspection";
  ASSERT_EQ(entry->resultTypes.size(), 1) << name.str() << ": QIR main result";
  EXPECT_EQ(entry->resultTypes.front(), "i64")
      << name.str() << ": QIR main status type";
  if (!sourceResultTypes.empty()) {
    EXPECT_FALSE(entry->outputRecordings.empty())
        << name.str() << ": QIR output recording";
  }
  if (name == "broadcast-custom-gate") {
    std::vector<std::string> expected;
    if (outputShape == OutputRecordingShape::AdaptiveArrays) {
      expected.assign(2, QIR_RESULT_ARRAY_RECORD_OUTPUT);
    } else {
      expected = {
          QIR_ARRAY_RECORD_OUTPUT, QIR_RECORD_OUTPUT,       QIR_RECORD_OUTPUT,
          QIR_RECORD_OUTPUT,       QIR_ARRAY_RECORD_OUTPUT, QIR_RECORD_OUTPUT,
      };
    }
    EXPECT_EQ(entry->outputRecordings, expected)
        << name.str() << ": QIR multi-output recording order";
  }
  auto llvmIR = program.copy().intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR)) << name.str() << ": LLVM IR translation";
  EXPECT_FALSE(llvmIR->empty()) << name.str() << ": LLVM IR is empty";
  auto bitcode = std::move(program).intoBitcode();
  ASSERT_TRUE(mlir::succeeded(bitcode))
      << name.str() << ": bitcode translation";
  ASSERT_GE(bitcode->size(), 4) << name.str() << ": bitcode header";
  EXPECT_EQ(std::to_integer<std::uint8_t>((*bitcode)[0]), 0x42U);
  EXPECT_EQ(std::to_integer<std::uint8_t>((*bitcode)[1]), 0x43U);
  EXPECT_EQ(std::to_integer<std::uint8_t>((*bitcode)[2]), 0xC0U);
  EXPECT_EQ(std::to_integer<std::uint8_t>((*bitcode)[3]), 0xDEU);
}

namespace {

class OpenQASMBasePipelineTest
    : public testing::TestWithParam<qasm::OpenQASMProgram> {};

class OpenQASMJeffPipelineTest
    : public testing::TestWithParam<qasm::OpenQASMProgram> {};

} // namespace

TEST_P(NativeQCProgramPipelineTest, CanonicalizationConverges) {
  auto moduleOp =
      ::mqt::test::buildMLIRProgram(context.get(), GetParam().qcProgramBuilder);
  ASSERT_TRUE(moduleOp);
  auto qc = QCProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(succeeded(qc));
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(qco));
  PassManager manager(context.get());
  populateQCOCleanupPipeline(manager);
  for (auto& pass : manager.getPasses()) {
    if (pass.getArgument() == "canonicalize") {
      ASSERT_TRUE(succeeded(pass.initializeOptions(
          "test-convergence=true", [](const llvm::Twine& message) {
            ADD_FAILURE() << message.str();
            return failure();
          })));
    }
  }
  ASSERT_TRUE(succeeded(manager.run(qco->module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(qco->module())));
}

TEST_P(NativeQCProgramPipelineTest, EndToEndPipeline) {
  SCOPED_TRACE(
      llvm::formatv("CompilerPipeline: {0}, original={1}, qcReference={2}, "
                    "qirReference={3}, qcoPipeline={4}",
                    GetParam().name,
                    displayName(GetParam().qcProgramBuilder.name),
                    displayName(GetParam().qcReferenceBuilder.name),
                    displayName(GetParam().qirReferenceBuilder.name),
                    GetParam().qcoPipeline)
          .str());
  const auto& testCase = GetParam();
  const auto name = " (" + testCase.name + ")";
  DeferredPrinter printer;

  ASSERT_TRUE(testCase.qcProgramBuilder);
  auto moduleOp =
      ::mqt::test::buildMLIRProgram(context.get(), testCase.qcProgramBuilder);
  ASSERT_TRUE(moduleOp);
  printer.record(moduleOp.get(), "QC Input" + name);
  EXPECT_TRUE(verify(*moduleOp).succeeded());

  auto input = QCProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(input));
  auto compiled = runDefaultPipeline(
      CompilerInput{std::move(*input)},
      testCase.convertToQIR ? ProgramFormat::QIRAdaptive : ProgramFormat::QC,
      testCase.qcoPipeline);
  MQT_ASSERT_SUCCESS(compiled);

  if (auto* qc = std::get_if<QCProgram>(&*compiled)) {
    ASSERT_TRUE(succeeded(verify(qc->module())));
    // Compare canonical QC on both sides; compilation retains layout metadata.
    ASSERT_TRUE(succeeded(qc->cleanup()));
  }

  OwningOpRef<ModuleOp> expected;
  if (testCase.convertToQIR) {
    ASSERT_TRUE(testCase.qirReferenceBuilder);
    expected = buildQIRReference(testCase.qirReferenceBuilder);
  } else {
    ASSERT_TRUE(testCase.qcReferenceBuilder);
    expected = buildQCReference(testCase.qcReferenceBuilder);
  }
  ASSERT_TRUE(expected);
  const auto actualIR =
      std::visit([](const auto& value) { return value.str(); }, *compiled);
  expectEquivalent("Final output", actualIR, expected.get());
}

TEST(OpenQASMCompilerOutputTest, PreservesClassicalSliceInterchange) {
  constexpr StringLiteral source = R"qasm(
OPENQASM 3.1;
bit[6] b = "110101";
bit[3] a = b[5:-2:0];
b[1:3] = b[0:2];
qubit q;
reset q;
if (a == "001" && b == "111011") { x q; }
output bit ok;
ok = measure q;
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  ASSERT_TRUE(mlir::succeeded(qc->cleanup()));
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  ASSERT_TRUE(mlir::succeeded(qco->cleanup()));
  auto jeff = std::move(*qco).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeff));
  auto restored = std::move(*jeff).intoQCO();
  ASSERT_TRUE(mlir::succeeded(restored));
  auto counts =
      qco::sample(mlir::mqt::getEntryPoint(restored->module()), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1);
  EXPECT_EQ(counts->begin()->first, "1");
}

TEST(OpenQASMCompilerOutputTest, PreservesPowersOfUserDefinedGates) {
  // Without stdgates.inc, x can be a custom gate. Here x² = RY(π).
  auto emitted = runDefaultPipeline(
      OpenQASMProgram("OPENQASM 3; gate x q { U(pi/2, 0, 0) q; } "
                      "qubit q; pow(2) @ x q; output bit c; c = measure q;"),
      ProgramFormat::OpenQASM3);
  MQT_ASSERT_SUCCESS(emitted);
  auto restored = QCProgram::fromOpenQASMString(
      std::get<OpenQASMProgram>(*emitted).source());
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(succeeded(qco));
  ASSERT_TRUE(succeeded(qco->runPassPipeline("unroll-modifiers")));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1);
  EXPECT_EQ(counts->begin()->first, "1");
}

TEST(OpenQASMCompilerOutputTest, PreservesDefinedValuesOnUnreachableLoopEdges) {
  auto program = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit q; output bit[1] c; "
      "int i = 0; while (true) { i += 1; if (i > 0) { break; } x q; i += 1; } "
      "c[0] = i == 1;");
  MQT_ASSERT_SUCCESS(program);
  auto emitted =
      runDefaultPipeline(std::move(*program), ProgramFormat::OpenQASM3);
  MQT_ASSERT_SUCCESS(emitted);
  auto restored = QCProgram::fromOpenQASMString(
      std::get<OpenQASMProgram>(*emitted).source());
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1);
  EXPECT_EQ(counts->begin()->first, "1");
}

TEST(OpenQASMCompilerOutputTest, LowersAffineQuantumLoopsToJeff) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
qubit[4] q;
bit[4] c;
for int i in [0:3] {
  h q[i];
}
for int i in [0:2] {
  cx q[i], q[i + 1];
}
c = measure q;
)qasm";

  auto qc = QCProgram::fromOpenQASMString(source.str());
  MQT_ASSERT_SUCCESS(qc);
  const auto imported = qc->str();
  EXPECT_EQ(imported.find("i128"), std::string::npos);
  EXPECT_EQ(imported.find("arith.select"), std::string::npos);
  EXPECT_EQ(imported.find("cf.assert"), std::string::npos);

  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  ASSERT_TRUE(mlir::succeeded(qco->cleanup()));
  ASSERT_TRUE(mlir::succeeded(qco->runPassPipeline("mqt-qco-default")));
  ASSERT_TRUE(mlir::succeeded(qco->cleanup()));
  const auto optimized = qco->str();
  auto jeff = std::move(*qco).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeff)) << optimized;
  EXPECT_TRUE(mlir::succeeded(jeff->cleanup()));
}

TEST(OpenQASMCompilerOutputTest,
     CanonicalizesMixedScalarAndRegisterResultsThroughQCO) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
output int count;
count = 1;
output bit[2] bits;
bits[0] = true;
bits[1] = false;
output float ratio;
ratio = 2.0;
)qasm";
  const qasm::OpenQASMProgram program{
      .name = "mixed-output-results",
      .source = source,
  };

  mlir::FailureOr<QCProgram> restoredQC;
  std::vector<std::string> resultTypes;
  ASSERT_TRUE(throughOptimizedQCO(program, restoredQC, resultTypes));
  EXPECT_EQ(resultTypes,
            (std::vector<std::string>{"i64", "!cbit.reg<2>", "f64"}));
  ASSERT_TRUE(mlir::succeeded(restoredQC));
  auto emitted = std::move(*restoredQC).intoOpenQASM3();
  ASSERT_TRUE(mlir::succeeded(emitted));
  EXPECT_NE(emitted->source().find("int _mqt_out0;"), std::string::npos);
  EXPECT_NE(emitted->source().find("bit[2] bits;"), std::string::npos);
  EXPECT_NE(emitted->source().find("float _mqt_out1;"), std::string::npos);
  EXPECT_TRUE(
      static_cast<bool>(QCProgram::fromOpenQASMString(emitted->source())));
}

TEST(OpenQASMCompilerOutputTest, GlobalPhasesTraverseQCQCOJeffAndQIRScopes) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
gate phased q {
  gphase(0.371);
  x q;
}
qubit[2] q;
ctrl @ phased q[0], q[1];
bit flag = measure q[0];
if (flag) {
  gphase(0.25);
  h q[1];
} else {
  gphase(-0.5);
  z q[1];
}
)qasm";

  auto qc = QCProgram::fromOpenQASMString(source.str());
  MQT_ASSERT_SUCCESS(qc);
  ASSERT_TRUE(mlir::succeeded(qc->cleanup()));
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  ASSERT_TRUE(mlir::succeeded(qco->cleanup()));

  auto jeffInput = qco->copy();
  auto jeff = std::move(jeffInput).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeff));
  ASSERT_TRUE(mlir::succeeded(jeff->cleanup()));

  auto restoredQC = std::move(*qco).intoQC();
  ASSERT_TRUE(mlir::succeeded(restoredQC));
  ASSERT_TRUE(mlir::succeeded(restoredQC->cleanup()));
  auto compiled = runDefaultPipeline(CompilerInput{std::move(*restoredQC)},
                                     ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_TRUE(
      succeeded(std::get<QIRProgram>(std::move(*compiled)).intoLLVMIR()));
}

TEST_P(OpenQASMCompilerPipelineTest, TraversesTheExplicitStandardPipeline) {
  const auto& source = GetParam();
  mlir::FailureOr<QCProgram> restoredQC;
  std::vector<std::string> resultTypes;
  ASSERT_TRUE(throughOptimizedQCO(source, restoredQC, resultTypes, true));
  auto qir = std::move(*restoredQC).intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(mlir::succeeded(qir))
      << source.name.str() << ": QC to Adaptive QIR";
  expectQIRArtifacts(std::move(*qir), source.name, resultTypes,
                     OutputRecordingShape::AdaptiveArrays);
}

TEST_P(OpenQASMCompilerPipelineTest, TraversesTheDefaultAdaptivePipeline) {
  const auto& source = GetParam();
  auto input = QCProgram::fromOpenQASMString(source.source.str());
  ASSERT_TRUE(static_cast<bool>(input))
      << source.name.str() << ": OpenQASM to QC";
  const auto inputEntry = inspectEntry(input->str());
  ASSERT_TRUE(inputEntry) << source.name.str() << ": inspect QC entry";
  auto output = runDefaultPipeline(CompilerInput{std::move(*input)},
                                   ProgramFormat::QIRAdaptive);
  ASSERT_TRUE(static_cast<bool>(output))
      << source.name.str() << ": default Adaptive pipeline";
  auto* qir = std::get_if<QIRProgram>(&*output);
  ASSERT_NE(qir, nullptr) << source.name.str() << ": default output format";
  expectQIRArtifacts(std::move(*qir), source.name, inputEntry->resultTypes,
                     OutputRecordingShape::AdaptiveArrays);
}

TEST_P(OpenQASMJeffPipelineTest, TraversesTheExplicitJeffRoundTrip) {
  const auto& source = GetParam();
  mlir::FailureOr<QCProgram> restoredQC;
  std::vector<std::string> resultTypes;
  ASSERT_TRUE(roundTripThroughOptimizedJeff(source, restoredQC, resultTypes));
  auto qir = std::move(*restoredQC).intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(mlir::succeeded(qir))
      << source.name.str() << ": QC to Adaptive QIR";
  expectQIRArtifacts(std::move(*qir), source.name, resultTypes,
                     OutputRecordingShape::AdaptiveArrays);
}

TEST_P(OpenQASMBasePipelineTest, ReachesBaseAndAdaptiveQIR) {
  const auto& source = GetParam();
  mlir::FailureOr<QCProgram> restoredQC;
  std::vector<std::string> resultTypes;
  ASSERT_TRUE(throughOptimizedQCO(source, restoredQC, resultTypes, true));
  for (const auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    auto input = restoredQC->copy();
    auto qir = std::move(input).intoQIR(profile);
    ASSERT_TRUE(mlir::succeeded(qir)) << source.name.str() << ": QC to QIR";
    expectQIRArtifacts(std::move(*qir), source.name, resultTypes,
                       profile == QIRProfile::Base
                           ? OutputRecordingShape::BaseArrays
                           : OutputRecordingShape::AdaptiveArrays);
  }
}

INSTANTIATE_TEST_SUITE_P(OpenQASMPrograms, OpenQASMCompilerPipelineTest,
                         testing::ValuesIn(qasm::standardPipelinePrograms()),
                         openQASMProgramName);

INSTANTIATE_TEST_SUITE_P(OpenQASMPrograms, OpenQASMBasePipelineTest,
                         testing::ValuesIn(qasm::baseProfilePrograms()),
                         openQASMProgramName);

INSTANTIATE_TEST_SUITE_P(OpenQASMPrograms, OpenQASMJeffPipelineTest,
                         testing::ValuesIn(qasm::jeffCompatiblePrograms()),
                         openQASMProgramName);

TEST_F(CompilerPipelineTest, ConstantSubroutineConditionsSurviveDefaultExport) {
  for (const auto& [value, expected] :
       std::array{std::pair{"true", "1"}, std::pair{"false", "0"}}) {
    SCOPED_TRACE(value);
    auto input = QCProgram::fromOpenQASMString(
        std::string(R"qasm(OPENQASM 3.0;
          def enabled(bool value) -> bool { return value; }
          qubit q;
          output bit result;
          if (enabled()qasm") +
        value + ")) { U(pi, 0, 0) q; } result = measure q;");
    MQT_ASSERT_SUCCESS(input);
    auto exported = runDefaultPipeline(CompilerInput{std::move(*input)},
                                       ProgramFormat::OpenQASM3);
    MQT_ASSERT_SUCCESS(exported);
    auto reimported = QCProgram::fromOpenQASMString(
        std::get<OpenQASMProgram>(*exported).source());
    MQT_ASSERT_SUCCESS(reimported);
    auto program = std::move(*reimported).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    auto outcomes =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(outcomes));
    EXPECT_EQ(*outcomes, (std::map<std::string, size_t>{{expected, 1}}));
  }
}

TEST_F(CompilerPipelineTest, SingleCleanupFoldsPromotedSubroutineConditions) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func private @enabled(%value: i1) -> i1 { return %value : i1 }
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %false = arith.constant false
      %storage = memref.alloca() : memref<1xi1>
      memref.store %false, %storage[%zero] : memref<1xi1>
      %value = memref.load %storage[%zero] : memref<1xi1>
      %condition = func.call @enabled(%value) : (i1) -> i1
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.if %condition args(%arg0 = %q0) -> (!qco.qubit) {
        %q2 = qco.x %arg0 : !qco.qubit
        qco.yield %q2 : !qco.qubit
      } else args(%arg0 = %q0) {
        qco.yield %arg0 : !qco.qubit
      }
      %q2, %result = qco.measure %q1 : !qco.qubit
      qco.sink %q2 : !qco.qubit
      return %result : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(succeeded(program->cleanup()));
  const auto outcomes =
      qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
  ASSERT_TRUE(succeeded(outcomes));
  EXPECT_EQ(*outcomes, (std::map<std::string, size_t>{{"0", 1}}));
}

TEST_F(CompilerPipelineTest, CallerOwnedContextSupportsTextualInlining) {
  constexpr StringLiteral source = R"mlir(module {
    func.func private @flip(%q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %out = qco.x %q : !qco.qubit
      return %out : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %out = qco.call @flip(%q) : (!qco.qubit) -> !qco.qubit
      qco.sink %out : !qco.qubit
      return
    }
  })mlir";
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, QCODialect, func::FuncDialect,
                  LLVM::LLVMDialect>();
  auto ownedContext = std::make_shared<MLIRContext>(registry);
  ownedContext->loadAllAvailableDialects();
  auto moduleOp = parseSourceString<ModuleOp>(source, ownedContext.get());
  ASSERT_TRUE(moduleOp);
  auto program = QCOProgram::fromModule(ownedContext, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));
  ASSERT_TRUE(mlir::succeeded(program->runPassPipeline("inline")));
  size_t calls = 0;
  program->module().walk([&](qco::CallOp) { ++calls; });
  EXPECT_EQ(calls, 0U);
  EXPECT_TRUE(succeeded(verify(program->module())));
}

// Test: QIR output exposes reusable functions to QCO optimization.
TEST_F(CompilerPipelineTest, DefaultQIRPipelineInlinesBeforeQCOOptimization) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @hs(%q: !qc.qubit) attributes {mqt.unitary} {
      qc.h %q : !qc.qubit
      qc.s %q : !qc.qubit
      return
    }
    func.func @main() attributes {mqt.entry_point} {
      %two = arith.constant 2.0 : f64
      %q = qc.alloc : !qc.qubit
      qc.pow(%two) (%arg = %q) {
        qc.call @hs(%arg) : !qc.qubit
        qc.yield
      } : !qc.qubit
      qc.dealloc %q : !qc.qubit
      return
    }
  })mlir";

  auto input = QCProgram::fromMLIRString(source);
  MQT_ASSERT_SUCCESS(input);
  auto output = runDefaultPipeline(CompilerInput{std::move(*input)},
                                   ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(output);
  EXPECT_TRUE(std::holds_alternative<QIRProgram>(*output));
}

// Test: the payload specification selects the targeted output.
TEST_F(CompilerPipelineTest, DefaultPipelineDerivesTargetOutput) {
  auto input = QCProgram::fromOpenQASMString(qasm::multipleControlledX);
  MQT_ASSERT_SUCCESS(input);
  const auto target = makeSparseUCZTarget(true);
  const TargetEnvironment environment(target, makePayloadSpecification());

  auto result =
      runDefaultPipeline(CompilerInput{std::move(*input)}, environment);
  MQT_ASSERT_SUCCESS(result);
  ASSERT_TRUE(std::holds_alternative<QIRProgram>(*result));
  auto& qir = std::get<QIRProgram>(*result);
  EXPECT_EQ(qir.profile(), QIRProfile::Base);
  auto qirModule = qir.module();
  std::vector<int64_t> qirSiteIds;
  qirModule->walk([&](LLVM::IntToPtrOp intToPtr) {
    auto constant = intToPtr.getArg().getDefiningOp<LLVM::ConstantOp>();
    if (!constant) {
      return;
    }
    if (const auto value = dyn_cast<IntegerAttr>(constant.getValue())) {
      qirSiteIds.emplace_back(value.getInt());
    }
  });
  for (const auto siteId : target.siteIds()) {
    EXPECT_TRUE(llvm::is_contained(qirSiteIds, siteId));
  }
  EXPECT_TRUE(mlir::succeeded(std::move(qir).intoLLVMIR()));
}

// Test: default compilation returns the requested typed program format
TEST_F(CompilerPipelineTest, DefaultPipelineSelectsRequestedProgramFormats) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
h q;
)";
  const auto compile = [&qasm](const ProgramFormat output) {
    auto input = llvm::cantFail(QCProgram::fromOpenQASMString(qasm));
    return runDefaultPipeline(CompilerInput{std::move(input)}, output);
  };

  auto qcOutput = compile(ProgramFormat::QC);
  auto qcoOutput = compile(ProgramFormat::QCO);
  auto optimizedQCOOutput = compile(ProgramFormat::QCOOptimized);
  auto jeffOutput = compile(ProgramFormat::Jeff);
  MQT_ASSERT_SUCCESS(qcOutput);
  MQT_ASSERT_SUCCESS(qcoOutput);
  MQT_ASSERT_SUCCESS(optimizedQCOOutput);
  MQT_ASSERT_SUCCESS(jeffOutput);
  EXPECT_TRUE(std::holds_alternative<QCProgram>(*qcOutput));
  EXPECT_TRUE(std::holds_alternative<QCOProgram>(*qcoOutput));
  EXPECT_TRUE(std::holds_alternative<QCOProgram>(*optimizedQCOOutput));
  EXPECT_TRUE(std::holds_alternative<JeffProgram>(*jeffOutput));

  auto profiledInput = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(profiledInput);
  llvm::SmallString<128> profilePath;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-action-profile", "json",
                                                  profilePath));
  const llvm::FileRemover cleanup(profilePath);
  auto profiled =
      runDefaultPipeline(CompilerInput{std::move(*profiledInput)},
                         ProgramFormat::QCOOptimized, "mqt-qco-default",
                         {
                             .enableTiming = true,
                             .enableStatistics = true,
                             .traceFile = profilePath.str().str(),
                         });
  MQT_ASSERT_SUCCESS(profiled);
  ASSERT_TRUE(std::holds_alternative<QCOProgram>(*profiled));
  EXPECT_FALSE(std::get<QCOProgram>(*profiled).context()->hasActionHandler());
  auto profile = llvm::MemoryBuffer::getFile(profilePath);
  ASSERT_TRUE(profile);
  EXPECT_TRUE((*profile)->getBuffer().contains("QCToQCO"));

  auto customPipelineInput = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(customPipelineInput);
  EXPECT_TRUE(llvm::errorToBool(
      (runDefaultPipeline(CompilerInput{std::move(*customPipelineInput)},
                          ProgramFormat::QCO,
                          "builtin.module(merge-single-qubit-rotation-gates)"))
          .takeError()));

  auto base = compile(ProgramFormat::QIRBase);
  MQT_ASSERT_SUCCESS(base);
  ASSERT_TRUE(std::holds_alternative<QIRProgram>(*base));
  EXPECT_EQ(std::get<QIRProgram>(*base).profile(), QIRProfile::Base);
  EXPECT_TRUE(
      mlir::succeeded(std::get<QIRProgram>(std::move(*base)).intoLLVMIR()));

  auto adaptive = compile(ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(adaptive);
  ASSERT_TRUE(std::holds_alternative<QIRProgram>(*adaptive));
  EXPECT_EQ(std::get<QIRProgram>(*adaptive).profile(), QIRProfile::Adaptive);

  auto imported = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(imported);
  auto importedResult = runDefaultPipeline(CompilerInput{std::move(*imported)},
                                           ProgramFormat::QCImport);
  MQT_ASSERT_SUCCESS(importedResult);
  EXPECT_TRUE(std::holds_alternative<QCProgram>(*importedResult));

  auto qcoInput = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(qcoInput);
  auto qco = std::move(*qcoInput).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  EXPECT_TRUE(llvm::errorToBool(
      (runDefaultPipeline(CompilerInput{qco->copy()}, ProgramFormat::QCImport))
          .takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (runDefaultPipeline(CompilerInput{qco->copy()}, ProgramFormat::QCImport,
                          "merge-single-qubit-rotation-gates"))
          .takeError()));
  auto fromQCO =
      runDefaultPipeline(CompilerInput{std::move(*qco)}, ProgramFormat::QC);
  MQT_ASSERT_SUCCESS(fromQCO);
  EXPECT_TRUE(std::holds_alternative<QCProgram>(*fromQCO));

  auto jeffInput = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(jeffInput);
  auto jeffQCO = std::move(*jeffInput).intoQCO();
  ASSERT_TRUE(mlir::succeeded(jeffQCO));
  auto jeff = std::move(*jeffQCO).intoJeff();
  ASSERT_TRUE(mlir::succeeded(jeff));
  auto fromJeff =
      runDefaultPipeline(CompilerInput{std::move(*jeff)}, ProgramFormat::QC);
  MQT_ASSERT_SUCCESS(fromJeff);
  EXPECT_TRUE(std::holds_alternative<QCProgram>(*fromJeff));
}

TEST_F(CompilerPipelineTest, UnsupportedTargetOutputConsumesInput) {
  constexpr llvm::StringLiteral source = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
h q;
)";
  auto input = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(input);
  CompilerInput program{std::move(*input)};
  auto& sourceProgram = std::get<QCProgram>(program);
  const auto payload = llvm::cantFail(
      PayloadSpecification::create({.id = "unsupported", .version = "1.0.0"}));
  const TargetEnvironment environment(
      llvm::cantFail(CompilerTarget::create(
          1, CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::unrestricted())),
      payload);

  EXPECT_TRUE(llvm::errorToBool(
      (runDefaultPipeline(std::move(program), environment)).takeError()));
  EXPECT_FALSE(sourceProgram.isValid());
}

INSTANTIATE_TEST_SUITE_P(
    NativeQCPrograms, NativeQCProgramPipelineTest,
    testing::Values(
        CompilerPipelineTestCase{"StaticQubits",
                                 MQT_NAMED_BUILDER(mlir::qc::staticQubits),
                                 MQT_NAMED_BUILDER(mlir::qc::staticQubits),
                                 MQT_NAMED_BUILDER(mlir::qir::staticQubits)},
        CompilerPipelineTestCase{
            "StaticQubitsWithOps",
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithOps),
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithOps),
            MQT_NAMED_BUILDER(mlir::qir::staticQubitsWithOps)},
        CompilerPipelineTestCase{
            "StaticQubitsWithParametricOps",
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithParametricOps),
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithParametricOps),
            MQT_NAMED_BUILDER(mlir::qir::staticQubitsWithParametricOps)},
        CompilerPipelineTestCase{
            "StaticQubitsWithTwoTargetOps",
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithTwoTargetOps),
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithTwoTargetOps),
            MQT_NAMED_BUILDER(mlir::qir::staticQubitsWithTwoTargetOps)},
        CompilerPipelineTestCase{
            "StaticQubitsWithCtrl",
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithCtrl),
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithCtrl),
            MQT_NAMED_BUILDER(mlir::qir::staticQubitsWithCtrl)},
        CompilerPipelineTestCase{
            "StaticQubitsWithInv",
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithInv),
            MQT_NAMED_BUILDER(mlir::qc::staticQubitsWithInv),
            MQT_NAMED_BUILDER(mlir::qir::staticQubitsWithInv)},
        CompilerPipelineTestCase{
            "PartialMeasurementToRegister",
            MQT_NAMED_BUILDER(mlir::qc::partialMeasurementToRegister),
            MQT_NAMED_BUILDER(mlir::qc::partialMeasurementToRegister), nullptr,
            false},
        CompilerPipelineTestCase{
            "DynamicallyIndexedMeasurement",
            MQT_NAMED_BUILDER(mlir::qc::dynamicallyIndexedMeasurement),
            MQT_NAMED_BUILDER(mlir::qc::dynamicallyIndexedMeasurement), nullptr,
            false},
        CompilerPipelineTestCase{
            "MeasurementWithoutRegisters",
            MQT_NAMED_BUILDER(mlir::qc::measurementWithoutRegisters),
            MQT_NAMED_BUILDER(mlir::qc::measurementWithoutRegisters),
            MQT_NAMED_BUILDER(mlir::qir::measurementWithoutRegisters)},
        CompilerPipelineTestCase{
            "HWithoutRegister", MQT_NAMED_BUILDER(mlir::qc::hWithoutRegister),
            MQT_NAMED_BUILDER(mlir::qc::hWithoutRegister),
            MQT_NAMED_BUILDER(mlir::qir::hWithoutRegister)},
        CompilerPipelineTestCase{
            "ReusableUnitaryFunction",
            MQT_NAMED_BUILDER(mlir::qc::reusableUnitaryFunction),
            MQT_NAMED_BUILDER(mlir::qc::reusableUnitaryFunction), nullptr,
            false},
        CompilerPipelineTestCase{
            "ReusableResetFunction",
            MQT_NAMED_BUILDER(mlir::qc::reusableResetFunction),
            MQT_NAMED_BUILDER(mlir::qc::reusableResetFunction), nullptr, false},
        CompilerPipelineTestCase{
            "InverseIswap", MQT_NAMED_BUILDER(mlir::qc::inverseIswap),
            MQT_NAMED_BUILDER(mlir::qc::inverseIswap), nullptr, false},
        CompilerPipelineTestCase{
            "QubitReuse", MQT_NAMED_BUILDER(mlir::qc::hGateOnMultipleQubits),
            nullptr, MQT_NAMED_BUILDER(mlir::qir::hGatesAndResetsOnOneQubit),
            true, "reuse-qubits,mqt-qco-default"},
        CompilerPipelineTestCase{
            "QubitReuseWithLifting",
            MQT_NAMED_BUILDER(mlir::qc::singleControlledXOnIndividualQubits),
            nullptr, MQT_NAMED_BUILDER(mlir::qir::reusedCX), true,
            "mqt-qubit-reuse,mqt-qco-default"},
        CompilerPipelineTestCase{
            "QubitReuseWithoutLifting",
            MQT_NAMED_BUILDER(mlir::qc::singleControlledXOnIndividualQubits),
            nullptr,
            MQT_NAMED_BUILDER(mlir::qir::singleControlledXOnIndividualQubits),
            true, "reuse-qubits,mqt-qco-default"}));

} // namespace mqt::test::compiler::default_pipeline
