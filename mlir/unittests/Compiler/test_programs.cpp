/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/CompilationOptions.h"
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
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"
#include "mqt/Support/RandomSeed.h"

#include "CompilerPipelineTest.h"
#include "ExactUnitaryTest.h"
#include "Support/IRVerification.h"
#include "TestCaseUtils.h"
#include "qasm_programs.h"
#include "qc_programs.h"
#include "qco_programs.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mqt::test::compiler::programs {

using namespace mlir;
using namespace mlir::qc;
using namespace mlir::qco;

using QCProgramBuilderFn = NamedMLIRBuilder<QCProgramBuilder>;

namespace {

class ToggleFunctionResultPass
    : public PassWrapper<ToggleFunctionResultPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ToggleFunctionResultPass)

protected:
  void runOnOperation() override {
    auto function = *getOperation().getOps<func::FuncOp>().begin();
    Builder builder(&getContext());
    function.setType(function.getNumResults() == 0
                         ? builder.getFunctionType({}, {builder.getI1Type()})
                         : builder.getFunctionType({}, {}));
  }
};

} // namespace

TEST(CompilerContextTest, SharesWorkersBetweenIndependentContexts) {
  auto first = createCompilerContext();
  auto second = createCompilerContext();
  ASSERT_NE(first.get(), second.get());
  if (!first->isMultithreadingEnabled()) {
    GTEST_SKIP() << "LLVM multithreading is disabled";
  }
  ASSERT_TRUE(second->isMultithreadingEnabled());
  EXPECT_EQ(&first->getThreadPool(), &second->getThreadPool());
  first->disableMultithreading();
  EXPECT_TRUE(second->isMultithreadingEnabled());
  first->enableMultithreading();
  EXPECT_EQ(&first->getThreadPool(), &second->getThreadPool());
}

TEST(CompilerProgramOwnershipTest, ValidatesAndOwnsExistingQCModules) {
  DialectRegistry registry;
  registry.insert<cbit::CBitDialect, QCDialect, arith::ArithDialect,
                  func::FuncDialect, memref::MemRefDialect>();
  auto context = std::make_shared<MLIRContext>(registry);
  context->loadAllAvailableDialects();

  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.allocQubit();
  builder.h(qubit);
  auto moduleOp = builder.finalize();
  auto borrowed = *moduleOp;

  auto program = QCProgram::fromModule(context, std::move(moduleOp));

  ASSERT_TRUE(mlir::succeeded(program));
  EXPECT_EQ(program->module(), borrowed);
  EXPECT_TRUE(program->isValid());

  EXPECT_TRUE(
      mlir::failed(QCProgram::fromModule(context, OwningOpRef<ModuleOp>{})));

  QCProgramBuilder contextlessBuilder(context.get());
  contextlessBuilder.initialize();
  contextlessBuilder.h(contextlessBuilder.allocQubit());
  auto contextlessModule = contextlessBuilder.finalize();
  EXPECT_TRUE(
      mlir::failed(QCProgram::fromModule({}, std::move(contextlessModule))));

  QCProgramBuilder emptyBuilder(context.get());
  emptyBuilder.initialize();
  auto emptyModule = emptyBuilder.finalize();
  EXPECT_TRUE(
      mlir::succeeded(QCProgram::fromModule(context, std::move(emptyModule))));

  QCProgramBuilder mismatchedBuilder(context.get());
  mismatchedBuilder.initialize();
  mismatchedBuilder.h(mismatchedBuilder.allocQubit());
  auto mismatchedModule = mismatchedBuilder.finalize();
  auto otherContext = std::make_shared<MLIRContext>(registry);
  EXPECT_TRUE(mlir::failed(
      QCProgram::fromModule(otherContext, std::move(mismatchedModule))));
}

TEST(CompilerProgramOwnershipTest, AdoptsBuiltQCModules) {
  auto context = createCompilerContext();
  QCProgramBuilder builder(context.get());
  builder.initialize();
  builder.h(builder.allocQubit());
  auto moduleOp = builder.finalize();
  auto borrowed = *moduleOp;

  auto program = QCProgram::fromBuiltModule(context, std::move(moduleOp));

  EXPECT_EQ(program.module(), borrowed);
  EXPECT_TRUE(program.isValid());
}

TEST(CompilerProgramOwnershipTest, EnforcesQCOLinearityAtPublicBoundaries) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, QCODialect, func::FuncDialect,
                  scf::SCFDialect>();
  auto context = std::make_shared<MLIRContext>(registry);
  context->loadAllAvailableDialects();

  constexpr llvm::StringLiteral validSource = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %qubit = qco.alloc : !qco.qubit
      qco.sink %qubit : !qco.qubit
      return
    }
  })mlir";
  constexpr llvm::StringLiteral nonlinearSource = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %qubit = qco.alloc : !qco.qubit
      return
    }
  })mlir";
  constexpr llvm::StringLiteral aliasedStaticSource = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %q0 = qco.static 0 : !qco.qubit
      %q1 = qco.static 0 : !qco.qubit
      qco.sink %q0 : !qco.qubit
      qco.sink %q1 : !qco.qubit
      return
    }
  })mlir";
  constexpr llvm::StringLiteral helperStaticSource = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      return
    }
    func.func private @helper() {
      %q = qco.static 1 : !qco.qubit
      qco.sink %q : !qco.qubit
      return
    }
  })mlir";
  constexpr llvm::StringLiteral nestedStaticSource = R"mlir(module {
    func.func @main(%condition: i1) attributes {mqt.entry_point} {
      scf.if %condition {
        %q = qco.static 0 : !qco.qubit
        qco.sink %q : !qco.qubit
      }
      return
    }
  })mlir";
  constexpr llvm::StringLiteral permutedArgumentSource = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      return
    }
    func.func private @helper(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      return %b, %a : !qco.qubit, !qco.qubit
    }
  })mlir";
  constexpr llvm::StringLiteral helperArgumentSource = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.static 0 : !qco.qubit
      %result = func.call @helper(%q) : (!qco.qubit) -> !qco.qubit
      qco.sink %result : !qco.qubit
      return
    }
    func.func private @helper(%q: !qco.qubit) -> !qco.qubit {
      return %q : !qco.qubit
    }
  })mlir";

  auto moduleOp = parseSourceString<ModuleOp>(validSource, context.get());
  ASSERT_TRUE(moduleOp);
  auto program = QCOProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));

  EXPECT_TRUE(
      mlir::failed(QCOProgram::fromModule(context, OwningOpRef<ModuleOp>{})));

  auto contextlessModule =
      parseSourceString<ModuleOp>(validSource, context.get());
  ASSERT_TRUE(contextlessModule);
  EXPECT_TRUE(
      mlir::failed(QCOProgram::fromModule({}, std::move(contextlessModule))));

  auto mismatchedModule =
      parseSourceString<ModuleOp>(validSource, context.get());
  ASSERT_TRUE(mismatchedModule);
  auto otherContext = std::make_shared<MLIRContext>(registry);
  EXPECT_TRUE(mlir::failed(
      QCOProgram::fromModule(otherContext, std::move(mismatchedModule))));

  auto invalidModule = parseSourceString<ModuleOp>(validSource, context.get());
  ASSERT_TRUE(invalidModule);
  auto main = invalidModule->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  main.getBody().front().getTerminator()->erase();
  EXPECT_TRUE(
      mlir::failed(QCOProgram::fromModule(context, std::move(invalidModule))));

  for (const auto source : {
           nonlinearSource,
           aliasedStaticSource,
           helperStaticSource,
           nestedStaticSource,
           permutedArgumentSource,
       }) {
    auto rejectedModule = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(rejectedModule);
    EXPECT_TRUE(mlir::failed(
        QCOProgram::fromModule(context, std::move(rejectedModule))));
  }

  auto helperArgumentModule =
      parseSourceString<ModuleOp>(helperArgumentSource, context.get());
  ASSERT_TRUE(helperArgumentModule);
  EXPECT_TRUE(mlir::succeeded(
      QCOProgram::fromModule(context, std::move(helperArgumentModule))));

  auto transformInput = program->copy();
  auto pipelineInput = std::move(*program);
  const auto eraseSink = [](QCOProgram& input) {
    Operation* sink = nullptr;
    input.module().walk([&sink](SinkOp op) { sink = op.getOperation(); });
    ASSERT_NE(sink, nullptr);
    sink->erase();
  };
  eraseSink(transformInput);
  eraseSink(pipelineInput);

  EXPECT_TRUE(mlir::failed(transformInput.cleanup()));
  EXPECT_TRUE(llvm::errorToBool(
      (runDefaultPipeline(CompilerInput{std::move(pipelineInput)},
                          ProgramFormat::QCO))
          .takeError()));
}

// Raw QCO stops before the registered default optimization pipeline.
TEST_F(CompilerPipelineTest, RawAndOptimizedQCOAreDistinctCheckpoints) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
rz(1.0) q;
rx(1.0) q;
)";
  auto rawInput = QCProgram::fromOpenQASMString(qasm);
  auto optimizedInput = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(rawInput);
  MQT_ASSERT_SUCCESS(optimizedInput);

  auto raw = runDefaultPipeline(CompilerInput{std::move(*rawInput)},
                                ProgramFormat::QCO);
  auto optimized = runDefaultPipeline(CompilerInput{std::move(*optimizedInput)},
                                      ProgramFormat::QCOOptimized);
  MQT_ASSERT_SUCCESS(raw);
  MQT_ASSERT_SUCCESS(optimized);
  EXPECT_NE(std::get<QCOProgram>(*raw).str(),
            std::get<QCOProgram>(*optimized).str());
}

TEST_F(CompilerPipelineTest, CustomTextualQCOOptimizationPipeline) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
x q;
h q;
)";
  auto input = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(input);
  auto result =
      runDefaultPipeline(CompilerInput{std::move(*input)},
                         ProgramFormat::QCOOptimized, "hadamard-lifting");
  MQT_ASSERT_SUCCESS(result);
  EXPECT_FALSE(std::get<QCOProgram>(*result).str().empty());
}

TEST_F(CompilerPipelineTest, MoveAssignmentKeepsModuleContextAlive) {
  auto first = QCProgram::fromOpenQASMString("OPENQASM 3.0; qubit q; h q;");
  auto second = QCProgram::fromOpenQASMString("OPENQASM 3.0; qubit q; x q;");
  MQT_ASSERT_SUCCESS(first);
  MQT_ASSERT_SUCCESS(second);
  ASSERT_NE(first->module().getContext(), second->module().getContext());
  auto expected = second->module();

  *first = std::move(*second);

  EXPECT_FALSE(second->isValid());
  ASSERT_TRUE(first->isValid());
  EXPECT_EQ(first->module(), expected);
  EXPECT_TRUE(succeeded(verify(first->module())));

  // A self move must retain the module and its context.
  auto& alias = *first;
  *first = std::move(alias);
  ASSERT_TRUE(first->isValid());
  EXPECT_EQ(first->module(), expected);
  EXPECT_TRUE(succeeded(verify(first->module())));
}

// Test: typed programs transfer ownership between compiler dialects
TEST_F(CompilerPipelineTest, TypedProgramsComposeWithoutImplicitCopies) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
h q;
)";

  auto qc = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  EXPECT_FALSE(qc->isValid());

  EXPECT_TRUE(mlir::succeeded(qco->cleanup()));
  EXPECT_TRUE(mlir::succeeded(qco->mergeSingleQubitRotationGates()));
  auto roundTrip = std::move(*qco).intoQC();
  ASSERT_TRUE(mlir::succeeded(roundTrip));
  EXPECT_FALSE(qco->isValid());
  EXPECT_TRUE(mlir::succeeded(roundTrip->cleanup()));
  EXPECT_TRUE(mlir::verify(roundTrip->module()).succeeded());
}

TEST_F(CompilerPipelineTest, ReusesOpenQASMHardwareQubits) {
  constexpr llvm::StringLiteral qasm = R"(OPENQASM 3.1;
h $0;
x $0;
)";

  auto qcProgram = QCProgram::fromOpenQASMString(qasm.str());
  MQT_ASSERT_SUCCESS(qcProgram);

  size_t qcStaticOps = 0;
  qcProgram->module().walk([&](Operation* op) {
    qcStaticOps += op->getName().getStringRef() == "qc.static";
  });
  EXPECT_EQ(qcStaticOps, 1U);

  auto qcoProgram = std::move(*qcProgram).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qcoProgram));

  size_t qcoStaticOps = 0;
  qcoProgram->module().walk([&](qco::StaticOp) { ++qcoStaticOps; });
  EXPECT_EQ(qcoStaticOps, 1U);
}

// Test: typed programs import MLIR and OpenQASM from their public APIs
TEST_F(CompilerPipelineTest, TypedProgramImportsAndCopies) {
  const std::string mlir = R"(module {
  func.func @main() attributes {mqt.entry_point} {
    %0 = qc.alloc : !qc.qubit
    qc.dealloc %0 : !qc.qubit
    return
  }
})";
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
h q;
)";
  const auto temporaryDirectory = std::filesystem::path(testing::TempDir());
  const auto mlirPath = temporaryDirectory / "typed_program_input.mlir";
  const auto qasmPath = temporaryDirectory / "typed_program_input.qasm";
  llvm::cantFail(
      llvm::writeToOutput(mlirPath.string(), [&](llvm::raw_ostream& os) {
        os << mlir;
        return llvm::Error::success();
      }));
  llvm::cantFail(
      llvm::writeToOutput(qasmPath.string(), [&](llvm::raw_ostream& os) {
        os << qasm;
        return llvm::Error::success();
      }));

  auto qcFromMLIR = QCProgram::fromMLIRString(mlir);
  auto qcFromMLIRFile = QCProgram::fromMLIRFile(mlirPath);
  auto qcFromQASM = QCProgram::fromOpenQASMString(qasm);
  auto qcFromQASMFile = QCProgram::fromOpenQASMFile(qasmPath);

  MQT_ASSERT_SUCCESS(qcFromMLIR);
  MQT_ASSERT_SUCCESS(qcFromMLIRFile);
  MQT_ASSERT_SUCCESS(qcFromQASM);
  MQT_ASSERT_SUCCESS(qcFromQASMFile);
  EXPECT_EQ(qcFromMLIR->str(), qcFromMLIRFile->str());
  EXPECT_EQ(qcFromQASM->str(), qcFromQASMFile->str());
  EXPECT_EQ(qcFromMLIR->str(), qcFromMLIR->copy().str());
  EXPECT_TRUE(llvm::errorToBool(
      (QCProgram::fromMLIRString("not valid MLIR")).takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (QCProgram::fromMLIRFile(temporaryDirectory / "missing.mlir"))
          .takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (QCProgram::fromOpenQASMString("not valid OpenQASM")).takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (QCProgram::fromOpenQASMFile(temporaryDirectory / "missing.qasm"))
          .takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (QCOProgram::fromMLIRString("not valid MLIR")).takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (QCOProgram::fromMLIRFile(temporaryDirectory / "missing.qco.mlir"))
          .takeError()));
  auto qcoFromQC = std::move(*qcFromMLIR).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qcoFromQC));
  EXPECT_TRUE(llvm::errorToBool(
      (QCProgram::fromMLIRString(qcoFromQC->str())).takeError()));
  EXPECT_TRUE(
      llvm::errorToBool((QCOProgram::fromMLIRString(mlir)).takeError()));
}

TEST(CompilerInputTest, RejectsMissingSourceBuffer) {
  llvm::SourceMgr source;
  auto context = createCompilerContext();
  for (auto format : {
           InputFormat::MLIR,
           InputFormat::OpenQASM,
           InputFormat::Jeff,
           InputFormat::Quake,
       }) {
    EXPECT_TRUE(failed(parseCompilerInput(source, context, format)));
  }
}

TEST_F(CompilerPipelineTest, EmptyCompiledProgramsRoundTrip) {
  for (const std::string parameters : {"", "%angle: f64"}) {
    SCOPED_TRACE(parameters);
    auto qc =
        QCProgram::fromMLIRString("module { func.func @main(" + parameters +
                                  R"mlir() attributes {mqt.entry_point} {
      %phase = arith.constant 0.0 : f64
      qc.gphase(%phase)
      return
    }
  })mlir");
    MQT_ASSERT_SUCCESS(qc);
    auto qco = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(qco));
    ASSERT_TRUE(mlir::succeeded(qco->compileForTarget(TargetEnvironment(
        makeCZTarget({{"sx", 0}, {"rz", 1}}), makePayloadSpecification()))));
    ASSERT_TRUE(succeeded(verify(qco->module())));
    qco->module().walk([](Operation* operation) {
      const auto dialect = operation->getName().getDialectNamespace();
      EXPECT_NE(dialect, "qc");
      EXPECT_NE(dialect, "qco");
    });

    SmallString<128> filename;
    ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("empty-compiled-program",
                                                    "mlir", filename));
    const llvm::FileRemover cleanup(filename);
    const auto path = std::filesystem::path(filename.str().str());
    llvm::cantFail(
        llvm::writeToOutput(path.string(), [&](llvm::raw_ostream& os) {
          os << qco->str();
          return llvm::Error::success();
        }));
    auto qcoFromString = QCOProgram::fromMLIRString(qco->str());
    auto qcoFromFile = QCOProgram::fromMLIRFile(path);
    MQT_ASSERT_SUCCESS(qcoFromString);
    MQT_ASSERT_SUCCESS(qcoFromFile);
    EXPECT_EQ(qcoFromString->str(), qco->str());
    EXPECT_EQ(qcoFromFile->str(), qco->str());

    auto restoredQC = std::move(*qcoFromString).intoQC();
    ASSERT_TRUE(mlir::succeeded(restoredQC));
    EXPECT_EQ(restoredQC->numGates(), 0U);
    llvm::cantFail(
        llvm::writeToOutput(path.string(), [&](llvm::raw_ostream& os) {
          os << restoredQC->str();
          return llvm::Error::success();
        }));
    auto qcFromString = QCProgram::fromMLIRString(restoredQC->str());
    auto qcFromFile = QCProgram::fromMLIRFile(path);
    MQT_ASSERT_SUCCESS(qcFromString);
    MQT_ASSERT_SUCCESS(qcFromFile);
    EXPECT_EQ(qcFromString->str(), restoredQC->str());
    EXPECT_EQ(qcFromFile->str(), restoredQC->str());
  }
}

TEST_F(CompilerPipelineTest, ProgramImportsRejectMixedQuantumDialects) {
  const std::string source = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %reference = qc.alloc : !qc.qubit
      qc.dealloc %reference : !qc.qubit
      %value = qco.alloc : !qco.qubit
      qco.sink %value : !qco.qubit
      return
    }
  })mlir";
  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  auto qcError = QCProgram::fromMLIRString(source).takeError();
  auto qcoError = QCOProgram::fromMLIRString(source).takeError();
  // Errors retain independent details after their compiler contexts are gone.
  EXPECT_TRUE(
      StringRef(llvm::toString(std::move(qcError)))
          .contains("QC programs must not contain QCO or QTensor operations"));
  EXPECT_TRUE(StringRef(llvm::toString(std::move(qcoError)))
                  .contains("QCO programs must not contain QC operations"));
}

TEST_F(CompilerPipelineTest, ProgramImportsRecognizeQTensorOnlyModules) {
  const std::string source = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c1 = arith.constant 1 : index
      %register = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
      qtensor.dealloc %register : tensor<1x!qco.qubit>
      return
    }
  })mlir";
  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  EXPECT_TRUE(static_cast<bool>(QCOProgram::fromMLIRString(source)));
  EXPECT_TRUE(
      llvm::errorToBool((QCProgram::fromMLIRString(source)).takeError()));
}

TEST_F(CompilerPipelineTest, ProgramImportsRequireExplicitEntryPoint) {
  constexpr auto source = "module { func.func @helper() { return } }";
  auto library = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(library);
  EXPECT_TRUE(succeeded(verify(*library)));

  auto qc = QCProgram::fromMLIRString(source);
  ASSERT_FALSE(qc);
  EXPECT_TRUE(StringRef(llvm::toString(qc.takeError()))
                  .contains("expected an 'mqt.entry_point' function"));
  auto qco = QCOProgram::fromMLIRString(source);
  ASSERT_FALSE(qco);
  EXPECT_TRUE(StringRef(llvm::toString(qco.takeError()))
                  .contains("expected an 'mqt.entry_point' function"));
}

TEST_F(CompilerPipelineTest, ProgramImportsLoadEntryPointVerifier) {
  for (const bool isQC : {true, false}) {
    SCOPED_TRACE(isQC ? "QC" : "QCO");
    auto compilerContext = std::make_shared<MLIRContext>();
    compilerContext
        ->loadDialect<func::FuncDialect, qc::QCDialect, qco::QCODialect>();
    ASSERT_EQ(compilerContext->getLoadedDialect<mlir::mqt::MQTDialect>(),
              nullptr);
    const auto source =
        std::string("module { func.func private @helper() {\n") +
        (isQC ? "%q = qc.alloc : !qc.qubit\n"
              : "%q = qco.alloc : !qco.qubit\n") +
        "return } func.func @main() attributes {mqt.entry_point} { return } }";
    auto moduleOp = parseSourceString<ModuleOp>(source, compilerContext.get());
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_EQ(compilerContext->getLoadedDialect<mlir::mqt::MQTDialect>(),
              nullptr);

    bool diagnosed = false;
    ScopedDiagnosticHandler handler(
        compilerContext.get(), [&](Diagnostic& diag) {
          diagnosed |=
              diag.str().find("must be released in the block that allocates") !=
              std::string::npos;
          return success();
        });
    if (isQC) {
      EXPECT_TRUE(mlir::failed(
          QCProgram::fromModule(compilerContext, std::move(moduleOp))));
    } else {
      EXPECT_TRUE(mlir::failed(
          QCOProgram::fromModule(compilerContext, std::move(moduleOp))));
    }
    EXPECT_TRUE(diagnosed);
  }
}

TEST_F(CompilerPipelineTest, RejectsUseAfterQuantumReleaseAtImport) {
  for (StringRef declaration : {
           "func.func @main() attributes {mqt.entry_point}",
           "func.func @main() attributes {mqt.entry_point} { return }\n"
           "func.func private @helper()",
       }) {
    auto program = QCProgram::fromMLIRString((declaration + R"mlir({
      %q = qc.alloc : !qc.qubit
      qc.dealloc %q : !qc.qubit
      qc.h %q : !qc.qubit
      return
    })mlir")
                                                 .str());
    ASSERT_FALSE(program);
    EXPECT_TRUE(StringRef(llvm::toString(program.takeError()))
                    .contains("quantum reference used after deallocation"));
  }
}

TEST_F(CompilerPipelineTest, DetectsUseAfterReleaseThroughReferenceBuffers) {
  for (StringRef source : {
           R"mlir(module {
             func.func private @borrow(%r: memref<1x!qc.qubit>) { return }
             func.func @main() attributes {mqt.entry_point} {
               %c0 = arith.constant 0 : index
               %q = qc.alloc : !qc.qubit
               %r = memref.alloca() : memref<1x!qc.qubit>
               memref.store %q, %r[%c0] : memref<1x!qc.qubit>
               func.call @borrow(%r) : (memref<1x!qc.qubit>) -> ()
               qc.dealloc %q : !qc.qubit
               func.call @borrow(%r) : (memref<1x!qc.qubit>) -> ()
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main() attributes {mqt.entry_point} {
               %c0 = arith.constant 0 : index
               %r = memref.alloc() : memref<1x!qc.qubit>
               %q = memref.load %r[%c0] : memref<1x!qc.qubit>
               %buffer = memref.alloca() : memref<1x!qc.qubit>
               memref.store %q, %buffer[%c0] : memref<1x!qc.qubit>
               memref.dealloc %r : memref<1x!qc.qubit>
               %copy = memref.load %buffer[%c0] : memref<1x!qc.qubit>
               qc.h %copy : !qc.qubit
               return
             }
           })mlir",
       }) {
    SCOPED_TRACE(source.str());
    auto program = QCProgram::fromMLIRString(source.str());
    ASSERT_FALSE(program);
    EXPECT_TRUE(StringRef(llvm::toString(program.takeError()))
                    .contains("quantum reference used after deallocation"));
  }
}

TEST_F(CompilerPipelineTest, ChecksBranchCarriedReferencesOnReachablePaths) {
  // The merged reference can still be used when the released qubit reaches
  // the merge only on the other branch. A backedge can invalidate that use.
  const std::string source = R"mlir(
    func.func @main(%cond: i1) attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %r = qc.alloc : !qc.qubit
      cf.cond_br %cond, ^merge(%q : !qc.qubit), ^release
    ^release:
      qc.dealloc %q : !qc.qubit
      cf.br ^merge(%r : !qc.qubit)
    ^merge(%live: !qc.qubit):
      qc.h %live : !qc.qubit
  )mlir";
  auto valid = QCProgram::fromMLIRString(source + "return }");
  MQT_ASSERT_SUCCESS(valid);
  auto invalid = QCProgram::fromMLIRString(source + "cf.br ^release }");
  ASSERT_FALSE(invalid);
  EXPECT_TRUE(StringRef(llvm::toString(invalid.takeError()))
                  .contains("quantum reference used after deallocation"));
}

TEST_F(CompilerPipelineTest, RejectsReleasingRegisterElements) {
  auto program = QCProgram::fromMLIRString(R"mlir(
    func.func @main() attributes {mqt.entry_point} {
      %i = arith.constant 0 : index
      %reg = memref.alloc() : memref<1x!qc.qubit>
      %q = memref.load %reg[%i] : memref<1x!qc.qubit>
      qc.dealloc %q : !qc.qubit
      memref.dealloc %reg : memref<1x!qc.qubit>
      return
    }
  )mlir");
  ASSERT_FALSE(program);
  EXPECT_TRUE(StringRef(llvm::toString(program.takeError()))
                  .contains("cannot deallocate a register element"));
}

TEST_F(CompilerPipelineTest, ChecksLifetimeAcrossStructuredControlFlow) {
  for (StringRef source : {
           R"mlir(module {
             func.func @main(%condition: i1) attributes {mqt.entry_point} {
               %q = qc.alloc : !qc.qubit
               %chosen = scf.if %condition -> (!qc.qubit) {
                 scf.yield %q : !qc.qubit
               } else {
                 scf.yield %q : !qc.qubit
               }
               qc.dealloc %q : !qc.qubit
               qc.h %chosen : !qc.qubit
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%condition: i1) attributes {mqt.entry_point} {
               %q = qc.alloc : !qc.qubit
               %r = qc.alloc : !qc.qubit
               %chosen = arith.select %condition, %q, %r : !qc.qubit
               qc.dealloc %q : !qc.qubit
               qc.h %chosen : !qc.qubit
               return
             }
           })mlir",
       }) {
    SCOPED_TRACE(source.str());
    auto program = QCProgram::fromMLIRString(source.str());
    ASSERT_FALSE(program);
    EXPECT_TRUE(StringRef(llvm::toString(program.takeError()))
                    .contains("quantum reference used after deallocation"));
  }

  auto invalidLoop = QCProgram::fromMLIRString(R"mlir(module {
    func.func @main(%upper: index) attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %q = qc.alloc : !qc.qubit
      %r = qc.alloc : !qc.qubit
      %out = scf.for %i = %c0 to %upper step %c1 iter_args(%qubit = %q) -> (!qc.qubit) {
        qc.dealloc %qubit : !qc.qubit
        scf.yield %r : !qc.qubit
      }
      return
    }
  })mlir");
  ASSERT_FALSE(invalidLoop);
  EXPECT_TRUE(StringRef(llvm::toString(invalidLoop.takeError()))
                  .contains("cannot determine ownership"));

  for (StringRef source : {
           R"mlir(module {
             func.func @main(%condition: i1) attributes {mqt.entry_point} {
               %q = qc.alloc : !qc.qubit
               %r = qc.alloc : !qc.qubit
               %chosen = scf.if %condition -> (!qc.qubit) {
                 qc.dealloc %q : !qc.qubit
                 scf.yield %r : !qc.qubit
               } else {
                 scf.yield %q : !qc.qubit
               }
               qc.h %chosen : !qc.qubit
               return
             }
           })mlir",
           R"mlir(module {
             func.func @main(%upper: index) attributes {mqt.entry_point} {
               %c0 = arith.constant 0 : index
               %c1 = arith.constant 1 : index
               %q = qc.alloc : !qc.qubit
               %out = scf.for %i = %c0 to %upper step %c1 iter_args(%qubit = %q) -> (!qc.qubit) {
                 qc.h %qubit : !qc.qubit
                 scf.yield %qubit : !qc.qubit
               }
               qc.dealloc %out : !qc.qubit
               return
             }
           })mlir",
       }) {
    SCOPED_TRACE(source.str());
    auto program = QCProgram::fromMLIRString(source.str());
    MQT_ASSERT_SUCCESS(program);
  }
}

TEST_F(CompilerPipelineTest, ChecksLifetimeThroughForwardedReferenceBuffers) {
  const std::string forwarding = R"mlir(module {
    func.func @main(%cond: i1) attributes {mqt.entry_point} {
      %index = arith.constant 0 : index
      %q = qc.alloc : !qc.qubit
      %buffer = memref.alloca() : memref<1x!qc.qubit>
      memref.store %q, %buffer[%index] : memref<1x!qc.qubit>
      %forwarded = scf.if %cond -> (memref<1x!qc.qubit>) {
        scf.yield %buffer : memref<1x!qc.qubit>
      } else {
        scf.yield %buffer : memref<1x!qc.qubit>
      }
  )mlir";
  auto invalid = QCProgram::fromMLIRString(forwarding + R"mlir(
      qc.dealloc %q : !qc.qubit
      %loaded = memref.load %forwarded[%index] : memref<1x!qc.qubit>
      qc.h %loaded : !qc.qubit
      return
    }
  })mlir");
  ASSERT_FALSE(invalid);
  EXPECT_TRUE(StringRef(llvm::toString(invalid.takeError()))
                  .contains("quantum reference used after deallocation"));

  auto valid = QCProgram::fromMLIRString(forwarding + R"mlir(
      %loaded = memref.load %forwarded[%index] : memref<1x!qc.qubit>
      qc.h %loaded : !qc.qubit
      qc.dealloc %loaded : !qc.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(valid);

  auto borrowedRelease = QCProgram::fromMLIRString(R"mlir(module {
    func.func private @borrow(%q: !qc.qubit, %condition: i1) {
      %index = arith.constant 0 : index
      %buffer = memref.alloca() : memref<1x!qc.qubit>
      %forwarded = scf.if %condition -> (memref<1x!qc.qubit>) {
        scf.yield %buffer : memref<1x!qc.qubit>
      } else {
        scf.yield %buffer : memref<1x!qc.qubit>
      }
      memref.store %q, %forwarded[%index] : memref<1x!qc.qubit>
      %loaded = memref.load %buffer[%index] : memref<1x!qc.qubit>
      qc.dealloc %loaded : !qc.qubit
      return
    }
    func.func @main() attributes {mqt.entry_point} { return }
  })mlir");
  ASSERT_FALSE(borrowedRelease);
  EXPECT_TRUE(StringRef(llvm::toString(borrowedRelease.takeError()))
                  .contains("cannot deallocate a borrowed quantum argument"));
}

// Test: QCO imports require each linear value to have one use.
TEST_F(CompilerPipelineTest, QCOProgramImportsEnforceLinearity) {
  const std::string valid = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %reg = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
      %rest, %qubit = qtensor.extract %reg[%c0]
          : tensor<1x!qco.qubit>
      qco.sink %qubit : !qco.qubit
      qtensor.dealloc %rest : tensor<1x!qco.qubit>
      return
    }
  })mlir";
  const std::string unusedResult = R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %qubit = qco.alloc : !qco.qubit
      return
    }
  })mlir";
  const std::string reusedBlockArgument = R"mlir(module {
    func.func @main(%reg: tensor<1x!qco.qubit>) attributes {mqt.entry_point} {
      qtensor.dealloc %reg : tensor<1x!qco.qubit>
      qtensor.dealloc %reg : tensor<1x!qco.qubit>
      %qubit = qco.alloc : !qco.qubit
      qco.sink %qubit : !qco.qubit
      return
    }
  })mlir";
  const std::string unusedVectorArgument = R"mlir(module {
    func.func @main(%qubits: vector<2x!qco.qubit>) attributes {mqt.entry_point} {
      %qubit = qco.alloc : !qco.qubit
      qco.sink %qubit : !qco.qubit
      return
    }
  })mlir";

  EXPECT_TRUE(static_cast<bool>(QCOProgram::fromMLIRString(valid)));
  EXPECT_TRUE(llvm::errorToBool(
      (QCOProgram::fromMLIRString(unusedResult)).takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      (QCOProgram::fromMLIRString(unusedVectorArgument)).takeError()));

  const auto path = std::filesystem::path(testing::TempDir()) /
                    "nonlinear_block_argument.qco.mlir";
  llvm::cantFail(llvm::writeToOutput(path.string(), [&](llvm::raw_ostream& os) {
    os << reusedBlockArgument;
    return llvm::Error::success();
  }));
  EXPECT_TRUE(llvm::errorToBool(QCOProgram::fromMLIRFile(path).takeError()));
}

TEST_F(CompilerPipelineTest, OpenQASMWriteReportsDeviceFailure) {
  if (!std::filesystem::exists("/dev/full")) {
    GTEST_SKIP() << "requires /dev/full";
  }
  EXPECT_TRUE(
      llvm::errorToBool(OpenQASMProgram("OPENQASM 3.0;").write("/dev/full")));
}

TEST_F(CompilerPipelineTest, BitcodeWriteReportsDeviceFailure) {
  if (!std::filesystem::exists("/dev/full")) {
    GTEST_SKIP() << "requires /dev/full";
  }
  auto input = QCProgram::fromOpenQASMString("OPENQASM 3.0; qubit q; h q;");
  MQT_ASSERT_SUCCESS(input);
  auto program = std::move(*input).intoQIR(QIRProfile::Base);
  ASSERT_TRUE(mlir::succeeded(program));
  EXPECT_TRUE(mlir::failed(std::move(*program).writeBitcode("/dev/full")));
  EXPECT_FALSE(program->isValid());
}

TEST_F(CompilerPipelineTest, InvalidPipelineIncludesParserDiagnostic) {
  auto program = QCProgram::fromOpenQASMString("OPENQASM 3.0; qubit q;");
  MQT_ASSERT_SUCCESS(program);
  std::string message;
  ScopedDiagnosticHandler handler(program->module().getContext(),
                                  [&](Diagnostic& diagnostic) {
                                    message += diagnostic.str();
                                    return success();
                                  });
  EXPECT_TRUE(failed(runPassPipeline(program->module(), "not-a-pass")));
  EXPECT_NE(message.find("does not refer to a registered pass"),
            std::string::npos)
      << message;
}

// Test: QCO and QIR typed programs retain their respective semantics
TEST_F(CompilerPipelineTest, QCOAndQIRProgramsImportCopyAndOptimize) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
h q;
)";
  const auto qcoPath = std::filesystem::path(testing::TempDir()) /
                       "typed_program_input.qco.mlir";

  auto qc = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  const auto qcoIR = qco->str();
  llvm::cantFail(
      llvm::writeToOutput(qcoPath.string(), [&](llvm::raw_ostream& os) {
        os << qcoIR;
        return llvm::Error::success();
      }));
  auto qcoFromString = QCOProgram::fromMLIRString(qcoIR);
  auto qcoFromFile = QCOProgram::fromMLIRFile(qcoPath);
  MQT_ASSERT_SUCCESS(qcoFromString);
  MQT_ASSERT_SUCCESS(qcoFromFile);
  EXPECT_EQ(qcoFromString->str(), qcoFromFile->str());
  EXPECT_EQ(qcoFromString->str(), qcoFromString->copy().str());
  EXPECT_TRUE(mlir::succeeded(qcoFromString->liftHadamards()));
  EXPECT_TRUE(mlir::succeeded(
      qcoFromString->runPassPipeline("merge-single-qubit-rotation-gates")));
  EXPECT_TRUE(
      mlir::succeeded(qcoFromString->runPassPipeline("canonicalize,cse")));
  EXPECT_TRUE(mlir::failed(qcoFromString->runPassPipeline("not-a-pass")));
  EXPECT_FALSE(qcoFromString->str().empty());

  auto baseInput = QCProgram::fromOpenQASMString(qasm);
  auto adaptiveInput = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(baseInput);
  MQT_ASSERT_SUCCESS(adaptiveInput);
  auto base = std::move(*baseInput).intoQIR(QIRProfile::Base);
  auto adaptive = std::move(*adaptiveInput).intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(succeeded(base));
  ASSERT_TRUE(succeeded(adaptive));
  auto baseCopy = base->copy();
  auto adaptiveCopy = adaptive->copy();
  EXPECT_EQ(baseCopy.profile(), QIRProfile::Base);
  EXPECT_EQ(adaptiveCopy.profile(), QIRProfile::Adaptive);
  auto llvmIR = std::move(*base).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR));
  EXPECT_FALSE(base->isValid());
  EXPECT_TRUE(baseCopy.isValid());
  EXPECT_FALSE(llvmIR->empty());
  auto bitcode = std::move(*adaptive).intoBitcode();
  ASSERT_TRUE(mlir::succeeded(bitcode));
  EXPECT_FALSE(adaptive->isValid());
  ASSERT_GE(bitcode->size(), 4U);
  EXPECT_EQ((*bitcode)[0], std::byte{'B'});
  EXPECT_EQ((*bitcode)[1], std::byte{'C'});
  const auto bitcodePath =
      std::filesystem::path(testing::TempDir()) / "typed_program_output.bc";
  EXPECT_TRUE(mlir::succeeded(std::move(baseCopy).writeBitcode(bitcodePath)));
  EXPECT_TRUE(mlir::failed(
      std::move(adaptiveCopy)
          .writeBitcode(bitcodePath.parent_path() / "missing" / "output.bc")));
}

// Test: QCO program APIs configure and execute their associated passes.
TEST_F(CompilerPipelineTest, QCOProgramOptimizationAPIs) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
x q[0];
cx q[0], q[2];
)";
  auto qc = QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(qc);
  auto qcoResult = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qcoResult));
  auto qco = std::move(*qcoResult);
  const auto beforeFusion = qco.str();

  EXPECT_TRUE(mlir::succeeded(qco.fuseSingleQubitUnitaryRuns("zyz")));
  EXPECT_NE(qco.str(), beforeFusion);
  EXPECT_TRUE(mlir::succeeded(qco.runPassPipeline(
      "mqt-qco-default", {.enableTiming = true, .enableStatistics = true})));

  auto loopModule = ::mqt::test::buildMLIRProgram(
      context.get(), MQT_NAMED_BUILDER(qco::simpleForLoop));
  ASSERT_TRUE(loopModule);
  std::string loopIR;
  llvm::raw_string_ostream stream(loopIR);
  loopModule->print(stream);
  auto loopProgram = QCOProgram::fromMLIRString(loopIR);
  MQT_ASSERT_SUCCESS(loopProgram);
  EXPECT_NE(loopProgram->str().find("scf.for"), std::string::npos);
  EXPECT_TRUE(mlir::succeeded(loopProgram->unrollQuantumLoops()));
  EXPECT_EQ(loopProgram->str().find("scf.for"), std::string::npos);
}

TEST_F(CompilerPipelineTest, FailedRunKeepsReproducerAndTraceAndRestoresSeed) {
  auto source = QCProgram::fromOpenQASMString(qasm::multipleControlledX);
  MQT_ASSERT_SUCCESS(source);
  auto moduleOp = source->module();
  const auto previousSeed =
      Builder(moduleOp.getContext()).getI64IntegerAttr(12);
  moduleOp->setAttr(COMPILATION_SEED_ATTR, previousSeed);
  llvm::SmallString<128> path;
  ASSERT_FALSE(
      llvm::sys::fs::createTemporaryFile("mqt-seed-reproducer", "mlir", path));
  const llvm::FileRemover cleanup(path);
  PassManager pm(moduleOp.getContext());
  registerMQTCompilerPasses();
  pm.enableCrashReproducerGeneration(path);
  pm.addPass(qco::createVerifyTargetConformance());
  llvm::SmallString<128> tracePath;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-action-profile", "json",
                                                  tracePath));
  const llvm::FileRemover traceCleanup(tracePath);
  EXPECT_TRUE(failed(runWithCompilationOptions(
      pm, moduleOp, {.seed = 9876, .traceFile = tracePath.str().str()})));
  EXPECT_EQ(moduleOp->getAttr(COMPILATION_SEED_ATTR), previousSeed);
  EXPECT_FALSE(moduleOp.getContext()->hasActionHandler());
  auto reproducer = llvm::MemoryBuffer::getFile(path);
  ASSERT_TRUE(reproducer);
  EXPECT_TRUE(
      (*reproducer)->getBuffer().contains("mqt.compilation_seed = 9876"));
  auto trace = llvm::MemoryBuffer::getFile(tracePath);
  ASSERT_TRUE(trace);
  EXPECT_TRUE((*trace)->getBuffer().contains("VerifyTargetConformance"));
  EXPECT_TRUE((*trace)->getBuffer().ends_with("]"));
}

TEST_F(CompilerPipelineTest, QCOVerificationPassChecksLinearity) {
  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });
  for (const bool linear : {false, true}) {
    SCOPED_TRACE(linear);
    const std::string sink = linear ? "qco.sink %q : !qco.qubit" : "";
    auto moduleOp = parseSourceString<ModuleOp>(
        "module { func.func @main() attributes {mqt.entry_point} {\n"
        "  %q = qco.alloc : !qco.qubit\n" +
            sink + "\n  return\n} }",
        context.get());
    ASSERT_TRUE(moduleOp);
    PassManager pm(context.get());
    pm.addPass(qco::createVerifyQCOProgram());
    EXPECT_EQ(succeeded(pm.run(*moduleOp)), linear);
  }
}

TEST_F(CompilerPipelineTest, PipelineVerificationFollowsAssertionMode) {
  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });
  for (const bool repair : {false, true}) {
    SCOPED_TRACE(repair);
    auto moduleOp = parseSourceString<ModuleOp>(
        "module { func.func @main() { return } }", context.get());
    ASSERT_TRUE(moduleOp);
    const auto result = runWithPassManager(
        *moduleOp,
        [&](OpPassManager& pm) {
          // One pass invalidates the return type; a second restores it.
          pm.addPass(std::make_unique<ToggleFunctionResultPass>());
          if (repair) {
            pm.addPass(std::make_unique<ToggleFunctionResultPass>());
          }
        },
        "invalid pipeline IR");
#ifdef NDEBUG
    EXPECT_EQ(succeeded(result), repair);
#else
    EXPECT_TRUE(failed(result));
#endif
  }
}

// Test: QCO programs expose the raw and composite qubit-reuse flows.
TEST_F(CompilerPipelineTest, QCOProgramQubitReuseAPIs) {
  const auto countAllocations = [](const QCOProgram& program) {
    const auto ir = program.str();
    return StringRef(ir).count("qco.alloc");
  };
  const auto buildQCO = [this](const QCProgramBuilderFn& builder) {
    auto moduleOp = ::mqt::test::buildMLIRProgram(context.get(), builder);
    auto qc = QCProgram::fromModule(context, std::move(moduleOp));
    if (mlir::failed(qc)) {
      return mlir::FailureOr<QCOProgram>{};
    }
    return std::move(*qc).intoQCO();
  };

  auto rawQCO = buildQCO(MQT_NAMED_BUILDER(mlir::qc::hGateOnMultipleQubits));
  ASSERT_TRUE(succeeded(rawQCO));
  ASSERT_EQ(countAllocations(*rawQCO), 2U);
  ASSERT_TRUE(mlir::succeeded(rawQCO->reuseQubits()));
  EXPECT_EQ(countAllocations(*rawQCO), 1U);
  EXPECT_NE(rawQCO->str().find("qco.reset"), std::string::npos);

  auto compositeQCO = buildQCO(
      MQT_NAMED_BUILDER(mlir::qc::singleControlledXOnIndividualQubits));
  ASSERT_TRUE(succeeded(compositeQCO));
  ASSERT_EQ(countAllocations(*compositeQCO), 2U);
  ASSERT_TRUE(mlir::succeeded(compositeQCO->runQubitReusePipeline()));
  EXPECT_EQ(countAllocations(*compositeQCO), 1U);
  EXPECT_NE(compositeQCO->str().find("qco.reset"), std::string::npos);
}

TEST_F(CompilerPipelineTest, TracingPreservesExistingHandler) {
  std::atomic<size_t> actions = 0;
  auto input = QCProgram::fromOpenQASMString(qasm::multipleControlledX);
  MQT_ASSERT_SUCCESS(input);
  auto inputContext = input->context();
  inputContext->registerActionHandler(
      [&](llvm::function_ref<void()> transform, const tracing::Action&) {
        ++actions;
        transform();
      });
  llvm::SmallString<128> path;
  ASSERT_FALSE(
      llvm::sys::fs::createTemporaryFile("mqt-action-profile", "json", path));
  const llvm::FileRemover cleanup(path);
  {
    std::error_code error;
    llvm::raw_fd_ostream stream(path, error);
    ASSERT_FALSE(error);
    stream << "existing trace";
  }
  CompilationOptions options;
  options.traceFile = path.str().str();

  auto rejected =
      runDefaultPipeline(CompilerInput{std::move(*input)}, ProgramFormat::QC,
                         "mqt-qco-default", options);
  EXPECT_NE(
      llvm::toString(rejected.takeError()).find("existing action handler"),
      std::string::npos);
  EXPECT_EQ(actions.load(), 0U);
  auto profile = llvm::MemoryBuffer::getFile(path);
  ASSERT_TRUE(profile);
  EXPECT_EQ((*profile)->getBuffer(), "existing trace");
  EXPECT_TRUE(inputContext->hasActionHandler());
}

TEST_F(CompilerPipelineTest, TracingReportsWriteFailure) {
  if (!std::filesystem::exists("/dev/full")) {
    GTEST_SKIP() << "/dev/full is unavailable";
  }
  auto input = QCProgram::fromOpenQASMString(qasm::multipleControlledX);
  MQT_ASSERT_SUCCESS(input);
  auto context = input->context();
  CompilationOptions options;
  options.traceFile = "/dev/full";
  auto result = runDefaultPipeline(CompilerInput{std::move(*input)},
                                   ProgramFormat::QCOOptimized,
                                   "mqt-qco-default", options);
  EXPECT_NE(
      llvm::toString(result.takeError()).find("failed to write trace file"),
      std::string::npos);
  EXPECT_FALSE(context->hasActionHandler());
}

TEST(CommuteRotationsThroughCX, MergesBothWiresBeforeOrAfterBinding) {
  auto qc = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3; include "stdgates.inc";
    input float a;
    input float b;
    rz(a) $0;
    rx(b) $1;
    cx $0, $1;
    rz(0.25) $0;
    rx(a + b) $1;
  )");
  MQT_ASSERT_SUCCESS(qc);
  auto original = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(original));
  auto reference = original->copy();
  const auto bind = [](QCOProgram& program) {
    return program.bindParameters(
        {{"a", 2 * std::numbers::pi - 0.25}, {"b", 0.37}});
  };
  ASSERT_TRUE(succeeded(bind(reference)));
  for (const auto* pipeline :
       {"commute-rotations-through-cx", "mqt-qco-default"}) {
    SCOPED_TRACE(pipeline);
    for (const bool bindFirst : {true, false}) {
      SCOPED_TRACE(bindFirst);
      auto program = original->copy();
      if (bindFirst) {
        ASSERT_TRUE(succeeded(bind(program)));
      }
      ASSERT_TRUE(succeeded(program.runPassPipeline(pipeline)));
      EXPECT_LE(program.numSingleQubitGates(), 2U);
      EXPECT_EQ(program.numTwoQubitGates(), 1U);
      if (!bindFirst) {
        ASSERT_TRUE(succeeded(bind(program)));
      }
      expectFullUnitaryEqual(reference.module(), program.module(), 2);
    }
  }
}

TEST(CommuteRotationsThroughCX, CancelsOppositeAnglesAcrossSuccessiveCXs) {
  auto qc = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3; include "stdgates.inc";
    input float a;
    input float b;
    rz(a) $0;
    rx(0.5) $1;
    cx $0, $1;
    rz(b) $0;
    rx(-0.5) $1;
    cx $0, $1;
    rz(-a) $0;
    cx $0, $1;
    rz(-b) $0;
  )");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(
      succeeded(program->runPassPipeline("commute-rotations-through-cx")));
  EXPECT_EQ(program->numSingleQubitGates(), 0U);
  EXPECT_EQ(program->numTwoQubitGates(), 3U);
}

TEST(CommuteRotationsThroughCX, RespectsWiresBarriersAndControlBodies) {
  auto qc = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3; include "stdgates.inc";
    rx(0.2) $0;
    rz(0.3) $1;
    cx $0, $1;
    rx(0.4) $0;
    rz(0.5) $1;
    rz(0.2) $0;
    ccx $0, $1, $2;
    rz(0.4) $0;
    rx(0.3) $1;
    cz $0, $1;
    rx(0.5) $1;
    cx $0, $1;
    barrier $1;
    rx(0.6) $1;
    rz(0.7) $0;
    cx $0, $1;
    cz $0, $1;
    rz(0.8) $0;
  )");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(succeeded(program->runPassPipeline("combine-controlled-gates")));
  const auto counts = program->gateCounts();
  ASSERT_TRUE(
      succeeded(program->runPassPipeline("commute-rotations-through-cx")));
  EXPECT_EQ(program->gateCounts(), counts);
}

TEST_F(CompilerPipelineTest, DecompositionEntryPointsPreserveFullUnitary) {
  auto moduleOp =
      QCOProgramBuilder::build(context.get(), [](QCOProgramBuilder& builder) {
        builder.mcx(
            {
                builder.staticQubit(0),
                builder.staticQubit(1),
                builder.staticQubit(2),
            },
            builder.staticQubit(3));
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(moduleOp);
  auto reference = QCOProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(succeeded(reference));
  EXPECT_TRUE(failed(reference->decomposeMultiControlled(2)));

  for (const bool textual : {false, true}) {
    SCOPED_TRACE(textual);
    auto program = reference->copy();
    ASSERT_TRUE(succeeded(textual
                              ? program.runPassPipeline(
                                    "decompose-multi-controlled{min-qubits=3}")
                              : program.decomposeMultiControlled(3)));
    program.module().walk([](qco::CtrlOp controlled) {
      EXPECT_LT(controlled.getNumControls(), 2U);
    });
    expectFullUnitaryEqual(reference->module(), program.module(), 4);
  }
}

TEST(ProgramSerialization, PreservesRegisterWidth) {
  auto program = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; x q[2];");
  MQT_ASSERT_SUCCESS(program);
  auto source = std::move(*program).intoOpenQASM3();
  ASSERT_TRUE(succeeded(source));
  EXPECT_NE(source->source().find("qubit[3] q;"), std::string::npos);
  EXPECT_NE(source->source().find("x q[2];"), std::string::npos);
}

TEST(ProgramSerialization, PreservesQuantumOperationsAndStaticSites) {
  auto program = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; x $2; x $2;");
  MQT_ASSERT_SUCCESS(program);
  auto source = program->copy().intoOpenQASM3();
  ASSERT_TRUE(succeeded(source));
  EXPECT_EQ(StringRef(source->source()).count("x $2;"), 2U);
  for (const auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    auto qir = program->copy().intoQIR(profile);
    ASSERT_TRUE(succeeded(qir));
    auto text = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(succeeded(text));
    EXPECT_EQ(StringRef(*text).count("call void @__quantum__qis__x__body"), 2U);
    EXPECT_NE(text->find("i64 2 to ptr"), std::string::npos);
  }
}

TEST(ProgramSerialization, BaseRequiresAlreadyLoweredControlFlow) {
  auto program =
      QCProgram::fromOpenQASMString("OPENQASM 3; include \"stdgates.inc\"; "
                                    "for int i in [0:1] { x $2; }");
  MQT_ASSERT_SUCCESS(program);
  auto compiled = runDefaultPipeline(CompilerInput{program->copy()},
                                     ProgramFormat::QIRBase);
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_TRUE(failed(program->copy().intoQIR(QIRProfile::Base)));
  EXPECT_TRUE(succeeded(program->copy().intoQIR(QIRProfile::Adaptive)));
}

} // namespace mqt::test::compiler::programs
