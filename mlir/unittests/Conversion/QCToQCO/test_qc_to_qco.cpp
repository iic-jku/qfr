/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/ConversionUtils.h"
#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Passes.h"

#include "Support/IRVerification.h"
#include "TestCaseUtils.h"
#include "qc_programs.h"
#include "qco_programs.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

using namespace mlir;

namespace {

enum class Direction : uint8_t { Forward, Reverse, Both };

struct ConversionCase {
  ::mqt::test::NamedMLIRBuilder<qc::QCProgramBuilder> qcBuilder;
  ::mqt::test::NamedMLIRBuilder<qco::QCOProgramBuilder> qcoBuilder;
  bool expectsCompleteTensorState = false;
  Direction direction = Direction::Forward;
};

using QCToQCOTest = ::mqt::test::TestWithMLIRContext<
    ConversionCase, mlir::mqt::MQTDialect, qc::QCDialect, qco::QCODialect,
    qtensor::QTensorDialect, arith::ArithDialect, func::FuncDialect,
    memref::MemRefDialect, scf::SCFDialect>;

} // namespace

static LogicalResult runQCToQCOConversion(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(createQCToQCO());
  return pm.run(moduleOp);
}

static LogicalResult runQCOToQCConversion(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(createQCOToQC());
  return pm.run(moduleOp);
}

namespace {

class QCToQCORegressionTest : public testing::Test {
protected:
  MLIRContext context;

  QCToQCORegressionTest() {
    DialectRegistry registry;
    registry
        .insert<mlir::mqt::MQTDialect, qc::QCDialect, qco::QCODialect,
                qtensor::QTensorDialect, arith::ArithDialect, func::FuncDialect,
                memref::MemRefDialect, scf::SCFDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  void expectNoQCOperations(ModuleOp moduleOp) {
    bool retainsQCOperations = false;
    moduleOp.walk([&](Operation* operation) {
      retainsQCOperations |=
          operation->getDialect() == context.getLoadedDialect<qc::QCDialect>();
    });
    EXPECT_FALSE(retainsQCOperations);
  }

public:
  /// Returns the number of register qubits taken out of a tensor and checks
  /// that each returns exactly once, after a chain of quantum operations in
  /// the same block.
  static std::size_t expectRegisterSlotsReturnToTensor(ModuleOp moduleOp) {
    std::size_t extracts = 0;
    std::size_t inserts = 0;
    llvm::DenseSet<Operation*> returnedExtracts;
    moduleOp.walk([&](qtensor::ExtractOp extract) {
      ++extracts;
      ASSERT_TRUE(extract.getResult().hasOneUse());
      auto* user = *extract.getResult().getUsers().begin();
      EXPECT_EQ(user->getDialect(),
                moduleOp.getContext()->getOrLoadDialect<qco::QCODialect>());
    });
    moduleOp.walk([&](qtensor::InsertOp insert) {
      ++inserts;
      Value value = insert.getScalar();
      auto extract = value.getDefiningOp<qtensor::ExtractOp>();
      while (!extract) {
        auto* producer = value.getDefiningOp();
        ASSERT_NE(producer, nullptr);
        ASSERT_EQ(producer->getBlock(), insert->getBlock());
        if (auto unitary = dyn_cast<qco::UnitaryOpInterface>(producer)) {
          value = unitary.getInputForOutput(value);
        } else if (auto measure = dyn_cast<qco::MeasureOp>(producer)) {
          value = measure.getQubitIn();
        } else if (auto reset = dyn_cast<qco::ResetOp>(producer)) {
          value = reset.getQubitIn();
        } else {
          FAIL() << "unexpected producer of a register qubit";
        }
        extract = value.getDefiningOp<qtensor::ExtractOp>();
      }
      EXPECT_TRUE(
          isEqualConstantIntOrValue(extract.getIndex(), insert.getIndex()));
      EXPECT_EQ(extract->getBlock(), insert->getBlock());
      EXPECT_TRUE(extract->isBeforeInBlock(insert));
      EXPECT_TRUE(returnedExtracts.insert(extract).second);
    });
    EXPECT_GT(extracts, 0U);
    EXPECT_EQ(extracts, inserts);
    EXPECT_EQ(returnedExtracts.size(), extracts);

    moduleOp.walk([&](memref::LoadOp load) {
      EXPECT_FALSE(isa<qc::QubitType>(load.getMemRefType().getElementType()));
    });
    return extracts;
  }

  static void expectStructuredStateUsesCompleteTensors(ModuleOp moduleOp) {
    bool sawStructuredQuantumState = false;
    moduleOp.walk([&](Operation* operation) {
      if (!isa<qco::IfOp, qco::IndexSwitchOp, scf::ForOp, scf::WhileOp>(
              operation)) {
        return;
      }
      const auto isQubitTensor = [](Type type) {
        const auto tensor = dyn_cast<RankedTensorType>(type);
        return tensor && isa<qco::QubitType>(tensor.getElementType());
      };
      const bool hasTensorOperand =
          llvm::any_of(operation->getOperandTypes(), isQubitTensor);
      const bool hasTensorResult =
          llvm::any_of(operation->getResultTypes(), isQubitTensor);
      EXPECT_TRUE(hasTensorOperand);
      EXPECT_TRUE(hasTensorResult);
      const auto tensorOperands =
          llvm::filter_to_vector(operation->getOperandTypes(), isQubitTensor);
      const auto tensorResults =
          llvm::filter_to_vector(operation->getResultTypes(), isQubitTensor);
      EXPECT_EQ(tensorOperands, tensorResults);
      for (Region& region : operation->getRegions()) {
        if (region.empty()) {
          continue;
        }
        const auto tensorArguments = llvm::filter_to_vector(
            region.front().getArgumentTypes(), isQubitTensor);
        EXPECT_EQ(tensorArguments, tensorResults);
      }
      sawStructuredQuantumState = true;
    });
    EXPECT_TRUE(sawStructuredQuantumState);
  }
};

class RejectingRegionMovePattern final
    : public OpConversionPattern<func::FuncOp> {
public:
  RejectingRegionMovePattern(TypeConverter& typeConverter, MLIRContext* context,
                             bool& sourcePreserved)
      : OpConversionPattern(typeConverter, context),
        sourcePreserved(sourcePreserved) {}

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    if (!op->hasAttr("test.reject_region_move")) {
      return failure();
    }
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto destination = moduleOp.lookupSymbol<func::FuncOp>("destination");
    if (!destination) {
      return failure();
    }

    const auto result = moveRegion(op.getBody(), destination.getBody(),
                                   rewriter, getTypeConverter());
    if (failed(result)) {
      sourcePreserved = !op.getBody().empty() && destination.getBody().empty();
    }
    return result;
  }

private:
  bool& sourcePreserved;
};

} // namespace

TEST_F(QCToQCORegressionTest, RejectedRegionMovePreservesSource) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func private @destination()
  func.func @source(%arg: index) attributes {test.reject_region_move} {
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  TypeConverter typeConverter;
  typeConverter.addConversion([](Type type) -> std::optional<Type> {
    if (isa<IndexType>(type)) {
      return std::nullopt;
    }
    return type;
  });
  ConversionTarget target(context);
  target.markUnknownOpDynamicallyLegal([](Operation*) { return true; });
  target.addDynamicallyLegalOp<func::FuncOp>(
      [](func::FuncOp op) { return !op->hasAttr("test.reject_region_move"); });

  bool sourcePreserved = false;
  RewritePatternSet patterns(&context);
  patterns.add<RejectingRegionMovePattern>(typeConverter, &context,
                                           sourcePreserved);
  ScopedDiagnosticHandler handler(
      &context, [](Diagnostic& /*diagnostic*/) { return success(); });
  EXPECT_TRUE(
      failed(applyPartialConversion(*moduleOp, target, std::move(patterns))));
  EXPECT_TRUE(sourcePreserved);

  auto sourceFunc = moduleOp->lookupSymbol<func::FuncOp>("source");
  auto destination = moduleOp->lookupSymbol<func::FuncOp>("destination");
  ASSERT_TRUE(sourceFunc);
  ASSERT_TRUE(destination);
  EXPECT_FALSE(sourceFunc.getBody().empty());
  EXPECT_TRUE(destination.getBody().empty());
}

TEST_F(QCToQCORegressionTest, RejectsYieldOutsideModifier) {
  auto moduleOp = parseSourceString<ModuleOp>(
      "module { func.func @main(%x: i64) { qc.yield } }", &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  ScopedDiagnosticHandler handler(
      &context, [](Diagnostic& /*diagnostic*/) { return success(); });
  EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
}

TEST_F(QCToQCORegressionTest, PreservesForResultsWithQuantumState) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> i1 attributes {mqt.entry_point} {
    %qc = qc.alloc : !qc.qubit
    %lower = arith.constant 127 : i8
    %upper = arith.constant -128 : i8
    %step = arith.constant 1 : i8
    %false = arith.constant false
    %loop = scf.for unsigned %i = %lower to %upper step %step
        iter_args(%flag = %false) -> (i1) : i8 {
      qc.x %qc : !qc.qubit
      %bit = qc.measure %qc : !qc.qubit -> i1
      %out = arith.xori %flag, %bit : i1
      scf.yield %out : i1
    }
    qc.dealloc %qc : !qc.qubit
    return %loop : i1
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool sawLoop = false;
  moduleOp->walk([&](scf::ForOp loop) {
    sawLoop = true;
    EXPECT_EQ(loop.getNumResults(), 2);
    EXPECT_TRUE(loop.getResult(0).getType().isInteger(1));
    EXPECT_TRUE(isa<qco::QubitType>(loop.getResult(1).getType()));
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    EXPECT_EQ(yield.getNumOperands(), loop.getNumResults());
    EXPECT_TRUE(llvm::equal(yield.getOperandTypes(), loop.getResultTypes()));
  });
  EXPECT_TRUE(sawLoop);
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*moduleOp), 1, 17);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("1"), 1U);

  expectNoQCOperations(*moduleOp);
}

TEST_F(QCToQCORegressionTest, CoalescesStaticQubitsAcrossRegions) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%condition: i1) attributes {mqt.entry_point} {
    scf.if %condition {
      %then0 = qc.static 0 : !qc.qubit
      %then1 = qc.static 1 : !qc.qubit
      %then2 = qc.static 2 : !qc.qubit
      qc.x %then0 : !qc.qubit
      qc.x %then1 : !qc.qubit
      qc.x %then2 : !qc.qubit
    } else {
      %else0 = qc.static 0 : !qc.qubit
      %else1 = qc.static 1 : !qc.qubit
      qc.h %else0 : !qc.qubit
      qc.h %else1 : !qc.qubit
    }
    %after0 = qc.static 0 : !qc.qubit
    %after1 = qc.static 1 : !qc.qubit
    qc.z %after0 : !qc.qubit
    qc.z %after1 : !qc.qubit
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));

  auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  size_t staticOps = 0;
  moduleOp->walk([&](qco::StaticOp op) {
    ++staticOps;
    EXPECT_EQ(op->getBlock(), &main.getBody().front());
  });
  EXPECT_EQ(staticOps, 3U);
  expectNoQCOperations(*moduleOp);
}

TEST_F(QCToQCORegressionTest, PreservesWhileConditionArgumentsAndOrdering) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> i1 attributes {mqt.entry_point} {
    %qc = qc.alloc : !qc.qubit
    %true = arith.constant true
    %zero = arith.constant 0 : i64
    %result:2 = scf.while (%flag = %true, %count = %zero)
        : (i1, i64) -> (i64, i1) {
      qc.h %qc : !qc.qubit
      %false = arith.constant false
      scf.condition(%false) %count, %flag : i64, i1
    } do {
    ^bb0(%count: i64, %flag: i1):
      qc.x %qc : !qc.qubit
      scf.yield %flag, %count : i1, i64
    }
    qc.dealloc %qc : !qc.qubit
    return %result#1 : i1
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  bool sawWhile = false;
  moduleOp->walk([&](scf::WhileOp loop) {
    sawWhile = true;
    ASSERT_EQ(loop.getNumResults(), 3);
    EXPECT_TRUE(loop.getResult(0).getType().isInteger(64));
    EXPECT_TRUE(loop.getResult(1).getType().isInteger(1));
    EXPECT_TRUE(isa<qco::QubitType>(loop.getResult(2).getType()));
    auto condition =
        cast<scf::ConditionOp>(loop.getBeforeBody()->getTerminator());
    EXPECT_TRUE(
        llvm::equal(condition.getArgs().getTypes(), loop.getResultTypes()));
    auto yield = cast<scf::YieldOp>(loop.getAfterBody()->getTerminator());
    EXPECT_TRUE(
        llvm::equal(yield.getOperandTypes(), loop.getInits().getTypes()));
  });
  EXPECT_TRUE(sawWhile);
  expectNoQCOperations(*moduleOp);
  ASSERT_TRUE(succeeded(runQCOCleanupPipeline(*moduleOp)));
  auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  auto returnOp = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  APInt result;
  ASSERT_TRUE(matchPattern(returnOp.getOperand(0), m_ConstantInt(&result)));
  EXPECT_TRUE(result.isOne());
}

TEST_F(QCToQCORegressionTest, IgnoresClassicalRegisterLoadsInWhileState) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> memref<1xi1>
      attributes {mqt.entry_point} {
    %qc = qc.alloc : !qc.qubit
    %c = memref.alloc() : memref<1xi1>
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    memref.store %true, %c[%c0] : memref<1xi1>
    %result = scf.while (%running = %true) : (i1) -> i1 {
      %condition = memref.load %c[%c0] : memref<1xi1>
      scf.condition(%condition) %running : i1
    } do {
    ^bb0(%running: i1):
      qc.x %qc : !qc.qubit
      %false = arith.constant false
      memref.store %false, %c[%c0] : memref<1xi1>
      scf.yield %false : i1
    }
    qc.dealloc %qc : !qc.qubit
    return %c : memref<1xi1>
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  expectNoQCOperations(*moduleOp);

  bool retainsClassicalRegister = false;
  moduleOp->walk([&](memref::LoadOp op) {
    retainsClassicalRegister |=
        op.getMemRefType().getElementType().isInteger(1);
  });
  EXPECT_TRUE(retainsClassicalRegister);
}

TEST_F(QCToQCORegressionTest, ConvertsTypeChangingWhileWithQuantumState) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> i64 attributes {mqt.entry_point} {
    %qc = qc.alloc : !qc.qubit
    %initial = arith.constant 1.0 : f32
    %result = scf.while (%input = %initial) : (f32) -> i64 {
      qc.h %qc : !qc.qubit
      %condition = arith.constant true
      %next = arith.constant 7 : i64
      scf.condition(%condition) %next : i64
    } do {
    ^bb0(%input: i64):
      qc.x %qc : !qc.qubit
      %next = arith.sitofp %input : i64 to f32
      scf.yield %next : f32
    }
    qc.dealloc %qc : !qc.qubit
    return %result : i64
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  scf::WhileOp loop;
  moduleOp->walk([&](scf::WhileOp candidate) { loop = candidate; });
  ASSERT_TRUE(loop);
  ASSERT_EQ(loop.getInits().size(), 2);
  EXPECT_TRUE(loop.getInits().front().getType().isF32());
  EXPECT_TRUE(isa<qco::QubitType>(loop.getInits().back().getType()));
  ASSERT_EQ(loop.getNumResults(), 2);
  EXPECT_TRUE(loop.getResult(0).getType().isInteger(64));
  EXPECT_TRUE(isa<qco::QubitType>(loop.getResult(1).getType()));

  auto condition =
      cast<scf::ConditionOp>(loop.getBeforeBody()->getTerminator());
  EXPECT_TRUE(
      llvm::equal(condition.getArgs().getTypes(), loop.getResultTypes()));
  auto yield = cast<scf::YieldOp>(loop.getAfterBody()->getTerminator());
  EXPECT_TRUE(llvm::equal(yield.getOperandTypes(), loop.getInits().getTypes()));
  expectNoQCOperations(*moduleOp);
}

TEST_F(QCToQCORegressionTest, LeavesUnrelatedSCFTerminatorsUntouched) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> i1 attributes {mqt.entry_point} {
    %qc = qc.alloc : !qc.qubit
    qc.h %qc : !qc.qubit
    %result = scf.execute_region -> i1 {
      %true = arith.constant true
      scf.yield %true : i1
    }
    qc.dealloc %qc : !qc.qubit
    return %result : i1
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool sawExecuteRegion = false;
  moduleOp->walk([&](scf::ExecuteRegionOp) { sawExecuteRegion = true; });
  EXPECT_TRUE(sawExecuteRegion);
  expectNoQCOperations(*moduleOp);
}

template <typename BranchOp>
static void expectClassicalBranchRoundTrip(ModuleOp moduleOp,
                                           Value classicalResult) {
  auto getReturnValue = [&] {
    auto main = moduleOp.lookupSymbol<func::FuncOp>("main");
    return cast<func::ReturnOp>(main.front().getTerminator()).getOperand(0);
  };
  auto expectNoScratch = [&] {
    moduleOp.walk([](Operation* op) {
      EXPECT_FALSE(
          (isa<memref::AllocaOp, memref::LoadOp, memref::StoreOp>(op)));
    });
  };

  EXPECT_EQ(getReturnValue(), classicalResult);
  expectNoScratch();
  ASSERT_TRUE(succeeded(runQCOToQCConversion(moduleOp)));
  ASSERT_TRUE(succeeded(verify(moduleOp)));
  Value returned = getReturnValue();
  auto branch = returned.getDefiningOp<BranchOp>();
  ASSERT_TRUE(branch);
  EXPECT_EQ(branch.getNumResults(), 1U);
  expectNoScratch();
}

TEST_F(QCToQCORegressionTest, PreservesIfClassicalResultsWithoutScratch) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%condition: i1) -> i64
      attributes {mqt.entry_point} {
    %qc = qc.alloc : !qc.qubit
    %result = scf.if %condition -> i64 {
      qc.h %qc : !qc.qubit
      %then = arith.constant 1 : i64
      scf.yield %then : i64
    } else {
      qc.x %qc : !qc.qubit
      %else = arith.constant 2 : i64
      scf.yield %else : i64
    }
    qc.dealloc %qc : !qc.qubit
    return %result : i64
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  qco::IfOp ifOp;
  moduleOp->walk([&](qco::IfOp candidate) { ifOp = candidate; });
  ASSERT_TRUE(ifOp);
  ASSERT_EQ(ifOp.getClassicalResults().size(), 1);
  EXPECT_TRUE(ifOp.getClassicalResults().front().getType().isInteger(64));
  ASSERT_EQ(ifOp.getLinearResults().size(), 1);
  EXPECT_TRUE(isa<qco::QubitType>(ifOp.getLinearResults().front().getType()));
  for (qco::YieldOp yield : {ifOp.thenYield(), ifOp.elseYield()}) {
    ASSERT_EQ(yield.getNumOperands(), 2);
    EXPECT_TRUE(yield.getOperand(0).getType().isInteger(64));
    EXPECT_TRUE(isa<qco::QubitType>(yield.getOperand(1).getType()));
  }

  expectNoQCOperations(*moduleOp);
  expectClassicalBranchRoundTrip<scf::IfOp>(*moduleOp,
                                            ifOp.getClassicalResults().front());
}

TEST_F(QCToQCORegressionTest,
       PreservesIndexSwitchClassicalResultsWithoutScratch) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%index: index) -> i64
      attributes {mqt.entry_point} {
    %qc = qc.alloc : !qc.qubit
    %result = scf.index_switch %index -> i64
    case 0 {
      qc.h %qc : !qc.qubit
      %case = arith.constant 1 : i64
      scf.yield %case : i64
    }
    default {
      qc.x %qc : !qc.qubit
      %default = arith.constant 2 : i64
      scf.yield %default : i64
    }
    qc.dealloc %qc : !qc.qubit
    return %result : i64
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  qco::IndexSwitchOp switchOp;
  moduleOp->walk([&](qco::IndexSwitchOp candidate) { switchOp = candidate; });
  ASSERT_TRUE(switchOp);
  ASSERT_EQ(switchOp.getClassicalResults().size(), 1);
  EXPECT_TRUE(switchOp.getClassicalResults().front().getType().isInteger(64));
  ASSERT_EQ(switchOp.getLinearResults().size(), 1);
  EXPECT_TRUE(
      isa<qco::QubitType>(switchOp.getLinearResults().front().getType()));
  for (Region* region : switchOp.getRegions()) {
    auto yield = cast<qco::YieldOp>(region->front().getTerminator());
    ASSERT_EQ(yield.getNumOperands(), 2);
    EXPECT_TRUE(yield.getOperand(0).getType().isInteger(64));
    EXPECT_TRUE(isa<qco::QubitType>(yield.getOperand(1).getType()));
  }

  expectNoQCOperations(*moduleOp);
  expectClassicalBranchRoundTrip<scf::IndexSwitchOp>(
      *moduleOp, switchOp.getClassicalResults().front());
}

TEST_F(QCToQCORegressionTest, BoundsNestedIndexSwitchCaptureWidth) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%enabled: i1, %selector: index) {
    %reg = memref.alloc() : memref<3x!qc.qubit>
    scf.if %enabled {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %q0 = memref.load %reg[%c0] : memref<3x!qc.qubit>
      %q1 = memref.load %reg[%c1] : memref<3x!qc.qubit>
      %q2 = memref.load %reg[%c2] : memref<3x!qc.qubit>
      scf.index_switch %selector
      case 0 {
        qc.x %q0 : !qc.qubit
        qc.z %q0 : !qc.qubit
        scf.yield
      }
      case 1 { qc.h %q1 : !qc.qubit  scf.yield }
      case 2 { qc.y %q2 : !qc.qubit  scf.yield }
      default { scf.yield }
    }
    memref.dealloc %reg : memref<3x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));

  qco::IndexSwitchOp switchOp;
  moduleOp->walk([&](qco::IndexSwitchOp candidate) { switchOp = candidate; });
  ASSERT_TRUE(switchOp);
  EXPECT_EQ(switchOp.getLinearResults().size(), 1U);
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST_F(QCToQCORegressionTest, ClosesOpenSlotsBeforePotentialAliases) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%i: index) attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<2x!qc.qubit>
    %c0 = arith.constant 0 : index
    %q0 = memref.load %reg[%c0] : memref<2x!qc.qubit>
    qc.h %q0 : !qc.qubit
    %q1 = memref.load %reg[%c0] : memref<2x!qc.qubit>
    qc.x %q1 : !qc.qubit
    %q2 = memref.load %reg[%i] : memref<2x!qc.qubit>
    qc.y %q2 : !qc.qubit
    %q3 = memref.load %reg[%c0] : memref<2x!qc.qubit>
    %unused = qc.measure %q3 : !qc.qubit -> i1
    %q4 = memref.load %reg[%i] : memref<2x!qc.qubit>
    qc.reset %q4 : !qc.qubit
    %q5 = memref.load %reg[%c0] : memref<2x!qc.qubit>
    qc.barrier %q5 : !qc.qubit
    %q6 = memref.load %reg[%i] : memref<2x!qc.qubit>
    qc.inv (%arg0 = %q6) {
      qc.z %arg0 : !qc.qubit
      qc.yield
    } : !qc.qubit
    memref.dealloc %reg : memref<2x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  // %c0 stays open across h and x; each dynamic access closes the register.
  EXPECT_EQ(expectRegisterSlotsReturnToTensor(*moduleOp), 6U);
  expectNoQCOperations(*moduleOp);

  std::size_t allocations = 0;
  std::size_t deallocations = 0;
  moduleOp->walk([&](qtensor::AllocOp) { ++allocations; });
  moduleOp->walk([&](qtensor::DeallocOp) { ++deallocations; });
  EXPECT_EQ(allocations, 1U);
  EXPECT_EQ(deallocations, 1U);
}

TEST_F(QCToQCORegressionTest, RetainsQubitRegisterName) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  std::ignore = builder.allocQubitRegisterStorage(2, "named_qubits");
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));

  qtensor::AllocOp allocation;
  moduleOp->walk([&](qtensor::AllocOp op) { allocation = op; });
  ASSERT_TRUE(allocation);
  const auto name = allocation->getAttrOfType<StringAttr>(
      mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr());
  ASSERT_TRUE(name);
  EXPECT_EQ(name.getValue(), "named_qubits");
}

TEST_F(QCToQCORegressionTest, ThreadsConstantRegisterSlotsThroughAliases) {
  context.getOrLoadDialect<cbit::CBitDialect>();
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto reg = builder.allocQubitRegisterStorage(3);
  auto other = builder.allocQubitRegisterStorage(1);
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto left = builder.loadQubit(reg, zero);
  builder.x(left);
  auto alias = builder.loadQubit(reg, builder.indexConstant(0));
  memref::StoreOp::create(builder, alias, reg, ValueRange{zero});
  builder.x(alias);
  builder.inv(left, [&](Value qubit) { builder.x(qubit); });
  auto right = builder.loadQubit(reg, one);
  builder.ctrl(alias, right, [&](Value qubit) { builder.x(qubit); });
  builder.reset(right);
  builder.swap(right, left);
  builder.barrier({left, right});
  auto separate = builder.loadQubit(other, zero);
  builder.x(separate);
  auto classicalRegister = builder.allocClassicalBitRegister(4);
  std::ignore = builder.measure(right, classicalRegister, 0);
  builder.scfIf(classicalRegister, 0, [&] {
    std::ignore = builder.loadQubit(reg, builder.indexConstant(2));
    builder.z(left);
  });
  std::ignore = builder.measure(alias, classicalRegister, 1);
  builder.reset(right);
  std::ignore = builder.measure(right, classicalRegister, 2);
  std::ignore = builder.measure(separate, classicalRegister, 3);
  auto moduleOp = builder.finalize(classicalRegister);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  for (unsigned round = 0; round < 2; ++round) {
    ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    auto main = mlir::mqt::getEntryPoint(*moduleOp);
    // Each used slot is extracted once and restored before register release.
    EXPECT_EQ(llvm::range_size(main.getOps<qtensor::ExtractOp>()), 3U);
    EXPECT_EQ(llvm::range_size(main.getOps<qtensor::InsertOp>()), 3U);
    auto allocation = *main.getOps<qtensor::AllocOp>().begin();
    EXPECT_EQ(allocation.getResult().getType().getDimSize(0), 3);
    auto counts = qco::sample(main, 8, 17);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->at("1001"), 8U);
    ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
  }
}

TEST_F(QCToQCORegressionTest, RetainsDynamicQubitRegisterName) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%size: index) attributes {mqt.entry_point} {
    %reg = memref.alloc(%size) {mqt.register_name = "named_qubits"} : memref<?x!qc.qubit>
    memref.dealloc %reg : memref<?x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));

  qtensor::AllocOp allocation;
  moduleOp->walk([&](qtensor::AllocOp op) { allocation = op; });
  ASSERT_TRUE(allocation);
  EXPECT_TRUE(allocation.getResult().getType().isDynamicDim(0));
  EXPECT_EQ(allocation.getSize(), allocation->getBlock()->getArgument(0));
  const auto name = allocation->getAttrOfType<StringAttr>(
      mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr());
  ASSERT_TRUE(name);
  EXPECT_EQ(name.getValue(), "named_qubits");
}

TEST_F(QCToQCORegressionTest, KeepsGuardedRegisterAccessInsideBranch) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%size: index) attributes {mqt.entry_point} {
    %reg = memref.alloc(%size) : memref<?x!qc.qubit>
    %one = arith.constant 1 : index
    %hasSecondSlot = arith.cmpi sgt, %size, %one : index
    scf.if %hasSecondSlot {
      %q = memref.load %reg[%one] : memref<?x!qc.qubit>
      qc.x %q : !qc.qubit
    }
    memref.dealloc %reg : memref<?x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));

  auto main = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(main);
  EXPECT_TRUE(main.getOps<memref::LoadOp>().empty());
  auto branches = main.getOps<scf::IfOp>();
  ASSERT_FALSE(branches.empty());
  auto& guarded = (*branches.begin()).getThenRegion().front();
  EXPECT_FALSE(guarded.getOps<memref::LoadOp>().empty());
}

TEST_F(QCToQCORegressionTest, ConvertsRegisterBackedGenericCalls) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func private @reset(%flag: i1, %q: !qc.qubit, %value: i64) -> i1 {
    qc.reset %q : !qc.qubit
    return %flag : i1
  }
  func.func @main() attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<1x!qc.qubit>
    %c0 = arith.constant 0 : index
    %q = memref.load %reg[%c0] : memref<1x!qc.qubit>
    %true = arith.constant true
    %value = arith.constant 42 : i64
    %result = func.call @reset(%true, %q, %value)
        : (i1, !qc.qubit, i64) -> i1
    %next = func.call @reset(%result, %q, %value)
        : (i1, !qc.qubit, i64) -> i1
    memref.dealloc %reg : memref<1x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  auto calls = llvm::to_vector(
      mlir::mqt::getEntryPoint(*moduleOp).getOps<func::CallOp>());
  ASSERT_EQ(calls.size(), 2U);
  auto call = calls.front();
  ASSERT_EQ(call.getNumOperands(), 3U);
  EXPECT_TRUE(isa<qco::QubitType>(call.getOperand(1).getType()));
  ASSERT_EQ(call.getNumResults(), 2U);
  EXPECT_EQ(calls.back().getOperand(0), call.getResult(0));
  EXPECT_TRUE(isa<qco::QubitType>(call.getResult(1).getType()));
  EXPECT_TRUE(call.getOperand(1).getDefiningOp<qtensor::ExtractOp>());
  // The slot stays open between the calls and returns at deallocation.
  EXPECT_EQ(calls.back().getOperand(1), call.getResult(1));
  ASSERT_TRUE(calls.back().getResult(1).hasOneUse());
  EXPECT_TRUE(
      isa<qtensor::InsertOp>(*calls.back().getResult(1).getUsers().begin()));
}

TEST_F(QCToQCORegressionTest, ClosesRegisterBeforeMixedConstantDynamicAccess) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%i: index) attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<2x!qc.qubit>
    %c0 = arith.constant 0 : index
    %q0 = memref.load %reg[%c0] : memref<2x!qc.qubit>
    qc.h %q0 : !qc.qubit
    %q1 = memref.load %reg[%i] : memref<2x!qc.qubit>
    qc.swap %q0, %q1 : !qc.qubit, !qc.qubit
    memref.dealloc %reg : memref<2x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  // h opens %c0; the swap's dynamic operand closes it before either operand
  // is taken out again.
  EXPECT_EQ(expectRegisterSlotsReturnToTensor(*moduleOp), 3U);
  expectNoQCOperations(*moduleOp);
}

TEST_F(QCToQCORegressionTest, RejectsUnstructuredControlFlow) {
  context.getOrLoadDialect<cf::ControlFlowDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.static 0 : !qc.qubit
    %c = arith.constant true
    cf.cond_br %c, ^then, ^else
  ^then:
    qc.x %q : !qc.qubit
    return
  ^else:
    qc.z %q : !qc.qubit
    return
  }
}
)mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str())
            .contains("QC-to-QCO does not support unstructured control flow");
    return success();
  });

  EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCToQCORegressionTest, PreflightRejectsNonOneDimensionalQubitRegisters) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<!qc.qubit>
    %q = memref.load %reg[] : memref<!qc.qubit>
    qc.x %q : !qc.qubit
    memref.dealloc %reg : memref<!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str())
            .contains("requires one-dimensional qubit register storage");
    return success();
  });

  PassManager pm(&context);
  pm.enableVerifier(false);
  pm.addPass(createQCToQCO());
  EXPECT_TRUE(failed(pm.run(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCToQCORegressionTest, PreflightRejectsDerivedQubitRegisterValues) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<1x!qc.qubit>
    %cast = memref.cast %reg : memref<1x!qc.qubit> to memref<?x!qc.qubit>
    memref.dealloc %cast : memref<?x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str())
            .contains("requires a directly allocated qubit register");
    return success();
  });

  PassManager pm(&context);
  pm.enableVerifier(false);
  pm.addPass(createQCToQCO());
  EXPECT_TRUE(failed(pm.run(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCToQCORegressionTest, ThreadsReferencesThroughExternalCalls) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @external(!qc.qubit, memref<2x!qc.qubit>)
      func.func @main() {
        %q = qc.alloc : !qc.qubit
        %reg = memref.alloc() : memref<2x!qc.qubit>
        func.call @external(%q, %reg) : (!qc.qubit, memref<2x!qc.qubit>) -> ()
        func.call @external(%q, %reg) : (!qc.qubit, memref<2x!qc.qubit>) -> ()
        memref.dealloc %reg : memref<2x!qc.qubit>
        qc.dealloc %q : !qc.qubit
        return
      }
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  auto external = moduleOp->lookupSymbol<func::FuncOp>("external");
  EXPECT_TRUE(external.isExternal());
  EXPECT_EQ(external.getFunctionType().getInputs(),
            external.getFunctionType().getResults());
  auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
  auto calls = llvm::to_vector(main.getOps<func::CallOp>());
  ASSERT_EQ(calls.size(), 2U);
  ASSERT_EQ(calls[0].getNumResults(), 2U);
  EXPECT_TRUE(llvm::equal(calls[1].getOperands(), calls[0].getResults()));
}

TEST_F(QCToQCORegressionTest,
       RoundTripsInterleavedArgumentsAndOwnedCallResults) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%angle: f64, %flag: i1) attributes {mqt.entry_point} {
        %q = qc.alloc : !qc.qubit
        %r = qc.alloc : !qc.qubit
        %theta, %owned, %bit = func.call @helper(%angle, %q, %flag, %r)
          : (f64, !qc.qubit, i1, !qc.qubit) -> (f64, !qc.qubit, i1)
        qc.ry(%theta) %owned : !qc.qubit
        qc.swap %q, %owned : !qc.qubit, !qc.qubit
        scf.if %bit { qc.x %r : !qc.qubit }
        return
      }
      func.func private @helper(%a: f64, %q: !qc.qubit, %b: i1, %r: !qc.qubit)
          -> (f64, !qc.qubit, i1) {
        qc.x %q : !qc.qubit
        qc.ry(%a) %r : !qc.qubit
        %new = func.call @factory() : () -> !qc.qubit
        return %a, %new, %b : f64, !qc.qubit, i1
      }
      func.func private @factory() -> !qc.qubit
    })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto helper = moduleOp->lookupSymbol<func::FuncOp>("helper");
  const auto originalType = helper.getFunctionType();
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  expectNoQCOperations(*moduleOp);
  ASSERT_EQ(helper.getNumArguments(), 4U);
  ASSERT_EQ(helper.getNumResults(), 5U);
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_EQ(helper.getFunctionType(), originalType);
  auto x = *helper.getOps<qc::XOp>().begin();
  auto ry = *helper.getOps<qc::RYOp>().begin();
  EXPECT_EQ(x->getOperand(0), helper.getArgument(1));
  EXPECT_EQ(ry->getOperand(0), helper.getArgument(3));
  auto ret = cast<func::ReturnOp>(helper.getBody().front().back());
  EXPECT_EQ(ret.getOperand(0), helper.getArgument(0));
  EXPECT_EQ(ret.getOperand(2), helper.getArgument(2));
  EXPECT_TRUE(ret.getOperand(1).getDefiningOp<func::CallOp>());
}

TEST_F(QCToQCORegressionTest, PreservesWideInterleavedSignatures) {
  constexpr unsigned numQubits = 1024;
  std::string source = "module { func.func private @wide(";
  for (unsigned i = 0; i < numQubits; ++i) {
    if (i != 0) {
      source += ", ";
    }
    const auto suffix = std::to_string(i);
    source.append("%a")
        .append(suffix)
        .append(": f64 {test.position = ")
        .append(std::to_string(2 * i))
        .append(" : i32}, %q")
        .append(suffix)
        .append(": !qc.qubit {test.position = ")
        .append(std::to_string(2 * i + 1))
        .append(" : i32}");
  }
  source += ") -> (f64, f64) { return %a0, %a" + std::to_string(numQubits - 1) +
            " : f64, f64 } }";
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto function = moduleOp->lookupSymbol<func::FuncOp>("wide");
  const auto originalType = function.getFunctionType();
  const auto originalAttrs = function.getAllArgAttrs();
  SmallVector<Location> originalLocations;
  for (auto argument : function.getArguments()) {
    originalLocations.push_back(argument.getLoc());
  }

  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  ASSERT_EQ(function.getNumArguments(), 2 * numQubits);
  ASSERT_EQ(function.getNumResults(), numQubits + 2);
  EXPECT_EQ(function.getAllArgAttrs(), originalAttrs);
  auto ret = cast<func::ReturnOp>(function.getBody().front().getTerminator());
  EXPECT_EQ(ret.getOperand(0), function.getArgument(0));
  EXPECT_EQ(ret.getOperand(1), function.getArgument(2 * (numQubits - 1)));
  for (unsigned i = 0; i < numQubits; ++i) {
    EXPECT_TRUE(function.getArgument(2 * i).getType().isF64());
    EXPECT_TRUE(isa<qco::QubitType>(function.getArgument(2 * i + 1).getType()));
    EXPECT_EQ(ret.getOperand(i + 2), function.getArgument(2 * i + 1));
  }
  for (auto [argument, location] :
       llvm::zip_equal(function.getArguments(), originalLocations)) {
    EXPECT_EQ(argument.getLoc(), location);
  }
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_EQ(function.getFunctionType(), originalType);
  EXPECT_EQ(function.getAllArgAttrs(), originalAttrs);
}

TEST_F(QCToQCORegressionTest, RemapsRegisterIndexArguments) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(%i: index, %reg: memref<4x!qc.qubit>,
                                %angle: f64, %q: !qc.qubit) -> index {
        %slot = memref.load %reg[%i] : memref<4x!qc.qubit>
        qc.ry(%angle) %slot : !qc.qubit
        qc.swap %slot, %q : !qc.qubit, !qc.qubit
        return %i : index
      }
    })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto function = moduleOp->lookupSymbol<func::FuncOp>("helper");
  const auto originalType = function.getFunctionType();
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  const auto extracts = llvm::to_vector(function.getOps<qtensor::ExtractOp>());
  ASSERT_FALSE(extracts.empty());
  for (auto extract : extracts) {
    EXPECT_EQ(extract.getIndex(), function.getArgument(0));
  }
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_EQ(function.getFunctionType(), originalType);
  auto ret = cast<func::ReturnOp>(function.getBody().front().getTerminator());
  EXPECT_EQ(ret.getOperand(0), function.getArgument(0));
}

TEST_F(QCToQCORegressionTest, RoundTripsUnitaryCallInNestedRegions) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        %q = qc.alloc : !qc.qubit
        scf.if %condition {
          qc.inv (%a = %q) {
            qc.call @flip(%a) : !qc.qubit
            qc.yield
          } : !qc.qubit
        }
        qc.x %q : !qc.qubit
        return
      }
      func.func private @flip(%q: !qc.qubit) attributes {mqt.unitary} {
        qc.x %q : !qc.qubit
        return
      }
    })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto function = moduleOp->lookupSymbol<func::FuncOp>("main");
  auto conditional = *function.getOps<scf::IfOp>().begin();
  auto inverse = *conditional.getThenRegion().getOps<qc::InvOp>().begin();
  auto call = *inverse.getRegion().getOps<qc::CallOp>().begin();
  EXPECT_EQ(call->getOperand(0), inverse.getRegion().front().getArgument(0));
  EXPECT_TRUE(mlir::mqt::isUnitaryFunction(
      moduleOp->lookupSymbol<func::FuncOp>("flip")));
}

TEST_F(QCToQCORegressionTest, ConvertsQubitFunctionArgumentsToTrailingResults) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func private @flip(%q: !qc.qubit) {
    qc.x %q : !qc.qubit
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  auto function = moduleOp->lookupSymbol<func::FuncOp>("flip");
  ASSERT_EQ(function.getNumArguments(), 1U);
  EXPECT_TRUE(isa<qco::QubitType>(function.getArgument(0).getType()));
  ASSERT_EQ(function.getNumResults(), 1U);
  EXPECT_TRUE(isa<qco::QubitType>(function.getResultTypes().front()));
  auto x = *function.getBody().front().getOps<qco::XOp>().begin();
  EXPECT_EQ(
      cast<func::ReturnOp>(function.getBody().front().back()).getOperand(0),
      x.getQubitOut());
}

TEST_F(QCToQCORegressionTest, RoundTripsUnitaryFunctionCalls) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func private @flip(%q: !qc.qubit) attributes {mqt.unitary} {
    qc.x %q : !qc.qubit
    return
  }
  func.func private @reset(%q: !qc.qubit) -> i1 {
    qc.reset %q : !qc.qubit
    %flag = arith.constant true
    return %flag : i1
  }
  func.func private @caller(%q: !qc.qubit) -> i1 {
    qc.call @flip(%q) {
        arg_attrs = [{tag = "unitary-input"}], tag = "unitary-call"
      }
        : !qc.qubit
    %flag = func.call @reset(%q) {
        arg_attrs = [{tag = "generic-input"}], no_inline,
        res_attrs = [{tag = "ordinary-result"}], tag = "generic-call"
      } : (!qc.qubit) -> i1
    return %flag : i1
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  SmallVector<qco::CallOp> qcoCalls;
  moduleOp->walk([&](qco::CallOp call) { qcoCalls.emplace_back(call); });
  ASSERT_EQ(qcoCalls.size(), 1U);
  ASSERT_TRUE(qcoCalls.front().getArgAttrsAttr());
  EXPECT_EQ(cast<DictionaryAttr>(qcoCalls.front().getArgAttrsAttr()[0])
                .getAs<StringAttr>("tag")
                .getValue(),
            "unitary-input");
  EXPECT_EQ(qcoCalls.front()->getAttrOfType<StringAttr>("tag").getValue(),
            "unitary-call");
  EXPECT_FALSE(qcoCalls.front().getResAttrsAttr());

  SmallVector<func::CallOp> genericCalls;
  moduleOp->walk([&](func::CallOp call) { genericCalls.emplace_back(call); });
  ASSERT_EQ(genericCalls.size(), 1U);
  EXPECT_TRUE(genericCalls.front().getNoInline());
  EXPECT_EQ(genericCalls.front()->getAttrOfType<StringAttr>("tag").getValue(),
            "generic-call");
  ASSERT_EQ(genericCalls.front().getResAttrsAttr().size(), 2U);
  EXPECT_EQ(cast<DictionaryAttr>(genericCalls.front().getResAttrsAttr()[0])
                .getAs<StringAttr>("tag")
                .getValue(),
            "ordinary-result");
  EXPECT_TRUE(
      cast<DictionaryAttr>(genericCalls.front().getResAttrsAttr()[1]).empty());

  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  std::size_t qcCalls = 0;
  moduleOp->walk([&](qc::CallOp call) {
    ++qcCalls;
    ASSERT_TRUE(call.getArgAttrsAttr());
    EXPECT_EQ(cast<DictionaryAttr>(call.getArgAttrsAttr()[0])
                  .getAs<StringAttr>("tag")
                  .getValue(),
              "unitary-input");
    EXPECT_EQ(call->getAttrOfType<StringAttr>("tag").getValue(),
              "unitary-call");
  });
  EXPECT_EQ(qcCalls, 1U);
  auto genericCall = *moduleOp->lookupSymbol<func::FuncOp>("caller")
                          .getBody()
                          .getOps<func::CallOp>()
                          .begin();
  EXPECT_TRUE(genericCall.getNoInline());
  EXPECT_EQ(genericCall->getAttrOfType<StringAttr>("tag").getValue(),
            "generic-call");
  ASSERT_EQ(genericCall.getResAttrsAttr().size(), 1U);
  EXPECT_EQ(cast<DictionaryAttr>(genericCall.getResAttrsAttr()[0])
                .getAs<StringAttr>("tag")
                .getValue(),
            "ordinary-result");
  for (auto function : moduleOp->getOps<func::FuncOp>()) {
    EXPECT_TRUE(isa<qc::QubitType>(function.getArgument(0).getType()));
    EXPECT_EQ(function.getNumResults(), function.getName() == "flip" ? 0U : 1U);
  }
}

TEST_F(QCToQCORegressionTest, ConvertsRegisterBackedUnitaryCalls) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func private @rotate(%theta: f64, %q: !qc.qubit)
      attributes {mqt.unitary} {
    qc.rx(%theta) %q : !qc.qubit
    return
  }
  func.func @main() attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<1x!qc.qubit>
    %c0 = arith.constant 0 : index
    %theta = arith.constant 5.000000e-01 : f64
    %q = memref.load %reg[%c0] : memref<1x!qc.qubit>
    qc.call @rotate(%theta, %q) : f64, !qc.qubit
    %two = arith.constant 2.000000e+00 : f64
    qc.pow(%two) (%arg0 = %q) {
      qc.call @rotate(%theta, %arg0) : f64, !qc.qubit
      qc.yield
    } : !qc.qubit
    memref.dealloc %reg : memref<1x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  size_t calls = 0;
  size_t extracts = 0;
  size_t inserts = 0;
  moduleOp->walk([&](Operation* operation) {
    calls += isa<qco::CallOp>(operation);
    extracts += isa<qtensor::ExtractOp>(operation);
    inserts += isa<qtensor::InsertOp>(operation);
  });
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(extracts, 1);
  EXPECT_EQ(inserts, 1);
  auto main = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_FALSE(main.getOps<qco::CallOp>().empty());
  ASSERT_FALSE(main.getOps<qco::PowOp>().empty());
  ASSERT_FALSE(main.getOps<qtensor::InsertOp>().empty());
  auto call = *main.getOps<qco::CallOp>().begin();
  auto power = *main.getOps<qco::PowOp>().begin();
  EXPECT_EQ(power.getQubitsIn().front(), call.getOutputQubits().front());
  auto restore = *main.getOps<qtensor::InsertOp>().begin();
  EXPECT_EQ(restore.getScalar(), power.getQubitsOut().front());
}

TEST_F(QCToQCORegressionTest, PreflightRejectsAliasedAndDuplicateQubitResults) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"mlir(
module {
  func.func private @borrowed(%q: !qc.qubit) -> !qc.qubit {
    return %q : !qc.qubit
  }
  func.func @main() attributes {mqt.entry_point} {
    return
  }
}
)mlir",
      R"mlir(
module {
  func.func private @duplicate() -> (!qc.qubit, !qc.qubit) {
    %q = qc.static 0 : !qc.qubit
    return %q, %q : !qc.qubit, !qc.qubit
  }
  func.func @main() attributes {mqt.entry_point} {
    return
  }
}
)mlir",
      R"mlir(
module {
  func.func private @aliases() -> (!qc.qubit, !qc.qubit) {
    %q = qc.static 0 : !qc.qubit
    %alias = qc.static 0 : !qc.qubit
    return %q, %alias : !qc.qubit, !qc.qubit
  }
  func.func @main() attributes {mqt.entry_point} {
    return
  }
}
)mlir",
  });
  constexpr std::array<StringLiteral, 3> diagnostics{
      "cannot return a borrowed qubit argument explicitly",
      "requires distinct qubit operands",
      "requires distinct qubit operands",
  };

  for (auto [source, expected] : llvm::zip_equal(sources, diagnostics)) {
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      sawExpectedDiagnostic |= StringRef(diagnostic.str()).contains(expected);
      return success();
    });
    EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(sawExpectedDiagnostic);
    EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
        moduleOp->getOperation(), original->getOperation(),
        OperationEquivalence::Flags::None));
  }
}

TEST_F(QCToQCORegressionTest,
       PreflightRejectsUnsupportedQuantumRegisterBlockArguments) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"mlir(
module {
  func.func @main(%reg: memref<1x!qc.qubit>)
      attributes {mqt.entry_point} {
    return
  }
}
)mlir",
      R"mlir(
module {
  func.func @main(%reg: memref<*x!qc.qubit>)
      attributes {mqt.entry_point} {
    return
  }
}
)mlir",
  });

  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));

    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      sawExpectedDiagnostic |=
          StringRef(diagnostic.str())
              .contains("borrowed registers require private functions");
      return success();
    });

    PassManager pm(&context);
    pm.enableVerifier(false);
    pm.addPass(createQCToQCO());
    EXPECT_TRUE(failed(pm.run(*moduleOp)));
    EXPECT_TRUE(sawExpectedDiagnostic);
  }
}

TEST_F(QCToQCORegressionTest,
       PreflightRejectsUnsupportedQuantumRegionCaptures) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    scf.execute_region {
      qc.x %q : !qc.qubit
      scf.yield
    }
    qc.dealloc %q : !qc.qubit
    return
  }
}
)mlir",
      R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<1x!qc.qubit>
    %c0 = arith.constant 0 : index
    %q = memref.load %reg[%c0] : memref<1x!qc.qubit>
    scf.execute_region {
      qc.x %q : !qc.qubit
      scf.yield
    }
    memref.dealloc %reg : memref<1x!qc.qubit>
    return
  }
}
)mlir",
  });

  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));

    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      sawExpectedDiagnostic |=
          StringRef(diagnostic.str())
              .contains("cannot capture quantum values in an unsupported "
                        "region-bearing operation");
      return success();
    });

    PassManager pm(&context);
    pm.enableVerifier(false);
    pm.addPass(createQCToQCO());
    EXPECT_TRUE(failed(pm.run(*moduleOp)));
    EXPECT_TRUE(sawExpectedDiagnostic);
  }
}

TEST_F(QCToQCORegressionTest, RejectsUnsupportedNestedQuantumAllocations) {
  for (const auto* allocation : {
           "%q = qc.alloc : !qc.qubit",
           "%q = memref.alloc() : memref<1x!qc.qubit>",
           "%q = memref.alloca() : memref<1x!qc.qubit>",
       }) {
    SCOPED_TRACE(allocation);
    const auto source = std::string(R"mlir(module {
      func.func @main(%condition: i1) {
        %outer = qc.alloc : !qc.qubit
        scf.if %condition {
    )mlir") + allocation +
                        "\n} qc.dealloc %outer : !qc.qubit\nreturn } }";
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnosed |=
          StringRef(diagnostic.str())
              .contains("only quantum allocations released in the same block");
      return success();
    });
    EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(diagnosed);
    EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
        moduleOp->getOperation(), original->getOperation(),
        OperationEquivalence::Flags::None));
  }
}

TEST_F(QCToQCORegressionTest, CapturesQubitsUsedByPowInsideFor) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %exponent = arith.constant 2.0 : f64
    scf.for %i = %c0 to %c1 step %c1 {
      qc.pow(%exponent) (%arg0 = %q) {
        qc.x %arg0 : !qc.qubit
        qc.yield
      } : !qc.qubit
    }
    qc.dealloc %q : !qc.qubit
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  scf::ForOp loop;
  moduleOp->walk([&](scf::ForOp candidate) { loop = candidate; });
  ASSERT_TRUE(loop);
  ASSERT_EQ(loop.getNumResults(), 1);
  EXPECT_TRUE(isa<qco::QubitType>(loop.getResult(0).getType()));
  EXPECT_FALSE(loop.getBody()->getOps<qco::PowOp>().empty());
  expectNoQCOperations(*moduleOp);
}

namespace {
enum class ModifierKind : std::uint8_t { Inv, Ctrl, Pow };
} // namespace

static StringRef modifierName(const ModifierKind modifier) {
  switch (modifier) {
  case ModifierKind::Inv:
    return "inv";
  case ModifierKind::Ctrl:
    return "ctrl";
  case ModifierKind::Pow:
    return "pow";
  }
  llvm_unreachable("unknown modifier");
}

static OwningOpRef<ModuleOp>
buildClassicalCaptureProgram(MLIRContext* context,
                             const ModifierKind modifier) {
  qc::QCProgramBuilder builder(context);
  builder.initialize();
  auto target = builder.allocQubit();
  auto theta = arith::ConstantOp::create(builder, builder.getF64FloatAttr(0.75))
                   .getResult();
  const auto modifierBody = [&](Value argument) {
    builder.rx(theta, argument);
  };

  switch (modifier) {
  case ModifierKind::Inv:
    builder.inv(target, modifierBody);
    break;
  case ModifierKind::Ctrl:
    builder.ctrl(builder.allocQubit(), target, modifierBody);
    break;
  case ModifierKind::Pow:
    builder.pow(2.0, target, modifierBody);
    break;
  }
  return builder.finalize();
}

TEST_F(QCToQCORegressionTest, ModifiersPermitClassicalCaptures) {
  constexpr std::array modifiers{
      ModifierKind::Inv,
      ModifierKind::Ctrl,
      ModifierKind::Pow,
  };

  for (const auto modifier : modifiers) {
    SCOPED_TRACE(testing::Message()
                 << "modifier=" << modifierName(modifier).str());
    auto moduleOp = buildClassicalCaptureProgram(&context, modifier);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    expectNoQCOperations(*moduleOp);
  }
}

TEST_F(QCToQCORegressionTest,
       RejectsSameDynamicRegisterIndexWithinOneOperation) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func private @touch(!qc.qubit, !qc.qubit)
  func.func @main(%i: index) attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<2x!qc.qubit>
    %q0 = memref.load %reg[%i] : memref<2x!qc.qubit>
    %q1 = memref.load %reg[%i] : memref<2x!qc.qubit>
    func.call @touch(%q0, %q1) : (!qc.qubit, !qc.qubit) -> ()
    memref.dealloc %reg : memref<2x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str()).contains("use the same dynamic index");
    return success();
  });
  EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCToQCORegressionTest,
       RejectsEqualConstantRegisterIndicesWithinOneOperation) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %reg = memref.alloc() : memref<2x!qc.qubit>
    %lhs = arith.constant 0 : index
    %rhs = arith.constant 0 : index
    %q0 = memref.load %reg[%lhs] : memref<2x!qc.qubit>
    %q1 = memref.load %reg[%rhs] : memref<2x!qc.qubit>
    qc.swap %q0, %q1 : !qc.qubit, !qc.qubit
    memref.dealloc %reg : memref<2x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str()).contains("same constant index");
    return success();
  });
  EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCToQCORegressionTest, RejectsRegisterAliasingExposedByNormalization) {
  for (const auto* indices : {
           "%lhs = arith.addi %one, %one : index\n"
           "%rhs = arith.constant 2 : index",
           "%a = arith.addi %i, %one : index\n"
           "%b = arith.addi %i, %one : index\n"
           "%lhs = arith.addi %a, %a : index\n"
           "%rhs = arith.addi %b, %b : index",
       }) {
    SCOPED_TRACE(indices);
    const auto source = std::string(R"mlir(
      module {
        func.func @main(%i: index) attributes {mqt.entry_point} {
          %reg = memref.alloc() : memref<4x!qc.qubit>
          %one = arith.constant 1 : index
    )mlir") + indices + R"mlir(
          %q0 = memref.load %reg[%lhs] : memref<4x!qc.qubit>
          %q1 = memref.load %reg[%rhs] : memref<4x!qc.qubit>
          qc.swap %q0, %q1 : !qc.qubit, !qc.qubit
          memref.dealloc %reg : memref<4x!qc.qubit>
          return
        }
      })mlir";
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));

    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      sawExpectedDiagnostic |=
          StringRef(diagnostic.str()).contains("distinct qubit operands");
      return success();
    });
    EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(sawExpectedDiagnostic);
  }
}

static Value
aliasSafeNestedForLoopCtrlOpWithExtractedQubit(qc::QCProgramBuilder& b) {
  auto reg = b.allocQubitRegister(4);
  auto c0 = arith::ConstantIndexOp::create(b, 0);
  auto control = b.loadQubit(reg.value, c0);
  b.h(control);
  b.scfFor(1, 4, 1, [&](Value iv) {
    auto target = b.loadQubit(reg.value, iv);
    b.h(target);
    // Sequence loads explicitly; function argument evaluation order varies.
    auto loopControl = b.loadQubit(reg.value, c0);
    target = b.loadQubit(reg.value, iv);
    b.cx(loopControl, target);
  });
  auto result = b.allocClassicalBitRegister(1);
  b.measure(b.loadQubit(reg.value, c0), result, 0);
  return result;
}

static LogicalResult normalize(ModuleOp moduleOp, bool isQCO) {
  return runWithPassManager(
      moduleOp,
      [&](OpPassManager& pm) {
        pm.addPass(mlir::mqt::createSimplifyQuantum());
        if (isQCO) {
          populateQCOCleanupPipeline(pm);
        } else {
          populateQCCleanupPipeline(pm);
        }
      },
      "failed to normalize conversion fixture");
}

static void expectEquivalent(ModuleOp actual, ModuleOp expected) {
  if (!areModulesEquivalentWithPermutations(actual, expected)) {
    ADD_FAILURE() << "Converted module differs from the reference";
    ::mqt::test::DeferredPrinter printer;
    printer.record(actual, "Converted");
    printer.record(expected, "Reference");
  }
}

TEST_P(QCToQCOTest, ProgramConversions) {
  const auto& [qcBuilder, qcoBuilder, complete, direction] = GetParam();
  SCOPED_TRACE(
      llvm::formatv("{0} and {1}", qcBuilder.name, qcoBuilder.name).str());
  ::mqt::test::DeferredPrinter printer;
  const auto trace = [&](ModuleOp moduleOp, StringRef stage) {
    if (::mqt::test::irPrintingForced()) {
      printer.record(moduleOp, stage);
    }
  };
  auto qcModule = ::mqt::test::buildMLIRProgram(context.get(), qcBuilder);
  auto qcoModule = ::mqt::test::buildMLIRProgram(context.get(), qcoBuilder);
  ASSERT_TRUE(qcModule);
  ASSERT_TRUE(qcoModule);
  trace(*qcModule, "Original QC");
  trace(*qcoModule, "Original QCO");
  ASSERT_TRUE(succeeded(verify(*qcModule)));
  ASSERT_TRUE(succeeded(verify(*qcoModule)));
  ASSERT_TRUE(succeeded(normalize(*qcModule, /*isQCO=*/false)));
  ASSERT_TRUE(succeeded(normalize(*qcoModule, /*isQCO=*/true)));
  trace(*qcModule, "Canonicalized QC");
  trace(*qcoModule, "Canonicalized QCO");

  if (direction != Direction::Reverse) {
    // Keep the original QC module as the reverse conversion's reference.
    OwningOpRef<ModuleOp> copy;
    if (direction == Direction::Both) {
      copy = qcModule->clone();
    }
    auto forward = copy ? *copy : *qcModule;
    ASSERT_TRUE(succeeded(runQCToQCOConversion(forward)));
    trace(forward, "Converted QCO");
    ASSERT_TRUE(succeeded(qco::verifyLinearity(forward)));
    if (complete) {
      std::ignore =
          QCToQCORegressionTest::expectRegisterSlotsReturnToTensor(forward);
      QCToQCORegressionTest::expectStructuredStateUsesCompleteTensors(forward);
    }
    ASSERT_TRUE(succeeded(normalize(forward, /*isQCO=*/true)));
    trace(forward, "Canonicalized converted QCO");
    expectEquivalent(forward, *qcoModule);
  }
  if (direction != Direction::Forward) {
    ASSERT_TRUE(succeeded(runQCOToQCConversion(*qcoModule)));
    trace(*qcoModule, "Converted QC");
    ASSERT_TRUE(succeeded(normalize(*qcoModule, /*isQCO=*/false)));
    trace(*qcoModule, "Canonicalized converted QC");
    expectEquivalent(*qcoModule, *qcModule);
  }
}

// Build each pair once and compare both conversions against the independent
// builder for the destination dialect. Cover every gate directly and vary
// target and parameter counts independently for controlled operations.
#define MQT_CONVERSION_CASE(NAME, COMPLETE)                                    \
  {MQT_NAMED_BUILDER(qc::NAME), MQT_NAMED_BUILDER(qco::NAME), COMPLETE,        \
   Direction::Both}

static constexpr auto COMMON_CASES = std::to_array<ConversionCase>({
    MQT_CONVERSION_CASE(staticQubits, false),
    MQT_CONVERSION_CASE(staticQubitsWithOps, false),
    MQT_CONVERSION_CASE(staticQubitsWithParametricOps, false),
    MQT_CONVERSION_CASE(staticQubitsWithTwoTargetOps, false),
    MQT_CONVERSION_CASE(staticQubitsWithCtrl, false),
    MQT_CONVERSION_CASE(staticQubitsWithInv, false),
    MQT_CONVERSION_CASE(ctrlPowSx, false),
    MQT_CONVERSION_CASE(powTwo, false),
    MQT_CONVERSION_CASE(ctrlTwo, false),
    MQT_CONVERSION_CASE(ctrlTwoMixed, false),
    MQT_CONVERSION_CASE(ctrlInvTwo, false),
    MQT_CONVERSION_CASE(inverseIswap, false),
    MQT_CONVERSION_CASE(inverseMultipleControlledIswap, false),
    MQT_CONVERSION_CASE(invTwo, false),
    MQT_CONVERSION_CASE(barrier, false),
    MQT_CONVERSION_CASE(barrierTwoQubits, false),
    MQT_CONVERSION_CASE(barrierMultipleQubits, false),
    MQT_CONVERSION_CASE(dcx, false),
    MQT_CONVERSION_CASE(singleControlledDcx, false),
    MQT_CONVERSION_CASE(multipleControlledDcx, false),
    MQT_CONVERSION_CASE(ecr, false),
    MQT_CONVERSION_CASE(globalPhase, false),
    MQT_CONVERSION_CASE(h, false),
    MQT_CONVERSION_CASE(hWithoutRegister, false),
    MQT_CONVERSION_CASE(iswap, false),
    MQT_CONVERSION_CASE(p, false),
    MQT_CONVERSION_CASE(singleControlledP, false),
    MQT_CONVERSION_CASE(multipleControlledP, false),
    MQT_CONVERSION_CASE(rccx, false),
    MQT_CONVERSION_CASE(singleControlledRccx, false),
    MQT_CONVERSION_CASE(multipleControlledRccx, false),
    MQT_CONVERSION_CASE(r, false),
    MQT_CONVERSION_CASE(singleControlledR, false),
    MQT_CONVERSION_CASE(multipleControlledR, false),
    MQT_CONVERSION_CASE(rx, false),
    MQT_CONVERSION_CASE(rxx, false),
    MQT_CONVERSION_CASE(ry, false),
    MQT_CONVERSION_CASE(ryy, false),
    MQT_CONVERSION_CASE(rz, false),
    MQT_CONVERSION_CASE(rzx, false),
    MQT_CONVERSION_CASE(singleControlledRzx, false),
    MQT_CONVERSION_CASE(multipleControlledRzx, false),
    MQT_CONVERSION_CASE(rzz, false),
    MQT_CONVERSION_CASE(s, false),
    MQT_CONVERSION_CASE(sdg, false),
    MQT_CONVERSION_CASE(swap, false),
    MQT_CONVERSION_CASE(sx, false),
    MQT_CONVERSION_CASE(sxdg, false),
    MQT_CONVERSION_CASE(t_, false),
    MQT_CONVERSION_CASE(tdg, false),
    MQT_CONVERSION_CASE(u2, false),
    MQT_CONVERSION_CASE(singleControlledU2, false),
    MQT_CONVERSION_CASE(multipleControlledU2, false),
    MQT_CONVERSION_CASE(u, false),
    MQT_CONVERSION_CASE(singleControlledU, false),
    MQT_CONVERSION_CASE(multipleControlledU, false),
    MQT_CONVERSION_CASE(x, false),
    MQT_CONVERSION_CASE(singleControlledX, false),
    MQT_CONVERSION_CASE(multipleControlledX, false),
    MQT_CONVERSION_CASE(repeatedControlledX, false),
    MQT_CONVERSION_CASE(xxMinusYY, false),
    MQT_CONVERSION_CASE(xxPlusYY, false),
    MQT_CONVERSION_CASE(singleControlledXxPlusYY, false),
    MQT_CONVERSION_CASE(multipleControlledXxPlusYY, false),
    MQT_CONVERSION_CASE(y, false),
    MQT_CONVERSION_CASE(z, false),
    MQT_CONVERSION_CASE(singleMeasurementToSingleBit, false),
    MQT_CONVERSION_CASE(repeatedMeasurementToSameBit, false),
    MQT_CONVERSION_CASE(repeatedMeasurementToDifferentBits, false),
    MQT_CONVERSION_CASE(multipleClassicalRegistersAndMeasurements, false),
    MQT_CONVERSION_CASE(partialMeasurementToRegister, false),
    MQT_CONVERSION_CASE(dynamicallyIndexedMeasurement, true),
    MQT_CONVERSION_CASE(measurementWithoutRegisters, false),
    MQT_CONVERSION_CASE(resetQubitAfterSingleOp, false),
    MQT_CONVERSION_CASE(resetMultipleQubitsAfterSingleOp, false),
    MQT_CONVERSION_CASE(simpleIf, false),
    MQT_CONVERSION_CASE(ifElse, false),
    MQT_CONVERSION_CASE(ifTwoQubits, false),
    MQT_CONVERSION_CASE(ifWithMeasurement, false),
    MQT_CONVERSION_CASE(simpleIndexSwitch, false),
    MQT_CONVERSION_CASE(indexSwitchMultiCase, false),
    MQT_CONVERSION_CASE(nestedIfOpForLoop, true),
    MQT_CONVERSION_CASE(simpleWhileReset, false),
    MQT_CONVERSION_CASE(simpleDoWhileReset, false),
    MQT_CONVERSION_CASE(simpleForLoop, true),
    MQT_CONVERSION_CASE(nestedForLoopIfOp, true),
    MQT_CONVERSION_CASE(nestedForLoopCtrlOpWithSeparateQubit, true),
});
#undef MQT_CONVERSION_CASE

INSTANTIATE_TEST_SUITE_P(CommonCases, QCToQCOTest,
                         testing::ValuesIn(COMMON_CASES));

INSTANTIATE_TEST_SUITE_P(
    SpecialCases, QCToQCOTest,
    testing::Values(
        ConversionCase{MQT_NAMED_BUILDER(qc::allocDeallocPair),
                       MQT_NAMED_BUILDER(qco::emptyQCO)},
        ConversionCase{MQT_NAMED_BUILDER(qc::identity),
                       MQT_NAMED_BUILDER(qco::alloc1QubitRegister)},
        ConversionCase{MQT_NAMED_BUILDER(qc::repeatedResetAfterSingleOp),
                       MQT_NAMED_BUILDER(qco::resetQubitAfterSingleOp)},
        ConversionCase{
            MQT_NAMED_BUILDER(qc::nestedForLoopWhileOp),
            MQT_NAMED_BUILDER(qco::nestedForLoopWhileOpCompleteTensorState),
            true},
        ConversionCase{
            MQT_NAMED_BUILDER(qc::nestedForLoopSwitchOp),
            MQT_NAMED_BUILDER(qco::nestedForLoopSwitchOpCompleteTensorState),
            true},
        ConversionCase{
            MQT_NAMED_BUILDER(qc::nestedForLoopCtrlOpWithExtractedQubit),
            MQT_NAMED_BUILDER(qco::nestedForLoopCtrlOpWithExtractedQubit),
            true}));

INSTANTIATE_TEST_SUITE_P(
    ReverseCases, QCToQCOTest,
    testing::Values(
        ConversionCase{MQT_NAMED_BUILDER(qc::allocDeallocPair),
                       MQT_NAMED_BUILDER(qco::allocSinkPair), false,
                       Direction::Reverse},
        ConversionCase{MQT_NAMED_BUILDER(qc::dcx),
                       MQT_NAMED_BUILDER(qco::inverseDcx), false,
                       Direction::Reverse},
        ConversionCase{MQT_NAMED_BUILDER(qc::multipleControlledDcx),
                       MQT_NAMED_BUILDER(qco::inverseMultipleControlledDcx),
                       false, Direction::Reverse},
        ConversionCase{MQT_NAMED_BUILDER(qc::resetQubitAfterSingleOp),
                       MQT_NAMED_BUILDER(qco::repeatedResetAfterSingleOp),
                       false, Direction::Reverse},
        ConversionCase{MQT_NAMED_BUILDER(qc::nestedForLoopWhileOp),
                       MQT_NAMED_BUILDER(qco::nestedForLoopWhileOp), false,
                       Direction::Reverse},
        ConversionCase{MQT_NAMED_BUILDER(qc::nestedForLoopSwitchOp),
                       MQT_NAMED_BUILDER(qco::nestedForLoopSwitchOp), false,
                       Direction::Reverse},
        ConversionCase{
            MQT_NAMED_BUILDER(aliasSafeNestedForLoopCtrlOpWithExtractedQubit),
            MQT_NAMED_BUILDER(qco::nestedForLoopCtrlOpWithExtractedQubit),
            false, Direction::Reverse}));

TEST_F(QCToQCOTest, EmitsSinksInAllocationOrder) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() {
      %q0 = qc.alloc : !qc.qubit
      %q1 = qc.alloc : !qc.qubit
      %q2 = qc.alloc : !qc.qubit
      %q3 = qc.alloc : !qc.qubit
      qc.x %q2 : !qc.qubit
      qc.h %q0 : !qc.qubit
      return
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto function = moduleOp->lookupSymbol<func::FuncOp>("main");
  auto allocations = llvm::to_vector(function.getOps<qco::AllocOp>());
  auto sinks = llvm::to_vector(function.getOps<qco::SinkOp>());
  ASSERT_EQ(sinks.size(), 4U);
  EXPECT_EQ(sinks[0].getQubit(),
            (*function.getOps<qco::HOp>().begin()).getResult());
  EXPECT_EQ(sinks[1].getQubit(), allocations[1].getResult());
  EXPECT_EQ(sinks[2].getQubit(),
            (*function.getOps<qco::XOp>().begin()).getResult());
  EXPECT_EQ(sinks[3].getQubit(), allocations[3].getResult());
}

TEST_F(QCToQCORegressionTest, PreservesLiveQubitsAfterExplicitDeallocation) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() -> !qc.qubit {
      %q0 = qc.alloc : !qc.qubit
      %q1 = qc.alloc : !qc.qubit
      %q2 = qc.alloc : !qc.qubit
      %q3 = qc.alloc : !qc.qubit
      %q4 = qc.alloc : !qc.qubit
      qc.dealloc %q1 : !qc.qubit
      qc.dealloc %q3 : !qc.qubit
      qc.h %q0 : !qc.qubit
      qc.x %q2 : !qc.qubit
      return %q4 : !qc.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));

  auto function = moduleOp->lookupSymbol<func::FuncOp>("main");
  auto allocations = llvm::to_vector(function.getOps<qco::AllocOp>());
  auto sinks = llvm::to_vector(function.getOps<qco::SinkOp>());
  ASSERT_EQ(allocations.size(), 5U);
  ASSERT_EQ(sinks.size(), 4U);
  EXPECT_EQ(sinks[0].getQubit(), allocations[1].getResult());
  EXPECT_EQ(sinks[1].getQubit(), allocations[3].getResult());
  EXPECT_EQ(sinks[2].getQubit(),
            (*function.getOps<qco::HOp>().begin()).getResult());
  EXPECT_EQ(sinks[3].getQubit(),
            (*function.getOps<qco::XOp>().begin()).getResult());
  auto returnOp =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  EXPECT_EQ(returnOp.getOperand(0), allocations[4].getResult());
}

TEST_F(QCToQCORegressionTest, RejectsUseAfterQuantumRelease) {
  for (StringRef body : {
           R"mlir(%q = qc.alloc : !qc.qubit
             qc.dealloc %q : !qc.qubit
             qc.h %q : !qc.qubit)mlir",
           R"mlir(%q = qc.alloc : !qc.qubit
             qc.dealloc %q : !qc.qubit
             qc.dealloc %q : !qc.qubit)mlir",
           R"mlir(%a = qc.static 0 : !qc.qubit
             qc.dealloc %a : !qc.qubit
             %b = qc.static 0 : !qc.qubit
             qc.h %b : !qc.qubit)mlir",
           R"mlir(%c0 = arith.constant 0 : index
             %q = qc.alloc : !qc.qubit
             %r = memref.alloca() : memref<1x!qc.qubit>
             memref.store %q, %r[%c0] : memref<1x!qc.qubit>
             %a = memref.load %r[%c0] : memref<1x!qc.qubit>
             memref.store %a, %r[%c0] : memref<1x!qc.qubit>
             qc.dealloc %a : !qc.qubit
             %b = memref.load %r[%c0] : memref<1x!qc.qubit>
             qc.h %b : !qc.qubit)mlir",
           R"mlir(%c0 = arith.constant 0 : index
             %r = memref.alloc() : memref<1x!qc.qubit>
             %q = memref.load %r[%c0] : memref<1x!qc.qubit>
             memref.dealloc %r : memref<1x!qc.qubit>
             qc.h %q : !qc.qubit)mlir",
       }) {
    SCOPED_TRACE(body.str());
    auto moduleOp = parseSourceString<ModuleOp>(
        "func.func @main() {" + body.str() + "\nreturn\n}", &context);
    ASSERT_TRUE(moduleOp);
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnosed |= StringRef(diagnostic.str())
                       .contains("quantum reference used after deallocation");
      return success();
    });
    EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(diagnosed);
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
  }
}

TEST_F(QCToQCORegressionTest, RejectsReleasingCapturedQubitBeforeRewriting) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @main(%condition: i1) {
      %q = qc.alloc : !qc.qubit
      scf.if %condition {
        qc.dealloc %q : !qc.qubit
      }
      return
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  OwningOpRef<ModuleOp> original = moduleOp->clone();
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnosed |= StringRef(diagnostic.str())
                     .contains("cannot release a captured quantum reference");
    return success();
  });
  EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
  EXPECT_TRUE(diagnosed);
  EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
      moduleOp->getOperation(), original->getOperation(),
      OperationEquivalence::Flags::None));
}

TEST_F(QCToQCORegressionTest, RejectsConsumedBorrowedQubit) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @consume(%q: !qc.qubit) {
      qc.dealloc %q : !qc.qubit
      return
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str())
            .contains("cannot deallocate a borrowed quantum argument");
    return success();
  });
  EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCToQCORegressionTest, CoalescesStaticQubitsInEntryBlock) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() attributes {mqt.entry_point} {
      %q0 = qc.static 0 : !qc.qubit
      %q1 = qc.static 0 : !qc.qubit
      qc.h %q0 : !qc.qubit
      qc.x %q1 : !qc.qubit
      return
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  auto function = moduleOp->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(llvm::range_size(function.getOps<qco::StaticOp>()), 1U);
  auto h = *function.getOps<qco::HOp>().begin();
  auto x = *function.getOps<qco::XOp>().begin();
  EXPECT_EQ(x.getQubitIn(), h.getQubitOut());
}

TEST_F(QCToQCORegressionTest,
       RoundTripsRepeatedGenericCallsBeforeTheirDefinitions) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%q: !qc.qubit) {
        func.call @flip(%q) : (!qc.qubit) -> ()
        func.call @flip(%q) : (!qc.qubit) -> ()
        return
      }
      func.func private @flip(%q: !qc.qubit) {
        qc.x %q : !qc.qubit
        return
      }
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  auto function = moduleOp->lookupSymbol<func::FuncOp>("main");
  auto calls = llvm::to_vector(function.getOps<func::CallOp>());
  ASSERT_EQ(calls.size(), 2U);
  ASSERT_EQ(calls[0].getNumResults(), 1U);
  EXPECT_EQ(calls[1].getOperand(0), calls[0].getResult(0));

  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  calls = llvm::to_vector(function.getOps<func::CallOp>());
  ASSERT_EQ(calls.size(), 2U);
  for (auto call : calls) {
    EXPECT_EQ(call.getCallee(), "flip");
    EXPECT_EQ(call.getNumResults(), 0U);
    EXPECT_EQ(call.getOperand(0), function.getArgument(0));
  }
}

TEST_F(QCToQCORegressionTest, RoundTripsBorrowedRegistersThroughNestedHelpers) {
  context.getOrLoadDialect<cbit::CBitDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @inner(%reg: memref<2x!qc.qubit>, %i: index) {
      %q = memref.load %reg[%i] : memref<2x!qc.qubit>
      qc.reset %q : !qc.qubit
      qc.x %q : !qc.qubit
      return
    }
    func.func private @helper(%flag: i1, %reg: memref<2x!qc.qubit>, %q: !qc.qubit) -> i1 {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %iteration = scf.while (%i = %c0) : (index) -> index {
        func.call @inner(%reg, %c0) : (memref<2x!qc.qubit>, index) -> ()
        %continue = arith.cmpi slt, %i, %c1 : index
        scf.condition(%continue) %i : index
      } do {
      ^bb0(%i: index):
        %next = arith.addi %i, %c1 : index
        scf.yield %next : index
      }
      scf.for %i = %c0 to %c2 step %c1 {
        scf.if %flag {
          func.call @inner(%reg, %i) : (memref<2x!qc.qubit>, index) -> ()
        }
      }
      %m = qc.measure %q : !qc.qubit -> i1
      qc.reset %q : !qc.qubit
      return %m : i1
    }
    func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
      %reg = memref.alloc() : memref<2x!qc.qubit>
      %q = qc.alloc : !qc.qubit
      qc.x %q : !qc.qubit
      %true = arith.constant true
      %c0 = arith.constant 0 : index
      %a = func.call @helper(%true, %reg, %q) {tag = "borrowed", no_inline}
        : (i1, memref<2x!qc.qubit>, !qc.qubit) -> i1
      %r = memref.load %reg[%c0] : memref<2x!qc.qubit>
      qc.h %r : !qc.qubit
      %b = func.call @helper(%a, %reg, %q)
        : (i1, memref<2x!qc.qubit>, !qc.qubit) -> i1
      %out = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<3>
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %r0 = memref.load %reg[%c0] : memref<2x!qc.qubit>
      %r1 = memref.load %reg[%c1] : memref<2x!qc.qubit>
      %m0 = qc.measure %r0 : !qc.qubit -> i1
      %m1 = qc.measure %r1 : !qc.qubit -> i1
      cbit.store %m0, %out[%c0] : !cbit.reg<3>
      cbit.store %m1, %out[%c1] : !cbit.reg<3>
      cbit.store %b, %out[%c2] : !cbit.reg<3>
      memref.dealloc %reg : memref<2x!qc.qubit>
      qc.dealloc %q : !qc.qubit
      return %out : !cbit.reg<3>
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  for (unsigned round = 0; round < 2; ++round) {
    ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    auto helper = moduleOp->lookupSymbol<func::FuncOp>("helper");
    ASSERT_EQ(helper.getNumResults(), 3U);
    EXPECT_TRUE(isa<RankedTensorType>(helper.getResultTypes()[1]));
    EXPECT_TRUE(isa<qco::QubitType>(helper.getResultTypes()[2]));
    auto main = mlir::mqt::getEntryPoint(*moduleOp);
    auto counts = qco::sample(main, 8, 17);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->at("011"), 8U);
    auto calls = llvm::to_vector(main.getOps<func::CallOp>());
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_TRUE(calls[0].getNoInline());
    EXPECT_EQ(calls[0]->getAttrOfType<StringAttr>("tag").getValue(),
              "borrowed");
    ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_EQ(helper.getNumResults(), 1U);
    calls = llvm::to_vector(main.getOps<func::CallOp>());
    EXPECT_EQ(calls[0].getOperand(1), calls[1].getOperand(1));
  }
}

TEST_F(QCToQCORegressionTest, RoundTripsStableBorrowedRegister) {
  context.getOrLoadDialect<cbit::CBitDialect>();
  const std::string source = R"mlir(module {
    func.func private @exchange(%reg: tensor<2x!qco.qubit>)
        -> tensor<2x!qco.qubit> {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %rest0, %left = qtensor.extract %reg[%zero] : tensor<2x!qco.qubit>
      %rest1, %right = qtensor.extract %rest0[%one] : tensor<2x!qco.qubit>
      %swapped:2 = qco.swap %left, %right : !qco.qubit, !qco.qubit
      %rest2 = qtensor.insert %swapped#0 into %rest1[%zero] : tensor<2x!qco.qubit>
      %out = qtensor.insert %swapped#1 into %rest2[%one] : tensor<2x!qco.qubit>
      return %out : tensor<2x!qco.qubit>
    }
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %reg = qtensor.alloc(%two) : tensor<2x!qco.qubit>
      %rest, %q = qtensor.extract %reg[%zero] : tensor<2x!qco.qubit>
      %x = qco.x %q : !qco.qubit
      %in = qtensor.insert %x into %rest[%zero] : tensor<2x!qco.qubit>
      %out = func.call @exchange(%in) : (tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit>
      %r0, %q0 = qtensor.extract %out[%zero] : tensor<2x!qco.qubit>
      %m0, %v0 = qco.measure %q0 : !qco.qubit
      %r1 = qtensor.insert %m0 into %r0[%zero] : tensor<2x!qco.qubit>
      %r2, %q1 = qtensor.extract %r1[%one] : tensor<2x!qco.qubit>
      %m1, %v1 = qco.measure %q1 : !qco.qubit
      %r3 = qtensor.insert %m1 into %r2[%one] : tensor<2x!qco.qubit>
      qtensor.dealloc %r3 : tensor<2x!qco.qubit>
      %bits = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<2>
      cbit.store %v0, %bits[%zero] : !cbit.reg<2>
      cbit.store %v1, %bits[%one] : !cbit.reg<2>
      return %bits : !cbit.reg<2>
    }
  })mlir";
  for (bool physical : {false, true}) {
    SCOPED_TRACE(physical);
    auto input = source;
    if (physical) {
      const std::string allocation =
          "%reg = qtensor.alloc(%two) : tensor<2x!qco.qubit>";
      input.replace(
          input.find(allocation), allocation.size(),
          "%p0 = qco.static 0 : !qco.qubit\n"
          "%p1 = qco.static 1 : !qco.qubit\n"
          "%flipped = qco.x %p0 : !qco.qubit\n"
          "%reg = qtensor.from_elements %flipped, %p1 : tensor<2x!qco.qubit>");
    }
    auto moduleOp = parseSourceString<ModuleOp>(input, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    for (unsigned round = 0; round < 2; ++round) {
      ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      auto helper = moduleOp->lookupSymbol<func::FuncOp>("exchange");
      EXPECT_EQ(llvm::range_size(helper.getOps<memref::LoadOp>()), 2U);
      EXPECT_TRUE(helper.getOps<memref::StoreOp>().empty());
      ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));
      ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
      EXPECT_FALSE(helper.getOps<qco::SWAPOp>().empty());
      auto counts = qco::sample(mlir::mqt::getEntryPoint(*moduleOp), 8, 17);
      ASSERT_TRUE(succeeded(counts));
      ASSERT_EQ(counts->size(), 1U);
      EXPECT_EQ(counts->at(physical ? "00" : "10"), 8U);
    }
  }
}

TEST_F(QCToQCORegressionTest, ConvertsOwnedReferenceBufferWithDynamicAccess) {
  context.getOrLoadDialect<cbit::CBitDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(
      R"mlir(module attributes {mqt.target_env = #mqt.target_env<
      compilation_target = #mqt.compilation_target<sites = [],
          connectivity = all_to_all, couplings = [], native_operations = unrestricted,
          operations = [], gate_set = unit>,
      payload_specification = #mqt.payload_spec<format = <id = "openqasm",
          version = "3.0", profile = "", encoding = text>, capabilities = [],
          optional_capabilities_known = false>>} {
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %idle = qc.alloc : !qc.qubit
      %q0 = qc.alloc : !qc.qubit
      %q1 = qc.alloc : !qc.qubit
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      scf.for %i = %zero to %one step %one {
        qc.x %q1 : !qc.qubit
      }
      %reg = memref.alloca() : memref<2x!qc.qubit>
      memref.store %q0, %reg[%zero] : memref<2x!qc.qubit>
      memref.store %q1, %reg[%one] : memref<2x!qc.qubit>
      scf.for %i = %zero to %two step %one {
        %q = memref.load %reg[%i] : memref<2x!qc.qubit>
        qc.x %q : !qc.qubit
      }
      %loaded = memref.load %reg[%one] : memref<2x!qc.qubit>
      %value = qc.measure %loaded : !qc.qubit -> i1
      %bits = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<1>
      cbit.store %value, %bits[%zero] : !cbit.reg<1>
      qc.dealloc %loaded : !qc.qubit
      qc.dealloc %q0 : !qc.qubit
      qc.dealloc %idle : !qc.qubit
      return %bits : !cbit.reg<1>
    }
  })mlir",
      &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  auto function = mlir::mqt::getEntryPoint(*moduleOp);
  EXPECT_EQ(llvm::range_size(function.getOps<qco::AllocOp>()), 3);
  EXPECT_TRUE(function.getOps<qco::StaticOp>().empty());
  auto counts = qco::sample(function, 8, 17);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->at("0"), 8U);
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  function = mlir::mqt::getEntryPoint(*moduleOp);
  EXPECT_EQ(llvm::range_size(function.getOps<qc::AllocOp>()), 3);
  EXPECT_EQ(llvm::range_size(function.getOps<qc::DeallocOp>()), 3);
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
}

TEST_F(QCToQCORegressionTest,
       RoundTripsPhysicalReferencesAcrossIdentityStores) {
  context.getOrLoadDialect<cbit::CBitDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @flip(%reg: memref<1x!qc.qubit>) {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      scf.for %i = %zero to %one step %one {
        %q = memref.load %reg[%i] : memref<1x!qc.qubit>
        qc.x %q : !qc.qubit
        memref.store %q, %reg[%i] : memref<1x!qc.qubit>
      }
      return
    }
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %reg = memref.alloca() : memref<1x!qc.qubit>
      %q = qc.static 0 : !qc.qubit
      %zero = arith.constant 0 : index
      memref.store %q, %reg[%zero] : memref<1x!qc.qubit>
      %loaded = memref.load %reg[%zero] : memref<1x!qc.qubit>
      qc.x %loaded : !qc.qubit
      memref.store %q, %reg[%zero] : memref<1x!qc.qubit>
      func.call @flip(%reg) : (memref<1x!qc.qubit>) -> ()
      qc.x %loaded : !qc.qubit
      memref.store %loaded, %reg[%zero] : memref<1x!qc.qubit>
      %value = qc.measure %loaded : !qc.qubit -> i1
      qc.dealloc %loaded : !qc.qubit
      %bits = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<1>
      cbit.store %value, %bits[%zero] : !cbit.reg<1>
      return %bits : !cbit.reg<1>
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  for (unsigned round = 0; round < 2; ++round) {
    ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    auto counts = qco::sample(mlir::mqt::getEntryPoint(*moduleOp), 8, 17);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->at("1"), 8U);
    ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));
  }
}

TEST_F(QCToQCORegressionTest,
       RoundTripsReferencesAcrossHelpersAndIdentityStores) {
  context.getOrLoadDialect<cbit::CBitDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @exchange(%a: memref<2x!qc.qubit>, %b: memref<1x!qc.qubit>, %i: index) {
      %zero = arith.constant 0 : index
      %left = memref.load %a[%i] : memref<2x!qc.qubit>
      %right = memref.load %b[%zero] : memref<1x!qc.qubit>
      qc.swap %left, %right : !qc.qubit, !qc.qubit
      memref.store %left, %a[%i] : memref<2x!qc.qubit>
      memref.store %right, %b[%zero] : memref<1x!qc.qubit>
      return
    }
    func.func private @helper(%a: memref<2x!qc.qubit>, %b: memref<1x!qc.qubit>) {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      scf.for %i = %zero to %one step %one {
        func.call @exchange(%a, %b, %i) : (memref<2x!qc.qubit>, memref<1x!qc.qubit>, index) -> ()
      }
      return
    }
    func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
      %a = memref.alloc() : memref<2x!qc.qubit>
      %b = memref.alloc() : memref<1x!qc.qubit>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %left = memref.load %a[%zero] : memref<2x!qc.qubit>
      qc.x %left : !qc.qubit
      memref.store %left, %a[%zero] : memref<2x!qc.qubit>
      func.call @helper(%a, %b) : (memref<2x!qc.qubit>, memref<1x!qc.qubit>) -> ()
      /// The original reference remains valid across the register helper.
      qc.x %left : !qc.qubit
      %other = memref.load %a[%one] : memref<2x!qc.qubit>
      memref.store %other, %a[%one] : memref<2x!qc.qubit>
      memref.store %other, %a[%one] : memref<2x!qc.qubit>
      %true = arith.constant true
      scf.if %true { memref.store %other, %a[%one] : memref<2x!qc.qubit> }
      qc.x %other : !qc.qubit
      %q0 = memref.load %a[%zero] : memref<2x!qc.qubit>
      %v0 = qc.measure %q0 : !qc.qubit -> i1
      memref.store %q0, %a[%zero] : memref<2x!qc.qubit>
      %q1 = memref.load %a[%one] : memref<2x!qc.qubit>
      %v1 = qc.measure %q1 : !qc.qubit -> i1
      memref.store %q1, %a[%one] : memref<2x!qc.qubit>
      %q2 = memref.load %b[%zero] : memref<1x!qc.qubit>
      %v2 = qc.measure %q2 : !qc.qubit -> i1
      memref.store %q2, %b[%zero] : memref<1x!qc.qubit>
      %bits = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<3>
      cbit.store %v0, %bits[%zero] : !cbit.reg<3>
      cbit.store %v1, %bits[%one] : !cbit.reg<3>
      cbit.store %v2, %bits[%two] : !cbit.reg<3>
      memref.dealloc %a : memref<2x!qc.qubit>
      // The second register lives until the program returns.
      return %bits : !cbit.reg<3>
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  for (unsigned round = 0; round < 3; ++round) {
    ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));
    ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    auto counts = qco::sample(mlir::mqt::getEntryPoint(*moduleOp), 8, 17);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->at("111"), 8U);
    ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
  }
}

TEST_F(QCToQCORegressionTest,
       RejectsUnsupportedReferenceStoresBeforeRewriting) {
  constexpr auto bodies = std::to_array<llvm::StringLiteral>({
      "qc.dealloc %q : !qc.qubit",
      "qc.dealloc %q : !qc.qubit\n"
      "memref.store %q, %reg[%zero] : memref<1x!qc.qubit>",
      "%other = memref.alloc() : memref<1x!qc.qubit>\n"
      "memref.store %q, %other[%zero] : memref<1x!qc.qubit>",
      "%replacement = qc.alloc : !qc.qubit\n"
      "memref.store %replacement, %reg[%zero] : memref<1x!qc.qubit>",
  });
  for (auto body : bodies) {
    SCOPED_TRACE(body.str());
    const auto source = std::string(R"mlir(module {
      func.func private @helper(memref<1x!qc.qubit>)
      func.func @main() attributes {mqt.entry_point} {
        %reg = memref.alloc() : memref<1x!qc.qubit>
        %zero = arith.constant 0 : index
        %q = memref.load %reg[%zero] : memref<1x!qc.qubit>
    )mlir") + body.str() +
                        "\n return } }";
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    ScopedDiagnosticHandler handler(&context,
                                    [](Diagnostic&) { return success(); });
    EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
        moduleOp->getOperation(), original->getOperation(),
        OperationEquivalence::Flags::None));
  }
}

TEST_F(QCToQCORegressionTest, RejectsInvalidPhysicalReferenceBuffers) {
  for (const auto* stores : {
           "memref.store %q0, %reg[%zero] : memref<2x!qc.qubit>",
           "memref.store %q0, %reg[%zero] : memref<2x!qc.qubit>\n"
           "memref.store %q1, %reg[%zero] : memref<2x!qc.qubit>",
           "memref.store %q0, %reg[%zero] : memref<2x!qc.qubit>\n"
           "memref.store %q0, %reg[%one] : memref<2x!qc.qubit>",
           "memref.store %q0, %reg[%zero] : memref<2x!qc.qubit>\n"
           "memref.store %q1, %reg[%one] : memref<2x!qc.qubit>\n"
           "memref.store %q1, %reg[%zero] : memref<2x!qc.qubit>",
           "memref.store %q0, %reg[%zero] : memref<2x!qc.qubit>\n"
           "memref.store %q1, %reg[%one] : memref<2x!qc.qubit>\n"
           "%other = memref.load %reg[%one] : memref<2x!qc.qubit>\n"
           "memref.store %other, %reg[%zero] : memref<2x!qc.qubit>",
           "%early = memref.load %reg[%zero] : memref<2x!qc.qubit>\n"
           "qc.x %early : !qc.qubit\n"
           "memref.store %q0, %reg[%zero] : memref<2x!qc.qubit>\n"
           "memref.store %q1, %reg[%one] : memref<2x!qc.qubit>",
       }) {
    SCOPED_TRACE(stores);
    const auto source = std::string(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %reg = memref.alloca() : memref<2x!qc.qubit>
        %q0 = qc.static 0 : !qc.qubit
        %q1 = qc.static 1 : !qc.qubit
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
    )mlir") + stores + "\n return } }";
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    ScopedDiagnosticHandler handler(&context,
                                    [](Diagnostic&) { return success(); });
    EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
        moduleOp->getOperation(), original->getOperation(),
        OperationEquivalence::Flags::None));
  }
}

TEST_F(QCToQCORegressionTest, RejectsBorrowedRegisterAliasingBeforeRewriting) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      R"mlir(module {
        func.func private @helper(%reg: memref<2x!qc.qubit>) {
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %left = memref.load %reg[%zero] : memref<2x!qc.qubit>
          memref.store %left, %reg[%one] : memref<2x!qc.qubit>
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @helper(memref<2x!qc.qubit>, memref<2x!qc.qubit>)
        func.func @main() {
          %reg = memref.alloc() : memref<2x!qc.qubit>
          func.call @helper(%reg, %reg) : (memref<2x!qc.qubit>, memref<2x!qc.qubit>) -> ()
          memref.dealloc %reg : memref<2x!qc.qubit>
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @helper(memref<2x!qc.qubit>, !qc.qubit)
        func.func @main() {
          %reg = memref.alloc() : memref<2x!qc.qubit>
          %c0 = arith.constant 0 : index
          %q = memref.load %reg[%c0] : memref<2x!qc.qubit>
          func.call @helper(%reg, %q) : (memref<2x!qc.qubit>, !qc.qubit) -> ()
          memref.dealloc %reg : memref<2x!qc.qubit>
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @helper(%reg: memref<2x!qc.qubit>) {
          memref.dealloc %reg : memref<2x!qc.qubit>
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @helper(%reg: memref<?x!qc.qubit>) {
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @helper(%reg: memref<2x!qc.qubit, "device">) {
          return
        }
      })mlir",
  });
  for (auto source : sources) {
    SCOPED_TRACE(source.str());
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    ScopedDiagnosticHandler handler(&context,
                                    [](Diagnostic&) { return success(); });
    EXPECT_TRUE(failed(runQCToQCOConversion(*moduleOp)));
    EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
        moduleOp->getOperation(), original->getOperation(),
        OperationEquivalence::Flags::None));
  }
}

TEST_F(QCToQCORegressionTest, RoundTripsConstantExtentWithDynamicTensorShape) {
  constexpr llvm::StringLiteral source = R"mlir(
module attributes {mqt.target_env = #mqt.target_env<
    compilation_target = #mqt.compilation_target<sites = [],
        connectivity = all_to_all, couplings = [],
        native_operations = unrestricted, operations = [], gate_set = unit>,
    payload_specification = #mqt.payload_spec<
        format = <id = "openqasm", version = "3.0", profile = "", encoding = text>,
        capabilities = [], optional_capabilities_known = false>>} {
  func.func @main(%index: index) attributes {mqt.entry_point} {
    %size = arith.constant 4 : index
    %reg = qtensor.alloc(%size) : tensor<?x!qco.qubit>
    %rest, %qubit = qtensor.extract %reg[%index] : tensor<?x!qco.qubit>
    %updated = qco.x %qubit : !qco.qubit
    %full = qtensor.insert %updated into %rest[%index] : tensor<?x!qco.qubit>
    qtensor.dealloc %full : tensor<?x!qco.qubit>
    return
  }
}
)mlir";
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQCOConversion(*moduleOp)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCOToQCConversion(*moduleOp)));
  size_t allocations = 0;
  size_t releases = 0;
  moduleOp->walk([&](qc::AllocOp) { ++allocations; });
  moduleOp->walk([&](qc::DeallocOp) { ++releases; });
  EXPECT_EQ(allocations, 4);
  EXPECT_EQ(releases, 4);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}
