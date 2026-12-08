/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "TestCaseUtils.h"
#include "qc_programs.h"
#include "qco_programs.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/raw_ostream.h"

#include <array>
#include <string>
#include <tuple>

using namespace mlir;

namespace {

class QCQCORoundTripTest : public testing::Test {
protected:
  MLIRContext context;

  QCQCORoundTripTest() {
    DialectRegistry registry;
    registry
        .insert<cbit::CBitDialect, ::mlir::mqt::MQTDialect, qc::QCDialect,
                qco::QCODialect, qtensor::QTensorDialect, arith::ArithDialect,
                func::FuncDialect, memref::MemRefDialect, scf::SCFDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  [[nodiscard]] LogicalResult runRoundTrip(ModuleOp moduleOp) {
    PassManager pm(&context);
    pm.addPass(createQCToQCO());
    pm.addPass(createQCOToQC());
    return pm.run(moduleOp);
  }

  [[nodiscard]] LogicalResult runReverseRoundTrip(ModuleOp moduleOp) {
    PassManager pm(&context);
    pm.addPass(createQCOToQC());
    pm.addPass(createQCToQCO());
    return pm.run(moduleOp);
  }
};

} // namespace

TEST_F(QCQCORoundTripTest, PreservesSharedMQTMetadata) {
  constexpr StringLiteral source = R"mlir(
module {
  func.func @main(%theta: f64 {mqt.input_name = "theta"})
      attributes {mqt.entry_point, mqt.source_name = "source"} {
    %reg = memref.alloc() {mqt.register_name = "q"}
        : memref<2x!qc.qubit>
    memref.dealloc %reg : memref<2x!qc.qubit>
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runRoundTrip(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  auto function = moduleOp->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(function);
  EXPECT_TRUE(::mlir::mqt::isEntryPoint(function));
  auto sourceName = function->getAttrOfType<StringAttr>(
      ::mlir::mqt::MQTDialect::SourceNameAttrHelper::getNameStr());
  ASSERT_TRUE(sourceName);
  EXPECT_EQ(sourceName.getValue(), "source");
  const auto inputName = function.getArgAttrOfType<StringAttr>(
      0, ::mlir::mqt::MQTDialect::InputNameAttrHelper::getNameStr());
  ASSERT_TRUE(inputName);
  EXPECT_EQ(inputName.getValue(), "theta");

  memref::AllocOp allocation;
  moduleOp->walk([&](memref::AllocOp op) { allocation = op; });
  ASSERT_TRUE(allocation);
  const auto registerName = allocation->getAttrOfType<StringAttr>(
      ::mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr());
  ASSERT_TRUE(registerName);
  EXPECT_EQ(registerName.getValue(), "q");
}

TEST_F(QCQCORoundTripTest, PreservesReusableFunctions) {
  const std::array cases{
      std::tuple{MQT_NAMED_BUILDER(qc::reusableUnitaryFunction),
                 MQT_NAMED_BUILDER(qco::reusableUnitaryFunction), true},
      std::tuple{MQT_NAMED_BUILDER(qc::reusableResetFunction),
                 MQT_NAMED_BUILDER(qco::reusableResetFunction), false},
  };

  for (const auto& [qcBuilder, qcoBuilder, unitary] : cases) {
    SCOPED_TRACE(qcBuilder.name);
    auto qcModule = ::mqt::test::buildMLIRProgram(&context, qcBuilder);
    auto qcoModule = ::mqt::test::buildMLIRProgram(&context, qcoBuilder);
    ASSERT_TRUE(qcModule);
    ASSERT_TRUE(qcoModule);
    ASSERT_TRUE(succeeded(runRoundTrip(*qcModule)));
    ASSERT_TRUE(succeeded(runReverseRoundTrip(*qcoModule)));
    ASSERT_TRUE(succeeded(verify(*qcModule)));
    ASSERT_TRUE(succeeded(verify(*qcoModule)));

    for (ModuleOp moduleOp : {*qcModule, *qcoModule}) {
      size_t unitaryCalls = 0;
      size_t genericCalls = 0;
      moduleOp.walk([&](qc::CallOp) { ++unitaryCalls; });
      moduleOp.walk([&](qco::CallOp) { ++unitaryCalls; });
      moduleOp.walk([&](func::CallOp) { ++genericCalls; });
      EXPECT_EQ(unitaryCalls, unitary ? 1U : 0U);
      EXPECT_EQ(genericCalls, unitary ? 0U : 1U);
    }
  }
}

TEST_F(QCQCORoundTripTest, KeepsHelperAllocationsLocal) {
  constexpr StringLiteral qcSource = R"mlir(
module {
  func.func private @helper(%condition: i1, %q: !qc.qubit) {
    %scratch = qc.alloc : !qc.qubit
    scf.if %condition {
      %zero = arith.constant 0 : index
      %reg = memref.alloc() : memref<1x!qc.qubit>
      %elem = memref.load %reg[%zero] : memref<1x!qc.qubit>
      qc.h %elem : !qc.qubit
      qc.h %scratch : !qc.qubit
      qc.h %q : !qc.qubit
      memref.dealloc %reg : memref<1x!qc.qubit>
    }
    qc.dealloc %scratch : !qc.qubit
    return
  }
  func.func @main(%condition: i1) attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    func.call @helper(%condition, %q) : (i1, !qc.qubit) -> ()
    qc.dealloc %q : !qc.qubit
    return
  }
}
)mlir";
  auto moduleOp = parseSourceString<ModuleOp>(qcSource, &context);
  ASSERT_TRUE(moduleOp);
  auto helper = moduleOp->lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(helper);
  const auto signature = helper.getFunctionType();

  ASSERT_TRUE(succeeded(runRoundTrip(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  // Both allocations stay local to their original blocks.
  helper = moduleOp->lookupSymbol<func::FuncOp>("helper");
  ASSERT_TRUE(helper);
  EXPECT_EQ(helper.getFunctionType(), signature);
  auto* entry = &helper.getBody().front();
  size_t scalars = 0;
  size_t nestedRegisters = 0;
  helper.walk([&](Operation* operation) {
    if (isa<qc::AllocOp>(operation)) {
      EXPECT_EQ(operation->getBlock(), entry);
      ++scalars;
    } else if (isa<memref::AllocOp>(operation)) {
      EXPECT_NE(operation->getBlock(), entry);
      ++nestedRegisters;
    }
  });
  EXPECT_EQ(scalars, 1U);
  EXPECT_EQ(nestedRegisters, 1U);
}

TEST_F(QCQCORoundTripTest, PreservesClassicalRegistersWithoutConversion) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() -> (!cbit.reg<2>, !cbit.reg<1>)
      attributes {mqt.entry_point} {
    %c0 = arith.constant 0 : index
    %zero = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "zero"} : !cbit.reg<2>
    %undefined = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "undefined"} : !cbit.reg<1>
    %q = qc.alloc : !qc.qubit
    %measurement = qc.measure %q : !qc.qubit -> i1
    cbit.store %measurement, %zero[%c0] : !cbit.reg<2>
    %loaded = cbit.load %zero[%c0] : !cbit.reg<2>
    cbit.store %loaded, %undefined[%c0] : !cbit.reg<1>
    qc.dealloc %q : !qc.qubit
    return %zero, %undefined : !cbit.reg<2>, !cbit.reg<1>
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runRoundTrip(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  SmallVector<cbit::AllocOp> allocations;
  SmallVector<cbit::LoadOp> loads;
  SmallVector<cbit::StoreOp> stores;
  moduleOp->walk([&](cbit::AllocOp op) { allocations.push_back(op); });
  moduleOp->walk([&](cbit::LoadOp op) { loads.push_back(op); });
  moduleOp->walk([&](cbit::StoreOp op) { stores.push_back(op); });
  ASSERT_EQ(allocations.size(), 2);
  ASSERT_EQ(loads.size(), 1);
  ASSERT_EQ(stores.size(), 2);
  EXPECT_EQ(allocations[0].getInitialization(), cbit::Initialization::Zero);
  EXPECT_EQ(
      allocations[0]
          ->getAttrOfType<StringAttr>(
              ::mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())
          .getValue(),
      "zero");
  EXPECT_EQ(allocations[1].getInitialization(),
            cbit::Initialization::Undefined);
  EXPECT_EQ(
      allocations[1]
          ->getAttrOfType<StringAttr>(
              ::mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())
          .getValue(),
      "undefined");
  EXPECT_EQ(loads.front().getReg(), allocations.front().getResult());
  EXPECT_EQ(stores.front().getReg(), allocations.front().getResult());
  EXPECT_EQ(stores.back().getReg(), allocations.back().getResult());

  auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
  auto returnOp = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  EXPECT_EQ(returnOp.getOperand(0), allocations[0].getResult());
  EXPECT_EQ(returnOp.getOperand(1), allocations[1].getResult());
}

TEST_F(QCQCORoundTripTest, PreservesDenseUnitaryMatrixAndQubitArity) {
  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main() attributes {mqt.entry_point} {
    %q0 = qc.alloc : !qc.qubit
    %q1 = qc.alloc : !qc.qubit
    qc.unitary dense<[
        [(1.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0)],
        [(0.0,0.0), (0.0,0.0), (1.0,0.0), (0.0,0.0)],
        [(0.0,0.0), (1.0,0.0), (0.0,0.0), (0.0,0.0)],
        [(0.0,0.0), (0.0,0.0), (0.0,0.0), (1.0,0.0)]]>
        : tensor<4x4xcomplex<f64>> %q0, %q1 : !qc.qubit, !qc.qubit
    qc.dealloc %q0 : !qc.qubit
    qc.dealloc %q1 : !qc.qubit
    return
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  ElementsAttr originalMatrix;
  moduleOp->walk(
      [&](qc::UnitaryOp unitary) { originalMatrix = unitary.getMatrix(); });
  ASSERT_TRUE(originalMatrix);

  std::string serialized;
  llvm::raw_string_ostream stream(serialized);
  moduleOp->print(stream);
  stream.flush();
  auto reparsed = parseSourceString<ModuleOp>(serialized, &context);
  ASSERT_TRUE(reparsed);
  ASSERT_TRUE(succeeded(verify(*reparsed)));
  qc::UnitaryOp reparsedUnitary;
  reparsed->walk([&](qc::UnitaryOp candidate) { reparsedUnitary = candidate; });
  ASSERT_TRUE(reparsedUnitary);
  EXPECT_EQ(reparsedUnitary.getQubits().size(), 2U);
  EXPECT_EQ(reparsedUnitary.getMatrix(), originalMatrix);

  ASSERT_TRUE(succeeded(runRoundTrip(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  qc::UnitaryOp unitary;
  moduleOp->walk([&](qc::UnitaryOp candidate) { unitary = candidate; });
  ASSERT_TRUE(unitary);
  EXPECT_EQ(unitary.getQubits().size(), 2U);
  EXPECT_EQ(unitary.getMatrix(), originalMatrix);
}
