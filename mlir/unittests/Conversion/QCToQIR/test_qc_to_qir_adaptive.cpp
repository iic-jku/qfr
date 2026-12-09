/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Conversion/QCToQIR/QCToQIR.h"
#include "mqt/Conversion/QCToQIR/QIRCommon.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"

#include "Conversion/QCToQIR/QIRConversionCases.h"
#include "TestCaseUtils.h"
#include "qc_programs.h"
#include "qir_programs.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mlir;

namespace {

using ::mqt::test::expectConversionFailure;
using ::mqt::test::QIRConversionCase;

class QCToQIRAdaptiveNativeTest : public testing::Test {
protected:
  MLIRContext context{MLIRContext::Threading::DISABLED};

  void SetUp() override {
    context.loadDialect<qc::QCDialect, cbit::CBitDialect, arith::ArithDialect,
                        func::FuncDialect, LLVM::LLVMDialect,
                        memref::MemRefDialect, scf::SCFDialect,
                        cf::ControlFlowDialect, math::MathDialect,
                        tensor::TensorDialect>();
  }
};

using QCToQIRAdaptiveTest = ::mqt::test::QIRConversionTest;

} // namespace

static LogicalResult runQCToQIRAdaptiveConversion(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(mlir::mqt::createUnrollModifiers());
  pm.addPass(createQCToQIR({.profile = QIRProfile::Adaptive}));
  return pm.run(moduleOp);
}

static LogicalResult runQCToQIRAdaptiveConversionSimple(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(createQCToQIR({.profile = QIRProfile::Adaptive}));
  return pm.run(moduleOp);
}

TEST_F(QCToQIRAdaptiveNativeTest, ChecksAttachedTargetRequirements) {
  context.loadDialect<mlir::mqt::MQTDialect>();
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  for (const auto& [maximum, integers, diagnostic] : {
           std::tuple{2U, true, "scf.for"},
           std::tuple{3U, true, ""},
           std::tuple{3U, false, "qir.int-computations"},
       }) {
    SCOPED_TRACE(diagnostic);
    auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %three = arith.constant 3 : index
        %q = qc.static 0 : !qc.qubit
        scf.for %i = %zero to %three step %one {
          qc.h %q : !qc.qubit
        }
        return
      }
    })mlir",
                                                &context);
    ASSERT_TRUE(moduleOp);
    std::vector<ProgramCapability> capabilities{
        {
            .id = ProgramCapability::COUNTED_ITERATION.str(),
            .constraints = {{.id = "max-iteration-count", .value = maximum}},
        },
    };
    if (integers) {
      capabilities.push_back({.id = "qir.int-computations"});
    }
    const auto payload = llvm::cantFail(PayloadSpecification::create(
        {.id = "qir", .version = "2.1", .profile = "adaptive"},
        std::move(capabilities)));
    attachTargetEnvironment(*moduleOp, TargetEnvironment(target, payload));
    if (!StringRef(diagnostic).empty()) {
      expectConversionFailure(*moduleOp, diagnostic,
                              runQCToQIRAdaptiveConversionSimple);
    } else {
      ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
      EXPECT_TRUE(succeeded(verify(*moduleOp)));
    }
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, ChecksAttachedSwitchBounds) {
  context.loadDialect<mlir::mqt::MQTDialect>();
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  for (const auto& [maximum, branching] : {
           std::tuple{1U, false},
           std::tuple{2U, false},
           std::tuple{1U, true},
       }) {
    SCOPED_TRACE(maximum);
    SCOPED_TRACE(branching);
    auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %q = qc.static 0 : !qc.qubit
        %bit = qc.measure %q : !qc.qubit -> i1
        %index = arith.index_castui %bit : i1 to index
        scf.index_switch %index
        case 0 {
          qc.x %q : !qc.qubit
          scf.yield
        }
        case 1 {
          qc.h %q : !qc.qubit
          scf.yield
        }
        default {
          qc.z %q : !qc.qubit
          scf.yield
        }
        return
      }
    })mlir",
                                                &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    std::vector<ProgramCapability> capabilities{
        {
            .id = ProgramCapability::MULTIWAY_BRANCHING.str(),
            .constraints = {{.id = "max-case-count", .value = maximum}},
        },
        {.id = "qir.int-computations"},
    };
    if (branching) {
      capabilities.push_back(
          {.id = ProgramCapability::FORWARD_BRANCHING.str()});
    }
    const auto payload = llvm::cantFail(PayloadSpecification::create(
        {.id = "qir", .version = "2.1", .profile = "adaptive"},
        std::move(capabilities)));
    attachTargetEnvironment(*moduleOp, TargetEnvironment(target, payload));
    if (maximum == 1U && !branching) {
      expectConversionFailure(*moduleOp, "scf.index_switch",
                              runQCToQIRAdaptiveConversionSimple);
      continue;
    }
    ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    bool hasSwitch = false;
    moduleOp->walk([&](LLVM::SwitchOp) { hasSwitch = true; });
    EXPECT_EQ(hasSwitch, maximum == 2U);
    bool hasBranch = false;
    moduleOp->walk([&](LLVM::CondBrOp) { hasBranch = true; });
    EXPECT_EQ(hasBranch, branching);
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, LowersConstantTensorWithRuntimeIndex) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %angles = arith.constant dense<[0.25, 0.5]> : tensor<2xf64>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %q = qc.alloc : !qc.qubit
      scf.for %index = %zero to %two step %one {
        %angle = tensor.extract %angles[%index] : tensor<2xf64>
        qc.rz(%angle) %q : !qc.qubit
      }
      qc.dealloc %q : !qc.qubit
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  size_t constantTables = 0;
  moduleOp->walk([&](LLVM::GlobalOp global) {
    if (global.getConstant() &&
        isa<LLVM::LLVMArrayType>(global.getGlobalType())) {
      ++constantTables;
    }
  });
  EXPECT_EQ(constantTables, 1);
  bool readsFloat = false;
  moduleOp->walk(
      [&](LLVM::LoadOp load) { readsFloat |= load.getType().isF64(); });
  EXPECT_TRUE(readsFloat);
  moduleOp->walk([&](Operation* operation) {
    EXPECT_NE(operation->getName().getDialectNamespace(), "tensor");
    EXPECT_NE(operation->getName().getDialectNamespace(), "memref");
    EXPECT_NE(operation->getName().getDialectNamespace(), "bufferization");
  });
}

TEST_F(QCToQIRAdaptiveNativeTest, ContiguousCopiesNeedOnlyArrayOperations) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    memref.global "private" constant @source : memref<2x3xf64>
      = dense<[[0.0, 0.25, 0.5], [0.75, 1.0, 1.25]]>
    memref.global "private" constant @scalar : memref<f64> = dense<0.5>
    func.func @main() attributes {mqt.entry_point} {
      %source = memref.get_global @source : memref<2x3xf64>
      %target = memref.alloca() : memref<2x3xf64>
      memref.copy %source, %target : memref<2x3xf64> to memref<2x3xf64>
      %row = memref.subview %source[1, 0][1, 3][1, 1]
        : memref<2x3xf64> to memref<1x3xf64, strided<[3, 1], offset: 3>>
      %first = memref.subview %target[0, 0][1, 3][1, 1]
        : memref<2x3xf64> to memref<1x3xf64, strided<[3, 1]>>
      memref.copy %row, %first
        : memref<1x3xf64, strided<[3, 1], offset: 3>>
        to memref<1x3xf64, strided<[3, 1]>>
      %scalar = memref.get_global @scalar : memref<f64>
      %scalar_target = memref.alloca() : memref<f64>
      memref.copy %scalar, %scalar_target : memref<f64> to memref<f64>
      %empty = memref.alloca() : memref<0x3xf64>
      memref.copy %empty, %empty : memref<0x3xf64> to memref<0x3xf64>
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  SmallVector<uint64_t> copiedElements;
  moduleOp->walk([&](Operation* operation) {
    EXPECT_FALSE(
        (isa<LLVM::MemcpyOp, LLVM::MemmoveOp, LLVM::CondBrOp>(operation)));
    if (auto load = dyn_cast<LLVM::LoadOp>(operation)) {
      auto array = dyn_cast<LLVM::LLVMArrayType>(load.getType());
      ASSERT_TRUE(array);
      EXPECT_TRUE(array.getElementType().isF64());
      copiedElements.push_back(array.getNumElements());
    }
    if (auto function = dyn_cast<LLVM::LLVMFuncOp>(operation)) {
      EXPECT_NE(function.getName(), "memrefCopy");
    }
  });
  EXPECT_EQ(copiedElements, (SmallVector<uint64_t>{6, 3, 1}));
  bool requiresDouble = false;
  moduleOp->walk([&](LLVM::ModuleFlagsOp flags) {
    for (const auto flag :
         flags.getFlags().getAsRange<LLVM::ModuleFlagAttr>()) {
      if (flag.getKey().getValue() == "float_computations") {
        requiresDouble =
            flag.getValue() == Builder(&context).getStrArrayAttr({"double"});
      }
    }
  });
  EXPECT_TRUE(requiresDouble);
}

TEST_F(QCToQIRAdaptiveNativeTest,
       UsesSharedAllocationVerifierForStandalonePass) {
  auto module = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %condition = arith.constant false
      scf.if %condition {
        %q = qc.alloc : !qc.qubit
        qc.dealloc %q : !qc.qubit
      }
      return
    }
  })mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_EQ(context.getLoadedDialect<mlir::mqt::MQTDialect>(), nullptr);
  expectConversionFailure(*module, "dynamic quantum allocations must be",
                          runQCToQIRAdaptiveConversionSimple);
  EXPECT_TRUE(module->lookupSymbol<func::FuncOp>("main"));
}

TEST_F(QCToQIRAdaptiveNativeTest, RejectsExplicitRuntimeAssertions) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %condition = arith.constant false
      cf.assert %condition, "unsupported runtime precondition"
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  expectConversionFailure(*moduleOp, "cf.assert",
                          runQCToQIRAdaptiveConversionSimple);
}

TEST_F(QCToQIRAdaptiveNativeTest,
       RejectsMultipleReturnsBeforeOutputPreparation) {
  auto module = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %bit = qc.measure %q : !qc.qubit -> i1
      cf.cond_br %bit, ^left, ^right
    ^left:
      qc.dealloc %q : !qc.qubit
      return %bit : i1
    ^right:
      qc.dealloc %q : !qc.qubit
      return %bit : i1
    }
  })mlir",
                                            &context);
  ASSERT_TRUE(module);
  expectConversionFailure(*module, "single return",
                          runQCToQIRAdaptiveConversionSimple);
  size_t returns = 0;
  module->walk([&](func::ReturnOp op) {
    ++returns;
    EXPECT_EQ(op.getNumOperands(), 1);
  });
  EXPECT_EQ(returns, 2);
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(QCToQIRAdaptiveNativeTest, PreservesConditionalReleases) {
  auto module = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @condition() -> i1
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %reg = memref.alloc() : memref<1x!qc.qubit>
      %condition = func.call @condition() : () -> i1
      scf.if %condition {
        qc.dealloc %q : !qc.qubit
        memref.dealloc %reg : memref<1x!qc.qubit>
      } else {
        qc.dealloc %q : !qc.qubit
        memref.dealloc %reg : memref<1x!qc.qubit>
      }
      return
    }
  })mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));
  SmallVector<LLVM::CallOp> releases;
  module->walk([&](LLVM::CallOp call) {
    if (call.getCallee() == qir::QIR_QUBIT_RELEASE ||
        call.getCallee() == qir::QIR_QUBIT_ARRAY_RELEASE) {
      releases.push_back(call);
    }
  });
  ASSERT_EQ(releases.size(), 4);
  EXPECT_EQ(releases[0]->getBlock(), releases[1]->getBlock());
  EXPECT_EQ(releases[2]->getBlock(), releases[3]->getBlock());
  EXPECT_NE(releases[0]->getBlock(), releases[2]->getBlock());
  for (auto release : releases) {
    EXPECT_TRUE(isa<LLVM::BrOp>(release->getBlock()->getTerminator()));
  }
}

TEST_F(QCToQIRAdaptiveNativeTest,
       LowersPureOutputIndicesComputedAfterMeasurement) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> !cbit.reg<4> attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %r = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<4>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %four = arith.constant 4 : index
      %three = arith.constant 3 : i32
      scf.for %i = %zero to %four step %one {
        %bit = qc.measure %q : !qc.qubit -> i1
        %i32 = arith.index_cast %i : index to i32
        %reversed = arith.subi %three, %i32 : i32
        %index = arith.index_cast %reversed : i32 to index
        %condition = arith.cmpi slt, %i, %four : index
        %selected = scf.if %condition -> index {
          scf.yield %index : index
        } else {
          scf.yield %zero : index
        }
        cbit.store %bit, %r[%selected] : !cbit.reg<4>
      }
      qc.dealloc %q : !qc.qubit
      return %r : !cbit.reg<4>
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  OwningOpRef<ModuleOp> converted = moduleOp->clone();
  qc::MeasureOp measure;
  cbit::StoreOp store;
  scf::ForOp loop;
  moduleOp->walk([&](qc::MeasureOp op) { measure = op; });
  moduleOp->walk([&](cbit::StoreOp op) { store = op; });
  moduleOp->walk([&](scf::ForOp op) { loop = op; });
  ASSERT_TRUE(measure);
  ASSERT_TRUE(store);
  ASSERT_TRUE(loop);
  auto index = store.getIndex();
  auto* producer = index.getDefiningOp();
  ASSERT_TRUE(producer);
  EXPECT_TRUE(measure->isBeforeInBlock(producer));

  LoweringState state;
  ASSERT_TRUE(succeeded(prepareClassicalResults(*moduleOp, state, true)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  const auto fused = getFusedStores(measure);
  ASSERT_EQ(fused.size(), 1U);
  EXPECT_EQ(fused.front(), store);
  EXPECT_EQ(store.getIndex(), index);
  EXPECT_EQ(measure->getParentOp(), loop.getOperation());
  EXPECT_TRUE(DominanceInfo(*moduleOp).dominates(index, measure));

  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*converted)));
  EXPECT_TRUE(succeeded(verify(*converted)));
  LLVM::CallOp measurementCall;
  converted->walk([&](LLVM::CallOp call) {
    if (call.getCallee() == qir::QIR_MEASURE) {
      measurementCall = call;
    }
  });
  ASSERT_TRUE(measurementCall);
  auto resultLoad =
      measurementCall.getArgOperands()[1].getDefiningOp<LLVM::LoadOp>();
  ASSERT_TRUE(resultLoad);
  auto resultSlot = resultLoad.getAddr().getDefiningOp<LLVM::GEPOp>();
  ASSERT_TRUE(resultSlot);
  ASSERT_EQ(resultSlot.getDynamicIndices().size(), 1U);
  EXPECT_TRUE(isa<BlockArgument>(resultSlot.getDynamicIndices().front()));
  EXPECT_TRUE(converted->lookupSymbol<LLVM::LLVMFuncOp>(
      qir::QIR_RESULT_ARRAY_RECORD_OUTPUT));
  EXPECT_FALSE(
      converted->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_BOOL_RECORD_OUTPUT));
}

TEST_F(QCToQIRAdaptiveNativeTest,
       KeepsOutputIndexComputationsAfterMeasurements) {
  for (const auto* definition : {
           "%index = arith.index_cast %bit : i1 to index\n",
           "%old = cbit.load %scratch[%zero] : !cbit.reg<2>\n"
           "%index = arith.index_cast %old : i1 to index\n",
           "%index = func.call @index() : () -> index\n",
           "%index = arith.divui %one, %divisor : index\n",
           "%index = scf.if %condition -> index {\n"
           "  qc.x %q : !qc.qubit\n"
           "  scf.yield %zero : index\n"
           "} else { scf.yield %one : index }\n",
       }) {
    SCOPED_TRACE(definition);
    auto source = std::string(R"mlir(module {
      func.func private @index() -> index
      func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
        %q = qc.alloc : !qc.qubit
        %r = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<2>
        %scratch = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
        %zero = arith.constant 0 : index
        %zero_i32 = arith.constant 0 : i32
        %one = arith.constant 1 : index
        %condition = arith.constant false
        %divisor = func.call @index() : () -> index
        %first = qc.measure %q : !qc.qubit -> i1
        %first_index = arith.index_cast %zero_i32 : i32 to index
        cbit.store %first, %r[%first_index] : !cbit.reg<2>
        %bit = qc.measure %q : !qc.qubit -> i1
    )mlir") + definition +
                  R"mlir(
        cbit.store %bit, %r[%index] : !cbit.reg<2>
        qc.dealloc %q : !qc.qubit
        return %r : !cbit.reg<2>
      }
    })mlir";
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    qc::MeasureOp measurement;
    cbit::StoreOp store;
    moduleOp->walk([&](qc::MeasureOp op) { measurement = op; });
    moduleOp->walk([&](cbit::StoreOp op) { store = op; });
    auto index = store.getIndex();
    LoweringState state;
    ASSERT_TRUE(succeeded(prepareClassicalResults(*moduleOp, state, true)));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(getFusedStores(measurement).empty());
    EXPECT_EQ(store.getIndex(), index);
    EXPECT_TRUE(measurement->isBeforeInBlock(index.getDefiningOp()));
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, AssignsStaticResultIdsToArrays) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  SmallVector<Value> registers;
  for (int64_t width : {1, 2}) {
    auto reg = builder.allocClassicalBitRegister(width);
    for (int64_t index = 0; index < width; ++index) {
      builder.measure(builder.allocQubit(), reg, index);
    }
    registers.push_back(reg);
  }

  auto moduleOp = builder.finalize(registers);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  DenseSet<int64_t> results;
  moduleOp->walk([&](LLVM::StoreOp store) {
    if (store->hasAttr(qir::QIR_RESULT_STORE_ATTR)) {
      auto pointer = store.getValue().getDefiningOp<LLVM::IntToPtrOp>();
      ASSERT_TRUE(pointer);
      const auto index = getConstantIntValue(pointer.getArg());
      ASSERT_TRUE(index);
      EXPECT_TRUE(results.insert(*index).second);
    }
  });
  EXPECT_EQ(results, (DenseSet<int64_t>{0, 1, 2}));
  moduleOp->walk([&](LLVM::CallOp call) {
    EXPECT_NE(call.getCallee(), qir::QIR_RESULT_ARRAY_ALLOC);
    EXPECT_NE(call.getCallee(), qir::QIR_RESULT_ARRAY_RELEASE);
  });

  auto main = moduleOp->lookupSymbol<LLVM::LLVMFuncOp>("main");
  EXPECT_TRUE(llvm::is_contained(
      main.getPassthroughAttr(),
      builder.getStrArrayAttr({"required_num_results", "3"})));
}

TEST_F(QCToQIRAdaptiveNativeTest, PreservesEntryBlockQubitAllocations) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @condition() -> i1
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.alloc : !qc.qubit
      %c = func.call @condition() : () -> i1
      scf.if %c {
        qc.x %q : !qc.qubit
      }
      %reg = memref.alloc() : memref<1x!qc.qubit>
      %c0 = arith.constant 0 : index
      %slot = memref.load %reg[%c0] : memref<1x!qc.qubit>
      qc.x %slot : !qc.qubit
      cf.br ^release(%q : !qc.qubit)
    ^release(%forwarded: !qc.qubit):
      qc.dealloc %forwarded : !qc.qubit
      memref.dealloc %reg : memref<1x!qc.qubit>
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST_F(QCToQIRAdaptiveNativeTest, RejectsForwardedQuantumRegisterHandles) {
  for (const auto* forwarding : {
           R"mlir(cf.br ^join(%buffer : memref<1x!qc.qubit>)
           ^join(%choice: memref<1x!qc.qubit>):)mlir",
           R"mlir(%choice = scf.if %cond -> memref<1x!qc.qubit> {
             scf.yield %buffer : memref<1x!qc.qubit>
           } else {
             scf.yield %buffer : memref<1x!qc.qubit>
           })mlir",
           R"mlir(%choice = arith.select %cond, %buffer, %buffer
             : memref<1x!qc.qubit>)mlir",
       }) {
    SCOPED_TRACE(forwarding);
    const std::string source = R"mlir(module {
      func.func private @condition() -> i1
      func.func @main() attributes {mqt.entry_point} {
        %cond = func.call @condition() : () -> i1
        %index = arith.constant 0 : index
        %q = qc.alloc : !qc.qubit
        %buffer = memref.alloca() : memref<1x!qc.qubit>
        memref.store %q, %buffer[%index] : memref<1x!qc.qubit>
    )mlir" + std::string(forwarding) +
                               R"mlir(
        %loaded = memref.load %choice[%index] : memref<1x!qc.qubit>
        qc.h %loaded : !qc.qubit
        return
      }
    })mlir";
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(moduleOp);
    expectConversionFailure(*moduleOp,
                            "does not support selecting or forwarding quantum "
                            "register handles",
                            runQCToQIRAdaptiveConversionSimple);
  }
}

TEST_F(QCToQIRAdaptiveNativeTest,
       NormalizesFactorableControlledGlobalPhaseBeforeLowering) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto control = builder.allocQubit();
  auto target = builder.allocQubit();
  builder.ctrl(control, target, [&](Value targetArg) {
    builder.x(targetArg);
    builder.gphase(0.317);
  });
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(runQCToQIRAdaptiveConversion(*moduleOp)));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST_F(QCToQIRAdaptiveNativeTest, LowersPopulationCountThroughMathToLLVM) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto value = LLVM::UndefOp::create(builder, builder.getIntegerType(5));
  auto count = math::CtPopOp::create(builder, value);
  auto angle = arith::UIToFPOp::create(builder, builder.getF64Type(), count);
  builder.rx(angle, builder.allocQubit());
  auto module = builder.finalize();
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));

  bool retainsMathPopulationCount = false;
  bool hasLLVMPopulationCount = false;
  module->walk([&](Operation* operation) {
    retainsMathPopulationCount |= isa<math::CtPopOp>(operation);
    hasLLVMPopulationCount |= isa<LLVM::CtPopOp>(operation);
  });
  EXPECT_FALSE(retainsMathPopulationCount);
  EXPECT_TRUE(hasLLVMPopulationCount);
}

TEST_F(QCToQIRAdaptiveNativeTest, LowersUnreturnedClassicalControlRegister) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto q = builder.allocQubit();
  auto c = builder.allocClassicalBitRegister(1);
  builder.measure(q, c, 0);
  builder.scfIf(c, 0, [&] { builder.x(q); });
  auto module = builder.finalize();
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversion(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));

  EXPECT_FALSE(
      module->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_RESULT_ARRAY_ALLOC));
  EXPECT_TRUE(module->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_READ_RESULT));
  EXPECT_FALSE(module->lookupSymbol<LLVM::LLVMFuncOp>(
      qir::QIR_RESULT_ARRAY_RECORD_OUTPUT));
}

TEST_F(QCToQIRAdaptiveNativeTest,
       LowersZeroInitializedClassicalControlRegister) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto q = builder.allocQubit();
  auto c = builder.allocClassicalBitRegister(1);
  builder.scfIf(c, 0, [&] { builder.x(q); });
  auto module = builder.finalize();
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversion(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));

  EXPECT_FALSE(
      module->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_RESULT_ARRAY_ALLOC));
  EXPECT_FALSE(module->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_READ_RESULT));
}

TEST_F(QCToQIRAdaptiveNativeTest, LowersClassicalRegisterComparison) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto q = builder.allocQubit();
  auto c = builder.allocClassicalBitRegister(3);
  builder.measure(q, c, 0);
  auto rhs = builder.getIntegerAttr(builder.getIntegerType(3), 2);
  auto comparison =
      arith::CmpIOp::create(builder, arith::CmpIPredicate::ult,
                            cbit::ReadOp::create(builder, rhs.getType(), c),
                            arith::ConstantOp::create(builder, rhs));
  builder.scfIf(comparison, [&] { builder.x(q); });
  auto module = builder.finalize();
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversion(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));
  bool retainsComparison = false;
  module->walk([&](arith::CmpIOp) { retainsComparison = true; });
  EXPECT_FALSE(retainsComparison);
}

TEST_F(QCToQIRAdaptiveNativeTest, RejectsRegisterCallsAtTheSharedBoundary) {
  const auto sources = {
      R"mlir(module {
        func.func private @callee(!cbit.reg<1>)
        func.func @main() attributes {mqt.entry_point} {
          %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
          func.call @callee(%c) : (!cbit.reg<1>) -> ()
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @callee() -> !cbit.reg<1>
        func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
          %c = func.call @callee() : () -> !cbit.reg<1>
          return %c : !cbit.reg<1>
        }
      })mlir",
      R"mlir(module {
        func.func private @callee(!cbit.reg<1>)
        func.func @main() attributes {mqt.entry_point} {
          %callee = func.constant @callee : (!cbit.reg<1>) -> ()
          %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
          func.call_indirect %callee(%c) : (!cbit.reg<1>) -> ()
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @callee() -> !cbit.reg<1>
        func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
          %callee = func.constant @callee : () -> !cbit.reg<1>
          %c = func.call_indirect %callee() : () -> !cbit.reg<1>
          return %c : !cbit.reg<1>
        }
      })mlir",
  };
  for (const auto* source : sources) {
    SCOPED_TRACE(source);
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    expectConversionFailure(*module, "does not support CBit registers in calls",
                            runQCToQIRAdaptiveConversionSimple);
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, PreservesScalarCalls) {
  auto module = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @callee(i64) -> i64
    func.func @main() attributes {mqt.entry_point} {
      %zero = arith.constant 0 : i64
      %callee = func.constant @callee : (i64) -> i64
      %direct = func.call @callee(%zero) : (i64) -> i64
      %indirect = func.call_indirect %callee(%direct) : (i64) -> i64
      return
    }
  })mlir",
                                            &context);
  ASSERT_TRUE(module);
  EXPECT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(QCToQIRAdaptiveNativeTest,
       RejectsMixedClassicalRegisterRepresentations) {
  for (const auto* forwarding : {
           R"mlir(%selected = scf.if %true -> (!cbit.reg<1>) {
             scf.yield %returned : !cbit.reg<1>
           } else {
             scf.yield %local : !cbit.reg<1>
           })mlir",
           R"mlir(cf.cond_br %true, ^join(%returned : !cbit.reg<1>),
                                   ^join(%local : !cbit.reg<1>)
           ^join(%selected: !cbit.reg<1>):)mlir",
       }) {
    SCOPED_TRACE(forwarding);
    const std::string source = R"mlir(
    module {
      func.func private @consume(i1)
      func.func @main() -> !cbit.reg<1>
          attributes {mqt.entry_point} {
        %true = arith.constant true
        %c0 = arith.constant 0 : index
        %returned = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %local = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %q = qc.static 0 : !qc.qubit
        %m = qc.measure %q : !qc.qubit -> i1
        cbit.store %m, %returned[%c0] : !cbit.reg<1>
    )mlir" + std::string(forwarding) +
                               R"mlir(
        %bit = cbit.load %selected[%c0] : !cbit.reg<1>
        %whole = cbit.read %selected : !cbit.reg<1> -> i1
        %matches_read = cbit.read %selected : !cbit.reg<1> -> i1
        %matches_rhs = arith.constant 0 : i1
        %matches = arith.cmpi eq, %matches_read, %matches_rhs : i1
        cbit.write %true, %selected : i1, !cbit.reg<1>
        %combined = arith.xori %bit, %whole : i1
        %result = arith.xori %combined, %matches : i1
        func.call @consume(%result) : (i1) -> ()
        return %returned : !cbit.reg<1>
      }
    }
  )mlir";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));

    size_t mixedRepresentationDiagnostics = 0;
    const ScopedDiagnosticHandler handler(
        &context, [&](Diagnostic& diagnostic) {
          mixedRepresentationDiagnostics +=
              StringRef(diagnostic.str())
                  .contains("adaptive QIR conversion cannot merge returned and "
                            "local CBit "
                            "registers");
          return success();
        });
    EXPECT_TRUE(failed(runQCToQIRAdaptiveConversionSimple(*module)));
    EXPECT_EQ(mixedRepresentationDiagnostics, 4);
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, LowersReturnedRegisterMerge) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @consume(i1)
      func.func @main() -> (!cbit.reg<1>, !cbit.reg<1>)
          attributes {mqt.entry_point} {
        %true = arith.constant true
        %c0 = arith.constant 0 : index
        %first = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %second = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %q = qc.static 0 : !qc.qubit
        %m0 = qc.measure %q : !qc.qubit -> i1
        cbit.store %m0, %first[%c0] : !cbit.reg<1>
        %m1 = qc.measure %q : !qc.qubit -> i1
        cbit.store %m1, %second[%c0] : !cbit.reg<1>
        %selected = scf.if %true -> (!cbit.reg<1>) {
          scf.yield %first : !cbit.reg<1>
        } else {
          scf.yield %second : !cbit.reg<1>
        }
        %bit = cbit.load %selected[%c0] : !cbit.reg<1>
        %whole = cbit.read %selected : !cbit.reg<1> -> i1
        %matches_read = cbit.read %selected : !cbit.reg<1> -> i1
        %matches_rhs = arith.constant 0 : i1
        %matches = arith.cmpi eq, %matches_read, %matches_rhs : i1
        %combined = arith.xori %bit, %whole : i1
        %result = arith.xori %combined, %matches : i1
        func.call @consume(%result) : (i1) -> ()
        return %first, %second : !cbit.reg<1>, !cbit.reg<1>
      }
    }
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));
  size_t resultReads = 0;
  module->walk([&](LLVM::CallOp call) {
    resultReads += call.getCallee() == qir::QIR_READ_RESULT;
  });
  EXPECT_EQ(resultReads, 3);
}

TEST_F(QCToQIRAdaptiveNativeTest,
       WritesThroughReturnedRegisterMergeWhenEnabled) {
  for (bool writable : {false, true}) {
    SCOPED_TRACE(writable);
    auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() -> (!cbit.reg<1>, !cbit.reg<1>)
          attributes {mqt.entry_point} {
        %true = arith.constant true
        %c0 = arith.constant 0 : index
        %first = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %second = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %q = qc.static 0 : !qc.qubit
        %m0 = qc.measure %q : !qc.qubit -> i1
        cbit.store %m0, %first[%c0] : !cbit.reg<1>
        %m1 = qc.measure %q : !qc.qubit -> i1
        cbit.store %m1, %second[%c0] : !cbit.reg<1>
        %selected = scf.if %true -> (!cbit.reg<1>) {
          scf.yield %first : !cbit.reg<1>
        } else {
          scf.yield %second : !cbit.reg<1>
        }
        cbit.write %true, %selected : i1, !cbit.reg<1>
        return %first, %second : !cbit.reg<1>, !cbit.reg<1>
      }
    }
  )mlir",
                                              &context);
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));

    if (!writable) {
      expectConversionFailure(*module,
                              "does not support non-measurement "
                              "writes to returned CBit registers",
                              runQCToQIRAdaptiveConversionSimple);
      continue;
    }
    context.loadDialect<mlir::mqt::MQTDialect>();
    const auto target = llvm::cantFail(CompilerTarget::create(
        1, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::unrestricted()));
    const auto payload = llvm::cantFail(PayloadSpecification::create(
        {.id = "qir", .version = "2.1", .profile = "adaptive"},
        {{.id = "qir.writable-results"}, {.id = "qir.arrays"}}, true));
    attachTargetEnvironment(*module, TargetEnvironment(target, payload));
    ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
    EXPECT_TRUE(succeeded(verify(*module)));
    EXPECT_TRUE(module->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_WRITE_RESULT));
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, RejectsHelperLocalClassicalResources) {
  for (const auto* body : {
           R"mlir(%zero = arith.constant 0 : index
             %reg = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
             %bit = cbit.load %reg[%zero] : !cbit.reg<1>)mlir",
           R"mlir(%bit = qc.measure %q : !qc.qubit -> i1)mlir",
       }) {
    SCOPED_TRACE(body);
    const std::string source = R"mlir(module {
      func.func private @helper(%q: !qc.qubit) -> i1 attributes {no_inline} {
    )mlir" + std::string(body) +
                               R"mlir(
        return %bit : i1
      }
      func.func @main() attributes {mqt.entry_point} {
        %q = qc.static 0 : !qc.qubit
        %bit = func.call @helper(%q) : (!qc.qubit) -> i1
        return
      }
    })mlir";
    auto module = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(module);
    expectConversionFailure(*module,
                            "QIR conversion requires measurements and "
                            "CBit allocations in the "
                            "entry function",
                            runQCToQIRAdaptiveConversionSimple);
    EXPECT_TRUE(succeeded(verify(*module)));
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, RejectsUnsupportedEntryOutputs) {
  const std::array names{
      "selected register",
      "zero scalar",
      "nonzero scalar",
  };
  for (uint32_t shape = 0; shape < names.size(); ++shape) {
    SCOPED_TRACE(names[shape]);
    qc::QCProgramBuilder builder(&context);
    builder.initialize();
    SmallVector<Value> outputs;
    if (shape == 0) {
      auto first = builder.allocClassicalBitRegister(1);
      auto second = builder.allocClassicalBitRegister(1);
      outputs.push_back(arith::SelectOp::create(
          builder, builder.boolConstant(true), first, second));
    } else {
      outputs.push_back(builder.intConstant(shape == 1 ? 0 : 7));
    }

    auto module = builder.finalize(outputs);
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));
    expectConversionFailure(*module,
                            "QIR entry return supports only direct "
                            "measurements and CBit allocations",
                            runQCToQIRAdaptiveConversionSimple);
    EXPECT_TRUE(succeeded(verify(*module)));
  }
}

TEST_F(QCToQIRAdaptiveNativeTest, PreservesOutputOrderMultiplicityAndLabels) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  SmallVector<Value> registers;
  SmallVector<Value> bits;
  for (StringRef name : {"c", "c_0", "named_result"}) {
    auto qubit = builder.allocQubit();
    auto reg = builder.allocClassicalBitRegister(1, name.str());
    registers.push_back(reg);
    bits.push_back(builder.measure(qubit, reg, 0));
  }
  bits.push_back(builder.measure(builder.allocQubit()));
  SmallVector<Value> outputs{
      registers[2], registers[1], bits[3], bits[0],
      registers[0], bits[1],      bits[3], registers[1],
  };

  auto module = builder.finalize(outputs);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));

  SmallVector<Value> measurements;
  module->walk([&](LLVM::CallOp call) {
    if (call.getCallee() == qir::QIR_MEASURE) {
      measurements.push_back(call.getOperand(1));
    }
  });
  ASSERT_EQ(measurements.size(), 4U);
  SmallVector<Value> recorded;
  SmallVector<size_t> containerPositions;
  DenseSet<StringRef> labels;
  module->walk([&](LLVM::CallOp call) {
    if (call.getCallee() == qir::QIR_RECORD_OUTPUT) {
      recorded.push_back(call.getOperand(0));
    } else if (call.getCallee() == qir::QIR_ARRAY_RECORD_OUTPUT) {
      containerPositions.push_back(recorded.size());
    } else if (call.getCallee() == qir::QIR_RESULT_ARRAY_RECORD_OUTPUT) {
      containerPositions.push_back(recorded.size());
      bool found = false;
      for (auto measurement : measurements) {
        auto load = measurement.getDefiningOp<LLVM::LoadOp>();
        if (load && load.getAddr() == call.getOperand(1)) {
          recorded.push_back(measurement);
          found = true;
          break;
        }
      }
      EXPECT_TRUE(found);
    } else {
      return;
    }
    auto address = call.getOperands().back().getDefiningOp<LLVM::AddressOfOp>();
    ASSERT_TRUE(address);
    auto global = module->lookupSymbol<LLVM::GlobalOp>(address.getGlobalName());
    ASSERT_TRUE(global);
    auto label = global->getAttrOfType<StringAttr>("value");
    ASSERT_TRUE(label);
    EXPECT_TRUE(labels.insert(label.getValue()).second)
        << label.getValue().str();
  });
  EXPECT_EQ(recorded, (SmallVector<Value>{measurements[2], measurements[1],
                                          measurements[3], measurements[0],
                                          measurements[0], measurements[1],
                                          measurements[3], measurements[1]}));
  EXPECT_EQ(containerPositions, (SmallVector<size_t>{0, 1, 4, 7}));
  EXPECT_TRUE(
      module->lookupSymbol<LLVM::GlobalOp>("qir.result_label_named_result"));
  auto main = module->lookupSymbol<LLVM::LLVMFuncOp>("main");
  ASSERT_TRUE(main);
  EXPECT_TRUE(main.getFunctionType().getReturnType().isInteger(64));
  main.walk([&](LLVM::ReturnOp op) {
    ASSERT_EQ(op.getNumOperands(), 1U);
    auto code = op.getOperand(0).getDefiningOp<LLVM::ConstantOp>();
    ASSERT_TRUE(code);
    EXPECT_EQ(cast<IntegerAttr>(code.getValue()).getInt(), 0);
  });
}

TEST_F(QCToQIRAdaptiveNativeTest, MaterializesBooleanOutputsBeforeRecording) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto measured = builder.measure(builder.allocQubit());
  auto first = builder.allocClassicalBitRegister(1);
  auto second = builder.allocClassicalBitRegister(1);
  builder.storeClassicalBit(builder.boolConstant(true), first, 0);
  builder.storeClassicalBit(builder.boolConstant(false), second, 0);
  auto moduleOp =
      builder.finalize({measured, builder.boolConstant(true), first, second});
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  bool recording = false;
  moduleOp->walk([&](Operation* operation) {
    if (auto call = dyn_cast<LLVM::CallOp>(operation);
        call && call.getCallee() &&
        call.getCallee()->ends_with("_record_output")) {
      recording = true;
    }
    if (isa<LLVM::LoadOp>(operation)) {
      EXPECT_FALSE(recording);
    }
  });
  EXPECT_TRUE(recording);
}

TEST_F(QCToQIRAdaptiveNativeTest, PreservesUnmeasuredOutputBitsAsZero) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto partial = builder.allocClassicalBitRegister(2);
  auto full = builder.allocClassicalBitRegister(2);
  auto bit = builder.measure(builder.allocQubit());
  builder.storeClassicalBit(bit, partial, 0);
  builder.measure(builder.allocQubit(), full, 0);
  builder.measure(builder.allocQubit(), full, 1);
  auto selected = arith::SelectOp::create(builder, bit, partial, full);
  auto selectedBit = builder.loadClassicalBit(selected, 1);
  auto module = builder.finalize({partial, full, selectedBit});
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));

  bool zeroInitialized = false;
  module->walk([&](LLVM::StoreOp store) {
    zeroInitialized |=
        isa_and_nonnull<LLVM::ZeroOp>(store.getValue().getDefiningOp()) &&
        isa<LLVM::LLVMArrayType>(store.getValue().getType());
  });
  EXPECT_TRUE(zeroInitialized);
  EXPECT_TRUE(
      module->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_BOOL_RECORD_OUTPUT));
  EXPECT_FALSE(module->lookupSymbol<LLVM::LLVMFuncOp>(
      qir::QIR_RESULT_ARRAY_RECORD_OUTPUT));
}

TEST_F(QCToQIRAdaptiveNativeTest,
       LowersInternalZeroInitializedRegisterStorage) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto c = builder.allocClassicalBitRegister(8192);
  auto first = builder.loadClassicalBit(c, 0);
  builder.storeClassicalBit(first, c, 1);
  auto module = builder.finalize();
  ASSERT_TRUE(module);

  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));

  size_t allocs = 0;
  size_t loads = 0;
  size_t stores = 0;
  size_t initializations = 0;
  module->walk([&](LLVM::AllocaOp) { ++allocs; });
  module->walk([&](LLVM::LoadOp) { ++loads; });
  module->walk([&](LLVM::StoreOp store) {
    if (auto zero = store.getValue().getDefiningOp<LLVM::ZeroOp>()) {
      ++initializations;
      EXPECT_EQ(zero.getType(),
                LLVM::LLVMArrayType::get(IntegerType::get(&context, 1), 8192));
    } else {
      ++stores;
    }
  });
  EXPECT_EQ(allocs, 1);
  EXPECT_EQ(loads, 1);
  EXPECT_EQ(stores, 1);
  EXPECT_EQ(initializations, 1);
}

TEST_F(QCToQIRAdaptiveNativeTest, InitializesLocalRegisterInsideLoop) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @consume(i1)
      func.func @main() attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %false = arith.constant false
        %true = arith.constant true
        %answer = scf.for %i = %c0 to %c2 step %c1
            iter_args(%last = %false) -> i1 {
          %r = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
          %v = cbit.load %r[%c0] : !cbit.reg<1>
          cbit.store %true, %r[%c0] : !cbit.reg<1>
          scf.yield %v : i1
        }
        func.call @consume(%answer) : (i1) -> ()
        return
      }
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  LLVM::StoreOp fill;
  LLVM::LoadOp load;
  moduleOp->walk([&](LLVM::StoreOp op) {
    if (op.getValue().getDefiningOp<LLVM::ZeroOp>()) {
      fill = op;
    }
  });
  moduleOp->walk([&](LLVM::LoadOp op) { load = op; });
  ASSERT_TRUE(fill);
  ASSERT_TRUE(load);
  ASSERT_EQ(fill->getBlock(), load->getBlock());
  EXPECT_TRUE(fill->isBeforeInBlock(load));
  auto main = moduleOp->lookupSymbol<LLVM::LLVMFuncOp>("main");
  ASSERT_TRUE(main);
  EXPECT_NE(fill->getBlock(), &main.getBody().front());
}

TEST_F(QCToQIRAdaptiveNativeTest, SupportsDynamicInternalRegisterIndices) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto c = builder.allocClassicalBitRegister(2);
  auto unknown = LLVM::UndefOp::create(builder, builder.getI64Type());
  auto index = arith::IndexCastOp::create(builder, builder.getIndexType(),
                                          unknown.getResult());
  builder.storeClassicalBit(builder.boolConstant(true), c, index.getResult());
  auto value = builder.loadClassicalBit(c, index.getResult());
  builder.storeClassicalBit(value, c, 0);
  auto module = builder.finalize();
  ASSERT_TRUE(module);

  EXPECT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  EXPECT_TRUE(succeeded(verify(*module)));
}

TEST_F(QCToQIRAdaptiveNativeTest, RecordsComputedStoreAfterMeasurement) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  auto q = builder.allocQubit();
  auto c = builder.allocClassicalBitRegister(1);
  auto first = builder.measure(q, c, 0);
  auto second = builder.measure(q);
  auto output = builder.measure(q);
  auto combined = arith::XOrIOp::create(builder, first, second);
  builder.storeClassicalBit(combined, c, 0);

  auto module = builder.finalize(ValueRange{c, output});
  ASSERT_TRUE(module);

  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversionSimple(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));
  EXPECT_TRUE(
      module->lookupSymbol<LLVM::LLVMFuncOp>(qir::QIR_BOOL_RECORD_OUTPUT));
  SmallVector<LLVM::CallOp> measurements;
  SmallVector<LLVM::CallOp> reads;
  SmallVector<Value> allocated;
  SmallVector<Value> released;
  module->walk([&](LLVM::CallOp call) {
    if (call.getCallee() == qir::QIR_MEASURE) {
      measurements.push_back(call);
    } else if (call.getCallee() == qir::QIR_READ_RESULT) {
      reads.push_back(call);
    } else if (call.getCallee() == qir::QIR_RESULT_ALLOC) {
      allocated.push_back(call.getResult());
    } else if (call.getCallee() == qir::QIR_RESULT_RELEASE) {
      released.push_back(call.getOperand(0));
    }
  });
  ASSERT_EQ(measurements.size(), 3U);
  ASSERT_EQ(reads.size(), 2U);
  EXPECT_TRUE(allocated.empty());
  EXPECT_EQ(released, allocated);
  EXPECT_EQ(measurements[0].getOperand(1), measurements[1].getOperand(1));
  EXPECT_NE(measurements[0].getOperand(1), measurements[2].getOperand(1));
  for (size_t i = 0; i < reads.size(); ++i) {
    EXPECT_EQ(reads[i].getOperand(0), measurements[i].getOperand(1));
    EXPECT_TRUE(measurements[i]->isBeforeInBlock(reads[i]));
    EXPECT_TRUE(reads[i]->isBeforeInBlock(measurements[i + 1]));
  }
  size_t combinations = 0;
  module->walk([&](LLVM::XOrOp op) {
    ++combinations;
    EXPECT_EQ(op.getLhs(), reads[0].getResult());
    EXPECT_EQ(op.getRhs(), reads[1].getResult());
    EXPECT_TRUE(measurements.back()->isBeforeInBlock(op));
  });
  EXPECT_EQ(combinations, 1U);

  bool staticResults = false;
  module->walk([&](LLVM::ModuleFlagsOp flags) {
    for (const auto flag :
         flags.getFlags().getAsRange<LLVM::ModuleFlagAttr>()) {
      if (flag.getKey().getValue() == "dynamic_result_management") {
        staticResults = cast<IntegerAttr>(flag.getValue()).getInt() == 0;
      }
    }
  });
  EXPECT_TRUE(staticResults);
  auto main = module->lookupSymbol<LLVM::LLVMFuncOp>("main");
  EXPECT_TRUE(llvm::is_contained(
      main.getPassthroughAttr(),
      builder.getStrArrayAttr({"qir_profiles", "adaptive_profile"})));
  EXPECT_TRUE(llvm::is_contained(
      main.getPassthroughAttr(),
      builder.getStrArrayAttr({"required_num_results", "2"})));
}

TEST_F(QCToQIRAdaptiveNativeTest, RejectsClassicalMemrefOutput) {
  qc::QCProgramBuilder builder(&context);
  builder.initialize();
  const auto type = MemRefType::get({1}, builder.getI8Type());
  auto memref = memref::AllocOp::create(builder, type).getResult();

  auto module = builder.finalize(memref);
  ASSERT_TRUE(module);

  expectConversionFailure(*module, "QIR entry return supports only",
                          runQCToQIRAdaptiveConversion);
}

TEST_P(QCToQIRAdaptiveTest, ProgramEquivalence) {
  const auto& [name, programBuilder, referenceBuilder] = GetParam();
  SCOPED_TRACE(name);

  auto program = ::mqt::test::buildMLIRProgram(context.get(), programBuilder);
  ASSERT_TRUE(program);
  ASSERT_TRUE(::mqt::test::verifyQIRTestStage(*program, "Original QC IR"));

  ASSERT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
  ASSERT_TRUE(::mqt::test::verifyQIRTestStage(*program, "Canonicalized QC IR"));

  PassManager modifierLowering(context.get());
  modifierLowering.addPass(mlir::mqt::createLowerQuantumModifiers());
  ASSERT_TRUE(succeeded(modifierLowering.run(*program)));
  ASSERT_TRUE(succeeded(runQCToQIRAdaptiveConversion(program.get())));
  ASSERT_TRUE(::mqt::test::verifyQIRTestStage(*program, "Converted QIR"));

  auto reference = ::mqt::test::buildMLIRProgram(
      context.get(), referenceBuilder,
      qir::QIRProgramBuilder::Profile::Adaptive, true);
  ASSERT_TRUE(reference);
  // The converter reserves IDs for returned arrays before scalar results.
  llvm::SmallSetVector<Value, 4> resultPointers;
  reference->walk([&](LLVM::StoreOp store) {
    if (store->hasAttr(qir::QIR_RESULT_STORE_ATTR)) {
      resultPointers.insert(store.getValue());
    }
  });
  reference->walk([&](LLVM::IntToPtrOp pointer) {
    if (llvm::any_of(pointer->getUsers(), [&](Operation* user) {
          auto call = dyn_cast<LLVM::CallOp>(user);
          return call && ((call.getCallee() == qir::QIR_MEASURE &&
                           call.getOperand(1) == pointer) ||
                          ((call.getCallee() == qir::QIR_RECORD_OUTPUT ||
                            call.getCallee() == qir::QIR_READ_RESULT) &&
                           call.getOperand(0) == pointer));
        })) {
      resultPointers.insert(pointer);
    }
  });
  for (auto [index, result] : llvm::enumerate(resultPointers)) {
    auto pointer = result.getDefiningOp<LLVM::IntToPtrOp>();
    ASSERT_TRUE(pointer);
    auto constant = pointer.getArg().getDefiningOp<LLVM::ConstantOp>();
    ASSERT_TRUE(constant);
    constant.setValueAttr(
        IntegerAttr::get(constant.getType(), static_cast<int64_t>(index)));
  }
  ASSERT_TRUE(::mqt::test::verifyQIRTestStage(*reference, "Reference QIR IR"));

  ASSERT_TRUE(
      runQIRCleanupPipeline(reference.get(), QIRProfile::Adaptive).succeeded());
  ASSERT_TRUE(::mqt::test::verifyQIRTestStage(
      *reference, "Canonicalized Reference QIR IR"));

  ::mqt::test::expectEquivalentQIR(*program, *reference);
}

namespace {
constexpr auto ADAPTIVE_ONLY_CASES = std::to_array<QIRConversionCase>({
    ::mqt::test::qirCase("HWithoutRegister", qc::hWithoutRegister,
                         qir::hWithoutRegister),
    ::mqt::test::qirCase("RepeatedMeasurementToSameBit",
                         qc::repeatedMeasurementToSameBit,
                         qir::repeatedMeasurementToSameBit),
    ::mqt::test::qirCase("RepeatedMeasurementToDifferentBits",
                         qc::repeatedMeasurementToDifferentBits,
                         qir::repeatedMeasurementToDifferentBits),
    ::mqt::test::qirCase("MeasurementWithoutRegisters",
                         qc::measurementWithoutRegisters,
                         qir::measurementWithoutRegisters),
    ::mqt::test::qirCase("ResetQubitWithoutOp", qc::resetQubitWithoutOp,
                         qir::resetQubitWithoutOp<true>),
    ::mqt::test::qirCase("ResetMultipleQubitsWithoutOp",
                         qc::resetMultipleQubitsWithoutOp,
                         qir::resetMultipleQubitsWithoutOp<true>),
    ::mqt::test::qirCase("RepeatedResetWithoutOp", qc::repeatedResetWithoutOp,
                         qir::repeatedResetWithoutOp<true>),
    ::mqt::test::qirCase("ResetQubitAfterSingleOp", qc::resetQubitAfterSingleOp,
                         qir::resetQubitAfterSingleOp<true>),
    ::mqt::test::qirCase("ResetMultipleQubitsAfterSingleOp",
                         qc::resetMultipleQubitsAfterSingleOp,
                         qir::resetMultipleQubitsAfterSingleOp<true>),
    ::mqt::test::qirCase("RepeatedResetAfterSingleOp",
                         qc::repeatedResetAfterSingleOp,
                         qir::repeatedResetAfterSingleOp<true>),
    ::mqt::test::qirCase("SimpleIfOp", qc::simpleIf, qir::simpleIf),
    ::mqt::test::qirCase("IfTwoQubits", qc::ifTwoQubits, qir::ifTwoQubits),
    ::mqt::test::qirCase("IfElse", qc::ifElse, qir::ifElse),
    ::mqt::test::qirCase("IfWithCreg", qc::ifWithCreg, qir::ifWithCreg),
    ::mqt::test::qirCase("NestedIfOpForLoop", qc::nestedIfOpForLoop,
                         qir::nestedIfOpForLoop<true>),
    ::mqt::test::qirCase("SimpleWhile", qc::simpleWhileReset,
                         qir::simpleWhileReset<true>),
    ::mqt::test::qirCase("SimpleDoWhile", qc::simpleDoWhileReset,
                         qir::simpleDoWhileReset<true>),
    ::mqt::test::qirCase("SimpleForLoop", qc::simpleForLoop,
                         qir::simpleForLoop<true>),
    ::mqt::test::qirCase("NestedForLoopIfOp", qc::nestedForLoopIfOp,
                         qir::nestedForLoopIfOp<true>),
    ::mqt::test::qirCase("NestedForLoopWhileOp", qc::nestedForLoopWhileOp,
                         qir::nestedForLoopWhileOp<true>),
    ::mqt::test::qirCase("NestedForLoopCtrlOpWithSeparateQubit",
                         qc::nestedForLoopCtrlOpWithSeparateQubit,
                         qir::nestedForLoopCtrlOpWithSeparateQubit<true>),
    ::mqt::test::qirCase("NestedForLoopCtrlOpWithExtractedQubit",
                         qc::nestedForLoopCtrlOpWithExtractedQubit,
                         qir::nestedForLoopCtrlOpWithExtractedQubit<true>),
});
} // namespace

INSTANTIATE_TEST_SUITE_P(Common, QCToQIRAdaptiveTest,
                         testing::ValuesIn(::mqt::test::COMMON_QIR_CASES),
                         [](const auto& info) { return info.param.name; });
INSTANTIATE_TEST_SUITE_P(AdaptiveOnly, QCToQIRAdaptiveTest,
                         testing::ValuesIn(ADAPTIVE_ONLY_CASES),
                         [](const auto& info) { return info.param.name; });
