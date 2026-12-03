/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Support/Passes.h"

#include "Support/IRVerification.h"
#include "TestCaseUtils.h"
#include "qc_programs.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

using namespace mlir;
using namespace mlir::qc;

namespace {

struct QCTestCase {
  std::string name;
  ::mqt::test::NamedMLIRBuilder<QCProgramBuilder> programBuilder;
  ::mqt::test::NamedMLIRBuilder<QCProgramBuilder> referenceBuilder;
};

class QCTest : public testing::TestWithParam<QCTestCase> {
protected:
  std::unique_ptr<MLIRContext> context;

  QCTest();
};

} // namespace

QCTest::QCTest() {
  // Register all necessary dialects
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, QCDialect, arith::ArithDialect,
                  func::FuncDialect, memref::MemRefDialect, scf::SCFDialect>();
  context = std::make_unique<MLIRContext>();
  context->appendDialectRegistry(registry);
  context->loadAllAvailableDialects();
}

TEST_F(QCTest, QuantumEffectsUseAConservativeNamedResource) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @flip(%q: !qc.qubit) attributes {mqt.unitary} {
        qc.x %q : !qc.qubit
        return
      }
      func.func @main() attributes {mqt.entry_point} {
        %q = qc.alloc : !qc.qubit
        %control = qc.alloc : !qc.qubit
        %theta = arith.constant 0.3 : f64
        qc.h %q : !qc.qubit
        %bit = qc.measure %q : !qc.qubit -> i1
        qc.reset %q : !qc.qubit
        qc.gphase(%theta)
        qc.barrier %q, %control : !qc.qubit, !qc.qubit
        qc.ctrl(%control) targets(%target = %q) {
          qc.x %target : !qc.qubit
          qc.yield
        } : {!qc.qubit}, {!qc.qubit}
        qc.call @flip(%q) : !qc.qubit
        qc.dealloc %q : !qc.qubit
        qc.dealloc %control : !qc.qubit
        return
      }
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  auto* resource = QubitResource::get();
  auto* defaultResource = SideEffects::DefaultResource::get();
  EXPECT_TRUE(resource->isAddressable());
  EXPECT_FALSE(resource->isDisjointFrom(defaultResource));
  moduleOp->walk([&](Operation* operation) {
    if (operation->getName().getDialectNamespace() != "qc") {
      return;
    }
    auto memory = dyn_cast<MemoryEffectOpInterface>(operation);
    ASSERT_TRUE(memory);
    SmallVector<MemoryEffects::EffectInstance> effects;
    memory.getEffects(effects);
    for (const auto& effect : effects) {
      EXPECT_EQ(effect.getResource(), resource);
    }
    if (auto unitary = dyn_cast<UnitaryOpInterface>(operation);
        unitary && !isa<GPhaseOp, CallOp>(operation)) {
      for (Value qubit : unitary.getQubits()) {
        EXPECT_TRUE(memory.getEffectOnValue<MemoryEffects::Read>(qubit));
        EXPECT_TRUE(memory.getEffectOnValue<MemoryEffects::Write>(qubit));
      }
    }
    if (isa<AllocOp>(operation)) {
      EXPECT_TRUE(memory.hasEffect<MemoryEffects::Allocate>());
    } else if (isa<DeallocOp>(operation)) {
      EXPECT_TRUE(memory.hasEffect<MemoryEffects::Free>());
    } else if (isa<GPhaseOp, CallOp, MeasureOp, ResetOp>(operation)) {
      EXPECT_TRUE(memory.hasEffect<MemoryEffects::Write>());
    }
  });
}

TEST_F(QCTest, UnitariesRejectObviousSimultaneousQubitAliases) {
  for (const char* gate : {
           "qc.swap %q0, %q0 : !qc.qubit, !qc.qubit",
           "qc.swap %q0, %alias : !qc.qubit, !qc.qubit",
           "qc.barrier %q0, %q0 : !qc.qubit, !qc.qubit",
           "qc.barrier %q0, %alias : !qc.qubit, !qc.qubit",
           R"mlir(qc.ctrl(%q0) targets(%target = %q0) {
             qc.x %target : !qc.qubit
             qc.yield
           } : {!qc.qubit}, {!qc.qubit})mlir",
           R"mlir(qc.ctrl(%q0) targets(%target = %alias) {
             qc.x %target : !qc.qubit
             qc.yield
           } : {!qc.qubit}, {!qc.qubit})mlir",
           R"mlir(qc.inv (%first = %q0, %second = %q0) {
             qc.x %first : !qc.qubit
             qc.h %second : !qc.qubit
             qc.yield
           } : !qc.qubit, !qc.qubit)mlir",
           "qc.call @pair(%q0, %q0) : !qc.qubit, !qc.qubit",
       }) {
    const auto source = std::string(R"mlir(
        module {
          func.func private @pair(%a: !qc.qubit, %b: !qc.qubit)
              attributes {mqt.unitary} {
            qc.x %a : !qc.qubit
            qc.h %b : !qc.qubit
            return
          }
          func.func @main() {
            %q0 = qc.static 0 : !qc.qubit
            %alias = qc.static 0 : !qc.qubit
      )mlir") + gate + "\nreturn\n}\n}";
    SCOPED_TRACE(source);
    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      sawExpectedDiagnostic |=
          StringRef(diagnostic.str())
              .contains("requires distinct qubit operands");
      return success();
    });
    EXPECT_FALSE(parseSourceString<ModuleOp>(source, context.get()));
    EXPECT_TRUE(sawExpectedDiagnostic);
  }
}

TEST_F(QCTest, DiagnosesMalformedStaticReferencesAfterTheirConsumers) {
  context->loadDialect<cf::ControlFlowDialect>();
  for (const char* properties : {
           "",
           "<{index = 18446744073709551616 : i128}>",
           "<{index = 0 : index}>",
           "<{index = -1 : i64}>",
       }) {
    const auto source = std::string(R"mlir(
      func.func @main() {
        cf.br ^producer
      ^consumer:
        qc.swap %q, %other : !qc.qubit, !qc.qubit
        return
      ^producer:
        %q = "qc.static"() )mlir") +
                        properties + R"mlir( : () -> !qc.qubit
        %other = qc.static 1 : !qc.qubit
        cf.br ^consumer
      }
    )mlir";
    SCOPED_TRACE(source);
    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      const auto message = diagnostic.str();
      sawExpectedDiagnostic |= StringRef(message).contains("'qc.static' op") &&
                               StringRef(message).contains("'index'");
      return success();
    });
    auto moduleOp =
        parseSourceString<ModuleOp>(source, ParserConfig(context.get(), false));
    ASSERT_TRUE(moduleOp);
    EXPECT_TRUE(failed(verify(*moduleOp)));
    EXPECT_TRUE(sawExpectedDiagnostic);
  }
}

TEST_F(QCTest, PermitsSequentialAliasesAndUnprovenDynamicReferences) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @main(%reg: memref<2x!qc.qubit>, %i: index, %j: index) {
      %q = qc.static 0 : !qc.qubit
      %alias = qc.static 0 : !qc.qubit
      qc.x %q : !qc.qubit
      qc.h %alias : !qc.qubit
      %first = memref.load %reg[%i] : memref<2x!qc.qubit>
      %second = memref.load %reg[%j] : memref<2x!qc.qubit>
      qc.swap %first, %second : !qc.qubit, !qc.qubit
      return
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

static Value measureRegister(QCProgramBuilder& b, ValueRange qubits) {
  auto c = b.allocClassicalBitRegister(static_cast<int64_t>(qubits.size()));
  for (auto [i, qubit] : llvm::enumerate(qubits)) {
    b.measure(qubit, c, static_cast<int64_t>(i));
  }
  return c;
}

TEST_P(QCTest, ProgramEquivalence) {
  SCOPED_TRACE(
      llvm::formatv("QC: {0}, original={1}, reference={2}", GetParam().name,
                    ::mqt::test::displayName(GetParam().programBuilder.name),
                    ::mqt::test::displayName(GetParam().referenceBuilder.name))
          .str());
  const auto& [_, programBuilder, referenceBuilder] = GetParam();
  const auto name = " (" + GetParam().name + ")";
  ::mqt::test::DeferredPrinter printer;

  auto program = ::mqt::test::buildMLIRProgram(context.get(), programBuilder);
  ASSERT_TRUE(program);
  printer.record(program.get(), "Original QC IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  EXPECT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
  printer.record(program.get(), "Canonicalized QC IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  auto reference =
      ::mqt::test::buildMLIRProgram(context.get(), referenceBuilder);
  ASSERT_TRUE(reference);
  printer.record(reference.get(), "Reference QC IR" + name);
  EXPECT_TRUE(verify(*reference).succeeded());

  ASSERT_TRUE(succeeded(runPassPipeline(reference.get(), "simplify-quantum")));
  EXPECT_TRUE(runQCCleanupPipeline(reference.get()).succeeded());
  printer.record(reference.get(), "Canonicalized Reference QC IR" + name);
  EXPECT_TRUE(verify(*reference).succeeded());

  // Cleanup may reorder independent classical constants.
  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(program.get(), reference.get()));
}

TEST_F(QCTest, QubitIsVectorElement) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @f(%arg: vector<2x!qc.qubit>) {
        return
      }
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);

  auto function = *moduleOp->getOps<func::FuncOp>().begin();
  const auto vectorType =
      dyn_cast<VectorType>(function.getArgument(0).getType());
  ASSERT_TRUE(vectorType);
  EXPECT_TRUE(isa<QubitType>(vectorType.getElementType()));
}

TEST_F(QCTest, PrintsReadableQubitAndMeasurementNames) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto bit = builder.measure(builder.allocQubit());

  auto moduleOp = builder.finalize({bit});
  ASSERT_TRUE(moduleOp);

  std::string text;
  llvm::raw_string_ostream stream(text);
  moduleOp->print(stream);
  stream.flush();
  EXPECT_NE(text.find("%q = qc.alloc"), std::string::npos) << text;
  EXPECT_NE(text.find("%b = qc.measure"), std::string::npos) << text;
  auto reparsed = parseSourceString<ModuleOp>(text, context.get());
  ASSERT_TRUE(reparsed);
  EXPECT_TRUE(succeeded(verify(*reparsed)));
}

TEST_F(QCTest, CleanupHoistsAndCoalescesStaticQubits) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%condition: i1) {
        scf.if %condition {
          %q0 = qc.static 0 : !qc.qubit
          %q1 = qc.static 1 : !qc.qubit
          qc.x %q0 : !qc.qubit
          qc.x %q1 : !qc.qubit
        } else {
          %q0 = qc.static 0 : !qc.qubit
          qc.h %q0 : !qc.qubit
        }
        return
      }
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));

  auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  size_t staticOps = 0;
  moduleOp->walk([&](StaticOp op) {
    ++staticOps;
    EXPECT_EQ(op->getBlock(), &main.getBody().front());
  });
  EXPECT_EQ(staticOps, 2U);
}

TEST_F(QCTest, CleanupDoesNotHoistStaticQubitsAcrossIsolationBoundaries) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        "builtin.module"() ({
          %q = qc.static 0 : !qc.qubit
          qc.x %q : !qc.qubit
        }) : () -> ()
        return
      }
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  StaticOp staticOp;
  moduleOp->walk([&](StaticOp op) { staticOp = op; });
  ASSERT_TRUE(staticOp);
  EXPECT_TRUE(isa<ModuleOp>(staticOp->getParentOp()));
}

TEST_F(QCTest, BuilderRejectsMixedStaticAndDynamicQubitAllocationModes) {
  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        mixedStaticThenDynamicQubit(builder);
      },
      "Cannot mix static and dynamic qubit allocation modes");

  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        mixedDynamicRegisterThenStaticQubit(builder);
      },
      "Cannot mix dynamic and static qubit allocation modes");

  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        builder.allocQubit();
        builder.createFunction("static_helper", {}, [&](ValueRange) {
          builder.staticQubit(0);
          return SmallVector<Value>{};
        });
      },
      "Cannot mix dynamic and static qubit allocation modes");
}

TEST_F(QCTest, BuilderReleasesHelperFunctionAllocations) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  const auto outer = builder.allocQubit();
  auto helper = builder.createFunction("scratch", {}, [&](ValueRange) {
    builder.dealloc(builder.allocQubit());
    builder.h(builder.allocQubit());
    builder.allocQubitRegister(2);
    return SmallVector<Value>{};
  });
  builder.call(helper, {});
  builder.dealloc(outer);
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  // Verification proves every helper allocation is released in its block.
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST_F(QCTest, BuilderCanForwardFreshQubitsInDynamicPrograms) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  builder.allocQubit();
  OpBuilder declarations(builder.getInsertionBlock()->getParentOp());
  auto fresh = func::FuncOp::create(
      declarations, builder.getLoc(), "fresh",
      declarations.getFunctionType({}, {QubitType::get(context.get())}));
  fresh.setPrivate();
  auto wrapper = builder.createFunction(
      "forward", {}, [&](ValueRange) { return builder.call(fresh, {}); });
  builder.h(builder.call(wrapper, {}).front());
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST_F(QCTest, BuilderRejectsReturningLocalAllocations) {
  enum class Resource : uint8_t { Qubit, Register, RegisterElement };
  for (auto resource :
       {Resource::Qubit, Resource::Register, Resource::RegisterElement}) {
    EXPECT_DEATH(
        {
          QCProgramBuilder builder(context.get());
          builder.initialize();
          builder.createFunction("escape", {}, [&](ValueRange) {
            if (resource == Resource::Qubit) {
              return SmallVector<Value>{builder.allocQubit()};
            }
            auto reg = builder.allocQubitRegister(1);
            return SmallVector<Value>{resource == Resource::Register ? reg.value
                                                                     : reg[0]};
          });
        },
        "QC functions must not return released qubits");
  }
}

TEST_F(QCTest, VerificationRejectsAllocationInUnitaryFunction) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  builder.createUnitaryFunction("unitary_helper",
                                {builder.getType<QubitType>()},
                                [&](ValueRange) { builder.allocQubit(); });
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  bool rejectedUnitaryBody = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    rejectedUnitaryBody |=
        StringRef(diagnostic.str())
            .contains(
                "unitary QC function body contains an unsupported operation");
    return success();
  });
  EXPECT_TRUE(failed(verify(*moduleOp)));
  EXPECT_TRUE(rejectedUnitaryBody);
}

TEST_F(QCTest, BuilderRejectsDynamicAllocationOutsideFunctionEntryBlocks) {
  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        builder.allocQubit();
        builder.scfIf(true, [&] { builder.allocQubit(); });
      },
      "Dynamic qubit allocation requires the entry block");

  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        builder.scfIf(true, [&] { builder.allocQubitRegisterStorage(1); });
      },
      "Dynamic qubit allocation requires the entry block");
}

TEST_F(QCTest, BuilderRejectsFreeingEntryQubitsFromHelpers) {
  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        const auto qubit = builder.allocQubit();
        builder.createFunction("helper", {}, [&](ValueRange) {
          builder.dealloc(qubit);
          return SmallVector<Value>{};
        });
      },
      "Invalid qubit deallocation");
}

TEST_F(QCTest, BuilderRejectsOutOfBoundsClassicalRegisterIndices) {
  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        auto q = builder.allocQubit();
        auto c = builder.allocClassicalBitRegister(1);
        builder.measure(q, c, -1);
      },
      "Register index must be non-negative");

  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        auto q = builder.allocQubit();
        auto c = builder.allocClassicalBitRegister(1);
        builder.measure(q, c, 1);
      },
      "Register index is out of bounds");

  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        auto c = builder.allocClassicalBitRegister(1);
        builder.scfIf(c, -1, [] {});
      },
      "Register index must be non-negative");

  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        auto c = builder.allocClassicalBitRegister(1);
        builder.scfCondition(c, 1);
      },
      "Register index is out of bounds");
}

TEST_F(QCTest, BuilderSupportsIndependentClassicalRegisterInitialization) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto zero = builder.allocClassicalBitRegister(3);
  auto undefined = builder.allocClassicalBitRegister(
      2, "undefined", cbit::Initialization::Undefined);

  auto moduleOp = builder.finalize({zero, undefined});
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));

  SmallVector<cbit::AllocOp> allocations;
  moduleOp->walk([&](cbit::AllocOp op) { allocations.push_back(op); });
  ASSERT_EQ(allocations.size(), 2);
  EXPECT_EQ(allocations[0].getInitialization(), cbit::Initialization::Zero);
  EXPECT_FALSE(allocations[0]->getAttr(
      ::mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr()));
  EXPECT_EQ(allocations[1].getInitialization(),
            cbit::Initialization::Undefined);
  EXPECT_EQ(
      allocations[1]
          ->getAttrOfType<StringAttr>(
              ::mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())
          .getValue(),
      "undefined");
}

TEST_F(QCTest, BuilderDisposesResourcesInAllocationOrder) {
  QCProgramBuilder builder(context.get());
  builder.initialize();

  SmallVector<Value> allocatedQubits;
  SmallVector<Value> allocatedRegisters;
  for (size_t i = 0; i < 3; ++i) {
    allocatedQubits.push_back(builder.allocQubit());
    allocatedRegisters.push_back(builder.allocQubitRegisterStorage(1));
  }
  builder.dealloc(allocatedQubits[1]);

  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto mainFunc = mlir::mqt::getEntryPoint(*moduleOp);
  auto terminator = cast<func::ReturnOp>(mainFunc.getBody().front().back());
  EXPECT_EQ(terminator.getNumOperands(), 0U);

  SmallVector<Value> deallocatedQubits;
  SmallVector<Value> deallocatedRegisters;
  moduleOp->walk(
      [&](DeallocOp op) { deallocatedQubits.push_back(op.getQubit()); });
  moduleOp->walk([&](memref::DeallocOp op) {
    deallocatedRegisters.push_back(op.getMemref());
  });

  EXPECT_EQ(deallocatedQubits,
            (SmallVector<Value>{allocatedQubits[1], allocatedQubits[0],
                                allocatedQubits[2]}));
  EXPECT_EQ(deallocatedRegisters, allocatedRegisters);
}

TEST_F(QCTest, BuilderAllowsRepeatedQubitLoadsAcrossNestedRegions) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto reg = builder.allocQubitRegisterStorage(1);
  auto index = arith::ConstantIndexOp::create(builder, 0).getResult();

  builder.h(builder.loadQubit(reg, index));
  builder.x(builder.loadQubit(reg, index));
  builder.scfIf(true, [&] {
    builder.y(builder.loadQubit(reg, index));
    builder.scfIf(true, [&] { builder.z(builder.loadQubit(reg, index)); });
  });

  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  std::size_t qubitLoads = 0;
  moduleOp->walk([&](memref::LoadOp load) {
    if (isa<QubitType>(load.getMemRefType().getElementType())) {
      ++qubitLoads;
      EXPECT_EQ(load.getMemref(), reg);
      EXPECT_TRUE(isEqualConstantIntOrValue(load.getIndices().front(), index));
    }
  });
  EXPECT_EQ(qubitLoads, 4U);
}

TEST_F(QCTest, BuilderCanAllocateQubitRegisterStorageWithoutEagerLoads) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto reg = builder.allocQubitRegisterStorage(4);

  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto mainFunc = mlir::mqt::getEntryPoint(*moduleOp);
  EXPECT_EQ(mainFunc.getNumResults(), 0U);
  EXPECT_EQ(
      cast<func::ReturnOp>(mainFunc.getBody().front().back()).getNumOperands(),
      0U);

  size_t allocations = 0;
  size_t qubitLoads = 0;
  moduleOp->walk([&](memref::AllocOp allocation) {
    if (isa<QubitType>(allocation.getType().getElementType())) {
      ++allocations;
      EXPECT_EQ(allocation.getResult(), reg);
      EXPECT_EQ(allocation.getType().getShape(), ArrayRef<int64_t>{4});
    }
  });
  moduleOp->walk([&](memref::LoadOp load) {
    qubitLoads += isa<QubitType>(load.getMemRefType().getElementType());
  });
  EXPECT_EQ(allocations, 1U);
  EXPECT_EQ(qubitLoads, 0U);
}

TEST_F(QCTest, BuilderCreatesGenericAndUnitaryFunctions) {
  QCProgramBuilder builder(context.get());
  builder.initialize();

  auto generic = builder.createFunction(
      "identity", TypeRange{builder.getI1Type()},
      [](ValueRange arguments) { return SmallVector<Value>{arguments[0]}; });
  auto unitary = builder.createUnitaryFunction(
      "flip", TypeRange{QubitType::get(context.get())},
      [&](ValueRange arguments) { builder.x(arguments[0]); });

  auto bit = builder.boolConstant(true);
  auto genericResults = builder.call(generic, bit);
  auto qubit = builder.allocQubit();
  EXPECT_TRUE(builder.call(unitary, qubit).empty());
  builder.inv(qubit, [&](Value argument) { builder.call(unitary, argument); });

  auto moduleOp = builder.finalize(genericResults);

  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(generic.isPrivate());
  EXPECT_FALSE(mlir::mqt::isUnitaryFunction(generic));
  EXPECT_TRUE(mlir::mqt::isUnitaryFunction(unitary));
  EXPECT_EQ(generic.getNumResults(), 1U);
  EXPECT_EQ(unitary.getNumResults(), 0U);

  auto mainFunc = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(mainFunc);
  EXPECT_EQ(llvm::range_size(mainFunc.getBody().getOps<func::CallOp>()), 1U);
  EXPECT_EQ(llvm::range_size(mainFunc.getBody().getOps<CallOp>()), 1U);
  auto directCall = *mainFunc.getBody().getOps<CallOp>().begin();
  ASSERT_EQ(directCall.getQubits().size(), 1U);
  EXPECT_EQ(directCall.getQubits().front(), qubit);
  auto inverse = *mainFunc.getBody().getOps<InvOp>().begin();
  auto nestedCall = *inverse.getRegion().getOps<CallOp>().begin();
  EXPECT_TRUE(isa<UnitaryOpInterface>(nestedCall.getOperation()));
}

TEST_F(QCTest, BuilderFinalizesRenamedEntryPoint) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto entry = cast<func::FuncOp>(builder.getInsertionBlock()->getParentOp());
  entry.setName("entry");
  builder.allocQubit();
  builder.allocQubitRegister(1);

  auto moduleOp = builder.finalize();

  ASSERT_TRUE(moduleOp);
  EXPECT_EQ(mlir::mqt::getEntryPoint(*moduleOp).getName(), "entry");
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
}

TEST_F(QCTest, BuilderCreatesFunctionLocalStaticQubits) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto helper = builder.createFunction("helper", {}, [&](ValueRange) {
    builder.x(builder.staticQubit(0));
    return SmallVector<Value>{};
  });
  auto mainQubit = builder.staticQubit(0);
  builder.x(mainQubit);
  auto moduleOp = builder.finalize();

  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto main = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(main);
  EXPECT_EQ(llvm::range_size(helper.getOps<StaticOp>()), 1U);
  EXPECT_EQ(llvm::range_size(main.getOps<StaticOp>()), 1U);
}

TEST_F(QCTest, BuilderRejectsInvalidCalls) {
  EXPECT_DEATH(
      {
        QCProgramBuilder builder(context.get());
        builder.initialize();
        auto function = builder.createFunction(
            "identity", TypeRange{builder.getI1Type()},
            [](ValueRange arguments) {
              return SmallVector<Value>{arguments.front()};
            });
        builder.call(function, builder.intConstant(0));
      },
      "Call operands must match a function in the current module");

  EXPECT_DEATH(
      {
        QCProgramBuilder first(context.get());
        first.initialize();
        QCProgramBuilder second(context.get());
        second.initialize();
        auto function = second.createFunction(
            "identity", TypeRange{second.getI1Type()},
            [](ValueRange arguments) {
              return SmallVector<Value>{arguments.front()};
            });
        first.call(function, first.boolConstant(true));
      },
      "Call operands must match a function in the current module");
}

TEST_F(QCTest, UnitaryFunctionMarkerRejectsNonUnitaryBody) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto function = builder.createFunction(
      "measure", TypeRange{QubitType::get(context.get())},
      [&](ValueRange arguments) {
        builder.measure(arguments[0]);
        return SmallVector<Value>{};
      });
  mlir::mqt::setUnitaryFunction(function);
  auto moduleOp = builder.finalize();

  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str())
            .contains(
                "unitary QC function body contains an unsupported operation");
    return success();
  });
  EXPECT_TRUE(failed(verify(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCTest, UnitaryFunctionMarkerRequiresFunctionReturn) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto function = builder.createUnitaryFunction(
      "flip", TypeRange{QubitType::get(context.get())},
      [&](ValueRange arguments) { builder.x(arguments[0]); });
  auto moduleOp = builder.finalize();

  auto returnOp = cast<func::ReturnOp>(function.getBody().front().back());
  OpBuilder rewriter(returnOp);
  YieldOp::create(rewriter, returnOp.getLoc());
  returnOp.erase();

  bool sawExpectedDiagnostic = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    sawExpectedDiagnostic |=
        StringRef(diagnostic.str())
            .contains("unitary QC function must end in an empty func.return");
    return success();
  });
  EXPECT_TRUE(failed(verify(*moduleOp)));
  EXPECT_TRUE(sawExpectedDiagnostic);
}

TEST_F(QCTest, UnitaryVerifierRejectsInvalidFunctionAndCallContracts) {
  constexpr std::array<StringLiteral, 9> invalidPrograms{
      R"mlir(module {
        func.func private @bad(%q: !qc.qubit)
            attributes {mqt.unitary = true} { return }
      })mlir",
      R"mlir(module {
        func.func @bad(%q: !qc.qubit) attributes {mqt.unitary} { return }
      })mlir",
      R"mlir(module {
        func.func private @bad() attributes {mqt.unitary} { return }
      })mlir",
      R"mlir(module {
        func.func private @bad(%q: !qc.qubit, %theta: f64)
            attributes {mqt.unitary} { return }
      })mlir",
      R"mlir(module {
        func.func private @bad(%q: !qc.qubit) -> i1
            attributes {mqt.unitary} {
          %value = arith.constant true
          return %value : i1
        }
      })mlir",
      R"mlir(module {
        func.func private @bad(%q: !qc.qubit) attributes {mqt.unitary} {
          qc.call @bad(%q) : !qc.qubit
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @bad(%q: !qc.qubit) attributes {mqt.unitary} {
          qc.call @missing(%q) : !qc.qubit
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @plain(%q: !qc.qubit) { return }
        func.func @main(%q: !qc.qubit) attributes {mqt.entry_point} {
          qc.call @plain(%q) : !qc.qubit
          return
        }
      })mlir",
      R"mlir(module {
        func.func private @flip(%q: !qc.qubit) attributes {mqt.unitary} {
          qc.x %q : !qc.qubit
          return
        }
        func.func @main(%theta: f64, %q: !qc.qubit)
            attributes {mqt.entry_point} {
          qc.call @flip(%theta, %q) : f64, !qc.qubit
          return
        }
      })mlir",
  };

  ParserConfig config(context.get(), false);
  for (const auto source : invalidPrograms) {
    auto moduleOp = parseSourceString<ModuleOp>(source, config);
    ASSERT_TRUE(moduleOp);
    EXPECT_TRUE(failed(verify(*moduleOp)));
  }

  auto resultModule = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @bad(%q: !qc.qubit) -> i1 attributes {mqt.unitary}
    func.func @main(%q: !qc.qubit) attributes {mqt.entry_point} {
      qc.call @bad(%q) : !qc.qubit
      return
    }
  })mlir",
                                                  config);
  ASSERT_TRUE(resultModule);
  auto call = *mlir::mqt::getEntryPoint(*resultModule)
                   .getBody()
                   .getOps<CallOp>()
                   .begin();
  SymbolTableCollection symbols;
  EXPECT_TRUE(failed(call.verifySymbolUses(symbols)));
}

TEST_F(QCTest, CleanupPrunesUnreachableUnitaryFunctions) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @used(%theta: f64, %q: !qc.qubit)
        attributes {mqt.unitary} {
      qc.rz(%theta) %q : !qc.qubit
      return
    }
    func.func private @unused(%q: !qc.qubit) attributes {mqt.unitary} {
      qc.h %q : !qc.qubit
      return
    }
    func.func private @conditional(%q: !qc.qubit) attributes {mqt.unitary} {
      qc.z %q : !qc.qubit
      return
    }
    func.func @main() attributes {mqt.entry_point} {
      %theta = arith.constant 1.0 : f64
      %q = qc.alloc : !qc.qubit
      %false = arith.constant false
      scf.if %false {
        qc.call @conditional(%q) : !qc.qubit
      }
      qc.call @used(%theta, %q) : f64, !qc.qubit
      qc.dealloc %q : !qc.qubit
      return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  auto entry = mlir::mqt::getEntryPoint(*moduleOp);
  ASSERT_TRUE(entry);
  auto calls = entry.getBody().getOps<CallOp>();
  ASSERT_TRUE(llvm::hasSingleElement(calls));
  auto call = *calls.begin();
  EXPECT_EQ(call.getCallee(), "used");
  EXPECT_FALSE(moduleOp->lookupSymbol<func::FuncOp>("unused"));
  EXPECT_FALSE(moduleOp->lookupSymbol<func::FuncOp>("conditional"));
}

TEST_F(QCTest, DirectSingleQubitPowBuilder) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.allocQubit();

  Value bodyQubit;
  auto pow = PowOp::create(builder, 2.0, qubit, [&](Value argument) {
    bodyQubit = argument;
    XOp::create(builder, argument);
  });

  ASSERT_EQ(pow.getQubits().size(), 1);
  ASSERT_EQ(pow.getBody()->getNumArguments(), 1);
  EXPECT_EQ(pow.getQubits().front(), qubit);
  EXPECT_EQ(pow.getBody()->getArgument(0), bodyQubit);
  EXPECT_TRUE(pow.verify().succeeded());
}

TEST_F(QCTest, UnitaryVerifierRejectsNonFiniteConstantParameters) {
  constexpr std::array<StringLiteral, 2> invalidPrograms{
      R"mlir(
        module {
          func.func @main(%input: f64) {
            %q = qc.alloc : !qc.qubit
            %infinity = arith.constant 0x7FF0000000000000 : f64
            qc.rx(%infinity) %q : !qc.qubit
            qc.dealloc %q : !qc.qubit
            return
          }
        }
      )mlir",
      R"mlir(
        module {
          func.func @main() {
            %q = qc.alloc : !qc.qubit
            %nan = arith.constant 0x7FF8000000000000 : f64
            qc.pow(%nan) (%arg = %q) {
              qc.x %arg : !qc.qubit
              qc.yield
            } : !qc.qubit
            qc.dealloc %q : !qc.qubit
            return
          }
        }
      )mlir",
  };

  for (const auto source : invalidPrograms) {
    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      sawExpectedDiagnostic |= StringRef(diagnostic.str())
                                   .contains("constant parameter expression at "
                                             "index 0 must be finite");
      return success();
    });
    EXPECT_FALSE(parseSourceString<ModuleOp>(source, context.get()));
    EXPECT_TRUE(sawExpectedDiagnostic);
  }
}

TEST_F(QCTest, DenseUnitaryBuilderVerifiesAndCanonicalizesIdentity) {
  const auto matrixType = RankedTensorType::get(
      {2, 2}, ComplexType::get(Float64Type::get(context.get())));
  const std::array<std::complex<double>, 4> xValues{
      {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}},
  };
  const auto xMatrix = DenseElementsAttr::get(
      matrixType, llvm::ArrayRef<std::complex<double>>(xValues));

  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.allocQubit();
  builder.unitary(ValueRange{qubit}, xMatrix);
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  auto function = *moduleOp->getOps<func::FuncOp>().begin();
  auto unitaries = llvm::to_vector(function.getBody().getOps<UnitaryOp>());
  ASSERT_EQ(unitaries.size(), 1U);
  EXPECT_EQ(unitaries.front().getMatrix(), xMatrix);

  ASSERT_TRUE(succeeded(runPassPipeline(*moduleOp, "simplify-quantum")));
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));
  unitaries = llvm::to_vector(function.getBody().getOps<UnitaryOp>());
  ASSERT_EQ(unitaries.size(), 1U);
  EXPECT_EQ(unitaries.front().getMatrix(), xMatrix);

  const std::array<std::complex<double>, 4> identityValues{
      {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}},
  };
  unitaries.front()->setAttr(
      "matrix",
      DenseElementsAttr::get(
          matrixType, llvm::ArrayRef<std::complex<double>>(identityValues)));
  ASSERT_TRUE(succeeded(runPassPipeline(*moduleOp, "simplify-quantum")));
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(*moduleOp)));
  EXPECT_TRUE(function.getBody().getOps<UnitaryOp>().empty());
}

TEST_F(QCTest, DenseUnitaryVerifierRejectsNonUnitaryMatrix) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.allocQubit();
  const auto matrixType =
      RankedTensorType::get({2, 2}, ComplexType::get(builder.getF64Type()));
  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });
  const auto expectRejected = [&](const ArrayRef<std::complex<double>> values) {
    auto unitary = UnitaryOp::create(
        builder, DenseElementsAttr::get(matrixType, values), ValueRange{qubit});
    EXPECT_TRUE(failed(unitary.verify()));
    unitary.erase();
  };

  const std::array<std::complex<double>, 4> nonUnitaryValues{
      {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.5, 0.0}},
  };
  expectRejected(nonUnitaryValues);

  const std::array<std::complex<double>, 4> nonOrthogonalValues{
      {{1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}},
  };
  expectRejected(nonOrthogonalValues);

  const auto maximum = std::numeric_limits<double>::max();
  const std::array<std::complex<double>, 4> overflowingValues{
      {{maximum, maximum}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}},
  };
  expectRejected(overflowingValues);
}

TEST_F(QCTest, DenseUnitaryVerifierRejectsMalformedShapeAndDimension) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.allocQubit();
  const auto complexType = ComplexType::get(builder.getF64Type());
  const auto expectRejected = [&](const ArrayRef<int64_t> shape) {
    const auto matrix =
        DenseElementsAttr::get(RankedTensorType::get(shape, complexType),
                               std::complex<double>{0.0, 0.0});
    auto unitary = UnitaryOp::create(builder, matrix, ValueRange{qubit});
    EXPECT_TRUE(failed(unitary.verify()));
    unitary.erase();
  };
  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });

  expectRejected({2});
  expectRejected({3, 3});
}

TEST_F(QCTest, DenseUnitaryVerifierRejectsUnsupportedArityAndAttributes) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.allocQubit();
  const auto complexType = ComplexType::get(builder.getF64Type());

  const auto scalarMatrix =
      DenseElementsAttr::get(RankedTensorType::get({1, 1}, complexType),
                             std::complex<double>{1.0, 0.0});
  auto zeroQubitUnitary =
      UnitaryOp::create(builder, scalarMatrix, ValueRange{});

  const auto matrixType = RankedTensorType::get({2, 2}, complexType);
  const auto indices = DenseElementsAttr::get(
      RankedTensorType::get({1, 2}, builder.getI64Type()),
      ArrayRef<int64_t>{0, 0});
  const auto values = DenseElementsAttr::get(
      RankedTensorType::get({1}, complexType), std::complex<double>{1.0, 0.0});
  const auto sparseMatrix =
      SparseElementsAttr::get(matrixType, indices, values);
  auto sparseUnitary =
      UnitaryOp::create(builder, sparseMatrix, ValueRange{qubit});

  const auto realMatrix = DenseElementsAttr::get(
      RankedTensorType::get({2, 2}, builder.getF64Type()), 0.0);
  auto realUnitary = UnitaryOp::create(builder, realMatrix, ValueRange{qubit});

  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });
  EXPECT_TRUE(failed(zeroQubitUnitary.verify()));
  EXPECT_TRUE(failed(sparseUnitary.verify()));
  EXPECT_TRUE(failed(realUnitary.verify()));

  EXPECT_FALSE(mlir::mqt::isExactIdentityMatrix(sparseMatrix));
  const auto rankOneMatrix = DenseElementsAttr::get(
      RankedTensorType::get({2}, complexType), std::complex<double>{0.0, 0.0});
  EXPECT_FALSE(mlir::mqt::isExactIdentityMatrix(rankOneMatrix));
  EXPECT_FALSE(mlir::mqt::isExactIdentityMatrix(realMatrix));

  zeroQubitUnitary.erase();
  sparseUnitary.erase();
  realUnitary.erase();
}

TEST_F(QCTest, DenseUnitaryVerifierRejectsRepeatedQubit) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.allocQubit();
  const auto matrixType =
      RankedTensorType::get({4, 4}, ComplexType::get(builder.getF64Type()));
  const std::array<std::complex<double>, 16> identityValues{
      {
          {1.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {1.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {1.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {0.0, 0.0},
          {1.0, 0.0},
      },
  };
  const auto identity = DenseElementsAttr::get(
      matrixType, llvm::ArrayRef<std::complex<double>>(identityValues));
  auto unitary = UnitaryOp::create(builder, identity, ValueRange{qubit, qubit});

  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });
  EXPECT_TRUE(failed(unitary.verify()));
  unitary.erase();
}

TEST_F(QCTest, DenseUnitaryVerifierRejectsMoreThanEightQubits) {
  QCProgramBuilder builder(context.get());
  builder.initialize();
  llvm::SmallVector<Value, 9> qubits;
  for (size_t index = 0; index < 9U; ++index) {
    qubits.push_back(builder.allocQubit());
  }
  const auto matrixType =
      RankedTensorType::get({512, 512}, ComplexType::get(builder.getF64Type()));
  const auto matrix =
      DenseElementsAttr::get(matrixType, std::complex<double>{0.0, 0.0});
  auto unitary = UnitaryOp::create(builder, matrix, ValueRange{qubits});

  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });
  EXPECT_TRUE(failed(unitary.verify()));
  unitary.erase();
}

namespace {

enum class VerifierModifierKind : std::uint8_t { Inv, Ctrl, Pow };
enum class ForbiddenModifierBodyOp : std::uint8_t {
  Alloc,
  Dealloc,
  Measure,
  Reset,
  QubitRegisterLoad,
  QubitRegisterStore,
  CBitAlloc,
  CBitRead,
  CBitLoad,
  CBitStore,
  MemoryLoad,
  MemoryStore,
  For,
  While,
  If,
  IndexSwitch,
};

} // namespace

static StringRef modifierName(const VerifierModifierKind kind) {
  switch (kind) {
  case VerifierModifierKind::Inv:
    return "inv";
  case VerifierModifierKind::Ctrl:
    return "ctrl";
  case VerifierModifierKind::Pow:
    return "pow";
  }
  llvm_unreachable("unknown modifier");
}

static StringRef forbiddenOperationName(ForbiddenModifierBodyOp kind) {
  switch (kind) {
  case ForbiddenModifierBodyOp::Alloc:
    return "alloc";
  case ForbiddenModifierBodyOp::Dealloc:
    return "dealloc";
  case ForbiddenModifierBodyOp::Measure:
    return "measure";
  case ForbiddenModifierBodyOp::Reset:
    return "reset";
  case ForbiddenModifierBodyOp::QubitRegisterLoad:
    return "qubit-register-load";
  case ForbiddenModifierBodyOp::QubitRegisterStore:
    return "qubit-register-store";
  case ForbiddenModifierBodyOp::CBitAlloc:
    return "cbit.alloc";
  case ForbiddenModifierBodyOp::CBitRead:
    return "cbit.read";
  case ForbiddenModifierBodyOp::CBitLoad:
    return "cbit.load";
  case ForbiddenModifierBodyOp::CBitStore:
    return "cbit.store";
  case ForbiddenModifierBodyOp::MemoryLoad:
    return "memref.load";
  case ForbiddenModifierBodyOp::MemoryStore:
    return "memref.store";
  case ForbiddenModifierBodyOp::For:
    return "scf.for";
  case ForbiddenModifierBodyOp::While:
    return "scf.while";
  case ForbiddenModifierBodyOp::If:
    return "scf.if";
  case ForbiddenModifierBodyOp::IndexSwitch:
    return "scf.index_switch";
  }
  llvm_unreachable("unknown forbidden modifier operation");
}

static void emitForbiddenModifierBodyOperation(QCProgramBuilder& builder,
                                               ForbiddenModifierBodyOp kind,
                                               Value argument, Value qubitReg,
                                               Value cbitReg, Value buffer,
                                               Value index, Value bit,
                                               Value value) {
  switch (kind) {
  case ForbiddenModifierBodyOp::Alloc:
    AllocOp::create(builder);
    return;
  case ForbiddenModifierBodyOp::Dealloc:
    DeallocOp::create(builder, argument);
    return;
  case ForbiddenModifierBodyOp::Measure:
    MeasureOp::create(builder, argument);
    return;
  case ForbiddenModifierBodyOp::Reset:
    ResetOp::create(builder, argument);
    return;
  case ForbiddenModifierBodyOp::QubitRegisterLoad:
    memref::LoadOp::create(builder, qubitReg, index);
    return;
  case ForbiddenModifierBodyOp::QubitRegisterStore:
    memref::StoreOp::create(builder, argument, qubitReg, index);
    return;
  case ForbiddenModifierBodyOp::CBitAlloc:
    cbit::AllocOp::create(builder,
                          cbit::RegisterType::get(builder.getContext(), 1),
                          cbit::Initialization::Zero);
    return;
  case ForbiddenModifierBodyOp::CBitRead:
    cbit::ReadOp::create(builder, builder.getI1Type(), cbitReg);
    return;
  case ForbiddenModifierBodyOp::CBitLoad:
    cbit::LoadOp::create(builder, builder.getI1Type(), cbitReg, index);
    return;
  case ForbiddenModifierBodyOp::CBitStore:
    cbit::StoreOp::create(builder, bit, cbitReg, index);
    return;
  case ForbiddenModifierBodyOp::MemoryLoad:
    memref::LoadOp::create(builder, buffer, index);
    return;
  case ForbiddenModifierBodyOp::MemoryStore:
    memref::StoreOp::create(builder, value, buffer, index);
    return;
  case ForbiddenModifierBodyOp::For:
    builder.scfFor(0, 1, 1, [&](Value) { builder.x(argument); });
    return;
  case ForbiddenModifierBodyOp::While:
    builder.scfWhile(
        [&] {
          builder.x(argument);
          builder.scfCondition(
              arith::ConstantOp::create(builder, builder.getBoolAttr(false)));
        },
        [&] { builder.y(argument); });
    return;
  case ForbiddenModifierBodyOp::If:
    builder.scfIf(
        true, [&] { builder.x(argument); }, [&] { builder.y(argument); });
    return;
  case ForbiddenModifierBodyOp::IndexSwitch: {
    const auto caseBody = [&] { builder.x(argument); };
    const auto defaultBody = [&] { builder.y(argument); };
    const SmallVector<int64_t> cases{0};
    const SmallVector<llvm::function_ref<void()>> caseBodies{caseBody};
    builder.scfIndexSwitch(0, cases, caseBodies, defaultBody);
    return;
  }
  }
  llvm_unreachable("unknown forbidden modifier operation");
}

static OwningOpRef<ModuleOp> buildInvalidNestedModifierProgram(
    MLIRContext* context, const VerifierModifierKind modifier,
    ForbiddenModifierBodyOp forbiddenOperation, bool nested) {
  QCProgramBuilder builder(context);
  builder.initialize();
  auto control = builder.allocQubit();
  auto qubitReg = builder.allocQubitRegisterStorage(1);
  auto target = builder.allocQubit();
  auto cbitReg = builder.allocClassicalBitRegister(1);
  auto bit = builder.boolConstant(false);
  auto index = arith::ConstantIndexOp::create(builder, 0);
  auto value = arith::ConstantIntOp::create(builder, builder.getI32Type(), 1);
  auto buffer = memref::AllocOp::create(
      builder, MemRefType::get({1}, builder.getI32Type()));
  const auto modifierBody = [&](Value argument) {
    const auto emit = [&](Value targetArgument) {
      emitForbiddenModifierBodyOperation(builder, forbiddenOperation,
                                         targetArgument, qubitReg, cbitReg,
                                         buffer, index.getResult(), bit, value);
    };
    if (nested) {
      builder.inv(argument, emit);
    } else {
      emit(argument);
    }
  };

  switch (modifier) {
  case VerifierModifierKind::Inv:
    builder.inv(target, modifierBody);
    break;
  case VerifierModifierKind::Ctrl:
    builder.ctrl(control, target, modifierBody);
    break;
  case VerifierModifierKind::Pow:
    builder.pow(2.0, target, modifierBody);
    break;
  }
  return builder.finalize();
}

TEST_F(QCTest, ModifiersRecursivelyRejectEveryForbiddenOperation) {
  constexpr std::array modifiers{
      VerifierModifierKind::Inv,
      VerifierModifierKind::Ctrl,
      VerifierModifierKind::Pow,
  };
  constexpr std::array forbiddenOperations{
      ForbiddenModifierBodyOp::Alloc,
      ForbiddenModifierBodyOp::Dealloc,
      ForbiddenModifierBodyOp::Measure,
      ForbiddenModifierBodyOp::Reset,
      ForbiddenModifierBodyOp::QubitRegisterLoad,
      ForbiddenModifierBodyOp::QubitRegisterStore,
      ForbiddenModifierBodyOp::CBitAlloc,
      ForbiddenModifierBodyOp::CBitRead,
      ForbiddenModifierBodyOp::CBitLoad,
      ForbiddenModifierBodyOp::CBitStore,
      ForbiddenModifierBodyOp::MemoryLoad,
      ForbiddenModifierBodyOp::MemoryStore,
      ForbiddenModifierBodyOp::For,
      ForbiddenModifierBodyOp::While,
      ForbiddenModifierBodyOp::If,
      ForbiddenModifierBodyOp::IndexSwitch,
  };

  for (auto modifier : modifiers) {
    for (const auto forbiddenOperation : forbiddenOperations) {
      for (bool nested : {false, true}) {
        SCOPED_TRACE(testing::Message() << "nested=" << nested);
        SCOPED_TRACE(testing::Message()
                     << "modifier=" << modifierName(modifier).str()
                     << ", operation="
                     << forbiddenOperationName(forbiddenOperation).str());
        auto moduleOp = buildInvalidNestedModifierProgram(
            context.get(), modifier, forbiddenOperation, nested);
        ASSERT_TRUE(moduleOp);
        // Check the modifier contract independently of program allocation
        // scope.
        mlir::mqt::removeEntryPoint(mlir::mqt::getEntryPoint(*moduleOp));

        bool sawExpectedDiagnostic = false;
        ScopedDiagnosticHandler handler(
            context.get(), [&](Diagnostic& diagnostic) {
              sawExpectedDiagnostic |=
                  StringRef(diagnostic.str())
                      .contains(
                          "body must contain only unitary operations and "
                          "memory-effect-free classical operations without "
                          "regions");
              return success();
            });
        EXPECT_TRUE(failed(verify(*moduleOp)));
        EXPECT_TRUE(sawExpectedDiagnostic);
      }
    }
  }
}

static OwningOpRef<ModuleOp> buildInvalidModifierCaptureProgram(
    MLIRContext* context, const VerifierModifierKind modifier,
    const bool registerBacked, const bool nested) {
  QCProgramBuilder builder(context);
  builder.initialize();
  Value target;
  Value captured;
  if (registerBacked) {
    auto reg = builder.allocQubitRegisterStorage(2);
    target = builder.loadQubit(reg, arith::ConstantIndexOp::create(builder, 0));
    captured =
        builder.loadQubit(reg, arith::ConstantIndexOp::create(builder, 1));
  } else {
    target = builder.allocQubit();
    captured = builder.allocQubit();
  }
  auto control = builder.allocQubit();
  const auto modifierBody = [&](Value) {
    if (nested) {
      builder.scfIf(true, [&] { builder.x(captured); });
      return;
    }
    builder.x(captured);
  };

  switch (modifier) {
  case VerifierModifierKind::Inv:
    builder.inv(target, modifierBody);
    break;
  case VerifierModifierKind::Ctrl:
    builder.ctrl(control, target, modifierBody);
    break;
  case VerifierModifierKind::Pow:
    builder.pow(2.0, target, modifierBody);
    break;
  }
  return builder.finalize();
}

TEST_F(QCTest, ModifierArgumentsMustMatchTargets) {
  ScopedDiagnosticHandler handler(context.get(),
                                  [](Diagnostic&) { return success(); });
  EXPECT_FALSE(parseSourceString<ModuleOp>(R"mlir(
    func.func @test(%input: !qc.qubit) {
      "qc.inv"(%input) ({
      ^bb0(%first: !qc.qubit, %extra: !qc.qubit):
        qc.x %extra : !qc.qubit
        qc.yield
      }) : (!qc.qubit) -> ()
      return
    }
  )mlir",
                                           context.get()));
}

TEST_F(QCTest, ModifiersRejectDirectAndNestedQubitCaptures) {
  constexpr std::array modifiers{
      VerifierModifierKind::Inv,
      VerifierModifierKind::Ctrl,
      VerifierModifierKind::Pow,
  };

  for (const auto modifier : modifiers) {
    for (const bool registerBacked : {false, true}) {
      for (const bool nested : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << "modifier=" << modifierName(modifier).str()
                     << ", register_backed=" << registerBacked
                     << ", nested=" << nested);
        auto moduleOp = buildInvalidModifierCaptureProgram(
            context.get(), modifier, registerBacked, nested);
        ASSERT_TRUE(moduleOp);

        bool sawExpectedDiagnostic = false;
        ScopedDiagnosticHandler handler(
            context.get(), [&](Diagnostic& diagnostic) {
              sawExpectedDiagnostic |=
                  StringRef(diagnostic.str())
                      .contains("body must not capture qubits from above; use "
                                "only its aliased block arguments");
              return success();
            });
        EXPECT_TRUE(failed(verify(*moduleOp)));
        EXPECT_TRUE(sawExpectedDiagnostic);
      }
    }
  }
}

// QC/Modifiers/CtrlOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCCtrlOpTest, QCTest,
    testing::Values(
        QCTestCase{"TrivialCtrl", MQT_NAMED_BUILDER(trivialCtrl),
                   MQT_NAMED_BUILDER(rxx)},
        QCTestCase{"EmptyCtrl", MQT_NAMED_BUILDER(emptyCtrl),
                   MQT_NAMED_BUILDER(rxx)},
        QCTestCase{"NestedCtrl", MQT_NAMED_BUILDER(nestedCtrl),
                   MQT_NAMED_BUILDER(multipleControlledRxx)},
        QCTestCase{"TripleNestedCtrl", MQT_NAMED_BUILDER(tripleNestedCtrl),
                   MQT_NAMED_BUILDER(tripleControlledRxx)},
        QCTestCase{"CtrlInvSandwich", MQT_NAMED_BUILDER(ctrlInvSandwich),
                   MQT_NAMED_BUILDER(multipleControlledRxx)},
        QCTestCase{"DoubleNestedCtrlTwoQubits",
                   MQT_NAMED_BUILDER(doubleNestedCtrlTwoQubits),
                   MQT_NAMED_BUILDER(fourControlledRxx)},
        QCTestCase{"NestedCtrlTwo", MQT_NAMED_BUILDER(nestedCtrlTwo),
                   MQT_NAMED_BUILDER(ctrlTwo)},
        QCTestCase{"ModifierBodyReuseReordered",
                   MQT_NAMED_BUILDER(modifierBodyReuseReordered),
                   MQT_NAMED_BUILDER(modifierBodyReuseReorderedRef)}));

/// A power modifier with a qubit that its body does not use.
static Value powWithUnusedQubit(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(2);
  b.pow(2.0, {q[0], q[1]}, [&](ValueRange qubits) { b.barrier(qubits[0]); });
  return measureRegister(b, q.qubits);
}

// QC/Modifiers/PowOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCPowOpTest, QCTest,
    testing::Values(
        QCTestCase{"Pow1Inline", MQT_NAMED_BUILDER(pow1Inline),
                   MQT_NAMED_BUILDER(rx)},
        QCTestCase{"Pow0Erase", MQT_NAMED_BUILDER(pow0Erase),
                   MQT_NAMED_BUILDER(alloc1QubitRegister)},
        QCTestCase{"Pow0Two", MQT_NAMED_BUILDER(pow0Two),
                   MQT_NAMED_BUILDER(allocQubitRegister)},
        QCTestCase{"EmptyPow", MQT_NAMED_BUILDER(emptyPow),
                   MQT_NAMED_BUILDER(rxx)},
        QCTestCase{"NestedPow", MQT_NAMED_BUILDER(nestedPow),
                   MQT_NAMED_BUILDER(powSingleExponent)},
        QCTestCase{"PowRxxFold", MQT_NAMED_BUILDER(powRxx),
                   MQT_NAMED_BUILDER(powRxxRef)},
        QCTestCase{"NegPowRx", MQT_NAMED_BUILDER(negPowRx),
                   MQT_NAMED_BUILDER(powRxNeg)},
        QCTestCase{"InvPowRx", MQT_NAMED_BUILDER(invPowRx),
                   MQT_NAMED_BUILDER(powRxNeg)},
        QCTestCase{"InvPowReordered", MQT_NAMED_BUILDER(invPowReordered),
                   MQT_NAMED_BUILDER(invPowReorderedRef)},
        QCTestCase{"MergeNestedPowReordered",
                   MQT_NAMED_BUILDER(mergeNestedPowReordered),
                   MQT_NAMED_BUILDER(mergeNestedPowReorderedRef)},
        QCTestCase{"PowCtrlRx", MQT_NAMED_BUILDER(powCtrlRx),
                   MQT_NAMED_BUILDER(ctrlPowRx)},
        QCTestCase{"NegPowInvIswap", MQT_NAMED_BUILDER(negPowInvIswap),
                   MQT_NAMED_BUILDER(negPowInvIswapRef)},
        QCTestCase{"InvPowHFrac", MQT_NAMED_BUILDER(invPowHFrac),
                   MQT_NAMED_BUILDER(powHFracNeg)},
        QCTestCase{"InvPowEvenH", MQT_NAMED_BUILDER(invPowEvenH),
                   MQT_NAMED_BUILDER(alloc1QubitRegister)},
        QCTestCase{"InvPowEvenSwap", MQT_NAMED_BUILDER(invPowEvenSwap),
                   MQT_NAMED_BUILDER(allocQubitRegister)},
        QCTestCase{"InvPowSquaredZ", MQT_NAMED_BUILDER(invPowSquaredZ),
                   MQT_NAMED_BUILDER(alloc1QubitRegister)},
        QCTestCase{"CtrlPowSxExpands", MQT_NAMED_BUILDER(ctrlPowSx),
                   MQT_NAMED_BUILDER(ctrlPowSxRef)},
        QCTestCase{"PowWithUnusedQubit", MQT_NAMED_BUILDER(powWithUnusedQubit),
                   MQT_NAMED_BUILDER(twoQubitsOneBarrier)}));

TEST_F(QCTest, PowExponentIsUnitaryParameter) {
  auto program =
      ::mqt::test::buildMLIRProgram(context.get(), MQT_NAMED_BUILDER(powRxx));
  ASSERT_TRUE(program);

  auto funcOp = cast<func::FuncOp>(program->getBody()->front());
  auto powOp = *funcOp.getBody().getOps<PowOp>().begin();
  auto unitary = cast<UnitaryOpInterface>(powOp.getOperation());
  EXPECT_EQ(unitary.getNumParams(), 1);
  EXPECT_EQ(unitary.getParameter(0), powOp.getExponent());
  ASSERT_EQ(unitary.getParameters().size(), 1);
  EXPECT_EQ(unitary.getParameters().front(), powOp.getExponent());
}

TEST_F(QCTest, PositiveIntegralPowUCanonicalizes) {
  for (const double exponent : {2.0, 3.0, 17.0}) {
    auto program = QCProgramBuilder::build(context.get(), [&](auto& builder) {
      auto q = builder.allocQubitRegister(1);
      builder.pow(exponent, q[0],
                  [&](Value arg) { builder.u(0.1, 0.2, 0.3, arg); });
      return builder.measure(q[0]);
    });
    ASSERT_TRUE(program);

    ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
    ASSERT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
    size_t powCount = 0;
    program->walk([&](PowOp) { ++powCount; });
    EXPECT_EQ(powCount, 0U);
  }
}

TEST_F(QCTest, PowUWithDynamicParameterDoesNotCanonicalize) {
  auto program = QCProgramBuilder::build(context.get(), [&](auto& builder) {
    auto q = builder.allocQubitRegister(1);
    builder.pow(2.0, q[0], [&](Value arg) { builder.u(0.1, 0.2, 0.3, arg); });
    return builder.measure(q[0]);
  });
  ASSERT_TRUE(program);

  auto funcOp = cast<func::FuncOp>(program->getBody()->front());
  ASSERT_TRUE(succeeded(funcOp.insertArgument(
      0, Float64Type::get(context.get()), {}, funcOp.getLoc())));
  auto powOp = *funcOp.getBody().getOps<PowOp>().begin();
  auto uOp = *powOp.getBody()->getOps<UOp>().begin();
  uOp.getThetaMutable().assign(funcOp.getArgument(0));

  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  ASSERT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
  size_t powCount = 0;
  program->walk([&](PowOp) { ++powCount; });
  EXPECT_EQ(powCount, 1U);
}

TEST_F(QCTest, FractionalPowUDoesNotCanonicalize) {
  auto program = QCProgramBuilder::build(context.get(), [&](auto& builder) {
    auto q = builder.allocQubitRegister(1);
    builder.pow(0.5, q[0], [&](Value arg) { builder.u(0.1, 0.2, 0.3, arg); });
    return builder.measure(q[0]);
  });
  ASSERT_TRUE(program);

  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  ASSERT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
  size_t powCount = 0;
  program->walk([&](PowOp) { ++powCount; });
  EXPECT_EQ(powCount, 1U);
}

TEST_F(QCTest, NestedPowerOfSquaredPauliIsIdentity) {
  auto program = ::mqt::test::buildMLIRProgram(
      context.get(), MQT_NAMED_BUILDER(nestedPowBranchCut));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  ASSERT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
  EXPECT_TRUE(verify(*program).succeeded());

  size_t unitaryCount = 0;
  program->walk([&](UnitaryOpInterface) { ++unitaryCount; });
  EXPECT_EQ(unitaryCount, 0U);
}

// Fractional H powers use the same rotation and phase lowering as runtime
// exponents. Full-matrix equivalence is covered by the DD functionality tests.
TEST_F(QCTest, NegPowHExpands) {
  auto program =
      ::mqt::test::buildMLIRProgram(context.get(), MQT_NAMED_BUILDER(negPowH));
  ASSERT_TRUE(program);
  EXPECT_TRUE(verify(*program).succeeded());
  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  EXPECT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
  EXPECT_TRUE(verify(*program).succeeded());

  int powCount = 0;
  program->walk([&](PowOp) { ++powCount; });
  EXPECT_EQ(powCount, 0);
}

// A multi-unitary pow body (pow(2){x; rxx}) is left untouched by the cleanup
// pipeline. Verify the pow and both body unitaries survive.
TEST_F(QCTest, PowTwoSurvives) {
  auto program =
      ::mqt::test::buildMLIRProgram(context.get(), MQT_NAMED_BUILDER(powTwo));
  ASSERT_TRUE(program);
  EXPECT_TRUE(verify(*program).succeeded());
  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  EXPECT_TRUE(runQCCleanupPipeline(program.get()).succeeded());
  EXPECT_TRUE(verify(*program).succeeded());

  int powCount = 0;
  size_t bodyUnitaries = 0;
  program->walk([&](PowOp op) {
    ++powCount;
    bodyUnitaries = op.getNumBodyUnitaries();
  });
  EXPECT_EQ(powCount, 1) << "multi-unitary PowOp must survive the pipeline";
  EXPECT_EQ(bodyUnitaries, 2U) << "both body unitaries must be preserved";
}

// QC/Modifiers/InvOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCInvOpTest, QCTest,
    testing::Values(QCTestCase{"EmptyInv", MQT_NAMED_BUILDER(emptyInv),
                               MQT_NAMED_BUILDER(rxx)},
                    QCTestCase{"NestedInv", MQT_NAMED_BUILDER(nestedInv),
                               MQT_NAMED_BUILDER(rxx)},
                    QCTestCase{"TripleNestedInv",
                               MQT_NAMED_BUILDER(tripleNestedInv),
                               MQT_NAMED_BUILDER(rxx)},
                    QCTestCase{"InvControlSandwich",
                               MQT_NAMED_BUILDER(invCtrlSandwich),
                               MQT_NAMED_BUILDER(singleControlledRxx)},
                    QCTestCase{"InverseT", MQT_NAMED_BUILDER(inverseT),
                               MQT_NAMED_BUILDER(tdg)}));

// QC/Operations/MeasureOp.cpp

// QC/Operations/ResetOp.cpp

// QC/Operations/StandardGates/BarrierOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCBarrierOpTest, QCTest,
    testing::Values(QCTestCase{"SingleControlledBarrier",
                               MQT_NAMED_BUILDER(singleControlledBarrier),
                               MQT_NAMED_BUILDER(twoQubitsOneBarrier)},
                    QCTestCase{"InverseBarrier",
                               MQT_NAMED_BUILDER(inverseBarrier),
                               MQT_NAMED_BUILDER(barrier)},
                    QCTestCase{"PowBarrier", MQT_NAMED_BUILDER(powBarrier),
                               MQT_NAMED_BUILDER(barrier)}));

// QC/Operations/StandardGates/DcxOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCDCXOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledDCX",
                               MQT_NAMED_BUILDER(nestedControlledDcx),
                               MQT_NAMED_BUILDER(multipleControlledDcx)},
                    QCTestCase{"TrivialControlledDCX",
                               MQT_NAMED_BUILDER(trivialControlledDcx),
                               MQT_NAMED_BUILDER(dcx)},
                    QCTestCase{"InverseDCX", MQT_NAMED_BUILDER(inverseDcx),
                               MQT_NAMED_BUILDER(dcx)},
                    QCTestCase{"InverseMultipleControlledDCX",
                               MQT_NAMED_BUILDER(inverseMultipleControlledDcx),
                               MQT_NAMED_BUILDER(multipleControlledDcx)}));

// QC/Operations/StandardGates/EcrOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCECROpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledECR",
                               MQT_NAMED_BUILDER(nestedControlledEcr),
                               MQT_NAMED_BUILDER(multipleControlledEcr)},
                    QCTestCase{"TrivialControlledECR",
                               MQT_NAMED_BUILDER(trivialControlledEcr),
                               MQT_NAMED_BUILDER(ecr)},
                    QCTestCase{"InverseECR", MQT_NAMED_BUILDER(inverseEcr),
                               MQT_NAMED_BUILDER(ecr)},
                    QCTestCase{"InverseMultipleControlledECR",
                               MQT_NAMED_BUILDER(inverseMultipleControlledEcr),
                               MQT_NAMED_BUILDER(multipleControlledEcr)},
                    QCTestCase{"PowEvenECR", MQT_NAMED_BUILDER(powEvenEcr),
                               MQT_NAMED_BUILDER(allocQubitRegister)},
                    QCTestCase{"PowOddECR", MQT_NAMED_BUILDER(powOddEcr),
                               MQT_NAMED_BUILDER(ecr)}));

// QC/Operations/StandardGates/GphaseOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCGPhaseOpTest, QCTest,
    testing::Values(
        QCTestCase{"SingleControlledGlobalPhase",
                   MQT_NAMED_BUILDER(singleControlledGlobalPhase),
                   MQT_NAMED_BUILDER(p)},
        QCTestCase{"MultipleControlledGlobalPhase",
                   MQT_NAMED_BUILDER(multipleControlledGlobalPhase),
                   MQT_NAMED_BUILDER(multipleControlledP)},
        QCTestCase{"NestedControlledGlobalPhase",
                   MQT_NAMED_BUILDER(nestedControlledGlobalPhase),
                   MQT_NAMED_BUILDER(singleControlledP)},
        QCTestCase{"TrivialControlledGlobalPhase",
                   MQT_NAMED_BUILDER(trivialControlledGlobalPhase),
                   MQT_NAMED_BUILDER(globalPhaseAndMeasure)},
        QCTestCase{"InverseGlobalPhase", MQT_NAMED_BUILDER(inverseGlobalPhase),
                   MQT_NAMED_BUILDER(globalPhase)},
        QCTestCase{"InverseMultipleControlledGlobalPhase",
                   MQT_NAMED_BUILDER(inverseMultipleControlledGlobalPhase),
                   MQT_NAMED_BUILDER(multipleControlledP)},
        QCTestCase{"PowGphaseScaled", MQT_NAMED_BUILDER(powGphaseScaled),
                   MQT_NAMED_BUILDER(powGphaseScaledRef)},
        QCTestCase{"NegPowGphase", MQT_NAMED_BUILDER(negPowGphase),
                   MQT_NAMED_BUILDER(negPowGphaseRef)}));

// QC/Operations/StandardGates/HOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCHOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledH",
                               MQT_NAMED_BUILDER(nestedControlledH),
                               MQT_NAMED_BUILDER(multipleControlledH)},
                    QCTestCase{"TrivialControlledH",
                               MQT_NAMED_BUILDER(trivialControlledH),
                               MQT_NAMED_BUILDER(h)},
                    QCTestCase{"InverseH", MQT_NAMED_BUILDER(inverseH),
                               MQT_NAMED_BUILDER(h)},
                    QCTestCase{"InverseMultipleControlledH",
                               MQT_NAMED_BUILDER(inverseMultipleControlledH),
                               MQT_NAMED_BUILDER(multipleControlledH)},
                    QCTestCase{"PowEvenH", MQT_NAMED_BUILDER(powEvenH),
                               MQT_NAMED_BUILDER(alloc1QubitRegister)},
                    QCTestCase{"PowOddH", MQT_NAMED_BUILDER(powOddH),
                               MQT_NAMED_BUILDER(h)}));

// QC/Operations/StandardGates/IdOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCIDOpTest, QCTest,
    testing::Values(
        QCTestCase{"SingleControlledIdentity",
                   MQT_NAMED_BUILDER(singleControlledIdentity),
                   MQT_NAMED_BUILDER(twoQubitsOneIdentity)},
        QCTestCase{"MultipleControlledIdentity",
                   MQT_NAMED_BUILDER(multipleControlledIdentity),
                   MQT_NAMED_BUILDER(threeQubitsOneIdentity)},
        QCTestCase{"NestedControlledIdentity",
                   MQT_NAMED_BUILDER(nestedControlledIdentity),
                   MQT_NAMED_BUILDER(threeQubitsOneIdentity)},
        QCTestCase{"TrivialControlledIdentity",
                   MQT_NAMED_BUILDER(trivialControlledIdentity),
                   MQT_NAMED_BUILDER(identity)},
        QCTestCase{"InverseIdentity", MQT_NAMED_BUILDER(inverseIdentity),
                   MQT_NAMED_BUILDER(identity)},
        QCTestCase{"InverseMultipleControlledIdentity",
                   MQT_NAMED_BUILDER(inverseMultipleControlledIdentity),
                   MQT_NAMED_BUILDER(threeQubitsOneIdentity)},
        QCTestCase{"PowId", MQT_NAMED_BUILDER(powId),
                   MQT_NAMED_BUILDER(identity)}));

// QC/Operations/StandardGates/IswapOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCiSWAPOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControllediSWAP",
                               MQT_NAMED_BUILDER(nestedControlledIswap),
                               MQT_NAMED_BUILDER(multipleControlledIswap)},
                    QCTestCase{"TrivialControllediSWAP",
                               MQT_NAMED_BUILDER(trivialControlledIswap),
                               MQT_NAMED_BUILDER(iswap)},
                    QCTestCase{"PowHalfiSWAP", MQT_NAMED_BUILDER(powHalfIswap),
                               MQT_NAMED_BUILDER(powHalfIswapRef)}));

// QC/Operations/StandardGates/POp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCPOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledP",
                               MQT_NAMED_BUILDER(nestedControlledP),
                               MQT_NAMED_BUILDER(multipleControlledP)},
                    QCTestCase{"TrivialControlledP",
                               MQT_NAMED_BUILDER(trivialControlledP),
                               MQT_NAMED_BUILDER(p)},
                    QCTestCase{"InverseP", MQT_NAMED_BUILDER(inverseP),
                               MQT_NAMED_BUILDER(p)},
                    QCTestCase{"InverseMultipleControlledP",
                               MQT_NAMED_BUILDER(inverseMultipleControlledP),
                               MQT_NAMED_BUILDER(multipleControlledP)}));

// QC/Operations/StandardGates/RCCXOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRCCXOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRCCX",
                               MQT_NAMED_BUILDER(nestedControlledRccx),
                               MQT_NAMED_BUILDER(multipleControlledRccx)},
                    QCTestCase{"TrivialControlledRCCX",
                               MQT_NAMED_BUILDER(trivialControlledRccx),
                               MQT_NAMED_BUILDER(rccx)},
                    QCTestCase{"InverseRCCX", MQT_NAMED_BUILDER(inverseRccx),
                               MQT_NAMED_BUILDER(rccx)},
                    QCTestCase{"PowEvenRCCX", MQT_NAMED_BUILDER(powEvenRccx),
                               MQT_NAMED_BUILDER(alloc3QubitRegister)},
                    QCTestCase{"PowOddRCCX", MQT_NAMED_BUILDER(powOddRccx),
                               MQT_NAMED_BUILDER(rccx)},
                    QCTestCase{"InverseMultipleControlledRCCX",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRccx),
                               MQT_NAMED_BUILDER(multipleControlledRccx)}));

// QC/Operations/StandardGates/ROp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCROpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledR",
                               MQT_NAMED_BUILDER(nestedControlledR),
                               MQT_NAMED_BUILDER(multipleControlledR)},
                    QCTestCase{"TrivialControlledR",
                               MQT_NAMED_BUILDER(trivialControlledR),
                               MQT_NAMED_BUILDER(r)},
                    QCTestCase{"InverseR", MQT_NAMED_BUILDER(inverseR),
                               MQT_NAMED_BUILDER(r)},
                    QCTestCase{"InverseMultipleControlledR",
                               MQT_NAMED_BUILDER(inverseMultipleControlledR),
                               MQT_NAMED_BUILDER(multipleControlledR)},
                    QCTestCase{"PowRScaled", MQT_NAMED_BUILDER(powRScaled),
                               MQT_NAMED_BUILDER(powRScaledRef)}));

// QC/Operations/StandardGates/RxOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRXOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRX",
                               MQT_NAMED_BUILDER(nestedControlledRx),
                               MQT_NAMED_BUILDER(multipleControlledRx)},
                    QCTestCase{"TrivialControlledRX",
                               MQT_NAMED_BUILDER(trivialControlledRx),
                               MQT_NAMED_BUILDER(rx)},
                    QCTestCase{"InverseRX", MQT_NAMED_BUILDER(inverseRx),
                               MQT_NAMED_BUILDER(rx)},
                    QCTestCase{"InverseMultipleControlledRX",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRx),
                               MQT_NAMED_BUILDER(multipleControlledRx)},
                    QCTestCase{"PowRxScaled", MQT_NAMED_BUILDER(powRxScaled),
                               MQT_NAMED_BUILDER(rxScaled)}));

// QC/Operations/StandardGates/RxxOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRXXOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRXX",
                               MQT_NAMED_BUILDER(nestedControlledRxx),
                               MQT_NAMED_BUILDER(multipleControlledRxx)},
                    QCTestCase{"TrivialControlledRXX",
                               MQT_NAMED_BUILDER(trivialControlledRxx),
                               MQT_NAMED_BUILDER(rxx)},
                    QCTestCase{"InverseRXX", MQT_NAMED_BUILDER(inverseRxx),
                               MQT_NAMED_BUILDER(rxx)},
                    QCTestCase{"InverseMultipleControlledRXX",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRxx),
                               MQT_NAMED_BUILDER(multipleControlledRxx)}));

// QC/Operations/StandardGates/RyOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRYOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRY",
                               MQT_NAMED_BUILDER(nestedControlledRy),
                               MQT_NAMED_BUILDER(multipleControlledRy)},
                    QCTestCase{"TrivialControlledRY",
                               MQT_NAMED_BUILDER(trivialControlledRy),
                               MQT_NAMED_BUILDER(ry)},
                    QCTestCase{"InverseRY", MQT_NAMED_BUILDER(inverseRy),
                               MQT_NAMED_BUILDER(ry)},
                    QCTestCase{"InverseMultipleControlledRY",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRy),
                               MQT_NAMED_BUILDER(multipleControlledRy)}));

// QC/Operations/StandardGates/RyyOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRYYOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRYY",
                               MQT_NAMED_BUILDER(nestedControlledRyy),
                               MQT_NAMED_BUILDER(multipleControlledRyy)},
                    QCTestCase{"TrivialControlledRYY",
                               MQT_NAMED_BUILDER(trivialControlledRyy),
                               MQT_NAMED_BUILDER(ryy)},
                    QCTestCase{"InverseRYY", MQT_NAMED_BUILDER(inverseRyy),
                               MQT_NAMED_BUILDER(ryy)},
                    QCTestCase{"InverseMultipleControlledRYY",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRyy),
                               MQT_NAMED_BUILDER(multipleControlledRyy)}));

// QC/Operations/StandardGates/RzOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRZOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRZ",
                               MQT_NAMED_BUILDER(nestedControlledRz),
                               MQT_NAMED_BUILDER(multipleControlledRz)},
                    QCTestCase{"TrivialControlledRZ",
                               MQT_NAMED_BUILDER(trivialControlledRz),
                               MQT_NAMED_BUILDER(rz)},
                    QCTestCase{"InverseRZ", MQT_NAMED_BUILDER(inverseRz),
                               MQT_NAMED_BUILDER(rz)},
                    QCTestCase{"InverseMultipleControlledRZ",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRz),
                               MQT_NAMED_BUILDER(multipleControlledRz)}));

// QC/Operations/StandardGates/RzxOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRZXOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRZX",
                               MQT_NAMED_BUILDER(nestedControlledRzx),
                               MQT_NAMED_BUILDER(multipleControlledRzx)},
                    QCTestCase{"TrivialControlledRZX",
                               MQT_NAMED_BUILDER(trivialControlledRzx),
                               MQT_NAMED_BUILDER(rzx)},
                    QCTestCase{"InverseRZX", MQT_NAMED_BUILDER(inverseRzx),
                               MQT_NAMED_BUILDER(rzx)},
                    QCTestCase{"InverseMultipleControlledRZX",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRzx),
                               MQT_NAMED_BUILDER(multipleControlledRzx)}));

// QC/Operations/StandardGates/RzzOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCRZZOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledRZZ",
                               MQT_NAMED_BUILDER(nestedControlledRzz),
                               MQT_NAMED_BUILDER(multipleControlledRzz)},
                    QCTestCase{"TrivialControlledRZZ",
                               MQT_NAMED_BUILDER(trivialControlledRzz),
                               MQT_NAMED_BUILDER(rzz)},
                    QCTestCase{"InverseRZZ", MQT_NAMED_BUILDER(inverseRzz),
                               MQT_NAMED_BUILDER(rzz)},
                    QCTestCase{"InverseMultipleControlledRZZ",
                               MQT_NAMED_BUILDER(inverseMultipleControlledRzz),
                               MQT_NAMED_BUILDER(multipleControlledRzz)}));

// QC/Operations/StandardGates/SOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCSOpTest, QCTest,
    testing::Values(
        QCTestCase{"NestedControlledS", MQT_NAMED_BUILDER(nestedControlledS),
                   MQT_NAMED_BUILDER(multipleControlledS)},
        QCTestCase{"TrivialControlledS", MQT_NAMED_BUILDER(trivialControlledS),
                   MQT_NAMED_BUILDER(s)},
        QCTestCase{"InverseS", MQT_NAMED_BUILDER(inverseS),
                   MQT_NAMED_BUILDER(sdg)},
        QCTestCase{"InverseMultipleControlledS",
                   MQT_NAMED_BUILDER(inverseMultipleControlledS),
                   MQT_NAMED_BUILDER(multipleControlledSdg)},
        QCTestCase{"PowTwoS", MQT_NAMED_BUILDER(powTwoS), MQT_NAMED_BUILDER(z)},
        QCTestCase{"PowFourSErase", MQT_NAMED_BUILDER(powFourS),
                   MQT_NAMED_BUILDER(alloc1QubitRegister)},
        QCTestCase{"PowHalfSToT", MQT_NAMED_BUILDER(powHalfS),
                   MQT_NAMED_BUILDER(t_)},
        QCTestCase{"PowThirdSToP", MQT_NAMED_BUILDER(powThirdS),
                   MQT_NAMED_BUILDER(powThirdSRef)}));

// QC/Operations/StandardGates/SdgOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCSdgOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledSdg",
                               MQT_NAMED_BUILDER(nestedControlledSdg),
                               MQT_NAMED_BUILDER(multipleControlledSdg)},
                    QCTestCase{"TrivialControlledSdg",
                               MQT_NAMED_BUILDER(trivialControlledSdg),
                               MQT_NAMED_BUILDER(sdg)},
                    QCTestCase{"InverseSdg", MQT_NAMED_BUILDER(inverseSdg),
                               MQT_NAMED_BUILDER(s)},
                    QCTestCase{"InverseMultipleControlledSdg",
                               MQT_NAMED_BUILDER(inverseMultipleControlledSdg),
                               MQT_NAMED_BUILDER(multipleControlledS)},
                    QCTestCase{"PowTwoSdg", MQT_NAMED_BUILDER(powTwoSdg),
                               MQT_NAMED_BUILDER(z)},
                    QCTestCase{"PowHalfSdgToTdg", MQT_NAMED_BUILDER(powHalfSdg),
                               MQT_NAMED_BUILDER(tdg)},
                    QCTestCase{"PowThirdSdgToP", MQT_NAMED_BUILDER(powThirdSdg),
                               MQT_NAMED_BUILDER(powThirdSdgRef)}));

// QC/Operations/StandardGates/SwapOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCSWAPOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledSWAP",
                               MQT_NAMED_BUILDER(nestedControlledSwap),
                               MQT_NAMED_BUILDER(multipleControlledSwap)},
                    QCTestCase{"TrivialControlledSWAP",
                               MQT_NAMED_BUILDER(trivialControlledSwap),
                               MQT_NAMED_BUILDER(swap)},
                    QCTestCase{"InverseSWAP", MQT_NAMED_BUILDER(inverseSwap),
                               MQT_NAMED_BUILDER(swap)},
                    QCTestCase{"InverseMultipleControlledSWAP",
                               MQT_NAMED_BUILDER(inverseMultipleControlledSwap),
                               MQT_NAMED_BUILDER(multipleControlledSwap)},
                    QCTestCase{"PowEvenSWAP", MQT_NAMED_BUILDER(powEvenSwap),
                               MQT_NAMED_BUILDER(allocQubitRegister)},
                    QCTestCase{"PowOddSWAP", MQT_NAMED_BUILDER(powOddSwap),
                               MQT_NAMED_BUILDER(swap)}));

// QC/Operations/StandardGates/SxOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCSXOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledSX",
                               MQT_NAMED_BUILDER(nestedControlledSx),
                               MQT_NAMED_BUILDER(multipleControlledSx)},
                    QCTestCase{"TrivialControlledSX",
                               MQT_NAMED_BUILDER(trivialControlledSx),
                               MQT_NAMED_BUILDER(sx)},
                    QCTestCase{"InverseSX", MQT_NAMED_BUILDER(inverseSx),
                               MQT_NAMED_BUILDER(sxdg)},
                    QCTestCase{"InverseMultipleControlledSX",
                               MQT_NAMED_BUILDER(inverseMultipleControlledSx),
                               MQT_NAMED_BUILDER(multipleControlledSxdg)},
                    QCTestCase{"PowTwoSX", MQT_NAMED_BUILDER(powTwoSx),
                               MQT_NAMED_BUILDER(powTwoSxRef)},
                    QCTestCase{"PowThirdSxGeneral",
                               MQT_NAMED_BUILDER(powThirdSx),
                               MQT_NAMED_BUILDER(powThirdSxRef)}));

// QC/Operations/StandardGates/SxdgOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCSXdgOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledSXdg",
                               MQT_NAMED_BUILDER(nestedControlledSxdg),
                               MQT_NAMED_BUILDER(multipleControlledSxdg)},
                    QCTestCase{"TrivialControlledSXdg",
                               MQT_NAMED_BUILDER(trivialControlledSxdg),
                               MQT_NAMED_BUILDER(sxdg)},
                    QCTestCase{"InverseSXdg", MQT_NAMED_BUILDER(inverseSxdg),
                               MQT_NAMED_BUILDER(sx)},
                    QCTestCase{"InverseMultipleControlledSXdg",
                               MQT_NAMED_BUILDER(inverseMultipleControlledSxdg),
                               MQT_NAMED_BUILDER(multipleControlledSx)},
                    QCTestCase{"PowTwoSXdg", MQT_NAMED_BUILDER(powTwoSxdg),
                               MQT_NAMED_BUILDER(powTwoSxdgRef)},
                    QCTestCase{"PowThirdSxdgGeneral",
                               MQT_NAMED_BUILDER(powThirdSxdg),
                               MQT_NAMED_BUILDER(powThirdSxdgRef)}));

// QC/Operations/StandardGates/TOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCTOpTest, QCTest,
    testing::Values(
        QCTestCase{"NestedControlledT", MQT_NAMED_BUILDER(nestedControlledT),
                   MQT_NAMED_BUILDER(multipleControlledT)},
        QCTestCase{"TrivialControlledT", MQT_NAMED_BUILDER(trivialControlledT),
                   MQT_NAMED_BUILDER(t_)},
        QCTestCase{"InverseT", MQT_NAMED_BUILDER(inverseT),
                   MQT_NAMED_BUILDER(tdg)},
        QCTestCase{"InverseMultipleControlledT",
                   MQT_NAMED_BUILDER(inverseMultipleControlledT),
                   MQT_NAMED_BUILDER(multipleControlledTdg)},
        QCTestCase{"PowTwoT", MQT_NAMED_BUILDER(powTwoT), MQT_NAMED_BUILDER(s)},
        QCTestCase{"PowThirdTToP", MQT_NAMED_BUILDER(powThirdT),
                   MQT_NAMED_BUILDER(powThirdTRef)}));

// QC/Operations/StandardGates/TdgOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCTdgOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledTdg",
                               MQT_NAMED_BUILDER(nestedControlledTdg),
                               MQT_NAMED_BUILDER(multipleControlledTdg)},
                    QCTestCase{"TrivialControlledTdg",
                               MQT_NAMED_BUILDER(trivialControlledTdg),
                               MQT_NAMED_BUILDER(tdg)},
                    QCTestCase{"InverseTdg", MQT_NAMED_BUILDER(inverseTdg),
                               MQT_NAMED_BUILDER(t_)},
                    QCTestCase{"InverseMultipleControlledTdg",
                               MQT_NAMED_BUILDER(inverseMultipleControlledTdg),
                               MQT_NAMED_BUILDER(multipleControlledT)},
                    QCTestCase{"PowTwoTdg", MQT_NAMED_BUILDER(powTwoTdg),
                               MQT_NAMED_BUILDER(sdg)},
                    QCTestCase{"PowThirdTdgToP", MQT_NAMED_BUILDER(powThirdTdg),
                               MQT_NAMED_BUILDER(powThirdTdgRef)}));

// QC/Operations/StandardGates/U2Op.cpp
INSTANTIATE_TEST_SUITE_P(
    QCU2OpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledU2",
                               MQT_NAMED_BUILDER(nestedControlledU2),
                               MQT_NAMED_BUILDER(multipleControlledU2)},
                    QCTestCase{"TrivialControlledU2",
                               MQT_NAMED_BUILDER(trivialControlledU2),
                               MQT_NAMED_BUILDER(u2)}));

// QC/Operations/StandardGates/UOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCUOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledU",
                               MQT_NAMED_BUILDER(nestedControlledU),
                               MQT_NAMED_BUILDER(multipleControlledU)},
                    QCTestCase{"TrivialControlledU",
                               MQT_NAMED_BUILDER(trivialControlledU),
                               MQT_NAMED_BUILDER(u)},
                    QCTestCase{"InverseU", MQT_NAMED_BUILDER(inverseU),
                               MQT_NAMED_BUILDER(u)},
                    QCTestCase{"InverseMultipleControlledU",
                               MQT_NAMED_BUILDER(inverseMultipleControlledU),
                               MQT_NAMED_BUILDER(multipleControlledU)}));

// QC/Operations/StandardGates/XOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCXOpTest, QCTest,
    testing::Values(
        QCTestCase{"NestedControlledX", MQT_NAMED_BUILDER(nestedControlledX),
                   MQT_NAMED_BUILDER(multipleControlledX)},
        QCTestCase{"TrivialControlledX", MQT_NAMED_BUILDER(trivialControlledX),
                   MQT_NAMED_BUILDER(x)},
        QCTestCase{"InverseX", MQT_NAMED_BUILDER(inverseX),
                   MQT_NAMED_BUILDER(x)},
        QCTestCase{"InverseMultipleControlledX",
                   MQT_NAMED_BUILDER(inverseMultipleControlledX),
                   MQT_NAMED_BUILDER(multipleControlledX)},
        QCTestCase{"PowHalfX", MQT_NAMED_BUILDER(powHalfX),
                   MQT_NAMED_BUILDER(powHalfXRef)},
        QCTestCase{"PowNegHalfXToSXdg", MQT_NAMED_BUILDER(powNegHalfX),
                   MQT_NAMED_BUILDER(sxdg)},
        QCTestCase{"PowThirdXGeneral", MQT_NAMED_BUILDER(powThirdX),
                   MQT_NAMED_BUILDER(powThirdXRef)}));

// QC/Operations/StandardGates/XxMinusYyOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCXXMinusYYOpTest, QCTest,
    testing::Values(
        QCTestCase{"NestedControlledXXMinusYY",
                   MQT_NAMED_BUILDER(nestedControlledXxMinusYY),
                   MQT_NAMED_BUILDER(multipleControlledXxMinusYY)},
        QCTestCase{"TrivialControlledXXMinusYY",
                   MQT_NAMED_BUILDER(trivialControlledXxMinusYY),
                   MQT_NAMED_BUILDER(xxMinusYY)},
        QCTestCase{"InverseXXMinusYY", MQT_NAMED_BUILDER(inverseXxMinusYY),
                   MQT_NAMED_BUILDER(xxMinusYY)},
        QCTestCase{"InverseMultipleControlledXXMinusYY",
                   MQT_NAMED_BUILDER(inverseMultipleControlledXxMinusYY),
                   MQT_NAMED_BUILDER(multipleControlledXxMinusYY)},
        QCTestCase{"PowXxMinusYYScaled", MQT_NAMED_BUILDER(powXxMinusYYScaled),
                   MQT_NAMED_BUILDER(powXxMinusYYScaledRef)}));

// QC/Operations/StandardGates/XxPlusYyOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCXXPlusYYOpTest, QCTest,
    testing::Values(
        QCTestCase{"NestedControlledXXPlusYY",
                   MQT_NAMED_BUILDER(nestedControlledXxPlusYY),
                   MQT_NAMED_BUILDER(multipleControlledXxPlusYY)},
        QCTestCase{"TrivialControlledXXPlusYY",
                   MQT_NAMED_BUILDER(trivialControlledXxPlusYY),
                   MQT_NAMED_BUILDER(xxPlusYY)},
        QCTestCase{"InverseXXPlusYY", MQT_NAMED_BUILDER(inverseXxPlusYY),
                   MQT_NAMED_BUILDER(xxPlusYY)},
        QCTestCase{"InverseMultipleControlledXXPlusYY",
                   MQT_NAMED_BUILDER(inverseMultipleControlledXxPlusYY),
                   MQT_NAMED_BUILDER(multipleControlledXxPlusYY)},
        QCTestCase{"PowXxPlusYYScaled", MQT_NAMED_BUILDER(powXxPlusYYScaled),
                   MQT_NAMED_BUILDER(powXxPlusYYScaledRef)}));

// QC/Operations/StandardGates/YOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCYOpTest, QCTest,
    testing::Values(QCTestCase{"NestedControlledY",
                               MQT_NAMED_BUILDER(nestedControlledY),
                               MQT_NAMED_BUILDER(multipleControlledY)},
                    QCTestCase{"TrivialControlledY",
                               MQT_NAMED_BUILDER(trivialControlledY),
                               MQT_NAMED_BUILDER(y)},
                    QCTestCase{"InverseY", MQT_NAMED_BUILDER(inverseY),
                               MQT_NAMED_BUILDER(y)},
                    QCTestCase{"InverseMultipleControlledY",
                               MQT_NAMED_BUILDER(inverseMultipleControlledY),
                               MQT_NAMED_BUILDER(multipleControlledY)},
                    QCTestCase{"PowHalfY", MQT_NAMED_BUILDER(powHalfY),
                               MQT_NAMED_BUILDER(powHalfYRef)}));

// QC/Operations/StandardGates/ZOp.cpp
INSTANTIATE_TEST_SUITE_P(
    QCZOpTest, QCTest,
    testing::Values(
        QCTestCase{"NestedControlledZ", MQT_NAMED_BUILDER(nestedControlledZ),
                   MQT_NAMED_BUILDER(multipleControlledZ)},
        QCTestCase{"TrivialControlledZ", MQT_NAMED_BUILDER(trivialControlledZ),
                   MQT_NAMED_BUILDER(z)},
        QCTestCase{"InverseZ", MQT_NAMED_BUILDER(inverseZ),
                   MQT_NAMED_BUILDER(z)},
        QCTestCase{"InverseMultipleControlledZ",
                   MQT_NAMED_BUILDER(inverseMultipleControlledZ),
                   MQT_NAMED_BUILDER(multipleControlledZ)},
        QCTestCase{"PowHalfZ", MQT_NAMED_BUILDER(powHalfZ),
                   MQT_NAMED_BUILDER(s)},
        QCTestCase{"NormalizeAngleWrapZ", MQT_NAMED_BUILDER(powThreeHalvesZ),
                   MQT_NAMED_BUILDER(sdg)},
        QCTestCase{"PowThirdZToP", MQT_NAMED_BUILDER(powThirdZ),
                   MQT_NAMED_BUILDER(powThirdZRef)}));

// QC/QubitManagement/QubitManagement.cpp
INSTANTIATE_TEST_SUITE_P(
    QCQubitManagementTest, QCTest,
    testing::Values(QCTestCase{"AllocQubit",
                               MQT_NAMED_BUILDER(allocQubitNoMeasure),
                               MQT_NAMED_BUILDER(emptyQC)},
                    QCTestCase{"StaticQubits",
                               MQT_NAMED_BUILDER(staticQubitsNoMeasure),
                               MQT_NAMED_BUILDER(emptyQC)},
                    QCTestCase{"StaticQubitsWithDuplicates",
                               MQT_NAMED_BUILDER(staticQubitsWithDuplicates),
                               MQT_NAMED_BUILDER(staticQubitsCanonical)}));

// UnrollModifiers
static LogicalResult runUnrollModifiers(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(mlir::mqt::createUnrollModifiers());
  return pm.run(moduleOp);
}

TEST_F(QCTest, UnrollModifiersInlinesUnitaryCalls) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @flip(%q: !qc.qubit) attributes {mqt.unitary} {
      qc.x %q : !qc.qubit
      return
    }
    func.func @main(%q: !qc.qubit) {
      %two = arith.constant 2.0 : f64
      qc.pow(%two) (%arg = %q) {
        qc.call @flip(%arg) : !qc.qubit
        qc.yield
      } : !qc.qubit
      return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runUnrollModifiers(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  size_t calls = 0;
  size_t xGates = 0;
  main.walk([&](Operation* op) {
    calls += isa<CallOp>(op);
    xGates += isa<XOp>(op);
  });
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(xGates, 1);
}

/// Unrolls @p program and checks that it matches @p reference.
static void
expectUnrollsTo(MLIRContext* context,
                const function_ref<Value(QCProgramBuilder&)> program,
                const function_ref<Value(QCProgramBuilder&)> reference,
                void (*checkStructure)(ModuleOp) = nullptr) {
  auto moduleOp = QCProgramBuilder::build(context, program);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(runUnrollModifiers(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  if (checkStructure != nullptr) {
    checkStructure(*moduleOp);
  }
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(moduleOp.get())));

  auto referenceOp = QCProgramBuilder::build(context, reference);
  ASSERT_TRUE(referenceOp);
  ASSERT_TRUE(succeeded(runQCCleanupPipeline(referenceOp.get())));

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(moduleOp.get(), referenceOp.get()));
}

static void checkCtrlTwoStructure(ModuleOp moduleOp) {
  SmallVector<CtrlOp> modifiers;
  moduleOp.walk([&](CtrlOp op) { modifiers.push_back(op); });
  ASSERT_EQ(modifiers.size(), 2);
  EXPECT_EQ(modifiers[0].getNumTargets(), 1);
  EXPECT_EQ(modifiers[1].getNumTargets(), 2);
  EXPECT_EQ(modifiers[0].getNumBodyUnitaries(), 1);
  EXPECT_EQ(modifiers[1].getNumBodyUnitaries(), 1);
}

static void checkCtrlThreeStructure(ModuleOp moduleOp) {
  SmallVector<CtrlOp> modifiers;
  moduleOp.walk([&](CtrlOp op) { modifiers.push_back(op); });
  ASSERT_EQ(modifiers.size(), 3);
  EXPECT_EQ(modifiers[0].getNumTargets(), 1);
  EXPECT_EQ(modifiers[1].getNumTargets(), 2);
  EXPECT_EQ(modifiers[2].getNumTargets(), 1);
}

static void checkInvStructure(ModuleOp moduleOp) {
  SmallVector<InvOp> modifiers;
  moduleOp.walk([&](InvOp op) { modifiers.push_back(op); });
  ASSERT_EQ(modifiers.size(), 2);
  ASSERT_EQ(modifiers[0].getNumBodyUnitaries(), 1);
  ASSERT_EQ(modifiers[1].getNumBodyUnitaries(), 1);
  EXPECT_TRUE(isa<RXXOp>(modifiers[0].getBodyUnitary(0).getOperation()));
  EXPECT_TRUE(isa<XOp>(modifiers[1].getBodyUnitary(0).getOperation()));
  EXPECT_EQ(modifiers[0].getNumQubits(), 2);
  EXPECT_EQ(modifiers[1].getNumQubits(), 1);
}

static void checkSplitPowStructure(ModuleOp moduleOp) {
  SmallVector<PowOp> modifiers;
  moduleOp.walk([&](PowOp op) { modifiers.push_back(op); });
  ASSERT_EQ(modifiers.size(), 2);
  for (auto modifier : modifiers) {
    EXPECT_EQ(modifier.getNumQubits(), 1);
    EXPECT_EQ(modifier.getNumBodyUnitaries(), 1);
  }
}

static void checkPreservedPowStructure(ModuleOp moduleOp) {
  SmallVector<PowOp> modifiers;
  moduleOp.walk([&](PowOp op) { modifiers.push_back(op); });
  ASSERT_EQ(modifiers.size(), 1);
  EXPECT_EQ(modifiers[0].getNumQubits(), 2);
  EXPECT_EQ(modifiers[0].getNumBodyUnitaries(), 2);
}

/// Reference for `ctrlTwo` after unrolling.
static Value ctrlTwoUnrolled(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(4);
  b.ctrl({q[0], q[1]}, {q[2]}, [&](ValueRange targets) { b.x(targets[0]); });
  b.ctrl({q[0], q[1]}, {q[2], q[3]},
         [&](ValueRange targets) { b.rxx(0.123, targets[0], targets[1]); });
  return measureRegister(b, q.qubits);
}

/// Reference for `ctrlThree` after unrolling.
static Value ctrlThreeUnrolled(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(3);
  b.ctrl(q[0], {q[2]}, [&](ValueRange targets) { b.x(targets[0]); });
  b.ctrl(q[0], {q[2], q[1]},
         [&](ValueRange targets) { b.dcx(targets[0], targets[1]); });
  b.ctrl(q[0], {q[2]}, [&](ValueRange targets) { b.y(targets[0]); });
  return measureRegister(b, q.qubits);
}

/// Reference for `invTwo` after unrolling.
static Value invTwoUnrolled(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(2);
  b.inv({q[0], q[1]},
        [&](ValueRange qubits) { b.rxx(0.123, qubits[0], qubits[1]); });
  b.inv({q[0]}, [&](ValueRange qubits) { b.x(qubits[0]); });
  return measureRegister(b, q.qubits);
}

/// Reference for `ctrlInvTwo` after unrolling.
static Value ctrlInvTwoUnrolled(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(3);
  b.ctrl(q[0], {q[1], q[2]}, [&](ValueRange targets) {
    b.inv(targets,
          [&](ValueRange qubits) { b.rxx(0.123, qubits[0], qubits[1]); });
  });
  b.ctrl(q[0], {q[1]}, [&](ValueRange targets) {
    b.inv(targets, [&](ValueRange qubits) { b.x(qubits[0]); });
  });
  return measureRegister(b, q.qubits);
}

/// Applies a control modifier to an inverse modifier with two operations,
/// followed by a further operation.
static Value ctrlTwoInvTwo(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(3);
  b.ctrl(q[0], {q[1], q[2]}, [&](ValueRange targets) {
    b.inv(targets, [&](ValueRange qubits) {
      b.x(qubits[0]);
      b.rxx(0.123, qubits[0], qubits[1]);
    });
    b.h(targets[0]);
  });
  return measureRegister(b, q.qubits);
}

/// Reference for `ctrlTwoInvTwo` after unrolling.
static Value ctrlTwoInvTwoUnrolled(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(3);
  b.ctrl(q[0], {q[1], q[2]}, [&](ValueRange targets) {
    b.inv(targets,
          [&](ValueRange qubits) { b.rxx(0.123, qubits[0], qubits[1]); });
  });
  b.ctrl(q[0], {q[1]}, [&](ValueRange targets) {
    b.inv(targets, [&](ValueRange qubits) { b.x(qubits[0]); });
  });
  b.ctrl(q[0], {q[1]}, [&](ValueRange targets) { b.h(targets[0]); });
  return measureRegister(b, q.qubits);
}

/// Reference for `powTwoDisjoint` after unrolling.
static Value powTwoDisjointUnrolled(QCProgramBuilder& b) {
  auto q = b.allocQubitRegister(2);
  b.pow(2.0, {q[0]}, [&](ValueRange qubits) { b.s(qubits[0]); });
  b.pow(2.0, {q[1]}, [&](ValueRange qubits) { b.t(qubits[0]); });
  return measureRegister(b, q.qubits);
}

TEST_F(QCTest, UnrollModifiersSplitsCtrl) {
  expectUnrollsTo(context.get(), ctrlTwo, ctrlTwoUnrolled,
                  checkCtrlTwoStructure);
}

TEST_F(QCTest, UnrollModifiersSplitsCtrlWithReorderedTargets) {
  expectUnrollsTo(context.get(), ctrlThree, ctrlThreeUnrolled,
                  checkCtrlThreeStructure);
}

TEST_F(QCTest, UnrollModifiersReversesInv) {
  expectUnrollsTo(context.get(), invTwo, invTwoUnrolled, checkInvStructure);
}

TEST_F(QCTest, UnrollModifiersUnrollsNestedModifiers) {
  expectUnrollsTo(context.get(), ctrlInvTwo, ctrlInvTwoUnrolled);
}

TEST_F(QCTest, UnrollModifiersUnrollsNestedModifiersAndTrailingOperation) {
  expectUnrollsTo(context.get(), ctrlTwoInvTwo, ctrlTwoInvTwoUnrolled);
}

TEST_F(QCTest, UnrollModifiersSplitsDisjointPow) {
  expectUnrollsTo(context.get(), powTwoDisjoint, powTwoDisjointUnrolled,
                  checkSplitPowStructure);
}

TEST_F(QCTest, UnrollModifiersLeavesOverlappingPowUntouched) {
  expectUnrollsTo(context.get(), powTwo, powTwo, checkPreservedPowStructure);
}

TEST_F(QCTest, UnrollModifiersLeavesNonIntegerPowUntouched) {
  expectUnrollsTo(context.get(), powHalfDisjoint, powHalfDisjoint,
                  checkPreservedPowStructure);
}
