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
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Mapping.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Passes.h"
#include "mqt/Support/RandomSeed.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::qco;
using namespace mlir::cbit;

using mlir::mqt::getEntryPoint;
using Connectivity = CompilerTarget::Connectivity;
using NativeOperations = CompilerTarget::NativeOperations;

static std::string printModule(ModuleOp moduleOp) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  moduleOp.print(stream);
  stream.flush();
  return result;
}

static SmallVector<Value> getQubitValues(ValueRange values) {
  return llvm::filter_to_vector(
      values, [](Value value) { return isa<QubitType>(value.getType()); });
}

/// Return true, if the operations within a region fulfill the given coupling
/// constraints.
static bool isExecutable(Region& body,
                         DenseMap<Value, CompilerTarget::SiteId>& m,
                         const CompilerTarget& target) {
  for (Operation& op : body.getOps()) {
    if (auto staticOp = dyn_cast<StaticOp>(op)) {
      m.try_emplace(staticOp.getQubit(), staticOp.getIndex());
      continue;
    }

    if (auto unitaryOp = dyn_cast<UnitaryOpInterface>(op)) {
      if (!isa<BarrierOp>(op) && unitaryOp.getNumQubits() > 1) {
        assert(unitaryOp.getNumQubits() <= 2 && "expected two-qubit decomp.");

        const auto siteA = m.at(unitaryOp.getInputQubit(0));
        const auto siteB = m.at(unitaryOp.getInputQubit(1));
        const auto vertexA = target.vertexForSite(siteA);
        const auto vertexB = target.vertexForSite(siteB);
        if (!vertexA || !vertexB || !target.areAdjacent(*vertexA, *vertexB)) {
          llvm::dbgs() << "The two-qubit gate (" << siteA << ", " << siteB
                       << ") is not executable: \n";
          unitaryOp->dump();
          return false;
        }
      }

      for (auto [pred, succ] : llvm::zip_equal(unitaryOp.getInputQubits(),
                                               unitaryOp.getOutputQubits())) {
        const auto hw = m.at(pred);
        m.try_emplace(succ, hw);
      }

      continue;
    }

    if (auto resetOp = dyn_cast<ResetOp>(op)) {
      const auto hw = m.at(resetOp.getQubitIn());
      m.try_emplace(resetOp.getQubitOut(), hw);
      continue;
    }

    if (auto measOp = dyn_cast<MeasureOp>(op)) {
      const auto hw = m.at(measOp.getQubitIn());
      m.try_emplace(measOp.getQubitOut(), hw);
      continue;
    }

    if (!isa<scf::ForOp, scf::WhileOp, qco::IfOp, qco::IndexSwitchOp>(op)) {
      continue;
    }

    for (Region& region : op.getRegions()) {
      ValueRange initArgs =
          TypeSwitch<Operation*, ValueRange>(&op)
              .Case([&](qco::IfOp ifOp) { return ifOp.getQubits(); })
              .Case([&](qco::IndexSwitchOp switchOp) {
                return switchOp.getTargets();
              })
              .Case([&](scf::WhileOp whileOp) { return whileOp.getInits(); })
              .Case([&](scf::ForOp forOp) { return forOp.getInits(); })
              .Default([](Operation*) -> ValueRange { return {}; });

      const auto initialHardwareOrder = llvm::map_to_vector(
          getQubitValues(initArgs), [&](auto v) { return m.at(v); });

      const auto qubitArgs = getQubitValues(region.getArguments());

      DenseMap<Value, CompilerTarget::SiteId> localM;
      for (auto [arg, hw] : llvm::zip_equal(qubitArgs, initialHardwareOrder)) {
        localM.try_emplace(arg, hw);
      }

      if (!isExecutable(region, localM, target)) {
        return false;
      }

      Operation* terminator = region.front().getTerminator();
      ValueRange finalOrderArgs =
          TypeSwitch<Operation*, ValueRange>(region.getParentOp())
              .Case<qco::IfOp, qco::IndexSwitchOp>([&](auto) {
                return cast<qco::YieldOp>(terminator).getTargets();
              })
              .Case([&](scf::WhileOp) {
                // Choose between "before" and "after" terminator.
                return region.getRegionNumber() == 0
                           ? cast<scf::ConditionOp>(terminator).getArgs()
                           : cast<scf::YieldOp>(terminator).getResults();
              })
              .Case([&](scf::ForOp) {
                return cast<scf::YieldOp>(terminator).getResults();
              })
              .Default([](Operation*) -> ValueRange { return {}; });

      const auto finalOrder = llvm::map_to_vector(
          getQubitValues(finalOrderArgs), [&](auto v) { return localM.at(v); });

      if (finalOrder != initialHardwareOrder) {
        llvm::dbgs()
            << "The hardware indices of the yielded terminator qubit values "
               "must be in the same order as parent's op input qubit values!\n";
        for (const auto hw : initialHardwareOrder) {
          llvm::dbgs() << hw << ' ';
        }
        llvm::dbgs() << "\n";
        for (const auto hw : finalOrder) {
          llvm::dbgs() << hw << ' ';
        }
        llvm::dbgs() << "\n";
        return false;
      }
    }

    for (OpResult res : op.getResults()) {
      if (!isa<QubitType>(res.getType())) {
        continue;
      }
      Value init = TypeSwitch<Operation*, Value>(&op)
                       .Case([&](scf::WhileOp whileOp) {
                         return whileOp.getInits()[res.getResultNumber()];
                       })
                       .Case([&](scf::ForOp forOp) {
                         return forOp.getTiedLoopInit(res)->get();
                       })
                       .Case([&](qco::IfOp ifOp) {
                         return ifOp.getTiedQubit(res)->get();
                       })
                       .Case([&](qco::IndexSwitchOp switchOp) {
                         return switchOp.getTiedTarget(res)->get();
                       });

      const auto hw = m.at(init);
      m.try_emplace(res, hw);
    }
  }

  return true;
}

/// Return true, if the entry point fulfills the given coupling constraints.
static bool isExecutable(func::FuncOp entry, const CompilerTarget& target) {
  DenseMap<Value, CompilerTarget::SiteId> m;
  return isExecutable(entry.getFunctionBody(), m, target);
}

/// Return a nxn square-grid compiler target.
static CompilerTarget getSquareGridTarget(const size_t n) {
  const auto numTarget = n * n;

  std::vector<CompilerTarget::Coupling> couplings;
  couplings.reserve(n * n);

  for (size_t r = 0; r < n; ++r) {
    for (size_t c = 0; c < n; ++c) {
      const auto i = (r * n) + c;
      if (c + 1 < n) {
        couplings.emplace_back(i, i + 1);
      }
      if (r + 1 < n) {
        couplings.emplace_back(i, i + n);
      }
    }
  }

  return llvm::cantFail(
      CompilerTarget::create(numTarget, Connectivity::fromCouplings(couplings),
                             NativeOperations::unrestricted()));
}

static CompilerTarget
getExplicitTarget(ArrayRef<CompilerTarget::SiteId> siteIds,
                  ArrayRef<CompilerTarget::Coupling> couplings) {
  std::vector<CompilerTarget::Site> sites;
  sites.reserve(siteIds.size());
  for (auto site : siteIds) {
    sites.push_back(llvm::cantFail(CompilerTarget::Site::create(site)));
  }
  return llvm::cantFail(CompilerTarget::create(
      std::move(sites), Connectivity::fromCouplings(couplings),
      NativeOperations::unrestricted()));
}

/// Add a native synthesis basis to the explicit test topology.
static CompilerTarget withNativeBasis(const CompilerTarget& topology,
                                      const char* entangler) {
  using Capability = CompilerTarget::OperationCapability;
  return llvm::cantFail(CompilerTarget::create(
      topology.numSites(), Connectivity::fromCouplings(topology.couplings()),
      NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create(entangler, 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
}

/// Creates an N-qubit GHZ state, where N = `qubits.size()` using
/// straight-line programming.
static void flatGHZ(QCOProgramBuilder& builder, MutableArrayRef<Value> qubits) {
  qubits[0] = builder.h(qubits[0]);
  for (size_t i = 1; i < qubits.size(); ++i) {
    std::tie(qubits[0], qubits[i]) = builder.cx(qubits[0], qubits[i]);
  }
}

/// Creates an N-qubit GHZ state, where N = `qubits.size()` using an scf.for
/// operation.
static void loopGHZ(QCOProgramBuilder& builder, Value& tensor,
                    const int64_t size) {
  Value q0;
  std::tie(tensor, q0) = builder.qtensorExtract(tensor, 0);
  q0 = builder.h(q0);
  tensor = builder.qtensorInsert(q0, tensor, 0);

  tensor = builder
               .scfFor(1, size, 1, {tensor},
                       [&builder](Value iv, ValueRange args) {
                         SmallVector<Value> argQs{args[0]}; // ... is a tensor.

                         Value ctrl;
                         Value targ;

                         std::tie(argQs[0], ctrl) =
                             builder.qtensorExtract(argQs[0], 0);
                         std::tie(argQs[0], targ) =
                             builder.qtensorExtract(argQs[0], iv);

                         std::tie(ctrl, targ) = builder.cx(ctrl, targ);

                         argQs[0] = builder.qtensorInsert(ctrl, argQs[0], 0);
                         argQs[0] = builder.qtensorInsert(targ, argQs[0], iv);

                         return argQs;
                       })
               .front();
}

/// Creates an N-qubit CX/CZ circuit.
static void cxcz(QCOProgramBuilder& builder, MutableArrayRef<Value> qubits) {
  for (size_t i = 0; i + 1 < qubits.size(); ++i) {
    std::tie(qubits[i], qubits[i + 1]) = builder.cx(qubits[i], qubits[i + 1]);
  }
  for (size_t i = 0; i + 2 < qubits.size(); ++i) {
    std::tie(qubits[i], qubits[i + 2]) = builder.cz(qubits[i], qubits[i + 2]);
  }
}

namespace {

class MappingPassFixture : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<mqt::MQTDialect, QCODialect, qtensor::QTensorDialect,
                    CBitDialect, scf::SCFDialect, arith::ArithDialect,
                    func::FuncDialect, cf::ControlFlowDialect,
                    memref::MemRefDialect>();
    context = std::make_unique<MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }

  static void attachTestEnvironment(ModuleOp moduleOp,
                                    const CompilerTarget& target) {
    static const auto PAYLOAD = [] {
      PayloadFormat format;
      format.id = "test.payload";
      format.version = "1.0.0";
      return llvm::cantFail(PayloadSpecification::create(std::move(format)));
    }();
    attachTargetEnvironment(moduleOp, TargetEnvironment(target, PAYLOAD));
  }

  static LogicalResult runMapping(ModuleOp moduleOp,
                                  const MappingPassOptions& options) {
    PassManager pm(moduleOp->getContext());
    pm.addPass(createMappingPass(options));
    if (failed(pm.run(moduleOp))) {
      return failure();
    }

    RewritePatternSet patterns(moduleOp.getContext());
    SinkOp::getCanonicalizationPatterns(patterns, moduleOp.getContext());
    return applyPatternsGreedily(moduleOp, std::move(patterns));
  }

  static LogicalResult runMapping(ModuleOp moduleOp,
                                  const CompilerTarget& target,
                                  const MappingPassOptions& options) {
    attachTestEnvironment(moduleOp, target);
    return runMapping(moduleOp, options);
  }

  static LogicalResult runPlacement(ModuleOp moduleOp,
                                    const PlacementPassOptions& options = {}) {
    PassManager pm(moduleOp->getContext());
    pm.addPass(createPlacementPass(options));
    return pm.run(moduleOp);
  }

  static LogicalResult runPlacement(ModuleOp moduleOp,
                                    const CompilerTarget& target,
                                    const PlacementPassOptions& options = {}) {
    attachTestEnvironment(moduleOp, target);
    return runPlacement(moduleOp, options);
  }

  std::unique_ptr<MLIRContext> context;
};

class MappingPassTest : public MappingPassFixture,
                        public testing::WithParamInterface<CompilerTarget> {};

}; // namespace

TEST_F(MappingPassFixture, PreservesClassicalMemorySemantics) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));
  for (const auto& [source, expected] : {
           std::pair{R"mlir(
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %reg = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %other = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.alloc : !qco.qubit
      %q2 = qco.alloc : !qco.qubit
      %selector = qco.x %q2 : !qco.qubit
      %selected, %choose = qco.measure %selector : !qco.qubit
      qco.sink %selected : !qco.qubit
      %alias = scf.if %choose -> !cbit.reg<1> {
        scf.yield %reg : !cbit.reg<1>
      } else { scf.yield %other : !cbit.reg<1> }
      %flipped = qco.x %q0 : !qco.qubit
      %measured, %bit = qco.measure %flipped : !qco.qubit
      cbit.store %bit, %alias[%zero] : !cbit.reg<1>
      qco.sink %measured : !qco.qubit
      %read = cbit.load %reg[%zero] : !cbit.reg<1>
      %changed = qco.if %read args(%wire = %q1) -> !qco.qubit {
        %result = qco.x %wire : !qco.qubit
        qco.yield %result : !qco.qubit
      } else args(%wire = %q1) { qco.yield %wire : !qco.qubit }
      %finished, %result = qco.measure %changed : !qco.qubit
      cbit.store %result, %out[%zero] : !cbit.reg<1>
      qco.sink %finished : !qco.qubit
      return %out : !cbit.reg<1>
    }
  )mlir",
                     "1"},
           // Two reads of the original loop register flip the output twice.
           // Stores through both handles must update the original storage.
           std::pair{R"mlir(
    func.func @main() -> (!cbit.reg<1>, !cbit.reg<1>, !cbit.reg<1>)
        attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %true = arith.constant true
      %false = arith.constant false
      %reg = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %other = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      cbit.store %true, %other[%zero] : !cbit.reg<1>
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.alloc : !qco.qubit
      %loop:3 = scf.for %i = %zero to %two step %one
          iter_args(%alias = %reg, %a = %q0, %b = %q1)
          -> (!cbit.reg<1>, !qco.qubit, !qco.qubit) {
        %flipped = qco.x %a : !qco.qubit
        %measured, %bit = qco.measure %flipped : !qco.qubit
        cbit.store %bit, %alias[%zero] : !cbit.reg<1>
        %read = cbit.load %reg[%zero] : !cbit.reg<1>
        %changed = qco.if %read args(%wire = %b) -> !qco.qubit {
          %result = qco.x %wire : !qco.qubit
          qco.yield %result : !qco.qubit
        } else args(%wire = %b) { qco.yield %wire : !qco.qubit }
        %next = scf.if %bit -> !cbit.reg<1> {
          scf.yield %other : !cbit.reg<1>
        } else { scf.yield %reg : !cbit.reg<1> }
        scf.yield %next, %measured, %changed
            : !cbit.reg<1>, !qco.qubit, !qco.qubit
      }
      cbit.store %false, %loop#0[%zero] : !cbit.reg<1>
      qco.sink %loop#1 : !qco.qubit
      %finished, %result = qco.measure %loop#2 : !qco.qubit
      cbit.store %result, %out[%zero] : !cbit.reg<1>
      qco.sink %finished : !qco.qubit
      return %reg, %other, %out : !cbit.reg<1>, !cbit.reg<1>, !cbit.reg<1>
    }
  )mlir",
                     "000"},
           std::pair{R"mlir(
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %pi = arith.constant 3.141592653589793 : f64
      %nil = arith.constant 0.0 : f64
      %angles = memref.alloca() : memref<2xf64>
      memref.store %pi, %angles[%zero] : memref<2xf64>
      memref.store %nil, %angles[%one] : memref<2xf64>
      %q = qco.alloc : !qco.qubit
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %final = scf.for %i = %zero to %two step %one
          iter_args(%wire = %q) -> !qco.qubit {
        %angle = memref.load %angles[%i] : memref<2xf64>
        %next = qco.rx(%angle) %wire : !qco.qubit
        scf.yield %next : !qco.qubit
      }
      %done, %bit = qco.measure %final : !qco.qubit
      cbit.store %bit, %out[%zero] : !cbit.reg<1>
      qco.sink %done : !qco.qubit
      return %out : !cbit.reg<1>
    }
  )mlir",
                     "1"},
           std::pair{R"mlir(
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : i64
      %true = arith.constant true
      %storage = memref.alloca() : memref<1xi64>
      %copy = memref.alloca() : memref<1xi64>
      %alias = arith.select %true, %storage, %copy : memref<1xi64>
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %flipped = qco.x %a : !qco.qubit
      %measured, %bit = qco.measure %flipped : !qco.qubit
      %number = arith.extui %bit : i1 to i64
      memref.store %number, %alias[%zero] : memref<1xi64>
      qco.sink %measured : !qco.qubit
      memref.copy %storage, %copy : memref<1xi64> to memref<1xi64>
      %loaded = memref.load %copy[%zero] : memref<1xi64>
      %condition = arith.cmpi eq, %loaded, %one : i64
      %changed = qco.if %condition args(%wire = %b) -> !qco.qubit {
        %result = qco.x %wire : !qco.qubit
        qco.yield %result : !qco.qubit
      } else args(%wire = %b) { qco.yield %wire : !qco.qubit }
      %finished, %result = qco.measure %changed : !qco.qubit
      cbit.store %result, %out[%zero] : !cbit.reg<1>
      qco.sink %finished : !qco.qubit
      return %out : !cbit.reg<1>
    }
  )mlir",
                     "1"},
       }) {
    SCOPED_TRACE(source);
    SCOPED_TRACE(expected);
    for (bool canonicalize : {false, true}) {
      SCOPED_TRACE(canonicalize);
      auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
      ASSERT_TRUE(moduleOp);
      if (canonicalize) {
        PassManager pm(context.get());
        pm.addPass(createCanonicalizerPass());
        ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
      }
      for (bool mapped : {false, true}) {
        SCOPED_TRACE(mapped);
        if (mapped) {
          ASSERT_TRUE(succeeded(
              runMapping(*moduleOp, target, MappingPassOptions{.ntrials = 1})));
        }
        ASSERT_TRUE(succeeded(verify(*moduleOp)));
        ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
        const auto counts = qco::sample(getEntryPoint(*moduleOp), 1, 42);
        ASSERT_TRUE(succeeded(counts));
        ASSERT_EQ(counts->size(), 1U);
        EXPECT_EQ(counts->begin()->first, expected);
      }
    }
  }
}

TEST_F(MappingPassFixture, RouteBeforeLaterClassicalControl) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, Connectivity::fromCouplings({{0, 1}, {0, 2}, {0, 3}}),
      NativeOperations::unrestricted()));

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  auto q0 = builder.allocQubit();
  auto q1 = builder.allocQubit();
  auto q2 = builder.allocQubit();
  auto ancilla = builder.allocQubit();

  std::tie(q0, ancilla) = builder.cx(q0, ancilla);
  std::tie(q1, ancilla) = builder.cx(q1, ancilla);
  std::tie(q0, q2) = builder.cx(q0, q2);

  Value condition;
  std::tie(ancilla, condition) = builder.measure(ancilla);
  q0 = builder.qcoIf(condition, q0,
                     [&](Value qubit) { return builder.x(qubit); });

  builder.sink(q0);
  builder.sink(q1);
  builder.sink(q2);
  builder.sink(ancilla);

  auto moduleOp = builder.finalize();

  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(runMapping(moduleOp.get(), target,
                         MappingPassOptions{.ntrials = 4, .seed = 42})
                  .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  IfOp conditional;
  size_t numControlledGates = 0;
  moduleOp->walk([&](IfOp candidate) { conditional = candidate; });
  ASSERT_TRUE(conditional);

  size_t numSwaps = 0;
  size_t numSwapsBeforeControl = 0;
  moduleOp->walk([&](SWAPOp swap) {
    ++numSwaps;
    if (swap->getBlock() == conditional->getBlock() &&
        swap->isBeforeInBlock(conditional)) {
      ++numSwapsBeforeControl;
    }
  });
  conditional->walk([&](XOp) { ++numControlledGates; });
  EXPECT_GT(numSwaps, 0);
  EXPECT_EQ(numSwapsBeforeControl, numSwaps);
  EXPECT_EQ(numControlledGates, 1);
}

TEST_F(MappingPassFixture, StandalonePassesUseSharedAllocationVerifier) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, Connectivity::fromCouplings({}),
                             NativeOperations::fromOperations({})));
  for (const bool placement : {false, true}) {
    SCOPED_TRACE(placement);
    MLIRContext rawContext;
    rawContext.loadDialect<QCODialect, func::FuncDialect, arith::ArithDialect,
                           scf::SCFDialect>();
    auto module = parseSourceString<ModuleOp>(R"mlir(module {
      func.func @main() attributes {mqt.entry_point} {
        %condition = arith.constant true
        scf.if %condition {
          %q = qco.alloc : !qco.qubit
          qco.sink %q : !qco.qubit
        }
        return
      }
    })mlir",
                                              &rawContext);
    ASSERT_TRUE(module);
    ASSERT_EQ(rawContext.getLoadedDialect<mlir::mqt::MQTDialect>(), nullptr);
    ASSERT_TRUE(succeeded(verify(*module)));
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(&rawContext, [&](Diagnostic& diagnostic) {
      diagnosed |=
          diagnostic.str().find("dynamic quantum allocations must be") !=
          std::string::npos;
      return success();
    });
    PassManager pm(&rawContext);
    if (placement) {
      pm.addPass(createPlacementPass());
    } else {
      pm.addPass(createMappingPass());
    }
    EXPECT_TRUE(failed(pm.run(*module)));
    EXPECT_TRUE(diagnosed);
  }
}

TEST_F(MappingPassFixture, EmptyProgramNeedsNoPlacementWorkspace) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
      NativeOperations::unrestricted()));
  for (const bool placement : {false, true}) {
    auto moduleOp = parseSourceString<ModuleOp>(
        "module { func.func @main() attributes {mqt.entry_point} { return } }",
        context.get());
    ASSERT_TRUE(moduleOp);
    attachTestEnvironment(*moduleOp, target);
    const auto before = printModule(*moduleOp);
    PassManager pm(context.get());
    pm.addPass(placement ? createPlacementPass() : createMappingPass());
    ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
    EXPECT_EQ(printModule(*moduleOp), before);
  }
}

TEST_F(MappingPassFixture, RequiresTypedTargetEnvironment) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  builder.sink(builder.allocQubit());
  auto input = builder.finalize();

  for (const bool placement : {false, true}) {
    SCOPED_TRACE(placement);
    OwningOpRef<ModuleOp> moduleOp = input->clone();
    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      diagnostics += '\n';
      return success();
    });
    PassManager pm(context.get());
    pm.addPass(placement ? createPlacementPass()
                         : createMappingPass(MappingPassOptions{.ntrials = 1}));
    EXPECT_TRUE(failed(pm.run(*moduleOp))) << diagnostics;
    EXPECT_NE(diagnostics.find("expected a valid mqt.target_env"),
              std::string::npos)
        << diagnostics;
  }
}

TEST_F(MappingPassFixture, MapTopologyOnlyWithEmptyOperationSet) {
  constexpr int64_t size = 3;

  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::fromOperations({})));

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  for (int64_t i = 0; i < size; ++i) {
    qubits[i] = builder.allocQubit();
  }

  qubits[0] = builder.x(qubits[0]);
  std::tie(qubits[0], qubits[1]) = builder.rxx(0.25, qubits[0], qubits[1]);
  std::tie(qubits[1], qubits[2]) = builder.rzx(0.5, qubits[1], qubits[2]);
  std::tie(qubits[0], qubits[2]) = builder.cx(qubits[0], qubits[2]);

  for (size_t i = 0; i < qubits.size(); ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
    builder.sink(qubits[i]);
  }

  auto moduleOp = builder.finalize(bits);

  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  size_t numSwaps = 0;
  moduleOp->walk([&](SWAPOp) { ++numSwaps; });
  EXPECT_GT(numSwaps, 0);

  size_t numMeasurements = 0;
  size_t numMeasurementsAfterSwap = 0;
  moduleOp->walk([&](MeasureOp op) {
    ++numMeasurements;
    if (op.getQubitIn().getDefiningOp<SWAPOp>()) {
      ++numMeasurementsAfterSwap;
    }
    const bool hasOneUse = op.getQubitOut().hasOneUse();
    EXPECT_TRUE(hasOneUse);
    if (hasOneUse) {
      EXPECT_TRUE(isa<SinkOp>(*op.getQubitOut().getUsers().begin()));
    }
  });

  EXPECT_EQ(numMeasurements, size);
  EXPECT_GE(numMeasurementsAfterSwap, 0);
}

TEST_F(MappingPassFixture,
       KeepClassicallyDependentMeasurementBeforeRoutingSwaps) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::fromOperations({})));

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  auto q0 = builder.allocQubit();
  auto q1 = builder.allocQubit();
  auto q2 = builder.allocQubit();
  std::tie(q0, q1) = builder.cx(q0, q1);
  std::tie(q0, q2) = builder.cx(q0, q2);

  Value bit;
  std::tie(q0, bit) = builder.measure(q0);
  builder.sink(q0);
  auto angle = arith::UIToFPOp::create(builder, builder.getF64Type(), bit);
  q1 = builder.rz(angle, q1);
  std::tie(q1, q2) = builder.cx(q1, q2);
  builder.sink(q1);
  builder.sink(q2);

  auto moduleOp = builder.finalize();

  ASSERT_TRUE(runMapping(moduleOp.get(), target,
                         MappingPassOptions{.ntrials = 1, .seed = 0})
                  .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  MeasureOp measurement;
  moduleOp->walk([&](MeasureOp op) { measurement = op; });
  ASSERT_TRUE(measurement);
  ASSERT_TRUE(measurement.getQubitOut().hasOneUse());
  EXPECT_TRUE(isa<SWAPOp>(*measurement.getQubitOut().getUsers().begin()));
}

TEST_F(MappingPassFixture, RouteIndependentControlAfterTerminalWire) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, Connectivity::fromCouplings({{0, 1}, {1, 2}, {0, 2}}),
      NativeOperations::unrestricted()));

  for (const bool measure : {false, true}) {
    SCOPED_TRACE(measure);
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto q0 = builder.allocQubit();
    auto q1 = builder.allocQubit();
    auto q2 = builder.allocQubit();
    if (measure) {
      q0 = builder.measure(q0).first;
    }
    builder.sink(q0);
    q1 = builder.qcoIf(true, q1, [&](Value qubit) { return builder.x(qubit); });
    std::tie(q1, q2) = builder.cx(q1, q2);
    builder.sink(q1);
    builder.sink(q2);
    auto moduleOp = builder.finalize();

    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(runMapping(
        *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 42})));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
  }
}

TEST_F(MappingPassFixture, RouteControlAcrossTensorWireBoundaries) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));

  for (const bool lateExtract : {false, true}) {
    SCOPED_TRACE(lateExtract ? "late extract" : "early insert");
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    Value tensor = builder.qtensorAlloc(3);
    Value q0;
    Value q1;
    Value q2;
    std::tie(tensor, q0) = builder.qtensorExtract(tensor, 0);
    std::tie(tensor, q1) = builder.qtensorExtract(tensor, 1);
    if (!lateExtract) {
      std::tie(tensor, q2) = builder.qtensorExtract(tensor, 2);
    }
    std::tie(q0, q1) = builder.cx(q0, q1);
    if (!lateExtract) {
      tensor = builder.qtensorInsert(q1, tensor, 1);
    }
    q0 = builder.qcoIf(true, q0, [&](Value qubit) { return builder.h(qubit); });
    if (lateExtract) {
      std::tie(tensor, q2) = builder.qtensorExtract(tensor, 2);
      tensor = builder.qtensorInsert(q1, tensor, 1);
    }
    std::tie(q0, q2) = builder.cx(q0, q2);
    tensor = builder.qtensorInsert(q0, tensor, 0);
    tensor = builder.qtensorInsert(q2, tensor, 2);
    builder.qtensorDealloc(tensor);
    auto moduleOp = builder.finalize();

    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    ASSERT_TRUE(succeeded(runMapping(
        *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 0})));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));

    size_t numConditionals = 0;
    size_t numConditionalGates = 0;
    moduleOp->walk([&](IfOp conditional) {
      ++numConditionals;
      conditional->walk([&](HOp) { ++numConditionalGates; });
    });
    EXPECT_EQ(numConditionals, 1);
    EXPECT_EQ(numConditionalGates, 1);
  }
}

TEST_F(MappingPassFixture,
       PreserveTensorMeasurementTailsAcrossAdjacentRegions) {
  const auto topology = llvm::cantFail(CompilerTarget::create(
      5, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}}),
      NativeOperations::unrestricted()));
  using Capability = CompilerTarget::OperationCapability;
  const auto unavailable = llvm::cantFail(CompilerTarget::create(
      topology.numSites(), Connectivity::fromCouplings(topology.couplings()),
      NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  for (const auto& target :
       {topology, withNativeBasis(topology, "cz"), unavailable}) {
    for (size_t budget : {size_t{0}, size_t{1024} * 1024}) {
      for (bool measureAll : {false, true}) {
        QCOProgramBuilder builder(context.get());
        builder.initialize();
        auto bits = builder.allocClassicalBitRegister(3);
        Value tensor = builder.qtensorAlloc(3);
        SmallVector<Value> qubits(3);
        for (size_t i = 0; i < qubits.size(); ++i) {
          std::tie(tensor, qubits[i]) =
              builder.qtensorExtract(tensor, static_cast<int64_t>(i));
        }
        qubits[0] = builder.x(qubits[0]);
        std::tie(qubits[0], qubits[2]) = builder.cx(qubits[0], qubits[2]);
        qubits[1] = builder.x(qubits[1]);
        qubits[1] = builder.measure(qubits[1], bits, 1).first;
        tensor = builder.qtensorInsert(qubits[1], tensor, 1);
        // Placement threads the terminal tensor wire and idle sites through
        // both regions, even though neither region uses them in the input.
        for (size_t i = 0; i < 2; ++i) {
          qubits[0] = builder.qcoIf(
              true, qubits[0], [&](Value qubit) { return builder.x(qubit); });
        }
        std::tie(qubits[2], qubits[0]) = builder.cx(qubits[2], qubits[0]);
        for (size_t i : {0U, 2U}) {
          if (measureAll) {
            qubits[i] =
                builder.measure(qubits[i], bits, static_cast<int64_t>(i)).first;
          }
          tensor =
              builder.qtensorInsert(qubits[i], tensor, static_cast<int64_t>(i));
        }
        builder.qtensorDealloc(tensor);
        auto input = builder.finalize(bits);
        ASSERT_TRUE(succeeded(verify(*input)));
        ASSERT_TRUE(succeeded(verifyLinearity(*input)));
        const auto expected = qco::sample(getEntryPoint(*input), 1, 42);
        ASSERT_TRUE(succeeded(expected));
        std::string serial;
        for (bool parallel : {false, true}) {
          context->enableMultithreading(parallel);
          OwningOpRef<ModuleOp> moduleOp = input->clone();

          ASSERT_TRUE(succeeded(runMapping(
              *moduleOp, target,
              MappingPassOptions{
                  .ntrials = 4, .seed = 7, .searchMemoryLimit = budget})));
          ASSERT_TRUE(succeeded(verify(*moduleOp)));
          ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
          EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
          const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
          ASSERT_TRUE(succeeded(actual));
          EXPECT_EQ(*actual, *expected);
          if (parallel) {
            EXPECT_EQ(printModule(*moduleOp), serial);
          } else {
            serial = printModule(*moduleOp);
          }
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, RouteControlAfterConsecutiveMeasurements) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, Connectivity::fromCouplings({{0, 1}, {1, 2}, {0, 2}}),
      NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto q0 = builder.allocQubit();
  auto q1 = builder.allocQubit();
  auto q2 = builder.allocQubit();
  q0 = builder.measure(q0).first;
  Value bit;
  std::tie(q0, bit) = builder.measure(q0);
  builder.sink(q0);
  q1 = builder.qcoIf(bit, q1, [&](Value qubit) { return builder.x(qubit); });
  std::tie(q1, q2) = builder.cx(q1, q2);
  builder.sink(q1);
  builder.sink(q2);
  auto moduleOp = builder.finalize();

  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runMapping(
      *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 42})));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
}

TEST_F(MappingPassFixture, MapNestedControlWithIdleWire) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, Connectivity::fromCouplings({{0, 1}}),
                             NativeOperations::unrestricted()));
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @main(%c: i1, %innerCondition: i1) attributes {mqt.entry_point} {
    %q0 = qco.alloc : !qco.qubit
    %q1 = qco.alloc : !qco.qubit
    %out0, %out1 = qco.if %c args(%a = %q0, %b = %q1) -> (!qco.qubit, !qco.qubit) {
      %inner = qco.if %innerCondition args(%i = %a) -> (!qco.qubit) {
        %x = qco.x %i : !qco.qubit
        qco.yield %x : !qco.qubit
      } else args(%i = %a) {
        qco.yield %i : !qco.qubit
      }
      qco.yield %inner, %b : !qco.qubit, !qco.qubit
    } else args(%a = %q0, %b = %q1) {
      qco.yield %a, %b : !qco.qubit, !qco.qubit
    }
    qco.sink %out0 : !qco.qubit
    qco.sink %out1 : !qco.qubit
    return
  }
}
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runMapping(
      *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 0})));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
}

TEST_F(MappingPassFixture, PreserveConditionalGateParameterDependency) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, Connectivity::fromCouplings({{0, 1}}),
                             NativeOperations::unrestricted()));
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @main(%condition: i1) -> (i1, i1) attributes {mqt.entry_point} {
    %q0 = qco.alloc : !qco.qubit
    %q1 = qco.alloc : !qco.qubit
    %angle, %out = qco.if %condition args(%a = %q0) -> (f64, !qco.qubit) {
      %v = arith.constant 1.0 : f64
      %x = qco.x %a : !qco.qubit
      qco.yield %v, %x : f64, !qco.qubit
    } else args(%a = %q0) {
      %v = arith.constant 2.0 : f64
      %h = qco.h %a : !qco.qubit
      qco.yield %v, %h : f64, !qco.qubit
    }
    %rotated = qco.rx(%angle) %q1 : !qco.qubit
    %done0, %bit0 = qco.measure %out : !qco.qubit
    %done1, %bit1 = qco.measure %rotated : !qco.qubit
    qco.sink %done0 : !qco.qubit
    qco.sink %done1 : !qco.qubit
    return %bit0, %bit1 : i1, i1
  }
}
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runMapping(
      *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 0})));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
}

TEST_F(MappingPassFixture,
       KeepMeasurementsTerminalAfterEarlierRegisterControl) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto reg = builder.allocClassicalBitRegister(1);
  Value index = arith::ConstantIndexOp::create(builder, 0);
  auto q0 = builder.allocQubit();
  auto q1 = builder.allocQubit();
  auto q2 = builder.allocQubit();
  auto oldBit = builder.loadClassicalBit(reg, index);
  q0 = builder.qcoIf(oldBit, q0, [&](Value q) { return builder.x(q); });
  std::tie(q0, q1) = builder.cx(q0, q1);
  std::tie(q0, q2) = builder.cx(q0, q2);
  Value bit;
  std::tie(q0, bit) = builder.measure(q0);
  builder.storeClassicalBit(bit, reg, index);
  builder.sink(q0);
  std::tie(q1, q2) = builder.cx(q1, q2);
  std::tie(q1, bit) = builder.measure(q1);
  builder.storeClassicalBit(bit, reg, index);
  builder.sink(q1);
  builder.sink(q2);
  auto moduleOp = builder.finalize(reg);

  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runMapping(
      *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 0})));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  moduleOp->walk([](MeasureOp measurement) {
    EXPECT_TRUE((
        isa<MeasureOp, SinkOp>(*measurement.getQubitOut().getUsers().begin())));
  });
}

TEST_F(MappingPassFixture, KeepMeasurementRunTerminalAfterEarlierRegisterRead) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto reg = builder.allocClassicalBitRegister(1);
  Value index = arith::ConstantIndexOp::create(builder, 0);
  auto q0 = builder.allocQubit();
  auto q1 = builder.allocQubit();
  q0 = builder.measure(q0).first;
  auto first = q0.getDefiningOp<MeasureOp>();
  auto oldBit = builder.loadClassicalBit(reg, index);
  q1 = builder.qcoIf(oldBit, q1, [&](Value q) { return builder.x(q); });
  Value bit;
  std::tie(q0, bit) = builder.measure(q0);
  auto second = q0.getDefiningOp<MeasureOp>();
  builder.storeClassicalBit(bit, reg, index);
  builder.sink(q0);
  builder.sink(q1);
  auto moduleOp = builder.finalize(reg);

  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runMapping(
      *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 0})));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
  EXPECT_EQ(*first.getQubitOut().getUsers().begin(), second.getOperation());
  EXPECT_TRUE(isa<SinkOp>(*second.getQubitOut().getUsers().begin()));
}

TEST_F(MappingPassFixture, PreserveMeasurementsWhenExtendingRegions) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));
  for (StringRef kind : {"for", "while", "if"}) {
    SCOPED_TRACE(kind.str());
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto reg = builder.allocClassicalBitRegister(1);
    auto qubit = builder.x(builder.allocQubit());
    MeasureOp measurement;
    const auto measure = [&](Value q) {
      auto measured = builder.measure(q, reg, 0);
      measurement = measured.first.getDefiningOp<MeasureOp>();
      return measured.first;
    };
    if (kind == "for") {
      qubit = builder
                  .scfFor(0, 2, 1, {qubit},
                          [&](Value, ValueRange args) {
                            return SmallVector<Value>{measure(args[0])};
                          })
                  .front();
    } else if (kind == "while") {
      qubit = builder
                  .scfWhile(
                      {qubit},
                      [&](ValueRange args) {
                        SmallVector<Value> values{measure(args[0])};
                        Value condition =
                            arith::ConstantIntOp::create(builder, 0, 1);
                        builder.scfCondition(condition, values);
                        return values;
                      },
                      [](ValueRange args) { return SmallVector<Value>(args); })
                  .front();
    } else {
      qubit = builder.qcoIf(true, qubit, measure);
    }
    builder.sink(qubit);
    auto moduleOp = builder.finalize(reg);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    const auto expected = qco::sample(getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(expected));

    ASSERT_TRUE(succeeded(runMapping(
        *moduleOp, target, MappingPassOptions{.ntrials = 2, .seed = 7})));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
    SmallVector<Operation*> measurements;
    moduleOp->walk([&](MeasureOp op) { measurements.push_back(op); });
    EXPECT_EQ(measurements, SmallVector<Operation*>{measurement});
    const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(actual));
    EXPECT_EQ(*actual, *expected);
  }
}

TEST_F(MappingPassFixture, RouteControlFromConsecutiveMeasurementResults) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, Connectivity::fromCouplings({{0, 1}}),
                             NativeOperations::unrestricted()));
  constexpr size_t numMeasurements = 128;
  for (const bool storeResults : {false, true}) {
    SCOPED_TRACE(storeResults);
    for (const size_t controlIndex : {size_t{0}, numMeasurements - 1}) {
      SCOPED_TRACE(controlIndex);
      QCOProgramBuilder builder(context.get());
      builder.initialize();
      auto reg = builder.allocClassicalBitRegister(1);
      Value index = arith::ConstantIndexOp::create(builder, 0);
      auto q0 = builder.allocQubit();
      auto q1 = builder.allocQubit();
      Value condition;
      for (size_t i = 0; i < numMeasurements; ++i) {
        Value bit;
        std::tie(q0, bit) = builder.measure(q0);
        if (storeResults) {
          builder.storeClassicalBit(bit, reg, index);
        }
        if (i == controlIndex) {
          condition = bit;
        }
      }
      q1 = builder.qcoIf(condition, q1,
                         [&](Value qubit) { return builder.x(qubit); });
      builder.sink(q0);
      builder.sink(q1);
      auto moduleOp = builder.finalize(reg);

      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      ASSERT_TRUE(succeeded(runMapping(
          *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 0})));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      auto entry = getEntryPoint(*moduleOp);
      EXPECT_TRUE(isExecutable(entry, target));
      auto measurements = llvm::to_vector(entry.getOps<MeasureOp>());
      ASSERT_EQ(measurements.size(), numMeasurements);
      auto conditional = *entry.getOps<IfOp>().begin();
      EXPECT_EQ(conditional.getCondition(), condition);
      if (controlIndex == 0) {
        // A dependency of the first result must not make later measurements
        // nonterminal.
        EXPECT_TRUE(
            isa<SinkOp>(*measurements.back().getQubitOut().getUsers().begin()));
      }
    }
  }
}

TEST_F(MappingPassFixture, KeepMeasurementStoreBeforeConditionalOverwrite) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, Connectivity::fromCouplings({{0, 1}, {1, 2}, {0, 2}}),
      NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto reg = builder.allocClassicalBitRegister(1);
  Value index = arith::ConstantIndexOp::create(builder, 0);
  auto q0 = builder.allocQubit();
  auto q1 = builder.allocQubit();
  auto q2 = builder.allocQubit();
  Value bit;
  std::tie(q0, bit) = builder.measure(q0);
  builder.storeClassicalBit(bit, reg, index);
  builder.sink(q0);
  q1 = builder.qcoIf(true, q1, [&](Value qubit) {
    Value zero = arith::ConstantIntOp::create(builder, 0, 1);
    builder.storeClassicalBit(zero, reg, index);
    return builder.x(qubit);
  });
  std::tie(q1, q2) = builder.cx(q1, q2);
  builder.sink(q1);
  builder.sink(q2);
  auto moduleOp = builder.finalize();

  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(runMapping(
      *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 42})));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  auto entry = getEntryPoint(*moduleOp);
  EXPECT_TRUE(isExecutable(entry, target));
  auto store = *entry.getOps<StoreOp>().begin();
  auto conditional = *entry.getOps<IfOp>().begin();
  EXPECT_TRUE(store->isBeforeInBlock(conditional));
}

TEST_F(MappingPassFixture, KeepOutputOnlyRegisterMeasurementsTerminal) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));

  for (const bool returnRead : {false, true}) {
    SCOPED_TRACE(returnRead);
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto reg = builder.allocClassicalBitRegister(1);
    Value index = arith::ConstantIndexOp::create(builder, 0);
    auto q0 = builder.allocQubit();
    auto q1 = builder.allocQubit();
    auto q2 = builder.allocQubit();
    std::tie(q0, q1) = builder.cx(q0, q1);
    std::tie(q0, q2) = builder.cx(q0, q2);
    Value bit;
    std::tie(q0, bit) = builder.measure(q0);
    builder.storeClassicalBit(bit, reg, index);
    builder.sink(q0);
    std::tie(q1, q2) = builder.cx(q1, q2);
    std::tie(q1, bit) = builder.measure(q1);
    builder.storeClassicalBit(bit, reg, index);
    builder.sink(q1);
    builder.sink(q2);
    Value output = reg;
    if (returnRead) {
      output = cbit::ReadOp::create(builder, builder.getI1Type(), reg);
    }
    auto moduleOp = builder.finalize(output);

    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(runMapping(
        *moduleOp, target, MappingPassOptions{.ntrials = 1, .seed = 0})));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
    moduleOp->walk([](MeasureOp measurement) {
      ASSERT_TRUE(measurement.getQubitOut().hasOneUse());
      // Output-only measurements must remain valid for the QIR base profile.
      EXPECT_TRUE((isa<MeasureOp, SinkOp>(
          *measurement.getQubitOut().getUsers().begin())));
    });
  }
}

TEST_F(MappingPassFixture, PreserveNoncontiguousTargetSiteIds) {
  constexpr int64_t size = 3;

  std::vector<CompilerTarget::Site> sites;
  sites.emplace_back(llvm::cantFail(CompilerTarget::Site::create(7)));
  sites.emplace_back(llvm::cantFail(CompilerTarget::Site::create(19)));
  sites.emplace_back(llvm::cantFail(CompilerTarget::Site::create(42)));

  const auto target = llvm::cantFail(CompilerTarget::create(
      std::move(sites), Connectivity::fromCouplings({{7, 19}, {19, 42}}),
      NativeOperations::fromOperations({})));

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  for (int64_t i = 0; i < size; ++i) {
    qubits[i] = builder.allocQubit();
  }

  std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);
  std::tie(qubits[1], qubits[2]) = builder.cz(qubits[1], qubits[2]);
  std::tie(qubits[0], qubits[2]) = builder.cx(qubits[0], qubits[2]);
  for (size_t i = 0; i < qubits.size(); ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
    builder.sink(qubits[i]);
  }

  auto moduleOp = builder.finalize(bits);

  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  const DenseSet<CompilerTarget::SiteId> expectedSites{7, 19, 42};
  size_t numStatics = 0;
  moduleOp->walk([&](StaticOp op) {
    ++numStatics;
    EXPECT_TRUE(expectedSites.contains(op.getIndex()));
  });
  EXPECT_EQ(numStatics, 3);
}

TEST_F(MappingPassFixture, PlaceNoncontiguousTargetCompactly) {
  std::vector<CompilerTarget::Site> sites;
  sites.emplace_back(llvm::cantFail(CompilerTarget::Site::create(7)));
  sites.emplace_back(llvm::cantFail(CompilerTarget::Site::create(19)));
  sites.emplace_back(llvm::cantFail(CompilerTarget::Site::create(42)));
  const auto target = llvm::cantFail(
      CompilerTarget::create(std::move(sites), Connectivity::allToAll(),
                             NativeOperations::unrestricted()));

  QCOProgramBuilder builder(context.get());
  builder.initialize();
  const auto inputQubit = builder.h(builder.allocQubit());
  const auto [qubit, bit] = builder.measure(inputQubit);
  builder.sink(qubit);
  auto moduleOp = builder.finalize(bit);

  ASSERT_TRUE(runPlacement(moduleOp.get(), target).succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  size_t numAllocations = 0;
  SmallVector<int64_t> staticSites;
  size_t numSinks = 0;
  moduleOp->walk([&](qco::AllocOp) { ++numAllocations; });
  moduleOp->walk([&](StaticOp op) { staticSites.emplace_back(op.getIndex()); });
  moduleOp->walk([&](SinkOp) { ++numSinks; });
  EXPECT_EQ(numAllocations, 0);
  EXPECT_EQ(staticSites, (SmallVector<int64_t>{7}));
  EXPECT_EQ(numSinks, 1);
}

TEST_F(MappingPassFixture, PlaceTensorOnFirstTargetSites) {
  std::vector sites{
      llvm::cantFail(CompilerTarget::Site::create(7)),
      llvm::cantFail(CompilerTarget::Site::create(19)),
      llvm::cantFail(CompilerTarget::Site::create(42)),
      llvm::cantFail(CompilerTarget::Site::create(81)),
  };
  const auto target = llvm::cantFail(CompilerTarget::create(
      std::move(sites), CompilerTarget::Connectivity::allToAll(),
      NativeOperations::unrestricted()));

  QCOProgramBuilder builder(context.get());
  builder.initialize();
  Value tensor = builder.qtensorAlloc(2);
  Value first;
  Value second;
  std::tie(tensor, first) = builder.qtensorExtract(tensor, 0);
  std::tie(tensor, second) = builder.qtensorExtract(tensor, 1);
  std::tie(first, second) = builder.cx(first, second);
  Value firstBit;
  Value secondBit;
  std::tie(first, firstBit) = builder.measure(first);
  std::tie(second, secondBit) = builder.measure(second);
  tensor = builder.qtensorInsert(first, tensor, 0);
  tensor = builder.qtensorInsert(second, tensor, 1);
  builder.qtensorDealloc(tensor);
  auto moduleOp = builder.finalize({firstBit, secondBit});

  ASSERT_TRUE(runPlacement(moduleOp.get(), target).succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  SmallVector<int64_t> staticSites;
  size_t tensorOperations = 0;
  size_t swaps = 0;
  moduleOp->walk([&](Operation* operation) {
    if (auto staticOp = dyn_cast<StaticOp>(operation)) {
      staticSites.emplace_back(staticOp.getIndex());
    }
    tensorOperations += isa<qtensor::AllocOp, qtensor::ExtractOp,
                            qtensor::InsertOp, qtensor::DeallocOp>(operation);
    swaps += isa<SWAPOp>(operation);
  });
  EXPECT_EQ(staticSites, (SmallVector<int64_t>{7, 19}));
  EXPECT_EQ(tensorOperations, 0);
  EXPECT_EQ(swaps, 0);
}

TEST_F(MappingPassFixture, SeparatePlacementAndRoutingSurviveSerialization) {
  const auto target = getExplicitTarget(
      {7, 19, 42, 81, 103}, {{7, 19}, {19, 42}, {42, 81}, {81, 103}});
  for (const bool terminalSwap : {false, true}) {
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto bits = builder.allocClassicalBitRegister(3);
    SmallVector<Value> qubits;
    for (size_t i = 0; i < 3; ++i) {
      qubits.push_back(builder.allocQubit());
    }
    qubits[0] = builder.x(qubits[0]);
    for (const auto& [a, b] :
         std::array<std::pair<size_t, size_t>, 3>{{{0, 1}, {1, 2}, {0, 2}}}) {
      std::tie(qubits[a], qubits[b]) = builder.cx(qubits[a], qubits[b]);
    }
    if (terminalSwap) {
      std::tie(qubits[0], qubits[2]) = builder.swap(qubits[0], qubits[2]);
    }
    for (size_t i = 0; i < qubits.size(); ++i) {
      std::tie(qubits[i], std::ignore) =
          builder.measure(qubits[i], bits, static_cast<int64_t>(i));
      builder.sink(qubits[i]);
    }
    auto input = builder.finalize(bits);
    ASSERT_TRUE(succeeded(verify(*input)));
    const auto expected = qco::sample(getEntryPoint(*input), 1, 42);
    ASSERT_TRUE(succeeded(expected));
    const MappingPassOptions mappingOptions{
        .niterations = 0,
        .ntrials = 1,
        .seed = 42,
    };
    OwningOpRef<ModuleOp> legacy = input->clone();
    ASSERT_TRUE(succeeded(runMapping(*legacy, target, mappingOptions)));

    for (const char* mode : {"none", "auto", "small", "extended"}) {
      SCOPED_TRACE(mode);
      SCOPED_TRACE(terminalSwap);
      PlacementPassOptions placementOptions;
      placementOptions.patterns = mode;
      placementOptions.niterations = 0;
      placementOptions.ntrials = 1;
      placementOptions.seed = 42;
      OwningOpRef<ModuleOp> moduleOp = input->clone();
      ASSERT_TRUE(succeeded(runPlacement(*moduleOp, target, placementOptions)));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
      size_t allocations = 0;
      size_t swaps = 0;
      moduleOp->walk([&](qco::AllocOp) { ++allocations; });
      moduleOp->walk([&](SWAPOp) { ++swaps; });
      EXPECT_EQ(allocations, 0);
      // A triangle cannot embed in a path; placement must leave routing to
      // MappingPass, including when a pattern search cannot find a layout.
      EXPECT_EQ(swaps, terminalSwap ? 1U : 0U);
      const auto order = (*moduleOp)->getAttrOfType<DenseI64ArrayAttr>(
          mqt::kPlacementOrderAttr);
      ASSERT_TRUE(order);
      EXPECT_EQ(order.size(), qubits.size());

      moduleOp =
          parseSourceString<ModuleOp>(printModule(*moduleOp), context.get());
      ASSERT_TRUE(moduleOp);
      ASSERT_TRUE(succeeded(runMapping(*moduleOp, mappingOptions)));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
      EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
      EXPECT_FALSE(moduleOp->getOperation()->hasAttr("mqt.placement_order"));
      const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
      ASSERT_TRUE(succeeded(actual));
      EXPECT_EQ(*actual, *expected);
      if (StringRef(mode) == "none") {
        EXPECT_EQ(printModule(*moduleOp), printModule(*legacy));
      }
    }
  }
}

TEST_F(MappingPassFixture, RouteExistingStaticSitesThroughUnusedSite) {
  const auto target = getExplicitTarget({7, 19, 42}, {{7, 19}, {19, 42}});
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto firstInput = builder.x(builder.staticQubit(42));
  auto secondInput = builder.staticQubit(7);
  auto [firstQubit, secondQubit] = builder.cx(firstInput, secondInput);
  auto bits = builder.allocClassicalBitRegister(2);
  std::tie(firstQubit, std::ignore) = builder.measure(firstQubit, bits, 0);
  std::tie(secondQubit, std::ignore) = builder.measure(secondQubit, bits, 1);
  builder.sink(firstQubit);
  builder.sink(secondQubit);
  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  const auto expected = qco::sample(getEntryPoint(*moduleOp), 1, 42);
  ASSERT_TRUE(succeeded(expected));
  attachTestEnvironment(*moduleOp, target);
  const auto before = printModule(*moduleOp);
  ASSERT_TRUE(succeeded(runPlacement(*moduleOp)));
  EXPECT_EQ(printModule(*moduleOp), before);
  ASSERT_TRUE(
      succeeded(runMapping(*moduleOp, MappingPassOptions{.ntrials = 1})));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
  SmallVector<uint64_t> usedSites;
  moduleOp->walk([&](StaticOp op) { usedSites.push_back(op.getIndex()); });
  llvm::sort(usedSites);
  EXPECT_EQ(usedSites, (SmallVector<uint64_t>{7, 19, 42}));
  const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
  ASSERT_TRUE(succeeded(actual));
  EXPECT_EQ(*actual, *expected);
}

TEST_F(MappingPassFixture, RejectMalformedPlacementOrderBeforeMutation) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  builder.sink(builder.x(builder.staticQubit(0)));
  auto input = builder.finalize();
  const std::array<Attribute, 5> invalidOrders{
      builder.getStringAttr("invalid"),
      builder.getDenseI64ArrayAttr({0, 1, 2, 3, 4}),
      builder.getDenseI64ArrayAttr({0, 1, 1, 3}),
      builder.getDenseI64ArrayAttr({0, 1, 2, 4}),
      builder.getDenseI64ArrayAttr({1}),
  };
  for (auto order : invalidOrders) {
    OwningOpRef<ModuleOp> moduleOp = input->clone();
    attachTestEnvironment(*moduleOp, getSquareGridTarget(2));
    moduleOp->getOperation()->setAttr("mqt.placement_order", order);
    const auto before = printModule(*moduleOp);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });
    EXPECT_TRUE(failed(runMapping(*moduleOp, MappingPassOptions{})));
    EXPECT_EQ(printModule(*moduleOp), before);
    EXPECT_TRUE(StringRef(diagnostics).contains("placement order"));
  }
}

TEST_F(MappingPassFixture, RejectMismatchedPhysicalLayoutBeforeMutation) {
  const auto target = getExplicitTarget({7, 19, 42}, {{7, 19}, {19, 42}});
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  builder.sink(builder.staticQubit(7));
  auto input = builder.finalize();
  for (const auto& layout : {
           mqt::QubitLayout{
               .initial = {0, 1, 2},
               .routing = {},
               .inputCount = 1,
               .sites = std::vector<int64_t>{42, 7, 19},
           },
           mqt::QubitLayout{
               .initial = {0, 1},
               .routing = {},
               .inputCount = 1,
               .sites = std::vector<int64_t>{7, 19},
           },
           mqt::QubitLayout{
               .initial = {0, 1, 2},
               .routing = {},
               .inputCount = 1,
               .sites = {},
           },
       }) {
    OwningOpRef<ModuleOp> moduleOp = input->clone();
    attachTestEnvironment(*moduleOp, target);
    moduleOp->getOperation()->setAttr("mqt.layout",
                                      layout.toAttr(context.get()));
    // Each dictionary is valid by itself, but does not describe this target.
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    const auto before = printModule(*moduleOp);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });
    EXPECT_TRUE(failed(runMapping(*moduleOp, MappingPassOptions{})));
    EXPECT_EQ(printModule(*moduleOp), before);
    EXPECT_TRUE(StringRef(diagnostics).contains("target site order"));
  }
}

TEST_F(MappingPassFixture,
       PlacementPatternOptionsEmbedRectangleAndTwelveCycle) {
  for (const bool cycle : {false, true}) {
    SmallVector<size_t> order{5, 2, 7, 0, 6, 1, 4, 3};
    SmallVector<CompilerTarget::Coupling> couplings;
    if (cycle) {
      order.append({10, 11, 8, 9});
      for (size_t vertex = 0; vertex < 12; ++vertex) {
        couplings.emplace_back(vertex, (vertex + 1) % 12);
      }
    } else {
      for (size_t row = 0; row < 2; ++row) {
        for (size_t column = 0; column < 3; ++column) {
          couplings.emplace_back(row * 4 + column, row * 4 + column + 1);
        }
      }
      for (size_t column = 0; column < 4; ++column) {
        couplings.emplace_back(column, column + 4);
      }
    }
    const auto target = llvm::cantFail(CompilerTarget::create(
        order.size(), Connectivity::fromCouplings(couplings),
        NativeOperations::unrestricted()));
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    SmallVector<Value> qubits;
    for (size_t i = 0; i < order.size(); ++i) {
      qubits.push_back(builder.allocQubit());
    }
    for (const auto& [a, b] : couplings) {
      std::tie(qubits[order[a]], qubits[order[b]]) =
          builder.cx(qubits[order[a]], qubits[order[b]]);
    }
    for (Value qubit : qubits) {
      builder.sink(qubit);
    }
    auto input = builder.finalize();
    for (const char* mode : {"auto", "small", "extended"}) {
      SCOPED_TRACE(mode);
      PlacementPassOptions options;
      options.patterns = mode;
      options.ntrials = 1;
      options.seed = 42;
      OwningOpRef<ModuleOp> moduleOp = input->clone();
      ASSERT_TRUE(succeeded(runPlacement(*moduleOp, target, options)));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
      EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
      size_t swaps = 0;
      moduleOp->walk([&](SWAPOp) { ++swaps; });
      EXPECT_EQ(swaps, 0);
    }
  }
}

TEST_F(MappingPassFixture, RejectUnknownPlacementPatternsBeforeMutation) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  builder.sink(builder.allocQubit());
  auto moduleOp = builder.finalize();
  attachTestEnvironment(*moduleOp, getSquareGridTarget(2));
  const auto before = printModule(*moduleOp);
  std::string diagnostics;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });
  PlacementPassOptions options;
  options.patterns = "unknown";
  EXPECT_TRUE(failed(runPlacement(*moduleOp, options)));
  EXPECT_EQ(printModule(*moduleOp), before);
  EXPECT_TRUE(StringRef(diagnostics).contains("patterns"));
}

TEST_F(MappingPassFixture, RejectNonExplicitTopologyBeforeMutation) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, Connectivity::allToAll(), NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto qubit = builder.h(builder.allocQubit());
  builder.sink(qubit);
  auto moduleOp = builder.finalize();
  attachTestEnvironment(moduleOp.get(), target);

  std::string diagnostics;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });

  const auto before = printModule(moduleOp.get());
  EXPECT_TRUE(failed(runMapping(moduleOp.get(), MappingPassOptions{})));
  EXPECT_EQ(printModule(moduleOp.get()), before);
  EXPECT_TRUE(
      StringRef(diagnostics).contains("expected an explicit target topology"));
}

TEST_F(MappingPassFixture, RejectOversizedPlacementBeforeMutation) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      1, Connectivity::allToAll(), NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto first = builder.allocQubit();
  auto second = builder.allocQubit();
  builder.sink(first);
  builder.sink(second);
  auto moduleOp = builder.finalize();

  std::string diagnostics;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });

  EXPECT_TRUE(failed(runPlacement(moduleOp.get(), target)));
  EXPECT_TRUE(
      StringRef(diagnostics)
          .contains(
              "requires 2 program qubits, but the target site count is 1"));
}

TEST_F(MappingPassFixture, RejectIndexCapacityBeforeMutation) {
  const auto target = getSquareGridTarget(256);
  for (const bool placement : {false, true}) {
    SCOPED_TRACE(placement);
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    builder.sink(builder.allocQubit());
    auto moduleOp = builder.finalize();
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    attachTestEnvironment(*moduleOp, target);

    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });

    OwningOpRef<ModuleOp> before = moduleOp->clone();
    EXPECT_TRUE(failed(placement
                           ? runPlacement(*moduleOp)
                           : runMapping(*moduleOp, MappingPassOptions{})));
    EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
        *moduleOp, *before, OperationEquivalence::Flags::None));
    EXPECT_TRUE(StringRef(diagnostics).contains("mapping index capacity"));
  }
}

TEST_F(MappingPassFixture, KeepWorkspaceSparseOnLargeTarget) {
  constexpr size_t numTargetQubits = 64;
  std::vector<CompilerTarget::Coupling> couplings;
  couplings.reserve(numTargetQubits - 1);
  for (size_t site = 1; site < numTargetQubits; ++site) {
    couplings.emplace_back(0, static_cast<int64_t>(site));
  }

  const auto target = llvm::cantFail(CompilerTarget::create(
      numTargetQubits, Connectivity::fromCouplings(couplings),
      NativeOperations::unrestricted()));

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  SmallVector<Value> bits(2);
  const auto inputQ0 = builder.allocQubit();
  const auto inputQ1 = builder.allocQubit();
  auto [q0, q1] = builder.cx(inputQ0, inputQ1);
  std::tie(q0, bits[0]) = builder.measure(q0);
  std::tie(q1, bits[1]) = builder.measure(q1);
  builder.sink(q0);
  builder.sink(q1);

  auto moduleOp = builder.finalize(bits);

  ASSERT_TRUE(runMapping(moduleOp.get(), target,
                         MappingPassOptions{.niterations = 1, .ntrials = 1})
                  .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  size_t numStatics = 0;
  size_t numSinks = 0;
  moduleOp->walk([&](StaticOp) { ++numStatics; });
  moduleOp->walk([&](SinkOp) { ++numSinks; });
  EXPECT_GE(numStatics, 2);
  EXPECT_LE(numStatics, 3);
  EXPECT_LT(numStatics, numTargetQubits);
  EXPECT_EQ(numSinks, numStatics);
}

TEST_F(MappingPassFixture, PreserveStoredRegisterControlDuringRouting) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));

  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %reg = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %extra = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.alloc : !qco.qubit
        %q2 = qco.alloc : !qco.qubit
        %measured, %bit = qco.measure %q0 : !qco.qubit
        cbit.store %bit, %reg[%c0] : !cbit.reg<1>
        cbit.store %bit, %extra[%c0] : !cbit.reg<1>
        qco.sink %measured : !qco.qubit
        %one = arith.constant 1 : i64
        %two = arith.addi %one, %one : i64
        %snapshot = cbit.read %reg : !cbit.reg<1> -> i1
        %expected = arith.constant 1 : i1
        %condition = arith.cmpi eq, %snapshot, %expected : i1
        %controlled1 = qco.if %condition args(%arg = %q1) -> (!qco.qubit) {
          %prev_bit = cbit.read %reg : !cbit.reg<1> -> i1

          %flipped = qco.x %arg : !qco.qubit
          %cond_meas, %next_bit = qco.measure %flipped : !qco.qubit

          %changed = arith.xori %prev_bit, %next_bit : i1
          cbit.store %changed, %reg[%c0] : !cbit.reg<1>

          qco.yield %cond_meas : !qco.qubit
        } else args(%arg = %q1) {
          qco.yield %arg : !qco.qubit
        }
        %next1, %next2 = qco.swap %controlled1, %q2
            : !qco.qubit, !qco.qubit
        qco.sink %next1 : !qco.qubit
        qco.sink %next2 : !qco.qubit
        return %extra : !cbit.reg<1>
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());

  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  attachTestEnvironment(moduleOp.get(), target);

  PassManager mappingPm(context.get());
  mappingPm.addPass(createMappingPass(MappingPassOptions{.ntrials = 1}));
  ASSERT_TRUE(succeeded(mappingPm.run(moduleOp.get())));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  auto func = mqt::getEntryPoint(*moduleOp);
  auto alloc = *func.getOps<cbit::AllocOp>().begin();
  auto measure = *func.getOps<MeasureOp>().begin();
  auto store = *func.getOps<StoreOp>().begin();
  auto snapshot = *func.getOps<ReadOp>().begin();
  auto comparison = *func.getOps<arith::CmpIOp>().begin();
  auto conditional = *func.getOps<IfOp>().begin();

  Block* condBody = conditional.getBody();
  auto condRead = *condBody->getOps<ReadOp>().begin();
  auto condMeasure = *condBody->getOps<MeasureOp>().begin();
  auto condXOR = *condBody->getOps<arith::XOrIOp>().begin();
  auto condStore = *condBody->getOps<StoreOp>().begin();

  ASSERT_TRUE(alloc);
  ASSERT_TRUE(measure);
  ASSERT_TRUE(store);
  ASSERT_TRUE(snapshot);
  ASSERT_TRUE(comparison);
  ASSERT_TRUE(conditional);

  ASSERT_TRUE(condRead);
  ASSERT_TRUE(condMeasure);
  ASSERT_TRUE(condXOR);
  ASSERT_TRUE(condStore);

  ASSERT_TRUE(alloc->isBeforeInBlock(measure));
  ASSERT_TRUE(measure->isBeforeInBlock(store));
  ASSERT_TRUE(store->isBeforeInBlock(snapshot));
  ASSERT_TRUE(snapshot->isBeforeInBlock(comparison));
  ASSERT_TRUE(comparison->isBeforeInBlock(conditional));

  ASSERT_TRUE(condRead->isBeforeInBlock(condStore));
  ASSERT_TRUE(condRead->isBeforeInBlock(condXOR));
  ASSERT_TRUE(condMeasure->isBeforeInBlock(condXOR));
  ASSERT_TRUE(condMeasure->isBeforeInBlock(condStore));
}

TEST_F(MappingPassFixture, FailNoEntryPoint) {
  const auto topology = getSquareGridTarget(2);
  for (const auto& target : {topology, withNativeBasis(topology, "cx")}) {
    OwningOpRef moduleOp = ModuleOp::create(UnknownLoc::get(context.get()));
    attachTestEnvironment(*moduleOp, target);
    const auto before = printModule(*moduleOp);

    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });

    PassManager pm(context.get());
    pm.addPass(createMappingPass(MappingPassOptions{}));
    EXPECT_TRUE(failed(pm.run(*moduleOp)));
    EXPECT_NE(diagnostics.find("does not contain an entry point function"),
              std::string::npos);
    EXPECT_EQ(printModule(*moduleOp), before);
  }
}

TEST_P(MappingPassTest, MapScalarAllocation) {
  const auto& target = GetParam();

  QCOProgramBuilder builder(context.get());
  builder.initialize();
  Value q0;
  Value c0;
  q0 = builder.allocQubit();
  q0 = builder.h(q0);
  std::tie(q0, c0) = builder.measure(q0);
  builder.sink(q0);
  auto moduleOp = builder.finalize(c0);

  auto res = runMapping(moduleOp.get(), target, MappingPassOptions{});

  ASSERT_TRUE(res.succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  size_t numAllocations = 0;
  size_t numStatics = 0;
  moduleOp->walk([&](qco::AllocOp) { ++numAllocations; });
  moduleOp->walk([&](StaticOp) { ++numStatics; });
  EXPECT_EQ(numAllocations, 0);
  EXPECT_EQ(numStatics, 1);
}

TEST_F(MappingPassFixture, ExpandNonAdjacentTwoQubitIfOnLineTarget) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value q0 = builder.allocQubit();
  Value q1 = builder.allocQubit();
  Value q2 = builder.allocQubit();

  std::tie(q0, q1) = builder.swap(q0, q1);
  std::tie(q1, q2) = builder.swap(q1, q2);

  auto conditionalResults = builder.qcoIf(
      true, {q0, q2},
      [&](ValueRange args) {
        auto [then0, then2] = builder.swap(args[0], args[1]);
        return SmallVector<Value>{then0, then2};
      },
      [](ValueRange args) { return llvm::to_vector(args); });

  builder.sink(conditionalResults[0]);
  builder.sink(q1);
  builder.sink(conditionalResults[1]);
  auto moduleOp = builder.finalize();

  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  IfOp conditional;
  moduleOp->walk([&](IfOp candidate) { conditional = candidate; });
  ASSERT_TRUE(conditional);
  EXPECT_EQ(conditional.getQubits().size(), 3U);
}

TEST_P(MappingPassTest, MapMixedScalarAndTensorAllocations) {
  const auto& target = GetParam();

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value scalar = builder.allocQubit();
  Value tensor = builder.qtensorAlloc(2);
  Value tensorQubit0;
  Value tensorQubit1;
  std::tie(tensor, tensorQubit0) = builder.qtensorExtract(tensor, 0);
  std::tie(tensor, tensorQubit1) = builder.qtensorExtract(tensor, 1);

  scalar = builder.h(scalar);
  std::tie(scalar, tensorQubit0) = builder.cx(scalar, tensorQubit0);
  std::tie(tensorQubit0, tensorQubit1) =
      builder.rzx(0.5, tensorQubit0, tensorQubit1);

  builder.sink(scalar);
  tensor = builder.qtensorInsert(tensorQubit0, tensor, 0);
  tensor = builder.qtensorInsert(tensorQubit1, tensor, 1);
  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize();
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  size_t numScalarAllocations = 0;
  size_t numTensorAllocations = 0;
  moduleOp->walk([&](qco::AllocOp) { ++numScalarAllocations; });
  moduleOp->walk([&](qtensor::AllocOp) { ++numTensorAllocations; });
  EXPECT_EQ(numScalarAllocations, 0);
  EXPECT_EQ(numTensorAllocations, 0);
}

TEST_P(MappingPassTest, MapProgramAfterQubitReuse) {
  const auto& target = GetParam();

  QCOProgramBuilder builder(context.get());
  builder.initialize();
  Value q0 = builder.allocQubit();
  q0 = builder.h(q0);
  Value bit0;
  std::tie(q0, bit0) = builder.measure(q0);
  builder.sink(q0);

  Value q1 = builder.allocQubit();
  q1 = builder.x(q1);
  Value bit1;
  std::tie(q1, bit1) = builder.measure(q1);
  builder.sink(q1);
  auto moduleOp = builder.finalize({bit0, bit1});
  attachTestEnvironment(moduleOp.get(), target);

  PassManager pm(context.get());
  pm.addPass(createReuseQubits());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createMappingPass(MappingPassOptions{.ntrials = 1}));
  pm.addPass(createCanonicalizerPass());
  ASSERT_TRUE(pm.run(moduleOp.get()).succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  size_t numStatics = 0;
  size_t numResets = 0;
  moduleOp->walk([&](StaticOp) { ++numStatics; });
  moduleOp->walk([&](ResetOp) { ++numResets; });
  EXPECT_EQ(numStatics, 1);
  EXPECT_EQ(numResets, 1);
}

TEST_F(MappingPassFixture, FailNestedHigherArityUnitary) {
  const auto target = getSquareGridTarget(2);

  QCOProgramBuilder builder(context.get());
  builder.initialize();
  SmallVector<Value> qubits{
      builder.allocQubit(),
      builder.allocQubit(),
      builder.allocQubit(),
  };
  qubits = llvm::to_vector(builder.qcoIf(
      true, qubits,
      [&](ValueRange args) {
        auto [controls, targetQubit] = builder.mcx({args[0], args[1]}, args[2]);
        return SmallVector<Value>{controls[0], controls[1], targetQubit};
      },
      [](ValueRange args) { return llvm::to_vector(args); }));
  for (auto qubit : qubits) {
    builder.sink(qubit);
  }

  auto moduleOp = builder.finalize();

  std::string diagnostics;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });

  EXPECT_TRUE(failed(runMapping(moduleOp.get(), target, MappingPassOptions{})));
  EXPECT_TRUE(
      StringRef(diagnostics)
          .contains("decompose it to one- and two-qubit operations first"))
      << diagnostics;

  size_t numAllocations = 0;
  size_t numStatics = 0;
  moduleOp->walk([&](qco::AllocOp) { ++numAllocations; });
  moduleOp->walk([&](StaticOp) { ++numStatics; });
  EXPECT_EQ(numAllocations, 3);
  EXPECT_EQ(numStatics, 0);
}

TEST_F(MappingPassFixture, FailNoExtractAfterInsert) {
  const auto target = getSquareGridTarget(2);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor0 = builder.qtensorAlloc(1);

  Value q0;
  Value c0;
  std::tie(tensor0, q0) = builder.qtensorExtract(tensor0, 0);
  q0 = builder.h(q0);
  tensor0 = builder.qtensorInsert(q0, tensor0, 0);

  std::tie(tensor0, q0) = builder.qtensorExtract(tensor0, 0);
  q0 = builder.x(q0);
  std::tie(q0, c0) = builder.measure(q0);
  tensor0 = builder.qtensorInsert(q0, tensor0, 0);

  builder.qtensorDealloc(tensor0);

  auto moduleOp = builder.finalize(c0);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{}).failed());
}

TEST_P(MappingPassTest, FailTooManyQubitsForArch) {
  const auto& target = GetParam();
  const auto size = static_cast<int64_t>(target.numSites()) + 1;

  SmallVector<Value> bits(size);
  SmallVector<Value> qubits(size);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor = builder.qtensorAlloc(size);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(tensor, qubits[i]) = builder.qtensorExtract(tensor, i);
    qubits[i] = builder.h(qubits[i]);
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
  }

  for (int64_t i = 0; i < size; ++i) {
    tensor = builder.qtensorInsert(qubits[i], tensor, i);
  }

  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{}).failed());
}

TEST_P(MappingPassTest, MapFlatGHZ) {
  const auto& target = GetParam();
  const int64_t size = 3;

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  auto tensor = builder.qtensorAlloc(3);
  for (int64_t i = 0; i < size; ++i) {
    std::tie(tensor, qubits[i]) = builder.qtensorExtract(tensor, i);
  }

  flatGHZ(builder, qubits);

  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
  }

  for (int64_t i = 0; i < size; ++i) {
    tensor = builder.qtensorInsert(qubits[i], tensor, i);
  }

  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapLoopBasedGHZByUnrolling) {
  const auto& target = GetParam();
  const auto size = static_cast<int64_t>(target.numSites());

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  PassManager pm(context.get());
  pm.addNestedPass<func::FuncOp>(createQuantumLoopUnroll());
  populateQCOCleanupPipeline(pm);
  pm.addPass(createMappingPass(MappingPassOptions{}));

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor = builder.qtensorAlloc(size);

  loopGHZ(builder, tensor, size);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(tensor, qubits[i]) = builder.qtensorExtract(tensor, i);
  }

  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
  }

  for (int64_t i = 0; i < size; ++i) {
    tensor = builder.qtensorInsert(qubits[i], tensor, i);
  }

  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize(bits);
  attachTestEnvironment(moduleOp.get(), target);
  ASSERT_TRUE(pm.run(moduleOp.get()).succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapGroverLike) {
  const auto& target = GetParam();
  const int64_t size = 5;

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor = builder.qtensorAlloc(4);
  Value flagTensor = builder.qtensorAlloc(1);

  std::tie(tensor, qubits[0]) = builder.qtensorExtract(tensor, 0);
  std::tie(tensor, qubits[1]) = builder.qtensorExtract(tensor, 1);
  std::tie(tensor, qubits[2]) = builder.qtensorExtract(tensor, 2);
  std::tie(tensor, qubits[3]) = builder.qtensorExtract(tensor, 3);
  std::tie(flagTensor, qubits[4]) = builder.qtensorExtract(flagTensor, 0);

  qubits[0] = builder.h(qubits[0]);
  qubits[1] = builder.h(qubits[1]);
  qubits[2] = builder.h(qubits[2]);
  qubits[3] = builder.h(qubits[3]);
  qubits[4] = builder.x(qubits[4]);

  qubits =
      builder.scfFor(1, 3, 1, qubits, [&builder](Value, ValueRange iterArgs) {
        Value iterQ0 = iterArgs[0];
        Value iterQ1 = iterArgs[1];
        Value iterQ2 = iterArgs[2];
        Value iterQ3 = iterArgs[3];
        Value iterFlag = iterArgs[4];

        std::tie(iterQ0, iterQ2) = builder.cx(iterQ0, iterQ2);
        std::tie(iterQ2, iterQ3) = builder.cx(iterQ2, iterQ3);
        std::tie(iterQ3, iterQ0) = builder.cx(iterQ3, iterQ0);
        std::tie(iterQ0, iterFlag) = builder.cx(iterQ0, iterFlag);

        return SmallVector<Value>{iterQ0, iterQ1, iterQ2, iterQ3, iterFlag};
      });
  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
  }

  tensor = builder.qtensorInsert(qubits[0], tensor, 0);
  tensor = builder.qtensorInsert(qubits[1], tensor, 1);
  tensor = builder.qtensorInsert(qubits[2], tensor, 2);
  tensor = builder.qtensorInsert(qubits[3], tensor, 3);
  flagTensor = builder.qtensorInsert(qubits[4], flagTensor, 0);

  builder.qtensorDealloc(tensor);
  builder.qtensorDealloc(flagTensor);

  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapParallelLoops) {
  const auto& target = GetParam();
  constexpr int64_t size = 6;

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor = builder.qtensorAlloc(size);
  for (int64_t i = 0; i < size; ++i) {
    std::tie(tensor, qubits[i]) = builder.qtensorExtract(tensor, i);
    qubits[i] = builder.h(qubits[i]);
  }

  auto upForResults =
      builder.scfFor(1, 3, 1, {qubits[0], qubits[1], qubits[2]},
                     [&builder](Value, ValueRange iterArgs) {
                       Value iterQ0 = iterArgs[0];
                       Value iterQ1 = iterArgs[1];
                       Value iterQ2 = iterArgs[2];

                       std::tie(iterQ0, iterQ1) = builder.cx(iterQ0, iterQ1);
                       iterQ0 = builder.h(iterQ0);
                       std::tie(iterQ0, iterQ1) = builder.cz(iterQ0, iterQ1);
                       std::tie(iterQ1, iterQ2) = builder.cz(iterQ1, iterQ2);
                       std::tie(iterQ0, iterQ2) = builder.cx(iterQ0, iterQ2);

                       return SmallVector<Value>{iterQ0, iterQ1, iterQ2};
                     });

  qubits[0] = upForResults[0];
  qubits[1] = upForResults[1];
  qubits[2] = upForResults[2];

  auto downForResults =
      builder.scfFor(1, 3, 1, {qubits[3], qubits[4], qubits[5]},
                     [&builder](Value, ValueRange iterArgs) {
                       Value iterQ0 = iterArgs[0];
                       Value iterQ1 = iterArgs[1];
                       Value iterQ2 = iterArgs[2];

                       std::tie(iterQ0, iterQ1) = builder.cx(iterQ0, iterQ1);
                       iterQ0 = builder.h(iterQ0);
                       std::tie(iterQ1, iterQ2) = builder.cz(iterQ1, iterQ2);
                       std::tie(iterQ0, iterQ1) = builder.cz(iterQ0, iterQ1);
                       std::tie(iterQ0, iterQ2) = builder.cx(iterQ0, iterQ2);

                       return SmallVector<Value>{iterQ0, iterQ1, iterQ2};
                     });

  qubits[3] = downForResults[0];
  qubits[4] = downForResults[1];
  qubits[5] = downForResults[2];

  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
  }

  for (int64_t i = 0; i < size; ++i) {
    tensor = builder.qtensorInsert(qubits[i], tensor, i);
  }

  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapParallelLoopsWithClassicalDependencies) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.alloc : !qco.qubit
        %q2 = qco.alloc : !qco.qubit
        %q3 = qco.alloc : !qco.qubit
        %q4 = qco.alloc : !qco.qubit
        %q5 = qco.alloc : !qco.qubit
        %q6 = qco.alloc : !qco.qubit
        %q7 = qco.alloc : !qco.qubit
        %a0, %a1, %s1 = scf.for %i = %c0 to %c1 step %c1
            iter_args(%x = %q0, %y = %q1, %s = %c1)
            -> (!qco.qubit, !qco.qubit, index) {
          %nx, %ny = qco.swap %x, %y
              : !qco.qubit, !qco.qubit
          scf.yield %nx, %ny, %s : !qco.qubit, !qco.qubit, index
        }
        %b0, %b1, %s2 = scf.for %i = %c0 to %s1 step %c1
            iter_args(%x = %q2, %y = %q3, %s = %s1)
            -> (!qco.qubit, !qco.qubit, index) {
          %nx, %ny = qco.swap %x, %y
              : !qco.qubit, !qco.qubit
          scf.yield %nx, %ny, %s : !qco.qubit, !qco.qubit, index
        }
        %d0, %d1, %s3 = scf.for %i = %c0 to %s2 step %c1
            iter_args(%x = %q4, %y = %q5, %s = %s2)
            -> (!qco.qubit, !qco.qubit, index) {
          %nx, %ny = qco.swap %x, %y
              : !qco.qubit, !qco.qubit
          scf.yield %nx, %ny, %s : !qco.qubit, !qco.qubit, index
        }
        %e0, %e1, %s4 = scf.for %i = %c0 to %s3 step %c1
            iter_args(%x = %q6, %y = %q7, %s = %s3)
            -> (!qco.qubit, !qco.qubit, index) {
          %nx, %ny = qco.swap %x, %y
              : !qco.qubit, !qco.qubit
          scf.yield %nx, %ny, %s : !qco.qubit, !qco.qubit, index
        }
        qco.sink %a0 : !qco.qubit
        qco.sink %a1 : !qco.qubit
        qco.sink %b0 : !qco.qubit
        qco.sink %b1 : !qco.qubit
        qco.sink %d0 : !qco.qubit
        qco.sink %d1 : !qco.qubit
        qco.sink %e0 : !qco.qubit
        qco.sink %e1 : !qco.qubit
        return
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapForWithClassicalIterArg) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main() -> i64 attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %state = arith.constant 0 : i64
        %one = arith.constant 1 : i64
        %tensor0 = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
        %tensor1, %q0 = qtensor.extract %tensor0[%c0] : tensor<2x!qco.qubit>
        %tensor2, %q1 = qtensor.extract %tensor1[%c1] : tensor<2x!qco.qubit>
        %next_state, %next_q0, %next_q1 =
            scf.for %iv = %c0 to %c2 step %c1
                iter_args(%iter_state = %state, %iter_q0 = %q0,
                          %iter_q1 = %q1)
                -> (i64, !qco.qubit, !qco.qubit) {
          %updated_state = arith.addi %iter_state, %one : i64
          %updated_q0, %updated_q1 =
              qco.swap %iter_q0, %iter_q1
                  : !qco.qubit, !qco.qubit
          scf.yield %updated_state, %updated_q0, %updated_q1
              : i64, !qco.qubit, !qco.qubit
        }
        %tensor3 = qtensor.insert %next_q0 into %tensor2[%c0]
            : tensor<2x!qco.qubit>
        %tensor4 = qtensor.insert %next_q1 into %tensor3[%c1]
            : tensor<2x!qco.qubit>
        qtensor.dealloc %tensor4 : tensor<2x!qco.qubit>
        return %next_state : i64
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(verify(*moduleOp).succeeded());
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  EXPECT_TRUE(verify(*moduleOp).succeeded());
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapTypeChangingWhileWithClassicalState) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main() -> i64 attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %false = arith.constant false
        %state = arith.constant 0 : i32
        %tensor0 = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
        %tensor1, %q0 = qtensor.extract %tensor0[%c0] : tensor<2x!qco.qubit>
        %tensor2, %q1 = qtensor.extract %tensor1[%c1] : tensor<2x!qco.qubit>
        %next_state, %next_q0, %next_q1 =
            scf.while (%iter_state = %state, %iter_q0 = %q0,
                       %iter_q1 = %q1)
                : (i32, !qco.qubit, !qco.qubit)
                  -> (i64, !qco.qubit, !qco.qubit) {
          %extended_state = arith.extsi %iter_state : i32 to i64
          %updated_q0, %updated_q1 =
              qco.swap %iter_q0, %iter_q1
                  : !qco.qubit, !qco.qubit
          scf.condition(%false) %extended_state, %updated_q0, %updated_q1
              : i64, !qco.qubit, !qco.qubit
        } do {
        ^bb0(%after_state: i64, %after_q0: !qco.qubit,
             %after_q1: !qco.qubit):
          %truncated_state = arith.trunci %after_state : i64 to i32
          scf.yield %truncated_state, %after_q0, %after_q1
              : i32, !qco.qubit, !qco.qubit
        }
        %tensor3 = qtensor.insert %next_q0 into %tensor2[%c0]
            : tensor<2x!qco.qubit>
        %tensor4 = qtensor.insert %next_q1 into %tensor3[%c1]
            : tensor<2x!qco.qubit>
        qtensor.dealloc %tensor4 : tensor<2x!qco.qubit>
        return %next_state : i64
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(verify(*moduleOp).succeeded());
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  EXPECT_TRUE(verify(*moduleOp).succeeded());
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapIfWithClassicalResult) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main() -> i64 attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %tensor0 = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
        %tensor1, %q0 = qtensor.extract %tensor0[%c0]
            : tensor<2x!qco.qubit>
        %tensor2, %q1 = qtensor.extract %tensor1[%c1]
            : tensor<2x!qco.qubit>
        %q2 = qco.h %q0 : !qco.qubit
        %q3, %condition = qco.measure %q2 : !qco.qubit
        %state, %q4, %q5 = qco.if %condition
            args(%arg0 = %q3, %arg1 = %q1)
            -> (i64, !qco.qubit, !qco.qubit) {
          %next0, %next1 = qco.swap %arg0, %arg1
              : !qco.qubit, !qco.qubit
          %then = arith.constant 1 : i64
          qco.yield %then, %next0, %next1
              : i64, !qco.qubit, !qco.qubit
        } else args(%arg0 = %q3, %arg1 = %q1) {
          %else = arith.constant 2 : i64
          qco.yield %else, %arg0, %arg1
              : i64, !qco.qubit, !qco.qubit
        }
        %tensor3 = qtensor.insert %q4 into %tensor2[%c0]
            : tensor<2x!qco.qubit>
        %tensor4 = qtensor.insert %q5 into %tensor3[%c1]
            : tensor<2x!qco.qubit>
        qtensor.dealloc %tensor4 : tensor<2x!qco.qubit>
        return %state : i64
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  IfOp ifOp;
  moduleOp->walk([&](IfOp candidate) { ifOp = candidate; });
  ASSERT_TRUE(ifOp);
  ASSERT_EQ(ifOp.getClassicalResults().size(), 1);
  EXPECT_TRUE(ifOp.getClassicalResults().front().getType().isInteger(64));
  for (YieldOp yield : {ifOp.thenYield(), ifOp.elseYield()}) {
    ASSERT_EQ(yield.getNumOperands(), ifOp.getNumResults());
    EXPECT_TRUE(yield.getOperand(0).getType().isInteger(64));
  }
}

TEST_P(MappingPassTest, MapIndexSwitchWithClassicalResult) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main(%selector: index) -> i64
          attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %tensor0 = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
        %tensor1, %q0 = qtensor.extract %tensor0[%c0]
            : tensor<2x!qco.qubit>
        %tensor2, %q1 = qtensor.extract %tensor1[%c1]
            : tensor<2x!qco.qubit>
        %state, %q2, %q3 = qco.index_switch %selector
            -> (i64, !qco.qubit, !qco.qubit)
        case 0 args(%arg0 = %q0, %arg1 = %q1) {
          %next0, %next1 = qco.swap %arg0, %arg1
              : !qco.qubit, !qco.qubit
          %case = arith.constant 1 : i64
          qco.yield %case, %next0, %next1
              : i64, !qco.qubit, !qco.qubit
        }
        case 1 args(%arg0 = %q0, %arg1 = %q1) {
          %next0, %next1 = qco.swap %arg0, %arg1
              : !qco.qubit, !qco.qubit
          %case = arith.constant 2 : i64
          qco.yield %case, %next0, %next1
              : i64, !qco.qubit, !qco.qubit
        }
        default args(%arg0 = %q0, %arg1 = %q1) {
          %default = arith.constant 3 : i64
          qco.yield %default, %arg0, %arg1
              : i64, !qco.qubit, !qco.qubit
        }
        %tensor3 = qtensor.insert %q2 into %tensor2[%c0]
            : tensor<2x!qco.qubit>
        %tensor4 = qtensor.insert %q3 into %tensor3[%c1]
            : tensor<2x!qco.qubit>
        qtensor.dealloc %tensor4 : tensor<2x!qco.qubit>
        return %state : i64
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));

  IndexSwitchOp switchOp;
  moduleOp->walk([&](IndexSwitchOp candidate) { switchOp = candidate; });
  ASSERT_TRUE(switchOp);
  ASSERT_EQ(switchOp.getClassicalResults().size(), 1);
  EXPECT_TRUE(switchOp.getClassicalResults().front().getType().isInteger(64));
  for (Region* region : switchOp.getRegions()) {
    auto yield = cast<YieldOp>(region->front().getTerminator());
    ASSERT_EQ(yield.getNumOperands(), switchOp.getNumResults());
    EXPECT_TRUE(yield.getOperand(0).getType().isInteger(64));
  }
}

TEST_P(MappingPassTest, MapIndexSwitchRegions) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main(%selector: index)
          attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %tensor0 = qtensor.alloc(%c3) : tensor<3x!qco.qubit>
        %tensor1, %q0 = qtensor.extract %tensor0[%c0]
            : tensor<3x!qco.qubit>
        %tensor2, %q1 = qtensor.extract %tensor1[%c1]
            : tensor<3x!qco.qubit>
        %tensor3, %q2 = qtensor.extract %tensor2[%c2]
            : tensor<3x!qco.qubit>
        %q3, %q4, %q5 = qco.index_switch %selector
            -> (!qco.qubit, !qco.qubit, !qco.qubit)
        case 0 args(%arg0 = %q0, %arg1 = %q1, %arg2 = %q2) {
          %next0, %next1 = qco.swap %arg0, %arg1
              : !qco.qubit, !qco.qubit
          qco.yield %next0, %next1, %arg2
              : !qco.qubit, !qco.qubit, !qco.qubit
        }
        case 1 args(%arg0 = %q0, %arg1 = %q1, %arg2 = %q2) {
          %next1, %next2 = qco.swap %arg1, %arg2
              : !qco.qubit, !qco.qubit
          qco.yield %arg0, %next1, %next2
              : !qco.qubit, !qco.qubit, !qco.qubit
        }
        default args(%arg0 = %q0, %arg1 = %q1, %arg2 = %q2) {
          %next0, %next2 = qco.swap %arg0, %arg2
              : !qco.qubit, !qco.qubit
          qco.yield %next0, %arg1, %next2
              : !qco.qubit, !qco.qubit, !qco.qubit
        }
        %tensor4 = qtensor.insert %q3 into %tensor3[%c0]
            : tensor<3x!qco.qubit>
        %tensor5 = qtensor.insert %q4 into %tensor4[%c1]
            : tensor<3x!qco.qubit>
        %tensor6 = qtensor.insert %q5 into %tensor5[%c2]
            : tensor<3x!qco.qubit>
        qtensor.dealloc %tensor6 : tensor<3x!qco.qubit>
        return
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  size_t numSwaps = 0;
  moduleOp->walk([&](SWAPOp) { ++numSwaps; });
  EXPECT_GT(numSwaps, 3);
}

TEST_P(MappingPassTest, MapNestedOperationOnceWhileIndependentWiresAdvance) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main(%selector: index)
          attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %c3 = arith.constant 3 : index
        %c4 = arith.constant 4 : index
        %tensor0 = qtensor.alloc(%c4) : tensor<4x!qco.qubit>
        %tensor1, %q0 = qtensor.extract %tensor0[%c0]
            : tensor<4x!qco.qubit>
        %tensor2, %q1 = qtensor.extract %tensor1[%c1]
            : tensor<4x!qco.qubit>
        %tensor3, %q2 = qtensor.extract %tensor2[%c2]
            : tensor<4x!qco.qubit>
        %tensor4, %q3 = qtensor.extract %tensor3[%c3]
            : tensor<4x!qco.qubit>
        %q4, %q5 = qco.index_switch %selector
            -> (!qco.qubit, !qco.qubit)
        case 0 args(%arg0 = %q0, %arg1 = %q1) {
          %next0, %next1 = qco.swap %arg0, %arg1
              : !qco.qubit, !qco.qubit
          qco.yield %next0, %next1 : !qco.qubit, !qco.qubit
        }
        default args(%arg0 = %q0, %arg1 = %q1) {
          qco.yield %arg0, %arg1 : !qco.qubit, !qco.qubit
        }
        %q6, %q7 = qco.barrier %q2, %q3
            : !qco.qubit, !qco.qubit
        %q8, %q9 = qco.barrier %q6, %q7
            : !qco.qubit, !qco.qubit
        %tensor5 = qtensor.insert %q4 into %tensor4[%c0]
            : tensor<4x!qco.qubit>
        %tensor6 = qtensor.insert %q5 into %tensor5[%c1]
            : tensor<4x!qco.qubit>
        %tensor7 = qtensor.insert %q8 into %tensor6[%c2]
            : tensor<4x!qco.qubit>
        %tensor8 = qtensor.insert %q9 into %tensor7[%c3]
            : tensor<4x!qco.qubit>
        qtensor.dealloc %tensor8 : tensor<4x!qco.qubit>
        return
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  EXPECT_TRUE(succeeded(verify(*moduleOp)));

  size_t numIndexSwitches = 0;
  moduleOp->walk([&](IndexSwitchOp) { ++numIndexSwitches; });
  EXPECT_EQ(numIndexSwitches, 1);
}

TEST_P(MappingPassTest, MapSABRECircuit) {
  const auto& target = GetParam();
  constexpr int64_t size = 6;

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensorUp = builder.qtensorAlloc(4);
  Value tensorDown = builder.qtensorAlloc(2);

  std::tie(tensorUp, qubits[0]) = builder.qtensorExtract(tensorUp, 0);
  std::tie(tensorUp, qubits[1]) = builder.qtensorExtract(tensorUp, 1);
  std::tie(tensorUp, qubits[2]) = builder.qtensorExtract(tensorUp, 2);
  std::tie(tensorUp, qubits[3]) = builder.qtensorExtract(tensorUp, 3);
  std::tie(tensorDown, qubits[4]) = builder.qtensorExtract(tensorDown, 0);
  std::tie(tensorDown, qubits[5]) = builder.qtensorExtract(tensorDown, 1);

  qubits[0] = builder.h(qubits[0]);
  qubits[1] = builder.h(qubits[1]);
  qubits[4] = builder.h(qubits[4]);

  qubits[0] = builder.z(qubits[0]);
  std::tie(qubits[1], qubits[2]) = builder.cx(qubits[1], qubits[2]);
  std::tie(qubits[4], qubits[5]) = builder.cx(qubits[4], qubits[5]);

  std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);

  qubits[0] = builder.h(qubits[0]);
  qubits[1] = builder.y(qubits[1]);
  std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);

  std::tie(qubits[2], qubits[3]) = builder.cx(qubits[2], qubits[3]);

  qubits[2] = builder.h(qubits[2]);
  qubits[3] = builder.h(qubits[3]);

  std::tie(qubits[1], qubits[2]) = builder.cx(qubits[1], qubits[2]);
  std::tie(qubits[3], qubits[5]) = builder.cx(qubits[3], qubits[5]);

  qubits[3] = builder.z(qubits[3]);

  std::tie(qubits[3], qubits[4]) = builder.cx(qubits[3], qubits[4]);

  std::tie(qubits[3], qubits[0]) = builder.cx(qubits[3], qubits[0]);

  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
  }

  tensorUp = builder.qtensorInsert(qubits[0], tensorUp, 0);
  tensorUp = builder.qtensorInsert(qubits[1], tensorUp, 1);
  tensorUp = builder.qtensorInsert(qubits[2], tensorUp, 2);
  tensorUp = builder.qtensorInsert(qubits[3], tensorUp, 3);
  tensorDown = builder.qtensorInsert(qubits[4], tensorDown, 0);
  tensorDown = builder.qtensorInsert(qubits[5], tensorDown, 1);

  builder.qtensorDealloc(tensorUp);
  builder.qtensorDealloc(tensorDown);

  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapBranchingGHZ) {
  const auto& target = GetParam();
  constexpr int64_t size = 7;

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor = builder.qtensorAlloc(size);
  for (int64_t i = 0; i < size; ++i) {
    std::tie(tensor, qubits[i]) = builder.qtensorExtract(tensor, i);
  }

  qubits[0] = builder.h(qubits[0]);
  std::tie(qubits[0], bits[0]) = builder.measure(qubits[0]);

  qubits = builder.qcoIf(
      bits[0], qubits,
      [&](ValueRange args) {
        SmallVector<Value> argQs(args);
        flatGHZ(builder, argQs);
        return argQs;
      },
      [&](ValueRange args) {
        SmallVector<Value> argQs(llvm::reverse(args));
        flatGHZ(builder, argQs);
        return llvm::to_vector(llvm::reverse(argQs));
      });

  flatGHZ(builder, qubits);

  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
  }

  for (int64_t i = 0; i < size; ++i) {
    tensor = builder.qtensorInsert(qubits[i], tensor, i);
  }

  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapDoUntil) {
  const auto& target = GetParam();
  const auto size = 4;

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor = builder.qtensorAlloc(size);
  SmallVector<Value> qubits(size);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(tensor, qubits[i]) = builder.qtensorExtract(tensor, i);
  }

  qubits = builder.scfWhile(
      qubits,
      [&](ValueRange args) {
        SmallVector<Value> beforeArgs(args);
        SmallVector<Value> beforeBits(args);

        flatGHZ(builder, beforeArgs);

        beforeArgs = builder.barrier(beforeArgs);

        for (int64_t i = 0; i < size; ++i) {
          std::tie(beforeArgs[i], beforeBits[i]) =
              builder.measure(beforeArgs[i]);
        }

        for (int64_t i = 0; i < size - 1; ++i) {
          beforeBits[i + 1] =
              arith::AndIOp::create(builder, beforeBits[i], beforeBits[i + 1])
                  .getResult();
        }

        builder.scfCondition(beforeBits[size - 1], beforeArgs);
        return beforeArgs;
      },
      [&](ValueRange args) {
        SmallVector<Value> afterArgs(args);
        flatGHZ(builder, afterArgs);
        return afterArgs;
      });

  flatGHZ(builder, qubits);

  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    tensor = builder.qtensorInsert(qubits[i], tensor, i);
  }

  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize();
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapNestedForSwitch) {
  const auto& target = GetParam();
  const auto size = 9;

  std::mt19937 gen(42);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value tensor = builder.qtensorAlloc(size);
  SmallVector<Value> qubits(size);

  for (int64_t i = 0; i < size; ++i) {
    std::tie(tensor, qubits[i]) = builder.qtensorExtract(tensor, i);
  }

  qubits = builder.scfFor(0, 1000, 1, qubits, [&](Value, ValueRange initArgs) {
    SmallVector<Value> args(initArgs);

    std::tie(args[0], args[3]) = builder.cx(args[0], args[3]);
    std::tie(args[0], args[6]) = builder.cx(args[0], args[6]);

    SmallVector<Value> t(ArrayRef<Value>(args).slice(0, 3));
    SmallVector<Value> m(ArrayRef<Value>(args).slice(3, 3));
    SmallVector<Value> b(ArrayRef<Value>(args).slice(6, 3));

    flatGHZ(builder, t);
    flatGHZ(builder, m);
    flatGHZ(builder, b);

    args.clear();
    args.append(t.begin(), t.end());
    args.append(m.begin(), m.end());
    args.append(b.begin(), b.end());

    args = builder.barrier(args);

    auto cnt = arith::ConstantIntOp::create(builder, builder.getI64Type(), 0)
                   .getResult();
    for (auto& arg : args) {
      Value bit;
      std::tie(arg, bit) = builder.measure(arg);
      cnt = arith::AddUIExtendedOp::create(
                builder, cnt,
                arith::ExtUIOp::create(builder, builder.getI64Type(), bit)
                    .getResult())
                .getSum();
    }
    auto index =
        arith::IndexCastOp::create(builder, builder.getIndexType(), cnt);

    const auto cases = to_vector(llvm::seq<int64_t>(1, size));

    SmallVector<std::function<SmallVector<Value>(ValueRange)>> bodies(
        cases.size());
    for (auto& body : bodies) {
      body = [&](ValueRange initArgs) {
        std::uniform_int_distribution<size_t> distrib(1UL, initArgs.size());
        const auto n = distrib(gen);
        SmallVector<Value> caseArgs(initArgs);
        for (size_t j = 1; j < n; ++j) {
          std::tie(caseArgs[0], caseArgs[j]) =
              builder.cx(caseArgs[0], caseArgs[j]);
        }
        return caseArgs;
      };
    }

    const SmallVector<function_ref<SmallVector<Value>(ValueRange)>> caseBodies(
        bodies.begin(), bodies.end());
    const auto defaultCase = [](auto initArgs) {
      return llvm::to_vector(initArgs);
    };

    return llvm::to_vector(
        builder.qcoIndexSwitch(index, args, cases, caseBodies, defaultCase));
  });

  qubits = builder.barrier(qubits);

  for (int64_t i = 0; i < size; ++i) {
    tensor = builder.qtensorInsert(qubits[i], tensor, i);
  }

  builder.qtensorDealloc(tensor);

  auto moduleOp = builder.finalize();
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapPaddedCXCZGrid) {
  const auto& target = GetParam();
  const auto size = (target.numSites() + 1) / 2;

  SmallVector<Value> qubits(size);
  SmallVector<Value> bits(size);

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  for (size_t i = 0; i < size; ++i) {
    qubits[i] = builder.allocQubit();
  }
  cxcz(builder, qubits);
  for (size_t i = 0; i < qubits.size(); ++i) {
    std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
    builder.sink(qubits[i]);
  }

  auto moduleOp = builder.finalize(bits);
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_F(MappingPassFixture, EmbedInteractionHubWithIdleQubitAndSpareSite) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      6, Connectivity::fromCouplings({{2, 0}, {2, 1}, {2, 3}, {2, 4}, {2, 5}}),
      NativeOperations::unrestricted()));
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  SmallVector<Value> qubits;
  for (size_t i = 0; i < 5; ++i) {
    qubits.push_back(builder.h(builder.allocQubit()));
  }
  for (size_t partner = 1; partner < 4; ++partner) {
    std::tie(qubits[0], qubits[partner]) =
        builder.cx(qubits[0], qubits[partner]);
  }
  for (Value qubit : qubits) {
    builder.sink(qubit);
  }
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(succeeded(
      runMapping(*moduleOp, target, MappingPassOptions{.ntrials = 1})));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
  size_t swaps = 0;
  moduleOp->walk([&](SWAPOp) { ++swaps; });
  // This interaction star embeds in the target without routing overhead.
  EXPECT_EQ(swaps, 0);
}

TEST_F(MappingPassFixture, KeepExecutableIdentityAcrossTrialOptions) {
  std::vector sites{
      llvm::cantFail(CompilerTarget::Site::create(7)),
      llvm::cantFail(CompilerTarget::Site::create(19)),
      llvm::cantFail(CompilerTarget::Site::create(42)),
      llvm::cantFail(CompilerTarget::Site::create(81)),
  };
  const auto target = llvm::cantFail(CompilerTarget::create(
      std::move(sites),
      Connectivity::fromCouplings({{7, 19}, {19, 42}, {42, 81}}),
      NativeOperations::unrestricted()));
  for (const size_t numQubits : {size_t{0}, size_t{1}, size_t{3}}) {
    SCOPED_TRACE(numQubits);
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    SmallVector<Value> qubits;
    SmallVector<Value> bits(numQubits);
    for (size_t i = 0; i < numQubits; ++i) {
      qubits.push_back(builder.h(builder.allocQubit()));
    }
    if (numQubits == 3) {
      std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);
      std::tie(qubits[1], qubits[2]) = builder.cz(qubits[1], qubits[2]);
      qubits = builder.barrier(qubits);
    }
    for (size_t i = 0; i < numQubits; ++i) {
      std::tie(qubits[i], bits[i]) = builder.measure(qubits[i]);
      builder.sink(qubits[i]);
    }
    auto input = builder.finalize(bits);
    std::string expected;
    for (bool multithreading : {false, true}) {
      context->enableMultithreading(multithreading);
      for (const size_t trials : {size_t{1}, size_t{4}}) {
        OwningOpRef<ModuleOp> moduleOp = input->clone();
        ASSERT_TRUE(succeeded(runMapping(*moduleOp, target,
                                         MappingPassOptions{.niterations = 2,
                                                            .ntrials = trials,
                                                            .seed = 7})));
        ASSERT_TRUE(succeeded(verify(*moduleOp)));
        EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
        EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
        size_t swaps = 0;
        SmallVector<uint64_t> staticSites;
        moduleOp->walk([&](SWAPOp) { ++swaps; });
        moduleOp->walk(
            [&](StaticOp op) { staticSites.push_back(op.getIndex()); });
        EXPECT_EQ(swaps, 0);
        const SmallVector<uint64_t> identitySites{7, 19, 42};
        EXPECT_EQ(ArrayRef(staticSites),
                  ArrayRef(identitySites).take_front(numQubits));
        const auto output = printModule(*moduleOp);
        if (expected.empty()) {
          expected = output;
        } else {
          EXPECT_EQ(output, expected);
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, EmbedShuffledInteractionPathWithoutSwaps) {
  constexpr size_t numQubits = 64;
  std::vector<CompilerTarget::Coupling> line;
  for (size_t i = 1; i < numQubits; ++i) {
    line.emplace_back(i - 1, i);
  }
  const auto lineTarget = llvm::cantFail(
      CompilerTarget::create(numQubits, Connectivity::fromCouplings(line),
                             NativeOperations::unrestricted()));
  auto order = llvm::to_vector(llvm::seq<size_t>(0, numQubits));
  std::mt19937_64 rng(42);
  std::shuffle(order.begin(), order.end(), rng);
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  SmallVector<Value> qubits;
  for (size_t i = 0; i < numQubits; ++i) {
    qubits.push_back(builder.h(builder.allocQubit()));
  }
  for (size_t i = 1; i < numQubits; ++i) {
    const auto a = order[i - 1];
    const auto b = order[i];
    std::tie(qubits[a], qubits[b]) = builder.cx(qubits[a], qubits[b]);
  }
  for (Value qubit : qubits) {
    builder.sink(qubit);
  }
  auto input = builder.finalize();
  for (const auto& topology : {lineTarget, getSquareGridTarget(8)}) {
    for (const auto& target : {topology, withNativeBasis(topology, "cz")}) {
      std::string expected;
      for (const size_t trials : {size_t{1}, size_t{4}}) {
        SCOPED_TRACE(trials);
        OwningOpRef<ModuleOp> moduleOp = input->clone();
        ASSERT_TRUE(succeeded(
            runMapping(*moduleOp, target,
                       MappingPassOptions{.ntrials = trials, .seed = 42})));
        ASSERT_TRUE(succeeded(verify(*moduleOp)));
        EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
        EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
        size_t swaps = 0;
        moduleOp->walk([&](SWAPOp) { ++swaps; });
        // A complete path placement must survive all trial options.
        EXPECT_EQ(swaps, 0);
        const auto output = printModule(*moduleOp);
        if (expected.empty()) {
          expected = output;
        } else {
          EXPECT_EQ(output, expected);
        }
      }
    }
  }
}

// For six-wire CX circuits, check zero, each single-wire contribution,
// and an asymmetric mixed input that exposes output permutations.
static constexpr std::array<size_t, 8> K_ROUTING_BASIS_STATES{
    0U, 1U, 2U, 4U, 8U, 16U, 32U, 0b010101U,
};

TEST_F(MappingPassFixture, PreserveInteractionPathBasisStates) {
  const auto lineTarget = llvm::cantFail(CompilerTarget::create(
      6, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
      NativeOperations::unrestricted()));
  const auto cycleTarget = llvm::cantFail(CompilerTarget::create(
      8,
      Connectivity::fromCouplings(
          {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 0}}),
      NativeOperations::unrestricted()));
  const auto starTarget = llvm::cantFail(CompilerTarget::create(
      6, Connectivity::fromCouplings({{0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}}),
      NativeOperations::unrestricted()));
  const SmallVector<size_t> order{5, 0, 3, 1, 4, 2};
  for (bool disjoint : {false, true}) {
    SCOPED_TRACE(disjoint);
    for (bool xBasis : {false, true}) {
      SCOPED_TRACE(xBasis);
      for (const auto basis : K_ROUTING_BASIS_STATES) {
        SCOPED_TRACE(basis);
        auto input = QCOProgramBuilder::build(
            context.get(), [&](QCOProgramBuilder& builder) {
              auto bits = builder.allocClassicalBitRegister(6);
              SmallVector<Value> qubits;
              for (size_t i = 0; i < 6; ++i) {
                Value qubit = builder.allocQubit();
                if ((basis & (size_t{1} << i)) != 0) {
                  qubit = builder.x(qubit);
                }
                qubits.push_back(xBasis ? builder.h(qubit) : qubit);
              }
              for (size_t i = 1; i < order.size(); ++i) {
                // Split into three-qubit and two-qubit paths and an idle
                // qubit.
                if (disjoint && (i == 3 || i == 5)) {
                  continue;
                }
                const auto a = order[i - 1];
                const auto b = order[i];
                std::tie(qubits[a], qubits[b]) =
                    builder.cx(qubits[a], qubits[b]);
              }
              for (size_t i = 0; i < qubits.size(); ++i) {
                if (xBasis) {
                  qubits[i] = builder.h(qubits[i]);
                }
                std::tie(qubits[i], std::ignore) =
                    builder.measure(qubits[i], bits, static_cast<int64_t>(i));
                builder.sink(qubits[i]);
              }
              return bits;
            });
        const auto expected = qco::sample(getEntryPoint(*input), 1, 42);
        ASSERT_TRUE(succeeded(expected));
        for (const auto& target :
             {lineTarget, getSquareGridTarget(3), cycleTarget, starTarget}) {
          SCOPED_TRACE(target.numSites());
          OwningOpRef<ModuleOp> moduleOp = input->clone();
          ASSERT_TRUE(succeeded(
              runMapping(*moduleOp, target,
                         MappingPassOptions{.ntrials = 1, .seed = 42})));
          ASSERT_TRUE(succeeded(verify(*moduleOp)));
          EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
          EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
          const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
          ASSERT_TRUE(succeeded(actual));
          EXPECT_EQ(*actual, *expected);
          if (target.maxDegree() != 5) {
            size_t swaps = 0;
            moduleOp->walk([&](SWAPOp) { ++swaps; });
            EXPECT_EQ(swaps, 0);
          }
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, EmbedShuffledGridPreservingBasisStates) {
  const std::array<CompilerTarget::SiteId, 8> siteIds{
      7, 19, 42, 81, 93, 104, 128, 157,
  };
  std::vector<CompilerTarget::Coupling> couplings;
  for (size_t column = 0; column < 4; ++column) {
    couplings.emplace_back(siteIds[column], siteIds[column + 4]);
    if (column + 1 < 4) {
      couplings.emplace_back(siteIds[column], siteIds[column + 1]);
      couplings.emplace_back(siteIds[column + 4], siteIds[column + 5]);
    }
  }
  const auto target = getExplicitTarget(siteIds, couplings);
  // A shuffled 2x3 grid, one idle logical qubit, and one spare hardware site.
  const SmallVector<std::pair<size_t, size_t>> interactions{
      {5, 0}, {0, 3}, {1, 4}, {4, 2}, {5, 1}, {0, 4}, {3, 2},
  };
  for (bool xBasis : {false, true}) {
    for (size_t basis = 0; basis < 128; ++basis) {
      SCOPED_TRACE(testing::Message()
                   << "basis=" << basis << ", xBasis=" << xBasis);
      auto input = QCOProgramBuilder::build(
          context.get(), [&](QCOProgramBuilder& builder) {
            auto bits = builder.allocClassicalBitRegister(7);
            SmallVector<Value> qubits;
            for (size_t i = 0; i < 7; ++i) {
              Value qubit = builder.allocQubit();
              if ((basis & (size_t{1} << i)) != 0) {
                qubit = builder.x(qubit);
              }
              qubits.push_back(xBasis ? builder.h(qubit) : qubit);
            }
            for (const auto& [a, b] : interactions) {
              std::tie(qubits[a], qubits[b]) = builder.cx(qubits[a], qubits[b]);
            }
            for (size_t i = 0; i < qubits.size(); ++i) {
              if (xBasis) {
                qubits[i] = builder.h(qubits[i]);
              }
              std::tie(qubits[i], std::ignore) =
                  builder.measure(qubits[i], bits, static_cast<int64_t>(i));
              builder.sink(qubits[i]);
            }
            return bits;
          });
      ASSERT_TRUE(succeeded(verify(*input)));
      ASSERT_TRUE(succeeded(verifyLinearity(*input)));
      const auto expected = qco::sample(getEntryPoint(*input), 1, 42);
      ASSERT_TRUE(succeeded(expected));
      OwningOpRef<ModuleOp> moduleOp = input->clone();
      ASSERT_TRUE(succeeded(runMapping(
          *moduleOp, target,
          MappingPassOptions{.niterations = 0, .ntrials = 1, .seed = 42})));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
      EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
      size_t swaps = 0;
      moduleOp->walk([&](SWAPOp) { ++swaps; });
      EXPECT_EQ(swaps, 0);
      const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
      ASSERT_TRUE(succeeded(actual));
      EXPECT_EQ(*actual, *expected);
    }
  }
}

/// Build a non-embeddable CX graph with deterministic X- or Z-basis output.
static OwningOpRef<ModuleOp> makeRoutingBasisProgram(MLIRContext* context,
                                                     bool structured,
                                                     bool xBasis,
                                                     size_t basis) {
  const SmallVector<std::pair<size_t, size_t>> interactions{
      {5, 0}, {0, 3}, {3, 1}, {1, 4}, {4, 2}, {2, 5}, {2, 0},
  };
  return QCOProgramBuilder::build(context, [&](QCOProgramBuilder& builder) {
    auto bits = builder.allocClassicalBitRegister(6);
    SmallVector<Value> qubits;
    for (size_t i = 0; i < 6; ++i) {
      Value qubit = builder.allocQubit();
      if ((basis & (size_t{1} << i)) != 0) {
        qubit = builder.x(qubit);
      }
      qubits.push_back(xBasis ? builder.h(qubit) : qubit);
    }
    const auto body = [&](ValueRange args) {
      SmallVector<Value> result(args);
      for (const auto& [a, b] : interactions) {
        std::tie(result[a], result[b]) = builder.cx(result[a], result[b]);
      }
      return result;
    };
    qubits = structured
                 ? llvm::to_vector(builder.scfFor(
                       0, 3, 1, qubits,
                       [&](Value, ValueRange args) { return body(args); }))
                 : body(qubits);
    for (size_t i = 0; i < qubits.size(); ++i) {
      if (xBasis) {
        qubits[i] = builder.h(qubits[i]);
      }
      std::tie(qubits[i], std::ignore) =
          builder.measure(qubits[i], bits, static_cast<int64_t>(i));
      builder.sink(qubits[i]);
    }
    return bits;
  });
}

TEST_F(MappingPassFixture, PreserveBasisStatesWithTinySearchMemory) {
  context->disableMultithreading();
  const auto lineTarget = llvm::cantFail(CompilerTarget::create(
      6, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
      NativeOperations::unrestricted()));
  for (bool structured : {false, true}) {
    SCOPED_TRACE(structured);
    for (bool xBasis : {false, true}) {
      SCOPED_TRACE(xBasis);
      for (const auto basis : K_ROUTING_BASIS_STATES) {
        SCOPED_TRACE(basis);
        auto input =
            makeRoutingBasisProgram(context.get(), structured, xBasis, basis);
        ASSERT_TRUE(succeeded(verify(*input)));
        ASSERT_TRUE(succeeded(verifyLinearity(*input)));
        const auto expected = qco::sample(getEntryPoint(*input), 1, 42);
        ASSERT_TRUE(succeeded(expected));
        for (const auto& target : {lineTarget, getSquareGridTarget(3)}) {
          SCOPED_TRACE(target.numSites());
          for (const size_t bytes : {size_t{0}, size_t{1024}}) {
            SCOPED_TRACE(bytes);
            OwningOpRef<ModuleOp> moduleOp = input->clone();
            ASSERT_TRUE(succeeded(runMapping(
                *moduleOp, target,
                MappingPassOptions{.ntrials = 1, .searchMemoryLimit = bytes})));
            ASSERT_TRUE(succeeded(verify(*moduleOp)));
            EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
            EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
            const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
            ASSERT_TRUE(succeeded(actual));
            EXPECT_EQ(*actual, *expected);
            size_t swaps = 0;
            moduleOp->walk([&](SWAPOp) { ++swaps; });
            // The logical triangle cannot embed in either bipartite target.
            EXPECT_GT(swaps, 0);
          }
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, ScoreGreedyLayoutWithoutRefinement) {
  const auto target = getSquareGridTarget(2);
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  SmallVector<Value> qubits;
  for (size_t i = 0; i < 4; ++i) {
    qubits.push_back(builder.h(builder.allocQubit()));
  }
  const SmallVector<std::pair<size_t, size_t>> interactions{
      {3, 0}, {0, 3}, {1, 3}, {3, 2}, {0, 3},
      {1, 2}, {3, 1}, {2, 1}, {3, 0}, {3, 2},
  };
  for (const auto& [a, b] : interactions) {
    std::tie(qubits[a], qubits[b]) = builder.cx(qubits[a], qubits[b]);
  }
  for (Value qubit : qubits) {
    builder.sink(qubit);
  }
  auto input = builder.finalize();
  std::string expected;
  for (bool multithreading : {false, true}) {
    context->enableMultithreading(multithreading);
    OwningOpRef<ModuleOp> moduleOp = input->clone();
    ASSERT_TRUE(succeeded(runMapping(
        *moduleOp, target,
        MappingPassOptions{.niterations = 0, .ntrials = 1, .seed = 42})));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
    size_t swaps = 0;
    moduleOp->walk([&](SWAPOp) { ++swaps; });
    // Zero refinement scores the greedy start directly; identity and refined
    // greedy starts need four SWAPs for this input.
    EXPECT_LE(swaps, 3);
    if (!multithreading) {
      expected = printModule(*moduleOp);
    } else {
      EXPECT_EQ(printModule(*moduleOp), expected);
    }
  }
}

TEST_F(MappingPassFixture, RefineLadderPlacementOnLargerGrid) {
  const auto target = withNativeBasis(getSquareGridTarget(5), "cx");
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  SmallVector<Value> qubits(14);
  for (auto& qubit : qubits) {
    qubit = builder.allocQubit();
  }
  for (size_t i = 0; i + 2 < qubits.size(); ++i) {
    std::tie(qubits[i], qubits[i + 2]) = builder.cx(qubits[i], qubits[i + 2]);
  }
  for (size_t i = 0; i < qubits.size(); i += 2) {
    std::tie(qubits[i], qubits[i + 1]) = builder.cx(qubits[i], qubits[i + 1]);
  }
  for (Value qubit : qubits) {
    builder.sink(qubit);
  }
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(succeeded(runMapping(
      *moduleOp, target,
      MappingPassOptions{.niterations = 0, .ntrials = 3, .seed = 42})));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
  size_t swaps = 0;
  moduleOp->walk([&](SWAPOp) { ++swaps; });
  EXPECT_LE(swaps, 6U);
}

TEST_F(MappingPassFixture, PlaceCountedLoopInteractionsWithoutRouting) {
  const auto target = getSquareGridTarget(2);
  for (const bool nested : {false, true}) {
    SCOPED_TRACE(nested);
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto bits = builder.allocClassicalBitRegister(3);
    SmallVector<Value> qubits;
    for (size_t i = 0; i < 3; ++i) {
      qubits.push_back(builder.allocQubit());
    }
    qubits[0] = builder.x(qubits[0]);
    const auto body = [&builder](Value, ValueRange args) {
      SmallVector<Value> wires(args);
      std::tie(wires[0], wires[1]) = builder.cx(wires[0], wires[1]);
      std::tie(wires[1], wires[2]) = builder.cx(wires[1], wires[2]);
      return wires;
    };
    qubits = llvm::to_vector(
        builder.scfFor(0, 101, 1, qubits, [&](Value iv, ValueRange args) {
          return nested ? llvm::to_vector(builder.scfFor(0, 3, 1, args, body))
                        : body(iv, args);
        }));
    for (size_t i = 0; i < qubits.size(); ++i) {
      std::tie(qubits[i], std::ignore) =
          builder.measure(qubits[i], bits, static_cast<int64_t>(i));
      builder.sink(qubits[i]);
    }
    auto input = builder.finalize({bits});
    const auto expected = qco::sample(getEntryPoint(*input), 128, 42);
    ASSERT_TRUE(succeeded(expected));
    std::string legacy;
    for (const bool separated : {false, true}) {
      SCOPED_TRACE(separated);
      OwningOpRef<ModuleOp> moduleOp = input->clone();
      attachTestEnvironment(*moduleOp, target);
      if (separated) {
        PlacementPassOptions options;
        options.niterations = 0;
        options.ntrials = 1;
        options.seed = 42;
        ASSERT_TRUE(succeeded(runPlacement(*moduleOp, options)));
        ASSERT_TRUE(succeeded(verify(*moduleOp)));
        EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
        moduleOp =
            parseSourceString<ModuleOp>(printModule(*moduleOp), context.get());
        ASSERT_TRUE(moduleOp);
      }
      ASSERT_TRUE(succeeded(runMapping(
          *moduleOp,
          MappingPassOptions{.niterations = 0, .ntrials = 1, .seed = 42})));
      EXPECT_TRUE(succeeded(verify(*moduleOp)));
      EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
      EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
      size_t swaps = 0;
      size_t loops = 0;
      moduleOp->walk([&](SWAPOp) { ++swaps; });
      moduleOp->walk([&](scf::ForOp) { ++loops; });
      EXPECT_EQ(swaps, 0U);
      EXPECT_EQ(loops, nested ? 2U : 1U);
      const auto actual = qco::sample(getEntryPoint(*moduleOp), 128, 42);
      ASSERT_TRUE(succeeded(actual));
      EXPECT_EQ(*actual, *expected);
      if (separated) {
        EXPECT_EQ(printModule(*moduleOp), legacy);
      } else {
        legacy = printModule(*moduleOp);
      }
    }
  }
}

TEST_F(MappingPassFixture, KeepFallbackForUnsupportedLoopInteractions) {
  const auto target = getSquareGridTarget(2);
  for (const StringRef mode :
       {"permuted", "unknown", "branch", "zero", "overflow"}) {
    SCOPED_TRACE(mode.str());
    std::string source = R"mlir(module {
      func.func @main(%count: index, %condition: i1) attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c100 = arith.constant 100 : index
        %huge = arith.constant 9223372036854775807 : index
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.alloc : !qco.qubit
        %q2 = qco.alloc : !qco.qubit
        %out:3 = scf.for %i = %c0 to UPPER step %c1
            iter_args(%a = %q0, %b = %q1, %c = %q2)
            -> (!qco.qubit, !qco.qubit, !qco.qubit) {
          %inner:3 = scf.for %j = %c0 to UPPER step %c1
              iter_args(%x = %a, %y = %b, %z = %c)
              -> (!qco.qubit, !qco.qubit, !qco.qubit) {
            %u, %v = qco.ctrl(%x) targets (%target = %y) {
              %next = qco.x %target : !qco.qubit
              qco.yield %next : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            %w, %t = qco.ctrl(%v) targets (%target = %z) {
              %next = qco.x %target : !qco.qubit
              qco.yield %next : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            BRANCH
            scf.yield YIELD : !qco.qubit, !qco.qubit, !qco.qubit
          }
          scf.yield %inner#0, %inner#1, %inner#2
              : !qco.qubit, !qco.qubit, !qco.qubit
        }
        qco.sink %out#0 : !qco.qubit
        qco.sink %out#1 : !qco.qubit
        qco.sink %out#2 : !qco.qubit
        return
      }
    })mlir";
    const StringRef bound = mode == "unknown"    ? "%count"
                            : mode == "zero"     ? "%c0"
                            : mode == "overflow" ? "%huge"
                                                 : "%c100";
    for (auto position = source.find("UPPER"); position != std::string::npos;
         position = source.find("UPPER")) {
      source.replace(position, 5, bound.str());
    }
    source.replace(source.find("BRANCH"), 6,
                   mode == "branch" ? R"mlir(
              %branch = qco.if %condition args(%q = %u) -> (!qco.qubit) {
                %h = qco.h %q : !qco.qubit
                qco.yield %h : !qco.qubit
              } else args(%q = %u) {
                qco.yield %q : !qco.qubit
              }
            )mlir"
                                    : "");
    source.replace(source.find("YIELD"), 5,
                   mode == "permuted" ? "%t, %w, %u"
                   : mode == "branch" ? "%branch, %w, %t"
                                      : "%u, %w, %t");
    auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(moduleOp);
    attachTestEnvironment(*moduleOp, target);
    if (mode == "permuted") {
      const auto before = printModule(*moduleOp);
      ScopedDiagnosticHandler handler(context.get(),
                                      [](Diagnostic&) { return success(); });
      EXPECT_TRUE(failed(verifyLinearity(*moduleOp)));
      EXPECT_TRUE(failed(runMapping(
          *moduleOp,
          MappingPassOptions{.niterations = 0, .ntrials = 1, .seed = 42})));
      EXPECT_EQ(printModule(*moduleOp), before);
      continue;
    }
    ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    ASSERT_TRUE(succeeded(runMapping(
        *moduleOp,
        MappingPassOptions{.niterations = 0, .ntrials = 1, .seed = 42})));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    size_t swaps = 0;
    moduleOp->walk([&](SWAPOp) { ++swaps; });
    if (mode == "overflow") {
      EXPECT_EQ(swaps, 0U);
    } else {
      // The fallback's identity start cannot embed the 0-1-2 path.
      EXPECT_GT(swaps, 0U);
    }
  }
}

TEST_F(MappingPassFixture, ProduceStableOutputForFixedSeed) {
  constexpr size_t repetitions = 4;
  const auto target = getSquareGridTarget(10);
  SmallVector<OwningOpRef<ModuleOp>> modules;
  size_t expectedSwaps = 0;
  std::string expectedModule;

  for (size_t repetition = 0; repetition < repetitions; ++repetition) {
    QCOProgramBuilder builder(context.get());
    builder.initialize();

    SmallVector<Value> qubits((target.numSites() + 1) / 2);
    for (Value& qubit : qubits) {
      qubit = builder.allocQubit();
    }
    cxcz(builder, qubits);
    for (Value qubit : qubits) {
      builder.sink(qubit);
    }

    auto moduleOp = builder.finalize();
    ASSERT_TRUE(runMapping(moduleOp.get(), target,
                           MappingPassOptions{.ntrials = 4, .seed = 42})
                    .succeeded());

    size_t swaps = 0;
    moduleOp->walk([&](SWAPOp) { ++swaps; });
    const auto printed = printModule(moduleOp.get());
    if (repetition == 0) {
      expectedSwaps = swaps;
      expectedModule = printed;
    } else {
      EXPECT_EQ(swaps, expectedSwaps);
      EXPECT_EQ(printed, expectedModule);
    }
    modules.emplace_back(std::move(moduleOp));
  }
}

TEST_P(MappingPassTest, MapCircuitWithQubitPairBlock) {
  const auto& target = GetParam();

  QCOProgramBuilder builder(context.get());
  builder.initialize();

  SmallVector<Value> qubits(5);
  for (size_t i = 0; i < 5; ++i) {
    qubits[i] = builder.allocQubit();
  }

  std::tie(qubits[1], qubits[2]) = builder.cx(qubits[1], qubits[2]);
  std::tie(qubits[3], qubits[4]) = builder.cx(qubits[3], qubits[4]);
  std::tie(qubits[1], qubits[2]) = builder.cx(qubits[1], qubits[2]);
  std::tie(qubits[0], qubits[4]) = builder.cx(qubits[0], qubits[4]);
  std::tie(qubits[1], qubits[2]) = builder.cx(qubits[1], qubits[2]);
  std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);

  for (size_t i = 0; i < 5; ++i) {
    builder.sink(qubits[i]);
  }

  auto moduleOp = builder.finalize();
  ASSERT_TRUE(runMapping(moduleOp.get(), target,
                         MappingPassOptions{.nlookahead = 15, .ntrials = 1})
                  .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapClassicalResultCapturedByNestedRegion) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main() -> i1 attributes {mqt.entry_point} {
        %b0 = arith.constant 0 : i1
        %b1 = arith.constant 1 : i1

        %q0_0 = qco.alloc : !qco.qubit
        %q1_0 = qco.alloc : !qco.qubit
        %q2_0 = qco.alloc : !qco.qubit

        %q2_1, %classical = qco.measure %q2_0 : !qco.qubit

        %cond = arith.cmpi "eq", %classical, %b1 : i1
        %result, %q0_1, %q1_1 = qco.if %cond
            args(%arg0 = %q0_0, %arg1 = %q1_0)
            -> (i1, !qco.qubit, !qco.qubit) {
          %local_classical = arith.addi %classical, %b0 : i1
          %then0, %then1 = qco.swap %arg0, %arg1 : !qco.qubit, !qco.qubit
          qco.yield %local_classical, %then0, %then1 : i1, !qco.qubit, !qco.qubit
        } else args(%arg0 = %q0_0, %arg1 = %q1_0) {
          %else0, %else1 = qco.swap %arg0, %arg1 : !qco.qubit, !qco.qubit
          qco.yield %b0, %else0, %else1 : i1, !qco.qubit, !qco.qubit
        }

        qco.sink %q0_1 : !qco.qubit
        qco.sink %q1_1 : !qco.qubit
        qco.sink %q2_1 : !qco.qubit

        return %result : i1
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

TEST_P(MappingPassTest, MapOpsWithClassicalDependencyChain) {
  const auto& target = GetParam();
  constexpr StringLiteral source = R"mlir(
    module {
      func.func @main() -> i1 attributes {mqt.entry_point} {
        %qx = qco.alloc : !qco.qubit
        %q0_0 = qco.alloc : !qco.qubit
        %q1_0 = qco.alloc : !qco.qubit

        %q1_1, %classical = qco.measure %q1_0 : !qco.qubit

        %b0 = arith.constant 0 : i1
        %cond = arith.cmpi "eq", %classical, %b0 : i1
        %q0_1 = qco.if %cond
            args(%arg0 = %q0_0) -> (!qco.qubit) {
          qco.yield %arg0 : !qco.qubit
        } else args(%arg0 = %q0_0) {
          qco.yield %arg0 : !qco.qubit
        }

        qco.sink %qx : !qco.qubit
        qco.sink %q0_1 : !qco.qubit
        qco.sink %q1_1 : !qco.qubit

        return %cond : i1
      }
    }
  )mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(
      runMapping(moduleOp.get(), target, MappingPassOptions{.ntrials = 1})
          .succeeded());
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(moduleOp.get()), target));
}

INSTANTIATE_TEST_SUITE_P(ThreeByThreeSquareGrid, MappingPassTest,
                         testing::Values(getSquareGridTarget(3)));
INSTANTIATE_TEST_SUITE_P(FourByFourSquareGrid, MappingPassTest,
                         testing::Values(getSquareGridTarget(4)));
INSTANTIATE_TEST_SUITE_P(TenByTenSquareGrid, MappingPassTest,
                         testing::Values(getSquareGridTarget(10)));

TEST_F(MappingPassFixture, RejectTensorWhileBeforeMutation) {
  const auto target = getSquareGridTarget(2);
  for (const bool placement : {false, true}) {
    SCOPED_TRACE(placement);
    auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
      module {
        func.func @main() attributes {mqt.entry_point} {
          %size = arith.constant 1 : index
          %stop = arith.constant false
          %tensor = qtensor.alloc(%size) : tensor<1x!qco.qubit>
          %result = scf.while (%arg = %tensor) : (tensor<1x!qco.qubit>) -> tensor<1x!qco.qubit> {
            scf.condition(%stop) %arg : tensor<1x!qco.qubit>
          } do {
          ^bb0(%arg: tensor<1x!qco.qubit>):
            scf.yield %arg : tensor<1x!qco.qubit>
          }
          qtensor.dealloc %result : tensor<1x!qco.qubit>
          return
        }
      })mlir",
                                                context.get());
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    attachTestEnvironment(*moduleOp, target);

    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });

    const auto before = printModule(*moduleOp);
    EXPECT_TRUE(failed(placement
                           ? runPlacement(*moduleOp)
                           : runMapping(*moduleOp, MappingPassOptions{})));
    EXPECT_NE(diagnostics.find("flat qtensor"), std::string::npos)
        << diagnostics;
    EXPECT_EQ(printModule(*moduleOp), before);
  }
}

TEST_F(MappingPassFixture, RejectQuantumCallsBeforeMutation) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @helper(!qco.qubit) -> !qco.qubit
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        %r = func.call @helper(%q) : (!qco.qubit) -> !qco.qubit
        qco.sink %r : !qco.qubit
        return
      }
    })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  const auto target = getSquareGridTarget(2);
  attachTestEnvironment(*moduleOp, target);

  std::string diagnostics;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });

  const auto before = printModule(*moduleOp);
  EXPECT_TRUE(failed(runMapping(*moduleOp, MappingPassOptions{})));
  EXPECT_NE(diagnostics.find("inline calls that carry qubits before mapping"),
            std::string::npos)
      << diagnostics;
  EXPECT_EQ(printModule(*moduleOp), before);
}

TEST_F(MappingPassFixture, RejectEntryControlFlowBeforeMutation) {
  const auto target = getSquareGridTarget(2);
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        cf.br ^exit(%q : !qco.qubit)
      ^exit(%r : !qco.qubit):
        qco.sink %r : !qco.qubit
        return
      }
    })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  attachTestEnvironment(moduleOp.get(), target);

  std::string diagnostics;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });

  const auto before = printModule(*moduleOp);
  EXPECT_TRUE(failed(runMapping(*moduleOp, MappingPassOptions{})));
  EXPECT_NE(diagnostics.find("mapping requires a single-block entry function"),
            std::string::npos)
      << diagnostics;
  EXPECT_EQ(printModule(*moduleOp), before);
}

TEST_F(MappingPassFixture, RejectInvalidOptionsBeforeMutation) {
  const auto target = getSquareGridTarget(2);
  for (const auto& options : {
           MappingPassOptions{.ntrials = 0},
           MappingPassOptions{.alpha = 0},
           MappingPassOptions{.alpha = -1},
           MappingPassOptions{.alpha = std::numeric_limits<float>::infinity()},
           MappingPassOptions{.alpha = std::numeric_limits<float>::quiet_NaN()},
       }) {
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    builder.sink(builder.allocQubit());
    auto moduleOp = builder.finalize();
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    attachTestEnvironment(*moduleOp, target);

    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });

    const auto before = printModule(*moduleOp);
    EXPECT_TRUE(failed(runMapping(*moduleOp, options)));
    EXPECT_NE(diagnostics.find("mapping requires finite alpha > 0"),
              std::string::npos)
        << diagnostics;
    EXPECT_EQ(printModule(*moduleOp), before);
  }
}

TEST_F(MappingPassFixture, LookaheadAllocationFollowsCircuitSize) {
  const auto target = getSquareGridTarget(2);
  for (const auto lookahead : {
           size_t{0},
           size_t{20},
           size_t{4294967295ULL},
           std::numeric_limits<size_t>::max(),
       }) {
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto [control, targetQubit] =
        builder.cx(builder.allocQubit(), builder.allocQubit());
    builder.sink(control);
    builder.sink(targetQubit);
    auto moduleOp = builder.finalize();

    ASSERT_TRUE(succeeded(
        runMapping(*moduleOp, target,
                   MappingPassOptions{.nlookahead = lookahead, .ntrials = 1})));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
  }
}

TEST_F(MappingPassFixture, DefaultSearchBudgetIsIndependentOfThreading) {
  const size_t expectedTrials =
      std::max(8U, llvm::hardware_concurrency().compute_thread_count());
  EXPECT_EQ(MappingPassOptions{}.ntrials, expectedTrials);
  EXPECT_EQ(MappingPassOptions{}.niterations, 2U);

  const auto target = getSquareGridTarget(3);
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  SmallVector<Value> qubits;
  for (size_t i = 0; i < 5; ++i) {
    qubits.push_back(builder.allocQubit());
  }
  cxcz(builder, qubits);
  for (Value qubit : qubits) {
    builder.sink(qubit);
  }
  auto input = builder.finalize();
  attachTestEnvironment(*input, target);

  // The omitted textual option and the C++ default must use the same trials,
  // even when the context executes them sequentially.
  for (bool multithreading : {false, true}) {
    context->enableMultithreading(multithreading);
    OwningOpRef<ModuleOp> automatic = input->clone();
    ASSERT_TRUE(succeeded(runPassPipeline(*automatic, "place-and-route")));
    ASSERT_TRUE(succeeded(verify(*automatic)));
    for (const auto& options : {
             MappingPassOptions{},
             MappingPassOptions{.niterations = 2, .ntrials = expectedTrials},
         }) {
      OwningOpRef<ModuleOp> explicitOptions = input->clone();
      PassManager pm(context.get());
      pm.addPass(createMappingPass(options));
      ASSERT_TRUE(succeeded(pm.run(*explicitOptions)));
      EXPECT_EQ(printModule(*automatic), printModule(*explicitOptions));
    }
  }
}

TEST_F(MappingPassFixture, RejectTensorControlFlowBeforeMutation) {
  for (const bool placement : {false, true}) {
    SCOPED_TRACE(placement);
    auto module = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @main(%condition: i1) attributes {mqt.entry_point} {
    %size = arith.constant 1 : index
    %reg = qtensor.alloc(%size) : tensor<1x!qco.qubit>
    %out = qco.if %condition args(%arg = %reg) -> (tensor<1x!qco.qubit>) {
      qco.yield %arg : tensor<1x!qco.qubit>
    } else args(%arg = %reg) {
      qco.yield %arg : tensor<1x!qco.qubit>
    }
    qtensor.dealloc %out : tensor<1x!qco.qubit>
    return
  }
}
    )mlir",
                                              context.get());
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));
    ASSERT_TRUE(succeeded(verifyLinearity(*module)));
    const auto target = getSquareGridTarget(2);
    attachTestEnvironment(*module, target);
    const auto before = printModule(*module);
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnosed |= diagnostic.str().find("flat qtensor") != std::string::npos;
      return success();
    });
    PassManager pm(context.get());
    pm.addPass(placement ? createPlacementPass()
                         : createMappingPass(MappingPassOptions{.ntrials = 1}));
    EXPECT_TRUE(failed(pm.run(*module)));
    EXPECT_TRUE(diagnosed);
    EXPECT_EQ(printModule(*module), before);
  }
}

TEST_F(MappingPassFixture, RejectOpaqueClassicalEffectsBeforeMutation) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @first(i64)
      func.func private @second()
      func.func @main(%x: i64) attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        %computed = arith.addi %x, %x : i64
        func.call @first(%computed) : (i64) -> ()
        func.call @second() : () -> ()
        qco.sink %q : !qco.qubit
        return
      }
    })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
  attachTestEnvironment(*moduleOp, getSquareGridTarget(2));
  const auto before = printModule(*moduleOp);
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnosed |=
        diagnostic.str().find("classical side effects only through CBit") !=
        std::string::npos;
    return success();
  });
  PassManager pm(context.get());
  pm.addPass(createMappingPass(MappingPassOptions{.ntrials = 1}));
  EXPECT_TRUE(failed(pm.run(*moduleOp)));
  EXPECT_TRUE(diagnosed);
  EXPECT_EQ(printModule(*moduleOp), before);
}

TEST_F(MappingPassFixture, ReusePassAcrossTargetsAndSeeds) {
  const auto topology = llvm::cantFail(CompilerTarget::create(
      4, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
      NativeOperations::unrestricted()));
  const MappingPassOptions options{.ntrials = 4, .seed = 2023};
  for (const bool parallel : {false, true}) {
    context->enableMultithreading(parallel);
    PassManager reused(context.get());
    reused.addPass(createMappingPass(options));
    for (const int64_t seed : {7, 99}) {
      for (const auto& target : {
               withNativeBasis(topology, "cz"),
               topology,
               withNativeBasis(topology, "cx"),
           }) {
        for (const bool greedy : {false, true}) {
          auto input = QCOProgramBuilder::build(
              context.get(), [&](QCOProgramBuilder& builder) {
                SmallVector<Value> qubits;
                for (size_t i = 0; i < 4; ++i) {
                  qubits.push_back(builder.allocQubit());
                }
                for (size_t i = 1; i < 4; ++i) {
                  const size_t control = greedy ? i - 1 : 0;
                  std::tie(qubits[control], qubits[i]) =
                      builder.cx(qubits[control], qubits[i]);
                }
                return SmallVector<Value>{};
              });
          (*input)->setAttr(COMPILATION_SEED_ATTR,
                            Builder(context.get()).getI64IntegerAttr(seed));
          attachTestEnvironment(*input, target);
          OwningOpRef<ModuleOp> freshInput = input->clone();
          PassManager fresh(context.get());
          fresh.addPass(createMappingPass(options));
          ASSERT_TRUE(succeeded(fresh.run(*freshInput)));
          ASSERT_TRUE(succeeded(reused.run(*input)));
          EXPECT_TRUE(succeeded(verify(*input)));
          EXPECT_TRUE(succeeded(verifyLinearity(*input)));
          EXPECT_TRUE(isExecutable(getEntryPoint(*input), target));
          EXPECT_EQ(printModule(*input), printModule(*freshInput));
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, RetainBestRefinementPlacement) {
  context->disableMultithreading();
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      7,
      Connectivity::fromCouplings(
          {{0, 1}, {1, 2}, {1, 3}, {2, 4}, {3, 4}, {3, 5}, {4, 6}, {5, 6}}),
      NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  // Reduced DNN circuit: the middle refinement placement has fewer native
  // gates than both the initial and final placements, despite greater depth.
  auto input =
      QCOProgramBuilder::build(context.get(), [](QCOProgramBuilder& builder) {
        auto unused = builder.allocClassicalBitRegister(7);
        auto bits = builder.allocClassicalBitRegister(7);
        SmallVector<Value> q;
        for (size_t i = 0; i < 7; ++i) {
          q.push_back(builder.allocQubit());
        }
        q[0] = builder.h(q[0]);
        const std::array angles{
            std::pair{5.2906137, 2.3094216},
            std::pair{2.370297, 1.9983717},
            std::pair{4.8278313, 3.9494396},
        };
        for (size_t i = 0; i < angles.size(); ++i) {
          q[i + 1] = builder.ry(angles[i].first, q[i + 1]);
          q[i + 1] = builder.rz(angles[i].second, q[i + 1]);
        }
        std::tie(q[1], q[2]) = builder.ryy(5.0565645, q[1], q[2]);
        std::tie(q[1], q[2]) = builder.rzz(1.1204827, q[1], q[2]);
        constexpr double halfPi = 1.5707963267948966;
        q[2] = builder.rx(halfPi, q[2]);
        q[3] = builder.rx(halfPi, q[3]);
        std::tie(q[2], q[3]) = builder.cx(q[2], q[3]);
        q[3] = builder.rz(5.7808481, q[3]);
        std::tie(q[2], q[3]) = builder.cx(q[2], q[3]);
        q[2] = builder.rx(-halfPi, q[2]);
        q[3] = builder.rx(-halfPi, q[3]);
        std::tie(q[2], q[3]) = builder.rzz(0.3152806, q[2], q[3]);
        std::tie(q[1], q[2]) = builder.cry(1.7470274, q[1], q[2]);
        std::tie(q[1], q[2]) = builder.crz(4.0018927, q[1], q[2]);
        std::tie(q[2], q[3]) = builder.cry(5.0273213, q[2], q[3]);
        std::tie(q[2], q[3]) = builder.crz(1.2747353, q[2], q[3]);
        const std::array tail{
            std::pair{0.60604959, 0.35387948},
            std::pair{-1.8210064, -0.94711221},
            std::pair{2.6244992, 1.2244612},
        };
        for (size_t i = 0; i < tail.size(); ++i) {
          q[i + 4] = builder.ry(tail[i].first, q[i + 4]);
          q[i + 4] = builder.rz(tail[i].second, q[i + 4]);
        }
        for (size_t i = 1; i <= 3; ++i) {
          const auto [control, targets] = builder.cswap(q[0], q[i], q[i + 3]);
          q[0] = control;
          std::tie(q[i], q[i + 3]) = targets;
        }
        q[0] = builder.h(q[0]);
        const auto afterBarrier = builder.barrier(q);
        q.assign(afterBarrier.begin(), afterBarrier.end());
        for (size_t i = 0; i < q.size(); ++i) {
          std::tie(q[i], std::ignore) =
              builder.measure(q[i], bits, static_cast<int64_t>(i));
          builder.sink(q[i]);
        }
        return SmallVector<Value>{unused, bits};
      });
  ASSERT_TRUE(succeeded(verify(*input)));
  ASSERT_TRUE(succeeded(verifyLinearity(*input)));
  PayloadFormat format;
  format.id = "openqasm";
  format.version = "3.1.0";
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::create(std::move(format))));
  std::array<size_t, 3> counts{};
  for (size_t rounds = 0; rounds < counts.size(); ++rounds) {
    SCOPED_TRACE(rounds);
    OwningOpRef<ModuleOp> module = input->clone();
    (*module)->setAttr(
        COMPILATION_SEED_ATTR,
        IntegerAttr::get(IntegerType::get(context.get(), 64), 42));
    PassManager pm(context.get());
    populateTargetCompilationPipeline(
        pm, environment, MappingOptions{.trials = 1, .iterations = rounds});
    ASSERT_TRUE(succeeded(pm.run(*module)));
    ASSERT_TRUE(succeeded(verify(*module)));
    ASSERT_TRUE(succeeded(verifyLinearity(*module)));
    module->walk(
        [&](UnitaryOpInterface gate) { counts[rounds] += gate.isTwoQubit(); });
  }
  EXPECT_LT(counts[1], counts[0]);
  EXPECT_LE(counts[2], counts[1]);
}

TEST_F(MappingPassFixture, PreferNativeGateCountThenDepth) {
  const auto topology = llvm::cantFail(CompilerTarget::create(
      4, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
      NativeOperations::unrestricted()));
  const auto target = withNativeBasis(topology, "cz");
  using Gate = std::tuple<size_t, size_t, bool>;
  // The first route uses more SWAPs and depth to reduce native gates from
  // 14 to 13. The second retains 11 native gates but reduces depth from 10
  // to 7. These bounds distinguish both parts of the ranking contract.
  const std::array cases{
      std::pair{SmallVector<Gate>{
                    {3, 0, false},
                    {3, 1, false},
                    {1, 0, true},
                    {1, 0, false},
                    {3, 2, false},
                    {1, 3, false},
                    {1, 3, false},
                    {2, 3, true},
                    {3, 2, true},
                    {2, 0, true},
                },
                std::pair<size_t, size_t>{13, 12}},
      std::pair{SmallVector<Gate>{
                    {0, 1, true},
                    {0, 2, true},
                    {3, 1, true},
                    {3, 2, false},
                    {0, 1, false},
                },
                std::pair<size_t, size_t>{11, 10}},
  };
  for (const auto& [gates, bound] : cases) {
    auto input = QCOProgramBuilder::build(
        context.get(), [&](QCOProgramBuilder& builder) {
          auto bits = builder.allocClassicalBitRegister(4);
          SmallVector<Value> qubits;
          for (size_t i = 0; i < 4; ++i) {
            qubits.push_back(builder.h(builder.allocQubit()));
          }
          for (const auto& [a, b, cz] : gates) {
            std::tie(qubits[a], qubits[b]) =
                cz ? builder.cz(qubits[a], qubits[b])
                   : builder.cx(qubits[a], qubits[b]);
          }
          for (size_t i = 0; i < qubits.size(); ++i) {
            std::tie(qubits[i], std::ignore) =
                builder.measure(qubits[i], bits, static_cast<int64_t>(i));
            builder.sink(qubits[i]);
          }
          return bits;
        });
    ASSERT_TRUE(succeeded(verify(*input)));
    ASSERT_TRUE(succeeded(verifyLinearity(*input)));
    std::string serialOutput;
    for (bool multithreading : {false, true}) {
      context->enableMultithreading(multithreading);
      OwningOpRef<ModuleOp> moduleOp = input->clone();
      ASSERT_TRUE(
          succeeded(runMapping(*moduleOp, target,
                               MappingPassOptions{.niterations = 1,
                                                  .ntrials = 4,
                                                  .seed = 42,
                                                  .searchMemoryLimit = 0})));
      PassManager native(context.get());
      populateTargetNativeSynthesisPipeline(native);
      ASSERT_TRUE(succeeded(native.run(*moduleOp)));
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
      DenseMap<Value, size_t> depths;
      size_t count = 0;
      size_t depth = 0;
      for (auto gate : getEntryPoint(*moduleOp)
                           .getBody()
                           .front()
                           .getOps<UnitaryOpInterface>()) {
        size_t current = 0;
        for (Value qubit : gate.getInputQubits()) {
          current = std::max(current, depths.lookup(qubit));
        }
        if (gate.isTwoQubit()) {
          ++current;
          ++count;
        }
        for (Value qubit : gate.getOutputQubits()) {
          depths[qubit] = current;
        }
        depth = std::max(depth, current);
      }
      EXPECT_LE(std::make_pair(count, depth), bound);
      if (multithreading) {
        EXPECT_EQ(printModule(*moduleOp), serialOutput);
      } else {
        serialOutput = printModule(*moduleOp);
      }
    }
  }
}

TEST_F(MappingPassFixture, PreserveBasisStatesAfterNativeScoredCompilation) {
  context->disableMultithreading();
  const auto lineTarget = llvm::cantFail(CompilerTarget::create(
      6, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
      NativeOperations::unrestricted()));
  for (bool structured : {false, true}) {
    SCOPED_TRACE(structured);
    for (bool xBasis : {false, true}) {
      SCOPED_TRACE(xBasis);
      auto input =
          makeRoutingBasisProgram(context.get(), structured, xBasis, 0b010101U);
      ASSERT_TRUE(succeeded(verify(*input)));
      ASSERT_TRUE(succeeded(verifyLinearity(*input)));
      const auto expected = qco::sample(getEntryPoint(*input), 1, 42);
      ASSERT_TRUE(succeeded(expected));
      for (const auto& topology : {lineTarget, getSquareGridTarget(3)}) {
        for (const char* entangler : {"cx", "cz", "ecr", "sqrt_iswap"}) {
          SCOPED_TRACE(entangler);
          const auto target = withNativeBasis(topology, entangler);
          SCOPED_TRACE(target.numSites());
          for (const size_t bytes :
               {size_t{0}, size_t{1024}, size_t{1024} * 1024}) {
            SCOPED_TRACE(bytes);
            OwningOpRef<ModuleOp> moduleOp = input->clone();
            ASSERT_TRUE(succeeded(runMapping(
                *moduleOp, target,
                MappingPassOptions{.ntrials = 1, .searchMemoryLimit = bytes})));
            ASSERT_TRUE(succeeded(verify(*moduleOp)));
            EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
            EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
            PassManager synthesis(context.get());
            populateTargetNativeSynthesisPipeline(synthesis);
            ASSERT_TRUE(succeeded(synthesis.run(*moduleOp)));
            ASSERT_TRUE(succeeded(verify(*moduleOp)));
            ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
            const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
            ASSERT_TRUE(succeeded(actual));
            EXPECT_EQ(*actual, *expected);
            size_t swaps = 0;
            moduleOp->walk([&](SWAPOp) { ++swaps; });
            // The final program contains only the selected native basis.
            EXPECT_EQ(swaps, 0);
          }
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, PreserveRegionsWithIdleWiresAcrossCostAvailability) {
  const auto topology = getSquareGridTarget(3);
  for (const auto& target : {topology, withNativeBasis(topology, "cz")}) {
    for (size_t iterations : {size_t{0}, size_t{1}, size_t{8}}) {
      for (size_t shape = 0; shape < 4; ++shape) {
        for (size_t budget : {size_t{0}, size_t{1024} * 1024}) {
          std::string serial;
          for (bool parallel : {false, true}) {
            SCOPED_TRACE(testing::Message() << shape << ", budget=" << budget
                                            << ", parallel=" << parallel);
            context->enableMultithreading(parallel);
            QCOProgramBuilder builder(context.get());
            builder.initialize();
            auto bits = builder.allocClassicalBitRegister(3);
            SmallVector<Value> qubits;
            for (size_t i = 0; i < 3; ++i) {
              qubits.push_back(builder.allocQubit());
            }
            qubits[0] = builder.x(qubits[0]);
            Value condition;
            std::tie(qubits[0], condition) = builder.measure(qubits[0]);
            const auto body = [&](ValueRange args) {
              SmallVector<Value> values(args);
              std::tie(values[0], values[2]) = builder.cx(values[0], values[2]);
              std::tie(values[2], values[1]) = builder.cx(values[2], values[1]);
              return values;
            };
            if (shape == 0) {
              qubits =
                  builder.qcoIf(condition, qubits, body, [&](ValueRange args) {
                    SmallVector<Value> values(args);
                    std::tie(values[0], values[2]) =
                        builder.swap(values[0], values[2]);
                    return values;
                  });
            } else if (shape == 1) {
              qubits =
                  builder.scfFor(0, 2, 1, qubits, [&](Value, ValueRange args) {
                    return body(args);
                  });
            } else if (shape == 2) {
              qubits = builder.scfWhile(
                  qubits,
                  [&](ValueRange args) {
                    auto values = body(args);
                    builder.scfCondition(builder.boolConstant(false), values);
                    return values;
                  },
                  body);
            } else {
              const std::array<int64_t, 1> cases{0};
              const std::array<function_ref<SmallVector<Value>(ValueRange)>, 1>
                  bodies{body};
              qubits = builder.qcoIndexSwitch(0, qubits, cases, bodies, body);
            }
            std::tie(qubits[0], qubits[2]) = builder.cx(qubits[0], qubits[2]);
            for (auto [index, qubit] : llvm::enumerate(qubits)) {
              auto measured =
                  builder.measure(qubit, bits, static_cast<int64_t>(index));
              builder.sink(measured.first);
            }
            auto moduleOp = builder.finalize(bits);
            ASSERT_TRUE(succeeded(verify(*moduleOp)));
            ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
            const auto expected = qco::sample(getEntryPoint(*moduleOp), 1, 42);
            ASSERT_TRUE(succeeded(expected));
            ASSERT_TRUE(succeeded(
                runMapping(*moduleOp, target,
                           MappingPassOptions{.niterations = iterations,
                                              .ntrials = 2,
                                              .searchMemoryLimit = budget})));
            ASSERT_TRUE(succeeded(verify(*moduleOp)));
            ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
            PassManager native(context.get());
            populateTargetNativeSynthesisPipeline(native);
            ASSERT_TRUE(succeeded(native.run(*moduleOp)));
            ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
            const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
            ASSERT_TRUE(succeeded(actual));
            EXPECT_EQ(*actual, *expected);
            if (parallel) {
              EXPECT_EQ(printModule(*moduleOp), serial);
            } else {
              serial = printModule(*moduleOp);
            }
          }
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, PreserveCoherenceAcrossRoutedRegionResults) {
  const auto topology = llvm::cantFail(CompilerTarget::create(
      6, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
      NativeOperations::unrestricted()));
  for (size_t shape = 0; shape < 3; ++shape) {
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto bits = builder.allocClassicalBitRegister(5);
    SmallVector<Value> qubits;
    for (size_t i = 0; i < 4; ++i) {
      qubits.push_back(builder.allocQubit());
    }
    auto spectator = builder.h(builder.allocQubit());
    std::tie(spectator, qubits[0]) = builder.cx(spectator, qubits[0]);
    // Prepare a phased GHZ state, or undo it. A line must route this star.
    const auto transform = [&](MutableArrayRef<Value> values, bool inverse) {
      if (!inverse) {
        values[0] = builder.t(builder.h(values[0]));
      }
      for (size_t i = 1; i < values.size(); ++i) {
        const auto target = inverse ? values.size() - i : i;
        std::tie(values[0], values[target]) =
            builder.cx(values[0], values[target]);
      }
      if (inverse) {
        values[0] = builder.h(builder.tdg(values[0]));
      }
    };
    const auto body = [&](ValueRange args) {
      SmallVector<Value> values(args);
      transform(values, false);
      return values;
    };
    if (shape == 0) {
      qubits = builder.qcoIf(builder.boolConstant(true), qubits, body, body);
    } else if (shape == 1) {
      SmallVector<Value> inits{arith::ConstantIndexOp::create(builder, 0)};
      llvm::append_range(inits, qubits);
      auto results = builder.scfWhile(
          inits,
          [&](ValueRange args) {
            SmallVector<Value> values(args);
            transform(MutableArrayRef(values).drop_front(), false);
            auto again = arith::CmpIOp::create(
                builder, arith::CmpIPredicate::ult, values[0],
                arith::ConstantIndexOp::create(builder, 1));
            builder.scfCondition(again, values);
            return values;
          },
          [&](ValueRange args) {
            SmallVector<Value> values(args);
            transform(MutableArrayRef(values).drop_front(), true);
            values[0] = arith::AddIOp::create(
                builder, values[0], arith::ConstantIndexOp::create(builder, 1));
            return values;
          });
      qubits.assign(results.begin() + 1, results.end());
    } else {
      const std::array<int64_t, 1> cases{0};
      const std::array<function_ref<SmallVector<Value>(ValueRange)>, 1> bodies{
          body,
      };
      qubits = builder.qcoIndexSwitch(0, qubits, cases, bodies, body);
    }
    spectator =
        builder.qcoIf(true, spectator, [&](Value q) { return builder.h(q); });
    spectator = builder.h(spectator);
    transform(qubits, true);
    std::tie(spectator, qubits[0]) = builder.cx(spectator, qubits[0]);
    spectator = builder.h(spectator);
    qubits.push_back(spectator);
    for (auto [index, qubit] : llvm::enumerate(qubits)) {
      auto measured = builder.measure(qubit, bits, static_cast<int64_t>(index));
      builder.sink(measured.first);
    }
    auto input = builder.finalize(bits);
    ASSERT_TRUE(succeeded(verify(*input)));
    ASSERT_TRUE(succeeded(verifyLinearity(*input)));
    for (const auto& target : {
             topology,
             withNativeBasis(topology, "cz"),
             getSquareGridTarget(3),
             withNativeBasis(getSquareGridTarget(3), "cz"),
         }) {
      for (size_t seed : {7U, 99U}) {
        for (size_t budget : {size_t{0}, size_t{1024} * 1024}) {
          std::string serial;
          for (bool parallel : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "shape=" << shape << ", seed=" << seed
                         << ", budget=" << budget << ", parallel=" << parallel);
            context->enableMultithreading(parallel);
            OwningOpRef<ModuleOp> moduleOp = input->clone();
            ASSERT_TRUE(succeeded(runMapping(
                *moduleOp, target,
                MappingPassOptions{
                    .ntrials = 2, .seed = seed, .searchMemoryLimit = budget})));
            ASSERT_TRUE(succeeded(verify(*moduleOp)));
            ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
            const auto samples = qco::sample(getEntryPoint(*moduleOp), 64, 17);
            ASSERT_TRUE(succeeded(samples));
            ASSERT_EQ(samples->size(), 1U);
            EXPECT_EQ(samples->begin()->first, "00000");
            EXPECT_EQ(samples->begin()->second, 64U);
            if (parallel) {
              EXPECT_EQ(printModule(*moduleOp), serial);
            } else {
              serial = printModule(*moduleOp);
            }
          }
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, RespectRegionBoundariesBeforeFrontierDiscovery) {
  const auto target = withNativeBasis(
      llvm::cantFail(CompilerTarget::create(
          5, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}}),
          NativeOperations::unrestricted())),
      "cz");
  for (bool hiddenRegion : {true, false}) {
    QCOProgramBuilder builder(context.get());
    builder.initialize();
    auto bits = builder.allocClassicalBitRegister(5);
    SmallVector<Value> qubits;
    for (size_t i = 0; i < 5; ++i) {
      qubits.push_back(builder.allocQubit());
    }
    if (hiddenRegion) {
      // The frontier reaches H and the later CZ before it sees the region.
      qubits[0] = builder.h(qubits[0]);
      qubits[0] =
          builder.qcoIf(true, qubits[0], [&](Value q) { return builder.x(q); });
      std::tie(qubits[1], qubits[2]) = builder.cz(qubits[1], qubits[2]);
      qubits[0] = builder.h(qubits[0]);
    } else {
      // A nonadjacent gate can defer the region. The
      // adjacent later gate must not lead the search and return zero SWAPs.
      qubits[0] = builder.x(qubits[0]);
      qubits[2] = builder.x(qubits[2]);
      std::tie(qubits[0], qubits[2]) = builder.cx(qubits[0], qubits[2]);
      std::tie(qubits[2], qubits[4]) = builder.cx(qubits[2], qubits[4]);
      qubits[3] =
          builder.qcoIf(true, qubits[3], [&](Value q) { return builder.x(q); });
    }
    // A degree-three interaction graph cannot embed in a line, so candidate
    // scoring runs instead of taking the routing-free greedy shortcut.
    for (size_t i = 1; i < 4; ++i) {
      std::tie(qubits[0], qubits[i]) = builder.cx(qubits[0], qubits[i]);
    }
    for (auto [i, q] : llvm::enumerate(qubits)) {
      auto measured = builder.measure(q, bits, static_cast<int64_t>(i));
      builder.sink(measured.first);
    }
    auto input = builder.finalize(bits);
    ASSERT_TRUE(succeeded(verify(*input)));
    ASSERT_TRUE(succeeded(verifyLinearity(*input)));
    const auto expected = qco::sample(getEntryPoint(*input), 64, 17);
    ASSERT_TRUE(succeeded(expected));
    ASSERT_EQ(expected->size(), 1U);
    for (size_t seed : {7U, 99U}) {
      for (size_t budget : {size_t{0}, size_t{1024} * 1024}) {
        std::string serial;
        for (bool parallel : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << "hidden=" << hiddenRegion << ", seed=" << seed
                       << ", budget=" << budget << ", parallel=" << parallel);
          context->enableMultithreading(parallel);
          OwningOpRef<ModuleOp> moduleOp = input->clone();
          ASSERT_TRUE(succeeded(
              runMapping(*moduleOp, target,
                         MappingPassOptions{.niterations = 1,
                                            .ntrials = 4,
                                            .seed = seed,
                                            .searchMemoryLimit = budget})));
          ASSERT_TRUE(succeeded(verify(*moduleOp)));
          ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
          EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
          const auto actual = qco::sample(getEntryPoint(*moduleOp), 64, 17);
          ASSERT_TRUE(succeeded(actual));
          EXPECT_EQ(*actual, *expected);
          if (parallel) {
            EXPECT_EQ(printModule(*moduleOp), serial);
          } else {
            serial = printModule(*moduleOp);
          }
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, NativeGuidancePreservesAlternatingPairs) {
  using Capability = CompilerTarget::OperationCapability;
  using SiteTuple = CompilerTarget::SiteTuple;
  const auto topology = getSquareGridTarget(4);
  for (bool nonuniformSwap : {false, true}) {
    std::vector operations{
        llvm::cantFail(Capability::create("u", 1, 3)),
        llvm::cantFail(Capability::create("cz", 2, 0)),
        llvm::cantFail(Capability::create("measure", 1, 0)),
        llvm::cantFail(Capability::create("gphase", 0, 1)),
    };
    if (nonuniformSwap) {
      // Native SWAP on one edge disables uniform-cost search guidance.
      operations.push_back(llvm::cantFail(Capability::create(
          "swap", 2, 0, {llvm::cantFail(SiteTuple::create({0, 1}))})));
    }
    const auto target = llvm::cantFail(CompilerTarget::create(
        topology.numSites(), Connectivity::fromCouplings(topology.couplings()),
        NativeOperations::fromOperations(operations)));
    auto input =
        QCOProgramBuilder::build(context.get(), [](QCOProgramBuilder& builder) {
          auto bits = builder.allocClassicalBitRegister(4);
          SmallVector<Value> qubits;
          for (size_t i = 0; i < 4; ++i) {
            Value qubit = builder.allocQubit();
            qubits.push_back(i % 2 == 0 ? builder.x(qubit) : qubit);
          }
          for (size_t repeat = 0; repeat < 3; ++repeat) {
            std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);
            std::tie(qubits[1], qubits[3]) = builder.cx(qubits[1], qubits[3]);
            std::tie(qubits[0], qubits[1]) = builder.swap(qubits[0], qubits[1]);
            std::tie(qubits[0], qubits[2]) = builder.cx(qubits[0], qubits[2]);
            std::tie(qubits[3], qubits[2]) = builder.cx(qubits[3], qubits[2]);
            std::tie(qubits[0], qubits[2]) = builder.swap(qubits[0], qubits[2]);
            std::tie(qubits[1], qubits[3]) = builder.cx(qubits[1], qubits[3]);
            std::tie(qubits[0], qubits[3]) = builder.cx(qubits[0], qubits[3]);
            std::tie(qubits[2], qubits[1]) = builder.cx(qubits[2], qubits[1]);
          }
          for (size_t i = 0; i < qubits.size(); ++i) {
            std::tie(qubits[i], std::ignore) =
                builder.measure(qubits[i], bits, static_cast<int64_t>(i));
            builder.sink(qubits[i]);
          }
          return bits;
        });
    const auto expected = qco::sample(getEntryPoint(*input), 1, 42);
    ASSERT_TRUE(succeeded(expected));
    for (size_t budget : {size_t{0}, size_t{1024} * 1024}) {
      std::string serial;
      for (bool parallel : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << "nonuniform=" << nonuniformSwap << ", budget=" << budget
                     << ", parallel=" << parallel);
        context->enableMultithreading(parallel);
        OwningOpRef<ModuleOp> moduleOp = input->clone();
        // Strong lookahead explores competing paths to the same layout.
        ASSERT_TRUE(succeeded(
            runMapping(*moduleOp, target,
                       MappingPassOptions{.alpha = 0.1F,
                                          .lambda = 1.0F,
                                          .ntrials = 2,
                                          .searchMemoryLimit = budget})));
        PassManager native(context.get());
        populateTargetNativeSynthesisPipeline(native);
        ASSERT_TRUE(succeeded(native.run(*moduleOp)));
        ASSERT_TRUE(succeeded(verify(*moduleOp)));
        ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
        const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
        ASSERT_TRUE(succeeded(actual));
        EXPECT_EQ(*actual, *expected);
        if (parallel) {
          EXPECT_EQ(printModule(*moduleOp), serial);
        } else {
          serial = printModule(*moduleOp);
        }
      }
    }
  }
}

TEST_F(MappingPassFixture, NativeScoringChecksTerminalMeasurementSites) {
  using Capability = CompilerTarget::OperationCapability;
  using SiteTuple = CompilerTarget::SiteTuple;
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
      NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
          llvm::cantFail(
              Capability::create("measure", 1, 0,
                                 {
                                     llvm::cantFail(SiteTuple::create({0})),
                                     llvm::cantFail(SiteTuple::create({1})),
                                     llvm::cantFail(SiteTuple::create({2})),
                                 })),
      })));
  for (size_t seed : {7U, 42U, 99U}) {
    SCOPED_TRACE(seed);
    auto moduleOp =
        QCOProgramBuilder::build(context.get(), [](QCOProgramBuilder& builder) {
          auto bits = builder.allocClassicalBitRegister(3);
          SmallVector<Value> qubits{
              builder.x(builder.allocQubit()),
              builder.allocQubit(),
              builder.allocQubit(),
          };
          std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);
          std::tie(qubits[1], qubits[2]) = builder.cx(qubits[1], qubits[2]);
          std::tie(qubits[0], qubits[2]) = builder.cx(qubits[0], qubits[2]);
          std::tie(qubits[0], std::ignore) = builder.measure(qubits[0]);
          for (size_t i = 0; i < qubits.size(); ++i) {
            std::tie(qubits[i], std::ignore) =
                builder.measure(qubits[i], bits, static_cast<int64_t>(i));
            builder.sink(qubits[i]);
          }
          return bits;
        });
    const auto expected = qco::sample(getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(expected));
    ASSERT_TRUE(succeeded(runMapping(
        *moduleOp, target, MappingPassOptions{.ntrials = 4, .seed = seed})));
    PassManager native(context.get());
    populateTargetNativeSynthesisPipeline(native);
    ASSERT_TRUE(succeeded(native.run(*moduleOp)));
    ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    const auto actual = qco::sample(getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(actual));
    EXPECT_EQ(*actual, *expected);
  }
}

TEST_F(MappingPassFixture, NativeScoringFailureKeepsMappingContract) {
  const auto topology = llvm::cantFail(
      CompilerTarget::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::unrestricted()));
  const auto target = withNativeBasis(topology, "cz");
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @main(%angle: f64) -> (i1, i1, i1) attributes {mqt.entry_point} {
    %a = qco.alloc : !qco.qubit
    %b = qco.alloc : !qco.qubit
    %c = qco.alloc : !qco.qubit
    %a1, %b1 = qco.xx_plus_yy(%angle, %angle) %a, %b : !qco.qubit, !qco.qubit
    %b2, %c1 = qco.xx_plus_yy(%angle, %angle) %b1, %c : !qco.qubit, !qco.qubit
    %c2, %a2 = qco.xx_plus_yy(%angle, %angle) %c1, %a1 : !qco.qubit, !qco.qubit
    %a3, %r0 = qco.measure %a2 : !qco.qubit
    %b3, %r1 = qco.measure %b2 : !qco.qubit
    %c3, %r2 = qco.measure %c2 : !qco.qubit
    qco.sink %a3 : !qco.qubit
    qco.sink %b3 : !qco.qubit
    qco.sink %c3 : !qco.qubit
    return %r0, %r1, %r2 : i1, i1, i1
  }
}
)mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  std::atomic<size_t> count = 0;
  ScopedDiagnosticHandler diagnostics(context.get(), [&](Diagnostic&) {
    ++count;
    return success();
  });

  ASSERT_TRUE(succeeded(
      runMapping(*moduleOp, target, MappingPassOptions{.ntrials = 2})));
  EXPECT_EQ(count, 0);
  ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
  EXPECT_TRUE(isExecutable(getEntryPoint(*moduleOp), target));
  PassManager native(context.get());
  populateTargetNativeSynthesisPipeline(native);
  EXPECT_TRUE(failed(native.run(*moduleOp)));
  EXPECT_GT(count, 0);
}
