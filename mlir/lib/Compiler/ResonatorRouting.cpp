/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "ResonatorRouting.h"

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "ResonatorScheduler.h"
#include "TerminalReadout.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace mlir {

namespace {

using SiteId = CompilerTarget::SiteId;

struct Route {
  SiteId bus;
  bool busFirst;
};

using Routes = DenseMap<std::pair<SiteId, SiteId>, Route>;

} // namespace

// Return whether a symmetric CZ needs its operands reversed at these sites.
static std::optional<bool> reverseNativeCZ(const CompilerTarget& target,
                                           SiteId a, SiteId b) {
  if (target.supports(CompilerTarget::GateKind::CZ, std::array{a, b})) {
    return false;
  }
  if (target.supports(CompilerTarget::GateKind::CZ, std::array{b, a})) {
    return true;
  }
  return std::nullopt;
}

void forEachVirtualCZ(const CompilerTarget& target, ArrayRef<SiteId> sites,
                      function_ref<void(SiteId, SiteId, SiteId, bool)> visit) {
  const DenseSet<SiteId> placeable(sites.begin(), sites.end());
  DenseMap<SiteId, SmallVector<std::pair<SiteId, bool>>> neighbours;
  for (const auto& move : target.operations()) {
    if (move.canonicalName() != "move" ||
        move.arity() != CompilerTarget::OperationCapability::Arity::fixed(2) ||
        move.numParameters() != 0) {
      continue;
    }
    for (const auto& tuple : move.siteTuples()) {
      const auto a = tuple.sites()[0];
      const auto r = tuple.sites()[1];
      if (!placeable.contains(a) || placeable.contains(r)) {
        continue;
      }
      auto [it, inserted] = neighbours.try_emplace(r);
      if (inserted) {
        target.forEachNeighbour(*target.vertexForSite(r), [&](size_t vertex) {
          const auto b = target.siteForVertex(vertex);
          if (placeable.contains(b)) {
            if (auto reverse = reverseNativeCZ(target, b, r)) {
              it->second.emplace_back(b, *reverse);
            }
          }
        });
      }
      for (auto [b, reverse] : it->second) {
        if (a != b) {
          visit(a, b, r, reverse);
        }
      }
    }
  }
}

static std::optional<std::array<qc::StaticOp, 2>> staticCZ(qc::CtrlOp ctrl) {
  if (ctrl.getNumControls() != 1 || ctrl.getNumTargets() != 1) {
    return std::nullopt;
  }
  auto unitary =
      mqt::getSoleBodyUnitary<qc::UnitaryOpInterface>(*ctrl.getBody());
  if (!unitary || !isa<qc::ZOp>(unitary.getOperation())) {
    return std::nullopt;
  }
  auto control = ctrl.getControl(0).getDefiningOp<qc::StaticOp>();
  auto target = ctrl.getTarget(0).getDefiningOp<qc::StaticOp>();
  if (control && target) {
    return std::array{control, target};
  }
  return std::nullopt;
}

static void setCZOperands(qc::CtrlOp ctrl, Value control, Value target) {
  ctrl.getControlsMutable()[0].set(control);
  ctrl.getTargetsMutable()[0].set(target);
}

static std::optional<resonator::Gate> starGate(Operation& op,
                                               const CompilerTarget& target,
                                               const Routes& routes,
                                               SiteId bus) {
  if (auto rotation = dyn_cast<qc::ROp>(op)) {
    auto q = rotation.getQubitIn().getDefiningOp<qc::StaticOp>();
    if (q && std::cmp_not_equal(q.getIndex(), bus)) {
      return resonator::Gate{q.getIndex(), std::nullopt};
    }
  }
  auto ctrl = dyn_cast<qc::CtrlOp>(op);
  // Keep eager classical computations inside modifiers in program order.
  if (!ctrl || !llvm::hasSingleElement(ctrl.getBody()->without_terminator())) {
    return std::nullopt;
  }
  auto sites = staticCZ(ctrl);
  if (!sites) {
    return std::nullopt;
  }
  const auto a = static_cast<SiteId>((*sites)[0].getIndex());
  const auto b = static_cast<SiteId>((*sites)[1].getIndex());
  if (!routes.contains({a, b}) || !routes.contains({b, a}) ||
      reverseNativeCZ(target, a, b)) {
    return std::nullopt;
  }
  return resonator::Gate{static_cast<uint64_t>(a), static_cast<uint64_t>(b)};
}

static void
emitStarSchedule(ArrayRef<resonator::Gate> gates, ArrayRef<Operation*> ops,
                 Operation& boundary, const Routes& routes, SiteId bus,
                 OpBuilder& builder,
                 function_ref<void(Location, Value, Value)> emitMove) {
  // All input SSA definitions dominate this boundary. Only result-free
  // gates move here. Constants and static site handles stay in place.
  builder.setInsertionPoint(&boundary);
  Value r = qc::StaticOp::create(builder, ops.front()->getLoc(),
                                 static_cast<uint64_t>(bus));
  std::optional<uint64_t> resident;
  Value residentQubit;
  const auto lowerGate = [&](size_t index,
                             std::optional<uint64_t> nextResident) {
    auto* gate = ops[index];
    const auto& [a, b] = gates[index];
    auto loc = gate->getLoc();
    const bool changeResident = resident != nextResident;
    if (changeResident && resident) {
      emitMove(loc, residentQubit, r);
    }
    if (b) {
      auto ctrl = cast<qc::CtrlOp>(gate);
      const bool movesControl = *nextResident == a;
      if (changeResident) {
        residentQubit = movesControl ? ctrl.getControl(0) : ctrl.getTarget(0);
        emitMove(loc, residentQubit, r);
      }
      Value stationary = movesControl ? ctrl.getTarget(0) : ctrl.getControl(0);
      const bool busFirst =
          routes.at({*nextResident, movesControl ? *b : a}).busFirst;
      setCZOperands(ctrl, busFirst ? r : stationary, busFirst ? stationary : r);
    }
    resident = nextResident;
    gate->moveBefore(&boundary);
  };
  resonator::forEachScheduledGate(gates, lowerGate);
  if (resident) {
    emitMove(ops.back()->getLoc(), residentQubit, r);
  }
}

static void
scheduleStarBlock(Block& block, const CompilerTarget& target,
                  const Routes& routes, SiteId bus, OpBuilder& builder,
                  function_ref<void(Location, Value, Value)> emitMove,
                  function_ref<void(qc::CtrlOp)> lowerCZ) {
  SmallVector<resonator::Gate> gates;
  SmallVector<Operation*> ops;
  size_t czCount = 0;
  for (auto& op : llvm::make_early_inc_range(block)) {
    if (isa<qc::StaticOp>(op) || op.hasTrait<OpTrait::ConstantLike>()) {
      continue;
    }
    if (auto gate = starGate(op, target, routes, bus)) {
      if (gate->b) {
        ++czCount;
      }
      // Rotations before the first CZ already precede every resonator load.
      if (czCount != 0) {
        gates.push_back(*gate);
        ops.push_back(&op);
      }
      continue;
    }
    if (czCount > 1) {
      emitStarSchedule(gates, ops, op, routes, bus, builder, emitMove);
    } else if (czCount == 1) {
      lowerCZ(cast<qc::CtrlOp>(ops.front()));
    }
    gates.clear();
    ops.clear();
    czCount = 0;
    if (auto ctrl = dyn_cast<qc::CtrlOp>(op)) {
      lowerCZ(ctrl);
    }
  }
}

static void insertResonatorMoves(ModuleOp moduleOp,
                                 const CompilerTarget& target) {
  if (llvm::none_of(target.operations(), [](const auto& operation) {
        return operation.canonicalName() == "move";
      })) {
    return;
  }
  auto subset = target.placeableSiteSubset();
  const ArrayRef<SiteId> placeable =
      subset ? ArrayRef<SiteId>(*subset) : target.siteIds();
  Routes routes;
  DenseSet<SiteId> buses;
  forEachVirtualCZ(target, placeable, [&](auto a, auto b, auto r, bool first) {
    routes.try_emplace({a, b}, Route{r, first});
    buses.insert(r);
  });
  func::FuncOp move;
  OpBuilder builder(moduleOp.getContext());
  const auto emitMove = [&](Location loc, Value qubit, Value bus) {
    if (!move) {
      SmallVector<Type, 2> types(2, qc::QubitType::get(moduleOp.getContext()));
      move = func::FuncOp::create(moduleOp.getLoc(), "move",
                                  builder.getFunctionType(types, {}));
      move.setPrivate();
      move->setAttr(mqt::MQTDialect::SourceNameAttrHelper::getNameStr(),
                    builder.getStringAttr("move"));
      SymbolTable(moduleOp).insert(move);
    }
    func::CallOp::create(builder, loc, move, ValueRange{qubit, bus});
  };
  const auto lowerCZ = [&](qc::CtrlOp ctrl) {
    auto sites = staticCZ(ctrl);
    if (!sites) {
      return;
    }
    auto [a, b] = *sites;
    if (auto reverse =
            reverseNativeCZ(target, static_cast<SiteId>(a.getIndex()),
                            static_cast<SiteId>(b.getIndex()))) {
      if (*reverse) {
        setCZOperands(ctrl, b.getResult(), a.getResult());
      }
      return;
    }
    auto route = routes.find({a.getIndex(), b.getIndex()});
    if (route == routes.end()) {
      std::swap(a, b);
      route = routes.find({a.getIndex(), b.getIndex()});
    }
    if (route == routes.end()) {
      return;
    }
    const auto [resonator, first] = route->second;
    builder.setInsertionPoint(ctrl);
    Value r = qc::StaticOp::create(builder, ctrl.getLoc(),
                                   static_cast<uint64_t>(resonator));
    emitMove(ctrl.getLoc(), a.getResult(), r);
    setCZOperands(ctrl, first ? r : b.getResult(), first ? b.getResult() : r);
    builder.setInsertionPointAfter(ctrl);
    emitMove(ctrl.getLoc(), a.getResult(), r);
  };
  if (buses.size() == 1) {
    moduleOp.walk([&](Block* block) {
      if (isa<func::FuncOp>(block->getParentOp())) {
        scheduleStarBlock(*block, target, routes, *buses.begin(), builder,
                          emitMove, lowerCZ);
        return;
      }
      for (auto ctrl :
           llvm::make_early_inc_range(block->getOps<qc::CtrlOp>())) {
        lowerCZ(ctrl);
      }
    });
  } else {
    moduleOp.walk(lowerCZ);
  }
  if (!routes.empty()) {
    scheduleTerminalReadout(moduleOp);
  }
}

namespace {

class LowerResonatorCZPass final
    : public PassWrapper<LowerResonatorCZPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerResonatorCZPass)

  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-lower-resonator-cz";
  }

  [[nodiscard]] StringRef getDescription() const override {
    return "Schedule native MOVEs and CZs for virtual QC CZ gates";
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<func::FuncDialect, mqt::MQTDialect, qc::QCDialect>();
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    if (!moduleOp->hasAttr(mqt::TargetEnvAttr::name)) {
      return;
    }
    const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
    if (!environment) {
      moduleOp.emitError(environment.error());
      signalPassFailure();
      return;
    }
    insertResonatorMoves(moduleOp, environment.environment().target());
  }
};

} // namespace

std::unique_ptr<Pass> createLowerResonatorCZPass() {
  return std::make_unique<LowerResonatorCZPass>();
}

} // namespace mlir
