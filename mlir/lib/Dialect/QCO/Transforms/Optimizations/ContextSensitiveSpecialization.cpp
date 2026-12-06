/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "CallerQubitStates.h"
#include "KnownQubitState.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_CONTEXTSENSITIVESPECIALIZATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

using State = KnownQubitState;

struct Edit {
  Operation* gate;
  State input;
  std::optional<uint32_t> enabledControl;
};

struct Argument {
  explicit Argument(BlockArgument arg)
      : index(arg.getArgNumber()), wire_(arg) {}

  uint32_t index;
  SmallVector<Edit, 1> edits;

  // Pause at the first possible edit until a direct caller needs the full plan.
  void analyze(DenseMap<Operation*, bool>& speculatable,
               bool firstOnly = false) {
    using enum KnownQubitState;
    while (wire_ && origins_ != QubitStateMap{}) {
      auto& use = *wire_.use_begin();
      auto* op = use.getOwner();
      if (const auto* gate = getQubitStateTransition(op)) {
        record(op, gate->identity);
        origins_ = compose(gate->inputs, origins_);
        wire_ = op->getResult(0);
      } else if (auto ctrl = dyn_cast<CtrlOp>(op);
                 ctrl && use.getOperandNumber() < ctrl.getNumControls()) {
        auto control = use.getOperandNumber();
        record(op, One, control);
        if (origins_[static_cast<size_t>(Zero)] != Unknown) {
          auto [it, inserted] = speculatable.try_emplace(op);
          if (inserted) {
            it->second = isSpeculatable(ctrl);
          }
          if (it->second) {
            record(op, Zero);
          }
        }
        std::fill(origins_.begin() + static_cast<size_t>(Plus), origins_.end(),
                  Unknown);
        wire_ = ctrl.getControlsOut()[control];
      } else if (isa<ResetOp>(op)) {
        record(op, Zero);
        std::fill(origins_.begin() + static_cast<size_t>(One), origins_.end(),
                  Unknown);
        wire_ = op->getResult(0);
      } else if (isa<BarrierOp, SWAPOp>(op)) {
        auto i = use.getOperandNumber();
        wire_ = op->getResult(isa<SWAPOp>(op) ? 1U - i : i);
      } else {
        wire_ = {};
      }
      if (firstOnly && !edits.empty()) {
        if ((*wire_.user_begin())->hasTrait<OpTrait::IsTerminator>()) {
          wire_ = {};
        }
        return;
      }
    }
    wire_ = {};
  }

  State match(Value operand, CallerQubitStates& states,
              DenseMap<Operation*, bool>& speculatable) {
    // A later edit can only depend on an input still tracked at the pause.
    auto demand = wanted_;
    if (wire_) {
      for (auto input : origins_) {
        demand[static_cast<size_t>(input)] = input;
      }
    }
    auto state = states.match(operand, demand);
    if (wire_ && state != State::Unknown) {
      analyze(speculatable);
    }
    return wanted_[static_cast<size_t>(state)];
  }

private:
  Value wire_;
  QubitStateMap wanted_{};
  // For each state at wire_, the argument state that would produce it.
  QubitStateMap origins_ = ALL_STATES;

  void record(Operation* op, State state,
              std::optional<uint32_t> enabled = {}) {
    auto input = origins_[static_cast<size_t>(state)];
    if (input != State::Unknown) {
      edits.push_back({op, input, enabled});
      wanted_[static_cast<size_t>(input)] = input;
    }
  }
};

using Context = SmallVector<std::pair<const Argument*, State>>;
} // namespace

// Keep the body and its eager classical computations when controls are on.
static void removeEnabledControls(CtrlOp ctrl,
                                  const llvm::SmallBitVector& enabled,
                                  IRRewriter& rewriter) {
  rewriter.setInsertionPoint(ctrl);
  SmallVector<Value> controls;
  for (auto [i, control] : llvm::enumerate(ctrl.getControlsIn())) {
    if (!enabled.test(i)) {
      controls.push_back(control);
    }
  }
  SmallVector<Value> outputs(ctrl.getControlsIn());
  if (controls.empty()) {
    auto* yield = ctrl.getBody()->getTerminator();
    rewriter.inlineBlockBefore(ctrl.getBody(), ctrl, ctrl.getTargetsIn());
    llvm::append_range(outputs, yield->getOperands());
    rewriter.eraseOp(yield);
  } else {
    auto reduced =
        CtrlOp::create(rewriter, ctrl.getLoc(), controls, ctrl.getTargetsIn());
    rewriter.inlineRegionBefore(ctrl.getRegion(), reduced.getRegion(),
                                reduced.getRegion().end());
    size_t kept = 0;
    for (auto [i, output] : llvm::enumerate(outputs)) {
      if (!enabled.test(i)) {
        output = reduced.getControlsOut()[kept++];
      }
    }
    llvm::append_range(outputs, reduced.getTargetsOut());
  }
  rewriter.replaceOp(ctrl, outputs);
}

static func::FuncOp specialize(func::FuncOp callee, const Context& context,
                               std::optional<SymbolTable>& symbols) {
  IRMapping mapping;
  auto copy = callee.clone(mapping);
  copy.setPrivate();
  if (!symbols) {
    symbols.emplace(callee->getParentOp());
  }
  symbols->insert(copy);
  IRRewriter rewriter(copy.getContext());
  // Multiple arguments can simplify one control. A disabled control wins.
  llvm::MapVector<Operation*, llvm::SmallBitVector> pending;
  for (auto [arg, state] : context) {
    for (auto [original, input, enabled] : arg->edits) {
      if (input != state) {
        continue;
      }
      auto* gate = mapping.lookup(original);
      auto ctrl = dyn_cast<CtrlOp>(gate);
      if (!ctrl) {
        rewriter.replaceOp(gate, gate->getOperand(0));
        continue;
      }
      auto& controls =
          pending.try_emplace(gate, enabled ? ctrl.getNumControls() : 0)
              .first->second;
      if (!enabled) {
        controls.clear();
      } else if (!controls.empty()) {
        controls.set(*enabled);
      }
    }
  }
  for (auto& [gate, controls] : pending) {
    auto ctrl = cast<CtrlOp>(gate);
    if (controls.empty()) {
      rewriter.replaceOp(ctrl, ctrl.getOperands());
    } else {
      removeEnabledControls(ctrl, controls, rewriter);
    }
  }
  return copy;
}

namespace {

struct Callee {
  explicit Callee(func::FuncOp fn) : function(fn) {}
  func::FuncOp function;
  SmallVector<Argument> arguments;
  SmallVector<CallOpInterface> calls;

  DenseMap<Operation*, bool> speculatable;

  void specializeCalls(CallerQubitStates& states,
                       std::optional<SymbolTable>& symbols) {
    SmallVector<std::pair<Context, func::FuncOp>, 2> copies;
    for (auto call : calls) {
      Context context;
      auto operands = call.getArgOperands();
      for (auto& arg : arguments) {
        auto state = arg.match(operands[arg.index], states, speculatable);
        if (state != State::Unknown) {
          context.emplace_back(&arg, state);
        }
      }
      if (context.empty()) {
        continue;
      }
      auto* it = llvm::find_if(
          copies, [&](const auto& entry) { return entry.first == context; });
      if (it == copies.end()) {
        if (copies.size() == 2) {
          continue;
        }
        // Cloning a physical site would duplicate its module-wide static index.
        if (copies.empty() &&
            function.walk([](StaticOp) { return WalkResult::interrupt(); })
                .wasInterrupted()) {
          return;
        }
        auto copy = specialize(function, context, symbols);
        copies.emplace_back(std::move(context), copy);
        it = std::prev(copies.end());
      }
      call.setCalleeFromCallable(
          FlatSymbolRefAttr::get(it->second.getSymNameAttr()));
    }
  }
};

using Callees = llvm::MapVector<StringAttr, Callee>;

} // namespace

static Callees findCallees(ModuleOp moduleOp) {
  Callees callees;
  for (auto fn : moduleOp.getOps<func::FuncOp>()) {
    if (fn.isExternal() || mqt::isEntryPoint(fn)) {
      continue;
    }
    Callee callee(fn);
    for (auto arg : fn.getArguments()) {
      if (isa<QubitType>(arg.getType())) {
        Argument plan(arg);
        plan.analyze(callee.speculatable, true);
        if (!plan.edits.empty()) {
          callee.arguments.push_back(std::move(plan));
        }
      }
    }
    if (!callee.arguments.empty()) {
      callees.insert({fn.getSymNameAttr(), std::move(callee)});
    }
  }
  return callees;
}

static void collectForwardCalls(Region& region, Callees& callees) {
  for (auto& block : region) {
    for (auto& op : block) {
      auto id = op.getName().getTypeID();
      if (id == TypeID::get<func::CallOp>() || id == TypeID::get<CallOp>()) {
        auto call = cast<CallOpInterface>(op);
        auto name =
            cast<SymbolRefAttr>(call.getCallableForCallee()).getRootReference();
        if (auto* it = callees.find(name); it != callees.end()) {
          it->second.calls.push_back(call);
        }
      } else if (op.getNumRegions() != 0 &&
                 !op.hasTrait<OpTrait::SymbolTable>() &&
                 id != TypeID::get<InvOp>()) {
        if (auto power = dyn_cast<PowOp>(op);
            power && power.getExponentValue() != 1.) {
          continue;
        }
        for (auto& child : op.getRegions()) {
          collectForwardCalls(child, callees);
        }
      }
    }
  }
}

namespace {

struct ContextSensitiveSpecialization final
    : impl::ContextSensitiveSpecializationBase<ContextSensitiveSpecialization> {
  using Base::Base;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto callees = findCallees(moduleOp);
    std::optional<SymbolTable> symbols;
    if (!callees.empty()) {
      collectForwardCalls(moduleOp.getRegion(), callees);
      CallerQubitStates states;
      for (auto& entry : callees) {
        entry.second.specializeCalls(states, symbols);
      }
    }
    if (!symbols) {
      markAllAnalysesPreserved();
    }
  }
};

} // namespace
} // namespace mlir::qco
