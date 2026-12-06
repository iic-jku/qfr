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
using Fact = std::pair<uint32_t, State>;
using Context = SmallVector<Fact>;

struct Edit {
  Operation* gate;
  // A known-one control can be removed while keeping the body.
  std::optional<uint32_t> enabledControl;
};

} // namespace

// Barriers preserve each input state. A SWAP exchanges the two states.
static Value getRoutedResult(OpOperand& use) {
  auto* op = use.getOwner();
  if (isa<BarrierOp>(op)) {
    return op->getResult(use.getOperandNumber());
  }
  if (isa<SWAPOp>(op)) {
    return op->getResult(1U - use.getOperandNumber());
  }
  return {};
}

// A callee with no state-dependent rewrite needs no call-site analysis.
static bool hasOpportunity(Value wire) {
  for (;;) {
    auto& use = *wire.use_begin();
    auto* gate = use.getOwner();
    if (auto ctrl = dyn_cast<CtrlOp>(gate)) {
      return use.getOperandNumber() < ctrl.getNumControls();
    }
    const auto* transition = getQubitStateTransition(gate);
    if (transition == nullptr) {
      if (auto result = getRoutedResult(use)) {
        wire = result;
        continue;
      }
      return isa<ResetOp>(gate);
    }
    if (transition->identity != State::Unknown) {
      return true;
    }
    wire = gate->getResult(0);
  }
}

// Stop at the first opportunity when testing an input state. Collect the
// complete edits only for a copy that will actually be used.
static bool findEdits(Value wire, State state,
                      DenseMap<Operation*, bool>& speculatable,
                      SmallVectorImpl<Edit>* edits = nullptr) {
  while (state != State::Unknown) {
    auto& use = *wire.use_begin();
    auto* gate = use.getOwner();
    std::optional<uint32_t> enabled;
    bool remove = false;
    if (auto ctrl = dyn_cast<CtrlOp>(gate)) {
      auto index = use.getOperandNumber();
      if (index >= ctrl.getNumControls() ||
          (state != State::Zero && state != State::One)) {
        break;
      }
      if (state == State::One) {
        enabled = index;
      } else {
        auto [it, inserted] = speculatable.try_emplace(gate);
        if (inserted) {
          it->second = isSpeculatable(ctrl);
        }
        remove = it->second;
      }
      wire = ctrl.getControlsOut()[index];
    } else if (isa<ResetOp>(gate)) {
      if (state != State::Zero) {
        break;
      }
      remove = true;
      wire = gate->getResult(0);
    } else if (const auto* transition = getQubitStateTransition(gate)) {
      remove = transition->identity == state;
      state = transition->forward(state);
      wire = gate->getResult(0);
    } else if (auto result = getRoutedResult(use)) {
      wire = result;
    } else {
      break;
    }
    if (remove || enabled) {
      if (edits == nullptr) {
        return true;
      }
      edits->push_back({gate, enabled});
    }
  }
  return false;
}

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
                               SymbolTable& symbols) {
  auto copy = callee.clone();
  copy.setPrivate();
  symbols.insert(copy);
  SmallVector<Edit> edits;
  DenseMap<Operation*, bool> speculatable;
  for (auto [index, state] : context) {
    findEdits(copy.getArgument(index), state, speculatable, &edits);
  }

  IRRewriter rewriter(copy.getContext());
  // A scalar gate has only one input. Several arguments can simplify the same
  // control, so combine those edits and give a disabled control precedence.
  llvm::MapVector<Operation*, llvm::SmallBitVector> pending;
  for (auto [gate, enabled] : edits) {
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

struct Candidate {
  BlockArgument argument;
  uint8_t tested = 0;
  uint8_t useful = 0;

  bool accepts(State state, DenseMap<Operation*, bool>& speculatable) {
    if (state == State::Unknown) {
      return false;
    }
    const auto bit = static_cast<uint8_t>(1U << static_cast<uint8_t>(state));
    if ((tested & bit) == 0) {
      tested |= bit;
      if (findEdits(argument, state, speculatable)) {
        useful |= bit;
      }
    }
    return (useful & bit) != 0;
  }
};

struct Callee {
  func::FuncOp function;
  SmallVector<Candidate> arguments;
  SmallVector<CallOpInterface> calls;

  void specializeCalls(CallerQubitStates& states, SymbolTable& symbols) {
    DenseMap<Operation*, bool> speculatable;
    SmallVector<std::pair<Context, func::FuncOp>, 2> copies;
    for (auto call : calls) {
      Context context;
      auto operands = call.getArgOperands();
      for (auto& arg : arguments) {
        auto index = arg.argument.getArgNumber();
        auto state = states.get(operands[index]);
        if (arg.accepts(state, speculatable)) {
          context.emplace_back(index, state);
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
    SmallVector<Candidate> arguments;
    for (auto arg : fn.getArguments()) {
      if (isa<QubitType>(arg.getType()) && hasOpportunity(arg)) {
        arguments.push_back({arg});
      }
    }
    if (!arguments.empty()) {
      callees.insert({fn.getSymNameAttr(), {fn, std::move(arguments), {}}});
    }
  }
  return callees;
}

static void collectForwardCalls(ModuleOp moduleOp, Callees& callees) {
  moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (op->getNumRegions() != 0 && op != moduleOp.getOperation()) {
      if (op->hasTrait<OpTrait::SymbolTable>() || isa<InvOp>(op)) {
        return WalkResult::skip();
      }
      if (auto power = dyn_cast<PowOp>(op);
          power && power.getExponentValue() != 1.) {
        return WalkResult::skip();
      }
    }
    if (isa<func::CallOp, CallOp>(op)) {
      auto call = cast<CallOpInterface>(op);
      auto name =
          cast<SymbolRefAttr>(call.getCallableForCallee()).getRootReference();
      if (auto* it = callees.find(name); it != callees.end()) {
        it->second.calls.push_back(call);
      }
    }
    return WalkResult::advance();
  });
}

namespace {

struct ContextSensitiveSpecialization final
    : impl::ContextSensitiveSpecializationBase<ContextSensitiveSpecialization> {
  using Base::Base;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto callees = findCallees(moduleOp);
    if (callees.empty()) {
      markAllAnalysesPreserved();
      return;
    }
    collectForwardCalls(moduleOp, callees);
    SymbolTable symbols(moduleOp);
    CallerQubitStates states;
    for (auto& entry : callees) {
      entry.second.specializeCalls(states, symbols);
    }
  }
};

} // namespace
} // namespace mlir::qco
