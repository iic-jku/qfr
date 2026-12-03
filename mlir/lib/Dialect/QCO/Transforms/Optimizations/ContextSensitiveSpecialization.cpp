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
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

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

#include <cstdint>
#include <iterator>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_CONTEXTSENSITIVESPECIALIZATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

enum class State : uint8_t { Unknown, Zero, Plus };
using Context = SmallVector<std::pair<unsigned, State>>;
} // namespace

static State knownState(Value qubit) {
  bool plus = false;
  while (auto h = qubit.getDefiningOp<HOp>()) {
    plus = !plus;
    qubit = h.getOperand();
  }
  if (isa_and_nonnull<AllocOp, ResetOp>(qubit.getDefiningOp())) {
    return plus ? State::Plus : State::Zero;
  }
  return State::Unknown;
}

// A Hadamard exchanges the two known states. Keep the gate and follow its wire.
static bool followHadamards(Value& wire) {
  bool swapped = false;
  while (wire.hasOneUse()) {
    auto h = dyn_cast<HOp>(*wire.user_begin());
    if (!h) {
      break;
    }
    swapped = !swapped;
    wire = h.getResult();
  }
  return swapped;
}

static State swapBasis(State known) {
  return known == State::Zero ? State::Plus : State::Zero;
}

static State getRedundantState(Value qubit,
                               DenseMap<Operation*, bool>& speculatable) {
  if (!qubit.hasOneUse()) {
    return State::Unknown;
  }
  auto& use = *qubit.use_begin();
  auto* user = use.getOwner();
  if (isa<XOp>(user)) {
    return State::Plus;
  }
  if (auto control = dyn_cast<CtrlOp>(user)) {
    // Controls are the leading operand segment. Each control in |0> disables
    // the same body, whose eager computations must be safe to drop.
    if (use.getOperandNumber() < control.getNumControls()) {
      auto [it, inserted] = speculatable.try_emplace(user);
      if (inserted) {
        it->second = isSpeculatable(control);
      }
      if (it->second) {
        return State::Zero;
      }
    }
  }
  // These gates preserve |0> including its phase. An RZ can change the phase.
  return isa<IdOp, ZOp, SOp, SdgOp, TOp, TdgOp, POp, ResetOp>(user)
             ? State::Zero
             : State::Unknown;
}

static void simplifyBody(func::FuncOp function, const Context& context,
                         IRRewriter& rewriter) {
  DenseMap<Operation*, bool> speculatable;
  for (auto [argument, state] : context) {
    Value qubit = function.getArgument(argument);
    for (;;) {
      if (followHadamards(qubit)) {
        state = swapBasis(state);
      }
      if (getRedundantState(qubit, speculatable) != state) {
        break;
      }
      auto* gate = *qubit.user_begin();
      if (auto reset = dyn_cast<ResetOp>(gate)) {
        rewriter.replaceOp(reset, reset.getQubitIn());
      } else {
        rewriter.replaceOp(gate,
                           cast<UnitaryOpInterface>(gate).getInputQubits());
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
    SymbolTableCollection tables;
    auto& symbols = tables.getSymbolTable(moduleOp);

    // Snapshot the original calls. Calls inside generated bodies get the
    // benefit of downstream passes without growing this pass's clone budget.
    llvm::MapVector<Operation*, SmallVector<CallOpInterface>> sites;
    moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
      // State at the input of an inverse or power is not the state at the
      // start of the forward callee. Leave modifier bodies intact.
      if (op->getNumRegions() != 0 && ((op != moduleOp.getOperation() &&
                                        op->hasTrait<OpTrait::SymbolTable>()) ||
                                       isa<CtrlOp, InvOp, PowOp>(op))) {
        return WalkResult::skip();
      }
      if (!isa<func::CallOp, CallOp>(op)) {
        return WalkResult::advance();
      }
      auto call = cast<CallOpInterface>(op);
      auto callee =
          dyn_cast_or_null<func::FuncOp>(call.resolveCallableInTable(&tables));
      if (callee && !callee.isExternal() && callee->getParentOp() == moduleOp &&
          !mqt::isEntryPoint(callee)) {
        sites[callee].push_back(call);
      }
      return WalkResult::advance();
    });

    IRRewriter rewriter(moduleOp.getContext());
    for (auto& [original, calls] : sites) {
      auto callee = cast<func::FuncOp>(original);
      Context candidates;
      DenseMap<Operation*, bool> speculatable;
      for (auto [index, argument] : llvm::enumerate(callee.getArguments())) {
        Value wire = argument;
        const bool swapped = followHadamards(wire);
        auto state = getRedundantState(wire, speculatable);
        if (state != State::Unknown) {
          candidates.emplace_back(index, swapped ? swapBasis(state) : state);
        }
      }
      if (candidates.empty()) {
        continue;
      }

      SmallVector<std::pair<Context, func::FuncOp>, 2> copies;
      for (auto call : calls) {
        auto operands = call.getArgOperands();
        Context context;
        for (auto [index, state] : candidates) {
          if (knownState(operands[index]) == state) {
            context.emplace_back(index, state);
          }
        }
        if (context.empty()) {
          continue;
        }
        auto* copy = llvm::find_if(
            copies, [&](const auto& entry) { return entry.first == context; });
        if (copy == copies.end()) {
          if (copies.size() == 2) {
            continue;
          }
          // A standalone fragment can contain static qubits in a callee.
          if (copies.empty() &&
              callee.walk([](StaticOp) { return WalkResult::interrupt(); })
                  .wasInterrupted()) {
            break;
          }
          auto specialized = callee.clone();
          specialized.setPrivate();
          symbols.insert(specialized);
          simplifyBody(specialized, context, rewriter);
          copies.emplace_back(std::move(context), specialized);
          copy = std::prev(copies.end());
        }
        call.setCalleeFromCallable(
            FlatSymbolRefAttr::get(copy->second.getSymNameAttr()));
      }
    }
  }
};

} // namespace
} // namespace mlir::qco
