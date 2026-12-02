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
  if (isa_and_nonnull<AllocOp, ResetOp>(qubit.getDefiningOp())) {
    return State::Zero;
  }
  if (auto h = qubit.getDefiningOp<HOp>();
      h && isa_and_nonnull<AllocOp, ResetOp>(h.getOperand().getDefiningOp())) {
    return State::Plus;
  }
  return State::Unknown;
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
    auto qubit = function.getArgument(argument);
    while (getRedundantState(qubit, speculatable) == state) {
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
        auto state = getRedundantState(argument, speculatable);
        if (state != State::Unknown) {
          candidates.emplace_back(index, state);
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
