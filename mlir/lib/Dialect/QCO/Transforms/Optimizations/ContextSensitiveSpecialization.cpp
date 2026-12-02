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
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"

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

static Operation* findRedundantGate(Value qubit, State state) {
  if (!qubit.hasOneUse()) {
    return nullptr;
  }
  auto* user = *qubit.user_begin();
  if (state == State::Plus) {
    return isa<XOp>(user) ? user : nullptr;
  }
  if (state != State::Zero) {
    return nullptr;
  }
  if (auto control = dyn_cast<CtrlOp>(user)) {
    // CtrlOp uses positive controls. Its classical body computations still
    // execute eagerly, so dropping the body requires speculatability.
    return llvm::is_contained(control.getControlsIn(), qubit) &&
                   isSpeculatable(control)
               ? user
               : nullptr;
  }
  // These gates preserve |0> including its phase. An RZ can change the phase.
  return isa<IdOp, ZOp, SOp, SdgOp, TOp, TdgOp, POp, ResetOp>(user) ? user
                                                                    : nullptr;
}

static void simplifyBody(func::FuncOp function, const Context& context,
                         IRRewriter& rewriter) {
  for (auto [argument, state] : context) {
    auto qubit = function.getArgument(argument);
    while (auto* gate = findRedundantGate(qubit, state)) {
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
    llvm::MapVector<Operation*, SmallVector<func::CallOp>> sites;
    moduleOp.walk([&](func::CallOp call) {
      auto callee = tables.lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (callee && !callee.isExternal() && callee->getParentOp() == moduleOp &&
          call->getParentOfType<ModuleOp>() == moduleOp &&
          !mqt::isEntryPoint(callee)) {
        sites[callee].push_back(call);
      }
    });

    IRRewriter rewriter(moduleOp.getContext());
    for (auto& [original, calls] : sites) {
      auto callee = cast<func::FuncOp>(original);
      // A standalone fragment can contain static qubits in a callee.
      if (callee.walk([](StaticOp) { return WalkResult::interrupt(); })
              .wasInterrupted()) {
        continue;
      }
      SmallVector<std::pair<Context, func::FuncOp>, 2> copies;
      for (auto call : calls) {
        Context context;
        for (auto [index, operand] : llvm::enumerate(call.getArgOperands())) {
          auto state = knownState(operand);
          if (findRedundantGate(callee.getArgument(index), state) != nullptr) {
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
          auto specialized = callee.clone();
          specialized.setPrivate();
          symbols.insert(specialized);
          simplifyBody(specialized, context, rewriter);
          copies.emplace_back(std::move(context), specialized);
          copy = std::prev(copies.end());
        }
        call.setCallee(copy->second.getName());
      }
    }
  }
};

} // namespace
} // namespace mlir::qco
