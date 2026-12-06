/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/IR/Operation.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/DenseMap.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace mlir::qco {

/// Pauli eigenstates, ignoring global phase.
enum class KnownQubitState : uint8_t {
  Unknown,
  Zero,
  One,
  Plus,
  Minus,
  PlusI,
  MinusI,
};

using QubitStateMap =
    std::array<KnownQubitState,
               static_cast<size_t>(KnownQubitState::MinusI) + 1>;

inline constexpr QubitStateMap ALL_STATES{
    KnownQubitState::Unknown, KnownQubitState::Zero,  KnownQubitState::One,
    KnownQubitState::Plus,    KnownQubitState::Minus, KnownQubitState::PlusI,
    KnownQubitState::MinusI,
};

[[nodiscard]] inline QubitStateMap compose(QubitStateMap states,
                                           const QubitStateMap& predecessors) {
  for (auto& state : states) {
    state = predecessors[static_cast<size_t>(state)];
  }
  return states;
}

/// Input states that yield the positive Z, X and Y eigenstates. A unitary
/// maps the orthogonal input on each axis to the orthogonal output.
struct QubitStateTransition {
  using State = KnownQubitState;
  constexpr QubitStateTransition(State z, State x, State y,
                                 State fixed = State::Unknown)
      : inputs{State::Unknown, z, opposite(z), x, opposite(x), y, opposite(y)},
        identity(fixed) {}

  QubitStateMap inputs;
  // A +1 eigenvalue also preserves phase under coherent control.
  State identity;

private:
  static constexpr State opposite(State state) {
    using enum KnownQubitState;
    constexpr QubitStateMap oppositeStates{
        Unknown, One, Zero, Minus, Plus, MinusI, PlusI,
    };
    return oppositeStates[static_cast<size_t>(state)];
  }
};

[[nodiscard]] inline const QubitStateTransition*
getQubitStateTransition(Operation* operation) {
  if (operation == nullptr) {
    return nullptr;
  }
  using enum KnownQubitState;
  // A rotation through an arbitrary angle preserves the rays on its own axis.
  static constexpr QubitStateTransition PHASE{Zero, Unknown, Unknown, Zero};
  using GateTable = llvm::SmallDenseMap<TypeID, QubitStateTransition, 32>;
  static const GateTable GATES{
      {TypeID::get<HOp>(), {Plus, Zero, MinusI}},
      {TypeID::get<XOp>(), {One, Plus, MinusI, Plus}},
      {TypeID::get<YOp>(), {One, Minus, PlusI, PlusI}},
      {TypeID::get<ZOp>(), {Zero, Minus, MinusI, Zero}},
      {TypeID::get<SOp>(), {Zero, MinusI, Plus, Zero}},
      {TypeID::get<SdgOp>(), {Zero, PlusI, Minus, Zero}},
      {TypeID::get<SXOp>(), {PlusI, Plus, One, Plus}},
      {TypeID::get<SXdgOp>(), {MinusI, Plus, Zero, Plus}},
      {TypeID::get<IdOp>(), {Zero, Plus, PlusI}},
      {TypeID::get<RXOp>(), {Unknown, Plus, Unknown}},
      {TypeID::get<RYOp>(), {Unknown, Unknown, PlusI}},
      {TypeID::get<RZOp>(), {Zero, Unknown, Unknown}},
      {TypeID::get<TOp>(), PHASE},
      {TypeID::get<TdgOp>(), PHASE},
      {TypeID::get<POp>(), PHASE},
  };
  auto it = GATES.find(operation->getName().getTypeID());
  return it == GATES.end() ? nullptr : &it->second;
}

} // namespace mlir::qco
