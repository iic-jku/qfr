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

/// A gate's action on the six Pauli eigenstates, up to global phase.
struct QubitStateTransition {
  using State = KnownQubitState;
  std::array<State, static_cast<size_t>(State::MinusI) + 1> images;
  // A +1 eigenvalue also preserves phase when the gate is controlled.
  State identity = State::Unknown;

  [[nodiscard]] State forward(State input) const {
    return images[static_cast<size_t>(input)];
  }
};

/// Get the tracked action of a single-qubit gate.
[[nodiscard]] inline const QubitStateTransition*
getQubitStateTransition(Operation* operation) {
  if (operation == nullptr) {
    return nullptr;
  }

  using enum KnownQubitState;
  // Columns give the images of Unknown, |0>, |1>, |+>, |->, |+i>, and |-i>.
  // A rotation through an arbitrary angle preserves the rays on its own axis.
  static constexpr QubitStateTransition PHASE(
      {Unknown, Zero, One, Unknown, Unknown, Unknown, Unknown}, Zero);
  using GateTable = llvm::SmallDenseMap<TypeID, QubitStateTransition, 32>;
  using Gate = GateTable::value_type;
  static const GateTable GATES{
      Gate(TypeID::get<HOp>(),
           {{Unknown, Plus, Minus, Zero, One, MinusI, PlusI}}),
      Gate(TypeID::get<XOp>(),
           {{Unknown, One, Zero, Plus, Minus, MinusI, PlusI}, Plus}),
      Gate(TypeID::get<YOp>(),
           {{Unknown, One, Zero, Minus, Plus, PlusI, MinusI}, PlusI}),
      Gate(TypeID::get<ZOp>(),
           {{Unknown, Zero, One, Minus, Plus, MinusI, PlusI}, Zero}),
      Gate(TypeID::get<SOp>(),
           {{Unknown, Zero, One, PlusI, MinusI, Minus, Plus}, Zero}),
      Gate(TypeID::get<SdgOp>(),
           {{Unknown, Zero, One, MinusI, PlusI, Plus, Minus}, Zero}),
      Gate(TypeID::get<SXOp>(),
           {{Unknown, MinusI, PlusI, Plus, Minus, Zero, One}, Plus}),
      Gate(TypeID::get<SXdgOp>(),
           {{Unknown, PlusI, MinusI, Plus, Minus, One, Zero}, Plus}),
      Gate(TypeID::get<IdOp>(),
           {{Unknown, Zero, One, Plus, Minus, PlusI, MinusI}}),
      Gate(TypeID::get<RXOp>(),
           {{Unknown, Unknown, Unknown, Plus, Minus, Unknown, Unknown}}),
      Gate(TypeID::get<RYOp>(),
           {{Unknown, Unknown, Unknown, Unknown, Unknown, PlusI, MinusI}}),
      Gate(TypeID::get<RZOp>(),
           {{Unknown, Zero, One, Unknown, Unknown, Unknown, Unknown}}),
      Gate(TypeID::get<TOp>(), PHASE),
      Gate(TypeID::get<TdgOp>(), PHASE),
      Gate(TypeID::get<POp>(), PHASE),
  };
  auto it = GATES.find(operation->getName().getTypeID());
  return it == GATES.end() ? nullptr : &it->second;
}

} // namespace mlir::qco
