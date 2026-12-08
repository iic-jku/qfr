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

#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include <cstddef>
#include <tuple>
#include <variant>

namespace mlir {

class Block;
class Operation;

namespace qco {
class UnitaryOpInterface;
} /* namespace qco */

namespace qco::detail {

/// Replace a modifier while retaining the correspondence of its input wires.
void replacePermutedModifier(UnitaryOpInterface original,
                             UnitaryOpInterface replacement,
                             RewriterBase& rewriter);

/// Verify a QCO modifier body after nested operations have been verified.
[[nodiscard]] LogicalResult verifyModifierBody(Operation* modifierOp,
                                               Block& body);

/// Return the positions of the qubits that the body of a modifier uses.
///
/// Qubits are threaded through the body, so a qubit that the body only
/// yields back is not acted upon and can be dropped from the modifier.
[[nodiscard]] SmallVector<size_t> getUsedQubitIndices(Block& body);

/// Rebuild a modifier with only the qubits used by its body.
///
/// @param modifierOp The modifier to replace.
/// @param body The modifier body.
/// @param qubits The modifier qubits corresponding to the body arguments.
/// @param rebuild A callback that creates and returns the narrowed modifier.
/// @param rewriter The rewriter used to replace the modifier.
[[nodiscard]] LogicalResult
dropUnusedQubits(Operation* modifierOp, Block& body, ValueRange qubits,
                 function_ref<Operation*(ValueRange, ArrayRef<size_t>)> rebuild,
                 RewriterBase& rewriter);

/// Inline @p body into the modifier currently being built, dropping the
/// qubits it does not use, and return the qubits it yields for the others.
///
/// The block arguments of unused qubits are only yielded, and those
/// yields are dropped, so they are replaced with the qubits of the original
/// modifier.
[[nodiscard]] SmallVector<Value>
inlineNarrowedBody(Block& body, ValueRange qubits, ArrayRef<size_t> used,
                   ValueRange args, RewriterBase& rewriter);

/// Replace used positions in @p inputs with @p narrowedResults.
[[nodiscard]] SmallVector<Value>
restoreUnusedQubits(ValueRange inputs, ArrayRef<size_t> used,
                    ValueRange narrowedResults);

/// The QCO operations and accessors that the shared modifier patterns use.
struct PatternOps {
  using PowOp = qco::PowOp;
  using InvOp = qco::InvOp;
  using UnitaryOpInterface = qco::UnitaryOpInterface;
  using GPhaseOp = qco::GPhaseOp;
  using IdOp = qco::IdOp;
  using BarrierOp = qco::BarrierOp;
  using XOp = qco::XOp;
  using YOp = qco::YOp;
  using ZOp = qco::ZOp;
  using HOp = qco::HOp;
  using SOp = qco::SOp;
  using SdgOp = qco::SdgOp;
  using TOp = qco::TOp;
  using TdgOp = qco::TdgOp;
  using SXOp = qco::SXOp;
  using SXdgOp = qco::SXdgOp;
  using RXOp = qco::RXOp;
  using RYOp = qco::RYOp;
  using RZOp = qco::RZOp;
  using POp = qco::POp;
  using ROp = qco::ROp;
  using UOp = qco::UOp;
  using U2Op = qco::U2Op;
  using ECROp = qco::ECROp;
  using RCCXOp = qco::RCCXOp;
  using SWAPOp = qco::SWAPOp;
  using iSWAPOp = qco::iSWAPOp;
  using RXXOp = qco::RXXOp;
  using RYYOp = qco::RYYOp;
  using RZXOp = qco::RZXOp;
  using RZZOp = qco::RZZOp;
  using XXPlusYYOp = qco::XXPlusYYOp;
  using XXMinusYYOp = qco::XXMinusYYOp;

  /// Return the i-th target qubit operand of @p gate.
  static Value getTarget(UnitaryOpInterface gate, const size_t i) {
    return gate.getInputTarget(i);
  }

  /// Return the qubit operands of the modifier @p op.
  static OperandRange getQubits(UnitaryOpInterface op) {
    return op.getInputQubits();
  }

  /// Create a power modifier with the body that @p bodyBuilder builds.
  static PowOp
  createPow(OpBuilder& builder, Location loc, ValueRange qubits,
            const std::variant<double, Value>& exponent,
            function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
    return PowOp::create(builder, loc, qubits, exponent, bodyBuilder);
  }

  /// Create an inverse modifier with the body that @p bodyBuilder builds.
  static InvOp
  createInv(OpBuilder& builder, Location loc, ValueRange qubits,
            function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
    return InvOp::create(builder, loc, qubits, bodyBuilder);
  }

  /// Replace @p op by a modifier on a permutation of its qubits.
  static void replacePermuted(UnitaryOpInterface op,
                              UnitaryOpInterface replacement,
                              RewriterBase& rewriter) {
    replacePermutedModifier(op, replacement, rewriter);
  }
};

} // namespace qco::detail

} // namespace mlir
