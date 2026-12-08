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

#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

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

namespace qc::detail {

/// Verify the operations and SSA captures in a QC modifier body.
[[nodiscard]] LogicalResult verifyModifierBody(Operation* modifierOp,
                                               Block& body);

/// Return the positions of modifier qubits used by @p body.
[[nodiscard]] SmallVector<size_t> getUsedQubitIndices(Block& body);

/// Rebuild a modifier with only the qubits used by its body.
///
/// @param modifierOp The modifier to replace.
/// @param body The modifier body.
/// @param qubits The modifier qubits corresponding to the body arguments.
/// @param rebuild A callback that creates the narrowed modifier.
/// @param rewriter The rewriter used to replace the modifier.
[[nodiscard]] LogicalResult
dropUnusedQubits(Operation* modifierOp, Block& body, ValueRange qubits,
                 function_ref<void(ValueRange, ArrayRef<size_t>)> rebuild,
                 RewriterBase& rewriter);

/// Inline @p body into the modifier currently being built, dropping the
/// qubits that the body does not use.
///
/// The block arguments of unused qubits have no uses, so they are
/// replaced with the corresponding qubit of the original modifier.
void inlineNarrowedBody(Block& body, ValueRange qubits, ArrayRef<size_t> used,
                        ValueRange args, RewriterBase& rewriter);

/// The QC operations and accessors that the shared modifier patterns use.
struct PatternOps {
  using PowOp = qc::PowOp;
  using InvOp = qc::InvOp;
  using UnitaryOpInterface = qc::UnitaryOpInterface;
  using GPhaseOp = qc::GPhaseOp;
  using IdOp = qc::IdOp;
  using BarrierOp = qc::BarrierOp;
  using XOp = qc::XOp;
  using YOp = qc::YOp;
  using ZOp = qc::ZOp;
  using HOp = qc::HOp;
  using SOp = qc::SOp;
  using SdgOp = qc::SdgOp;
  using TOp = qc::TOp;
  using TdgOp = qc::TdgOp;
  using SXOp = qc::SXOp;
  using SXdgOp = qc::SXdgOp;
  using RXOp = qc::RXOp;
  using RYOp = qc::RYOp;
  using RZOp = qc::RZOp;
  using POp = qc::POp;
  using ROp = qc::ROp;
  using UOp = qc::UOp;
  using U2Op = qc::U2Op;
  using ECROp = qc::ECROp;
  using RCCXOp = qc::RCCXOp;
  using SWAPOp = qc::SWAPOp;
  using iSWAPOp = qc::iSWAPOp;
  using RXXOp = qc::RXXOp;
  using RYYOp = qc::RYYOp;
  using RZXOp = qc::RZXOp;
  using RZZOp = qc::RZZOp;
  using XXPlusYYOp = qc::XXPlusYYOp;
  using XXMinusYYOp = qc::XXMinusYYOp;
  using DCXOp = qc::DCXOp;

  /// Return the i-th target qubit operand of @p gate.
  static Value getTarget(UnitaryOpInterface gate, const size_t i) {
    return gate.getTarget(i);
  }

  /// Return the qubit operands of the modifier @p op.
  static OperandRange getQubits(UnitaryOpInterface op) {
    return op.getQubits();
  }

  /// Create a power modifier with the body that @p bodyBuilder builds.
  static PowOp
  createPow(OpBuilder& builder, Location loc, ValueRange qubits,
            const std::variant<double, Value>& exponent,
            function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
    return PowOp::create(builder, loc, exponent, qubits, [&](ValueRange args) {
      std::ignore = bodyBuilder(args);
    });
  }

  /// Create an inverse modifier with the body that @p bodyBuilder builds.
  static InvOp
  createInv(OpBuilder& builder, Location loc, ValueRange qubits,
            function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
    return InvOp::create(builder, loc, qubits, [&](ValueRange args) {
      std::ignore = bodyBuilder(args);
    });
  }

  /// Replace @p op by a modifier on a permutation of its qubits.
  static void replacePermuted(Operation* op, Operation* replacement,
                              RewriterBase& rewriter) {
    rewriter.replaceOp(op, replacement);
  }
};

} // namespace qc::detail

} // namespace mlir
