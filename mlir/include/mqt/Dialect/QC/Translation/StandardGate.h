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

#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace mlir {
class Location;
class OpBuilder;
class Operation;
class ValueRange;
} // namespace mlir

namespace mlir::qc {

/// A gate that frontends emit by name.
///
/// `qc.gphase` and each operation in `GateTable.def` have an enumerator named
/// after the operation class, so a new standard gate needs only its operation
/// and a table row.
enum class StandardGate : uint8_t {
  GPhase,
#define MQT_GATE(KEY, ...) KEY,
#include "mqt/Conversion/GateTable.def"
  // Frontend gates that lower to more than one QC operation.
  BuiltinU, ///< OpenQASM `U`, which `u` matches up to a global phase.
  CU,       ///< Controlled `u` with a phase on the control.
};

struct StandardGateDescriptor {
  StandardGate gate = StandardGate::GPhase;
  /// Name without the dialect prefix, which targets and frontends share.
  llvm::StringRef operationSymbol;
  /// QC operation name, or empty for a frontend gate.
  llvm::StringRef operationName;
  size_t parameterCount = 0;
  size_t controlCount = 0;
  size_t targetCount = 0;
};

/// Return the descriptor for a standard gate.
[[nodiscard]] const StandardGateDescriptor&
getStandardGateDescriptor(StandardGate gate);

/// Return the descriptor for an operation symbol, or null if none matches.
[[nodiscard]] const StandardGateDescriptor*
lookupStandardGateByOperationSymbol(llvm::StringRef symbol);

/// Return the standard gate that a QC operation applies, if any.
[[nodiscard]] std::optional<StandardGate> getStandardGate(Operation* op);

/// Return the canonical name of `base` with `numControls` added controls.
///
/// Use one `c` per control, for example `cx` and `ccx`, and `cu3` for a
/// controlled U. Return an empty string for more than two controls.
[[nodiscard]] std::string controlledGateName(llvm::StringRef base,
                                             size_t numControls);

/// Emit a standard gate with QC phase conventions and ordered controls first.
[[nodiscard]] LogicalResult emitStandardGate(OpBuilder& builder, Location loc,
                                             StandardGate gate,
                                             ValueRange parameters,
                                             ValueRange qubits);

} // namespace mlir::qc
