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

#include "mqt/Compiler/Target.h"

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/Support/Threading.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace mlir {
class OpPassManager;
} // namespace mlir

namespace mlir::qco {

#define GEN_PASS_DECL
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc" // IWYU pragma: export

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc" // IWYU pragma: export

/// Combine controls without changing target-native operations or their bodies.
[[nodiscard]] std::unique_ptr<Pass>
createCombineControlledGates(const CompilerTarget& target);

/// Fuse single-qubit runs in the native basis without assigning physical sites.
[[nodiscard]] std::unique_ptr<Pass>
createFuseSingleQubitUnitaryRuns(const CompilerTarget& target);

/// Fuse before placement only when both IR and native two-qubit counts shrink.
///
/// Native support is checked without assigning physical sites.
[[nodiscard]] std::unique_ptr<Pass>
createFuseTwoQubitGates(const CompilerTarget& target);

/// Create multi-controlled decomposition for one compiler target.
///
/// Supported operations remain native on all-to-all targets and on static
/// programs. Other operations use the target-independent decomposition.
[[nodiscard]] std::unique_ptr<Pass>
createDecomposeMultiControlled(const CompilerTarget& target,
                               uint64_t minQubits = 3);

namespace detail {
/// Results for a temporary routing copy. Standalone mapping can count the
/// selected recipes directly. A lower bound can stop either finalist once it
/// loses to the other route, keeping the projected winner on ties.
struct RoutingScore {
  std::optional<size_t> count = std::nullopt;
  std::optional<size_t> estimate = std::nullopt;
  bool winsTies = false;
  std::optional<size_t> lowerBound = std::nullopt;

  [[nodiscard]] bool cannotWin(size_t minimum, size_t other) const {
    return minimum > other || (minimum == other && !winsTies);
  }
};

void populateNativeSynthesis(OpPassManager& pm, bool forTargetCompilation,
                             RoutingScore* score = nullptr);

/// Score mapped finalists with the synthesis pipeline used by target
/// compilation.
[[nodiscard]] std::unique_ptr<Pass>
createMappingForTargetCompilation(const MappingPassOptions& options);
} // namespace detail

/// Normalize placed QCO, synthesize native gates, and verify target support.
///
/// Requires a valid target environment and placed qubits.
void populateTargetNativeSynthesisPipeline(OpPassManager& pm);

} // namespace mlir::qco
