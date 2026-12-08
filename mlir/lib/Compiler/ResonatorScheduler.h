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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir::resonator {

struct Gate {
  uint64_t a;
  std::optional<uint64_t> b; ///< Second site of a virtual CZ, if present.
};

/// Visit the gates in execution order on one shared resonator.
///
/// The callback receives the input index and the site whose state occupies
/// the resonator during the gate, if any.
/// Both endpoints of each CZ must be valid residents. One-qubit gates retain
/// their order relative to every gate touching their site. The caller must
/// restore an idle bus at the end.
///
/// Based on Algorithms 1 and 2 of Hopf, Burgholzer, and Wille, “Quantum
/// Circuit Compilation for Superconducting Bus-Resonator Architectures,”
/// DATE 2026, https://doi.org/10.23919/DATE69613.2026.11539523.
void forEachScheduledGate(
    ArrayRef<Gate> gates,
    function_ref<void(size_t, std::optional<uint64_t>)> visit);

} // namespace mlir::resonator
