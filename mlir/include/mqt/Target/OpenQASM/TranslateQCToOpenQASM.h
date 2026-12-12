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

#include "mqt/Compiler/ProgramFormat.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"

#include <string>

namespace llvm {
class raw_ostream;
} // namespace llvm

namespace mlir {
class ModuleOp;

namespace qc {

#define GEN_PASS_DECL
#include "mqt/Target/OpenQASM/Passes.h.inc" // IWYU pragma: export

#define GEN_PASS_REGISTRATION
#include "mqt/Target/OpenQASM/Passes.h.inc" // IWYU pragma: export

/// Write OpenQASM 2 or 3 from a prepared QC module.
///
/// The module must satisfy the QC program invariants, including a defined
/// `mqt.entry_point`. Emission borrows the module. An attached `mqt.target_env`
/// selects native gate names, alias phase corrections, and payload limits.
/// OpenQASM 3 can retain supported classical subroutines and borrowed array
/// parameters alongside gate definitions. The output stream receives text only
/// after emission succeeds.
[[nodiscard]] LogicalResult emitOpenQASM(ModuleOp moduleOp,
                                         ProgramFormat format,
                                         llvm::raw_ostream& output);

/// Return the source for a prepared QC module.
[[nodiscard]] FailureOr<std::string> emitOpenQASM(ModuleOp moduleOp,
                                                  ProgramFormat format);

} // namespace qc
} // namespace mlir
