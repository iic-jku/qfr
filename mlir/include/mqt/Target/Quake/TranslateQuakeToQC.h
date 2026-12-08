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

#include "mlir/IR/OwningOpRef.h"

namespace llvm {
class SourceMgr;
}

namespace mlir {
class MLIRContext;
class ModuleOp;

namespace qc {

/// Translate a specialized CUDA-Q kernel to QC.
///
/// Read generic Quake MLIR assembly or bytecode from @p sourceMgr. Build QC in
/// @p context and report translation failures through its diagnostic engine.
[[nodiscard]] OwningOpRef<ModuleOp>
translateQuakeToQC(llvm::SourceMgr& sourceMgr, MLIRContext* context);

} // namespace qc
} // namespace mlir
