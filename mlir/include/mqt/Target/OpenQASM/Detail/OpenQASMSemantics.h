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

#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"
#include "mqt/Target/OpenQASM/Frontend.h"

#include "llvm/Support/SourceMgr.h"

#include <cstdint>

namespace mlir::openqasm::frontend::detail {

/// A nonempty array selection along one dimension. A scalar selects one
/// element.
struct StaticArraySlice {
  int64_t offset;
  int64_t size;
  int64_t stride;
};

/// Return true if the bounds or the strides prove the selections disjoint.
[[nodiscard]] bool areDisjoint(StaticArraySlice lhs, StaticArraySlice rhs);

[[nodiscard]] AnalysisResult
analyzeSyntaxProgram(const SyntaxProgram& syntax,
                     const llvm::SourceMgr& sources, GatePolicy gatePolicy);

[[nodiscard]] SourceLocation sourceLocation(const llvm::SourceMgr& sources,
                                            llvm::SMLoc location);

} // namespace mlir::openqasm::frontend::detail
