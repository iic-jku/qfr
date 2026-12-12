// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MQT_TARGET_OPENQASM_PASSES_TD
#define MQT_TARGET_OPENQASM_PASSES_TD

include "mlir/Pass/PassBase.td"

def PrepareOpenQASMExport
    : Pass<"mqt-prepare-openqasm-export", "mlir::ModuleOp"> {
  let summary = "Inline helper functions and fold array views for OpenQASM";
  let description = [{
    OpenQASM 3 keeps supported gate and classical subroutine definitions.
    It inlines calls when it cannot prove that array arguments are initialized
    and that each mutable argument is disjoint from the other arguments.
    OpenQASM 2 inlines every defined function. Both versions fold array views
    into accesses to the underlying storage and preserve global phases.
    OpenQASM 3 also promotes classical memory exposed by inlining.
  }];
  let dependentDialects = ["mlir::affine::AffineDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::cbit::CBitDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect"];
  let options = [Option<"openqasm2", "openqasm2", "bool", "false",
                        "Prepare for OpenQASM 2 instead of OpenQASM 3">];
}

#endif // MQT_TARGET_OPENQASM_PASSES_TD
