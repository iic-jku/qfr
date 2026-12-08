// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

include "mlir/Pass/PassBase.td"

def QCToQCO : Pass<"qc-to-qco", "mlir::ModuleOp"> {
  let summary = "Convert QC dialect to QCO dialect.";

  let description = [{
    Convert QC references to linear QCO values and thread their current state
    through gates, functions and structured control flow. Helpers and SCF
    regions can allocate scratch qubits and registers and release them in the
    same block. Allocations in the program entry block can live until the
    program ends. Reference buffers that group existing qubits must be in a
    function's entry block. Control flow with block successors is unsupported.

    Private helpers may borrow fixed-size rank-one qubit memrefs with identity
    layout and default memory space. These become qubit tensors. Each updated
    qubit or register argument becomes an additional result in argument order.
    A register passed as a tensor to a call or region must be complete.
    A helper cannot consume a borrowed register or return it explicitly.

    Each loaded reference denotes a stable slot, including across helper calls.
    Constant-index accesses can keep qubits in scalar SSA form. Structured
    control flow can carry individual slots when their indices are statically
    in bounds. Dynamic accesses and whole-register uses require the complete
    tensor. A store may initialize a slot in a reference buffer or write the
    same reference back to its slot. Entry-block
    reference buffers become tensors of distinct physical qubits or, in
    [gate-set synthesis](target_compilation.md#gate-set-synthesis), program
    qubits. Static qubit references are hoisted and coalesced as needed.

    Indices must be in bounds and simultaneous operands must be disjoint.
    The pass diagnoses known violations without inserting runtime checks.
    See the [quantum resource rules](index.md#quantum-resource-rules).
  }];

  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect"];
}
