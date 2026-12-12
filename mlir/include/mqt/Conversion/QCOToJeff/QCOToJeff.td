// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

include "mlir/Pass/PassBase.td"

def QCOToJeff : Pass<"qco-to-jeff", "mlir::ModuleOp"> {
  let summary = "Convert QCO operations to `jeff` operations";

  let description = [{
    This pass converts all operations from the QCO dialect to their equivalent operations in the `jeff` dialect.
    It ensures that the returned module is a valid `jeff` module that can be serialized.

    Defined single-block functions and their calls are preserved. Mutable
    classical-register arguments in helpers are not supported. Unitary calls
    inside quantum modifiers must be expanded with `unroll-modifiers` first.
    Each remaining modifier must contain one unitary using all body arguments
    in order. Canonicalize or unroll modifiers outside this normal form before
    conversion.

    The pass decomposes gates with more than 255 controls for binary export.
    It reports an error if an oversized control count remains or the
    decomposition is incompatible with the attached target.

    Fixed-size contiguous classical stack arrays become flat jeff arrays in
    row-major order. Views and copies are normalized before conversion;
    residual runtime safety assertions are rejected. Array lengths must fit
    signed i32. Output snapshots must preserve their rank and element width.
    Only rank-one arrays of 8-, 16-, 32-, or 64-bit integers and 64-bit
    floats round-trip as OpenQASM array results. Mutable array arguments in
    helpers remain unsupported.

    Each static qubit uses a `jeff.qubit_alloc` with its site ID stored as
    decimal text in `mqt.static_site` metadata. Module `mqt.layout` metadata preserves placement and routing.
  }];

  let dependentDialects = ["mlir::func::FuncDialect", "mlir::jeff::JeffDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::linalg::LinalgDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect", "mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect"];
}
