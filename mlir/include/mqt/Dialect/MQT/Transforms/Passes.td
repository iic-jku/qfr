// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_MQT_TRANSFORMS_PASSES_TD
#define MLIR_DIALECT_MQT_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def RemoveUnusedQubits : Pass<"remove-unused-qubits", "mlir::ModuleOp"> {
  let summary = "Remove unused quantum allocation and release pairs";
  let description = [{
    Removes unused QC and QCO qubits and QTensor registers. Gate-set targets
    retain their program qubits. Run after canonicalization and before device
    placement to avoid counting idle allocations against device capacity.
    Register shrinking is handled by the corresponding QC and QTensor passes.
  }];
}

def LowerQuantumModifiers : Pass<"lower-quantum-modifiers"> {
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::math::MathDialect", "mlir::qc::QCDialect",
                           "mlir::qco::QCODialect"];
  let summary = "Lower quantum modifiers to supported gate forms";
  let description = [{
    Lowers nested controls, inverses and supported powers, preserving controlled
    relative phase and folding generated arithmetic. Fixed single-qubit gates
    in QC and QCO support runtime powers. For fractional powers of constant
    rotations, the pass reduces the angle modulo 4π (2π for `p` and `gphase`)
    before scaling it. An angle at half the period stays on the branch cut
    and is left unchanged.
    Unsupported powers remain for the consuming conversion to diagnose.

    Run after inlining and modifier unrolling to prepare gates for conversion.
    Adjacent-gate optimization and CFG cleanup are separate passes.
  }];
}

def SimplifyQuantum : Pass<"simplify-quantum"> {
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::math::MathDialect", "mlir::qc::QCDialect",
                           "mlir::qco::QCODialect"];
  let summary = "Simplify quantum gates and modifiers";
  let description = [{
    Eliminates identity gates, cancels inverse pairs, combines rotations and
    specializes gates and modifiers in QC or QCO programs. Generated arithmetic
    is folded. Rotation elimination uses an absolute parameter tolerance of
    1e-15, not a circuit error bound. If a QCO module targets a device or gate
    set without a common synthesis entangler, the pass merges adjacent native
    two-qubit rotations only when they cancel or the target supports their sum.

    Use this pass when the gate sequence may change. Use canonicalization for
    classical and structural cleanup. CFG simplification is separate.
  }];
}

def LegalizeControlFlow : Pass<"legalize-control-flow", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::mqt::MQTDialect",
                           "mlir::scf::SCFDialect"];
  let summary = "Adapt SCF control flow to the selected execution format";
  let description = [{
    Uses an explicit `payload-spec` attribute when set, otherwise reads
    `mqt.target_env`. Retains covered SCF branches and loops, lowers unsupported
    index switches to nested forward branches when possible, and rejects
    unsupported residual control flow. Loop bounds and steps must be literal
    constants when the execution format requires a known trip count. Switch expansion
    respects the forward-branching depth limit and a maximum generated nesting
    depth of 256.

    Run after constant propagation and cleanup. For QCO programs, use
    `legalize-qco-control-flow`, which also checks quantum state and handles
    QCO branches.
  }];
  let options = [Option<
      "payloadSpec", "payload-spec", "std::string", "\"\"",
      "Explicit #mqt.payload_spec; defaults to mqt.target_env.">];
}

def PromoteClassicalMemory
    : Pass<"promote-classical-memory", "mlir::ModuleOp"> {
  let summary = "Promote local classical memory to SSA values";
  let description = [{
    Folds access indices, splits local allocations with SROA, and promotes
    supported loads and stores with Mem2Reg. Local CBit registers support up to
    256 bits with static accesses. Packed reads support up to 64 bits; wider
    reads are expanded at their snapshot point when all reads of the register
    feed constant comparisons. Escaping registers retain storage.

    Modules without promotable or destructurable allocations are left unchanged.
    Run again after static loop expansion to expose constant-index accesses.
  }];
}

def SimplifyClassicalControl
    : Pass<"simplify-classical-control", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::arith::ArithDialect"];
  let summary = "Propagate known QCO branch conditions";
  let description = [{
    Within each QCO if branch, replaces uses of its condition with the known
    boolean value. A following canonicalizer folds the exposed expressions and
    static branches. Run after inlining and again after static loop unrolling.
  }];
}

def NormalizeGlobalPhases : Pass<"normalize-global-phases", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::math::MathDialect", "mlir::qc::QCDialect",
                           "mlir::qco::QCODialect"];
  let options = [Option<"dropEntryPhase", "drop-entry-phase", "bool", "false",
                        "Discard the global phase of the program entry point">];
  let summary = "Normalize scoped QC and QCO global phases";
  let description = [{
    Combines direct `qc.gphase` and `qco.gphase` operations into at most one
    operation per basic block, placed at the last phase contribution.
    Nested regions are normalized independently, except power subtrees, which
    remain unchanged: phase rounding can be amplified by a large exponent.

    A normalized phase is moved out of `inv`, negating its angle. A phase in a
    `ctrl` body becomes a relative phase on the control register: `p` for one
    control or a smaller controlled `p` for multiple controls. Eager classical
    computations in verified modifier bodies move once, in source order, before
    the outermost enclosing `inv` or `ctrl`.

    Constant sums retain their rounding residual until reduction modulo 2π.
    The pass balances the symbolic terms and reduces their sum with
    `2 * atan(tan(angle / 2))` before adding the constant offset.
    Function, CFG, structured-control-flow, and unknown region boundaries are
    preserved. With `drop-entry-phase`, the phase of the marked entry point
    is discarded.
  }];
}

def UnrollModifiers : Pass<"unroll-modifiers", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qc::QCDialect", "mlir::qco::QCODialect"];
  let summary = "Unroll multi-operation modifiers into single-operation ones";
  let description = [{
    Expands unitary function calls inside quantum modifiers and normalizes
    exposed global phases before splitting modifiers. Calls outside modifiers
    remain reusable. Functions marked `no_inline` remain calls.

    Splits `ctrl` and `inv` modifiers whose body holds more than one unitary
    operation into a sequence of modifiers that each hold a single operation.
    For `inv`, the order of the operations is reversed. Classical operations of
    the body are moved in front of the new modifiers.

    A `pow` modifier is only unrolled if its exponent is a compile-time known
    integer and its operations act on disjoint qubits. Otherwise, `pow(r) { a;
    b }` is generally not equivalent to `pow(r) { a }; pow(r) { b }`: the
    operations do not commute if they share a qubit, and for a non-integer
    exponent, the principal branch of the matrix power does not distribute over
    them. Modifiers nested in a `pow` body are unrolled either way.

    If a modifier cannot be unrolled, the modifier is left untouched. Such
    modifiers are skipped silently.
  }];
}

#endif // MLIR_DIALECT_MQT_TRANSFORMS_PASSES_TD
