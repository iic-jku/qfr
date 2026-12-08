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

#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/TargetEnvironment.h"

#include <memory>

namespace mlir {

class OpPassManager;
class Pass;

/// Register target compilation passes for textual pipelines.
///
/// `mqt-compile-for-target` compiles for the attached environment in one pass.
/// Preparation uses the attached target environment, records source wire order,
/// and performs structural cleanup. Finalization synthesizes and verifies
/// native operations, then drops the optional routing target. Resonator CZ
/// lowering uses the physical target after conversion to QC.
void registerTargetCompilationPasses();

/// Populate the canonical compiler-target pipeline.
///
/// Inlines reusable functions, decomposes supported multi-controlled gates,
/// maps device targets to their topology, fuses blocks in the target basis,
/// synthesizes native operations, performs a final local cleanup, and verifies
/// target conformance. The context that runs this low-level pipeline must
/// register inliner extensions for its callable dialects.
/// Input must use structured QCO/SCF control flow. Normalize CFG branches
/// before calling this pipeline. Runtime assertions are allowed.
/// Explicit native-operation targets must provide a single-qubit synthesis
/// basis so native synthesis can lower the results of standard cleanup.
/// The supplied environment is authoritative: the pipeline attaches it to the
/// module and shares its prepared target with every target-dependent pass.
/// The environment must remain unchanged during pipeline execution.
/// Use runWithCompilationOptions to apply compilation-wide seed and
/// instrumentation settings when running this pipeline.
void populateTargetCompilationPipeline(OpPassManager& pm,
                                       const TargetEnvironment& environment,
                                       const MappingOptions& mapping = {});

/// Populate target-native block synthesis without routing.
///
/// Device targets require all-to-all connectivity for allocated program qubits.
/// Static device-site references keep their IDs and may use an explicit
/// topology. Inlines calls and decomposes non-native controlled gates, places
/// qubits for device targets, resynthesizes
/// constant two-qubit runs in the native basis, and verifies target
/// conformance. Input must use structured QCO/SCF control flow. The supplied
/// environment is authoritative and must remain unchanged during pipeline
/// execution. Explicit native-operation targets must provide a single-qubit
/// synthesis basis. Use runWithCompilationOptions to apply compilation-wide
/// seed and instrumentation settings when running this pipeline. Gate-set
/// targets preserve allocated program qubits and terminal permutations without
/// placement.
void populateTargetSynthesisPipeline(OpPassManager& pm,
                                     const TargetEnvironment& environment,
                                     const MappingOptions& mapping = {});

/// Create the `mqt-compile-for-target` pass with the given mapping controls.
///
/// The pass compiles a QCO module for its attached `mqt.target_env`. Device
/// targets restrict placement to usable sites, including virtual resonator
/// couplings, and run populateTargetCompilationPipeline(). Other targets run
/// populateTargetSynthesisPipeline(). Afterwards, the attached environment is
/// restored as the execution target. Run the pass with layout preservation.
[[nodiscard]] std::unique_ptr<Pass>
createCompileForTargetPass(const MappingOptions& mapping = {});

} // namespace mlir
