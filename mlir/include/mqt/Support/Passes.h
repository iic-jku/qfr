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
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "mlir/Support/LLVM.h"

#include "llvm/Support/Error.h"

#include <cstdint>

namespace mlir {
class MLIRContext;
class ModuleOp;
class OpPassManager;
class PassManager;
class TargetEnvironment;
namespace mqt {
class PayloadSpecAttr;
} // namespace mqt
} // namespace mlir

/// Run a pass pipeline on valid IR and verify its output.
///
/// Also verify after each pass when assertions are enabled.
/// Clear layout metadata unless the caller sets preservesLayout and the
/// pipeline retains wire and site identities or updates the layout accordingly.
mlir::LogicalResult runWithPassManager(
    mlir::ModuleOp moduleOp,
    mlir::function_ref<void(mlir::OpPassManager&)> populatePasses,
    mlir::StringRef errorMessage, const mlir::CompilationOptions& options = {},
    bool preservesLayout = false);

/// Run a compilation step and trace its MLIR actions when requested.
///
/// If `options.traceFile` has no value, the function calls `run` with
/// `options`. Otherwise, it writes the actions on `context` to that file and
/// calls `run` with options that have no trace file, so nested steps do not
/// open the file again. Each call overwrites the file. The function rejects a
/// context that already has an action handler and removes its own handler
/// before it returns.
///
/// @param context The context whose actions are recorded.
/// @param options The requested compilation options.
/// @param run The compilation step.
/// @return The error from `run`, from opening or writing the file, or both.
[[nodiscard]] llvm::Error withActionTrace(
    mlir::MLIRContext& context, const mlir::CompilationOptions& options,
    mlir::function_ref<llvm::Error(const mlir::CompilationOptions&)> run);

/// Run passes with scoped compilation options and clear layout metadata.
///
/// Record an action trace of this pass-manager run when the options request
/// one. Set preservesLayout only when the pipeline retains wire and site
/// identities or updates the layout to reflect changes.
mlir::LogicalResult
runWithCompilationOptions(mlir::PassManager& pm, mlir::ModuleOp moduleOp,
                          const mlir::CompilationOptions& options,
                          bool preservesLayout = false);

/// Register the QCO passes, upstream transforms, and named compiler pipelines.
void registerMQTCompilerPasses();

/// Populate the default QCO optimization pipeline.
void populateDefaultQCOOptimizationPipeline(mlir::OpPassManager& pm);

/// Prepare QC functions, modifiers, and classical expressions for QIR.
///
/// Base QIR uses payload legalization to expand static counted loops within
/// its cloning budget. The QIR conversion checks remaining control flow.
/// Hardware metadata is not required.
void populateQIRPreparationPipeline(mlir::OpPassManager& pm,
                                    mlir::mqt::PayloadSpecAttr payload);

/// Populate the qubit reuse pipeline including its preparation passes.
void populateQubitReusePipeline(mlir::OpPassManager& pm);

/// Populate the multi-controlled decomposition pass sequence.
void populateDecomposeMultiControlledPipeline(mlir::OpPassManager& pm,
                                              uint64_t minQubits);

/// Parse a module-level MLIR textual pass pipeline into @p pm.
///
/// Accept the pipeline with or without its `builtin.module(...)` anchor.
[[nodiscard]] llvm::Error parseModulePassPipeline(mlir::StringRef pipeline,
                                                  mlir::OpPassManager& pm);

/// Parse and run a module-level MLIR textual pass pipeline.
///
/// Attach a supplied environment after parsing succeeds. Retain it after
/// execution, including on failure. Clear layout metadata unless
/// preservesLayout is set and the pipeline keeps wire and site identities or
/// updates the layout to reflect changes.
[[nodiscard]] mlir::LogicalResult
runPassPipeline(mlir::ModuleOp moduleOp, mlir::StringRef pipeline,
                const mlir::CompilationOptions& options = {},
                const mlir::TargetEnvironment* environment = nullptr,
                bool preservesLayout = false);

/// Populate a QC-oriented cleanup pipeline on the given pass manager.
///
/// Simplifies classical values and removes unused qubits and symbols.
void populateQCCleanupPipeline(mlir::OpPassManager& pm);

/// Canonicalize QC and remove unused qubits and symbols.
void populateQCStructuralCleanupPipeline(mlir::OpPassManager& pm);

/// Populate a QCO-oriented cleanup pipeline on the given pass manager.
///
/// Simplifies classical values and removes unused qubits and symbols.
/// Set @p shrinkQubitTensors to false to retain unused tensor slots as
/// potential ancillas until after decomposition and placement.
void populateQCOCleanupPipeline(mlir::OpPassManager& pm,
                                bool shrinkQubitTensors = true);

/// Populate a QIR-oriented cleanup pipeline on the given pass manager.
///
/// Promotes local memory to SSA values, simplifies QIR, checks Base Profile
/// instructions, and refreshes metadata.
void populateQIRCleanupPipeline(mlir::OpPassManager& pm,
                                mlir::QIRProfile profile);

/// Canonicalize jeff IR and eliminate common subexpressions.
void populateJeffCleanupPipeline(mlir::OpPassManager& pm);

/// Run the QC-oriented cleanup pipeline on a module.
[[nodiscard]] mlir::LogicalResult runQCCleanupPipeline(mlir::ModuleOp moduleOp);

/// Run the QCO-oriented cleanup pipeline on a module.
[[nodiscard]] mlir::LogicalResult
runQCOCleanupPipeline(mlir::ModuleOp moduleOp);

/// Run the QIR-oriented cleanup pipeline on a module.
[[nodiscard]] mlir::LogicalResult
runQIRCleanupPipeline(mlir::ModuleOp moduleOp, mlir::QIRProfile profile);

/// Run the `jeff`-oriented cleanup pipeline on a module.
[[nodiscard]] mlir::LogicalResult
runJeffCleanupPipeline(mlir::ModuleOp moduleOp);
