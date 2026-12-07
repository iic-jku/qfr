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

#include "mqt/Compiler/Programs.h"

namespace mlir {
class OpPassManager;

/// Prepare native QC for an output format and keep it in QC.
///
/// Inline and unroll what the format cannot express. Discard the entry
/// point's global phase for OpenQASM 2, IQM JSON, and environments that drop
/// global phases. Add nothing for other formats.
void populateExportPreparationPipeline(OpPassManager& pm, ProgramFormat output,
                                       const TargetEnvironment* environment,
                                       MLIRContext& context);

/// Lower prepared native QC and wrap or emit it in the selected format.
[[nodiscard]] FailureOr<CompilerProgram>
finishQCExport(QCProgram qc, ProgramFormat output,
               const CompilationOptions& options = {});

/// Prepare and export native QC using the selected output format.
///
/// The target environment, if any, is read from the module.
[[nodiscard]] FailureOr<CompilerProgram>
exportQCProgram(QCProgram qc, ProgramFormat output,
                const CompilationOptions& options = {});

} // namespace mlir
