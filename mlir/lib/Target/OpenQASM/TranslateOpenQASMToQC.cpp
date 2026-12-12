/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "mqt/Target/OpenQASM/Frontend.h"

#include "OpenQASMToQCEmitter.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"

#include <cassert>

namespace mlir::qc {

static OwningOpRef<ModuleOp>
emitProgram(const openqasm::frontend::AnalysisResult& analyzed,
            MLIRContext* context, const OpenQASMImportOptions& options) {
  if (!analyzed) {
    for (const auto& diagnostic : analyzed.diagnostics) {
      emitError(detail::getOpenQASMLocation(diagnostic.location, *context))
          << "OpenQASM frontend error: " << diagnostic.message;
    }
    return nullptr;
  }
  auto moduleOp = detail::emitOpenQASMToQC(*analyzed.program, *context,
                                           options.maxOperations);
  if (!moduleOp) {
    return nullptr;
  }
  // The emitter builds valid IR; only builds with assertions verify it.
  assert(succeeded(verify(*moduleOp)) && "OpenQASM import built invalid IR");
  return moduleOp;
}

OwningOpRef<ModuleOp>
translateOpenQASMToQC(llvm::SourceMgr& sourceMgr, MLIRContext* context,
                      const OpenQASMImportOptions& options) {
  return emitProgram(
      openqasm::frontend::analyzeOpenQASM(sourceMgr, options.gatePolicy),
      context, options);
}

OwningOpRef<ModuleOp>
translateOpenQASMToQC(const StringRef source, MLIRContext* context,
                      const OpenQASMImportOptions& options) {
  return emitProgram(
      openqasm::frontend::analyzeOpenQASM(source, options.gatePolicy), context,
      options);
}

} // namespace mlir::qc
