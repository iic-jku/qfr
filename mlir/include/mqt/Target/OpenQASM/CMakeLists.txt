# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name OpenQASM)
add_public_tablegen_target(MLIROpenQASMTransformsIncGen)
add_mlir_doc(Passes OpenQASMTransforms Passes/ -gen-pass-doc)
