# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

file(GLOB CONVERSION_SOURCES *.cpp)

add_mlir_conversion_library(
  MLIRQCOToQC
  EXCLUDE_FROM_LIBMLIR
  ${CONVERSION_SOURCES}
  DEPENDS
  QCOToQCIncGen
  LINK_LIBS
  MLIRCBitDialect
  MLIRQCDialect
  MLIRQCODialect
  MLIRQCOUtils
  MLIRQTensorDialect
  MLIRArithDialect
  MLIRArithValueBoundsOpInterfaceImpl
  MLIRFuncDialect
  MLIRFunctionInterfaces
  MLIRMemRefDialect
  MLIRMQTDialect
  MLIRTransforms
  MLIRValueBoundsOpInterface)

mqt_mlir_target_use_project_options(MLIRQCOToQC)
