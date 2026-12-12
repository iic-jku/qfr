# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

file(GLOB CONVERSION_SOURCES *.cpp)

add_mlir_conversion_library(
  MLIRJeffToQCO
  EXCLUDE_FROM_LIBMLIR
  ${CONVERSION_SOURCES}
  DEPENDS
  JeffToQCOIncGen
  LINK_LIBS
  MLIRJeff
  MLIRJeffTranslation
  MLIRJeffToNative
  MLIRFuncTransforms
  MLIRMemRefDialect
  MLIRBufferizationDialect
  MLIRCBitDialect
  MLIRMQTDialect
  MLIRQCODialect
  MLIRTransforms)

mqt_mlir_target_use_project_options(MLIRJeffToQCO)
