# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_library(
  MLIRQCProgramBuilder
  EXCLUDE_FROM_LIBMLIR
  QCProgramBuilder.cpp
  LINK_LIBS
  PUBLIC
  MLIRArithDialect
  MLIRCBitDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRMQTDialect
  MLIRSCFDialect
  MLIRQCDialect
  PRIVATE
  MLIRMQTUtils
  MLIRControlFlowDialect
  MLIRControlFlowToSCF
  MLIRSCFTransforms
  MLIRTransforms)

mqt_mlir_target_use_project_options(MLIRQCProgramBuilder)

file(GLOB_RECURSE BUILDER_HEADERS_SOURCE ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QC/Builder/*.h)

target_sources(
  MLIRQCProgramBuilder
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${BUILDER_HEADERS_SOURCE})
