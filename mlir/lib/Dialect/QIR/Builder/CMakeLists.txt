# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_library(
  MLIRQIRProgramBuilder
  EXCLUDE_FROM_LIBMLIR
  QIRProgramBuilder.cpp
  LINK_LIBS
  PUBLIC
  MLIRLLVMDialect
  MLIRMQTUtils
  MLIRQIRUtils
  MLIRIR
  MLIRSupport
  PRIVATE
  MLIRQIRTransforms
  MLIRSupportMQT)

mqt_mlir_target_use_project_options(MLIRQIRProgramBuilder)

file(GLOB_RECURSE QIR_BUILDER_HEADERS_SOURCE
     ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QIR/Builder/*.h)

target_sources(
  MLIRQIRProgramBuilder
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${QIR_BUILDER_HEADERS_SOURCE})
