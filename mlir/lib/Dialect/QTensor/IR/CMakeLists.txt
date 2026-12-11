# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

file(GLOB_RECURSE OPERATIONS "${CMAKE_CURRENT_SOURCE_DIR}/Operations/*.cpp")

add_mlir_dialect_library(
  MLIRQTensorDialect
  EXCLUDE_FROM_LIBMLIR
  QTensorCanonicalization.cpp
  QTensorOps.cpp
  ${OPERATIONS}
  ADDITIONAL_HEADER_DIRS
  ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QTensor
  DEPENDS
  MLIRQTensorOpsIncGen
  LINK_LIBS
  PRIVATE
  MLIRIR
  MLIRDialectUtils
  MLIRArithDialect
  MLIRSCFDialect
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  MLIRTransformUtils
  PUBLIC
  MLIRQCODialect)

mqt_mlir_target_use_project_options(MLIRQTensorDialect)

file(GLOB_RECURSE IR_HEADERS_SOURCE "${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QTensor/IR/*.h")
file(GLOB_RECURSE IR_HEADERS_BUILD "${MQT_MLIR_BUILD_INCLUDE_DIR}/mqt/Dialect/QTensor/IR/*.inc")

target_sources(
  MLIRQTensorDialect
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${IR_HEADERS_SOURCE}
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_BUILD_INCLUDE_DIR}
    FILES ${IR_HEADERS_BUILD})
