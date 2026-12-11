# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

file(GLOB_RECURSE MODIFIERS "${CMAKE_CURRENT_SOURCE_DIR}/Modifiers/*.cpp")
file(GLOB_RECURSE OPERATIONS "${CMAKE_CURRENT_SOURCE_DIR}/Operations/*.cpp")
file(GLOB_RECURSE QUBIT_MANAGEMENT "${CMAKE_CURRENT_SOURCE_DIR}/QubitManagement/*.cpp")

add_mlir_dialect_library(
  MLIRQCDialect
  EXCLUDE_FROM_LIBMLIR
  QCOps.cpp
  QuantumReleaseOrder.cpp
  ${MODIFIERS}
  ${OPERATIONS}
  ${QUBIT_MANAGEMENT}
  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/mlir/include/mqt/Dialect/QC
  DEPENDS
  MLIRQCOpsIncGen
  MLIRQCInterfacesIncGen
  LINK_LIBS
  PRIVATE
  MLIRCBitDialect
  MLIRControlFlowInterfaces
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRIR
  MLIRInferTypeOpInterface
  MLIRMQTUtils
  MLIRSideEffectInterfaces
  MLIRTransformUtils
  MLIRViewLikeInterface)

mqt_mlir_target_use_project_options(MLIRQCDialect)

file(GLOB_RECURSE IR_HEADERS_SOURCE "${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QC/IR/*.h")
file(GLOB_RECURSE IR_HEADERS_BUILD "${MQT_MLIR_BUILD_INCLUDE_DIR}/mqt/Dialect/QC/IR/*.inc")

target_sources(
  MLIRQCDialect
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${IR_HEADERS_SOURCE}
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_BUILD_INCLUDE_DIR}
    FILES ${IR_HEADERS_BUILD})
