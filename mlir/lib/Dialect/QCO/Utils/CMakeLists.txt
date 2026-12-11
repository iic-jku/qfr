# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_library(
  MLIRQCOMatrix
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  Matrix.cpp
  LINK_LIBS
  PUBLIC
  MLIRSupport)

mqt_mlir_target_use_project_options(MLIRQCOMatrix)

target_sources(
  MLIRQCOMatrix
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QCO/Utils/Matrix.h)

file(GLOB_RECURSE UTILS_CPP "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
list(FILTER UTILS_CPP EXCLUDE REGEX "(DDAdapter|DDFunctionality|Matrix)\\.cpp$")

add_mlir_dialect_library(
  MLIRQCOUtils
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  ${UTILS_CPP}
  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/mlir/include/mqt/Dialect/QCO
  DEPENDS
  MLIRQCOOpsIncGen
  MLIRQCOInterfacesIncGen
  LINK_LIBS
  PUBLIC
  MLIRCBitDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRMQTUtils
  MLIRQCODialect
  MLIRQTensorUtils
  MLIRSCFDialect)

mqt_mlir_target_use_project_options(MLIRQCOUtils)

file(GLOB_RECURSE UTILS_HEADERS_SOURCE "${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QCO/Utils/*.h")
list(FILTER UTILS_HEADERS_SOURCE EXCLUDE REGEX "(DDAdapter|DDFunctionality|Matrix)\\.h$")
file(GLOB_RECURSE UTILS_HEADERS_BUILD "${MQT_MLIR_BUILD_INCLUDE_DIR}/mqt/Dialect/QCO/Utils/*.inc")

target_sources(
  MLIRQCOUtils
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${UTILS_HEADERS_SOURCE}
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_BUILD_INCLUDE_DIR}
    FILES ${UTILS_HEADERS_BUILD})

add_mlir_library(
  MLIRQCODDAdapter
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  DDAdapter.cpp
  DEPENDS
  MLIRQCOOpsIncGen
  MLIRQCOInterfacesIncGen
  LINK_LIBS
  PUBLIC
  MLIRQCODialect
  MLIRQCOMatrix
  MQT::CoreDD)

mqt_mlir_target_use_project_options(MLIRQCODDAdapter)

target_sources(
  MLIRQCODDAdapter
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QCO/Utils/DDAdapter.h)

add_mlir_library(
  MLIRQCODDFunctionality
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  DDFunctionality.cpp
  DEPENDS
  MLIRQCOOpsIncGen
  MLIRQCOInterfacesIncGen
  LINK_LIBS
  PUBLIC
  MLIRQCODDAdapter
  MLIRQCODialect
  MLIRQCOMatrix
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMathDialect
  MLIRLLVMDialect
  MLIRSCFDialect
  PRIVATE
  MLIRCBitDialect
  MLIRBufferizationDialect
  MLIRMemRefDialect
  MLIRMQTUtils
  MLIRTensorDialect
  MLIRUBDialect
  MLIRQTensorDialect)

mqt_mlir_target_use_project_options(MLIRQCODDFunctionality)

target_sources(
  MLIRQCODDFunctionality
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/QCO/Utils/DDFunctionality.h)
