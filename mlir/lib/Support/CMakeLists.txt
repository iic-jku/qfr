# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_library(
  MLIRSupportMQT
  EXCLUDE_FROM_LIBMLIR
  IntegerExpressions.cpp
  Passes.cpp
  PrettyPrinting.cpp
  ADDITIONAL_HEADER_DIRS
  ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Support
  LINK_LIBS
  PRIVATE
  MLIRDebug
  PUBLIC
  MLIRSupport
  MLIRIR
  MLIRArithDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRTransforms
  MLIRControlFlowInterfaces
  MLIRTransformUtils
  MLIRCBitToMemRef
  MLIRMQTTransforms
  MLIRQCTransforms
  MLIRQCOTransforms
  MLIRQIRTransforms
  MLIRQTensorTransforms)

mqt_mlir_target_use_project_options(MLIRSupportMQT)

# add library alias
add_library(MQT::MLIRSupport ALIAS MLIRSupportMQT)

file(GLOB_RECURSE SUPPORT_HEADERS_SOURCE "${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Support/*.h")
target_sources(
  MLIRSupportMQT
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${SUPPORT_HEADERS_SOURCE})
