# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

file(GLOB CONVERSION_SOURCES *.cpp)

add_mlir_conversion_library(
  MLIRQCOToJeff
  ${CONVERSION_SOURCES}
  DEPENDS
  QCOToJeffIncGen
  LINK_LIBS
  MLIRDialect
  MLIRBufferizationDialect
  MLIRAffineToStandard
  MLIRLinalgTransforms
  MLIRMemRefTransforms
  MLIRFuncInlinerExtension
  MLIRFuncTransforms
  MLIRLLVMDialect
  MLIRSupportMQT
  MLIRCBitDialect
  MLIRJeff
  MLIRJeffTranslation
  MLIRNativeToJeff
  MLIRMQTDialect
  MLIRMQTTransforms
  MLIRMQTUtils
  MLIRQCODialect
  MLIRTransforms)

if(TARGET MLIRQCOToJeff)
  target_compile_definitions(MLIRQCOToJeff PRIVATE MQT_CORE_VERSION="${PROJECT_VERSION_FULL}")
endif()

if(TARGET obj.MLIRQCOToJeff)
  target_compile_definitions(obj.MLIRQCOToJeff PRIVATE MQT_CORE_VERSION="${PROJECT_VERSION_FULL}")
endif()
