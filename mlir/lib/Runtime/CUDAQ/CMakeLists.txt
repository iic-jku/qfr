# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_library(cudaq-mqt-qdmi-private SHARED EXCLUDE_FROM_ALL CoreBridge.cpp)
target_link_libraries(
  cudaq-mqt-qdmi-private
  PRIVATE MQTQDMIExecution MQTQDMIRuntime MQT::ProjectOptions)

include(GenerateExportHeader)
generate_export_header(
  cudaq-mqt-qdmi-private
  EXPORT_MACRO_NAME MQT_CUDAQ_QDMI_EXPORT
  EXPORT_FILE_NAME CoreBridgeExport.h)
target_include_directories(cudaq-mqt-qdmi-private PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

# CUDA-Q and MQT Core link different LLVM SDKs. The linker export list also
# localizes symbols from static libraries, which source visibility cannot do.
if(APPLE)
  target_link_options(cudaq-mqt-qdmi-private PRIVATE "LINKER:-exported_symbol,_mqtCudaqQdmiExecuteV1")
else()
  set(exports "${CMAKE_CURRENT_BINARY_DIR}/cudaq-mqt-qdmi-private.map")
  file(CONFIGURE OUTPUT "${exports}" CONTENT "{ global: mqtCudaqQdmiExecuteV1; local: *; };\n" @ONLY)
  target_link_options(
    cudaq-mqt-qdmi-private
    PRIVATE "LINKER:--version-script=${exports}" "LINKER:-z,defs")
  set_property(TARGET cudaq-mqt-qdmi-private APPEND PROPERTY LINK_DEPENDS "${exports}")
endif()

set_target_properties(
  cudaq-mqt-qdmi-private
  PROPERTIES
    CXX_VISIBILITY_PRESET hidden LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/cudaq-private")
mqt_copy_qdmi_runtime(cudaq-mqt-qdmi-private MQT::CoreQDMI_DDSIM_Device)
