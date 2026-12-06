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

# CUDA-Q and MQT Core link different LLVM SDKs. The linker export list also
# localizes symbols from static libraries, which source visibility cannot do.
set(api executeMQTCUDAQRequestV1)
if(APPLE)
  target_link_options(cudaq-mqt-qdmi-private PRIVATE "LINKER:-exported_symbol,_${api}")
else()
  set(exports "${CMAKE_CURRENT_BINARY_DIR}/bridge.map")
  file(CONFIGURE OUTPUT "${exports}" CONTENT "{ global: @api@; local: *; };\n" @ONLY)
  target_link_options(
    cudaq-mqt-qdmi-private
    PRIVATE "LINKER:--version-script=${exports}" "LINKER:-z,defs")
  set_property(TARGET cudaq-mqt-qdmi-private APPEND PROPERTY LINK_DEPENDS "${exports}")
endif()

# The worker, driver and manifest already share the MQT Core binary directory.
set_target_properties(
  cudaq-mqt-qdmi-private
  PROPERTIES
    CXX_VISIBILITY_PRESET default LIBRARY_OUTPUT_DIRECTORY
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}")
add_dependencies(cudaq-mqt-qdmi-private mqt-core)

# Bundle the filenames recorded by the driver and device manifest.
set(bundle DESTINATION . COMPONENT CUDAQ EXCLUDE_FROM_ALL)
install(TARGETS cudaq-mqt-qdmi-private mqt-core ${bundle})
install(
  FILES "$<TARGET_FILE:MQT::CoreQDMIDriver>" "$<TARGET_FILE:MQT::CoreQDMI_DDSIM_Device>"
  "$<TARGET_FILE_DIR:MQT::CoreQDMI_DDSIM_Device>/$<TARGET_PROPERTY:MQT::CoreQDMI_DDSIM_Device,QDMI_MANIFEST_NAME>"
  ${bundle})
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE" ${bundle} RENAME mqt-core-LICENSE)
