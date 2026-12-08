# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# Set QDMI prefix again for the tests
set(QDMI_PREFIX "MQT_DDSIM")
generate_device_defs_executable(${QDMI_PREFIX} TARGET MQT::CoreQDMI_DDSIM_Device)
# Set test target name
set(TARGET_NAME ${MQT_CORE_TARGET_NAME}-qdmi-ddsim-device-test)
# Add the test executable
package_add_test(
  ${TARGET_NAME}
  MQT::CoreQDMI_DDSIM_Device
  SHARDS
  4
  ${PROJECT_SOURCE_DIR}/src/qdmi/devices/dd/WorkerProtocol.cpp
  ${PROJECT_SOURCE_DIR}/src/qdmi/devices/dd/WorkerTransport.cpp
  test_worker_protocol.cpp
  helpers/test_utils.cpp
  test_device_properties.cpp
  test_session_lifecycle.cpp
  test_job_parameters.cpp
  test_job_lifecycle.cpp
  test_results_sampling.cpp
  test_results_statevector.cpp
  test_error_handling.cpp
  test_concurrency.cpp
  test_device_status.cpp)
# Add dependency to enforce implementation of all interface functions
add_dependencies(${TARGET_NAME} qdmi_test_mqt_ddsim_device_defs)
# Set the executable path and version information
target_compile_definitions(
  ${TARGET_NAME}
  PRIVATE
    MQT_CORE_VERSION="${PROJECT_VERSION_FULL}" QIR_FILES_DIR="${PROJECT_SOURCE_DIR}/test/circuits")
target_include_directories(
  ${TARGET_NAME}
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src/qdmi/devices/dd)

llvm_map_components_to_libnames(llvm_native_libs asmparser bitwriter core support)
target_link_libraries(${TARGET_NAME} PRIVATE ${llvm_native_libs})
mqt_llvm_target_disable_rtti(${TARGET_NAME})

if(WIN32)
  mqt_copy_qdmi_runtime(${TARGET_NAME} MQT::CoreQDMI_DDSIM_Device)
endif()
