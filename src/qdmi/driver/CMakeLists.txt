# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(TARGET_NAME ${MQT_CORE_TARGET_NAME}-qdmi-driver)

if(NOT TARGET ${TARGET_NAME})
  # Add driver library
  add_mqt_core_library(${TARGET_NAME} ALIAS_NAME QDMIDriver FORCE_SHARED HIDDEN_VISIBILITY)
  set_target_properties(
    ${TARGET_NAME}
    PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}"
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}")
  target_compile_definitions(${TARGET_NAME} PRIVATE QDMI_driver_EXPORTS)

  target_sources(${TARGET_NAME} PRIVATE DeviceRegistry.cpp Driver.cpp)
  target_sources(
    ${TARGET_NAME}
    PUBLIC
    FILE_SET HEADERS
      BASE_DIRS ${MQT_CORE_INCLUDE_BUILD_DIR}
      FILES ${MQT_CORE_INCLUDE_BUILD_DIR}/qdmi/driver/DriverExtension.h)
  llvm_update_compile_flags(${TARGET_NAME})

  target_link_libraries(
    ${TARGET_NAME}
    PUBLIC qdmi::qdmi
    PRIVATE MQT::CoreQDMICommon qdmi::qdmi_project_warnings LLVMSupport ${CMAKE_DL_LIBS})

  configure_qdmi_exports(
    TARGET
    ${TARGET_NAME}
    INTERFACE
    client
    EXTRA_SYMBOLS
    MQT_CORE_QDMI_driver_add_manifest_v1
    MQT_CORE_QDMI_driver_registered_device_ids_v1
    MQT_CORE_QDMI_driver_session_alloc_for_device_v1)

  if(BUILD_MQT_CORE_TESTS)
    add_library(mqt-core-qdmi-driver-testing STATIC DeviceRegistry.cpp Driver.cpp)
    llvm_update_compile_flags(mqt-core-qdmi-driver-testing)
    target_compile_features(mqt-core-qdmi-driver-testing PUBLIC cxx_std_20)
    target_compile_definitions(mqt-core-qdmi-driver-testing PUBLIC QDMI_STATIC_DEFINE)
    target_link_libraries(
      mqt-core-qdmi-driver-testing
      PUBLIC qdmi::qdmi MQT::CoreQDMICommon
      PRIVATE MQT::ProjectOptions qdmi::qdmi_project_warnings LLVMSupport ${CMAKE_DL_LIBS})
  endif()

  mqt_get_qdmi_device_targets(QDMI_DEVICE_TARGETS)

  # Driver and devices share the build output directory.
  add_dependencies(${TARGET_NAME} ${QDMI_DEVICE_TARGETS})

  list(APPEND MQT_CORE_TARGETS ${TARGET_NAME})
endif()

set(MQT_CORE_TARGETS ${MQT_CORE_TARGETS} PARENT_SCOPE)
