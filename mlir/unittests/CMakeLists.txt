# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(MQT_MLIR_UNITTESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR})

add_library(MLIRTestSupport STATIC Support/IRVerification.cpp)
target_include_directories(MLIRTestSupport PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
  MLIRTestSupport
  PUBLIC
    MLIRCBitDialect
    MLIRIR
    MLIRQCDialect
    MLIRQCODialect
    MLIRQTensorDialect
    MLIRQTensorUtils
    MLIRSCFDialect
    MLIRSideEffectInterfaces
    MLIRSupport
    MLIRTransformUtils
    LLVMSupport)
target_sources(
  MLIRTestSupport
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES Support/IRVerification.h)
mqt_mlir_target_use_project_options(MLIRTestSupport)

add_library(MLIRTestCaseUtils INTERFACE)
target_link_libraries(
  MLIRTestCaseUtils
  INTERFACE GTest::gtest MLIRIR MLIRSupportMQT MLIRTestSupport)
target_sources(
  MLIRTestCaseUtils
  INTERFACE
  FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES TestCaseUtils.h)

add_library(MLIRExactUnitaryTest INTERFACE)
target_link_libraries(
  MLIRExactUnitaryTest
  INTERFACE GTest::gtest MLIRFuncDialect MLIRIR MLIRQCODDFunctionality MQT::CoreDD)
target_sources(
  MLIRExactUnitaryTest
  INTERFACE
  FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES ExactUnitaryTest.h)

function(mqt_mlir_configure_unittest_target target_name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "REQUIRES_EH;UNITY_GROUP_BY_DIRECTORY" "SHARDS" "")
  target_include_directories(
    ${target_name}
    PRIVATE ${MQT_MLIR_UNITTESTS_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${target_name} PRIVATE MLIRTestCaseUtils)
  if(arg_UNITY_GROUP_BY_DIRECTORY)
    # Combine only sources from one directory so unity batches do not mix
    # file-scope using-directives and helpers of unrelated test suites.
    set_target_properties(${target_name} PROPERTIES UNITY_BUILD_MODE GROUP)
    get_target_property(sources ${target_name} SOURCES)
    foreach(source IN LISTS sources)
      get_filename_component(source_dir ${source} DIRECTORY)
      string(REPLACE "/" "_" group "${source_dir}")
      set_source_files_properties(${source} PROPERTIES UNITY_GROUP "${group}")
    endforeach()
  endif()
  if(arg_REQUIRES_EH)
    set(LLVM_REQUIRES_EH ON)
    set(LLVM_REQUIRES_RTTI ON)
  endif()
  mqt_mlir_target_use_project_options(${target_name})
  mqt_add_gtest(${target_name} "${arg_SHARDS}" LABELS mqt-mlir-unittests)
endfunction()

add_subdirectory(bench)
add_subdirectory(programs)
add_subdirectory(Support)
add_subdirectory(Compiler)
add_subdirectory(Dialect)
add_subdirectory(Conversion)
add_subdirectory(Runtime)
add_subdirectory(Target)
