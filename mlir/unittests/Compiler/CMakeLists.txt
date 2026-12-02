# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_executable(
  mqt-core-mlir-unittests-compiler
  test_cleanup.cpp
  test_compiler_qdmi_adapter.cpp
  test_compiler_target.cpp
  test_default_pipeline.cpp
  test_iqm_json_pipeline.cpp
  test_parameter_binding.cpp
  test_payload_control.cpp
  test_program_export.cpp
  test_program_inspection.cpp
  test_programs.cpp
  test_qir_output.cpp
  test_quake_import.cpp
  test_resonator_routing.cpp
  test_target_gate_compilation.cpp
  test_target_layout.cpp)
set_target_properties(
  mqt-core-mlir-unittests-compiler
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/runtime")
target_include_directories(
  mqt-core-mlir-unittests-compiler
  PRIVATE ${PROJECT_SOURCE_DIR}/src/qdmi/driver)

target_link_libraries(
  mqt-core-mlir-unittests-compiler
  PRIVATE
    MQTCoreTestSupport
    GTest::gtest_main
    MQT::CoreQIRJIT
    MLIRExactUnitaryTest
    MQTCompilerQDMIAdapter
    MQTCompilerTarget
    MQTCompilerPipeline
    MLIRCBitDialect
    MLIRQCOpenQASMTranslation
    MLIRQASMPrograms
    MLIRQCProgramBuilder
    MLIRQIRProgramBuilder
    MLIRParser
    MLIRSupportMQT
    MLIRQCPrograms
    MLIRQCOPrograms
    MLIRQIRPrograms)

mqt_copy_qdmi_runtime(mqt-core-mlir-unittests-compiler MQT::CoreQDMIScDevice
                      MQT::CoreQDMI_DDSIM_Device)
target_compile_definitions(
  mqt-core-mlir-unittests-compiler
  PRIVATE MQT_CORE_MLIR_SC_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/Inputs")
target_link_libraries(mqt-core-mlir-unittests-compiler PRIVATE LLVMSupport)

mqt_mlir_configure_unittest_target(mqt-core-mlir-unittests-compiler REQUIRES_EH SHARDS 4)

add_subdirectory(compile)
