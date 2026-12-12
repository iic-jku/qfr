# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(target_name mqt-core-mlir-unittests-target)
add_executable(
  ${target_name}
  IQM/test_iqm_export.cpp
  OpenQASM/test_openqasm2_emission.cpp
  OpenQASM/test_openqasm3_emission.cpp
  OpenQASM/test_openqasm_emitter.cpp
  OpenQASM/test_openqasm_parser.cpp
  OpenQASM/test_openqasm_semantics.cpp
  OpenQASM/test_openqasm_translation.cpp)
target_link_libraries(
  ${target_name}
  PRIVATE
    GTest::gtest_main
    LLVMAsmParser
    LLVMSupport
    MLIRAnalysis
    MLIRCBitDialect
    MLIRFuncInlinerExtension
    MLIRIQMTarget
    MLIRLLVMIRTransforms
    MLIROpenQASMFrontend
    MLIRParser
    MLIRQASMPrograms
    MLIRQCDialect
    MLIRQCODDFunctionality
    MLIRQCOToQC
    MLIRQCOpenQASMTranslation
    MLIRQCProgramBuilder
    MLIRQCPrograms
    MLIRQCToQCO
    MLIRSupportMQT)
mqt_mlir_configure_unittest_target(${target_name} REQUIRES_EH UNITY_GROUP_BY_DIRECTORY SHARDS 2)
# Compile frontend and translation tests independently within the same binary.
set_source_files_properties(
  OpenQASM/test_openqasm_emitter.cpp OpenQASM/test_openqasm_parser.cpp
  OpenQASM/test_openqasm_semantics.cpp
  PROPERTIES UNITY_GROUP OpenQASMFrontend)
