# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(target_name mqt-core-mlir-unittests-conversion)
add_executable(
  ${target_name}
  CBitToMemRef/test_cbit_to_memref.cpp
  JeffRoundTrip/test_jeff_round_trip.cpp
  QCOToQC/test_qco_to_qc.cpp
  QCQCORoundTrip/test_qc_qco_round_trip.cpp
  QCToQCO/test_qc_to_qco.cpp
  QCToQIR/test_qc_to_qir_adaptive.cpp
  QCToQIR/test_qc_to_qir_base.cpp)
target_link_libraries(
  ${target_name}
  PRIVATE
    GTest::gtest_main
    MLIRArithDialect
    MLIRCBitDialect
    MLIRCBitToMemRef
    MLIRControlFlowDialect
    MLIRFuncDialect
    MLIRJeffToQCO
    MLIRJeffTranslation
    MLIRLLVMDialect
    MLIRMemRefDialect
    MLIRMQTDialect
    MLIRMQTTransforms
    MLIRParser
    MLIRPass
    MLIRQCDialect
    MLIRQCODDFunctionality
    MLIRQCODialect
    MLIRQCOProgramBuilder
    MLIRQCOPrograms
    MLIRQCOToJeff
    MLIRQCOToQC
    MLIRQCOpenQASMTranslation
    MLIRQCProgramBuilder
    MLIRQCPrograms
    MLIRQCToQCO
    MLIRQCToQIR
    MLIRQIRProgramBuilder
    MLIRQIRPrograms
    MLIRSCFDialect
    MLIRSupport
    MLIRSupportMQT
    MLIRTransforms)
mqt_mlir_configure_unittest_target(${target_name} UNITY_GROUP_BY_DIRECTORY SHARDS 2)
