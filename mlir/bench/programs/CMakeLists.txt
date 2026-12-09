# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_library(
  MQTBenchmarkPrograms
  STATIC
    BV.cpp
    Bell.cpp
    Bitstring.cpp
    DJ.cpp
    FanOut.cpp
    GHZ.cpp
    Grover.cpp
    GroverUtils.cpp
    GroverWeakMeasurement.cpp
    MagicStateDistillation.cpp
    ModularArithmetic.cpp
    ModularMultiplier.cpp
    Multiplexer.cpp
    QAE.cpp
    QAOA.cpp
    QFT.cpp
    QFTAdder.cpp
    QFTUtils.cpp
    QPE.cpp
    QPEUtils.cpp
    RepeatUntilSuccess.cpp
    Shor.cpp
    Simon.cpp
    SuperdenseCoding.cpp
    Teleportation.cpp
    WState.cpp)
target_link_libraries(
  MQTBenchmarkPrograms
  PUBLIC MQT::CoreBench MLIRQCProgramBuilder MLIRArithDialect MLIRMathDialect MLIRTensorDialect)
mqt_mlir_target_use_project_options(MQTBenchmarkPrograms)
