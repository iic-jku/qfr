# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_executable(
  mqt-core-mlir-unittests-benchmark
  test_benchmark_generate.cpp
  test_benchmark_generate_bv.cpp
  test_benchmark_generate_fan_out.cpp
  test_benchmark_generate_ghz.cpp
  test_benchmark_generate_grover.cpp
  test_benchmark_generate_grover_weak_measurement.cpp
  test_benchmark_generate_magic_state_distillation.cpp
  test_benchmark_generate_modular_multiplier.cpp
  test_benchmark_generate_multiplexer.cpp
  test_benchmark_generate_qae.cpp
  test_benchmark_generate_qaoa.cpp
  test_benchmark_generate_qft.cpp
  test_benchmark_generate_qft_adder.cpp
  test_benchmark_generate_qpe.cpp
  test_benchmark_generate_repeat_until_success.cpp
  test_benchmark_generate_ripple_carry_adder.cpp
  test_benchmark_generate_shor.cpp
  test_benchmark_generate_teleportation.cpp
  test_benchmark_generate_w_state.cpp)

target_link_libraries(
  mqt-core-mlir-unittests-benchmark
  PRIVATE
    MQTCoreTestSupport GTest::gtest_main MQT::CoreBenchGenerate MLIRQCODDFunctionality
    MQT::CoreQIRJIT MQT::CoreQIRRuntime)

target_include_directories(
  mqt-core-mlir-unittests-benchmark
  PRIVATE ${PROJECT_SOURCE_DIR}/mlir/bench/programs)

mqt_mlir_configure_unittest_target(mqt-core-mlir-unittests-benchmark REQUIRES_EH SHARDS 4)

add_test(
  NAME mqt-core-mlir-benchmark-cli
  COMMAND
    ${CMAKE_COMMAND} "-DCLI=$<TARGET_FILE:mqt-core>"
    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-output-$<CONFIG>" -P
    "${CMAKE_CURRENT_SOURCE_DIR}/test_benchmark_cli.cmake")
set_tests_properties(
  mqt-core-mlir-benchmark-cli
  PROPERTIES
    LABELS mqt-mlir-unittests ENVIRONMENT
    [[MQT_CORE_QDMI_CONFIG_JSON={"schema-version":1,"qdmi":{"devices":[{"id":"mqt.ddsim.default","session":{"custom1":"46"}}]}}]]
)
