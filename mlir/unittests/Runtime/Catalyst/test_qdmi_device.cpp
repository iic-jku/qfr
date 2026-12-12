/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/ResultLayout.h"
#include "qdmi/QDMI.hpp"

#include "Driver.hpp"
#include "QDMIContext.h"
#include "QDMIDevice.h"
#include "QDMIReadout.h"

#include "gtest/gtest.h"
#include "qdmi/device.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using mqt::catalyst::Context;
using mqt::catalyst::createDevice;
using mqt::catalyst::QDMIDevice;
using mqt::runtime::decodeSamples;
using mqt::runtime::marginalCounts;
using mqt::runtime::marginalProbabilities;
using mqt::runtime::readout;

thread_local std::vector<std::pair<QDMI_Device_Job, QDMI_Job_Result>> queries;
thread_local std::optional<std::string> returnedShots;
thread_local std::string returnedKeys;
thread_local std::vector<size_t> returnedCounts;
thread_local std::vector<std::byte> receivedParameter;
thread_local decltype(QDMI_device_job_set_parameter)* setParameter;

} // namespace

static int copyResult(std::span<const std::byte> bytes, size_t size,
                      void* value, size_t* sizeRet) {
  if (sizeRet != nullptr) {
    *sizeRet = bytes.size();
  }
  if (value != nullptr) {
    if (size < bytes.size()) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    std::memcpy(value, bytes.data(), bytes.size());
  }
  return QDMI_SUCCESS;
}

static int getResults(QDMI_Device_Job job, size_t, QDMI_Job_Result result,
                      size_t size, void* value, size_t* sizeRet) {
  queries.emplace_back(job, result);
  if (result == QDMI_JOB_RESULT_SHOTS && returnedShots) {
    return copyResult(std::as_bytes(std::span(returnedShots->c_str(),
                                              returnedShots->size() + 1)),
                      size, value, sizeRet);
  }
  if (result == QDMI_JOB_RESULT_HIST_KEYS && !returnedKeys.empty()) {
    return copyResult(
        std::as_bytes(std::span(returnedKeys.c_str(), returnedKeys.size() + 1)),
        size, value, sizeRet);
  }
  if (result == QDMI_JOB_RESULT_HIST_VALUES && !returnedKeys.empty()) {
    return copyResult(std::as_bytes(std::span(returnedCounts)), size, value,
                      sizeRet);
  }
  return QDMI_ERROR_NOTSUPPORTED;
}

static qdmi::Device openThreeQubitDdsimDevice() {
  return llvm::cantFail(qdmi::builtin_driver::openDevice("mqt.ddsim.default",
                                                         R"({"custom1":"3"})"));
}

TEST(CatalystQDMI, ValidatesProviderResultsAndRetainsBinaryParameters) {
  auto device = openThreeQubitDdsimDevice();
  auto& api =
      const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  const auto originalGetResults = api.device_job_get_results;
  setParameter = api.device_job_set_parameter;
  const auto restore = llvm::scope_exit([&] {
    api.device_job_get_results = originalGetResults;
    api.device_job_set_parameter = setParameter;
  });
  api.device_job_set_parameter = [](QDMI_Device_Job job,
                                    QDMI_Device_Job_Parameter parameter,
                                    size_t size, const void* value) -> int {
    if (parameter == QDMI_DEVICE_JOB_PARAMETER_CUSTOM5) {
      const auto* bytes = static_cast<const std::byte*>(value);
      receivedParameter.assign(bytes, bytes + size);
      return QDMI_SUCCESS;
    }
    return setParameter(job, parameter, size, value);
  };
  const std::vector<std::byte> expected{
      std::byte{0},
      std::byte{42},
      std::byte{255},
  };
  auto context = [&] {
    auto input = expected;
    mqt::runtime::CustomJobParameters parameters;
    parameters[4] = std::span<const std::byte>(input);
    auto context =
        Context::create(device, std::move(parameters), std::nullopt, {}, 42);
    std::ranges::fill(input, std::byte{1});
    return context;
  }();
  QDMIDevice recorder(context);
  const auto wires = recorder.AllocateQubits(3);
  recorder.NamedOperation("PauliX", {}, {wires[0]});
  recorder.SetDeviceShots(2);
  std::vector<double> probabilities(8);
  DataView<double, 1> view(probabilities);
  recorder.Probs(view);
  EXPECT_EQ(receivedParameter, expected);
  EXPECT_EQ(probabilities, (std::vector<double>{0, 0, 0, 0, 1, 0, 0, 0}));
  mqt::pennylane::CircuitRecorder importer(3);
  importer.namedOperation("PauliX", {}, {0});
  const auto program =
      llvm::cantFail(mlir::compileProgram(importer.takeProgram(), device));
  auto job = llvm::cantFail(mlir::submitProgram(device, program, {.shots = 2}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(decodeSamples(job, 3, 2, 0, program.resultLayout()),
            (std::vector<int8_t>{1, 0, 0, 1, 0, 0}));
  api.device_job_get_results = getResults;
  returnedKeys.clear();
  returnedShots = "100,10 0";
  const auto counts = readout(job, 3, 2, 0, std::nullopt, false);
  EXPECT_TRUE(counts.order.empty());
  EXPECT_EQ(marginalCounts(counts, {2, 1, 0}),
            (std::map<std::string, size_t>{{"100", 2}}));
  returnedShots = "10 0,001";
  EXPECT_EQ(decodeSamples(job, 3, 2), (std::vector<int8_t>{0, 0, 1, 1, 0, 0}));
  const mlir::ResultLayout layout{
      .rawWidth = 3,
      .bits = {size_t{2}, std::nullopt, size_t{0}, size_t{2}},
  };
  EXPECT_EQ(decodeSamples(job, 4, 2, 0, layout),
            (std::vector<int8_t>{1, 0, 0, 1, 0, 0, 1, 0}));
  EXPECT_THROW(std::ignore = decodeSamples(job, 3, 2, 0, layout),
               std::runtime_error);
  returnedKeys = "111";
  returnedCounts = {2};
  queries.clear();
  for (const auto* malformed :
       {"001", "0000,001", "0x1,001", "00\xFF,001", "000,001,001"}) {
    returnedShots = malformed;
    EXPECT_THROW(std::ignore = decodeSamples(job, 3, 2), std::runtime_error);
  }
  EXPECT_TRUE(std::ranges::all_of(queries, [](const auto& query) {
    return query.second == QDMI_JOB_RESULT_SHOTS;
  }));
  returnedShots.reset();
  returnedKeys = "10 0,001,100";
  returnedCounts = {1, 3, 1};
  queries.clear();
  EXPECT_EQ(
      marginalCounts(readout(job, 3, 5, 0, std::nullopt, false), {0, 1, 2}),
      (std::map<std::string, size_t>{{"001", 2}, {"100", 3}}));
  EXPECT_EQ(marginalCounts(readout(job, 4, 5, 0, layout, false), {3, 2, 1, 0}),
            (std::map<std::string, size_t>{{"0100", 3}, {"1001", 2}}));
  EXPECT_EQ(marginalProbabilities(readout(job, 4, 5, 0, layout, false), {0, 2}),
            (std::vector<double>{0.0, 0.6, 0.4, 0.0}));
  EXPECT_TRUE(std::ranges::none_of(queries, [](const auto& query) {
    return query.second == QDMI_JOB_RESULT_SHOTS;
  }));
  const auto samples = decodeSamples(job, 3, 5);
  EXPECT_EQ(samples,
            (std::vector<int8_t>{1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1}));
  EXPECT_EQ(decodeSamples(job, 4, 5, 0, layout),
            (std::vector<int8_t>{0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
                                 1, 0, 1, 0, 0, 1, 1, 0, 0, 1}));
  EXPECT_THROW(std::ignore = decodeSamples(job, 3, 4), std::runtime_error);
  EXPECT_THROW(std::ignore = decodeSamples(job, 3, 6), std::runtime_error);
  returnedKeys = "10x,001";
  EXPECT_THROW(std::ignore = decodeSamples(job, 3, 5), std::runtime_error);
  returnedShots = "100,001,001,100,001";
  EXPECT_THROW(std::ignore = readout(job, 3, 5, 0, std::nullopt, false),
               std::runtime_error);
}

TEST(CatalystQDMI, AggregateReadoutKeepsCountsAndSamplesFromOneJob) {
  auto device = openThreeQubitDdsimDevice();
  auto& api =
      const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  const auto original = api.device_job_get_results;
  const auto restore =
      llvm::scope_exit([&] { api.device_job_get_results = original; });
  auto context = Context::create(device);
  api.device_job_get_results = getResults;
  for (const bool countsAvailable : {false, true}) {
    for (const bool samplesFirst : {false, true}) {
      SCOPED_TRACE(countsAvailable);
      SCOPED_TRACE(samplesFirst);
      returnedShots = "1,0,1";
      returnedKeys = countsAvailable ? "0,1" : "";
      returnedCounts = {1, 2};
      queries.clear();
      QDMIDevice runtime(context);
      const auto wires = runtime.AllocateQubits(1);
      runtime.NamedOperation("PauliX", {}, wires);
      runtime.SetDeviceShots(3);
      const auto observable = runtime.Observable(ObsId::PauliZ, {}, wires);
      std::vector<double> samples(3);
      const std::array<size_t, 2> sizes{3, 1};
      const std::array<size_t, 2> strides{1, 1};
      DataView<double, 2> sampleView(samples.data(), 0, sizes.data(),
                                     strides.data());
      if (samplesFirst) {
        runtime.Sample(sampleView);
      }
      EXPECT_NEAR(runtime.Expval(observable), -1.0 / 3, 1e-15);
      ASSERT_FALSE(queries.empty());
      auto* const job = queries.front().first;
      if (countsAvailable && !samplesFirst) {
        EXPECT_TRUE(std::ranges::none_of(queries, [](const auto& query) {
          return query.second == QDMI_JOB_RESULT_SHOTS;
        }));
      }
      runtime.Sample(sampleView);
      EXPECT_EQ(samples, (std::vector<double>{1, 0, 1}));
      EXPECT_TRUE(std::ranges::all_of(
          queries, [job](const auto& query) { return query.first == job; }));
      EXPECT_NEAR(runtime.Expval(observable), -1.0 / 3, 1e-15);
      if (countsAvailable) {
        runtime.SetDeviceShots(4);
        EXPECT_THROW(runtime.Expval(observable), std::runtime_error);
        returnedKeys = "x";
        returnedCounts = {4};
        EXPECT_THROW(runtime.Expval(observable), std::runtime_error);
      }
    }
  }
}

TEST(CatalystQDMI, MatrixGatesShareCorrelatedTerminalReadouts) {
  constexpr size_t shots = 512;
  QDMIDevice runtime(
      Context::create(openThreeQubitDdsimDevice(), {}, std::nullopt, {}, 42));
  const auto wires = runtime.AllocateQubits(3);
  runtime.SetDeviceShots(shots);
  // H, S-dagger, and RX(pi/6) give P(q0 = 1) = 3/4.
  runtime.NamedOperation("Hadamard", {}, {wires[0]});
  runtime.MatrixOperation({1, 0, 0, {0, 1}}, {wires[0]}, true);
  runtime.NamedOperation("RX", {std::numbers::pi / 6}, {wires[0]});
  runtime.MatrixOperation({0, {0, 1}, {0, 1}, 0}, {wires[2]}, false, {wires[0]},
                          {false});
  runtime.NamedOperation("PauliX", {}, {wires[1]});
  const auto z0 = runtime.Observable(ObsId::PauliZ, {}, {wires[0]});
  const auto z2 = runtime.Observable(ObsId::PauliZ, {}, {wires[2]});
  const auto parity = runtime.TensorObservable({z0, z2});
  const auto identity = runtime.Observable(ObsId::Identity, {}, {});

  const std::array<size_t, 2> sizes{shots, 3};
  const std::array<size_t, 2> strides{3, 1};
  std::vector<double> samples(shots * 3);
  DataView<double, 2> sampleView(samples.data(), 0, sizes.data(),
                                 strides.data());
  runtime.Sample(sampleView);
  std::vector<int64_t> expectedCounts(8);
  for (size_t shot = 0; shot < shots; ++shot) {
    const auto q0 = sampleView(shot, 0);
    const auto q2 = sampleView(shot, 2);
    EXPECT_EQ(sampleView(shot, 1), 1);
    EXPECT_EQ(q0 + q2, 1);
    ++expectedCounts[static_cast<size_t>(4 * q0 + 2 + q2)];
  }
  std::vector<double> eigenvalues(8);
  std::vector<int64_t> counts(8);
  DataView<double, 1> eigenvalueView(eigenvalues);
  DataView<int64_t, 1> countView(counts);
  runtime.Counts(eigenvalueView, countView);
  EXPECT_EQ(eigenvalues, (std::vector<double>{0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(counts, expectedCounts);
  const auto p = static_cast<double>(expectedCounts[6]) / shots;
  EXPECT_NEAR(p, 0.75, 0.125);
  std::vector<double> probabilities(4);
  DataView<double, 1> probabilityView(probabilities);
  runtime.PartialProbs(probabilityView, {wires[2], wires[0]});
  EXPECT_EQ(probabilities, (std::vector<double>{0, p, 1 - p, 0}));
  EXPECT_EQ(runtime.Expval(z0), 1 - 2 * p);
  EXPECT_EQ(runtime.Var(z0), 1 - (1 - 2 * p) * (1 - 2 * p));
  EXPECT_EQ(runtime.Expval(parity), -1);
  EXPECT_EQ(runtime.Expval(identity), 1);
}

TEST(CatalystQDMI, TerminalReadoutPreservesWireOrder) {
  const auto device = openThreeQubitDdsimDevice();
  for (const auto format :
       {QDMI_PROGRAM_FORMAT_QASM3, QDMI_PROGRAM_FORMAT_QIRBASESTRING}) {
    QDMIDevice runtime(Context::create(device, {}, format));
    const auto wires = runtime.AllocateQubits(3);
    runtime.NamedOperation("PauliX", {}, {wires[1]});
    runtime.SetDeviceShots(2);
    std::vector<double> samples(6);
    const std::array<size_t, 2> sizes{2, 3};
    const std::array<size_t, 2> strides{3, 1};
    DataView<double, 2> view(samples.data(), 0, sizes.data(), strides.data());
    runtime.PartialSample(view, {wires[2], wires[0], wires[1]});
    EXPECT_EQ(samples, (std::vector<double>{0, 0, 1, 0, 0, 1}));
  }
}

TEST(CatalystQDMI, UntouchedWiresNeedNoSubmission) {
  const auto device = openThreeQubitDdsimDevice();
  auto& api =
      const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  const auto originalSubmit = api.device_job_submit;
  const auto restore =
      llvm::scope_exit([&] { api.device_job_submit = originalSubmit; });
  api.device_job_submit = [](QDMI_Device_Job) -> int {
    ADD_FAILURE() << "Untouched wires must not submit a provider job";
    return QDMI_ERROR_NOTSUPPORTED;
  };
  QDMIDevice runtime(Context::create(device));
  const auto wires = runtime.AllocateQubits(3);
  runtime.SetDeviceShots(2);
  std::vector<double> probabilities(8);
  DataView<double, 1> view(probabilities);
  runtime.Probs(view);
  EXPECT_EQ(probabilities, (std::vector<double>{1, 0, 0, 0, 0, 0, 0, 0}));
  EXPECT_THROW(runtime.NamedOperation("PauliX", {}, {wires[0]}),
               std::runtime_error);
}

TEST(CatalystQDMI, InvalidBasisStateLeavesRecordingUsable) {
  QDMIDevice runtime(Context::create(openThreeQubitDdsimDevice()));
  const auto wires = runtime.AllocateQubits(3);
  runtime.SetDeviceShots(4);
  std::vector<int8_t> bits{9, 1, 9, 2};
  const std::array<size_t, 1> sizes{2};
  const std::array<size_t, 1> strides{2};
  DataView<int8_t, 1> state(bits.data(), 1, sizes.data(), strides.data());
  std::vector<QubitIdType> prepared{wires[2], wires[0]};
  std::vector<QubitIdType> oneWire{wires[0]};
  EXPECT_THROW(runtime.SetBasisState(state, oneWire), std::runtime_error);
  EXPECT_THROW(runtime.SetBasisState(state, prepared), std::runtime_error);
  bits[3] = 0;
  runtime.SetBasisState(state, prepared);
  std::vector<double> probabilities(8);
  DataView<double, 1> probabilityView(probabilities);
  runtime.Probs(probabilityView);
  EXPECT_EQ(probabilities, (std::vector<double>{0, 1, 0, 0, 0, 0, 0, 0}));
}

TEST(CatalystQDMI, FactoryRetainsContextAndRejectsInvalidLifetimes) {
  auto context = Context::create(openThreeQubitDdsimDevice());
  const auto kwargs = "{'context': " + std::to_string(context->id()) + '}';
  auto runtime = std::unique_ptr<Catalyst::Runtime::QuantumDevice>(
      createDevice(kwargs.c_str()));
  context.reset();
  auto second = std::unique_ptr<Catalyst::Runtime::QuantumDevice>(
      createDevice(kwargs.c_str()));
  const auto wires = runtime->AllocateQubits(1);
  EXPECT_THROW(runtime->NamedOperation(
                   "RY", {std::numeric_limits<double>::quiet_NaN()}, wires),
               std::runtime_error);
  runtime->ReleaseQubits(wires);
  const auto replacement = runtime->AllocateQubits(1);
  EXPECT_THROW(runtime->NamedOperation("PauliX", {}, wires),
               std::runtime_error);
  runtime->ReleaseQubits(replacement);
  runtime.reset();
  second.reset();
  EXPECT_THROW(std::ignore = createDevice(kwargs.c_str()), std::runtime_error);
}

TEST(CatalystRecorder, ReleasesInternedAttributesPeriodically) {
  mqt::pennylane::CircuitRecorder recorder;
  std::shared_ptr<mlir::MLIRContext> firstContext;
  for (size_t recording = 0; recording <= 256; ++recording) {
    const auto wires = recorder.allocate(1);
    recorder.namedOperation("RX", {static_cast<double>(recording)}, wires);
    auto program = recorder.takeProgram();
    if (recording == 0) {
      firstContext = program.context();
    } else if (recording < 256) {
      EXPECT_EQ(program.context(), firstContext);
    } else {
      EXPECT_NE(program.context(), firstContext);
    }
    recorder.release(wires);
  }
}
