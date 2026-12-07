/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Device.cpp
/// The MQT QDMI device implementation for its DD-based simulator.

#include "qdmi/devices/dd/Device.hpp"

#include "dd/DDDefinitions.hpp"
#include "dd/DDpackageConfig.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/WorkerBudget.hpp"
#include "mqt_ddsim_qdmi/device.h"
#include "qdmi/common/Common.hpp"
#include "qdmi/common/Diagnostics.hpp"

#include "Operations.hpp"
#include "Worker.hpp"
#include "WorkerProtocol.hpp"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <charconv>
#include <chrono>
#include <complex>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {
template <class Callable>
auto guardDeviceCall(Callable&& callable) noexcept -> int {
  try {
    return std::forward<Callable>(callable)();
  } catch (const std::bad_alloc&) {
    return QDMI_ERROR_OUTOFMEM;
  } catch (...) {
    return QDMI_ERROR_FATAL;
  }
}

/// Result reconstruction never performs DD arithmetic.
///
/// Keep unused matrix storage and compute caches minimal while retaining normal
/// vector storage.
constexpr dd::DDPackageConfig RESULT_PACKAGE_CONFIG{
    .utMatNumBucket = 1,
    .utMatInitialAllocationSize = 1,
    .ctVecAddNumBucket = 1,
    .ctMatAddNumBucket = 1,
    .ctVecAddMagNumBucket = 1,
    .ctMatAddMagNumBucket = 1,
    .ctVecConjNumBucket = 1,
    .ctMatConjTransNumBucket = 1,
    .ctMatVecMultNumBucket = 1,
    .ctMatMatMultNumBucket = 1,
    .ctVecKronNumBucket = 1,
    .ctMatKronNumBucket = 1,
    .ctMatTraceNumBucket = 1,
    .ctVecInnerProdNumBucket = 1,
};

constexpr uintptr_t OFFSET = 0x10000U;
constexpr auto MAX_QUBITS = std::numeric_limits<dd::Qubit>::max();

constexpr auto ARBITRARY_POSITIVE_CONTROLS_METADATA =
    "mqt.compiler-target.v1:arbitrary-positive-controls";

constexpr std::array SUPPORTED_PROGRAM_FORMATS = {
    QDMI_PROGRAM_FORMAT_QASM2,
    QDMI_PROGRAM_FORMAT_QASM3,
    QDMI_PROGRAM_FORMAT_QIRBASESTRING,
    QDMI_PROGRAM_FORMAT_QIRBASEMODULE,
    QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
    QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE,
};

[[nodiscard]] auto reportEmptyResult(size_t* sizeRet) -> QDMI_STATUS {
  if (sizeRet != nullptr) {
    *sizeRet = 0;
  }
  return QDMI_SUCCESS;
}

} // namespace

namespace qdmi::dd {
namespace {
struct ProgramResult {
  std::optional<std::string> qirOutput_;
  std::optional<OutputTemplate> outputTemplate_;
  /// Comma-terminated QIR outcomes aligned with output records.
  std::string shots_;
  /// Histogram outcomes stay compact until serialized into a SHOTS buffer.
  std::map<std::string, size_t> compactCounts_;

  /// QIR histogram keys borrow from shots_.
  std::map<std::string_view, size_t> counts_;
  std::once_flag countsOnce_;

  /// Retains state bytes until the first state or probability query.
  std::optional<std::string> serializedState_;
  uint32_t stateQubits_ = 0;
  std::once_flag stateOnce_;
  QDMI_STATUS stateStatus_ = QDMI_ERROR_NOTSUPPORTED;

  /// Owns the state nodes after successful deserialization.
  std::unique_ptr<::dd::Package> dd_;

  /// The retained state, valid while dd_ owns its nodes.
  ::dd::VectorDD stateVecDD_{};

  /// Number of amplitudes visited by the sparse result traversal.
  size_t sparseAmplitudeCount_ = 0;
  std::once_flag sparseAmplitudeCountOnce_;

  auto materializeState() -> QDMI_STATUS;

  /// Materialize the QIR stream directly into the caller's buffer.
  auto getQIROutput(size_t size, void* data, size_t* sizeRet) const
      -> QDMI_STATUS;

  /// Translate counts to QDMI histogram
  auto getHistogram(QDMI_Job_Result result, size_t size, void* data,
                    size_t* sizeRet) -> QDMI_STATUS;

  /// Copy outcomes to the QDMI comma-separated shot representation.
  auto getShots(size_t size, void* data, size_t* sizeRet) const -> QDMI_STATUS;

  /// Write dense amplitudes or probabilities into the caller's buffer.
  auto getDenseResults(QDMI_Job_Result result, size_t size, void* data,
                       size_t* sizeRet) const -> QDMI_STATUS;

  /// Translate the state vector DD to sparse representations for QDMI
  auto getSparseResults(QDMI_Job_Result result, size_t size, void* data,
                        size_t* sizeRet) -> QDMI_STATUS;

  auto getResults(QDMI_Job_Result result, size_t size, void* data,
                  size_t* sizeRet) -> QDMI_STATUS;
};

} // namespace

struct Execution {
  struct Program {
    std::string code;
    QDMI_Job_Status status = QDMI_JOB_STATUS_CREATED;
    bool cancelRequested = false;
    std::shared_ptr<Worker> worker;
    std::unique_ptr<ProgramResult> result;
  };
  std::mutex mutex;
  std::condition_variable completed;
  QDMI_Job_Status status = QDMI_JOB_STATUS_CREATED;
  size_t remaining = 0;
  std::vector<Program> programs;
  std::unique_ptr<llvm::raw_fd_ostream> programTrace;
  size_t workerLimit = 0;

  /// Called under mutex once a program has stopped or a queued program is
  /// cancelled.
  void finish(size_t index, size_t grant = 0) {
    if (programTrace) {
      const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
      *programTrace << now << '\t' << index << '\t' << programs[index].status
                    << '\t' << workerLimit << '\t' << grant << '\n';
      programTrace->flush();
      if (remaining == 1 || programTrace->has_error()) {
        programTrace->close();
        if (programTrace->has_error()) {
          qdmi::diagnostics::error("Could not write DDSIM program trace: {0}",
                                   programTrace->error().message());
          programTrace->clear_error();
        }
        programTrace.reset();
      }
    }
    if (--remaining != 0) {
      return;
    }
    status = QDMI_JOB_STATUS_DONE;
    for (const auto& program : programs) {
      if (program.status == QDMI_JOB_STATUS_FAILED) {
        status = QDMI_JOB_STATUS_FAILED;
        break;
      }
      if (program.status == QDMI_JOB_STATUS_CANCELED) {
        status = QDMI_JOB_STATUS_CANCELED;
      }
    }
    completed.notify_all();
  }
};

namespace {
struct Executor {
  ::dd::WorkerBudget budget;
  WorkerPool workers;
  llvm::DefaultThreadPool threads{llvm::heavyweight_hardware_concurrency(
      static_cast<unsigned>(budget.limit()))};

  ~Executor() { workers.shutdown(); }
};
Executor& executor() {
  static Executor instance;
  return instance;
}
} // namespace
} // namespace qdmi::dd

namespace qdmi::dd {
Device::Device() : name_("MQT Core DDSIM QDMI Device") {}
auto Device::sessionAlloc(MQT_DDSIM_QDMI_Device_Session* session)
    -> QDMI_STATUS {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  *session = nullptr;
  auto uniqueSession = std::make_unique<MQT_DDSIM_QDMI_Device_Session_impl_d>();
  const std::scoped_lock<std::mutex> lock(sessionsMutex_);
  sessions_.push_back(uniqueSession.get());
  *session = uniqueSession.release();
  return QDMI_SUCCESS;
}
auto Device::sessionFree(MQT_DDSIM_QDMI_Device_Session session) -> void {
  if (session != nullptr) {
    std::unique_lock lock(sessionsMutex_);
    const std::unique_ptr<MQT_DDSIM_QDMI_Device_Session_impl_d> removed(
        sessions_.remove(*session));
    lock.unlock(); // Job destruction can wait for running programs.
  }
}
auto Device::queryProperty(const QDMI_Device_Property prop, const size_t size,
                           void* value, size_t* sizeRet) const -> QDMI_STATUS {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(prop, QDMI_DEVICE_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (prop) {
  case QDMI_DEVICE_PROPERTY_NAME:
    return writeString(name_, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_VERSION:
    // NOLINTNEXTLINE(misc-include-cleaner)
    return writeString(MQT_CORE_VERSION, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_LIBRARYVERSION:
    // NOLINTNEXTLINE(misc-include-cleaner)
    return writeString(QDMI_VERSION, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_STATUS:
    return writeValue(runningJobs_.load() == 0 ? QDMI_DEVICE_STATUS_IDLE
                                               : QDMI_DEVICE_STATUS_BUSY,
                      size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_LENGTHUNIT:
    return writeString("um", size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_DURATIONUNIT:
    return writeString("ns", size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_LENGTHSCALEFACTOR:
  case QDMI_DEVICE_PROPERTY_DURATIONSCALEFACTOR:
    return writeValue(1.0, size, value, sizeRet);
  // Target facts that QDMI v1.3 cannot encode compactly.
  // TODO(#2093): Remove this compatibility marker when QDMI standardizes
  // explicit unrestricted connectivity and operation applicability.
  case QDMI_DEVICE_PROPERTY_CUSTOM2:
    return writeString("mqt.compiler-target.v1:all-to-all-homogeneous", size,
                       value, sizeRet);
  case QDMI_DEVICE_PROPERTY_CUSTOM3:
    return writeString(
        R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching"},{"id":"counted-iteration"},{"id":"conditional-loop"},{"id":"multiway-branching"},{"id":"classical-assignment"},{"id":"qir.dynamic-qubit-management"},{"id":"qir.dynamic-result-management"},{"id":"qir.arrays"},{"id":"qir.ir-functions"},{"id":"qir.multiple-return-points"},{"id":"qir.int-computations"},{"id":"qir.float-computations"}]})",
        size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS:
    return writeList(SUPPORTED_PROGRAM_FORMATS, size, value, sizeRet);
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}

auto Device::generateUniqueID() -> int {
  const std::scoped_lock<std::mutex> lock(rngMutex_);
  return dis_(rng_);
}
auto Device::increaseRunningJobs() -> void { ++runningJobs_; }
auto Device::decreaseRunningJobs() -> void { --runningJobs_; }

} // namespace qdmi::dd

MQT_DDSIM_QDMI_Device_Session_impl_d::MQT_DDSIM_QDMI_Device_Session_impl_d()
    : qubitsNum_(MAX_QUBITS) {}

auto MQT_DDSIM_QDMI_Device_Session_impl_d::init() -> QDMI_STATUS {
  if (status_ != Status::ALLOCATED) {
    return QDMI_ERROR_BADSTATE;
  }
  operations_.clear();
  operations_.reserve(qdmi::dd::OPERATIONS.size());
  for (const auto& operation : qdmi::dd::OPERATIONS) {
    if (operation.numSites <= qubitsNum_) {
      operations_.push_back(&operation);
    }
  }
  status_ = Status::INITIALIZED;
  return QDMI_SUCCESS;
}
auto MQT_DDSIM_QDMI_Device_Session_impl_d::setParameter(
    const QDMI_Device_Session_Parameter param, const size_t size,
    const void* value) -> QDMI_STATUS {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(param, QDMI_DEVICE_SESSION_PARAMETER)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (status_ != Status::ALLOCATED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (param != QDMI_DEVICE_SESSION_PARAMETER_CUSTOM1) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  if (value == nullptr) {
    return QDMI_SUCCESS;
  }
  const std::span bytes{static_cast<const char*>(value), size};
  if (bytes.back() != '\0') {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  uint16_t width = 0;
  const auto* end = &bytes.back();
  const auto parsed = std::from_chars(bytes.data(), end, width);
  if (parsed.ec != std::errc{} || parsed.ptr != end || width == 0) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  qubitsNum_ = width;
  return QDMI_SUCCESS;
}
auto MQT_DDSIM_QDMI_Device_Session_impl_d::createDeviceJob(
    // NOLINTNEXTLINE(readability-non-const-parameter)
    MQT_DDSIM_QDMI_Device_Job* job) -> QDMI_STATUS {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  *job = nullptr;
  if (status_ == Status::ALLOCATED) {
    return QDMI_ERROR_BADSTATE;
  }
  auto uniqueJob = std::make_unique<MQT_DDSIM_QDMI_Device_Job_impl_d>(this);
  const std::scoped_lock<std::mutex> lock(jobsMutex_);
  jobs_.push_back(uniqueJob.get());
  *job = uniqueJob.release();
  return QDMI_SUCCESS;
}
auto MQT_DDSIM_QDMI_Device_Session_impl_d::freeDeviceJob(
    MQT_DDSIM_QDMI_Device_Job job) -> void {
  if (job != nullptr) {
    std::unique_lock lock(jobsMutex_);
    const std::unique_ptr<MQT_DDSIM_QDMI_Device_Job_impl_d> removed(
        jobs_.remove(*job));
    lock.unlock(); // Do not block other jobs while this one finishes.
  }
}
auto MQT_DDSIM_QDMI_Device_Session_impl_d::queryDeviceProperty(
    const QDMI_Device_Property prop, const size_t size, void* value,
    size_t* sizeRet) const -> QDMI_STATUS {
  if (status_ != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(prop, QDMI_DEVICE_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (prop) {
  case QDMI_DEVICE_PROPERTY_QUBITSNUM:
    return qdmi::writeValue(size_t{qubitsNum_}, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_SITES:
    return qdmi::writeResult<MQT_DDSIM_QDMI_Site>(
        qubitsNum_, size, value, sizeRet, [](auto output) {
          for (auto [index, site] : llvm::enumerate(output)) {
            site = reinterpret_cast<MQT_DDSIM_QDMI_Site>(OFFSET + index);
          }
        });
  case QDMI_DEVICE_PROPERTY_OPERATIONS:
    return qdmi::writeList(operations_, size, value, sizeRet);
  default:
    return qdmi::dd::Device::get().queryProperty(prop, size, value, sizeRet);
  }
}
auto MQT_DDSIM_QDMI_Device_Session_impl_d::querySiteProperty(
    MQT_DDSIM_QDMI_Site site, const QDMI_Site_Property prop, const size_t size,
    void* value, size_t* sizeRet) const -> QDMI_STATUS {
  if (status_ != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (site == nullptr || (value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(prop, QDMI_SITE_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const auto id = reinterpret_cast<uintptr_t>(site) - OFFSET;
  if (id >= qubitsNum_) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  static_assert(sizeof(uintptr_t) == sizeof(size_t));
  return prop == QDMI_SITE_PROPERTY_INDEX
             ? qdmi::writeValue(size_t{id}, size, value, sizeRet)
             : QDMI_ERROR_NOTSUPPORTED;
}
auto MQT_DDSIM_QDMI_Device_Session_impl_d::queryOperationProperty(
    MQT_DDSIM_QDMI_Operation operation, const size_t numSites,
    const MQT_DDSIM_QDMI_Site* sites, const size_t numParams,
    const double* params, const QDMI_Operation_Property prop, const size_t size,
    void* value, size_t* sizeRet) const -> QDMI_STATUS {
  if (status_ != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (operation == nullptr || (sites != nullptr && numSites == 0) ||
      (params != nullptr && numParams == 0) ||
      (value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(prop, QDMI_OPERATION_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (sites != nullptr &&
      std::ranges::any_of(std::span(sites, numSites), [&](auto site) {
        return reinterpret_cast<uintptr_t>(site) - OFFSET >= qubitsNum_;
      })) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const auto& [operationName, operationNumSites, operationNumParams, isVariadic,
               supportsArbitraryPositiveControls] =
      *reinterpret_cast<const qdmi::dd::OperationInfo*>(operation);
  if (prop == QDMI_OPERATION_PROPERTY_NAME) {
    return qdmi::writeString(operationName, size, value, sizeRet);
  }
  if (!isVariadic && sites != nullptr && operationNumSites != numSites) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (prop) {
  case QDMI_OPERATION_PROPERTY_QUBITSNUM:
    return isVariadic
               ? QDMI_ERROR_NOTSUPPORTED
               : qdmi::writeValue(operationNumSites, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_PARAMETERSNUM:
    return qdmi::writeValue(operationNumParams, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_FIDELITY:
    return qdmi::writeValue(1.0, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_CUSTOM1:
    return supportsArbitraryPositiveControls
               ? qdmi::writeString(ARBITRARY_POSITIVE_CONTROLS_METADATA, size,
                                   value, sizeRet)
               : QDMI_ERROR_NOTSUPPORTED;
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}
MQT_DDSIM_QDMI_Device_Job_impl_d::MQT_DDSIM_QDMI_Device_Job_impl_d(
    MQT_DDSIM_QDMI_Device_Session_impl_d* session)
    : session_(session), id_(qdmi::dd::Device::get().generateUniqueID()),
      execution_(std::make_shared<qdmi::dd::Execution>()) {}
MQT_DDSIM_QDMI_Device_Job_impl_d::~MQT_DDSIM_QDMI_Device_Job_impl_d() {
  std::ignore = wait(0);
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::free() -> void {
  session_->freeDeviceJob(this);
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::setParameter(
    const QDMI_Device_Job_Parameter param, const size_t size, const void* value)
    -> QDMI_STATUS {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(param, QDMI_DEVICE_JOB_PARAMETER)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const std::scoped_lock lock(execution_->mutex);
  if (execution_->status != QDMI_JOB_STATUS_CREATED) {
    return QDMI_ERROR_BADSTATE;
  }
  switch (param) {
  case QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM:
    if (value != nullptr) {
      if (size != sizeof(size_t)) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      numShots_ = *static_cast<const size_t*>(value);
    }
    return QDMI_SUCCESS;
  case QDMI_DEVICE_JOB_PARAMETER_SEED:
    if (value == nullptr) {
      return QDMI_SUCCESS;
    }
    if (size != sizeof(uint32_t)) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    seed_ = *static_cast<const uint32_t*>(value);
    return QDMI_SUCCESS;
  case QDMI_DEVICE_JOB_PARAMETER_CUSTOM2:
    if (value == nullptr) {
      return QDMI_SUCCESS;
    }
    if (size != sizeof(bool)) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    captureQIROutput_ = *static_cast<const bool*>(value);
    return QDMI_SUCCESS;
  case QDMI_DEVICE_JOB_PARAMETER_CUSTOM3:
    if (value == nullptr) {
      return QDMI_SUCCESS;
    }
    if (size == sizeof(int)) {
      const auto requested = *static_cast<const int*>(value);
      if (requested < 0) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      maxWorkers_ = static_cast<size_t>(requested);
      return QDMI_SUCCESS;
    }
    if (size == sizeof(size_t)) {
      maxWorkers_ = *static_cast<const size_t*>(value);
      return QDMI_SUCCESS;
    }
    return QDMI_ERROR_INVALIDARGUMENT;
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::setPrograms(
    const QDMI_Program_Format format, size_t count, const size_t* sizes,
    const void* const* programs) -> QDMI_STATUS {
  if (count == 0 || QDMI_IS_INVALID_ENUM_VALUE(format, QDMI_PROGRAM_FORMAT)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const std::scoped_lock lock(execution_->mutex);
  if (execution_->status != QDMI_JOB_STATUS_CREATED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (std::ranges::find(SUPPORTED_PROGRAM_FORMATS, format) ==
      SUPPORTED_PROGRAM_FORMATS.end()) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  if (programs == nullptr) {
    return QDMI_SUCCESS;
  }
  if (sizes == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const bool text = format != QDMI_PROGRAM_FORMAT_QIRBASEMODULE &&
                    format != QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE;
  const std::span programSizes{sizes, count};
  const std::span programPointers{programs, count};
  std::vector<qdmi::dd::Execution::Program> copied;
  copied.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    if (programPointers[i] == nullptr || programSizes[i] == 0) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    std::string_view bytes(static_cast<const char*>(programPointers[i]),
                           programSizes[i]);
    if (text) {
      if (bytes.back() != '\0') {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      bytes.remove_suffix(1);
      if (bytes.find('\0') != std::string_view::npos) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
    }
    copied.push_back({.code = std::string(bytes)});
  }
  execution_->programs = std::move(copied);
  format_ = format;
  return QDMI_SUCCESS;
}

auto MQT_DDSIM_QDMI_Device_Job_impl_d::getProgram(const size_t programIndex,
                                                  const size_t size, void* data,
                                                  size_t* sizeRet) const
    -> QDMI_STATUS {
  const std::scoped_lock lock(execution_->mutex);
  if (execution_->programs.empty()) {
    return QDMI_ERROR_BADSTATE;
  }
  if (programIndex >= execution_->programs.size()) {
    return QDMI_ERROR_OUTOFRANGE;
  }
  const auto& program = execution_->programs[programIndex].code;
  const bool text = format_ != QDMI_PROGRAM_FORMAT_QIRBASEMODULE &&
                    format_ != QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE;
  return qdmi::writeResult<char>(program.size() + (text ? 1U : 0U), size, data,
                                 sizeRet, [&](std::span<char> output) {
                                   std::ranges::copy(program, output.begin());
                                   if (text) {
                                     output.back() = '\0';
                                   }
                                 });
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::getProgramStatus(
    const size_t programIndex, QDMI_Job_Status* status) const -> QDMI_STATUS {
  if (status == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const std::scoped_lock lock(execution_->mutex);
  if (execution_->programs.empty()) {
    return QDMI_ERROR_BADSTATE;
  }
  if (programIndex >= execution_->programs.size()) {
    return QDMI_ERROR_OUTOFRANGE;
  }
  *status = execution_->programs[programIndex].status;
  return QDMI_SUCCESS;
}

auto MQT_DDSIM_QDMI_Device_Job_impl_d::queryProperty(
    const QDMI_Device_Job_Property prop, const size_t size, void* value,
    size_t* sizeRet) const -> QDMI_STATUS {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(prop, QDMI_DEVICE_JOB_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const std::scoped_lock lock(execution_->mutex);
  if (execution_->programs.empty() &&
      prop == QDMI_DEVICE_JOB_PROPERTY_PROGRAMSNUM) {
    return QDMI_ERROR_BADSTATE;
  }
  if (prop == QDMI_DEVICE_JOB_PROPERTY_PROGRAMFORMAT &&
      format_ == QDMI_PROGRAM_FORMAT_MAX) {
    return QDMI_ERROR_BADSTATE;
  }
  switch (prop) {
  case QDMI_DEVICE_JOB_PROPERTY_ID:
    return qdmi::writeString(std::to_string(id_), size, value, sizeRet);
  case QDMI_DEVICE_JOB_PROPERTY_PROGRAMFORMAT:
    return qdmi::writeValue(format_, size, value, sizeRet);
  case QDMI_DEVICE_JOB_PROPERTY_SEED:
    return seed_ ? qdmi::writeValue(*seed_, size, value, sizeRet)
                 : QDMI_ERROR_BADSTATE;
  case QDMI_DEVICE_JOB_PROPERTY_SHOTSNUM:
    return qdmi::writeValue(numShots_, size, value, sizeRet);
  case QDMI_DEVICE_JOB_PROPERTY_PROGRAMSNUM:
    return qdmi::writeValue(execution_->programs.size(), size, value, sizeRet);
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::submit() -> QDMI_STATUS {
  const auto execution = execution_;
  const std::scoped_lock lock(execution->mutex);
  if (execution->status != QDMI_JOB_STATUS_CREATED ||
      execution->programs.empty()) {
    return QDMI_ERROR_BADSTATE;
  }
  if (captureQIROutput_ &&
      (numShots_ == 0 || format_ == QDMI_PROGRAM_FORMAT_QASM2 ||
       format_ == QDMI_PROGRAM_FORMAT_QASM3)) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  auto& executor = qdmi::dd::executor();
  // A trace path belongs to one job; never append to another job's records.
  if (const char* path = std::getenv("MQT_CORE_DDSIM_PROGRAM_TRACE")) {
    if (*path == '\0' || std::string_view(path) == "-") {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    std::error_code error;
    auto trace = std::make_unique<llvm::raw_fd_ostream>(
        path, error, llvm::sys::fs::CD_CreateNew);
    if (error) {
      qdmi::diagnostics::error("Could not create DDSIM program trace: {0}",
                               error.message());
      return QDMI_ERROR_FATAL;
    }
    execution->programTrace = std::move(trace);
  }
  execution->workerLimit = executor.budget.limit();
  const size_t perProgramLimit =
      std::max(size_t{1}, executor.budget.limit() / execution->programs.size());
  const size_t shotLimit = std::max(size_t{1}, numShots_);
  const size_t requested =
      maxWorkers_ == 0 ? shotLimit : std::min(maxWorkers_, shotLimit);
  execution->remaining = execution->programs.size();
  execution->status = QDMI_JOB_STATUS_QUEUED;
  for (auto& program : execution->programs) {
    program.status = QDMI_JOB_STATUS_QUEUED;
  }
  for (size_t index = 0; index < execution->programs.size(); ++index) {
    try {
      qdmi::dd::WorkerRequest request{
          .format = static_cast<int32_t>(format_),
          .shots = numShots_,
          .seed = seed_ ? std::optional{*seed_ + static_cast<uint32_t>(index)}
                        : std::nullopt,
          .captureOutput = captureQIROutput_,
          .maxWorkers =
              seed_ ? requested : std::min(requested, perProgramLimit),
          .automaticWorkers = maxWorkers_ == 0,
          .maxQubits = session_->qubitsNum(),
      };
      executor.threads.async([pending = std::weak_ptr(execution), index,
                              request, perProgramLimit, &executor]() mutable {
        size_t grant = executor.budget.reserve(1);
        const llvm::scope_exit releaseSlots(
            [&] { executor.budget.release(grant); });
        const auto execution = pending.lock();
        if (!execution) {
          return;
        }
        std::shared_ptr<qdmi::dd::Worker> worker;
        {
          const std::scoped_lock guard(execution->mutex);
          auto& program = execution->programs[index];
          if (program.status != QDMI_JOB_STATUS_QUEUED) {
            return;
          }
          request.program = program.code;
          program.status = QDMI_JOB_STATUS_RUNNING;
          execution->status = QDMI_JOB_STATUS_RUNNING;
        }
        auto& device = qdmi::dd::Device::get();
        device.increaseRunningJobs();
        bool reusable = false;
        std::unique_ptr<qdmi::dd::ProgramResult> result;
        const llvm::scope_exit completed([&] {
          {
            const std::scoped_lock guard(execution->mutex);
            auto& program = execution->programs[index];
            program.worker.reset();
            reusable = reusable && !program.cancelRequested;
          }
          if (worker) {
            try {
              executor.workers.release(worker, reusable);
            } catch (const std::exception& error) {
              result.reset();
              worker->terminate();
              qdmi::diagnostics::error("Could not release DDSIM worker: {0}",
                                       error.what());
            }
          }
          device.decreaseRunningJobs();
          const std::scoped_lock guard(execution->mutex);
          auto& program = execution->programs[index];
          if (program.cancelRequested) {
            program.status = QDMI_JOB_STATUS_CANCELED;
          } else {
            program.status =
                result ? QDMI_JOB_STATUS_DONE : QDMI_JOB_STATUS_FAILED;
            program.result = std::move(result);
          }
          execution->finish(index, grant);
        });
        try {
          {
            const std::scoped_lock guard(execution->mutex);
            auto& program = execution->programs[index];
            if (program.cancelRequested) {
              return;
            }
            worker = executor.workers.acquire();
            program.worker = worker;
          }
          qdmi::dd::WorkerResponse response;
          reusable =
              worker && worker->execute(request, response, [&](size_t desired) {
                grant = executor.budget.reserve(
                    std::min(desired, perProgramLimit), grant);
                return grant;
              });
          executor.budget.release(grant - 1);
          grant = 1;
          uint64_t remaining = request.shots;
          bool validCounts = response.shotCount == 0;
          for (const auto& entry : response.counts) {
            const auto count = entry.second;
            if (count == 0 || count > remaining) {
              validCounts = false;
              break;
            }
            remaining -= count;
          }
          validCounts &= remaining == 0;
          const bool qasm = request.format == QDMI_PROGRAM_FORMAT_QASM2 ||
                            request.format == QDMI_PROGRAM_FORMAT_QASM3;
          const bool compact = !response.output && !response.outputTemplate &&
                               response.shotCount == 0;
          const bool validSamples =
              (qasm || compact) && request.shots != 0
                  ? validCounts
                  : response.counts.empty() &&
                        response.shotCount == request.shots;
          if (reusable && response.succeeded && validSamples) {
            result = std::make_unique<qdmi::dd::ProgramResult>();
            result->shots_ = std::move(response.shots);
            result->compactCounts_ = std::move(response.counts);
            result->qirOutput_ = std::move(response.output);
            result->outputTemplate_ = std::move(response.outputTemplate);
            result->serializedState_ = std::move(response.state);
            result->stateQubits_ = response.qubits;
          }
        } catch (const std::exception& error) {
          result.reset();
          reusable = false;
          qdmi::diagnostics::error("DDSIM worker failed: {0}", error.what());
        }
      });
    } catch (const std::exception& error) {
      execution->programs[index].status = QDMI_JOB_STATUS_FAILED;
      execution->finish(index);
      qdmi::diagnostics::error("Could not schedule DDSIM program: {0}",
                               error.what());
    }
  }
  return QDMI_SUCCESS;
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::cancel() -> QDMI_STATUS {
  std::vector<std::shared_ptr<qdmi::dd::Worker>> workers;
  {
    const std::scoped_lock lock(execution_->mutex);
    if (execution_->status == QDMI_JOB_STATUS_DONE ||
        execution_->status == QDMI_JOB_STATUS_FAILED) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    if (execution_->status == QDMI_JOB_STATUS_CREATED) {
      for (auto& program : execution_->programs) {
        program.status = QDMI_JOB_STATUS_CANCELED;
      }
      execution_->status = QDMI_JOB_STATUS_CANCELED;
      return QDMI_SUCCESS;
    }
    for (size_t index = 0; index < execution_->programs.size(); ++index) {
      auto& program = execution_->programs[index];
      if (program.status == QDMI_JOB_STATUS_QUEUED) {
        program.status = QDMI_JOB_STATUS_CANCELED;
        execution_->finish(index);
      } else if (program.status == QDMI_JOB_STATUS_RUNNING) {
        program.cancelRequested = true;
        if (program.worker) {
          workers.push_back(program.worker);
        }
      }
    }
  }
  for (const auto& worker : workers) {
    worker->terminate();
  }
  return wait(0);
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::check(QDMI_Job_Status* status) const
    -> QDMI_STATUS {
  if (status == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const std::scoped_lock lock(execution_->mutex);
  *status = execution_->status;
  return QDMI_SUCCESS;
}
auto MQT_DDSIM_QDMI_Device_Job_impl_d::wait(size_t timeout) const
    -> QDMI_STATUS {
  std::unique_lock lock(execution_->mutex);
  if (execution_->status == QDMI_JOB_STATUS_CREATED) {
    return QDMI_ERROR_BADSTATE;
  }
  const auto complete = [&] { return execution_->remaining == 0; };
  if (timeout == 0) {
    execution_->completed.wait(lock, complete);
  } else if (!execution_->completed.wait_for(
                 lock, std::chrono::seconds(timeout), complete)) {
    return QDMI_ERROR_TIMEOUT;
  }
  return QDMI_SUCCESS;
}
auto qdmi::dd::ProgramResult::materializeState() -> QDMI_STATUS {
  std::call_once(stateOnce_, [this] {
    if (!serializedState_) {
      return;
    }
    stateStatus_ = QDMI_ERROR_FATAL;
    auto package = ::dd::Package::create(stateQubits_, RESULT_PACKAGE_CONFIG);
    if (!package) {
      qdmi::diagnostics::error("DDSIM state result failed: {0}",
                               llvm::toString(package.takeError()));
      serializedState_.reset();
      return;
    }
    auto state = (*package)->deserialize<::dd::vNode>(*serializedState_, true);
    if (!state) {
      qdmi::diagnostics::error("DDSIM state result failed: {0}",
                               llvm::toString(state.takeError()));
      serializedState_.reset();
      return;
    }
    const auto qubits =
        state->isTerminal() ? 0U : static_cast<uint32_t>(state->p->v) + 1;
    if (qubits != stateQubits_) {
      serializedState_.reset();
      return;
    }
    (*package)->incRef(*state);
    stateVecDD_ = *state;
    dd_ = std::move(*package);
    serializedState_.reset();
    stateStatus_ = QDMI_SUCCESS;
  });
  return stateStatus_;
}

auto qdmi::dd::ProgramResult::getShots(const size_t size, void* data,
                                       size_t* sizeRet) const -> QDMI_STATUS {
  size_t required = shots_.size();
  if (!compactCounts_.empty()) {
    for (const auto& [shot, count] : compactCounts_) {
      const auto width = shot.size() + 1;
      if (count > (std::numeric_limits<size_t>::max() - required) / width) {
        return QDMI_ERROR_OUTOFMEM;
      }
      required += count * width;
    }
  }
  return writeResult<char>(
      required, size, data, sizeRet, [&](std::span<char> output) {
        if (compactCounts_.empty()) {
          std::ranges::copy(shots_, output.begin());
        } else {
          auto next = output.begin();
          for (const auto& [shot, count] : compactCounts_) {
            for (size_t i = 0; i < count; ++i) {
              next = std::ranges::copy(shot, next).out;
              *next++ = ',';
            }
          }
        }
        if (!output.empty()) {
          output.back() = '\0';
        }
      });
}
auto qdmi::dd::ProgramResult::getHistogram(const QDMI_Job_Result result,
                                           const size_t size, void* data,
                                           size_t* sizeRet) -> QDMI_STATUS {
  if (compactCounts_.empty()) {
    std::call_once(countsOnce_, [this] {
      decltype(counts_) counts;
      std::string_view remaining(shots_);
      while (!remaining.empty()) {
        const auto delimiter = remaining.find(',');
        ++counts[remaining.substr(0, delimiter)];
        remaining.remove_prefix(delimiter + 1);
      }
      counts_ = std::move(counts);
    });
  }
  const auto writeHistogram = [&](const auto& counts) -> QDMI_STATUS {
    if (counts.empty() ||
        (counts.size() == 1 && counts.begin()->first.empty())) {
      return reportEmptyResult(sizeRet);
    }
    if (result == QDMI_JOB_RESULT_HIST_VALUES) {
      return writeResult<size_t>(
          counts.size(), size, data, sizeRet, [&](std::span<size_t> output) {
            std::ranges::copy(counts | std::views::values, output.begin());
          });
    }
    const size_t keysSize =
        std::accumulate(counts.begin(), counts.end(), size_t{0},
                        [](const size_t total, const auto& entry) {
                          return total + entry.first.size() + 1;
                        });
    return writeResult<char>(
        keysSize, size, data, sizeRet, [&](std::span<char> output) {
          auto next = output.begin();
          for (const auto& key : counts | std::views::keys) {
            next = std::ranges::copy(key, next).out;
            *next++ = ',';
          }
          output.back() = '\0';
        });
  };
  return compactCounts_.empty() ? writeHistogram(counts_)
                                : writeHistogram(compactCounts_);
}
auto qdmi::dd::ProgramResult::getDenseResults(const QDMI_Job_Result result,
                                              const size_t size, void* data,
                                              size_t* sizeRet) const
    -> QDMI_STATUS {
  const auto numQubits = stateVecDD_.isTerminal()
                             ? 0U
                             : static_cast<size_t>(stateVecDD_.p->v) + 1U;
  const bool probabilities = result == QDMI_JOB_RESULT_PROBABILITIES_DENSE;
  const size_t components = probabilities ? 1 : 2;
  if (numQubits + components > std::numeric_limits<size_t>::digits) {
    return QDMI_ERROR_OUTOFMEM;
  }
  return writeResult<double>(
      components << numQubits, size, data, sizeRet,
      [&](std::span<double> output) {
        std::ranges::fill(output, 0.);
        llvm::cantFail(::dd::traverseVector(
            stateVecDD_,
            [&output, probabilities](const size_t index,
                                     const std::complex<::dd::fp>& amplitude) {
              if (probabilities) {
                output[index] = std::norm(amplitude);
              } else {
                output[2 * index] = amplitude.real();
                output[(2 * index) + 1] = amplitude.imag();
              }
            }));
      });
}
auto qdmi::dd::ProgramResult::getSparseResults(const QDMI_Job_Result result,
                                               const size_t size, void* data,
                                               size_t* sizeRet) -> QDMI_STATUS {
  const auto numQubits = stateVecDD_.isTerminal()
                             ? 0U
                             : static_cast<size_t>(stateVecDD_.p->v) + 1U;
  if (numQubits > std::numeric_limits<size_t>::digits) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  std::call_once(sparseAmplitudeCountOnce_, [this] {
    llvm::SmallDenseMap<const ::dd::vNode*, size_t, 64> counts;
    const auto count = [&counts](const auto& self,
                                 const ::dd::vNode* node) -> size_t {
      if (::dd::vNode::isTerminal(node)) {
        return 1;
      }
      if (const auto it = counts.find(node); it != counts.end()) {
        return it->second;
      }
      size_t total = 0;
      for (const auto& edge : node->e) {
        if (!edge.w.exactlyZero()) {
          total = llvm::SaturatingAdd(total, self(self, edge.p));
        }
      }
      counts.try_emplace(node, total);
      return total;
    };
    sparseAmplitudeCount_ = count(count, stateVecDD_.p);
  });
  if (sparseAmplitudeCount_ == 0) {
    return reportEmptyResult(sizeRet);
  }
  if (result == QDMI_JOB_RESULT_STATEVECTOR_SPARSE_KEYS ||
      result == QDMI_JOB_RESULT_PROBABILITIES_SPARSE_KEYS) {
    if (sparseAmplitudeCount_ >
        std::numeric_limits<size_t>::max() / (numQubits + 1)) {
      return QDMI_ERROR_OUTOFMEM;
    }
    return writeResult<char>(
        sparseAmplitudeCount_ * (numQubits + 1), size, data, sizeRet,
        [&](std::span<char> output) {
          auto next = output.begin();
          llvm::cantFail(::dd::traverseVector(
              stateVecDD_, [&next, numQubits](const size_t index,
                                              const std::complex<::dd::fp>&) {
                for (size_t j = numQubits; j > 0; --j) {
                  *next++ = ((index >> (j - 1)) & 1U) != 0U ? '1' : '0';
                }
                *next++ = ',';
              }));
          output.back() = '\0';
        });
  }
  const bool complex = result == QDMI_JOB_RESULT_STATEVECTOR_SPARSE_VALUES;
  const size_t components = complex ? 2 : 1;
  if (sparseAmplitudeCount_ > std::numeric_limits<size_t>::max() / components) {
    return QDMI_ERROR_OUTOFMEM;
  }
  return writeResult<double>(
      sparseAmplitudeCount_ * components, size, data, sizeRet,
      [&](std::span<double> output) {
        auto next = output.begin();
        llvm::cantFail(::dd::traverseVector(
            stateVecDD_, [&next, complex](const size_t,
                                          const std::complex<::dd::fp>& value) {
              if (complex) {
                *next++ = value.real();
                *next++ = value.imag();
              } else {
                *next++ = std::norm(value);
              }
            }));
      });
}
auto qdmi::dd::ProgramResult::getQIROutput(const size_t size, void* data,
                                           size_t* sizeRet) const
    -> QDMI_STATUS {
  if (!qirOutput_) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  size_t required = qirOutput_->size() + 1;
  if (outputTemplate_) {
    const size_t recordSize = outputTemplate_->text.size();
    const auto shots =
        shots_.size() / (outputTemplate_->resultOffsets.size() + 1);
    if (recordSize != 0 &&
        shots > (std::numeric_limits<size_t>::max() - required) / recordSize) {
      return QDMI_ERROR_OUTOFMEM;
    }
    required += shots * recordSize;
  }
  return writeResult<char>(
      required, size, data, sizeRet, [&](std::span<char> output) {
        std::ranges::copy(*qirOutput_, output.begin());
        output = output.subspan(qirOutput_->size());
        if (outputTemplate_) {
          const auto& record = *outputTemplate_;
          std::string_view remaining(shots_);
          const auto width = record.resultOffsets.size();
          while (!remaining.empty()) {
            std::ranges::copy(record.text, output.begin());
            for (size_t i = 0; i < record.resultOffsets.size(); ++i) {
              // QDMI bitstrings have the reverse of QIR recording order.
              output[record.resultOffsets[i]] = remaining[width - 1 - i];
            }
            output = output.subspan(record.text.size());
            remaining.remove_prefix(width + 1);
          }
        }
        output.front() = '\0';
      });
}

auto qdmi::dd::ProgramResult::getResults(const QDMI_Job_Result result,
                                         const size_t size, void* data,
                                         size_t* sizeRet) -> QDMI_STATUS {
  switch (result) {
  case QDMI_JOB_RESULT_CUSTOM1:
    return getQIROutput(size, data, sizeRet);
  case QDMI_JOB_RESULT_SHOTS:
    return getShots(size, data, sizeRet);
  case QDMI_JOB_RESULT_HIST_KEYS:
  case QDMI_JOB_RESULT_HIST_VALUES:
    return getHistogram(result, size, data, sizeRet);
  case QDMI_JOB_RESULT_STATEVECTOR_DENSE:
  case QDMI_JOB_RESULT_PROBABILITIES_DENSE:
    if (const auto status = materializeState(); status != QDMI_SUCCESS) {
      return status;
    }
    return getDenseResults(result, size, data, sizeRet);
  case QDMI_JOB_RESULT_STATEVECTOR_SPARSE_KEYS:
  case QDMI_JOB_RESULT_STATEVECTOR_SPARSE_VALUES:
  case QDMI_JOB_RESULT_PROBABILITIES_SPARSE_KEYS:
  case QDMI_JOB_RESULT_PROBABILITIES_SPARSE_VALUES:
    if (const auto status = materializeState(); status != QDMI_SUCCESS) {
      return status;
    }
    return getSparseResults(result, size, data, sizeRet);
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}

auto MQT_DDSIM_QDMI_Device_Job_impl_d::getResults(size_t programIndex,
                                                  QDMI_Job_Result result,
                                                  size_t size, void* data,
                                                  size_t* sizeRet)
    -> QDMI_STATUS {
  if (QDMI_IS_INVALID_ENUM_VALUE(result, QDMI_JOB_RESULT)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  qdmi::dd::ProgramResult* programResult = nullptr;
  {
    const std::scoped_lock lock(execution_->mutex);
    if (execution_->programs.empty()) {
      return QDMI_ERROR_BADSTATE;
    }
    if (programIndex >= execution_->programs.size()) {
      return QDMI_ERROR_OUTOFRANGE;
    }
    const auto& program = execution_->programs[programIndex];
    if (program.status != QDMI_JOB_STATUS_DONE) {
      return QDMI_ERROR_BADSTATE;
    }
    programResult = program.result.get();
  }
  return programResult->getResults(result, size, data, sizeRet);
}

// QDMI uses a different naming convention for its C interface functions
// NOLINTBEGIN(readability-identifier-naming)
int MQT_DDSIM_QDMI_device_initialize() {
  return guardDeviceCall([] {
    std::ignore = qdmi::dd::Device::get();
    qdmi::dd::executor().workers.initialize();
    return QDMI_SUCCESS;
  });
}

int MQT_DDSIM_QDMI_device_finalize() {
  auto& executor = qdmi::dd::executor();
  executor.workers.shutdown();
  executor.threads.wait();
  return QDMI_SUCCESS;
}

int MQT_DDSIM_QDMI_device_session_alloc(
    MQT_DDSIM_QDMI_Device_Session* session) {
  return guardDeviceCall(
      [&] { return qdmi::dd::Device::get().sessionAlloc(session); });
}

int MQT_DDSIM_QDMI_device_session_init(MQT_DDSIM_QDMI_Device_Session session) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return guardDeviceCall([&] { return session->init(); });
}

void MQT_DDSIM_QDMI_device_session_free(MQT_DDSIM_QDMI_Device_Session session) {
  qdmi::dd::Device::get().sessionFree(session);
}

int MQT_DDSIM_QDMI_device_session_set_parameter(
    MQT_DDSIM_QDMI_Device_Session session, QDMI_Device_Session_Parameter param,
    const size_t size, const void* value) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return session->setParameter(param, size, value);
}

int MQT_DDSIM_QDMI_device_session_create_device_job(
    MQT_DDSIM_QDMI_Device_Session session, MQT_DDSIM_QDMI_Device_Job* job) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return guardDeviceCall([&] { return session->createDeviceJob(job); });
}

int MQT_DDSIM_QDMI_device_session_retrieve_device_job_by_id(
    [[maybe_unused]] MQT_DDSIM_QDMI_Device_Session session,
    [[maybe_unused]] const char* jobId, MQT_DDSIM_QDMI_Device_Job* /*job*/) {
  return QDMI_ERROR_NOTSUPPORTED;
}

void MQT_DDSIM_QDMI_device_job_free(MQT_DDSIM_QDMI_Device_Job job) {
  job->free();
}

int MQT_DDSIM_QDMI_device_job_set_parameter(
    MQT_DDSIM_QDMI_Device_Job job, const QDMI_Device_Job_Parameter param,
    const size_t size, const void* value) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return job->setParameter(param, size, value);
}

int MQT_DDSIM_QDMI_device_job_set_programs(MQT_DDSIM_QDMI_Device_Job job,
                                           const QDMI_Program_Format format,
                                           size_t count, const size_t* sizes,
                                           const void* const* programs) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return guardDeviceCall(
      [&] { return job->setPrograms(format, count, sizes, programs); });
}

int MQT_DDSIM_QDMI_device_job_get_program(MQT_DDSIM_QDMI_Device_Job job,
                                          const size_t programIndex,
                                          const size_t size, void* data,
                                          size_t* sizeRet) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                        : job->getProgram(programIndex, size, data, sizeRet);
}

int MQT_DDSIM_QDMI_device_job_get_program_status(MQT_DDSIM_QDMI_Device_Job job,
                                                 const size_t programIndex,
                                                 QDMI_Job_Status* status) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                        : job->getProgramStatus(programIndex, status);
}

int MQT_DDSIM_QDMI_device_job_query_property(
    MQT_DDSIM_QDMI_Device_Job job, const QDMI_Device_Job_Property prop,
    const size_t size, void* value, size_t* size_ret) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return guardDeviceCall(
      [&] { return job->queryProperty(prop, size, value, size_ret); });
}

int MQT_DDSIM_QDMI_device_job_submit(MQT_DDSIM_QDMI_Device_Job job) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return guardDeviceCall([&] { return job->submit(); });
}

int MQT_DDSIM_QDMI_device_job_cancel(MQT_DDSIM_QDMI_Device_Job job) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return guardDeviceCall([&] { return job->cancel(); });
}

int MQT_DDSIM_QDMI_device_job_check(MQT_DDSIM_QDMI_Device_Job job,
                                    QDMI_Job_Status* status) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return job->check(status);
}

int MQT_DDSIM_QDMI_device_job_wait(MQT_DDSIM_QDMI_Device_Job job,
                                   const size_t timeout) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return job->wait(timeout);
}

int MQT_DDSIM_QDMI_device_job_get_results(MQT_DDSIM_QDMI_Device_Job job,
                                          size_t programIndex,
                                          QDMI_Job_Result result,
                                          const size_t size, void* data,
                                          size_t* size_ret) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return guardDeviceCall([&] {
    return job->getResults(programIndex, result, size, data, size_ret);
  });
}

int MQT_DDSIM_QDMI_device_session_query_device_property(
    MQT_DDSIM_QDMI_Device_Session session, const QDMI_Device_Property prop,
    const size_t size, void* value, size_t* size_ret) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return session->queryDeviceProperty(prop, size, value, size_ret);
}

int MQT_DDSIM_QDMI_device_session_query_site_property(
    MQT_DDSIM_QDMI_Device_Session session, MQT_DDSIM_QDMI_Site site,
    const QDMI_Site_Property prop, const size_t size, void* value,
    size_t* size_ret) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return session->querySiteProperty(site, prop, size, value, size_ret);
}

int MQT_DDSIM_QDMI_device_session_query_operation_property(
    MQT_DDSIM_QDMI_Device_Session session, MQT_DDSIM_QDMI_Operation operation,
    const size_t num_sites, const MQT_DDSIM_QDMI_Site* sites,
    const size_t num_params, const double* params,
    const QDMI_Operation_Property prop, const size_t size, void* value,
    size_t* size_ret) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return session->queryOperationProperty(operation, num_sites, sites,
                                         num_params, params, prop, size, value,
                                         size_ret);
}
// NOLINTEND(readability-identifier-naming)
