/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "qdmi/device.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

struct QDMI_Child_Device_impl_d {};

struct QDMI_Operation_impl_d {
  const char* name;
  size_t qubitsNum;
  size_t parametersNum;
};

struct QDMI_Device_Session_impl_d {
  std::unordered_map<int, std::string> parameters;
  QDMI_Child_Device child = nullptr;
  bool initialized = false;
};

struct QDMI_Device_Job_impl_d {
  QDMI_Device_Session session = nullptr;
  bool retrieved = false;
  bool submitted = false;
  std::string id = "session-job";
  QDMI_Program_Format format = QDMI_PROGRAM_FORMAT_MAX;
  std::array<std::vector<std::byte>, 5> customParameters;
  size_t shots = 0U;
  std::vector<std::vector<std::byte>> programs;
};

namespace {
[[nodiscard]] auto initializations() -> std::atomic_size_t& {
  static std::atomic_size_t count = 0;
  return count;
}

using InitializeCallback = int (*)();

auto initializeCallback() -> std::atomic<InitializeCallback>& {
  static std::atomic<InitializeCallback> callback = nullptr;
  return callback;
}

[[nodiscard]] auto finalizations() -> std::atomic_size_t& {
  static std::atomic_size_t count = 0;
  return count;
}

constexpr auto FAILURE_MODE = "MQT_CORE_QDMI_TEST_DEVICE_FAILURE";

[[nodiscard]] auto failureMode() -> std::string_view {
  const auto* const value = std::getenv(FAILURE_MODE);
  return value == nullptr ? std::string_view{} : std::string_view{value};
}

[[nodiscard]] auto activeSessions() -> std::atomic_size_t& {
  static std::atomic_size_t sessions = 0;
  return sessions;
}

[[nodiscard]] auto freedJobs() -> std::atomic_size_t& {
  static std::atomic_size_t jobs = 0;
  return jobs;
}

[[nodiscard]] auto parameter(const QDMI_Device_Session_impl_d* const session,
                             const QDMI_Device_Session_Parameter key)
    -> std::string {
  if (const auto entry = session->parameters.find(key);
      entry != session->parameters.end()) {
    return entry->second;
  }
  return "<unset>";
}

[[nodiscard]] auto deviceStatus(const std::string& configuredStatus)
    -> QDMI_Device_Status {
  if (configuredStatus == "busy") {
    return QDMI_DEVICE_STATUS_BUSY;
  }
  if (configuredStatus == "offline") {
    return QDMI_DEVICE_STATUS_OFFLINE;
  }
  return QDMI_DEVICE_STATUS_IDLE;
}

[[nodiscard]] auto childDeviceHandle() -> QDMI_Child_Device {
  static QDMI_Child_Device_impl_d child;
  return &child;
}

[[nodiscard]] auto customOperationHandles()
    -> const std::array<QDMI_Operation, 2>& {
  static QDMI_Operation_impl_d rotate{
      .name = "custom-rx",
      .qubitsNum = 1,
      .parametersNum = 1,
  };
  static QDMI_Operation_impl_d controlledNot{
      .name = "custom-cx",
      .qubitsNum = 2,
      .parametersNum = 0,
  };
  static const std::array<QDMI_Operation, 2> OPERATIONS{
      &rotate,
      &controlledNot,
  };
  return OPERATIONS;
}

[[nodiscard]] auto findCustomOperation(QDMI_Operation operation)
    -> const QDMI_Operation_impl_d* {
  for (const auto* const handle : customOperationHandles()) {
    if (operation == handle) {
      return handle;
    }
  }
  return nullptr;
}

auto queryString(const std::string& result, const size_t size, void* value,
                 size_t* sizeRet) -> int {
  const auto required = result.size() + 1;
  if (sizeRet != nullptr) {
    *sizeRet = required;
  }
  if (value == nullptr) {
    return QDMI_SUCCESS;
  }
  if (size < required) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  std::memcpy(value, result.c_str(), required);
  return QDMI_SUCCESS;
}

auto queryBytes(const std::span<const std::byte> result, const size_t size,
                void* value, size_t* sizeRet) -> int {
  if (sizeRet != nullptr) {
    *sizeRet = result.size();
  }
  if (value == nullptr) {
    return QDMI_SUCCESS;
  }
  if (size < result.size()) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (!result.empty()) {
    std::memcpy(value, result.data(), result.size());
  }
  return QDMI_SUCCESS;
}

template <typename T>
auto queryValue(const T& result, const size_t size, void* value,
                size_t* sizeRet) -> int {
  if (sizeRet != nullptr) {
    *sizeRet = sizeof(T);
  }
  if (value == nullptr) {
    return QDMI_SUCCESS;
  }
  if (size < sizeof(T)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  std::memcpy(value, &result, sizeof(T));
  return QDMI_SUCCESS;
}
} // namespace

// QDMI requires these exported C symbols to use the configured device prefix.
// NOLINTBEGIN(readability-identifier-naming)
extern "C" int TEST_SESSION_QDMI_device_initialize() {
  ++initializations();
  if (const auto callback = initializeCallback().load()) {
    return callback();
  }
  if (const auto* status = std::getenv("MQT_CORE_QDMI_TEST_DEVICE_INIT_STATUS");
      status != nullptr && status == std::string_view{"permission-denied"}) {
    return QDMI_ERROR_PERMISSIONDENIED;
  }
  return QDMI_SUCCESS;
}

/// Tests install a callback before opening sessions to coordinate
/// initialization.
extern "C" void
TEST_SESSION_set_initialize_callback(InitializeCallback callback) {
  initializeCallback() = callback;
}

extern "C" int TEST_SESSION_QDMI_device_finalize() {
  ++finalizations();
  return QDMI_SUCCESS;
}

extern "C" int
TEST_SESSION_QDMI_device_session_alloc(QDMI_Device_Session* session) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const auto mode = failureMode();
  if (mode == "alloc-null") {
    *session = nullptr;
    return QDMI_SUCCESS;
  }
  // The QDMI C API transfers this allocation through an opaque raw handle.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  *session = new (std::nothrow) QDMI_Device_Session_impl_d;
  if (*session == nullptr) {
    return QDMI_ERROR_OUTOFMEM;
  }
  ++activeSessions();
  if (mode == "alloc-error-handle") {
    return QDMI_ERROR_PERMISSIONDENIED;
  }
  return QDMI_SUCCESS;
}

extern "C" int TEST_SESSION_QDMI_device_session_set_parameter(
    QDMI_Device_Session session, const QDMI_Device_Session_Parameter param,
    const size_t size, const void* value) {
  if (session == nullptr || (value != nullptr && size == 0)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (session->initialized) {
    return QDMI_ERROR_BADSTATE;
  }
  if (param == QDMI_DEVICE_SESSION_PARAMETER_REQUESTTIMEOUT) {
    if (value != nullptr) {
      uint64_t timeout = 0;
      if (size != sizeof(timeout)) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      std::memcpy(&timeout, value, size);
      session->parameters[param] = std::to_string(timeout);
    }
    return QDMI_SUCCESS;
  }
  if (param == QDMI_DEVICE_SESSION_PARAMETER_TOKEN) {
    if (failureMode() == "token-unsupported") {
      return QDMI_ERROR_NOTSUPPORTED;
    }
    if (failureMode() == "token-denied") {
      return QDMI_ERROR_PERMISSIONDENIED;
    }
  }
  if (param == QDMI_DEVICE_SESSION_PARAMETER_CHILDDEVICE) {
    if (value == nullptr || size != sizeof(QDMI_Child_Device)) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    QDMI_Child_Device child = nullptr;
    std::memcpy(static_cast<void*>(&child), value, sizeof(QDMI_Child_Device));
    if (child != childDeviceHandle()) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    session->child = child;
    return QDMI_SUCCESS;
  }
  if (value != nullptr) {
    if (param == QDMI_DEVICE_SESSION_PARAMETER_BACKEND) {
      if (std::memchr(value, '\0', size) == nullptr) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      // This provider also accepts the base URL as a legacy backend selector.
      session->parameters[QDMI_DEVICE_SESSION_PARAMETER_BASEURL] =
          static_cast<const char*>(value);
    }
    session->parameters[param] = static_cast<const char*>(value);
  }
  return QDMI_SUCCESS;
}

extern "C" int
TEST_SESSION_QDMI_device_session_init(QDMI_Device_Session session) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (session->initialized) {
    return QDMI_ERROR_BADSTATE;
  }
  session->initialized = true;
  return QDMI_SUCCESS;
}

extern "C" void
TEST_SESSION_QDMI_device_session_free(QDMI_Device_Session session) {
  if (session == nullptr) {
    return;
  }
  --activeSessions();
  // This releases the opaque handle allocated by device_session_alloc.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  delete session;
}

extern "C" int TEST_SESSION_QDMI_device_session_query_device_property(
    QDMI_Device_Session session, const QDMI_Device_Property prop,
    const size_t size, void* value, size_t* sizeRet) {
  if (session == nullptr || !session->initialized) {
    return QDMI_ERROR_BADSTATE;
  }
  if (prop == QDMI_DEVICE_PROPERTY_ID) {
    return queryString("test.device-default", size, value, sizeRet);
  }
  if (prop == QDMI_DEVICE_PROPERTY_CHILDDEVICES) {
    if (parameter(session, QDMI_DEVICE_SESSION_PARAMETER_CUSTOM5) ==
        "permission-denied") {
      return QDMI_ERROR_PERMISSIONDENIED;
    }
    if (session->child != nullptr ||
        parameter(session, QDMI_DEVICE_SESSION_PARAMETER_CUSTOM5) !=
            "with-child") {
      return QDMI_ERROR_NOTSUPPORTED;
    }
    constexpr auto required = sizeof(QDMI_Child_Device);
    if (sizeRet != nullptr) {
      *sizeRet = required;
    }
    if (value == nullptr) {
      return QDMI_SUCCESS;
    }
    if (size < required) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    if (failureMode() == "children-null") {
      return QDMI_SUCCESS;
    }
    const auto* const child = childDeviceHandle();
    std::memcpy(value, static_cast<const void*>(&child),
                sizeof(QDMI_Child_Device));
    return QDMI_SUCCESS;
  }
  if (prop == QDMI_DEVICE_PROPERTY_CUSTOM4 &&
      parameter(session, QDMI_DEVICE_SESSION_PARAMETER_CUSTOM1) ==
          "lifetime-counts") {
    return queryValue(
        std::array{initializations().load(), finalizations().load()}, size,
        value, sizeRet);
  }
  if (prop == QDMI_DEVICE_PROPERTY_CUSTOM1) {
    const auto& operations = customOperationHandles();
    const auto required = operations.size() * sizeof(QDMI_Operation);
    if (sizeRet != nullptr) {
      *sizeRet = required;
    }
    if (value == nullptr) {
      return QDMI_SUCCESS;
    }
    if (size < required) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    std::memcpy(value, static_cast<const void*>(operations.data()), required);
    return QDMI_SUCCESS;
  }
  if (prop == QDMI_DEVICE_PROPERTY_CUSTOM2) {
    if (sizeRet != nullptr) {
      *sizeRet = 0;
    }
    return QDMI_SUCCESS;
  }
  if (prop == QDMI_DEVICE_PROPERTY_CUSTOM3) {
    if (sizeRet != nullptr) {
      *sizeRet = sizeof(QDMI_Operation) + 1;
    }
    return value == nullptr ? QDMI_SUCCESS : QDMI_ERROR_INVALIDARGUMENT;
  }
  if (prop == QDMI_DEVICE_PROPERTY_STATUS) {
    return queryValue(
        deviceStatus(parameter(session, QDMI_DEVICE_SESSION_PARAMETER_CUSTOM4)),
        size, value, sizeRet);
  }
  if (prop == QDMI_DEVICE_PROPERTY_CUSTOM5) {
    return queryValue(freedJobs().load(), size, value, sizeRet);
  }
  if (prop != QDMI_DEVICE_PROPERTY_NAME) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  if (session->child != nullptr) {
    return queryString("child;active=" +
                           std::to_string(activeSessions().load()),
                       size, value, sizeRet);
  }
  const auto name =
      "base=" + parameter(session, QDMI_DEVICE_SESSION_PARAMETER_BASEURL) +
      ";token=" + parameter(session, QDMI_DEVICE_SESSION_PARAMETER_TOKEN) +
      ";custom1=" + parameter(session, QDMI_DEVICE_SESSION_PARAMETER_CUSTOM1) +
      ";custom2=" + parameter(session, QDMI_DEVICE_SESSION_PARAMETER_CUSTOM2) +
      ";backend=" + parameter(session, QDMI_DEVICE_SESSION_PARAMETER_BACKEND) +
      ";project=" +
      parameter(session, QDMI_DEVICE_SESSION_PARAMETER_PROJECTID) +
      ";active=" + std::to_string(activeSessions().load());
  const auto timeout =
      parameter(session, QDMI_DEVICE_SESSION_PARAMETER_REQUESTTIMEOUT);
  return queryString(timeout.empty() ? name : name + ";timeout=" + timeout,
                     size, value, sizeRet);
}

extern "C" int TEST_SESSION_QDMI_device_session_query_site_property(
    QDMI_Device_Session /*session*/, QDMI_Site /*site*/,
    QDMI_Site_Property /*property*/, size_t /*size*/, void* /*value*/,
    size_t* /*sizeRet*/) {
  return QDMI_ERROR_NOTSUPPORTED;
}

extern "C" int TEST_SESSION_QDMI_device_session_query_operation_property(
    QDMI_Device_Session session, QDMI_Operation operation, size_t /*numSites*/,
    const QDMI_Site* /*sites*/, size_t /*numParams*/, const double* /*params*/,
    const QDMI_Operation_Property property, const size_t size, void* value,
    size_t* sizeRet) {
  if (session == nullptr || !session->initialized) {
    return QDMI_ERROR_BADSTATE;
  }
  const auto* const customOperation = findCustomOperation(operation);
  if (customOperation == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (property == QDMI_OPERATION_PROPERTY_NAME) {
    return queryString(customOperation->name, size, value, sizeRet);
  }
  if (property == QDMI_OPERATION_PROPERTY_QUBITSNUM) {
    return queryValue(customOperation->qubitsNum, size, value, sizeRet);
  }
  if (property == QDMI_OPERATION_PROPERTY_PARAMETERSNUM) {
    return queryValue(customOperation->parametersNum, size, value, sizeRet);
  }
  return QDMI_ERROR_NOTSUPPORTED;
}

extern "C" int
TEST_SESSION_QDMI_device_session_create_device_job(QDMI_Device_Session session,
                                                   QDMI_Device_Job* job) {
  if (session == nullptr || !session->initialized || job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  // The QDMI C API transfers this allocation through an opaque raw handle.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  *job = new (std::nothrow) QDMI_Device_Job_impl_d{.session = session};
  return *job == nullptr ? QDMI_ERROR_OUTOFMEM : QDMI_SUCCESS;
}

extern "C" int TEST_SESSION_QDMI_device_session_retrieve_device_job_by_id(
    QDMI_Device_Session session, const char* jobId, QDMI_Device_Job* job) {
  if (session == nullptr || !session->initialized || jobId == nullptr ||
      *jobId == '\0' || job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (std::strcmp(jobId, "session-job") != 0) {
    return QDMI_ERROR_NOTFOUND;
  }
  // The QDMI C API transfers this allocation through an opaque raw handle.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  auto* retrieved = new (std::nothrow)
      QDMI_Device_Job_impl_d{.session = session, .retrieved = true};
  if (retrieved == nullptr) {
    return QDMI_ERROR_OUTOFMEM;
  }
  retrieved->id = jobId;
  retrieved->format = QDMI_PROGRAM_FORMAT_QIRBASEMODULE;
  retrieved->shots = 2U;
  retrieved->programs = {
      {std::byte{'x'}, std::byte{0}, std::byte{'y'}, std::byte{0}},
      {
          std::byte{'z'},
          std::byte{0},
      },
  };
  *job = retrieved;
  return QDMI_SUCCESS;
}

extern "C" int TEST_SESSION_QDMI_device_job_set_parameter(
    QDMI_Device_Job job, const QDMI_Device_Job_Parameter parameter,
    const size_t size, const void* value) {
  if (job == nullptr || (value != nullptr && size == 0U)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->retrieved || job->submitted) {
    return QDMI_ERROR_BADSTATE;
  }
  if (parameter >= QDMI_DEVICE_JOB_PARAMETER_CUSTOM1 &&
      parameter <= QDMI_DEVICE_JOB_PARAMETER_CUSTOM5) {
    if (value == nullptr || size == 0) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    const auto bytes = std::span{static_cast<const std::byte*>(value), size};
    job->customParameters[parameter - QDMI_DEVICE_JOB_PARAMETER_CUSTOM1].assign(
        bytes.begin(), bytes.end());
    return QDMI_SUCCESS;
  }
  if (parameter == QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM &&
      job->format == QDMI_PROGRAM_FORMAT_CUSTOM1) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  if (parameter == QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM) {
    if (value == nullptr || size != sizeof(size_t)) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    job->shots = *static_cast<const size_t*>(value);
    return QDMI_SUCCESS;
  }
  return QDMI_ERROR_NOTSUPPORTED;
}

extern "C" int TEST_SESSION_QDMI_device_job_set_programs(
    QDMI_Device_Job job, const QDMI_Program_Format format, const size_t count,
    const size_t* sizes, const void* const* programs) {
  if (job == nullptr || count == 0U) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->retrieved || job->submitted) {
    return QDMI_ERROR_BADSTATE;
  }
  // Like provider program sets, accept at most eight configured shots in total.
  if (job->shots > 8U / count) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  if (programs == nullptr) {
    return QDMI_SUCCESS;
  }
  if (sizes == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const std::span programSizes{sizes, count};
  const std::span programPointers{programs, count};
  std::vector<std::vector<std::byte>> copies;
  copies.reserve(count);
  for (size_t index = 0U; index < count; ++index) {
    if (programSizes[index] == 0U || programPointers[index] == nullptr) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    const std::span bytes{static_cast<const std::byte*>(programPointers[index]),
                          programSizes[index]};
    copies.emplace_back(bytes.begin(), bytes.end());
  }
  job->format = format;
  job->programs = std::move(copies);
  return QDMI_SUCCESS;
}

extern "C" int TEST_SESSION_QDMI_device_job_get_program(
    QDMI_Device_Job job, const size_t programIndex, const size_t size,
    void* data, size_t* sizeRet) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->programs.empty()) {
    return QDMI_ERROR_BADSTATE;
  }
  if (programIndex >= job->programs.size()) {
    return QDMI_ERROR_OUTOFRANGE;
  }
  return queryBytes(job->programs[programIndex], size, data, sizeRet);
}

extern "C" int TEST_SESSION_QDMI_device_job_get_program_status(
    QDMI_Device_Job job, size_t /*programIndex*/, QDMI_Job_Status* /*status*/) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT : QDMI_ERROR_NOTSUPPORTED;
}

extern "C" int TEST_SESSION_QDMI_device_job_query_property(
    QDMI_Device_Job job, const QDMI_Device_Job_Property prop, const size_t size,
    void* value, size_t* sizeRet) {
  if (job == nullptr || job->session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (prop == QDMI_DEVICE_JOB_PROPERTY_QUEUEPOSITION) {
    return QDMI_ERROR_NOTSUPPORTED;
  }
  if (prop == QDMI_DEVICE_JOB_PROPERTY_ID) {
    return queryString(job->id, size, value, sizeRet);
  }
  if (prop == QDMI_DEVICE_JOB_PROPERTY_PROGRAMSNUM) {
    if (job->programs.empty()) {
      return QDMI_ERROR_BADSTATE;
    }
    return queryValue(job->programs.size(), size, value, sizeRet);
  }
  if (prop == QDMI_DEVICE_JOB_PROPERTY_SHOTSNUM) {
    return queryValue(job->shots, size, value, sizeRet);
  }
  if (prop == QDMI_DEVICE_JOB_PROPERTY_PROGRAMFORMAT) {
    return queryValue(job->format, size, value, sizeRet);
  }
  return QDMI_ERROR_NOTSUPPORTED;
}

extern "C" int TEST_SESSION_QDMI_device_job_submit(QDMI_Device_Job job) {
  if (job == nullptr || job->session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->retrieved || job->submitted) {
    return QDMI_ERROR_BADSTATE;
  }
  if (job->programs.empty()) {
    return QDMI_ERROR_BADSTATE;
  }
  job->submitted = true;
  return QDMI_SUCCESS;
}

extern "C" int TEST_SESSION_QDMI_device_job_cancel(QDMI_Device_Job /*job*/) {
  return QDMI_ERROR_NOTSUPPORTED;
}

extern "C" int TEST_SESSION_QDMI_device_job_check(QDMI_Device_Job job,
                                                  QDMI_Job_Status* status) {
  if (job == nullptr || status == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  *status = job->submitted || job->retrieved ? QDMI_JOB_STATUS_DONE
                                             : QDMI_JOB_STATUS_CREATED;
  return QDMI_SUCCESS;
}

extern "C" int TEST_SESSION_QDMI_device_job_wait(QDMI_Device_Job job,
                                                 size_t /*timeout*/) {
  return job != nullptr && (job->submitted || job->retrieved)
             ? QDMI_SUCCESS
             : QDMI_ERROR_BADSTATE;
}

extern "C" int TEST_SESSION_QDMI_device_job_get_results(
    QDMI_Device_Job job, const size_t programIndex,
    const QDMI_Job_Result result, const size_t size, void* value,
    size_t* sizeRet) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (!job->retrieved && !job->submitted) {
    return QDMI_ERROR_BADSTATE;
  }
  if (programIndex >= job->programs.size()) {
    return QDMI_ERROR_OUTOFRANGE;
  }
  if (result >= QDMI_JOB_RESULT_CUSTOM1 && result <= QDMI_JOB_RESULT_CUSTOM5) {
    const auto& bytes = job->customParameters[result - QDMI_JOB_RESULT_CUSTOM1];
    return queryBytes(bytes, size, value, sizeRet);
  }
  if (result == QDMI_JOB_RESULT_SHOTS) {
    return queryString(programIndex == 0U ? "10,01" : "11,00", size, value,
                       sizeRet);
  }
  if (job->programs.size() == 1 && result == QDMI_JOB_RESULT_HIST_KEYS) {
    return queryBytes(job->customParameters.front(), size, value, sizeRet);
  }
  if (job->programs.size() == 1 && result == QDMI_JOB_RESULT_HIST_VALUES) {
    return queryValue(size_t{5}, size, value, sizeRet);
  }
  if (result == QDMI_JOB_RESULT_HIST_KEYS) {
    return queryString(programIndex == 0U ? "10,01,10" : "11,11,", size, value,
                       sizeRet);
  }
  if (result == QDMI_JOB_RESULT_HIST_VALUES) {
    constexpr std::array<size_t, 3> VALUES{0U, 1U, 1U};
    return queryBytes(std::as_bytes(std::span{VALUES}), size, value, sizeRet);
  }
  return QDMI_ERROR_NOTSUPPORTED;
}

extern "C" void TEST_SESSION_QDMI_device_job_free(QDMI_Device_Job job) {
  if (job != nullptr) {
    freedJobs().fetch_add(1, std::memory_order_relaxed);
  }
  // This releases the opaque handle allocated by
  // device_session_create_device_job.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  delete job;
}
// NOLINTEND(readability-identifier-naming)
