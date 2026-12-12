/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "qdmi/QDMI.hpp"

#include "qdmi/common/Common.hpp"
#include "qdmi/common/DeviceConfiguration.hpp"

#include "qdmi/client.h"
#include "qdmi/driver/DriverExtension.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using llvm::Error;
using llvm::Expected;

#ifndef MQT_CORE_QDMI_DEFAULT_DRIVER_FILENAME
#error                                                                         \
    "MQT_CORE_QDMI_DEFAULT_DRIVER_FILENAME must name the packaged QDMI driver"
#endif

namespace qdmi {
namespace detail {
Expected<PackedShots> PackedShots::parse(llvm::SmallVector<std::byte, 0> bytes,
                                         size_t count) {
  if (bytes.empty() || bytes.back() != std::byte{0}) {
    return qdmi::makeError(QDMI_ERROR_FATAL, "Unterminated QDMI SHOTS result");
  }
  const auto rows = llvm::StringRef(reinterpret_cast<const char*>(bytes.data()),
                                    bytes.size() - 1);
  const auto list = trimList(rows, count);
  if (!list) {
    return qdmi::makeError(QDMI_ERROR_FATAL, "Number of shots mismatch");
  }
  if (list->size() != rows.size()) {
    bytes.erase(std::prev(bytes.end(), 2)); // Drop the final comma.
  }
  return PackedShots{std::move(bytes), count};
}

Expected<PackedShots> getPackedShots(const Job& job, size_t programIndex) {
  auto size = job.getResultSize(QDMI_JOB_RESULT_SHOTS, programIndex);
  if (!size) {
    return size.takeError();
  }
  if (*size == 0) {
    return PackedShots{};
  }
  llvm::SmallVector<std::byte, 0> bytes;
  bytes.resize_for_overwrite(*size);
  if (auto error = job.readResult(QDMI_JOB_RESULT_SHOTS, bytes, programIndex)) {
    return error;
  }
  auto count = job.getNumShots();
  if (!count) {
    return count.takeError();
  }
  return PackedShots::parse(std::move(bytes), *count);
}

} // namespace detail

namespace {
// TODO(#2367): Remove when the minimum driver and device version is QDMI 1.5.0.
// Libraries built before 1.4.1 can reject newly introduced property IDs.
template <typename T, typename Query>
[[nodiscard]] Expected<std::optional<T>>
queryOptionalProperty(const Query& query, const char* message) {
  const auto compatibleQuery = [&](size_t size, void* value, size_t* sizeRet) {
    const auto status = query(size, value, sizeRet);
    if (status == QDMI_ERROR_INVALIDARGUMENT) {
      // A failed value read alone does not establish that the ID is unknown.
      if constexpr (maybe_optional_size_constructible_contiguous_range<T>) {
        if (value == nullptr) {
          return static_cast<int>(QDMI_ERROR_NOTSUPPORTED);
        }
      } else if (query(0, nullptr, &size) == QDMI_ERROR_INVALIDARGUMENT) {
        return static_cast<int>(QDMI_ERROR_NOTSUPPORTED);
      }
    }
    return status;
  };
  return detail::queryProperty<std::optional<T>>(compatibleQuery, message,
                                                 message);
}

[[nodiscard]] auto resultQuery(const detail::DriverAPI& api, QDMI_Job job,
                               const size_t programIndex,
                               const QDMI_Job_Result result) {
  return [&api, job, programIndex, result](const size_t size, void* data,
                                           size_t* sizeRet) {
    return api.job_get_results(job, programIndex, result, size, data, sizeRet);
  };
}

[[nodiscard]] auto programQuery(const detail::DriverAPI& api, QDMI_Job job,
                                const size_t programIndex) {
  return [&api, job, programIndex](const size_t size, void* data,
                                   size_t* sizeRet) {
    return api.job_get_program(job, programIndex, size, data, sizeRet);
  };
}

/// Fetch one program result into a new contiguous container.
template <typename Buffer>
Expected<Buffer> fetchResult(const detail::DriverAPI& api, QDMI_Job job,
                             const size_t programIndex,
                             const QDMI_Job_Result result,
                             const llvm::Twine& description) {
  return qdmi::queryRequiredBuffer<Buffer>(
      resultQuery(api, job, programIndex, result),
      "Querying " + description + " size", "Querying " + description);
}

template <typename T>
Expected<std::map<std::string, T>> getSparseResult(
    const detail::DriverAPI& api, QDMI_Job job, const size_t programIndex,
    const QDMI_Job_Result keysResult, const QDMI_Job_Result valuesResult,
    const llvm::Twine& description, const std::string_view mismatch) {
  auto keys = fetchResult<llvm::SmallVector<char, 0>>(
      api, job, programIndex, keysResult, description + " keys");
  if (!keys) {
    return keys.takeError();
  }
  if (keys->empty()) {
    return std::map<std::string, T>{};
  }
  if (keys->back() != '\0') {
    return qdmi::makeError(QDMI_ERROR_FATAL,
                           "Unterminated " + description + " keys");
  }
  auto values = fetchResult<llvm::SmallVector<T, 0>>(
      api, job, programIndex, valuesResult, description + " values");
  if (!values) {
    return values.takeError();
  }
  const auto list = detail::trimList(
      llvm::StringRef(keys->data(), keys->size() - 1), values->size());
  if (!list) {
    return qdmi::makeError(QDMI_ERROR_FATAL, std::string(mismatch));
  }
  std::map<std::string, T> result;
  size_t index = 0;
  for (const auto key : llvm::split(*list, ',')) {
    result.insert_or_assign(result.end(), key.str(), (*values)[index++]);
  }
  return result;
}

#ifdef _WIN32
using LibraryHandle = HMODULE;

[[nodiscard]] LibraryHandle openLibrary(const std::filesystem::path& path) {
  return LoadLibraryExW(path.wstring().c_str(), nullptr,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}

[[nodiscard]] void* findSymbol(LibraryHandle library, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(library, name));
}

void closeLibrary(LibraryHandle library) { FreeLibrary(library); }
#else
using LibraryHandle = void*;

[[nodiscard]] LibraryHandle openLibrary(const std::filesystem::path& path) {
  return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
}

[[nodiscard]] void* findSymbol(LibraryHandle library, const char* name) {
  return dlsym(library, name);
}

void closeLibrary(LibraryHandle library) { dlclose(library); }
#endif

[[nodiscard]] Expected<std::filesystem::path>
normalizePath(const std::filesystem::path& path) {
  if (path.empty()) {
    return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                           "QDMI driver path must not be empty");
  }
  std::error_code error;
  auto normalized = std::filesystem::weakly_canonical(
      std::filesystem::absolute(path, error), error);
  if (error) {
    normalized = std::filesystem::absolute(path, error).lexically_normal();
    if (error) {
      return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT, error.message());
    }
  }
  return normalized;
}

[[nodiscard]] Expected<std::filesystem::path> packagedDriverPath() {
  auto directory = detail::moduleDirectory(
      reinterpret_cast<const void*>(&packagedDriverPath));
  if (!directory) {
    return directory.takeError();
  }
  auto filename = std::filesystem::path{MQT_CORE_QDMI_DEFAULT_DRIVER_FILENAME};
  for (const auto& candidate : {
           *directory / filename,
           *directory / "lib" / filename,
           *directory / "lib64" / filename,
           *directory / "bin" / filename,
           directory->parent_path() / "lib" / filename,
           directory->parent_path() / "lib64" / filename,
           directory->parent_path() / "bin" / filename,
       }) {
    std::error_code error;
    if (std::filesystem::exists(candidate, error)) {
      return candidate;
    }
  }
#ifdef _WIN32
  return *directory / filename;
#else
  return filename;
#endif
}

[[nodiscard]] Expected<std::filesystem::path>
requestedDriverPath(const SessionConfig& config) {
  if (config.driverPath) {
    return normalizePath(*config.driverPath);
  }
  if (const auto environment =
          llvm::sys::Process::GetEnv("MQT_CORE_QDMI_DRIVER")) {
    auto path = detail::pathFromString(*environment);
    if (!path) {
      return path.takeError();
    }
    return normalizePath(*path);
  }
  auto packaged = packagedDriverPath();
  if (!packaged) {
    return packaged.takeError();
  }
  if (packaged->has_parent_path()) {
    return normalizePath(*packaged);
  }
  return packaged;
}

struct DriverExtension {
  decltype(&MQT_CORE_QDMI_driver_add_manifest_v1) addManifest{};
  decltype(&MQT_CORE_QDMI_driver_registered_device_ids_v1)
      registeredDeviceIds{};
  decltype(&MQT_CORE_QDMI_driver_session_alloc_for_device_v1) allocateSession{};
};

struct LoadedDriverAPI : detail::DriverAPI {
  DriverExtension extension;
};

template <class Function>
[[nodiscard]] Expected<Function> loadSymbol(LibraryHandle library,
                                            const char* name) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  const auto function = reinterpret_cast<Function>(findSymbol(library, name));
  if (function == nullptr) {
    return qdmi::makeError(QDMI_ERROR_FATAL, "QDMI driver is missing symbol " +
                                                 std::string(name));
  }
  return function;
}

[[nodiscard]] Expected<std::shared_ptr<const LoadedDriverAPI>>
loadDriverAPI(const std::filesystem::path& path) {
  struct DriverAPICache {
    std::mutex mutex;
    std::map<std::filesystem::path, std::shared_ptr<const LoadedDriverAPI>>
        apis;
  };
  // Keep validated drivers available to sessions in global destructors.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  static auto& cache = *new DriverAPICache;
  const std::scoped_lock lock(cache.mutex);
  if (const auto found = cache.apis.find(path); found != cache.apis.end()) {
    return found->second;
  }
  auto filename = detail::pathToString(path);
  if (!filename) {
    return filename.takeError();
  }
  auto* const library = openLibrary(path);
  if (library == nullptr) {
    return qdmi::makeError(QDMI_ERROR_FATAL,
                           "Cannot load QDMI driver '" + *filename + "'");
  }

  const std::shared_ptr<void> owner{
      library,
      [](void* handle) { closeLibrary(static_cast<LibraryHandle>(handle)); }};
  auto api = std::make_shared<LoadedDriverAPI>();
  api->library = owner;
  auto version = loadSymbol<decltype(&QDMI_driver_get_client_abi_version)>(
      library, "QDMI_driver_get_client_abi_version");
  if (!version) {
    return version.takeError();
  }
  const auto actualAbi = (*version)();
  if (QDMI_VERSION_MAJOR(actualAbi) !=
          QDMI_VERSION_MAJOR(QDMI_CLIENT_ABI_VERSION) ||
      QDMI_VERSION_MINOR(actualAbi) !=
          QDMI_VERSION_MINOR(QDMI_CLIENT_ABI_VERSION)) {
    return qdmi::makeError(QDMI_ERROR_FATAL,
                           "QDMI driver has incompatible ABI " +
                               std::to_string(QDMI_VERSION_MAJOR(actualAbi)) +
                               "." +
                               std::to_string(QDMI_VERSION_MINOR(actualAbi)));
  }

#define LOAD_CLIENT_SYMBOL(symbol)                                             \
  {                                                                            \
    auto result = loadSymbol<decltype(api->symbol)>(library, "QDMI_" #symbol); \
    if (!result) {                                                             \
      return result.takeError();                                               \
    }                                                                          \
    api->symbol = *result;                                                     \
  }
  LOAD_CLIENT_SYMBOL(session_alloc);
  LOAD_CLIENT_SYMBOL(session_init);
  LOAD_CLIENT_SYMBOL(session_free);
  LOAD_CLIENT_SYMBOL(session_set_parameter);
  LOAD_CLIENT_SYMBOL(session_query_session_property);
  LOAD_CLIENT_SYMBOL(device_create_job);
  LOAD_CLIENT_SYMBOL(session_retrieve_job_by_id);
  LOAD_CLIENT_SYMBOL(job_free);
  LOAD_CLIENT_SYMBOL(job_set_parameter);
  LOAD_CLIENT_SYMBOL(job_set_programs);
  LOAD_CLIENT_SYMBOL(job_get_program);
  LOAD_CLIENT_SYMBOL(job_get_program_status);
  LOAD_CLIENT_SYMBOL(job_query_property);
  LOAD_CLIENT_SYMBOL(job_submit);
  LOAD_CLIENT_SYMBOL(job_cancel);
  LOAD_CLIENT_SYMBOL(job_check);
  LOAD_CLIENT_SYMBOL(job_wait);
  LOAD_CLIENT_SYMBOL(job_get_results);
  LOAD_CLIENT_SYMBOL(device_query_device_property);
  LOAD_CLIENT_SYMBOL(device_query_site_property);
  LOAD_CLIENT_SYMBOL(device_query_operation_property);
#undef LOAD_CLIENT_SYMBOL
#define LOAD_EXTENSION(field, symbol)                                          \
  api->extension.field = reinterpret_cast<decltype(api->extension.field)>(     \
      findSymbol(library, #symbol))
  LOAD_EXTENSION(addManifest, MQT_CORE_QDMI_driver_add_manifest_v1);
  LOAD_EXTENSION(registeredDeviceIds,
                 MQT_CORE_QDMI_driver_registered_device_ids_v1);
  LOAD_EXTENSION(allocateSession,
                 MQT_CORE_QDMI_driver_session_alloc_for_device_v1);
#undef LOAD_EXTENSION
  return cache.apis.emplace(path, std::move(api)).first->second;
}

using SessionGuard =
    std::unique_ptr<QDMI_Session_impl_d, decltype(&QDMI_session_free)>;

Error validateSessionAllocation(const int status, QDMI_Session session) {
  if (session == nullptr &&
      (status == QDMI_SUCCESS || status == QDMI_WARN_GENERAL)) {
    return qdmi::makeError(QDMI_ERROR_FATAL,
                           "The QDMI driver returned a null session");
  }
  return qdmi::checkError(status, "Allocating QDMI session");
}

[[nodiscard]] Expected<std::shared_ptr<detail::DriverSession>>
allocateSession(const SessionConfig& config) {
  auto path = requestedDriverPath(config);
  if (!path) {
    return path.takeError();
  }
  auto loaded = loadDriverAPI(*path);
  if (!loaded) {
    return loaded.takeError();
  }
  const auto& api = *loaded;
  QDMI_Session session = nullptr;
  const auto status = api->session_alloc(&session);
  SessionGuard guard{session, api->session_free};
  if (auto error = validateSessionAllocation(status, session)) {
    return error;
  }
  auto owner = std::make_shared<detail::DriverSession>(api, session);
  // Ownership transfers only after the shared allocation succeeds.
  // NOLINTNEXTLINE(bugprone-unused-return-value)
  guard.release();
  return owner;
}
} // namespace

Error builtin_driver::addManifest(const std::filesystem::path& path) {
  auto driverPath = packagedDriverPath();
  if (!driverPath) {
    return driverPath.takeError();
  }
  auto loaded = loadDriverAPI(*driverPath);
  if (!loaded) {
    return loaded.takeError();
  }
  const auto& driver = *loaded;
  if (driver->extension.addManifest == nullptr) {
    return qdmi::makeError(
        QDMI_ERROR_FATAL,
        "The MQT Core QDMI driver does not support device manifests");
  }
  auto normalized = normalizePath(path);
  if (!normalized) {
    return normalized.takeError();
  }
  auto filename = detail::pathToString(*normalized);
  if (!filename) {
    return filename.takeError();
  }
  return qdmi::checkError(driver->extension.addManifest(filename->c_str()),
                          "Registering QDMI device manifest");
}

Expected<std::vector<std::string>> builtin_driver::registeredDeviceIds() {
  auto path = packagedDriverPath();
  if (!path) {
    return path.takeError();
  }
  auto loaded = loadDriverAPI(*path);
  if (!loaded) {
    return loaded.takeError();
  }
  const auto& driver = *loaded;
  const auto query = driver->extension.registeredDeviceIds;
  if (query == nullptr) {
    return qdmi::makeError(
        QDMI_ERROR_FATAL,
        "The MQT Core QDMI driver does not support offline enumeration");
  }
  auto buffer = qdmi::queryRequiredBuffer<llvm::SmallVector<char, 0>>(
      [query](const size_t size, void* ids, size_t* sizeRet) {
        return query(size, static_cast<char*>(ids), sizeRet);
      },
      "Querying registered QDMI device IDs",
      "Querying registered QDMI device IDs");
  if (!buffer) {
    return buffer.takeError();
  }
  std::vector<std::string> ids;
  if (buffer->empty()) {
    return ids;
  }
  if (buffer->back() != '\0') {
    return qdmi::makeError(QDMI_ERROR_FATAL,
                           "The QDMI driver returned an unterminated ID");
  }
  for (const auto id :
       llvm::split(llvm::StringRef(buffer->data(), buffer->size() - 1), '\0')) {
    ids.emplace_back(id);
  }
  return ids;
}

Expected<Device> builtin_driver::openDevice(
    const std::string_view id, const std::string_view deviceSessionJson,
    const std::optional<std::filesystem::path>& driverPath) {
  if (id.empty() || id.find('\0') != std::string_view::npos) {
    return qdmi::makeError(
        QDMI_ERROR_INVALIDARGUMENT,
        "QDMI device ID must not be empty or contain null bytes");
  }
  auto path = driverPath ? normalizePath(*driverPath) : packagedDriverPath();
  if (!path) {
    return path.takeError();
  }
  auto loaded = loadDriverAPI(*path);
  if (!loaded) {
    return loaded.takeError();
  }
  const auto& driver = *loaded;
  if (driver->extension.allocateSession == nullptr) {
    return qdmi::makeError(
        QDMI_ERROR_FATAL, "The QDMI driver does not support targeted sessions");
  }
  QDMI_Session session = nullptr;
  const std::string deviceId{id};
  const auto status = driver->extension.allocateSession(
      deviceId.c_str(), deviceSessionJson.size(),
      deviceSessionJson.empty() ? nullptr : deviceSessionJson.data(), &session);
  SessionGuard guard{session, driver->session_free};
  if (auto error = validateSessionAllocation(status, session)) {
    return error;
  }
  auto owner = std::make_shared<detail::DriverSession>(driver, session);
  // NOLINTNEXTLINE(bugprone-unused-return-value)
  guard.release();
  if (auto error = qdmi::checkError(driver->session_init(session),
                                    "Initializing QDMI device session")) {
    return error;
  }
  auto devices = qdmi::queryRequiredBuffer<llvm::SmallVector<QDMI_Device, 0>>(
      [&](const size_t size, void* value, size_t* sizeRet) {
        return driver->session_query_session_property(
            session, QDMI_SESSION_PROPERTY_DEVICES, size, value, sizeRet);
      },
      "Querying QDMI device", "Querying QDMI device");
  if (!devices) {
    return devices.takeError();
  }
  if (devices->size() != 1) {
    return qdmi::makeError(
        QDMI_ERROR_FATAL,
        "A targeted QDMI session must expose exactly one device");
  }
  auto* const device = devices->front();
  if (device == nullptr) {
    return qdmi::makeError(QDMI_ERROR_FATAL,
                           "A targeted QDMI session returned a null device");
  }
  return Device{device, std::move(owner)};
}

Expected<Device> openDDSIMDevice(std::optional<int64_t> numQubits) {
  std::string overrides;
  if (numQubits) {
    const llvm::json::Value config =
        llvm::json::Object{{"custom1", std::to_string(*numQubits)}};
    overrides = llvm::formatv("{0}", config).str();
  }
  return builtin_driver::openDevice("mqt.ddsim.default", overrides);
}

void detail::JobDeleter::operator()(QDMI_Job_impl_d* const job) const {
  if (job != nullptr) {
    session->api->job_free(job);
  }
}

Expected<size_t> Site::getIndex() const {
  return queryProperty<size_t>(QDMI_SITE_PROPERTY_INDEX);
}
Expected<std::optional<uint64_t>> Site::getT1() const {
  return queryProperty<std::optional<uint64_t>>(QDMI_SITE_PROPERTY_T1);
}
Expected<std::optional<uint64_t>> Site::getT2() const {
  return queryProperty<std::optional<uint64_t>>(QDMI_SITE_PROPERTY_T2);
}
Expected<std::optional<std::string>> Site::getName() const {
  return queryProperty<std::optional<std::string>>(QDMI_SITE_PROPERTY_NAME);
}
Expected<std::optional<int64_t>> Site::getXCoordinate() const {
  return queryProperty<std::optional<int64_t>>(QDMI_SITE_PROPERTY_XCOORDINATE);
}
Expected<std::optional<int64_t>> Site::getYCoordinate() const {
  return queryProperty<std::optional<int64_t>>(QDMI_SITE_PROPERTY_YCOORDINATE);
}
Expected<std::optional<int64_t>> Site::getZCoordinate() const {
  return queryProperty<std::optional<int64_t>>(QDMI_SITE_PROPERTY_ZCOORDINATE);
}
Expected<bool> Site::isZone() const {
  auto result = queryProperty<std::optional<bool>>(QDMI_SITE_PROPERTY_ISZONE);
  if (!result) {
    return result.takeError();
  }
  return (*result).value_or(false);
}
Expected<std::optional<uint64_t>> Site::getXExtent() const {
  return queryProperty<std::optional<uint64_t>>(QDMI_SITE_PROPERTY_XEXTENT);
}
Expected<std::optional<uint64_t>> Site::getYExtent() const {
  return queryProperty<std::optional<uint64_t>>(QDMI_SITE_PROPERTY_YEXTENT);
}
Expected<std::optional<uint64_t>> Site::getZExtent() const {
  return queryProperty<std::optional<uint64_t>>(QDMI_SITE_PROPERTY_ZEXTENT);
}
Expected<std::optional<uint64_t>> Site::getModuleIndex() const {
  return queryProperty<std::optional<uint64_t>>(QDMI_SITE_PROPERTY_MODULEINDEX);
}
Expected<std::optional<uint64_t>> Site::getSubmoduleIndex() const {
  return queryProperty<std::optional<uint64_t>>(
      QDMI_SITE_PROPERTY_SUBMODULEINDEX);
}
Expected<std::string>
Operation::getName(const std::vector<Site>& sites,
                   const std::vector<double>& params) const {
  return queryProperty<std::string>(QDMI_OPERATION_PROPERTY_NAME, sites,
                                    params);
}
Expected<std::optional<size_t>>
Operation::getQubitsNum(const std::vector<Site>& sites,
                        const std::vector<double>& params) const {
  return queryProperty<std::optional<size_t>>(QDMI_OPERATION_PROPERTY_QUBITSNUM,
                                              sites, params);
}
Expected<size_t>
Operation::getParametersNum(const std::vector<Site>& sites,
                            const std::vector<double>& params) const {
  return queryProperty<size_t>(QDMI_OPERATION_PROPERTY_PARAMETERSNUM, sites,
                               params);
}
Expected<Operation::ParameterDomain> Operation::getParameterDomain() const {
  auto endpoints = queryOptionalProperty<std::vector<double>>(
      propertyQuery(QDMI_OPERATION_PROPERTY_PARAMETERDOMAIN, {}, {}),
      "Querying operation parameter domain");
  if (!endpoints) {
    return endpoints.takeError();
  }
  if (!*endpoints) {
    return ParameterDomain{};
  }
  auto count = getParametersNum();
  if (!count) {
    return count.takeError();
  }
  const auto& data = **endpoints;
  if (data.empty() || *count == 0 || data.size() % 2 != 0 ||
      data.size() / 2 % *count != 0) {
    return makeError(QDMI_ERROR_INVALIDARGUMENT,
                     "Incomplete operation parameter domain");
  }
  ParameterDomain result;
  for (size_t offset = 0; offset < data.size();) {
    auto& row = result.emplace_back();
    row.reserve(*count);
    for (size_t i = 0; i < *count; ++i) {
      const auto lo = data.at(offset++);
      const auto hi = data.at(offset++);
      if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
        return makeError(QDMI_ERROR_INVALIDARGUMENT,
                         "Invalid operation parameter range");
      }
      row.emplace_back(lo, hi);
    }
  }
  return result;
}
Expected<std::optional<uint64_t>>
Operation::getDuration(const std::vector<Site>& sites,
                       const std::vector<double>& params) const {
  return queryProperty<std::optional<uint64_t>>(
      QDMI_OPERATION_PROPERTY_DURATION, sites, params);
}
Expected<std::optional<double>>
Operation::getFidelity(const std::vector<Site>& sites,
                       const std::vector<double>& params) const {
  return queryProperty<std::optional<double>>(QDMI_OPERATION_PROPERTY_FIDELITY,
                                              sites, params);
}
Expected<std::optional<uint64_t>>
Operation::getInteractionRadius(const std::vector<Site>& sites,
                                const std::vector<double>& params) const {
  return queryProperty<std::optional<uint64_t>>(
      QDMI_OPERATION_PROPERTY_INTERACTIONRADIUS, sites, params);
}
Expected<std::optional<uint64_t>>
Operation::getBlockingRadius(const std::vector<Site>& sites,
                             const std::vector<double>& params) const {
  return queryProperty<std::optional<uint64_t>>(
      QDMI_OPERATION_PROPERTY_BLOCKINGRADIUS, sites, params);
}
Expected<std::optional<double>>
Operation::getIdlingFidelity(const std::vector<Site>& sites,
                             const std::vector<double>& params) const {
  return queryProperty<std::optional<double>>(
      QDMI_OPERATION_PROPERTY_IDLINGFIDELITY, sites, params);
}
Expected<std::optional<bool>> Operation::isApplicableEverywhere() const {
  return queryOptionalProperty<bool>(
      propertyQuery(QDMI_OPERATION_PROPERTY_ISAPPLICABLEEVERYWHERE, {}, {}),
      "Querying operation applicability");
}
Expected<std::optional<bool>> Operation::supportsArbitraryControls() const {
  return queryOptionalProperty<bool>(
      propertyQuery(QDMI_OPERATION_PROPERTY_SUPPORTSARBITRARYCONTROLS, {}, {}),
      "Querying support for arbitrary positive controls");
}
Expected<bool> Operation::isZoned() const {
  auto result = queryProperty<std::optional<bool>>(
      QDMI_OPERATION_PROPERTY_ISZONED, {}, {});
  if (!result) {
    return result.takeError();
  }
  return (*result).value_or(false);
}
Expected<std::optional<std::vector<Site>>> Operation::getSites() const {
  auto qdmiSitesResult = queryProperty<std::optional<std::vector<QDMI_Site>>>(
      QDMI_OPERATION_PROPERTY_SITES, {}, {});
  if (!qdmiSitesResult) {
    return qdmiSitesResult.takeError();
  }
  auto& qdmiSites = (*qdmiSitesResult);
  if (!qdmiSites.has_value()) {
    return std::optional<std::vector<Site>>{};
  }
  std::vector<Site> returnedSites;
  returnedSites.reserve(qdmiSites->size());
  std::ranges::transform(*qdmiSites, std::back_inserter(returnedSites),
                         [this](const QDMI_Site& site) -> Site {
                           return {device_, session_, site};
                         });
  return std::optional<std::vector<Site>>{std::move(returnedSites)};
}
Expected<std::optional<std::vector<std::pair<Site, Site>>>>
Operation::getSitePairs() const {
  auto qubitsNum = getQubitsNum({}, {});
  if (!qubitsNum) {
    return qubitsNum.takeError();
  }
  if ((*qubitsNum) != 2) {
    return std::optional<std::vector<std::pair<Site, Site>>>{};
  }
  auto zoned = isZoned();
  if (!zoned) {
    return zoned.takeError();
  }
  if ((*zoned)) {
    return std::optional<std::vector<std::pair<Site, Site>>>{};
  }
  auto sites = getSites();
  if (!sites) {
    return sites.takeError();
  }
  const auto& sitesOpt = (*sites);
  if (!sitesOpt || sitesOpt->empty() || sitesOpt->size() % 2 != 0) {
    return std::optional<std::vector<std::pair<Site, Site>>>{};
  }
  std::vector<std::pair<Site, Site>> pairs;
  pairs.reserve(sitesOpt->size() / 2);
  for (size_t i = 0; i < sitesOpt->size(); i += 2) {
    pairs.emplace_back((*sitesOpt)[i], (*sitesOpt)[i + 1]);
  }
  return std::optional<std::vector<std::pair<Site, Site>>>{std::move(pairs)};
}
Expected<std::optional<uint64_t>>
Operation::getMeanShuttlingSpeed(const std::vector<Site>& sites,
                                 const std::vector<double>& params) const {
  return queryProperty<std::optional<uint64_t>>(
      QDMI_OPERATION_PROPERTY_MEANSHUTTLINGSPEED, sites, params);
}
Expected<std::string> Device::getId() const {
  return queryProperty<std::string>(QDMI_DEVICE_PROPERTY_ID);
}
Expected<std::string> Device::getName() const {
  return queryProperty<std::string>(QDMI_DEVICE_PROPERTY_NAME);
}

Expected<std::string> Device::getVersion() const {
  return queryProperty<std::string>(QDMI_DEVICE_PROPERTY_VERSION);
}

Expected<QDMI_Device_Status> Device::getStatus() const {
  return queryProperty<QDMI_Device_Status>(QDMI_DEVICE_PROPERTY_STATUS);
}

Expected<std::string> Device::getLibraryVersion() const {
  return queryProperty<std::string>(QDMI_DEVICE_PROPERTY_LIBRARYVERSION);
}

Expected<size_t> Device::getQubitsNum() const {
  return queryProperty<size_t>(QDMI_DEVICE_PROPERTY_QUBITSNUM);
}

Expected<std::vector<Site>> Device::getSites() const {
  auto qdmiSitesResult =
      queryProperty<std::vector<QDMI_Site>>(QDMI_DEVICE_PROPERTY_SITES);
  if (!qdmiSitesResult) {
    return qdmiSitesResult.takeError();
  }
  auto& qdmiSites = (*qdmiSitesResult);
  std::vector<Site> sites;
  sites.reserve(qdmiSites.size());
  std::ranges::transform(qdmiSites, std::back_inserter(sites),
                         [this](const QDMI_Site& site) -> Site {
                           return {device_, session_, site};
                         });
  return sites;
}

Expected<std::vector<Site>> Device::getRegularSites() const {
  auto result = getSites();
  if (!result) {
    return result.takeError();
  }
  std::vector<Site> sites;
  for (auto& site : (*result)) {
    auto zone = site.isZone();
    if (!zone) {
      return zone.takeError();
    }
    if (!(*zone)) {
      sites.emplace_back(std::move(site));
    }
  }
  return sites;
}

Expected<std::vector<Site>> Device::getZones() const {
  auto result = getSites();
  if (!result) {
    return result.takeError();
  }
  std::vector<Site> sites;
  for (auto& site : (*result)) {
    auto zone = site.isZone();
    if (!zone) {
      return zone.takeError();
    }
    if ((*zone)) {
      sites.emplace_back(std::move(site));
    }
  }
  return sites;
}

Expected<std::vector<Operation>> Device::getOperations() const {
  auto qdmiOperationsResult = queryProperty<std::vector<QDMI_Operation>>(
      QDMI_DEVICE_PROPERTY_OPERATIONS);
  if (!qdmiOperationsResult) {
    return qdmiOperationsResult.takeError();
  }
  auto& qdmiOperations = (*qdmiOperationsResult);
  return wrapOperations(qdmiOperations);
}

Expected<std::optional<std::vector<Operation>>>
Device::queryCustomOperations(const CustomProperty property) const {
  auto propertyResult = detail::toDeviceProperty(property);
  if (!propertyResult) {
    return propertyResult.takeError();
  }
  const auto qdmiProperty = (*propertyResult);
  const auto description =
      ("custom operation list " + llvm::Twine(static_cast<unsigned>(property)))
          .str();
  auto handlesResult = qdmi::queryBuffer<llvm::SmallVector<QDMI_Operation, 0>>(
      [this, qdmiProperty](const size_t size, void* value, size_t* sizeRet) {
        return api().device_query_device_property(device_, qdmiProperty, size,
                                                  value, sizeRet);
      },
      "Querying " + description + " size", "Querying " + description);
  if (!handlesResult) {
    return handlesResult.takeError();
  }
  auto& handles = (*handlesResult);
  if (!handles.has_value()) {
    return std::optional<std::vector<Operation>>{};
  }
  return std::optional<std::vector<Operation>>{wrapOperations(*handles)};
}

std::vector<Operation>
Device::wrapOperations(const std::span<const QDMI_Operation> operations) const {
  std::vector<Operation> wrappedOperations;
  wrappedOperations.reserve(operations.size());
  std::ranges::transform(operations, std::back_inserter(wrappedOperations),
                         [this](const QDMI_Operation& op) -> Operation {
                           return {device_, session_, op};
                         });
  return wrappedOperations;
}

Expected<std::optional<bool>> Device::isFullyConnected() const {
  return queryOptionalProperty<bool>(
      [&](size_t size, void* value, size_t* sizeRet) {
        return api().device_query_device_property(
            device_, QDMI_DEVICE_PROPERTY_ISFULLYCONNECTED, size, value,
            sizeRet);
      },
      "Querying device connectivity");
}
Expected<std::optional<std::vector<std::pair<Site, Site>>>>
Device::getCouplingMap() const {
  auto qdmiCouplingMapResult = queryProperty<
      std::optional<std::vector<std::pair<QDMI_Site, QDMI_Site>>>>(
      QDMI_DEVICE_PROPERTY_COUPLINGMAP);
  if (!qdmiCouplingMapResult) {
    return qdmiCouplingMapResult.takeError();
  }
  auto& qdmiCouplingMap = (*qdmiCouplingMapResult);
  if (!qdmiCouplingMap.has_value()) {
    return std::optional<std::vector<std::pair<Site, Site>>>{};
  }

  std::vector<std::pair<Site, Site>> couplingMap;
  couplingMap.reserve(qdmiCouplingMap->size());
  std::ranges::transform(*qdmiCouplingMap, std::back_inserter(couplingMap),
                         [this](const std::pair<QDMI_Site, QDMI_Site>& pair)
                             -> std::pair<Site, Site> {
                           return {
                               Site{device_, session_, pair.first},
                               Site{device_, session_, pair.second},
                           };
                         });
  return std::optional<std::vector<std::pair<Site, Site>>>{
      std::move(couplingMap)};
}

Expected<std::optional<size_t>> Device::getQueueLength() const {
  return queryProperty<std::optional<size_t>>(QDMI_DEVICE_PROPERTY_QUEUELENGTH);
}

Expected<std::optional<std::string>> Device::getLengthUnit() const {
  return queryProperty<std::optional<std::string>>(
      QDMI_DEVICE_PROPERTY_LENGTHUNIT);
}

Expected<std::optional<double>> Device::getLengthScaleFactor() const {
  return queryProperty<std::optional<double>>(
      QDMI_DEVICE_PROPERTY_LENGTHSCALEFACTOR);
}

Expected<std::optional<std::string>> Device::getDurationUnit() const {
  return queryProperty<std::optional<std::string>>(
      QDMI_DEVICE_PROPERTY_DURATIONUNIT);
}

Expected<std::optional<double>> Device::getDurationScaleFactor() const {
  return queryProperty<std::optional<double>>(
      QDMI_DEVICE_PROPERTY_DURATIONSCALEFACTOR);
}

Expected<std::optional<uint64_t>> Device::getMinAtomDistance() const {
  return queryProperty<std::optional<uint64_t>>(
      QDMI_DEVICE_PROPERTY_MINATOMDISTANCE);
}

Expected<std::vector<QDMI_Program_Format>>
Device::getSupportedProgramFormats() const {
  return queryProperty<std::vector<QDMI_Program_Format>>(
      QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS);
}

Expected<std::vector<Device>> Device::getChildDevices() const {
  auto queried = qdmi::queryBuffer<llvm::SmallVector<QDMI_Device, 0>>(
      [this](const size_t size, void* value, size_t* sizeRet) {
        return api().device_query_device_property(
            device_, QDMI_DEVICE_PROPERTY_CHILDDEVICES, size, value, sizeRet);
      },
      "Querying child devices size", "Querying child devices");
  if (!queried) {
    return queried.takeError();
  }
  if (!*queried) {
    return std::vector<Device>{};
  }
  const auto& handles = **queried;
  std::vector<Device> devices;
  devices.reserve(handles.size());
  std::ranges::transform(handles, std::back_inserter(devices),
                         [this](QDMI_Device_impl_d* const handle) {
                           return Device(handle, session_);
                         });
  return devices;
}

namespace {
/// Require a job from a submission the device may decline.
Expected<Job> requireJob(Expected<std::optional<Job>> job) {
  if (!job) {
    return job.takeError();
  }
  if (!*job) {
    return qdmi::makeError(QDMI_ERROR_NOTSUPPORTED, "Setting programs");
  }
  return std::move(**job);
}

Expected<std::optional<Job>>
submitPreparedJob(Expected<std::optional<Job>> job) {
  if (job && *job) {
    if (auto error = (*job)->submit()) {
      return error;
    }
  }
  return job;
}
} // namespace

Expected<Job> Device::submitJob(const std::string& program,
                                const QDMI_Program_Format format,
                                const JobParameters& parameters) const {
  return requireJob(trySubmitJob(std::span{&program, 1}, format, parameters));
}

Expected<Job> Device::submitJob(const std::span<const std::byte> program,
                                const QDMI_Program_Format format,
                                const JobParameters& parameters) const {
  return requireJob(trySubmitJob(std::span{&program, 1}, format, parameters));
}

Expected<std::optional<Job>>
Device::trySubmitJob(const std::string& program,
                     const QDMI_Program_Format format,
                     const JobParameters& parameters) const {
  return trySubmitJob(std::span{&program, 1}, format, parameters);
}

Expected<std::optional<Job>>
Device::trySubmitJob(const std::span<const std::byte> program,
                     const QDMI_Program_Format format,
                     const JobParameters& parameters) const {
  return trySubmitJob(std::span{&program, 1}, format, parameters);
}

Expected<Job> Device::submitJob(const std::span<const std::string> programs,
                                const QDMI_Program_Format format,
                                const JobParameters& parameters) const {
  return requireJob(trySubmitJob(programs, format, parameters));
}

Expected<std::optional<Job>>
Device::trySubmitJob(const std::span<const std::string> programs,
                     const QDMI_Program_Format format,
                     const JobParameters& parameters) const {
  return submitPreparedJob(tryPrepareJob(programs, format, parameters));
}

Expected<std::optional<Job>>
Device::tryPrepareJob(const std::span<const std::string> programs,
                      const QDMI_Program_Format format,
                      const JobParameters& parameters) const {
  if (isBinaryProgramFormat(format)) {
    return qdmi::makeError(
        QDMI_ERROR_INVALIDARGUMENT,
        "Binary program formats require exact-byte submission");
  }
  llvm::SmallVector<size_t, 1> sizes;
  llvm::SmallVector<const void*, 1> pointers;
  sizes.reserve(programs.size());
  pointers.reserve(programs.size());
  for (const auto& program : programs) {
    auto bytes = detail::programBytes(program, format);
    if (!bytes) {
      return bytes.takeError();
    }
    sizes.push_back(bytes->size());
    pointers.push_back(bytes->data());
  }
  return tryPrepareJobImpl(format, sizes, pointers, parameters);
}

Expected<Job>
Device::submitJob(const std::span<const std::span<const std::byte>> programs,
                  const QDMI_Program_Format format,
                  const JobParameters& parameters) const {
  return requireJob(trySubmitJob(programs, format, parameters));
}

Expected<std::optional<Job>>
Device::trySubmitJob(const std::span<const std::span<const std::byte>> programs,
                     const QDMI_Program_Format format,
                     const JobParameters& parameters) const {
  return submitPreparedJob(tryPrepareJob(programs, format, parameters));
}

Expected<std::optional<Job>> Device::tryPrepareJob(
    const std::span<const std::span<const std::byte>> programs,
    const QDMI_Program_Format format, const JobParameters& parameters) const {
  llvm::SmallVector<size_t, 1> sizes;
  llvm::SmallVector<const void*, 1> pointers;
  sizes.reserve(programs.size());
  pointers.reserve(programs.size());
  for (const auto& program : programs) {
    sizes.push_back(program.size());
    pointers.push_back(program.data());
  }
  return tryPrepareJobImpl(format, sizes, pointers, parameters);
}

Expected<Job> Device::createJob(const JobParameters& parameters) const {
  QDMI_Job job = nullptr;
  if (auto error = qdmi::checkError(api().device_create_job(device_, &job),
                                    "Creating job")) {
    return error;
  }
  Job jobWrapper{job, session_};
  static constexpr std::array CUSTOM_PARAMETERS{
      QDMI_JOB_PARAMETER_CUSTOM1, QDMI_JOB_PARAMETER_CUSTOM2,
      QDMI_JOB_PARAMETER_CUSTOM3, QDMI_JOB_PARAMETER_CUSTOM4,
      QDMI_JOB_PARAMETER_CUSTOM5,
  };
  for (const auto& [value, parameter] :
       llvm::zip_equal(parameters.custom, CUSTOM_PARAMETERS)) {
    if (value) {
      if (auto error = setCustomJobParam(jobWrapper, parameter, *value)) {
        return error;
      }
    }
  }
  if (parameters.seed) {
    if (auto error =
            qdmi::checkError(api().job_set_parameter(
                                 jobWrapper, QDMI_JOB_PARAMETER_SEED,
                                 sizeof(*parameters.seed), &*parameters.seed),
                             "Setting simulator seed")) {
      return error;
    }
  }
  // Devices check program support against the configured shot count.
  if (const auto& shots = parameters.shots) {
    const auto result = api().job_set_parameter(
        jobWrapper, QDMI_JOB_PARAMETER_SHOTSNUM, sizeof(*shots), &*shots);
    // Some devices accept shot counts only for a known program format.
    if (result != QDMI_ERROR_NOTSUPPORTED) {
      if (auto error = qdmi::checkError(result, "Setting number of shots")) {
        return error;
      }
    }
  }
  return jobWrapper;
}

Expected<std::optional<Job>>
Device::tryPrepareJobImpl(const QDMI_Program_Format format,
                          const std::span<const size_t> sizes,
                          const std::span<const void* const> programs,
                          const JobParameters& parameters) const {
  auto job = createJob(parameters);
  if (!job) {
    return job.takeError();
  }
  const auto result = api().job_set_programs(*job, format, programs.size(),
                                             sizes.data(), programs.data());
  if (result == QDMI_ERROR_NOTSUPPORTED) {
    return std::optional<Job>{};
  }
  if (auto error = qdmi::checkError(result, "Setting programs")) {
    return error;
  }
  // The program format determines whether this device accepts shot counts.
  if (const auto& shots = parameters.shots) {
    if (auto error = qdmi::checkError(
            api().job_set_parameter(*job, QDMI_JOB_PARAMETER_SHOTSNUM,
                                    sizeof(*shots), &*shots),
            "Setting number of shots")) {
      return error;
    }
  }
  return std::optional<Job>{std::move(*job)};
}

Expected<bool> Device::supportsJob(const QDMI_Program_Format format,
                                   const size_t count,
                                   const JobParameters& parameters) const {
  auto job = createJob(parameters);
  if (!job) {
    return job.takeError();
  }
  // Null programs check the format and count without changing the job.
  const auto result =
      api().job_set_programs(*job, format, count, nullptr, nullptr);
  if (result == QDMI_ERROR_NOTSUPPORTED) {
    return false;
  }
  if (auto error = qdmi::checkError(result, "Checking program support")) {
    return error;
  }
  return true;
}

Expected<bool> Device::supportsSeed() const {
  QDMI_Job job = nullptr;
  auto result = api().device_create_job(device_, &job);
  if (result == QDMI_SUCCESS) {
    const Job probe{job, session_};
    result =
        api().job_set_parameter(probe, QDMI_JOB_PARAMETER_SEED, 0, nullptr);
    // TODO(#2367): Drop the pre-1.4.1 unknown-enum fallback with QDMI 1.5.0.
    if (result == QDMI_ERROR_INVALIDARGUMENT) {
      return false;
    }
  }
  if (result == QDMI_ERROR_NOTSUPPORTED ||
      result == QDMI_ERROR_PERMISSIONDENIED) {
    return false;
  }
  if (auto error =
          qdmi::checkError(result, "Checking simulator seed support")) {
    return error;
  }
  return true;
}

Expected<Job> Device::retrieveJobById(const std::string_view jobId) const {
  if (jobId.empty() || jobId.find('\0') != std::string_view::npos) {
    return qdmi::makeError(
        QDMI_ERROR_INVALIDARGUMENT,
        "QDMI job ID must not be empty or contain null bytes");
  }
  const std::string id{jobId};
  QDMI_Job job = nullptr;
  if (auto error = qdmi::checkError(
          api().session_retrieve_job_by_id(device_, id.c_str(), &job),
          "Retrieving job")) {
    return error;
  }
  return Job{job, session_};
}

Error Device::setCustomJobParam(QDMI_Job job, const QDMI_Job_Parameter param,
                                const CustomJobParameter& value) const {
  const auto [size, data] = std::visit(
      []<typename T>(const T& payload) -> std::pair<size_t, const void*> {
        if constexpr (std::is_same_v<T, std::string>) {
          return {payload.size() + 1, payload.c_str()};
        } else if constexpr (std::is_same_v<T, std::span<const std::byte>>) {
          return {payload.size(), payload.data()};
        } else {
          static_assert(std::is_trivially_copyable_v<T>,
                        "Custom job parameters must be trivially copyable");
          return {sizeof(T), &payload};
        }
      },
      value);
  if (size == 0) {
    return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                           "Custom parameter bytes must not be empty");
  }
  return qdmi::checkError(api().job_set_parameter(job, param, size, data),
                          "Setting custom parameter");
}

Error Job::submit() const {
  return qdmi::checkError(api().job_submit(job_.get()), "Submitting job");
}

Expected<QDMI_Job_Status> Job::check() const {
  QDMI_Job_Status status{};
  if (auto error = qdmi::checkError(api().job_check(job_.get(), &status),
                                    "Checking job status")) {
    return error;
  }
  return status;
}

Expected<bool> Job::wait(const size_t timeout) const {
  const auto ret = api().job_wait(job_.get(), timeout);
  if (ret == QDMI_SUCCESS) {
    return true;
  }
  if (ret == QDMI_ERROR_TIMEOUT) {
    return false;
  }
  if (auto error = checkError(ret, "Waiting for job")) {
    return error;
  }
  return true;
}

Error Job::cancel() const {
  return qdmi::checkError(api().job_cancel(job_.get()), "Cancelling job");
}

Expected<std::string> Job::getId() const {
  return detail::queryProperty<std::string>(
      [this](const size_t size, void* value, size_t* sizeRet) {
        return api().job_query_property(job_.get(), QDMI_JOB_PROPERTY_ID, size,
                                        value, sizeRet);
      },
      "Querying job ID", "Querying job ID size");
}

Expected<QDMI_Program_Format> Job::getProgramFormat() const {
  QDMI_Program_Format format{};
  if (auto error = qdmi::checkError(
          api().job_query_property(job_.get(), QDMI_JOB_PROPERTY_PROGRAMFORMAT,
                                   sizeof(format), &format, nullptr),
          "Querying program format")) {
    return error;
  }
  return format;
}

Expected<std::vector<std::byte>>
Job::getProgramBytes(const size_t programIndex) const {
  return qdmi::queryRequiredBuffer<std::vector<std::byte>>(
      programQuery(api(), job_.get(), programIndex), "Querying program size",
      "Querying program");
}

Expected<size_t> Job::getProgramSize(const size_t programIndex) const {
  return qdmi::requireSupported(
      qdmi::querySize(programQuery(api(), job_.get(), programIndex),
                      "Querying program size"),
      "Querying program size");
}

Error Job::readProgram(const std::span<std::byte> buffer,
                       const size_t programIndex) const {
  return qdmi::queryInto(programQuery(api(), job_.get(), programIndex), buffer,
                         "Querying program");
}

Expected<std::string> Job::getProgram(const size_t programIndex) const {
  auto formatResult = getProgramFormat();
  if (!formatResult) {
    return formatResult.takeError();
  }
  auto const& format = (*formatResult);
  if (isBinaryProgramFormat(format)) {
    return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                           "Cannot decode a binary program as a string; use "
                           "getProgramBytes()");
  }

  auto program = qdmi::queryRequiredBuffer<std::string>(
      programQuery(api(), job_.get(), programIndex), "Querying program size",
      "Querying program");
  if (!program) {
    return program.takeError();
  }
  if (auto error = detail::stripTerminator(*program, "Querying program")) {
    return error;
  }
  return program;
}

Expected<size_t> Job::getNumShots() const {
  size_t numShots = 0;
  if (auto error = qdmi::checkError(
          api().job_query_property(job_.get(), QDMI_JOB_PROPERTY_SHOTSNUM,
                                   sizeof(numShots), &numShots, nullptr),
          "Querying number of shots")) {
    return error;
  }
  return numShots;
}

Expected<uint32_t> Job::getSeed() const {
  uint32_t seed = 0;
  if (auto error = qdmi::checkError(
          api().job_query_property(job_.get(), QDMI_JOB_PROPERTY_SEED,
                                   sizeof(seed), &seed, nullptr),
          "Querying simulator seed")) {
    return error;
  }
  return seed;
}

Expected<size_t> Job::getNumPrograms() const {
  size_t count = 0;
  if (auto error = qdmi::checkError(
          api().job_query_property(job_.get(), QDMI_JOB_PROPERTY_PROGRAMSNUM,
                                   sizeof(count), &count, nullptr),
          "Querying program count")) {
    return error;
  }
  return count;
}

Expected<std::optional<QDMI_Job_Status>>
Job::getProgramStatus(const size_t programIndex) const {
  QDMI_Job_Status status{};
  const auto result =
      api().job_get_program_status(job_.get(), programIndex, &status);
  if (result == QDMI_ERROR_NOTSUPPORTED) {
    return std::optional<QDMI_Job_Status>{};
  }
  if (auto error = qdmi::checkError(result, "Querying program status")) {
    return error;
  }
  return std::optional{status};
}

Expected<std::vector<std::byte>>
Job::getResults(const QDMI_Job_Result result, const size_t programIndex) const {
  return fetchResult<std::vector<std::byte>>(api(), job_.get(), programIndex,
                                             result, "result");
}

Expected<size_t> Job::getResultSize(const QDMI_Job_Result result,
                                    const size_t programIndex) const {
  return qdmi::requireSupported(
      qdmi::querySize(resultQuery(api(), job_.get(), programIndex, result),
                      "Querying result size"),
      "Querying result size");
}

Error Job::readResult(const QDMI_Job_Result result,
                      const std::span<std::byte> buffer,
                      const size_t programIndex) const {
  return qdmi::queryInto(resultQuery(api(), job_.get(), programIndex, result),
                         buffer, "Querying result");
}

Expected<std::optional<size_t>> Job::getQueuePosition() const {
  size_t queuePosition = 0;
  const auto result =
      api().job_query_property(job_.get(), QDMI_JOB_PROPERTY_QUEUEPOSITION,
                               sizeof(queuePosition), &queuePosition, nullptr);
  return detail::queuePositionFromResult(result, queuePosition);
}

Expected<std::vector<std::string>>
Job::getShots(const size_t programIndex) const {
  auto packed = detail::getPackedShots(*this, programIndex);
  if (!packed) {
    return packed.takeError();
  }
  std::vector<std::string> parsed;
  parsed.reserve(packed->count);
  for (const auto bits : packed->rows()) {
    parsed.emplace_back(bits.data(), bits.size());
  }
  return parsed;
}

Expected<std::map<std::string, size_t>>
Job::getCounts(const size_t programIndex) const {
  return getSparseResult<size_t>(api(), job_.get(), programIndex,
                                 QDMI_JOB_RESULT_HIST_KEYS,
                                 QDMI_JOB_RESULT_HIST_VALUES, "histogram",
                                 "Histogram key/value count mismatch");
}

Expected<std::vector<std::complex<double>>>
Job::getDenseStateVector(const size_t programIndex) const {
  return fetchResult<std::vector<std::complex<double>>>(
      api(), job_.get(), programIndex, QDMI_JOB_RESULT_STATEVECTOR_DENSE,
      "dense state vector");
}

Expected<std::vector<double>>
Job::getDenseProbabilities(const size_t programIndex) const {
  return fetchResult<std::vector<double>>(api(), job_.get(), programIndex,
                                          QDMI_JOB_RESULT_PROBABILITIES_DENSE,
                                          "dense probabilities");
}

Expected<std::map<std::string, std::complex<double>>>
Job::getSparseStateVector(const size_t programIndex) const {
  return getSparseResult<std::complex<double>>(
      api(), job_.get(), programIndex, QDMI_JOB_RESULT_STATEVECTOR_SPARSE_KEYS,
      QDMI_JOB_RESULT_STATEVECTOR_SPARSE_VALUES, "sparse state vector",
      "Sparse state vector key/value count mismatch");
}

Expected<std::map<std::string, double>>
Job::getSparseProbabilities(const size_t programIndex) const {
  return getSparseResult<double>(
      api(), job_.get(), programIndex,
      QDMI_JOB_RESULT_PROBABILITIES_SPARSE_KEYS,
      QDMI_JOB_RESULT_PROBABILITIES_SPARSE_VALUES, "sparse probabilities",
      "Sparse probabilities key/value count mismatch");
}

Expected<Device> Session::openDevice(const std::string_view id,
                                     const SessionConfig& config) {
  auto session = Session::create(config);
  if (!session) {
    return session.takeError();
  }
  return session->getDevice(id);
}

Expected<std::vector<std::string>> Session::getDeviceIds() {
  std::vector<std::string> ids;
  auto devices = getDevices();
  if (!devices) {
    return devices.takeError();
  }
  for (const auto& device : *devices) {
    auto id = device.getId();
    if (!id) {
      return id.takeError();
    }
    ids.emplace_back(*id);
  }
  return ids;
}

Expected<Device> Session::getDevice(const std::string_view id) {
  if (id.empty() || id.find('\0') != std::string_view::npos) {
    return qdmi::makeError(
        QDMI_ERROR_INVALIDARGUMENT,
        "QDMI device ID must not be empty or contain null bytes");
  }
  auto devices = getDevices();
  if (!devices) {
    return devices.takeError();
  }
  std::string available;
  for (const auto& device : *devices) {
    auto candidateId = device.getId();
    if (!candidateId) {
      return candidateId.takeError();
    }
    if (*candidateId == id) {
      return device;
    }
    if (!available.empty()) {
      available += ", ";
    }
    available += *candidateId;
  }
  return qdmi::makeError(QDMI_ERROR_OUTOFRANGE,
                         "QDMI driver session has no device with ID '" +
                             std::string(id) +
                             "'; available IDs: " + available);
}

Expected<Session> Session::create(const SessionConfig& config) {
  auto allocated = allocateSession(config);
  if (!allocated) {
    return allocated.takeError();
  }
  Session session;
  session.session_ = std::move(*allocated);
  const auto setParameter = [&session](const std::optional<std::string>& value,
                                       QDMI_Session_Parameter param) -> Error {
    if (!value) {
      return Error::success();
    }
    const auto status = session.api().session_set_parameter(
        session.session_->handle.get(), param, value->size() + 1U,
        value->c_str());
    // Authentication fields are optional. Never silently drop a custom slot.
    if (status == QDMI_ERROR_NOTSUPPORTED &&
        param < QDMI_SESSION_PARAMETER_MAX) {
      llvm::errs() << llvm::formatv(
          "[mqt-core] [info] Session parameter {0} not supported (skipped)\n",
          qdmi::toString(param));
      return Error::success();
    }
    return qdmi::checkError(status, llvm::Twine("Setting session parameter ") +
                                        qdmi::toString(param));
  };
  for (const auto& [value, parameter] : std::array{
           std::pair{&config.token, QDMI_SESSION_PARAMETER_TOKEN},
           std::pair{&config.authUrl, QDMI_SESSION_PARAMETER_AUTHURL},
           std::pair{&config.username, QDMI_SESSION_PARAMETER_USERNAME},
           std::pair{&config.password, QDMI_SESSION_PARAMETER_PASSWORD},
           std::pair{&config.projectId, QDMI_SESSION_PARAMETER_PROJECTID},
       }) {
    if (auto error = setParameter(*value, parameter)) {
      return error;
    }
  }
  static constexpr std::array CUSTOM_PARAMETERS{
      QDMI_SESSION_PARAMETER_CUSTOM1, QDMI_SESSION_PARAMETER_CUSTOM2,
      QDMI_SESSION_PARAMETER_CUSTOM3, QDMI_SESSION_PARAMETER_CUSTOM4,
      QDMI_SESSION_PARAMETER_CUSTOM5,
  };
  for (const auto& [value, parameter] :
       llvm::zip_equal(config.custom, CUSTOM_PARAMETERS)) {
    if (auto error = setParameter(value, parameter)) {
      return error;
    }
  }
  if (config.authFile) {
    auto filename = detail::pathToString(*config.authFile);
    if (!filename) {
      return filename.takeError();
    }
    if (auto error = setParameter(*filename, QDMI_SESSION_PARAMETER_AUTHFILE)) {
      return error;
    }
  }
  if (auto error = qdmi::checkError(
          session.api().session_init(session.session_->handle.get()),
          "Initializing session")) {
    return error;
  }
  return session;
}

Expected<std::vector<Device>> Session::getDevices() {
  auto qdmiDevicesResult =
      queryProperty<std::vector<QDMI_Device>>(QDMI_SESSION_PROPERTY_DEVICES);
  if (!qdmiDevicesResult) {
    return qdmiDevicesResult.takeError();
  }
  auto& qdmiDevices = (*qdmiDevicesResult);
  std::vector<Device> devices;
  devices.reserve(qdmiDevices.size());
  std::ranges::transform(qdmiDevices, std::back_inserter(devices),
                         [this](QDMI_Device_impl_d* const& dev) -> Device {
                           return {dev, session_};
                         });
  return devices;
}
} // namespace qdmi
