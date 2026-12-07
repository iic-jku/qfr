/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file QDMI.hpp
/// QDMI C++ device-management interface.

#pragma once

#include "qdmi/common/Common.hpp"

#include "qdmi/client.h"
#include "qdmi/types.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace qdmi {
class Job;

/// Identifies one of QDMI's implementation-defined custom slots.
///
/// The same selector is used for custom device, site, operation, and
/// job properties as well as custom job results.
enum class CustomProperty : std::uint8_t {
  Custom1 = 1,
  Custom2 = 2,
  Custom3 = 3,
  Custom4 = 4,
  Custom5 = 5,
};

/// Concept for supported custom property value types.
///
/// Raw bytes provide a lossless fallback for implementation-defined
/// types that cannot be represented by one of the scalar alternatives.
template <typename T>
concept custom_property_value =
    std::same_as<T, std::string> || std::same_as<T, bool> ||
    std::same_as<T, int> || std::same_as<T, double> ||
    std::same_as<T, std::vector<std::byte>>;

namespace detail {
struct DriverAPI {
  std::shared_ptr<void> library;
  decltype(&::QDMI_session_alloc) session_alloc{};
  decltype(&::QDMI_session_init) session_init{};
  decltype(&::QDMI_session_free) session_free{};
  decltype(&::QDMI_session_set_parameter) session_set_parameter{};
  decltype(&::QDMI_session_query_session_property)
      session_query_session_property{};
  decltype(&::QDMI_device_create_job) device_create_job{};
  decltype(&::QDMI_session_retrieve_job_by_id) session_retrieve_job_by_id{};
  decltype(&::QDMI_job_free) job_free{};
  decltype(&::QDMI_job_set_parameter) job_set_parameter{};
  decltype(&::QDMI_job_set_programs) job_set_programs{};
  decltype(&::QDMI_job_get_program) job_get_program{};
  decltype(&::QDMI_job_get_program_status) job_get_program_status{};
  decltype(&::QDMI_job_query_property) job_query_property{};
  decltype(&::QDMI_job_submit) job_submit{};
  decltype(&::QDMI_job_cancel) job_cancel{};
  decltype(&::QDMI_job_check) job_check{};
  decltype(&::QDMI_job_wait) job_wait{};
  decltype(&::QDMI_job_get_results) job_get_results{};
  decltype(&::QDMI_device_query_device_property) device_query_device_property{};
  decltype(&::QDMI_device_query_site_property) device_query_site_property{};
  decltype(&::QDMI_device_query_operation_property)
      device_query_operation_property{};
};

/// Owns a driver session and keeps its library loaded.
struct DriverSession {
  DriverSession(std::shared_ptr<const DriverAPI> selectedApi,
                QDMI_Session selectedSession)
      : api(std::move(selectedApi)),
        handle(selectedSession, api->session_free) {}

  std::shared_ptr<const DriverAPI> api;
  std::unique_ptr<QDMI_Session_impl_d, decltype(&QDMI_session_free)> handle;
};

struct JobDeleter {
  void operator()(QDMI_Job_impl_d* job) const;
  std::shared_ptr<DriverSession> session;
};

/// Remove the terminator that a QDMI provider must append to a string.
[[nodiscard]] inline llvm::Error stripTerminator(std::string& value,
                                                 const llvm::Twine& message) {
  if (value.empty() || value.back() != '\0') {
    return qdmi::makeError(QDMI_ERROR_FATAL,
                           message + ": missing string terminator");
  }
  value.pop_back();
  return llvm::Error::success();
}

[[nodiscard]] inline llvm::Expected<std::optional<size_t>>
queuePositionFromResult(const int result, const size_t queuePosition) {
  if (result == QDMI_ERROR_NOTSUPPORTED || result == QDMI_ERROR_BADSTATE) {
    return std::optional<size_t>{};
  }
  if (auto error = checkError(result, "Querying job queue position")) {
    return error;
  }
  return std::optional<size_t>{std::move(queuePosition)};
}

/// Return a comma-separated list of `count` entries without its optional final
/// comma, or nothing if the list has a different number of entries.
///
/// The count tells empty entries apart from a final comma.
[[nodiscard]] inline std::optional<llvm::StringRef>
trimList(const llvm::StringRef list, const size_t count) {
  if (count == 0) {
    return list.empty() ? std::optional{list} : std::nullopt;
  }
  const auto commas = list.count(',');
  if (commas == count && list.ends_with(",")) {
    return list.drop_back();
  }
  return commas == count - 1 ? std::optional{list} : std::nullopt;
}

/// Owns the provider's SHOTS payload and its validated number of rows.
struct PackedShots {
  llvm::SmallVector<std::byte, 0> bytes;
  size_t count = 0;

  [[nodiscard]] static llvm::Expected<PackedShots>
  parse(llvm::SmallVector<std::byte, 0> bytes, size_t count);

  /// Split the payload lazily, including empty shots.
  [[nodiscard]] auto rows() const {
    llvm::StringRef payload;
    if (count != 0) {
      payload = {reinterpret_cast<const char*>(bytes.data()), bytes.size() - 1};
    }
    return llvm::split(payload, ',');
  }
};

[[nodiscard]] llvm::Expected<PackedShots> getPackedShots(const Job& job,
                                                         size_t programIndex);

template <custom_property_value T, typename Query>
[[nodiscard]] llvm::Expected<std::optional<T>>
queryCustomValue(Query query, const llvm::Twine& description) {
  if constexpr (std::same_as<T, std::vector<std::byte>> ||
                std::same_as<T, std::string>) {
    auto value = queryBuffer<T>(query, "Querying " + description + " size",
                                "Querying " + description);
    if constexpr (std::same_as<T, std::string>) {
      if (value && *value) {
        if (auto error = stripTerminator(**value, "Querying " + description)) {
          return error;
        }
      }
    }
    return value;
  } else {
    auto size = querySize(query, "Querying " + description + " size");
    if (!size) {
      return size.takeError();
    }
    if (!*size) {
      return std::optional<T>{};
    }
    if (**size != sizeof(T)) {
      return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                             "Cannot decode " + description + ": expected " +
                                 llvm::Twine(sizeof(T)) +
                                 " bytes, but the device reported " +
                                 llvm::Twine(**size));
    }
    T value{};
    if (auto error =
            queryInto(query, std::as_writable_bytes(std::span(&value, 1)),
                      "Querying " + description)) {
      return error;
    }
    return std::optional<T>{value};
  }
}

[[nodiscard]] inline llvm::Expected<QDMI_Device_Property>
toDeviceProperty(const CustomProperty property) {
  switch (property) {
  case CustomProperty::Custom1:
    return QDMI_DEVICE_PROPERTY_CUSTOM1;
  case CustomProperty::Custom2:
    return QDMI_DEVICE_PROPERTY_CUSTOM2;
  case CustomProperty::Custom3:
    return QDMI_DEVICE_PROPERTY_CUSTOM3;
  case CustomProperty::Custom4:
    return QDMI_DEVICE_PROPERTY_CUSTOM4;
  case CustomProperty::Custom5:
    return QDMI_DEVICE_PROPERTY_CUSTOM5;
  }
  return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                         "Invalid custom property selector");
}

[[nodiscard]] inline llvm::Expected<QDMI_Site_Property>
toSiteProperty(const CustomProperty property) {
  switch (property) {
  case CustomProperty::Custom1:
    return QDMI_SITE_PROPERTY_CUSTOM1;
  case CustomProperty::Custom2:
    return QDMI_SITE_PROPERTY_CUSTOM2;
  case CustomProperty::Custom3:
    return QDMI_SITE_PROPERTY_CUSTOM3;
  case CustomProperty::Custom4:
    return QDMI_SITE_PROPERTY_CUSTOM4;
  case CustomProperty::Custom5:
    return QDMI_SITE_PROPERTY_CUSTOM5;
  }
  return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                         "Invalid custom property selector");
}

[[nodiscard]] inline llvm::Expected<QDMI_Operation_Property>
toOperationProperty(const CustomProperty property) {
  switch (property) {
  case CustomProperty::Custom1:
    return QDMI_OPERATION_PROPERTY_CUSTOM1;
  case CustomProperty::Custom2:
    return QDMI_OPERATION_PROPERTY_CUSTOM2;
  case CustomProperty::Custom3:
    return QDMI_OPERATION_PROPERTY_CUSTOM3;
  case CustomProperty::Custom4:
    return QDMI_OPERATION_PROPERTY_CUSTOM4;
  case CustomProperty::Custom5:
    return QDMI_OPERATION_PROPERTY_CUSTOM5;
  }
  return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                         "Invalid custom property selector");
}

[[nodiscard]] inline llvm::Expected<QDMI_Job_Property>
toJobProperty(const CustomProperty property) {
  switch (property) {
  case CustomProperty::Custom1:
    return QDMI_JOB_PROPERTY_CUSTOM1;
  case CustomProperty::Custom2:
    return QDMI_JOB_PROPERTY_CUSTOM2;
  case CustomProperty::Custom3:
    return QDMI_JOB_PROPERTY_CUSTOM3;
  case CustomProperty::Custom4:
    return QDMI_JOB_PROPERTY_CUSTOM4;
  case CustomProperty::Custom5:
    return QDMI_JOB_PROPERTY_CUSTOM5;
  }
  return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                         "Invalid custom property selector");
}

[[nodiscard]] inline llvm::Expected<QDMI_Job_Result>
toJobResult(const CustomProperty property) {
  switch (property) {
  case CustomProperty::Custom1:
    return QDMI_JOB_RESULT_CUSTOM1;
  case CustomProperty::Custom2:
    return QDMI_JOB_RESULT_CUSTOM2;
  case CustomProperty::Custom3:
    return QDMI_JOB_RESULT_CUSTOM3;
  case CustomProperty::Custom4:
    return QDMI_JOB_RESULT_CUSTOM4;
  case CustomProperty::Custom5:
    return QDMI_JOB_RESULT_CUSTOM5;
  }
  return qdmi::makeError(QDMI_ERROR_INVALIDARGUMENT,
                         "Invalid custom property selector");
}
} // namespace detail

/// Returns whether a program format carries a binary payload.
///
/// `QDMI_PROGRAM_FORMAT_QIRBASEMODULE`,
/// `QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE`, and `QDMI_PROGRAM_FORMAT_QPY` hold
/// bitcode or another serialized object. Such a payload can contain a null byte
/// and is not text, so it must be submitted as exact bytes. The string overload
/// of `Device::submitJob` rejects these formats.
/// @param format The program format to classify.
/// @return True if the format requires exact-byte submission.
[[nodiscard]] constexpr bool
isBinaryProgramFormat(const QDMI_Program_Format format) noexcept {
  return format == QDMI_PROGRAM_FORMAT_QIRBASEMODULE ||
         format == QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE ||
         format == QDMI_PROGRAM_FORMAT_QPY;
}

namespace detail {
/// Borrow the exact bytes of an owned payload, including the text terminator.
[[nodiscard]] inline llvm::Expected<std::span<const std::byte>>
programBytes(const std::string& payload, QDMI_Program_Format format) {
  size_t size = payload.size();
  if (!isBinaryProgramFormat(format)) {
    const auto terminator = payload.find('\0');
    if (terminator == std::string::npos) {
      ++size;
    } else if (terminator != size - 1) {
      return qdmi::makeError(
          QDMI_ERROR_INVALIDARGUMENT,
          "Text programs must not contain embedded null bytes");
    }
  }
  return std::as_bytes(std::span(payload.c_str(), size));
}
} // namespace detail

/// Concept for ranges that are contiguous in memory and can be
/// constructed with a size.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
template <typename T>
concept size_constructible_contiguous_range =
    std::ranges::contiguous_range<T> && std::constructible_from<T, size_t> &&
    requires { typename T::value_type; } && requires(T t) {
      { t.data() } -> std::same_as<typename T::value_type*>;
    };
/// Concept for types that are either integral, floating point, bool,
/// std::string, or QDMI_Device_Status.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
template <typename T>
concept value_or_string =
    std::integral<T> || std::floating_point<T> || std::same_as<T, bool> ||
    std::same_as<T, std::string> || std::same_as<T, QDMI_Device_Status>;

/// Concept for types that are either value_or_string or
/// size_constructible_contiguous_range.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
template <typename T>
concept value_or_string_or_vector =
    value_or_string<T> || size_constructible_contiguous_range<T>;

/// Concept for types that are std::optional of value_or_string.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
template <typename T>
concept is_optional = requires { typename T::value_type; } &&
                      std::same_as<T, std::optional<typename T::value_type>>;

/// Concept for types that are either std::string or std::optional of
/// std::string.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
template <typename T>
concept string_or_optional_string =
    std::same_as<T, std::string> ||
    (is_optional<T> && std::same_as<typename T::value_type, std::string>);

/// @see remove_optional_t
/// The name follows the standard-library type-trait convention.
// NOLINTNEXTLINE(readability-identifier-naming)
template <typename T> struct remove_optional {
  using type = T;
};

/// @see remove_optional_t
template <typename U> struct remove_optional<std::optional<U>> {
  using type = U;
};

/// Helper type to strip std::optional from a type if it is present.
///
/// This is useful for template metaprogramming when you want to work
/// with the underlying type of optional without caring about its optionality.
/// @tparam T The type to strip optional from.
template <typename T> using remove_optional_t = remove_optional<T>::type;

/// Concept for types that are either size_constructible_contiguous_range
/// or std::optional of size_constructible_contiguous_range.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
/// @see Operation::queryProperty
template <typename T>
concept maybe_optional_size_constructible_contiguous_range =
    size_constructible_contiguous_range<remove_optional_t<T>>;

/// Concept for types that are either value_or_string or std::optional of
/// value_or_string.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
/// @see Site::queryProperty
template <typename T>
concept maybe_optional_value_or_string = value_or_string<remove_optional_t<T>>;

/// Concept for types that are either value_or_string_or_vector or
/// std::optional of value_or_string_or_vector.
///
/// This concept is used to constrain the template parameter of the
/// `queryProperty` method.
/// @tparam T The type to check.
/// @see Operation::queryProperty
template <typename T>
concept maybe_optional_value_or_string_or_vector =
    value_or_string_or_vector<remove_optional_t<T>>;

namespace detail {
/// Decode a standard property while preserving optional support and
/// diagnostics.
template <maybe_optional_value_or_string_or_vector T, typename Query>
[[nodiscard]] llvm::Expected<T>
queryProperty(Query query, const llvm::Twine& msg, const llvm::Twine& sizeMsg) {
  if constexpr (string_or_optional_string<T> ||
                maybe_optional_size_constructible_contiguous_range<T>) {
    auto value = queryBuffer<remove_optional_t<T>>(query, sizeMsg, msg);
    if (!value) {
      return value.takeError();
    }
    if (!*value) {
      if constexpr (is_optional<T>) {
        return T{};
      } else {
        return checkError(QDMI_ERROR_NOTSUPPORTED, sizeMsg);
      }
    }
    if constexpr (string_or_optional_string<T>) {
      if (auto error = stripTerminator(**value, msg)) {
        return error;
      }
    }
    return T{std::move(**value)};
  } else {
    remove_optional_t<T> value{};
    const auto result = query(sizeof(remove_optional_t<T>), &value, nullptr);

    if constexpr (is_optional<T>) {
      if (result == QDMI_ERROR_NOTSUPPORTED) {
        return T{};
      }
    }

    if (auto error = checkError(result, msg)) {
      return error;
    }
    return T{std::move(value)};
  }
}
} // namespace detail

/// Configuration structure for session authentication parameters.
///
/// All parameters are optional. Only set the parameters needed for
/// your authentication method. Parameters are validated when the session is
/// constructed.
struct SessionConfig {
  /// QDMI driver library.
  ///
  /// Uses the environment or packaged driver when omitted.
  std::optional<std::filesystem::path> driverPath;
  /// Authentication token
  std::optional<std::string> token;
  /// Path to file containing authentication information
  std::optional<std::filesystem::path> authFile;
  /// URL to authentication server
  std::optional<std::string> authUrl;
  /// Username for authentication
  std::optional<std::string> username;
  /// Password for authentication
  std::optional<std::string> password;
  /// Project ID for session
  std::optional<std::string> projectId;
  /// Custom configuration parameter 1
  std::optional<std::string> custom1;
  /// Custom configuration parameter 2
  std::optional<std::string> custom2;
  /// Custom configuration parameter 3
  std::optional<std::string> custom3;
  /// Custom configuration parameter 4
  std::optional<std::string> custom4;
  /// Custom configuration parameter 5
  std::optional<std::string> custom5;
};

class Site;
class Device;
class Operation;

namespace builtin_driver {
/// Stage one device manifest in MQT Core's optional driver extension.
llvm::Error addManifest(const std::filesystem::path& path);

/// List enabled stable IDs without loading devices or contacting device
/// services.
///
/// Uses the builtin MQT Core QDMI driver and makes its configuration immutable
/// on the first call.
[[nodiscard]] llvm::Expected<std::vector<std::string>> registeredDeviceIds();

/// Open one device through the builtin MQT Core QDMI driver with session
/// overrides.
///
/// @param id Stable device ID.
/// @param deviceSessionJson JSON session overrides.
/// @param driverPath Optional compatible extension path. By default, this call
/// uses the MQT Core QDMI driver and ignores `MQT_CORE_QDMI_DRIVER`.
[[nodiscard]] llvm::Expected<Device> openDevice(
    std::string_view id, std::string_view deviceSessionJson = {},
    const std::optional<std::filesystem::path>& driverPath = std::nullopt);
} // namespace builtin_driver

/// Open an independent DDSIM session through the builtin QDMI driver.
///
/// @param numQubits Maximum number of qubits, from 1 to 65,535. Omit to use
/// the configured device width.
[[nodiscard]] llvm::Expected<Device>
openDDSIMDevice(std::optional<int64_t> numQubits = std::nullopt);

/// One initialized session with a QDMI driver.
///
/// Devices and jobs retain the session and its driver library.
///
/// @see QDMI_Session
class Session {
public:
  /// Opens a client-visible QDMI device in a fresh session.
  ///
  /// @param id Stable device ID.
  /// @param config QDMI driver and authentication configuration.
  /// @return A device wrapper that retains the fresh session.
  [[nodiscard]] static llvm::Expected<Device>
  openDevice(std::string_view id, const SessionConfig& config = {});

  /// Constructs a new QDMI Session with optional authentication.
  ///
  /// @param config Optional session configuration containing authentication
  /// parameters. If not provided, uses default (no authentication).
  ///
  /// Creates, allocates, and initializes a new QDMI session.
  [[nodiscard]] static llvm::Expected<Session>
  create(const SessionConfig& config = {});

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&) noexcept = default;
  Session& operator=(Session&&) noexcept = default;

  /// @see QDMI_SESSION_PROPERTY_DEVICES
  [[nodiscard]] llvm::Expected<std::vector<Device>> getDevices();

  /// Returns the stable IDs of devices visible to this session.
  [[nodiscard]] llvm::Expected<std::vector<std::string>> getDeviceIds();

  /// Returns the device with the given stable ID, or reports an error if it is
  /// absent.
  [[nodiscard]] llvm::Expected<Device> getDevice(std::string_view id);

private:
  Session() = default;
  [[nodiscard]] const detail::DriverAPI& api() const { return *session_->api; }

  /// Query a session property.
  template <size_constructible_contiguous_range T>
  [[nodiscard]] llvm::Expected<T>
  queryProperty(const QDMI_Session_Property prop) const {
    return detail::queryProperty<T>(
        [&](const size_t size, void* value, size_t* sizeRet) {
          return session_->api->session_query_session_property(
              session_->handle.get(), prop, size, value, sizeRet);
        },
        llvm::Twine("Querying ") + qdmi::toString(prop),
        llvm::Twine("Querying the size of ") + qdmi::toString(prop));
  }

  std::shared_ptr<detail::DriverSession> session_;
};

static_assert(!std::is_copy_constructible<Session>());
static_assert(!std::is_copy_assignable<Session>());
static_assert(std::is_move_constructible<Session>());
static_assert(std::is_move_assignable<Session>());

/// Class representing a quantum device.
///
/// This class provides methods to query properties of the device,
/// its sites, and its operations.
///
/// The class can only be constructed by Session instances.
///
/// @see QDMI_Device
class Device {
public:
  // NOLINTNEXTLINE(google-explicit-constructor, *-explicit-conversions)
  operator QDMI_Device() const { return device_; }

  /// @see QDMI_DEVICE_PROPERTY_ID
  [[nodiscard]] llvm::Expected<std::string> getId() const;

  /// @see QDMI_DEVICE_PROPERTY_NAME
  [[nodiscard]] llvm::Expected<std::string> getName() const;

  /// @see QDMI_DEVICE_PROPERTY_VERSION
  [[nodiscard]] llvm::Expected<std::string> getVersion() const;

  /// @see QDMI_DEVICE_PROPERTY_STATUS
  [[nodiscard]] llvm::Expected<QDMI_Device_Status> getStatus() const;

  /// @see QDMI_DEVICE_PROPERTY_LIBRARYVERSION
  [[nodiscard]] llvm::Expected<std::string> getLibraryVersion() const;

  /// @see QDMI_DEVICE_PROPERTY_QUBITSNUM
  [[nodiscard]] llvm::Expected<size_t> getQubitsNum() const;

  /// @see QDMI_DEVICE_PROPERTY_SITES
  [[nodiscard]] llvm::Expected<std::vector<Site>> getSites() const;

  /// Returns the list of regular sites (without zone sites) available
  /// on the device.
  ///
  /// Filters all sites and only returns regular sites, i.e., where
  /// `isZone()` yields `false`. These represent actual potential physical
  /// qubit locations on the device lattice.
  /// @returns vector of regular sites
  /// @see QDMI_DEVICE_PROPERTY_SITES
  [[nodiscard]] llvm::Expected<std::vector<Site>> getRegularSites() const;

  /// Returns the list of zone sites (without regular sites) available
  /// on the device.
  ///
  /// Filters all sites and only returns zone sites, i.e., where
  /// `isZone()` yields `true`. These represent a zone, i.e., an extent where
  /// zoned operations can be performed, not individual qubit locations.
  /// @returns a vector of zone sites
  /// @see QDMI_DEVICE_PROPERTY_SITES
  [[nodiscard]] llvm::Expected<std::vector<Site>> getZones() const;

  /// @see QDMI_DEVICE_PROPERTY_OPERATIONS
  [[nodiscard]] llvm::Expected<std::vector<Operation>> getOperations() const;

  /// @see QDMI_DEVICE_PROPERTY_ISFULLYCONNECTED
  [[nodiscard]] llvm::Expected<std::optional<bool>> isFullyConnected() const;

  /// @see QDMI_DEVICE_PROPERTY_COUPLINGMAP
  [[nodiscard]] llvm::Expected<
      std::optional<std::vector<std::pair<Site, Site>>>>
  getCouplingMap() const;

  /// @see QDMI_DEVICE_PROPERTY_QUEUELENGTH
  [[nodiscard]] llvm::Expected<std::optional<size_t>> getQueueLength() const;

  /// @see QDMI_DEVICE_PROPERTY_LENGTHUNIT
  [[nodiscard]] llvm::Expected<std::optional<std::string>>
  getLengthUnit() const;

  /// @see QDMI_DEVICE_PROPERTY_LENGTHSCALEFACTOR
  [[nodiscard]] llvm::Expected<std::optional<double>>
  getLengthScaleFactor() const;

  /// @see QDMI_DEVICE_PROPERTY_DURATIONUNIT
  [[nodiscard]] llvm::Expected<std::optional<std::string>>
  getDurationUnit() const;

  /// @see QDMI_DEVICE_PROPERTY_DURATIONSCALEFACTOR
  [[nodiscard]] llvm::Expected<std::optional<double>>
  getDurationScaleFactor() const;

  /// @see QDMI_DEVICE_PROPERTY_MINATOMDISTANCE
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>>
  getMinAtomDistance() const;

  /// @see QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS
  [[nodiscard]] llvm::Expected<std::vector<QDMI_Program_Format>>
  getSupportedProgramFormats() const;

  /// Returns the direct child devices managed by this device.
  ///
  /// @return The child devices, or an empty vector if child devices are not
  /// supported.
  /// @see QDMI_DEVICE_PROPERTY_CHILDDEVICES
  [[nodiscard]] llvm::Expected<std::vector<Device>> getChildDevices() const;

  /// Queries an implementation-defined custom device property.
  ///
  /// @tparam T Expected value type. Use `std::vector<std::byte>` to retrieve
  /// the raw value without interpretation.
  /// @param property Custom property slot to query.
  /// @return The decoded value, or `std::nullopt` if the slot is unsupported.
  /// Returns QDMI_ERROR_INVALIDARGUMENT If the returned bytes do not match `T`.
  template <custom_property_value T>
  [[nodiscard]] llvm::Expected<std::optional<T>>
  queryCustomProperty(const CustomProperty property) const {
    auto qdmiPropertyResult = detail::toDeviceProperty(property);
    if (!qdmiPropertyResult) {
      return qdmiPropertyResult.takeError();
    }
    const auto qdmiProperty = (*qdmiPropertyResult);
    return detail::queryCustomValue<T>(
        [this, qdmiProperty](const size_t size, void* value, size_t* sizeRet) {
          return session_->api->device_query_device_property(
              device_, qdmiProperty, size, value, sizeRet);
        },
        "custom device property CUSTOM" +
            llvm::Twine(static_cast<unsigned>(property)));
  }

  /// Queries a custom device property containing operation handles.
  ///
  /// @param property Custom property slot to query.
  /// @return Normal QDMI operation wrappers, or `std::nullopt` if the slot is
  /// unsupported. A supported empty list is returned as an engaged optional.
  /// Returns QDMI_ERROR_INVALIDARGUMENT If the returned byte count is not a
  /// multiple of `sizeof(QDMI_Operation)`.
  [[nodiscard]] llvm::Expected<std::optional<std::vector<Operation>>>
  queryCustomOperations(CustomProperty property) const;

  /// Submit one text program with the given format and job parameters.
  [[nodiscard]] llvm::Expected<Job>
  submitJob(const std::string& program, QDMI_Program_Format format,
            const JobParameters& parameters = {}) const;

  /// Submit one exact-byte program with the given format and job parameters.
  [[nodiscard]] llvm::Expected<Job>
  submitJob(std::span<const std::byte> program, QDMI_Program_Format format,
            const JobParameters& parameters = {}) const;

  /// Returns no job only when the device rejects this text program before
  /// submission.
  [[nodiscard]] llvm::Expected<std::optional<Job>>
  trySubmitJob(const std::string& program, QDMI_Program_Format format,
               const JobParameters& parameters = {}) const;

  /// Returns no job only when the device rejects this binary program before
  /// submission.
  [[nodiscard]] llvm::Expected<std::optional<Job>>
  trySubmitJob(std::span<const std::byte> program, QDMI_Program_Format format,
               const JobParameters& parameters = {}) const;

  /// Submits an ordered list of text programs with common job parameters.
  ///
  /// The required text terminator is included exactly once per payload.
  [[nodiscard]] llvm::Expected<Job>
  submitJob(std::span<const std::string> programs, QDMI_Program_Format format,
            const JobParameters& parameters = {}) const;

  /// Returns no job only when the device rejects this list before submission.
  [[nodiscard]] llvm::Expected<std::optional<Job>>
  trySubmitJob(std::span<const std::string> programs,
               QDMI_Program_Format format,
               const JobParameters& parameters = {}) const;

  /// Submits an ordered list of exact-byte programs with common job parameters.
  [[nodiscard]] llvm::Expected<Job>
  submitJob(std::span<const std::span<const std::byte>> programs,
            QDMI_Program_Format format,
            const JobParameters& parameters = {}) const;

  /// Returns no job only when the device rejects this list before submission.
  [[nodiscard]] llvm::Expected<std::optional<Job>>
  trySubmitJob(std::span<const std::span<const std::byte>> programs,
               QDMI_Program_Format format,
               const JobParameters& parameters = {}) const;

  /// Prepare an ordered list of text programs without submitting it.
  ///
  /// The required text terminator is included exactly once per payload.
  /// Returns an empty optional if the device declines the program list.
  /// Submit the prepared job with @ref Job::submit.
  [[nodiscard]] llvm::Expected<std::optional<Job>>
  tryPrepareJob(std::span<const std::string> programs,
                QDMI_Program_Format format,
                const JobParameters& parameters = {}) const;

  /// Prepare an ordered list of exact-byte programs without submitting it.
  ///
  /// Returns an empty optional if the device declines the program list.
  /// Submit the prepared job with @ref Job::submit.
  [[nodiscard]] llvm::Expected<std::optional<Job>>
  tryPrepareJob(std::span<const std::span<const std::byte>> programs,
                QDMI_Program_Format format,
                const JobParameters& parameters = {}) const;

  /// Checks whether the device accepts a job of `count` programs in `format`
  /// with the given job parameters.
  ///
  /// The check sends no program and submits nothing. It returns false when
  /// the device does not support this format and count with these parameters.
  /// A device can still decline the actual programs.
  /// @see QDMI_job_set_programs
  [[nodiscard]] llvm::Expected<bool>
  supportsJob(QDMI_Program_Format format, size_t count,
              const JobParameters& parameters = {}) const;

  /// Checks whether jobs in this session accept a simulator seed.
  ///
  /// Creates a temporary job to probe the parameter without submitting it.
  /// @return false if seeding is unsupported or jobs cannot be configured in
  /// this session.
  /// @see QDMI_job_set_parameter
  [[nodiscard]] llvm::Expected<bool> supportsSeed() const;

  /// Retrieves an existing job by its device-provided ID.
  ///
  /// Opening a job does not submit, clone, or modify the remote job.
  /// The returned handle can be used to query its state and retrieve results.
  /// @param jobId The nonempty opaque ID returned by @ref Job::getId.
  /// Returns an error for an empty or NUL-containing ID, or if retrieval fails.
  /// @see QDMI_session_retrieve_job_by_id
  [[nodiscard]] llvm::Expected<Job>
  retrieveJobById(std::string_view jobId) const;

  auto operator<=>(const Device&) const noexcept = default;

private:
  [[nodiscard]] const detail::DriverAPI& api() const { return *session_->api; }

  /// Constructs a Device object from a QDMI_Device handle.
  ///
  /// @param device The QDMI_Device handle to wrap.
  /// @param session The driver session that owns the handle.
  Device(QDMI_Device device, std::shared_ptr<detail::DriverSession> session)
      : device_(device), session_(std::move(session)) {}

  friend llvm::Expected<Device>
  builtin_driver::openDevice(std::string_view, std::string_view,
                             const std::optional<std::filesystem::path>&);

  /// Wrap operation handles while retaining their owning device session.
  [[nodiscard]] std::vector<Operation>
  wrapOperations(std::span<const QDMI_Operation> operations) const;

  /// Query a device property.
  template <maybe_optional_value_or_string_or_vector T>
  [[nodiscard]] llvm::Expected<T>
  queryProperty(const QDMI_Device_Property prop) const {
    return detail::queryProperty<T>(
        [&](const size_t size, void* value, size_t* sizeRet) {
          return api().device_query_device_property(device_, prop, size, value,
                                                    sizeRet);
        },
        llvm::Twine("Querying ") + qdmi::toString(prop),
        llvm::Twine("Querying ") + qdmi::toString(prop));
  }

  /// Create a job with custom parameters and, if the device accepts it before
  /// the program format is known, the shot count.
  [[nodiscard]] llvm::Expected<Job>
  createJob(const JobParameters& parameters) const;

  [[nodiscard]] llvm::Expected<std::optional<Job>>
  tryPrepareJobImpl(QDMI_Program_Format format, std::span<const size_t> sizes,
                    std::span<const void* const> programs,
                    const JobParameters& parameters) const;

  llvm::Error setCustomJobParam(QDMI_Job job, QDMI_Job_Parameter param,
                                const CustomJobParameter& value) const;

  /// The underlying device pointer.
  QDMI_Device device_{};
  std::shared_ptr<detail::DriverSession> session_;

  friend class Session;
};

/// Class representing a QDMI job.
///
/// Owns the job handle and retains its device session.
///
/// The class can only be constructed by Device instances.
///
/// @see QDMI_Job
class Job {
public:
  Job(Job&&) noexcept = default;
  Job& operator=(Job&&) noexcept = default;

  // NOLINTNEXTLINE(misc-explicit-constructor, *-explicit-conversions)
  operator QDMI_Job() const { return job_.get(); }

  /// Submit a prepared job.
  /// @see QDMI_job_submit
  [[nodiscard]] llvm::Error submit() const;

  /// @see QDMI_job_check
  [[nodiscard]] llvm::Expected<QDMI_Job_Status> check() const;

  /// @see QDMI_job_wait
  /// @param timeout The maximum time to wait in seconds. 0 (default) means
  /// wait indefinitely.
  /// @return true if the job completed successfully, false if it timed out
  [[nodiscard]] llvm::Expected<bool> wait(size_t timeout = 0) const;

  /// @see QDMI_job_cancel
  [[nodiscard]] llvm::Error cancel() const;

  /// Get the job ID
  [[nodiscard]] llvm::Expected<std::string> getId() const;

  /// Get the program format
  [[nodiscard]] llvm::Expected<QDMI_Program_Format> getProgramFormat() const;

  /// Gets a textual program without its terminating null byte.
  ///
  /// Returns QDMI_ERROR_INVALIDARGUMENT if the format is not textual and
  /// QDMI_ERROR_FATAL if the device omits the terminator.
  [[nodiscard]] llvm::Expected<std::string>
  getProgram(size_t programIndex = 0) const;

  /// Gets the submitted program bytes exactly as returned by the device.
  [[nodiscard]] llvm::Expected<std::vector<std::byte>>
  getProgramBytes(size_t programIndex = 0) const;

  /// Returns the size in bytes of a submitted program.
  [[nodiscard]] llvm::Expected<size_t>
  getProgramSize(size_t programIndex = 0) const;

  /// Reads a submitted program into `buffer` without an intermediate copy.
  ///
  /// `buffer` must hold exactly getProgramSize() bytes.
  [[nodiscard]] llvm::Error readProgram(std::span<std::byte> buffer,
                                        size_t programIndex = 0) const;

  /// Get the number of shots
  [[nodiscard]] llvm::Expected<size_t> getNumShots() const;

  /// Returns the explicit base seed of the job.
  [[nodiscard]] llvm::Expected<uint32_t> getSeed() const;

  /// Returns the number of programs in input order.
  [[nodiscard]] llvm::Expected<size_t> getNumPrograms() const;

  /// Returns one program outcome, or no value when unsupported.
  [[nodiscard]] llvm::Expected<std::optional<QDMI_Job_Status>>
  getProgramStatus(size_t programIndex = 0) const;

  /// Returns a result without interpreting its bytes.
  [[nodiscard]] llvm::Expected<std::vector<std::byte>>
  getResults(QDMI_Job_Result result, size_t programIndex = 0) const;

  /// Returns the size in bytes of a result.
  [[nodiscard]] llvm::Expected<size_t>
  getResultSize(QDMI_Job_Result result, size_t programIndex = 0) const;

  /// Reads a result into `buffer` without an intermediate copy.
  ///
  /// `buffer` must hold exactly getResultSize() bytes. Use
  /// `std::as_writable_bytes` to read into typed storage.
  [[nodiscard]] llvm::Error readResult(QDMI_Job_Result result,
                                       std::span<std::byte> buffer,
                                       size_t programIndex = 0) const;

  /// Gets the current number of jobs ahead of this job in its queue.
  ///
  /// @return The queue position, or `std::nullopt` if it is unavailable or not
  /// applicable in the job's current state.
  /// Returns an error If the provider status refresh or property
  /// query fails for another reason.
  /// @see QDMI_JOB_PROPERTY_QUEUEPOSITION
  [[nodiscard]] llvm::Expected<std::optional<size_t>> getQueuePosition() const;

  /// Queries an implementation-defined custom job property.
  ///
  /// @tparam T Expected value type. Use `std::vector<std::byte>` to retrieve
  /// the raw value without interpretation.
  /// @param property Custom property slot to query.
  /// @return The decoded value, or `std::nullopt` if the slot is unsupported.
  /// Returns QDMI_ERROR_INVALIDARGUMENT If the returned bytes do not match `T`.
  template <custom_property_value T>
  [[nodiscard]] llvm::Expected<std::optional<T>>
  queryCustomProperty(const CustomProperty property) const {
    auto qdmiPropertyResult = detail::toJobProperty(property);
    if (!qdmiPropertyResult) {
      return qdmiPropertyResult.takeError();
    }
    const auto qdmiProperty = (*qdmiPropertyResult);
    return detail::queryCustomValue<T>(
        [this, qdmiProperty](const size_t size, void* value, size_t* sizeRet) {
          return api().job_query_property(job_.get(), qdmiProperty, size, value,
                                          sizeRet);
        },
        "custom job property CUSTOM" +
            llvm::Twine(static_cast<unsigned>(property)));
  }

  /// Retrieves an implementation-defined custom job result.
  ///
  /// @tparam T Expected value type. Use `std::vector<std::byte>` to retrieve
  /// the raw value without interpretation.
  /// @param property Custom result slot to query.
  /// @param programIndex Zero-based index in the submitted program list.
  /// @return The decoded value, or `std::nullopt` if the slot is unsupported.
  /// Returns QDMI_ERROR_INVALIDARGUMENT If the returned bytes do not match `T`.
  template <custom_property_value T>
  [[nodiscard]] llvm::Expected<std::optional<T>>
  getCustomResult(const CustomProperty property,
                  const size_t programIndex = 0) const {
    auto qdmiResultValue = detail::toJobResult(property);
    if (!qdmiResultValue) {
      return qdmiResultValue.takeError();
    }
    const auto qdmiResult = *qdmiResultValue;
    return detail::queryCustomValue<T>(
        [this, qdmiResult, programIndex](const size_t size, void* value,
                                         size_t* sizeRet) {
          return api().job_get_results(job_.get(), programIndex, qdmiResult,
                                       size, value, sizeRet);
        },
        "custom job result CUSTOM" +
            llvm::Twine(static_cast<unsigned>(property)));
  }

  /// Returns the measurement shots as a vector of bitstrings.
  ///
  /// @see QDMI_JOB_RESULT_SHOTS
  [[nodiscard]] llvm::Expected<std::vector<std::string>>
  getShots(size_t programIndex = 0) const;

  /// Returns a map of measurement outcomes to their respective counts.
  ///
  /// @see QDMI_JOB_RESULT_HIST_KEYS
  /// @see QDMI_JOB_RESULT_HIST_VALUES
  [[nodiscard]] llvm::Expected<std::map<std::string, size_t>>
  getCounts(size_t programIndex = 0) const;

  /// Returns the dense state vector as a vector of complex numbers.
  ///
  /// @see QDMI_JOB_RESULT_STATEVECTOR_DENSE
  [[nodiscard]] llvm::Expected<std::vector<std::complex<double>>>
  getDenseStateVector(size_t programIndex = 0) const;

  /// Returns the dense probabilities as a vector of doubles.
  ///
  /// @see QDMI_JOB_RESULT_PROBABILITIES_DENSE
  [[nodiscard]] llvm::Expected<std::vector<double>>
  getDenseProbabilities(size_t programIndex = 0) const;

  /// Returns the sparse state vector as a map of bitstrings to complex
  /// amplitudes.
  ///
  /// @see QDMI_JOB_RESULT_STATEVECTOR_SPARSE_KEYS
  /// @see QDMI_JOB_RESULT_STATEVECTOR_SPARSE_VALUES
  [[nodiscard]] llvm::Expected<std::map<std::string, std::complex<double>>>
  getSparseStateVector(size_t programIndex = 0) const;

  /// Returns the sparse probabilities as a map of bitstrings to probabilities.
  ///
  /// @see QDMI_JOB_RESULT_PROBABILITIES_SPARSE_KEYS
  /// @see QDMI_JOB_RESULT_PROBABILITIES_SPARSE_VALUES
  [[nodiscard]] llvm::Expected<std::map<std::string, double>>
  getSparseProbabilities(size_t programIndex = 0) const;

  auto operator<=>(const Job&) const noexcept = default;

private:
  // The deleter retains the originating driver session until job_free runs.
  [[nodiscard]] const detail::DriverAPI& api() const {
    return *job_.get_deleter().session->api;
  }

  /// Constructs a Job object from a QDMI_Job handle.
  ///
  /// @param job The QDMI_Job handle to wrap.
  /// @param session The driver session that owns the handle.
  Job(QDMI_Job job, std::shared_ptr<detail::DriverSession> session)
      : job_(job, detail::JobDeleter{std::move(session)}) {}

  std::unique_ptr<QDMI_Job_impl_d, detail::JobDeleter> job_;

  friend class Device;
};

static_assert(!std::is_copy_constructible<Job>());
static_assert(!std::is_copy_assignable<Job>());
static_assert(std::is_move_constructible<Job>());
static_assert(std::is_move_assignable<Job>());

/// Class representing a site (qubit) on the device.
///
/// This class provides methods to query properties of the site.
///
/// The class can only be constructed by Device and Operation instances.
///
/// @see QDMI_Site
class Site {
public:
  // NOLINTNEXTLINE(misc-explicit-constructor, *-explicit-conversions)
  operator QDMI_Site() const { return site_; }

  /// @see QDMI_SITE_PROPERTY_INDEX
  [[nodiscard]] llvm::Expected<size_t> getIndex() const;

  /// @see QDMI_SITE_PROPERTY_T1
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>> getT1() const;

  /// @see QDMI_SITE_PROPERTY_T2
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>> getT2() const;

  /// @see QDMI_SITE_PROPERTY_NAME
  [[nodiscard]] llvm::Expected<std::optional<std::string>> getName() const;

  /// @see QDMI_SITE_PROPERTY_XCOORDINATE
  [[nodiscard]] llvm::Expected<std::optional<int64_t>> getXCoordinate() const;

  /// @see QDMI_SITE_PROPERTY_YCOORDINATE
  [[nodiscard]] llvm::Expected<std::optional<int64_t>> getYCoordinate() const;

  /// @see QDMI_SITE_PROPERTY_ZCOORDINATE
  [[nodiscard]] llvm::Expected<std::optional<int64_t>> getZCoordinate() const;

  /// @see QDMI_SITE_PROPERTY_ISZONE
  [[nodiscard]] llvm::Expected<bool> isZone() const;

  /// @see QDMI_SITE_PROPERTY_XEXTENT
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>> getXExtent() const;

  /// @see QDMI_SITE_PROPERTY_YEXTENT
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>> getYExtent() const;

  /// @see QDMI_SITE_PROPERTY_ZEXTENT
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>> getZExtent() const;

  /// @see QDMI_SITE_PROPERTY_MODULEINDEX
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>> getModuleIndex() const;

  /// @see QDMI_SITE_PROPERTY_SUBMODULEINDEX
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>>
  getSubmoduleIndex() const;

  /// Queries an implementation-defined custom site property.
  ///
  /// @tparam T Expected value type. Use `std::vector<std::byte>` to retrieve
  /// the raw value without interpretation.
  /// @param property Custom property slot to query.
  /// @return The decoded value, or `std::nullopt` if the slot is unsupported.
  /// Returns QDMI_ERROR_INVALIDARGUMENT If the returned bytes do not match `T`.
  template <custom_property_value T>
  [[nodiscard]] llvm::Expected<std::optional<T>>
  queryCustomProperty(const CustomProperty property) const {
    auto qdmiPropertyResult = detail::toSiteProperty(property);
    if (!qdmiPropertyResult) {
      return qdmiPropertyResult.takeError();
    }
    const auto qdmiProperty = (*qdmiPropertyResult);
    return detail::queryCustomValue<T>(
        [this, qdmiProperty](const size_t size, void* value, size_t* sizeRet) {
          return session_->api->device_query_site_property(
              device_, site_, qdmiProperty, size, value, sizeRet);
        },
        "custom site property CUSTOM" +
            llvm::Twine(static_cast<unsigned>(property)));
  }

  auto operator<=>(const Site&) const noexcept = default;

private:
  [[nodiscard]] const detail::DriverAPI& api() const { return *session_->api; }

  /// Constructs a Site object from a QDMI_Site handle.
  ///
  /// @param device The QDMI device handle that owns the site.
  /// @param session The driver session that owns the handle.
  /// @param site The QDMI_Site handle to wrap.
  Site(QDMI_Device device, std::shared_ptr<detail::DriverSession> session,
       QDMI_Site site)
      : device_(device), session_(std::move(session)), site_(site) {}

  /// Query a site property.
  template <maybe_optional_value_or_string T>
  [[nodiscard]] llvm::Expected<T>
  queryProperty(const QDMI_Site_Property prop) const {
    const auto query = [&](const size_t size, void* value, size_t* sizeRet) {
      return api().device_query_site_property(device_, site_, prop, size, value,
                                              sizeRet);
    };
    if constexpr (string_or_optional_string<T>) {
      return detail::queryProperty<T>(
          query, llvm::Twine("Querying ") + qdmi::toString(prop),
          llvm::Twine("Querying size") + qdmi::toString(prop));
    } else {
      return detail::queryProperty<T>(
          query, llvm::Twine("Querying ") + qdmi::toString(prop),
          llvm::Twine("Querying ") + qdmi::toString(prop));
    }
  }

  /// The QDMI device handle that owns the site.
  QDMI_Device device_{};
  std::shared_ptr<detail::DriverSession> session_;

  /// The underlying QDMI_Site object.
  QDMI_Site site_;

  friend class Device;
  friend class Operation;
};

/// Class representing an operation (gate) supported by the device.
///
/// This class provides methods to query properties of the
/// operation.
///
/// The class can only be constructed by Device instances.
///
/// @see QDMI_Operation
class Operation {
  /// Keep the native handles for a placement across a property's size and value
  /// queries.
  [[nodiscard]] auto propertyQuery(QDMI_Operation_Property prop,
                                   std::span<const Site> sites,
                                   std::span<const double> params) const {
    return [this, prop,
            handles =
                llvm::SmallVector<QDMI_Site, 2>(sites.begin(), sites.end()),
            params](size_t size, void* value, size_t* sizeRet) {
      return api().device_query_operation_property(
          device_, operation_, handles.size(),
          handles.empty() ? nullptr : handles.data(), params.size(),
          params.empty() ? nullptr : params.data(), prop, size, value, sizeRet);
    };
  }

public:
  // NOLINTNEXTLINE(misc-explicit-constructor, *-explicit-conversions)
  operator QDMI_Operation() const { return operation_; }

  /// @see QDMI_OPERATION_PROPERTY_NAME
  [[nodiscard]] llvm::Expected<std::string>
  getName(const std::vector<Site>& sites = {},
          const std::vector<double>& params = {}) const;

  /// @see QDMI_OPERATION_PROPERTY_QUBITSNUM
  [[nodiscard]] llvm::Expected<std::optional<size_t>>
  getQubitsNum(const std::vector<Site>& sites = {},
               const std::vector<double>& params = {}) const;

  /// @see QDMI_OPERATION_PROPERTY_PARAMETERSNUM
  [[nodiscard]] llvm::Expected<size_t>
  getParametersNum(const std::vector<Site>& sites = {},
                   const std::vector<double>& params = {}) const;

  /// Each alternative gives one inclusive (lower, upper) range per parameter,
  /// in parameter order.
  using ParameterDomain = std::vector<std::vector<std::pair<double, double>>>;

  /// Return the operation's parameter domain. An empty result means its numeric
  /// parameters are unrestricted.
  /// @see QDMI_OPERATION_PROPERTY_PARAMETERDOMAIN
  [[nodiscard]] llvm::Expected<ParameterDomain> getParameterDomain() const;

  /// @see QDMI_OPERATION_PROPERTY_DURATION
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>>
  getDuration(const std::vector<Site>& sites = {},
              const std::vector<double>& params = {}) const;

  /// @see QDMI_OPERATION_PROPERTY_FIDELITY
  [[nodiscard]] llvm::Expected<std::optional<double>>
  getFidelity(const std::vector<Site>& sites = {},
              const std::vector<double>& params = {}) const;

  /// @see QDMI_OPERATION_PROPERTY_INTERACTIONRADIUS
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>>
  getInteractionRadius(const std::vector<Site>& sites = {},
                       const std::vector<double>& params = {}) const;

  /// @see QDMI_OPERATION_PROPERTY_BLOCKINGRADIUS
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>>
  getBlockingRadius(const std::vector<Site>& sites = {},
                    const std::vector<double>& params = {}) const;

  /// @see QDMI_OPERATION_PROPERTY_IDLINGFIDELITY
  [[nodiscard]] llvm::Expected<std::optional<double>>
  getIdlingFidelity(const std::vector<Site>& sites = {},
                    const std::vector<double>& params = {}) const;

  /// @see QDMI_OPERATION_PROPERTY_ISAPPLICABLEEVERYWHERE
  [[nodiscard]] llvm::Expected<std::optional<bool>>
  isApplicableEverywhere() const;

  /// @see QDMI_OPERATION_PROPERTY_SUPPORTSARBITRARYCONTROLS
  [[nodiscard]] llvm::Expected<std::optional<bool>>
  supportsArbitraryControls() const;

  /// @see QDMI_OPERATION_PROPERTY_ISZONED
  [[nodiscard]] llvm::Expected<bool> isZoned() const;

  /// @see QDMI_OPERATION_PROPERTY_SITES
  [[nodiscard]] llvm::Expected<std::optional<std::vector<Site>>>
  getSites() const;

  /// Returns the list of site pairs the local 2-qubit operation can
  /// be performed on.
  ///
  /// For local 2-qubit operations, this function interprets the
  /// returned list of sites by QDMI as site pairs according to the QDMI
  /// specification. Hence, this function facilitates easier iteration over
  /// supported site pairs.
  /// @return Optional vector of site pairs if this is a local 2-qubit
  /// operation, std::nullopt otherwise.
  /// @see QDMI_OPERATION_PROPERTY_SITES
  [[nodiscard]] llvm::Expected<
      std::optional<std::vector<std::pair<Site, Site>>>>
  getSitePairs() const;

  /// @see QDMI_OPERATION_PROPERTY_MEANSHUTTLINGSPEED
  [[nodiscard]] llvm::Expected<std::optional<uint64_t>>
  getMeanShuttlingSpeed(const std::vector<Site>& sites = {},
                        const std::vector<double>& params = {}) const;

  /// Queries an implementation-defined custom operation property.
  ///
  /// @tparam T Expected value type. Use `std::vector<std::byte>` to retrieve
  /// the raw value without interpretation.
  /// @param property Custom property slot to query.
  /// @param sites Sites for context-dependent operation properties.
  /// @param params Parameters for context-dependent operation properties.
  /// @return The decoded value, or `std::nullopt` if the slot is unsupported.
  /// Returns QDMI_ERROR_INVALIDARGUMENT If the returned bytes do not match `T`.
  template <custom_property_value T>
  [[nodiscard]] llvm::Expected<std::optional<T>>
  queryCustomProperty(const CustomProperty property,
                      const std::vector<Site>& sites = {},
                      const std::vector<double>& params = {}) const {
    auto qdmiPropertyResult = detail::toOperationProperty(property);
    if (!qdmiPropertyResult) {
      return qdmiPropertyResult.takeError();
    }
    return detail::queryCustomValue<T>(
        propertyQuery(*qdmiPropertyResult, sites, params),
        "custom operation property CUSTOM" +
            llvm::Twine(static_cast<unsigned>(property)));
  }

  auto operator<=>(const Operation&) const noexcept = default;

private:
  [[nodiscard]] const detail::DriverAPI& api() const { return *session_->api; }

  /// Constructs an Operation object from a QDMI_Operation handle.
  ///
  /// @param device The QDMI device handle that owns the operation.
  /// @param session The driver session that owns the handle.
  /// @param operation The QDMI_Operation handle to wrap.
  Operation(QDMI_Device device, std::shared_ptr<detail::DriverSession> session,
            QDMI_Operation operation)
      : device_(device), session_(std::move(session)), operation_(operation) {}

  /// Query an operation property.
  template <maybe_optional_value_or_string_or_vector T>
  [[nodiscard]] llvm::Expected<T>
  queryProperty(const QDMI_Operation_Property prop,
                const std::vector<Site>& sites,
                const std::vector<double>& params) const {
    return detail::queryProperty<T>(
        propertyQuery(prop, sites, params),
        llvm::Twine("Querying ") + qdmi::toString(prop),
        llvm::Twine("Querying ") + qdmi::toString(prop));
  }

  /// The QDMI device handle that owns the operation.
  QDMI_Device device_{};
  std::shared_ptr<detail::DriverSession> session_;

  /// The underlying QDMI_Operation object.
  QDMI_Operation operation_;

  friend class Device;
};
} // namespace qdmi
