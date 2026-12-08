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

#include "Array.hpp"
#include "Parameters.hpp"
#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/operators.h"
#include "nanobind/stl/complex.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/filesystem.h"  // NOLINT(misc-include-cleaner)
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/pair.h"        // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/variant.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"      // NOLINT(misc-include-cleaner)
#include "qdmi/client.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mqt {
using bindings::bindResult;
using bindings::CustomJobParameter;
using bindings::customParameter;
using bindings::CustomSessionParameter;
using bindings::invoke;
using bindings::JobParameterMap;
using bindings::PythonCustomJobParameter;
using bindings::SessionParameterMap;
using bindings::toJobParameters;

namespace nb = nanobind;
using namespace nb::literals;

namespace {
template <typename Slot>
void bindCustomSlots(nb::module_& module, const char* name, const char* doc) {
  nb::enum_<Slot>(module, name, doc)
      .value("CUSTOM1", Slot::Custom1)
      .value("CUSTOM2", Slot::Custom2)
      .value("CUSTOM3", Slot::Custom3)
      .value("CUSTOM4", Slot::Custom4)
      .value("CUSTOM5", Slot::Custom5);
}

using PythonProgram =
    std::variant<std::string, nb::bytes, std::vector<std::string>,
                 std::vector<nb::bytes>>;

template <typename Submit>
auto withProgramPayload(const PythonProgram& program, Submit submit) {
  return std::visit(
      [&](const auto& value) {
        using Value = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Value, nb::bytes>) {
          return submit(std::span(static_cast<const std::byte*>(value.data()),
                                  value.size()));
        } else if constexpr (std::is_same_v<Value, std::vector<nb::bytes>>) {
          std::vector<std::span<const std::byte>> payloads;
          payloads.reserve(value.size());
          for (const auto& bytes : value) {
            payloads.emplace_back(static_cast<const std::byte*>(bytes.data()),
                                  bytes.size());
          }
          return submit(payloads);
        } else {
          return submit(value);
        }
      },
      program);
}

qdmi::SessionConfig makeDriverSessionConfig(
    std::optional<std::filesystem::path> driverPath,
    std::optional<std::string> token,
    std::optional<std::filesystem::path> authFile,
    std::optional<std::string> authUrl, std::optional<std::string> username,
    std::optional<std::string> password, std::optional<std::string> projectId,
    std::optional<std::string> custom1, std::optional<std::string> custom2,
    std::optional<std::string> custom3, std::optional<std::string> custom4,
    std::optional<std::string> custom5,
    const std::optional<SessionParameterMap>& customParameters) {
  return {
      .driverPath = std::move(driverPath),
      .token = std::move(token),
      .authFile = std::move(authFile),
      .authUrl = std::move(authUrl),
      .username = std::move(username),
      .password = std::move(password),
      .projectId = std::move(projectId),
      .custom1 = customParameter(customParameters,
                                 CustomSessionParameter::Custom1, custom1),
      .custom2 = customParameter(customParameters,
                                 CustomSessionParameter::Custom2, custom2),
      .custom3 = customParameter(customParameters,
                                 CustomSessionParameter::Custom3, custom3),
      .custom4 = customParameter(customParameters,
                                 CustomSessionParameter::Custom4, custom4),
      .custom5 = customParameter(customParameters,
                                 CustomSessionParameter::Custom5, custom5),
  };
}

[[nodiscard]] auto makeDeviceSessionJson(
    const std::optional<std::string>& baseUrl,
    const std::optional<std::string>& token,
    const std::optional<std::filesystem::path>& authFile,
    const std::optional<std::string>& authUrl,
    const std::optional<std::string>& username,
    const std::optional<std::string>& password,
    const std::optional<std::string>& projectId,
    const std::optional<std::string>& deviceConfig,
    const std::optional<std::filesystem::path>& deviceConfigFile,
    std::optional<uint64_t> requestTimeoutMs,
    const std::optional<std::string>& custom1,
    const std::optional<std::string>& custom2,
    const std::optional<std::string>& custom3,
    const std::optional<std::string>& custom4,
    const std::optional<std::string>& custom5,
    const std::optional<SessionParameterMap>& customParameters) -> std::string {
  if (deviceConfig && deviceConfigFile) {
    throw nb::value_error(
        "device_config and device_config_file are mutually exclusive");
  }
  llvm::json::Object session;
  const auto setString = [&session](const char* key,
                                    const std::optional<std::string>& value) {
    if (value) {
      if (!llvm::json::isUTF8(*value)) {
        throw nb::value_error("session strings must be valid UTF-8");
      }
      session[key] = *value;
    }
  };
  if (requestTimeoutMs) {
    session["request-timeout-ms"] = *requestTimeoutMs;
  }
  setString("base-url", baseUrl);
  setString("token", token);
  if (authFile) {
    auto path = qdmi::detail::pathToString(*authFile);
    if (!path) {
      throw nb::value_error(llvm::toString(path.takeError()).c_str());
    }
    setString("auth-file", *path);
  }
  setString("auth-url", authUrl);
  setString("username", username);
  setString("password", password);
  setString("project-id", projectId);
  setString("custom1",
            customParameter(customParameters, CustomSessionParameter::Custom1,
                            custom1));
  setString("custom2",
            customParameter(customParameters, CustomSessionParameter::Custom2,
                            custom2));
  setString("custom3",
            customParameter(customParameters, CustomSessionParameter::Custom3,
                            custom3));
  setString("custom4",
            customParameter(customParameters, CustomSessionParameter::Custom4,
                            custom4));
  setString("custom5",
            customParameter(customParameters, CustomSessionParameter::Custom5,
                            custom5));
  if (deviceConfig) {
    auto parsed = llvm::json::parse(*deviceConfig);
    if (!parsed) {
      throw nb::value_error(llvm::toString(parsed.takeError()).c_str());
    }
    session["device-config"] =
        llvm::json::Object{{"inline", std::move(*parsed)}};
  } else if (deviceConfigFile) {
    auto path = qdmi::detail::pathToString(*deviceConfigFile);
    if (!path) {
      throw nb::value_error(llvm::toString(path.takeError()).c_str());
    }
    if (!llvm::json::isUTF8(*path)) {
      throw nb::value_error("device_config_file must be valid UTF-8");
    }
    session["device-config"] = llvm::json::Object{{"file", *path}};
  }
  return session.empty()
             ? std::string{}
             : llvm::formatv("{0}", llvm::json::Value(std::move(session)))
                   .str();
}

template <typename Query>
[[nodiscard]] nb::object queryCustomValue(Query query,
                                          const nb::handle valueType) {
  const auto builtins = nb::builtins();
  if (valueType.is(builtins["str"])) {
    return nb::cast(query.template operator()<std::string>());
  }
  if (valueType.is(builtins["bool"])) {
    return nb::cast(query.template operator()<bool>());
  }
  if (valueType.is(builtins["int"])) {
    return nb::cast(query.template operator()<int>());
  }
  if (valueType.is(builtins["float"])) {
    return nb::cast(query.template operator()<double>());
  }
  if (valueType.is(builtins["bytes"])) {
    const auto value = query.template operator()<std::vector<std::byte>>();
    if (!value.has_value()) {
      return nb::none();
    }
    return nb::bytes(reinterpret_cast<const char*>(value->data()),
                     value->size());
  }
  throw nb::type_error(
      "value_type must be exactly str, bool, int, float, or bytes");
}

/// Read a job result or program into a new, uninitialized bytes object.
///
/// Both device calls run without the GIL.
template <class Size, class Read>
[[nodiscard]] nb::bytes readBytes(const Size& size, const Read& read) {
  const auto count = [&] {
    const nb::gil_scoped_release release;
    return bindings::unwrap(size());
  }();
  // A bytes object created from null is uninitialized.
  nb::bytes bytes(nullptr, count);
  // The object is not shared yet, so its buffer may still be written.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  auto* const data = static_cast<std::byte*>(const_cast<void*>(bytes.data()));
  {
    const nb::gil_scoped_release release;
    bindings::unwrap(read(std::span(data, count)));
  }
  return bytes;
}

} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage): module entry point.
void registerQDMI(nb::module_& qdmiModule) {
  qdmiModule.doc() = "QDMI sessions, devices, and jobs.";
  bindCustomSlots<CustomSessionParameter>(
      qdmiModule, "CustomSessionParameter",
      "Provider-defined session parameter slots.");
  bindCustomSlots<CustomJobParameter>(qdmiModule, "CustomJobParameter",
                                      "Provider-defined job parameter slots.");
  auto builtinDriver = qdmiModule.def_submodule(
      "builtin_driver", "Configure the MQT Core QDMI driver.");

  nb::class_<qdmi::Session>(qdmiModule, "Session",
                            "One initialized QDMI driver session.")
      .def(
          "__init__",
          [](qdmi::Session* self,
             std::optional<std::filesystem::path> driverPath,
             std::optional<std::string> token,
             std::optional<std::filesystem::path> authFile,
             std::optional<std::string> authUrl,
             std::optional<std::string> username,
             std::optional<std::string> password,
             std::optional<std::string> projectId,
             std::optional<std::string> custom1,
             std::optional<std::string> custom2,
             std::optional<std::string> custom3,
             std::optional<std::string> custom4,
             std::optional<std::string> custom5,
             const std::optional<SessionParameterMap>& customParameters) {
            const auto config = makeDriverSessionConfig(
                std::move(driverPath), std::move(token), std::move(authFile),
                std::move(authUrl), std::move(username), std::move(password),
                std::move(projectId), std::move(custom1), std::move(custom2),
                std::move(custom3), std::move(custom4), std::move(custom5),
                customParameters);
            const nb::gil_scoped_release release;
            new (self) qdmi::Session(
                invoke([&] { return qdmi::Session::create(config); }));
          },
          nb::kw_only(), "driver_path"_a = std::nullopt,
          "token"_a = std::nullopt, "auth_file"_a = std::nullopt,
          "auth_url"_a = std::nullopt, "username"_a = std::nullopt,
          "password"_a = std::nullopt, "project_id"_a = std::nullopt,
          "custom1"_a = std::nullopt, "custom2"_a = std::nullopt,
          "custom3"_a = std::nullopt, "custom4"_a = std::nullopt,
          "custom5"_a = std::nullopt,
          "custom_parameters"_a.noconvert() = nb::none())
      .def_prop_ro("devices", bindResult(&qdmi::Session::getDevices),
                   nb::call_guard<nb::gil_scoped_release>(),
                   "The devices visible to this authenticated session.")
      .def_prop_ro("device_ids", bindResult(&qdmi::Session::getDeviceIds),
                   nb::call_guard<nb::gil_scoped_release>(),
                   "The stable IDs of devices visible to this session.")
      .def("get_device", bindResult(&qdmi::Session::getDevice), "device_id"_a,
           nb::call_guard<nb::gil_scoped_release>(),
           "Find a device by stable ID within this session.");

  qdmiModule.def(
      "open_device",
      [](const std::string& deviceId,
         std::optional<std::filesystem::path> driverPath,
         std::optional<std::string> token,
         std::optional<std::filesystem::path> authFile,
         std::optional<std::string> authUrl,
         std::optional<std::string> username,
         std::optional<std::string> password,
         std::optional<std::string> projectId,
         std::optional<std::string> custom1, std::optional<std::string> custom2,
         std::optional<std::string> custom3, std::optional<std::string> custom4,
         std::optional<std::string> custom5,
         const std::optional<SessionParameterMap>& customParameters) {
        const auto config = makeDriverSessionConfig(
            std::move(driverPath), std::move(token), std::move(authFile),
            std::move(authUrl), std::move(username), std::move(password),
            std::move(projectId), std::move(custom1), std::move(custom2),
            std::move(custom3), std::move(custom4), std::move(custom5),
            customParameters);
        const nb::gil_scoped_release release;
        return invoke(
            [&] { return qdmi::Session::openDevice(deviceId, config); });
      },
      "device_id"_a, nb::kw_only(), "driver_path"_a = std::nullopt,
      "token"_a = std::nullopt, "auth_file"_a = std::nullopt,
      "auth_url"_a = std::nullopt, "username"_a = std::nullopt,
      "password"_a = std::nullopt, "project_id"_a = std::nullopt,
      "custom1"_a = std::nullopt, "custom2"_a = std::nullopt,
      "custom3"_a = std::nullopt, "custom4"_a = std::nullopt,
      "custom5"_a = std::nullopt,
      "custom_parameters"_a.noconvert() = nb::none(),
      "Open a client-visible device by stable ID in a fresh session.");

  qdmiModule.def(
      "open_ddsim_device", bindResult(&qdmi::openDDSIMDevice),
      "num_qubits"_a = std::nullopt, nb::call_guard<nb::gil_scoped_release>(),
      R"pb(Open an independent DDSIM session through the builtin QDMI driver.

Args:
    num_qubits: Maximum number of qubits, from 1 to 65,535. None uses the
        configured device width.

Returns:
    The opened DDSIM device.)pb");

  qdmiModule.def(
      "device_ids",
      [] {
        return invoke([]() -> llvm::Expected<std::vector<std::string>> {
          auto session = qdmi::Session::create();
          if (!session) {
            return session.takeError();
          }
          return session->getDeviceIds();
        });
      },
      nb::call_guard<nb::gil_scoped_release>(),
      "Return the stable IDs visible to a fresh QDMI driver session.");

  // Job class
  auto job = nb::class_<qdmi::Job>(
      qdmiModule, "Job",
      "A job represents a submitted quantum program execution.");

  job.def("check", bindResult(&qdmi::Job::check),
          nb::call_guard<nb::gil_scoped_release>(),
          "Returns the current status of the job.");

  job.def("wait", bindResult(&qdmi::Job::wait), "timeout"_a = 0,
          nb::call_guard<nb::gil_scoped_release>(),
          R"pb(Waits for the job to complete.

Args:
    timeout: The maximum time to wait in seconds. If 0, waits indefinitely.

Returns:
    True if the job completed within the timeout, False otherwise.)pb");

  job.def("cancel", bindResult(&qdmi::Job::cancel),
          nb::call_guard<nb::gil_scoped_release>(), "Cancels the job.");

  job.def("get_shots", bindResult(&qdmi::Job::getShots), "program_index"_a = 0,
          nb::call_guard<nb::gil_scoped_release>(),
          "Returns the raw shot results from the job.");

  job.def("get_counts", bindResult(&qdmi::Job::getCounts),
          "program_index"_a = 0, nb::call_guard<nb::gil_scoped_release>(),
          "Returns the measurement counts from the job.");

  job.def(
      "get_dense_statevector",
      [](const qdmi::Job& self, size_t programIndex) {
        return bindings::readResultArray<std::complex<double>>(
            self, QDMI_JOB_RESULT_STATEVECTOR_DENSE, programIndex);
      },
      "program_index"_a = 0,
      "Return a one-dimensional complex128 NumPy array owning the retrieved "
      "statevector.");

  job.def(
      "get_dense_probabilities",
      [](const qdmi::Job& self, size_t programIndex) {
        return bindings::readResultArray<double>(
            self, QDMI_JOB_RESULT_PROBABILITIES_DENSE, programIndex);
      },
      "program_index"_a = 0,
      "Return a one-dimensional float64 NumPy array owning the retrieved "
      "probabilities.");

  job.def("get_sparse_statevector",
          bindResult(&qdmi::Job::getSparseStateVector), "program_index"_a = 0,
          nb::call_guard<nb::gil_scoped_release>(),
          "Returns the sparse statevector from the job (typically only "
          "available from simulator devices).");

  job.def("get_sparse_probabilities",
          bindResult(&qdmi::Job::getSparseProbabilities), "program_index"_a = 0,
          nb::call_guard<nb::gil_scoped_release>(),
          "Returns the sparse probabilities from the job (typically only "
          "available from simulator devices).");

  job.def(
      "query_custom_property",
      [](const qdmi::Job& self, const qdmi::CustomProperty customProperty,
         const nb::handle valueType) {
        return queryCustomValue(
            [&self, customProperty]<qdmi::custom_property_value T> {
              const nb::gil_scoped_release release;
              return invoke(
                  [&] { return self.queryCustomProperty<T>(customProperty); });
            },
            valueType);
      },
      "custom_property"_a, "value_type"_a,
      nb::sig("def query_custom_property(self, custom_property: "
              "CustomProperty, "
              "value_type: type[str] | type[bool] | type[int] | type[float] | "
              "type[bytes]) -> str | bool | int | float | bytes | None"),
      R"pb(Query an implementation-defined custom job property.

The caller must provide the type documented by the device implementation.
Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
when the custom slot is unsupported.)pb");

  job.def(
      "get_custom_result",
      [](const qdmi::Job& self, const qdmi::CustomProperty customProperty,
         const nb::handle valueType, const size_t programIndex) {
        return queryCustomValue(
            [&self, customProperty,
             programIndex]<qdmi::custom_property_value T> {
              const nb::gil_scoped_release release;
              return invoke([&] {
                return self.getCustomResult<T>(customProperty, programIndex);
              });
            },
            valueType);
      },
      "custom_property"_a, "value_type"_a, "program_index"_a = 0,
      nb::sig("def get_custom_result(self, custom_property: CustomProperty, "
              "value_type: type[str] | type[bool] | type[int] | type[float] | "
              "type[bytes], program_index: int = 0) -> str | bool | int | "
              "float | bytes | None"),
      R"pb(Return an implementation-defined custom job result.

The caller must provide the type documented by the device implementation.
Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
when the custom slot is unsupported.)pb");

  job.def_prop_ro("id", bindResult(&qdmi::Job::getId),
                  nb::call_guard<nb::gil_scoped_release>(), "The job ID.");

  job.def_prop_ro("program_format", bindResult(&qdmi::Job::getProgramFormat),
                  nb::call_guard<nb::gil_scoped_release>(),
                  "The format of the submitted program.");

  job.def("get_program", bindResult(&qdmi::Job::getProgram),
          "program_index"_a = 0, nb::call_guard<nb::gil_scoped_release>(),
          "Return one submitted text program by input index.");

  job.def(
      "get_program",
      [](const qdmi::Job& self, const nb::handle valueType,
         const size_t programIndex) {
        if (!valueType.is(nb::builtins()["bytes"])) {
          throw nb::type_error("value_type must be bytes");
        }
        return readBytes([&] { return self.getProgramSize(programIndex); },
                         [&](const std::span<std::byte> buffer) {
                           return self.readProgram(buffer, programIndex);
                         });
      },
      "value_type"_a, "program_index"_a = 0,
      nb::sig("def get_program(self, value_type: type[bytes], "
              "program_index: int = 0) -> bytes"),
      "Return one submitted program's exact bytes by input index.");

  job.def_prop_ro("num_programs", bindResult(&qdmi::Job::getNumPrograms),
                  nb::call_guard<nb::gil_scoped_release>(),
                  "The number of programs in input order.");
  job.def("get_program_status", bindResult(&qdmi::Job::getProgramStatus),
          "program_index"_a = 0, nb::call_guard<nb::gil_scoped_release>(),
          "Return one program outcome, or None when unsupported.");
  job.def(
      "get_results",
      [](const qdmi::Job& self, const int result, const size_t programIndex) {
        const auto kind = static_cast<QDMI_Job_Result>(result);
        return readBytes([&] { return self.getResultSize(kind, programIndex); },
                         [&](const std::span<std::byte> buffer) {
                           return self.readResult(kind, buffer, programIndex);
                         });
      },
      "result"_a, "program_index"_a = 0,
      "Returns an indexed result as exact bytes.");

  job.def_prop_ro("seed", bindResult(&qdmi::Job::getSeed),
                  nb::call_guard<nb::gil_scoped_release>(),
                  "The explicit base seed of the job.");

  job.def_prop_ro("num_shots", bindResult(&qdmi::Job::getNumShots),
                  nb::call_guard<nb::gil_scoped_release>(),
                  "The number of shots.");

  job.def_prop_ro(
      "queue_position", bindResult(&qdmi::Job::getQueuePosition),
      nb::call_guard<nb::gil_scoped_release>(),
      "The number of jobs ahead in the queue, or None if unavailable or not "
      "applicable in the current state.");

  job.def(nb::self == nb::self,
          nb::sig("def __eq__(self, arg: object, /) -> bool"));
  job.def(nb::self != nb::self,
          nb::sig("def __ne__(self, arg: object, /) -> bool"));

  // JobStatus enum
  nb::enum_<QDMI_Job_Status>(job, "Status", "Enumeration of job status.")
      .value("CREATED", QDMI_JOB_STATUS_CREATED)
      .value("SUBMITTED", QDMI_JOB_STATUS_SUBMITTED)
      .value("QUEUED", QDMI_JOB_STATUS_QUEUED)
      .value("RUNNING", QDMI_JOB_STATUS_RUNNING)
      .value("DONE", QDMI_JOB_STATUS_DONE)
      .value("CANCELED", QDMI_JOB_STATUS_CANCELED)
      .value("FAILED", QDMI_JOB_STATUS_FAILED);

  // ProgramFormat enum
  nb::enum_<QDMI_Program_Format>(qdmiModule, "ProgramFormat",
                                 "Enumeration of program formats.")
      .value("QASM2", QDMI_PROGRAM_FORMAT_QASM2)
      .value("QASM3", QDMI_PROGRAM_FORMAT_QASM3)
      .value("QIR_BASE_STRING", QDMI_PROGRAM_FORMAT_QIRBASESTRING)
      .value("QIR_BASE_MODULE", QDMI_PROGRAM_FORMAT_QIRBASEMODULE)
      .value("QIR_ADAPTIVE_STRING", QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING)
      .value("QIR_ADAPTIVE_MODULE", QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE)
      .value("QPY", QDMI_PROGRAM_FORMAT_QPY)
      .value("IQM_JSON", QDMI_PROGRAM_FORMAT_IQMJSON)
      .value("CUSTOM1", QDMI_PROGRAM_FORMAT_CUSTOM1)
      .value("CUSTOM2", QDMI_PROGRAM_FORMAT_CUSTOM2)
      .value("CUSTOM3", QDMI_PROGRAM_FORMAT_CUSTOM3)
      .value("CUSTOM4", QDMI_PROGRAM_FORMAT_CUSTOM4)
      .value("CUSTOM5", QDMI_PROGRAM_FORMAT_CUSTOM5);

  qdmiModule.def("is_binary_program_format", &qdmi::isBinaryProgramFormat,
                 "program_format"_a,
                 R"pb(Returns whether a program format carries a binary payload.

``QIR_BASE_MODULE``, ``QIR_ADAPTIVE_MODULE``, and ``QPY`` hold bitcode or
another serialized object. Such a payload may contain a null byte and is not
text, so the device must receive it as exact bytes. Pass ``bytes`` to
:meth:`Device.submit_job` for these formats and ``str`` for the others.

Args:
    program_format: The program format to classify.

Returns:
    True if the format requires exact-byte submission.)pb");

  nb::enum_<qdmi::CustomProperty>(
      qdmiModule, "CustomProperty",
      "An implementation-defined custom property or result slot.")
      .value("CUSTOM1", qdmi::CustomProperty::Custom1)
      .value("CUSTOM2", qdmi::CustomProperty::Custom2)
      .value("CUSTOM3", qdmi::CustomProperty::Custom3)
      .value("CUSTOM4", qdmi::CustomProperty::Custom4)
      .value("CUSTOM5", qdmi::CustomProperty::Custom5);

  // Device class
  auto device = nb::class_<qdmi::Device>(
      qdmiModule, "Device",
      "A device represents a quantum device with its properties and "
      "capabilities.");

  nb::enum_<QDMI_Device_Status>(device, "Status",
                                "Enumeration of device status.")
      .value("OFFLINE", QDMI_DEVICE_STATUS_OFFLINE)
      .value("IDLE", QDMI_DEVICE_STATUS_IDLE)
      .value("BUSY", QDMI_DEVICE_STATUS_BUSY)
      .value("ERROR", QDMI_DEVICE_STATUS_ERROR)
      .value("MAINTENANCE", QDMI_DEVICE_STATUS_MAINTENANCE)
      .value("CALIBRATION", QDMI_DEVICE_STATUS_CALIBRATION);

  device.def("name", bindResult(&qdmi::Device::getName),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the name of the device.");

  device.def_prop_ro("id", bindResult(&qdmi::Device::getId),
                     "The stable client-visible device ID.");

  device.def("version", bindResult(&qdmi::Device::getVersion),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the version of the device.");

  device.def("status", bindResult(&qdmi::Device::getStatus),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the current status of the device.");

  device.def("library_version", bindResult(&qdmi::Device::getLibraryVersion),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the version of the library used to define the device.");

  device.def("qubits_num", bindResult(&qdmi::Device::getQubitsNum),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the number of qubits available on the device.");

  device.def("sites", bindResult(&qdmi::Device::getSites),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the list of all sites (zone and regular sites) available "
             "on the device.");

  device.def("regular_sites", bindResult(&qdmi::Device::getRegularSites),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the list of regular sites (without zone sites) available "
             "on the device.");

  device.def("zones", bindResult(&qdmi::Device::getZones),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the list of zone sites (without regular sites) available "
             "on the device.");

  device.def("operations", bindResult(&qdmi::Device::getOperations),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the list of operations supported by the device.");

  device.def("is_fully_connected", bindResult(&qdmi::Device::isFullyConnected),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns whether every ordered pair of distinct regular sites is "
             "coupled, or None if unavailable.");

  device.def("coupling_map", bindResult(&qdmi::Device::getCouplingMap),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the coupling map of the device as a list of site pairs.");

  device.def("queue_length", bindResult(&qdmi::Device::getQueueLength),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the current queue length, or None if unavailable.");

  device.def("length_unit", bindResult(&qdmi::Device::getLengthUnit),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the unit of length used by the device.");

  device.def("length_scale_factor",
             bindResult(&qdmi::Device::getLengthScaleFactor),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the scale factor for length used by the device.");

  device.def("duration_unit", bindResult(&qdmi::Device::getDurationUnit),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the unit of duration used by the device.");

  device.def("duration_scale_factor",
             bindResult(&qdmi::Device::getDurationScaleFactor),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the scale factor for duration used by the device.");

  device.def("min_atom_distance", bindResult(&qdmi::Device::getMinAtomDistance),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the minimum atom distance on the device.");

  device.def("supported_program_formats",
             bindResult(&qdmi::Device::getSupportedProgramFormats),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the list of program formats supported by the device.");

  device.def("supports_seed", bindResult(&qdmi::Device::supportsSeed),
             nb::call_guard<nb::gil_scoped_release>(),
             "Check whether jobs in this session accept a simulator seed.");

  device.def("child_devices", bindResult(&qdmi::Device::getChildDevices),
             nb::call_guard<nb::gil_scoped_release>(),
             "Returns the direct child devices managed by this device.");

  device.def(
      "query_custom_operations",
      bindResult(&qdmi::Device::queryCustomOperations),
      nb::call_guard<nb::gil_scoped_release>(), "custom_property"_a,
      R"pb(Query a custom device property that contains operation handles.

Returns normal :class:`Device.Operation` objects, or ``None`` when the custom
slot is unsupported. A supported empty list is returned as an empty list.)pb");

  device.def(
      "query_custom_property",
      [](const qdmi::Device& self, const qdmi::CustomProperty customProperty,
         const nb::handle valueType) {
        return queryCustomValue(
            [&self, customProperty]<qdmi::custom_property_value T> {
              const nb::gil_scoped_release release;
              return invoke(
                  [&] { return self.queryCustomProperty<T>(customProperty); });
            },
            valueType);
      },
      "custom_property"_a, "value_type"_a,
      nb::sig("def query_custom_property(self, custom_property: "
              "CustomProperty, "
              "value_type: type[str] | type[bool] | type[int] | type[float] | "
              "type[bytes]) -> str | bool | int | float | bytes | None"),
      R"pb(Query an implementation-defined custom device property.

The caller must provide the type documented by the device implementation.
Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
when the custom slot is unsupported.)pb");

  device.def(
      "submit_job",
      [](const qdmi::Device& self, const PythonProgram& program,
         QDMI_Program_Format format, std::optional<size_t> numShots,
         std::optional<uint32_t> seed,
         const std::optional<PythonCustomJobParameter>& custom1,
         const std::optional<PythonCustomJobParameter>& custom2,
         const std::optional<PythonCustomJobParameter>& custom3,
         const std::optional<PythonCustomJobParameter>& custom4,
         const std::optional<PythonCustomJobParameter>& custom5,
         const std::optional<JobParameterMap>& customParameters) {
        const auto parameters =
            toJobParameters(numShots, seed, custom1, custom2, custom3, custom4,
                            custom5, customParameters);
        return withProgramPayload(program, [&](const auto& payload) {
          const nb::gil_scoped_release release;
          return invoke(
              [&] { return self.submitJob(payload, format, parameters); });
        });
      },
      "program"_a, "program_format"_a, "num_shots"_a = nb::none(),
      nb::kw_only(), "seed"_a = nb::none(),
      "custom1"_a.noconvert() = nb::none(),
      "custom2"_a.noconvert() = nb::none(),
      "custom3"_a.noconvert() = nb::none(),
      "custom4"_a.noconvert() = nb::none(),
      "custom5"_a.noconvert() = nb::none(),
      "custom_parameters"_a.noconvert() = nb::none(),
      "Submit one program or an ordered list with common parameters.");

  device.def(
      "try_submit_job",
      [](const qdmi::Device& self, const PythonProgram& program,
         QDMI_Program_Format format, std::optional<size_t> numShots,
         std::optional<uint32_t> seed,
         const std::optional<PythonCustomJobParameter>& custom1,
         const std::optional<PythonCustomJobParameter>& custom2,
         const std::optional<PythonCustomJobParameter>& custom3,
         const std::optional<PythonCustomJobParameter>& custom4,
         const std::optional<PythonCustomJobParameter>& custom5,
         const std::optional<JobParameterMap>& customParameters) {
        const auto parameters =
            toJobParameters(numShots, seed, custom1, custom2, custom3, custom4,
                            custom5, customParameters);
        return withProgramPayload(program, [&](const auto& payload) {
          const nb::gil_scoped_release release;
          return invoke(
              [&] { return self.trySubmitJob(payload, format, parameters); });
        });
      },
      "program"_a, "program_format"_a, "num_shots"_a = nb::none(),
      nb::kw_only(), "seed"_a = nb::none(),
      "custom1"_a.noconvert() = nb::none(),
      "custom2"_a.noconvert() = nb::none(),
      "custom3"_a.noconvert() = nb::none(),
      "custom4"_a.noconvert() = nb::none(),
      "custom5"_a.noconvert() = nb::none(),
      "custom_parameters"_a.noconvert() = nb::none(),
      "Return no job only when the device rejects the program before "
      "submission.");

  device.def("retrieve_job_by_id", bindResult(&qdmi::Device::retrieveJobById),
             "job_id"_a, nb::rv_policy::reference_internal,
             nb::call_guard<nb::gil_scoped_release>(),
             "Retrieves an existing job by its device-provided ID.");

  device.def("__repr__", [](const qdmi::Device& dev) {
    const nb::gil_scoped_release release;
    return "<Device name=\"" + invoke([&] { return dev.getName(); }) + "\">";
  });

  device.def(nb::self == nb::self,
             nb::sig("def __eq__(self, arg: object, /) -> bool"));
  device.def(nb::self != nb::self,
             nb::sig("def __ne__(self, arg: object, /) -> bool"));

  // Site class
  auto site = nb::class_<qdmi::Site>(
      device, "Site",
      "A site represents a potential qubit location on a quantum device.");

  site.def("index", bindResult(&qdmi::Site::getIndex),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the index of the site.");

  site.def("t1", bindResult(&qdmi::Site::getT1),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the T1 coherence time of the site.");

  site.def("t2", bindResult(&qdmi::Site::getT2),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the T2 coherence time of the site.");

  site.def("name", bindResult(&qdmi::Site::getName),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the name of the site.");

  site.def("x_coordinate", bindResult(&qdmi::Site::getXCoordinate),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the x coordinate of the site.");

  site.def("y_coordinate", bindResult(&qdmi::Site::getYCoordinate),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the y coordinate of the site.");

  site.def("z_coordinate", bindResult(&qdmi::Site::getZCoordinate),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the z coordinate of the site.");

  site.def("is_zone", bindResult(&qdmi::Site::isZone),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns whether the site is a zone.");

  site.def("x_extent", bindResult(&qdmi::Site::getXExtent),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the x extent of the site.");

  site.def("y_extent", bindResult(&qdmi::Site::getYExtent),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the y extent of the site.");

  site.def("z_extent", bindResult(&qdmi::Site::getZExtent),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the z extent of the site.");

  site.def("module_index", bindResult(&qdmi::Site::getModuleIndex),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the index of the module the site belongs to.");

  site.def("submodule_index", bindResult(&qdmi::Site::getSubmoduleIndex),
           nb::call_guard<nb::gil_scoped_release>(),
           "Returns the index of the submodule the site belongs to.");

  site.def(
      "query_custom_property",
      [](const qdmi::Site& self, const qdmi::CustomProperty customProperty,
         const nb::handle valueType) {
        return queryCustomValue(
            [&self, customProperty]<qdmi::custom_property_value T> {
              const nb::gil_scoped_release release;
              return invoke(
                  [&] { return self.queryCustomProperty<T>(customProperty); });
            },
            valueType);
      },
      "custom_property"_a, "value_type"_a,
      nb::sig("def query_custom_property(self, custom_property: "
              "CustomProperty, "
              "value_type: type[str] | type[bool] | type[int] | type[float] | "
              "type[bytes]) -> str | bool | int | float | bytes | None"),
      R"pb(Query an implementation-defined custom site property.

The caller must provide the type documented by the device implementation.
Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
when the custom slot is unsupported.)pb");

  site.def("__repr__", [](const qdmi::Site& s) {
    const nb::gil_scoped_release release;
    return "<Site index=" +
           std::to_string(invoke([&] { return s.getIndex(); })) + ">";
  });

  site.def(nb::self == nb::self,
           nb::sig("def __eq__(self, arg: object, /) -> bool"));
  site.def(nb::self != nb::self,
           nb::sig("def __ne__(self, arg: object, /) -> bool"));
  // Operation class
  auto operation = nb::class_<qdmi::Operation>(
      device, "Operation", nb::pooled(),
      "An operation represents a quantum operation that can be performed on a "
      "quantum device.");

  operation.def("name", bindResult(&qdmi::Operation::getName),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the name of the operation.");

  operation.def("qubits_num", bindResult(&qdmi::Operation::getQubitsNum),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the number of qubits the operation acts on.");

  operation.def("parameters_num",
                bindResult(&qdmi::Operation::getParametersNum),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the number of parameters the operation has.");

  operation.def("parameter_domain",
                bindResult(&qdmi::Operation::getParameterDomain),
                nb::call_guard<nb::gil_scoped_release>(),
                "Return the operation's parameter domain. An empty list means "
                "its numeric parameters are unrestricted.");

  operation.def("duration", bindResult(&qdmi::Operation::getDuration),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the duration of the operation.");

  operation.def("fidelity", bindResult(&qdmi::Operation::getFidelity),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the fidelity of the operation.");

  operation.def("interaction_radius",
                bindResult(&qdmi::Operation::getInteractionRadius),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the interaction radius of the operation.");

  operation.def("blocking_radius",
                bindResult(&qdmi::Operation::getBlockingRadius),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the blocking radius of the operation.");

  operation.def("idling_fidelity",
                bindResult(&qdmi::Operation::getIdlingFidelity),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the idling fidelity of the operation.");

  operation.def("is_applicable_everywhere",
                bindResult(&qdmi::Operation::isApplicableEverywhere),
                nb::call_guard<nb::gil_scoped_release>(),
                "Returns whether the operation supports every ordered "
                "placement at each supported arity, or None if unavailable.");

  operation.def("supports_arbitrary_controls",
                bindResult(&qdmi::Operation::supportsArbitraryControls),
                nb::call_guard<nb::gil_scoped_release>(),
                "Returns whether the gate accepts any number of additional "
                "positive controls, or None if unavailable.");

  operation.def("is_zoned", bindResult(&qdmi::Operation::isZoned),
                nb::call_guard<nb::gil_scoped_release>(),
                "Returns whether the operation is zoned.");

  operation.def("sites", bindResult(&qdmi::Operation::getSites),
                nb::call_guard<nb::gil_scoped_release>(),
                "Returns the list of sites the operation can be performed on.");

  operation.def("site_pairs", bindResult(&qdmi::Operation::getSitePairs),
                nb::call_guard<nb::gil_scoped_release>(),
                "Returns the list of site pairs the local 2-qubit operation "
                "can be performed on.");

  operation.def("mean_shuttling_speed",
                bindResult(&qdmi::Operation::getMeanShuttlingSpeed),
                nb::call_guard<nb::gil_scoped_release>(),
                "sites"_a.sig("...") = std::vector<qdmi::Site>{},
                "params"_a.sig("...") = std::vector<double>{},
                "Returns the mean shuttling speed of the operation.");

  operation.def(
      "query_custom_property",
      [](const qdmi::Operation& self, const qdmi::CustomProperty customProperty,
         const nb::handle valueType, const std::vector<qdmi::Site>& sites,
         const std::vector<double>& params) {
        return queryCustomValue(
            [&self, customProperty, &sites,
             &params]<qdmi::custom_property_value T> {
              const nb::gil_scoped_release release;
              return invoke([&] {
                return self.queryCustomProperty<T>(customProperty, sites,
                                                   params);
              });
            },
            valueType);
      },
      "custom_property"_a, "value_type"_a,
      "sites"_a.sig("...") = std::vector<qdmi::Site>{},
      "params"_a.sig("...") = std::vector<double>{},
      nb::sig("def query_custom_property(self, custom_property: "
              "CustomProperty, "
              "value_type: type[str] | type[bool] | type[int] | type[float] | "
              "type[bytes], sites: Sequence[mqt.core.qdmi.Device.Site] = "
              "..., params: Sequence[float] = ...) -> str | bool | int | "
              "float | bytes | None"),
      R"pb(Query an implementation-defined custom operation property.

The caller must provide the type documented by the device implementation.
Use ``bytes`` to retrieve the value without interpretation. Returns ``None``
when the custom slot is unsupported.)pb");

  operation.def("__repr__", [](const qdmi::Operation& op) {
    const nb::gil_scoped_release release;
    return "<Operation name=\"" + invoke([&] { return op.getName(); }) + "\">";
  });

  operation.def(nb::self == nb::self,
                nb::sig("def __eq__(self, arg: object, /) -> bool"));
  operation.def(nb::self != nb::self,
                nb::sig("def __ne__(self, arg: object, /) -> bool"));

  builtinDriver.def("add_manifest",
                    bindResult(&qdmi::builtin_driver::addManifest),
                    "manifest_path"_a,
                    "Register an installed device manifest before listing or "
                    "opening devices.");

  builtinDriver.def(
      "registered_device_ids",
      bindResult(&qdmi::builtin_driver::registeredDeviceIds),
      nb::call_guard<nb::gil_scoped_release>(),
      R"pb(List enabled stable IDs without loading devices or contacting providers.

The first call fixes the MQT Core QDMI driver configuration.)pb");

  builtinDriver.def(
      "open_device",
      [](const std::string& deviceId,
         const std::optional<std::filesystem::path>& driverPath,
         const std::optional<std::string>& baseUrl,
         const std::optional<std::string>& token,
         const std::optional<std::filesystem::path>& authFile,
         const std::optional<std::string>& authUrl,
         const std::optional<std::string>& username,
         const std::optional<std::string>& password,
         const std::optional<std::string>& projectId,
         const std::optional<std::string>& deviceConfig,
         const std::optional<std::filesystem::path>& deviceConfigFile,
         std::optional<uint64_t> requestTimeoutMs,
         const std::optional<std::string>& custom1,
         const std::optional<std::string>& custom2,
         const std::optional<std::string>& custom3,
         const std::optional<std::string>& custom4,
         const std::optional<std::string>& custom5,
         const std::optional<SessionParameterMap>& customParameters) {
        const auto config = makeDeviceSessionJson(
            baseUrl, token, authFile, authUrl, username, password, projectId,
            deviceConfig, deviceConfigFile, requestTimeoutMs, custom1, custom2,
            custom3, custom4, custom5, customParameters);
        const nb::gil_scoped_release release;
        return invoke([&] {
          return qdmi::builtin_driver::openDevice(deviceId, config, driverPath);
        });
      },
      "device_id"_a, nb::kw_only(), "driver_path"_a = std::nullopt,
      "base_url"_a = std::nullopt, "token"_a = std::nullopt,
      "auth_file"_a = std::nullopt, "auth_url"_a = std::nullopt,
      "username"_a = std::nullopt, "password"_a = std::nullopt,
      "project_id"_a = std::nullopt, "device_config"_a = std::nullopt,
      "device_config_file"_a = std::nullopt,
      "request_timeout_ms"_a.noconvert() = nb::none(),
      "custom1"_a = std::nullopt, "custom2"_a = std::nullopt,
      "custom3"_a = std::nullopt, "custom4"_a = std::nullopt,
      "custom5"_a = std::nullopt,
      "custom_parameters"_a.noconvert() = nb::none(),
      "Open an independent device session with the MQT Core QDMI driver.");
}

} // namespace mqt
