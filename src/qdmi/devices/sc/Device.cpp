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
/// The MQT QDMI device implementation for superconducting devices.

#include "qdmi/devices/sc/Device.hpp"

#include "mqt_sc_qdmi/constants.h"
#include "mqt_sc_qdmi/device.h"
#include "mqt_sc_qdmi/types.h"
#include "qdmi/common/Common.hpp"
#include "qdmi/common/DeviceConfiguration.hpp"
#include "qdmi/common/Diagnostics.hpp"
#include "qdmi/devices/sc/Configuration.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
[[nodiscard]] bool
siteTupleLess(const std::span<const MQT_SC_QDMI_Site> first,
              const std::span<const MQT_SC_QDMI_Site> second) {
  return std::ranges::lexicographical_compare(first, second, {},
                                              &MQT_SC_QDMI_Site_impl_d::id,
                                              &MQT_SC_QDMI_Site_impl_d::id);
}

[[nodiscard]] MQT_SC_QDMI_Operation_impl_d::SiteTuple
materializeTuple(const std::vector<uint64_t>& indices,
                 const std::vector<MQT_SC_QDMI_Site>& sites) {
  MQT_SC_QDMI_Operation_impl_d::SiteTuple tuple;
  tuple.reserve(indices.size());
  for (const auto index : indices) {
    assert(index < sites.size());
    tuple.emplace_back(sites[index]);
  }
  return tuple;
}
} // namespace

int MQT_SC_QDMI_Device_Session_impl_d::init() {
  if (status != Status::ALLOCATED) {
    return QDMI_ERROR_BADSTATE;
  }
  auto loaded = qdmi::detail::loadDeviceConfiguration(
      inlineConfiguration, fileConfiguration, "MQT_CORE_QDMI_SC_CONFIG_JSON",
      "MQT_CORE_QDMI_SC_CONFIG_FILE", "mqt-core-qdmi-sc-device.json",
      reinterpret_cast<const void*>(&MQT_SC_QDMI_device_initialize));
  if (!loaded) {
    return qdmi::toStatus(loaded.takeError());
  }
  auto parsed = sc::readJSON(loaded->json, loaded->source);
  if (!parsed) {
    qdmi::diagnostics::error("Invalid SC device configuration from {0}: {1}",
                             loaded->source,
                             llvm::toString(parsed.takeError()));
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const auto& configuration = *parsed;

  // Resize once before publishing pointers to the session-owned objects.
  siteStorage.resize(configuration.numQubits);
  sites.reserve(configuration.numQubits);
  for (uint64_t id = 0; id < configuration.numQubits; ++id) {
    auto* site = &siteStorage[id];
    site->owner = this;
    site->id = id;
    site->t1 = configuration.qubitProperties.defaults.t1;
    site->t2 = configuration.qubitProperties.defaults.t2;
    sites.emplace_back(site);
  }
  for (const auto& qubitOverride : configuration.qubitProperties.overrides) {
    auto* site = &siteStorage[qubitOverride.qubit];
    if (qubitOverride.name) {
      site->name = qubitOverride.name;
    }
    if (qubitOverride.t1) {
      site->t1 = qubitOverride.t1;
    }
    if (qubitOverride.t2) {
      site->t2 = qubitOverride.t2;
    }
  }

  couplingMap.reserve(configuration.couplings.size());
  for (const auto& [first, second] : configuration.couplings) {
    couplingMap.emplace_back(sites[first], sites[second]);
  }

  operationStorage.resize(configuration.operations.size());
  operations.reserve(configuration.operations.size());
  for (size_t i = 0; i < configuration.operations.size(); ++i) {
    const auto& operationConfiguration = configuration.operations[i];
    auto* operation = &operationStorage[i];
    operation->owner = this;
    operation->name = operationConfiguration.name;
    operation->numParameters = operationConfiguration.numParameters;
    operation->numQubits = operationConfiguration.numQubits;
    operation->defaults = {
        .duration = operationConfiguration.duration,
        .fidelity = operationConfiguration.fidelity,
    };
    if (operationConfiguration.sites) {
      for (const auto& tuple : *operationConfiguration.sites) {
        operation->supportedSites.emplace_back(materializeTuple(tuple, sites));
      }
    } else if (operation->numQubits == 1) {
      for (auto* const site : sites) {
        operation->supportedSites.push_back({site});
      }
    } else if (operation->numQubits == 2) {
      for (const auto& [first, second] : couplingMap) {
        operation->supportedSites.push_back({first, second});
      }
    }
    for (const auto& tuple : operation->supportedSites) {
      operation->flattenedSites.insert(operation->flattenedSites.end(),
                                       tuple.begin(), tuple.end());
    }
    // Keep the public flattened site list in its configured order.
    std::ranges::sort(operation->supportedSites, siteTupleLess);
    for (const auto& siteOverride : operationConfiguration.siteOverrides) {
      auto tuple = materializeTuple(siteOverride.sites, sites);
      operation->overrides.emplace_back(
          std::move(tuple), MQT_SC_QDMI_Operation_impl_d::Calibration{
                                .duration = siteOverride.duration,
                                .fidelity = siteOverride.fidelity,
                            });
    }
    std::ranges::sort(
        operation->overrides, siteTupleLess,
        &std::pair<MQT_SC_QDMI_Operation_impl_d::SiteTuple,
                   MQT_SC_QDMI_Operation_impl_d::Calibration>::first);
    operations.emplace_back(operation);
  }

  name = configuration.name;
  durationUnit = configuration.durationUnit.unit;
  durationScaleFactor = configuration.durationUnit.scaleFactor;
  qubitsNum = static_cast<size_t>(configuration.numQubits);
  status = Status::INITIALIZED;
  return QDMI_SUCCESS;
}

int MQT_SC_QDMI_Device_Session_impl_d::setParameter(
    const QDMI_Device_Session_Parameter parameter, const size_t size,
    const void* value) noexcept {
  if (parameter == QDMI_DEVICE_SESSION_PARAMETER_MAX ||
      QDMI_IS_INVALID_ENUM_VALUE(parameter, QDMI_DEVICE_SESSION_PARAMETER)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (status != Status::ALLOCATED) {
    return QDMI_ERROR_BADSTATE;
  }

  return qdmi::detail::setDeviceConfigurationParameter(
      parameter, size, value, inlineConfiguration, fileConfiguration);
}

int MQT_SC_QDMI_Device_Session_impl_d::createDeviceJob(
    MQT_SC_QDMI_Device_Job* job) noexcept {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }

  *job = nullptr;
  if (status != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }

  auto value = std::unique_ptr<MQT_SC_QDMI_Device_Job_impl_d>(
      new (std::nothrow) MQT_SC_QDMI_Device_Job_impl_d(this));
  if (!value) {
    return QDMI_ERROR_OUTOFMEM;
  }
  const std::scoped_lock lock(jobsMutex);
  *job = value.release();
  jobs.push_back(*job);
  return QDMI_SUCCESS;
}

void MQT_SC_QDMI_Device_Session_impl_d::freeDeviceJob(
    MQT_SC_QDMI_Device_Job job) {
  std::unique_ptr<MQT_SC_QDMI_Device_Job_impl_d> ownedJob;
  {
    const std::scoped_lock lock(jobsMutex);
    ownedJob.reset(jobs.remove(job));
  }
}

int MQT_SC_QDMI_Device_Session_impl_d::queryDeviceProperty(
    const QDMI_Device_Property property, const size_t size, void* value,
    size_t* sizeRet) const {
  if (status != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(property, QDMI_DEVICE_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (property) {
  case QDMI_DEVICE_PROPERTY_NAME:
    return qdmi::writeString(name, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_VERSION:
    return qdmi::writeString(MQT_CORE_VERSION, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_LIBRARYVERSION:
    return qdmi::writeString(QDMI_VERSION, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_STATUS:
    return qdmi::writeValue(QDMI_DEVICE_STATUS_IDLE, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_QUBITSNUM:
    return qdmi::writeValue(qubitsNum, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_DURATIONUNIT:
    return qdmi::writeString(durationUnit, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_DURATIONSCALEFACTOR:
    return qdmi::writeValue(durationScaleFactor, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_SITES:
    return qdmi::writeList(sites, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_ISFULLYCONNECTED:
    return qdmi::writeValue(
        qdmi::detail::coversAllPlacements(sites.size(), 2, couplingMap.size()),
        size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_COUPLINGMAP:
    return qdmi::writeList(couplingMap, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_OPERATIONS:
    return qdmi::writeList(operations, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS:
    return qdmi::writeList(std::span<const QDMI_Program_Format>{}, size, value,
                           sizeRet);
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}

int MQT_SC_QDMI_Device_Session_impl_d::querySiteProperty(
    MQT_SC_QDMI_Site site, const QDMI_Site_Property property, const size_t size,
    void* value, size_t* sizeRet) const {
  if (status != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (site == nullptr || site->owner != this) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return site->queryProperty(property, size, value, sizeRet);
}

int MQT_SC_QDMI_Device_Session_impl_d::queryOperationProperty(
    MQT_SC_QDMI_Operation operation, const size_t numSites,
    const MQT_SC_QDMI_Site* suppliedSites, const size_t numParams,
    const double* params, const QDMI_Operation_Property property,
    const size_t size, void* value, size_t* sizeRet) const {
  if (status != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (operation == nullptr || operation->owner != this) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (suppliedSites != nullptr) {
    for (const auto* const site : std::span{suppliedSites, numSites}) {
      if (site == nullptr || site->owner != this) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
    }
  }
  return operation->queryProperty(numSites, suppliedSites, numParams, params,
                                  property, size, value, sizeRet);
}

int MQT_SC_QDMI_Site_impl_d::queryProperty(const QDMI_Site_Property property,
                                           const size_t size, void* value,
                                           size_t* sizeRet) const {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(property, QDMI_SITE_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (property) {
  case QDMI_SITE_PROPERTY_INDEX:
    return qdmi::writeValue(id, size, value, sizeRet);
  case QDMI_SITE_PROPERTY_NAME:
    return name ? qdmi::writeString(*name, size, value, sizeRet)
                : QDMI_ERROR_NOTSUPPORTED;
  case QDMI_SITE_PROPERTY_T1:
    return t1 ? qdmi::writeValue(*t1, size, value, sizeRet)
              : QDMI_ERROR_NOTSUPPORTED;
  case QDMI_SITE_PROPERTY_T2:
    return t2 ? qdmi::writeValue(*t2, size, value, sizeRet)
              : QDMI_ERROR_NOTSUPPORTED;
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}

int MQT_SC_QDMI_Operation_impl_d::queryProperty(
    const size_t numSites, const MQT_SC_QDMI_Site* sites,
    const size_t numParams, const double* params,
    const QDMI_Operation_Property property, const size_t size, void* value,
    size_t* sizeRet) const {
  if ((sites == nullptr) != (numSites == 0) ||
      (params == nullptr) != (numParams == 0) ||
      (value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(property, QDMI_OPERATION_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const std::span tuple{sites, numSites};
  if (sites != nullptr) {
    if (numSites != numQubits) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    if (!std::ranges::binary_search(supportedSites, tuple, siteTupleLess)) {
      return QDMI_ERROR_NOTSUPPORTED;
    }
  }
  if (params != nullptr && numParams != numParameters) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (property) {
  case QDMI_OPERATION_PROPERTY_NAME:
    return qdmi::writeString(name, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_PARAMETERSNUM:
    return qdmi::writeValue(numParameters, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_QUBITSNUM:
    return qdmi::writeValue(numQubits, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_ISAPPLICABLEEVERYWHERE:
    return qdmi::writeValue(
        qdmi::detail::coversAllPlacements(owner->sites.size(), numQubits,
                                          supportedSites.size()),
        size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_SITES:
    return qdmi::writeList(flattenedSites, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_DURATION:
  case QDMI_OPERATION_PROPERTY_FIDELITY:
    break;
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
  const auto calibration = [&]() -> Calibration {
    if (!tuple.empty()) {
      if (const auto found = std::ranges::lower_bound(
              overrides, tuple, siteTupleLess,
              &std::pair<MQT_SC_QDMI_Operation_impl_d::SiteTuple,
                         Calibration>::first);
          found != overrides.end() && std::ranges::equal(found->first, tuple)) {
        return {
            .duration = found->second.duration ? found->second.duration
                                               : defaults.duration,
            .fidelity = found->second.fidelity ? found->second.fidelity
                                               : defaults.fidelity,
        };
      }
    }
    return defaults;
  }();
  if (property == QDMI_OPERATION_PROPERTY_DURATION) {
    return calibration.duration
               ? qdmi::writeValue(*calibration.duration, size, value, sizeRet)
               : QDMI_ERROR_NOTSUPPORTED;
  }
  return calibration.fidelity
             ? qdmi::writeValue(*calibration.fidelity, size, value, sizeRet)
             : QDMI_ERROR_NOTSUPPORTED;
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::setParameter(
    const QDMI_Device_Job_Parameter parameter, const size_t size,
    const void* value) {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(parameter, QDMI_DEVICE_JOB_PARAMETER)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return QDMI_ERROR_NOTSUPPORTED;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::setPrograms(
    const QDMI_Program_Format format, const size_t count,
    [[maybe_unused]] const size_t* const sizes,
    [[maybe_unused]] const void* const* const programs) {
  if (count == 0U || QDMI_IS_INVALID_ENUM_VALUE(format, QDMI_PROGRAM_FORMAT)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return QDMI_ERROR_NOTSUPPORTED;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::queryProperty(
    const QDMI_Device_Job_Property property, const size_t size, void* value,
    size_t* /*sizeRet*/) {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(property, QDMI_DEVICE_JOB_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return QDMI_ERROR_NOTSUPPORTED;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::submit() { return QDMI_ERROR_NOTSUPPORTED; }
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::cancel() { return QDMI_ERROR_NOTSUPPORTED; }
// NOLINTNEXTLINE(readability-non-const-parameter,readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::check(QDMI_Job_Status* status) {
  return status == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                           : QDMI_ERROR_NOTSUPPORTED;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::wait(size_t /*timeout*/) {
  return QDMI_ERROR_NOTSUPPORTED;
}
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
int MQT_SC_QDMI_Device_Job_impl_d::getResults(const size_t /*programIndex*/,
                                              const QDMI_Job_Result result,
                                              const size_t size, void* data,
                                              size_t* /*sizeRet*/) {
  if ((data != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(result, QDMI_JOB_RESULT)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return QDMI_ERROR_NOTSUPPORTED;
}

int MQT_SC_QDMI_device_initialize() { return QDMI_SUCCESS; }
int MQT_SC_QDMI_device_finalize() { return QDMI_SUCCESS; }
int MQT_SC_QDMI_device_session_alloc(MQT_SC_QDMI_Device_Session* session) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  // QDMI transfers ownership through its opaque C handle.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  *session = new (std::nothrow) MQT_SC_QDMI_Device_Session_impl_d;
  return *session == nullptr ? QDMI_ERROR_OUTOFMEM : QDMI_SUCCESS;
}
int MQT_SC_QDMI_device_session_init(MQT_SC_QDMI_Device_Session session) {
  return session == nullptr ? QDMI_ERROR_INVALIDARGUMENT : session->init();
}
void MQT_SC_QDMI_device_session_free(MQT_SC_QDMI_Device_Session session) {
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  delete session;
}
int MQT_SC_QDMI_device_session_set_parameter(
    MQT_SC_QDMI_Device_Session session,
    const QDMI_Device_Session_Parameter parameter, const size_t size,
    const void* value) {
  return session == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                            : session->setParameter(parameter, size, value);
}
int MQT_SC_QDMI_device_session_create_device_job(
    MQT_SC_QDMI_Device_Session session, MQT_SC_QDMI_Device_Job* job) {
  return session == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                            : session->createDeviceJob(job);
}
int MQT_SC_QDMI_device_session_retrieve_device_job_by_id(
    [[maybe_unused]] MQT_SC_QDMI_Device_Session session,
    [[maybe_unused]] const char* jobId, MQT_SC_QDMI_Device_Job* /*job*/) {
  return QDMI_ERROR_NOTSUPPORTED;
}
void MQT_SC_QDMI_device_job_free(MQT_SC_QDMI_Device_Job job) {
  if (job != nullptr) {
    job->session->freeDeviceJob(job);
  }
}
int MQT_SC_QDMI_device_job_set_parameter(
    MQT_SC_QDMI_Device_Job job, const QDMI_Device_Job_Parameter parameter,
    const size_t size, const void* value) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                        : job->setParameter(parameter, size, value);
}
int MQT_SC_QDMI_device_job_set_programs(MQT_SC_QDMI_Device_Job job,
                                        const QDMI_Program_Format format,
                                        const size_t count, const size_t* sizes,
                                        const void* const* programs) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                        : job->setPrograms(format, count, sizes, programs);
}
int MQT_SC_QDMI_device_job_get_program(MQT_SC_QDMI_Device_Job job,
                                       size_t /*programIndex*/, size_t /*size*/,
                                       void* /*data*/, size_t* /*sizeRet*/) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT : QDMI_ERROR_NOTSUPPORTED;
}
int MQT_SC_QDMI_device_job_get_program_status(MQT_SC_QDMI_Device_Job job,
                                              size_t /*programIndex*/,
                                              QDMI_Job_Status* /*status*/) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT : QDMI_ERROR_NOTSUPPORTED;
}

int MQT_SC_QDMI_device_job_query_property(
    MQT_SC_QDMI_Device_Job job, const QDMI_Device_Job_Property property,
    const size_t size, void* value, size_t* sizeRet) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                        : job->queryProperty(property, size, value, sizeRet);
}
int MQT_SC_QDMI_device_job_submit(MQT_SC_QDMI_Device_Job job) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT : job->submit();
}
int MQT_SC_QDMI_device_job_cancel(MQT_SC_QDMI_Device_Job job) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT : job->cancel();
}
int MQT_SC_QDMI_device_job_check(MQT_SC_QDMI_Device_Job job,
                                 QDMI_Job_Status* status) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT : job->check(status);
}
int MQT_SC_QDMI_device_job_wait(MQT_SC_QDMI_Device_Job job,
                                const size_t timeout) {
  return job == nullptr ? QDMI_ERROR_INVALIDARGUMENT : job->wait(timeout);
}
int MQT_SC_QDMI_device_job_get_results(MQT_SC_QDMI_Device_Job job,
                                       const size_t programIndex,
                                       const QDMI_Job_Result result,
                                       const size_t size, void* data,
                                       size_t* sizeRet) {
  return job == nullptr
             ? QDMI_ERROR_INVALIDARGUMENT
             : job->getResults(programIndex, result, size, data, sizeRet);
}
int MQT_SC_QDMI_device_session_query_device_property(
    MQT_SC_QDMI_Device_Session session, const QDMI_Device_Property property,
    const size_t size, void* value, size_t* sizeRet) {
  return session == nullptr
             ? QDMI_ERROR_INVALIDARGUMENT
             : session->queryDeviceProperty(property, size, value, sizeRet);
}
int MQT_SC_QDMI_device_session_query_site_property(
    MQT_SC_QDMI_Device_Session session, MQT_SC_QDMI_Site site,
    const QDMI_Site_Property property, const size_t size, void* value,
    size_t* sizeRet) {
  return session == nullptr
             ? QDMI_ERROR_INVALIDARGUMENT
             : session->querySiteProperty(site, property, size, value, sizeRet);
}
int MQT_SC_QDMI_device_session_query_operation_property(
    MQT_SC_QDMI_Device_Session session, MQT_SC_QDMI_Operation operation,
    const size_t numSites, const MQT_SC_QDMI_Site* sites,
    const size_t numParams, const double* params,
    const QDMI_Operation_Property property, const size_t size, void* value,
    size_t* sizeRet) {
  return session == nullptr
             ? QDMI_ERROR_INVALIDARGUMENT
             : session->queryOperationProperty(operation, numSites, sites,
                                               numParams, params, property,
                                               size, value, sizeRet);
}
