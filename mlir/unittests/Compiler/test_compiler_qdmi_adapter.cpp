/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Target/OpenQASM/Frontend.h"
#include "qdmi/QDMI.hpp"

#include "Driver.hpp"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"
#include "qdmi/client.h"
#include "qdmi/device.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <complex>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using mlir::CompilerTarget;

static qdmi::Device openTwoQubitDdsimDevice() {
  return llvm::cantFail(qdmi::openDDSIMDevice(2));
}

static qdmi::Device openScDevice(const char* filename) {
  auto config = llvm::json::Object{
      {
          "device-config",
          llvm::json::Object{
              {
                  "file",
                  std::string{MQT_CORE_MLIR_SC_CONFIG_DIR} + "/" + filename,
              },
          },
      },
  };
  return llvm::cantFail(qdmi::builtin_driver::openDevice(
      "mqt.sc.default",
      llvm::formatv("{0}", llvm::json::Value(std::move(config))).str()));
}

[[nodiscard]] static const CompilerTarget::OperationCapability&
findOperation(const CompilerTarget& target, const llvm::StringRef name) {
  const auto* const found =
      llvm::find_if(target.operations(),
                    [&](const auto& op) { return op.canonicalName() == name; });
  assert(found != target.operations().end() && "Target operation not found");
  return *found;
}

TEST(CompilerQDMIAdapterTest, SnapshotsIQMCalibrationAndLifetime) {
  const auto target = llvm::cantFail([] {
    const auto device =
        llvm::cantFail(qdmi::Session::openDevice("mqt.sc.iqm.garnet"));
    return mlir::compilerTargetFromDevice(device);
  }());

  ASSERT_TRUE(target.name());
  EXPECT_EQ(*target.name(), "IQM Garnet");
  EXPECT_EQ(target.numSites(), 20);
  EXPECT_EQ(target.connectivityKind(),
            CompilerTarget::Connectivity::Kind::Explicit);
  EXPECT_EQ(target.couplings().size(), 30);

  ASSERT_TRUE(target.durationUnit());
  EXPECT_EQ(target.durationUnit()->unit(), "us");
  EXPECT_DOUBLE_EQ(target.durationUnit()->scaleFactor(), 0.001);

  ASSERT_EQ(target.sites().size(), 20);
  ASSERT_TRUE(target.sites().front().name());
  EXPECT_EQ(*target.sites().front().name(), "QB1");
  EXPECT_EQ(target.sites().front().t1(), 26626);
  EXPECT_EQ(target.sites().front().t2(), 8376);

  ASSERT_EQ(target.operations().size(), 3);
  const auto& r = findOperation(target, "r");
  const auto& cz = findOperation(target, "cz");
  const auto& measure = findOperation(target, "measure");
  EXPECT_EQ(r.siteTuples().size(), 20);
  EXPECT_EQ(cz.siteTuples().size(), 30);
  EXPECT_EQ(measure.siteTuples().size(), 20);
  for (const auto& operation : target.operations()) {
    EXPECT_FALSE(operation.duration());
    for (const auto& tuple : operation.siteTuples()) {
      EXPECT_FALSE(tuple.duration());
      EXPECT_TRUE(tuple.fidelity());
    }
  }

  EXPECT_EQ(target.supportsOperation("r", 1, 2), true);
  EXPECT_EQ(target.supportsOperation("cz", 2, 0), true);
  EXPECT_EQ(target.supportsOperation("measure", 1, 0), true);
  EXPECT_EQ(target.supportsOperation("rx", 1, 1), false);
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->singleQubit,
            CompilerTarget::SingleQubitBasis::R);
  EXPECT_EQ(target.synthesisBasis()->entangler->gate,
            CompilerTarget::GateKind::CZ);
}

TEST(CompilerQDMIAdapterTest, QueriesNamesAndSiteIndicesOncePerSnapshot) {
  const auto device =
      llvm::cantFail(qdmi::Session::openDevice("mqt.sc.default"));
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_site_property)*
      querySite = nullptr;
  static thread_local decltype(QDMI_device_session_query_operation_property)*
      queryOperation = nullptr;
  static thread_local size_t indexQueries = 0;
  static thread_local size_t nameQueries = 0;
  querySite = api->device_session_query_site_property;
  queryOperation = api->device_session_query_operation_property;
  const auto restore = llvm::scope_exit([&] {
    api->device_session_query_site_property = querySite;
    api->device_session_query_operation_property = queryOperation;
  });
  api->device_session_query_site_property =
      [](QDMI_Device_Session session, QDMI_Site site,
         QDMI_Site_Property property, size_t size, void* value,
         size_t* sizeRet) {
        indexQueries += property == QDMI_SITE_PROPERTY_INDEX;
        return querySite(session, site, property, size, value, sizeRet);
      };
  api->device_session_query_operation_property =
      [](QDMI_Device_Session session, QDMI_Operation operation, size_t numSites,
         const QDMI_Site* sites, size_t numParams, const double* params,
         QDMI_Operation_Property property, size_t size, void* value,
         size_t* sizeRet) {
        nameQueries += property == QDMI_OPERATION_PROPERTY_NAME;
        return queryOperation(session, operation, numSites, sites, numParams,
                              params, property, size, value, sizeRet);
      };
  for (int snapshot = 0; snapshot < 2; ++snapshot) {
    indexQueries = 0;
    nameQueries = 0;
    const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));
    // Bound provider calls independently of coupling and operation counts.
    EXPECT_EQ(indexQueries, target.numSites());
    EXPECT_EQ(nameQueries, 2 * target.operations().size());
    EXPECT_EQ(target.numSites(), 100);
    EXPECT_EQ(target.operations().size(), 3);
  }
}

TEST(CompilerQDMIAdapterTest, InfersDDSIMTargetFacts) {
  const auto device = llvm::cantFail(qdmi::openDDSIMDevice(7));
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));

  EXPECT_EQ(target.numSites(), 7);
  EXPECT_EQ(target.connectivityKind(),
            CompilerTarget::Connectivity::Kind::AllToAll);
  EXPECT_EQ(target.nativeOperationsKind(),
            CompilerTarget::NativeOperations::Kind::Explicit);
  for (const auto [name, minimum] :
       std::initializer_list<std::pair<llvm::StringRef, size_t>>{
           {"gphase", 0},
           {"id", 1},
           {"h", 1},
           {"rx", 1},
           {"swap", 2},
           {"rxx", 2},
           {"rccx", 3},
       }) {
    const auto& operation = findOperation(target, name);
    EXPECT_EQ(operation.arity().kind(),
              CompilerTarget::OperationCapability::Arity::Kind::Variadic)
        << name.str();
    EXPECT_EQ(operation.arity().value(), minimum) << name.str();
    EXPECT_TRUE(operation.siteTuples().empty()) << name.str();
    EXPECT_TRUE(
        target.supportsOperation(name, minimum, operation.numParameters()))
        << name.str();
    EXPECT_TRUE(
        target.supportsOperation(name, minimum + 4, operation.numParameters()))
        << name.str();
    std::vector<CompilerTarget::SiteId> sites(minimum + 4);
    std::iota(sites.begin(), sites.end(), 0);
    EXPECT_TRUE(target.supportsOperation(name, minimum + 4,
                                         operation.numParameters(), sites))
        << name.str();
  }
  EXPECT_TRUE(target.supportsOperation("gphase", 0, 1));
  for (const auto* name : {"gpi", "gpi2"}) {
    EXPECT_NE(target.findNativeCall(name, 1, {0.0}, std::nullopt), nullptr);
  }
  EXPECT_NE(target.findNativeCall("sqrt_iswap", 2, {}, std::nullopt), nullptr);
  EXPECT_EQ(target.supportsOperation("h", 1, 0), true);
  EXPECT_EQ(target.supportsOperation("cx", 2, 0), true);
  EXPECT_EQ(target.supportsOperation("cswap", 3, 0), true);
  EXPECT_EQ(target.supportsOperation("measure", 1, 0), true);
  EXPECT_EQ(target.supportsOperation("reset", 1, 0), true);
  EXPECT_EQ(target.supportsOperation("barrier", 0, 0), false);
}

TEST(CompilerQDMIAdapterTest, ListsRegisteredDeviceIds) {
  const auto deviceIds = llvm::cantFail(mlir::registeredQDMIDeviceIds());
  EXPECT_TRUE(llvm::is_contained(deviceIds, "mqt.ddsim.default"));
}

TEST(CompilerQDMIAdapterTest, ConvertsUnknownDeviceFailureToError) {
  auto target = mlir::compilerTargetFromDeviceId("mqt.unknown.device");
  ASSERT_FALSE(target);
  const auto message = llvm::toString(target.takeError());
  EXPECT_NE(message.find("mqt.unknown.device"), std::string::npos);
}

TEST(CompilerQDMIAdapterTest, RetainsSparseOperationsWithoutChangingBasis) {
  const auto device = openScDevice("sparse-extra-sc.json");
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));
  ASSERT_TRUE(target.synthesisBasis());
  ASSERT_TRUE(target.synthesisBasis()->entangler);
  EXPECT_EQ(target.synthesisBasis()->entangler->gate,
            CompilerTarget::GateKind::CZ);
  EXPECT_TRUE(findOperation(target, "r").siteTuples().empty());
  EXPECT_FALSE(target.supportsOperation("cz", 2, 0, {0, 2}));
  EXPECT_TRUE(target.supportsOperation("prx_12", 1, 2, {0}));
  EXPECT_FALSE(target.supportsOperation("prx_12", 1, 2, {1}));
  EXPECT_TRUE(target.supportsOperation("move", 2, 0, {1, 2}));
  EXPECT_FALSE(target.supportsOperation("move", 2, 0, {2, 1}));
}

TEST(CompilerQDMIAdapterTest, DoesNotTreatMissingEdgesAsHomogeneous) {
  const auto device = openScDevice("heterogeneous-sc.json");
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_FALSE(target.synthesisBasis()->entangler);
}

TEST(CompilerQDMIAdapterTest, PreservesNonhomogeneousOperationSupport) {
  const auto device = openScDevice("heterogeneous-sc.json");
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));
  EXPECT_TRUE(target.supportsOperation("cz", 2, 0, {0, 1}));
  EXPECT_FALSE(target.supportsOperation("cz", 2, 0, {1, 2}));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_FALSE(target.synthesisBasis()->entangler);

  const mlir::TargetEnvironment environment(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QIRBASESTRING)));
  auto compiled = mlir::CompiledProgram::compile(
      mlir::OpenQASMProgram("OPENQASM 3; include \"stdgates.inc\"; "
                            "qubit[3] q; cx q[0], q[2]; "
                            "bit[3] c = measure q;"),
      environment);
  ASSERT_FALSE(compiled);
  const auto message = llvm::toString(compiled.takeError());
  EXPECT_NE(message.find("entangler"), std::string::npos);
}

TEST(CompilerQDMIAdapterTest, CompilesWithSiteRestrictedAdditionalOperations) {
  const auto device = openScDevice("site-restricted-additional-sc.json");
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));
  ASSERT_EQ(target.operations().size(), 4U);
  EXPECT_TRUE(target.supportsOperation("measure_012", 1, 0, {0}));
  EXPECT_FALSE(target.supportsOperation("measure_012", 1, 0, {1}));
  ASSERT_TRUE(target.synthesisBasis());
  ASSERT_TRUE(target.synthesisBasis()->entangler);

  const mlir::TargetEnvironment environment(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QIRBASESTRING)));
  auto compiled = mlir::CompiledProgram::compile(
      mlir::OpenQASMProgram("OPENQASM 3; include \"stdgates.inc\"; "
                            "qubit[2] q; h q[0]; cx q[0], q[1]; "
                            "bit[2] c = measure q;"),
      environment);
  MQT_ASSERT_SUCCESS(compiled);
}

TEST(CompilerQDMIAdapterTest, SerializesExactHeterogeneousPlacements) {
  const auto device = openScDevice("heterogeneous-sc.json");
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_device_property)*
      queryDevice;
  queryDevice = api->device_session_query_device_property;
  const auto restore = llvm::scope_exit(
      [&] { api->device_session_query_device_property = queryDevice; });
  api->device_session_query_device_property =
      [](QDMI_Device_Session session, QDMI_Device_Property property,
         size_t size, void* value, size_t* sizeRet) -> int {
    if (property != QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS) {
      return queryDevice(session, property, size, value, sizeRet);
    }
    constexpr auto format = QDMI_PROGRAM_FORMAT_QASM3;
    if (sizeRet) {
      *sizeRet = sizeof(format);
    }
    if (value) {
      if (size < sizeof(format)) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      std::memcpy(value, &format, sizeof(format));
    }
    return QDMI_SUCCESS;
  };
  for (const auto& [first, last] : {std::pair{0, 1}, std::pair{1, 2}}) {
    auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
        llvm::formatv(
            "OPENQASM 3; include \"stdgates.inc\"; bit[1] c; cz ${0}, "
            "${1}; c[0] = measure ${0};",
            first, last)
            .str()));
    auto compiled = mlir::CompiledProgram::serialize(std::move(program), device,
                                                     QDMI_PROGRAM_FORMAT_QASM3);
    if (last == 1) {
      MQT_ASSERT_SUCCESS(compiled);
      EXPECT_NE(compiled->payload().find("cz $0, $1;"), std::string::npos);
    } else {
      EXPECT_FALSE(static_cast<bool>(compiled));
      llvm::consumeError(compiled.takeError());
    }
  }
}

TEST(CompilerQDMIAdapterTest, SnapshotsHomogeneousHigherArityOperation) {
  const auto device = openScDevice("higher-arity-sc.json");
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));

  EXPECT_TRUE(target.supportsOperation("ccnot", 3, 0));
  EXPECT_TRUE(target.supportsOperation("ccnot", 3, 0, {0, 1, 2}));
  EXPECT_TRUE(target.supportsOperation("ccnot", 3, 0, {2, 1, 0}));
  EXPECT_FALSE(target.supportsOperation("ccnot", 3, 0, {0, 1, 3}));
}

TEST(CompilerQDMIAdapterTest, PreservesOneWayDirectionalOperationSupport) {
  const auto device = openScDevice("directional-one-way-sc.json");
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));

  ASSERT_EQ(target.couplings().size(), 1U);
  const auto& cx = findOperation(target, "cx");
  ASSERT_EQ(cx.siteTuples().size(), 1U);
  EXPECT_EQ(cx.siteTuples()[0].sites(),
            (llvm::ArrayRef<CompilerTarget::SiteId>{0, 1}));
  EXPECT_FALSE(cx.siteTuples()[0].duration());
  EXPECT_FALSE(cx.siteTuples()[0].fidelity());
  EXPECT_TRUE(target.supportsOperation("cx", 2, 0, {0, 1}));
  EXPECT_FALSE(target.supportsOperation("cx", 2, 0, {1, 0}));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->entangler->gate,
            CompilerTarget::GateKind::CX);
}

TEST(CompilerQDMIAdapterTest, OmitsOperationsWithUnknownSites) {
  const auto device = openScDevice("sparse-extra-sc.json");
  const auto operations = llvm::cantFail(device.getOperations());
  static thread_local QDMI_Operation missingSiteOperation = nullptr;
  for (const auto& operation : operations) {
    if (llvm::cantFail(operation.getName()) == "h") {
      missingSiteOperation = operation;
    }
  }
  ASSERT_NE(missingSiteOperation, nullptr);
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_operation_property)*
      query = nullptr;
  query = api->device_session_query_operation_property;
  const auto restore = llvm::scope_exit(
      [&] { api->device_session_query_operation_property = query; });
  api->device_session_query_operation_property =
      [](QDMI_Device_Session session, QDMI_Operation operation, size_t numSites,
         const QDMI_Site* sites, size_t numParams, const double* params,
         QDMI_Operation_Property property, size_t size, void* value,
         size_t* sizeRet) -> int {
    if (property == QDMI_OPERATION_PROPERTY_ISAPPLICABLEEVERYWHERE) {
      // A 1.4.0 device rejects unknown standard property identifiers.
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    if (operation == missingSiteOperation &&
        property == QDMI_OPERATION_PROPERTY_SITES) {
      return QDMI_ERROR_NOTSUPPORTED;
    }
    return query(session, operation, numSites, sites, numParams, params,
                 property, size, value, sizeRet);
  };
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_FALSE(target.supportsOperation("h", 1, 0));
}

TEST(CompilerQDMIAdapterTest, OmitsOperationsWithNoSupportedPlacements) {
  const auto device = llvm::cantFail(qdmi::builtin_driver::openDevice(
      "mqt.sc.default", R"({"device-config":{"inline":{
    "schema-version": 1,
    "name": "Unavailable operation",
    "numQubits": 1,
    "durationUnit": {"unit": "ns", "scaleFactor": 1},
    "qubitProperties": {"defaults": {}, "overrides": []},
    "couplings": [],
    "operations": [
      {"name": "x", "numQubits": 1, "numParameters": 0, "sites": []}
    ]
  }}})"));
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));
  EXPECT_EQ(target.nativeOperationsKind(),
            CompilerTarget::NativeOperations::Kind::Explicit);
  EXPECT_TRUE(target.operations().empty());
  EXPECT_FALSE(target.supportsOperation("x", 1, 0, {0}));
}

TEST(CompilerQDMIAdapterTest,
     PreservesDirectionalCalibrationWhenBothOrientationsExist) {
  const auto device = openScDevice("directional-two-way-sc.json");
  const auto target = llvm::cantFail(mlir::compilerTargetFromDevice(device));

  EXPECT_EQ(target.connectivityKind(),
            CompilerTarget::Connectivity::Kind::AllToAll);
  EXPECT_TRUE(findOperation(target, "r").siteTuples().empty());
  const auto& cx = findOperation(target, "cx");
  EXPECT_TRUE(target.supportsOperation("cx", 2, 0, {0, 1}));
  EXPECT_TRUE(target.supportsOperation("cx", 2, 0, {1, 0}));
  ASSERT_EQ(cx.siteTuples().size(), 2);
  EXPECT_EQ(cx.siteTuples()[0].sites(),
            (llvm::ArrayRef<CompilerTarget::SiteId>{0, 1}));
  EXPECT_DOUBLE_EQ(*cx.siteTuples()[0].fidelity(), 0.91);
  EXPECT_EQ(cx.siteTuples()[1].sites(),
            (llvm::ArrayRef<CompilerTarget::SiteId>{1, 0}));
  EXPECT_DOUBLE_EQ(*cx.siteTuples()[1].fidelity(), 0.92);
}

TEST(CompilerQDMIAdapterTest,
     SelectsPayloadByPreferenceAndIncludesMaximalCapabilities) {
  const auto device = openTwoQubitDdsimDevice();
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_device_property)*
      query = nullptr;
  static thread_local std::vector<QDMI_Program_Format> formats;
  query = api->device_session_query_device_property;
  const auto restore = llvm::scope_exit(
      [&] { api->device_session_query_device_property = query; });
  api->device_session_query_device_property =
      [](QDMI_Device_Session session, QDMI_Device_Property property,
         size_t size, void* value, size_t* sizeRet) -> int {
    if (property != QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS) {
      return query(session, property, size, value, sizeRet);
    }
    const size_t required = formats.size() * sizeof(QDMI_Program_Format);
    if (sizeRet != nullptr) {
      *sizeRet = required;
    }
    if (value != nullptr) {
      if (size < required) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      std::memcpy(value, formats.data(), required);
    }
    return QDMI_SUCCESS;
  };
  formats = {
      QDMI_PROGRAM_FORMAT_QASM2,
      QDMI_PROGRAM_FORMAT_QIRBASESTRING,
      QDMI_PROGRAM_FORMAT_QIRBASEMODULE,
      QDMI_PROGRAM_FORMAT_IQMJSON,
      QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
      QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE,
      QDMI_PROGRAM_FORMAT_QASM3,
  };
  while (!formats.empty()) {
    const auto environment =
        llvm::cantFail(mlir::targetEnvironmentFromDevice(device));
    const auto baseline = llvm::cantFail(
        mlir::payloadSpecificationForProgramFormat(formats.back()));
    EXPECT_TRUE(environment.payloadSpecification().optionalCapabilitiesKnown());
    EXPECT_EQ(environment.payloadSpecification().format(), baseline.format());
    EXPECT_EQ(environment.payloadSpecification().capabilities(),
              baseline.capabilities());
    formats.pop_back();
  }
  EXPECT_TRUE(
      llvm::errorToBool(mlir::targetEnvironmentFromDevice(device).takeError()));
  formats = {QDMI_PROGRAM_FORMAT_QPY, QDMI_PROGRAM_FORMAT_QASM3};
  const auto fallback =
      llvm::cantFail(mlir::targetEnvironmentFromDevice(device));
  EXPECT_EQ(fallback.payloadSpecification().format().id, "openqasm");
  auto missingQPY =
      mlir::targetEnvironmentFromDevice(device, QDMI_PROGRAM_FORMAT_QPY);
  ASSERT_FALSE(missingQPY);
  EXPECT_NE(
      llvm::toString(missingQPY.takeError()).find("Python Qiskit bindings"),
      std::string::npos);
  const auto qpy = llvm::cantFail(
      mlir::payloadSpecificationForProgramFormat(QDMI_PROGRAM_FORMAT_QPY));
  for (const auto& supported : {
           std::vector{QDMI_PROGRAM_FORMAT_QPY, QDMI_PROGRAM_FORMAT_QASM3},
           std::vector{QDMI_PROGRAM_FORMAT_QPY},
       }) {
    formats = supported;
    const auto intermediate =
        llvm::cantFail(mlir::inspectTargetEnvironment(device));
    EXPECT_EQ(intermediate.payloadSpecification().format(), qpy.format());
    EXPECT_EQ(intermediate.payloadSpecification().capabilities(),
              qpy.capabilities());
    auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
        "OPENQASM 3; include \"stdgates.inc\"; x $0;"));
    auto compiled = mlir::runDefaultPipeline(
        program.copy(), mlir::ProgramFormat::QCOOptimized, intermediate);
    MQT_ASSERT_SUCCESS(compiled);
    auto serialized =
        mlir::CompiledProgram::serialize(std::move(program), intermediate);
    ASSERT_FALSE(serialized);
    EXPECT_NE(
        llvm::toString(serialized.takeError()).find("Python Qiskit bindings"),
        std::string::npos);
  }
  EXPECT_TRUE(
      llvm::errorToBool(mlir::targetEnvironmentFromDevice(device).takeError()));
  formats = {QDMI_PROGRAM_FORMAT_QASM3};
  EXPECT_TRUE(
      llvm::errorToBool(mlir::targetEnvironmentFromDevice(
                            device, QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE)
                            .takeError()));

  {
    const auto resetExporter =
        llvm::scope_exit([] { mlir::setQPYExporter(nullptr); });
    mlir::setQPYExporter(
        +[](mlir::QCProgram program) -> llvm::Expected<std::string> {
          const auto expectedLayout =
              mlir::mqt::QubitLayout{
                  .initial = {0},
                  .inputCount = 1,
              }
                  .toAttr(program.module().getContext());
          EXPECT_EQ(program.module()->getAttr("mqt.layout"), expectedLayout);
          return std::string("fake QPY payload");
        });
    formats = {QDMI_PROGRAM_FORMAT_QASM3, QDMI_PROGRAM_FORMAT_QPY};
    auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
        "OPENQASM 3; include \"stdgates.inc\"; x $0;"));
    program.module()->setAttr("mqt.layout",
                              mlir::mqt::QubitLayout{
                                  .initial = {0},
                                  .inputCount = 1,
                              }
                                  .toAttr(program.module().getContext()));
    auto compiled =
        mlir::CompiledProgram::serialize(std::move(program), device);
    MQT_ASSERT_SUCCESS(compiled);
    EXPECT_EQ(compiled->programFormat(), QDMI_PROGRAM_FORMAT_QPY);
    EXPECT_EQ(compiled->payload(), "fake QPY payload");

    mlir::setQPYExporter(nullptr);
    const auto createJob = api->device_session_create_device_job;
    const auto restoreCreateJob = llvm::scope_exit(
        [&] { api->device_session_create_device_job = createJob; });
    static thread_local bool submissionReached;
    submissionReached = false;
    api->device_session_create_device_job = [](QDMI_Device_Session,
                                               QDMI_Device_Job*) -> int {
      submissionReached = true;
      return QDMI_ERROR_NOTSUPPORTED;
    };
    auto submission = mlir::trySubmitPrograms(device, {&*compiled});
    EXPECT_TRUE(llvm::errorToBool(submission.takeError()));
    EXPECT_TRUE(submissionReached);
  }

  const auto adaptive =
      llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
          QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE));
  EXPECT_TRUE(llvm::any_of(adaptive.capabilities(), [](const auto& capability) {
    return capability.id == "qir.writable-results";
  }));
  const auto unreported =
      llvm::cantFail(mlir::parsePayloadCapabilities("", adaptive));
  EXPECT_FALSE(unreported.optionalCapabilitiesKnown());
  EXPECT_TRUE(
      llvm::none_of(unreported.capabilities(), [](const auto& capability) {
        return capability.id == "qir.writable-results";
      }));
  EXPECT_EQ(adaptive.capabilities().front().id, "forward-branching");
  const auto qasm = llvm::cantFail(
      mlir::payloadSpecificationForProgramFormat(QDMI_PROGRAM_FORMAT_QASM3));
  EXPECT_EQ(qasm.format().version, ">=3.0.0,<4.0.0");
  ASSERT_EQ(qasm.capabilities().size(), 5);
  EXPECT_EQ(qasm.capabilities()[1].id, "counted-iteration");
  EXPECT_EQ(qasm.capabilities()[2].id, "conditional-loop");
  EXPECT_EQ(qasm.capabilities()[3].id, "multiway-branching");
  EXPECT_EQ(qasm.capabilities()[4].id, "classical-assignment");
}

TEST(CompilerQDMIAdapterTest,
     CompatibilityIgnoresCalibrationButPreservesLegality) {
  const auto makeTarget = [](bool calibrated,
                             const std::vector<CompilerTarget::SiteId>& ids,
                             llvm::ArrayRef<CompilerTarget::SiteId> operands,
                             double timeScale = 1.,
                             const char* operationName = "cx") {
    std::vector<CompilerTarget::Site> sites;
    sites.reserve(ids.size());
    for (const auto id : ids) {
      sites.push_back(llvm::cantFail(CompilerTarget::Site::create(
          id, calibrated ? "new name" : "old name", calibrated ? 200 : 100)));
    }
    const auto tuple = llvm::cantFail(CompilerTarget::SiteTuple::create(
        operands, calibrated ? 50 : 10, calibrated ? 0.99 : 0.9));
    const auto operation =
        llvm::cantFail(CompilerTarget::OperationCapability::create(
            operationName, 2, 0, {tuple}, calibrated ? 50 : 10,
            calibrated ? 0.99 : 0.9));
    return llvm::cantFail(CompilerTarget::create(
        calibrated ? "updated device" : "original device", std::move(sites),
        CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({operation}),
        llvm::cantFail(CompilerTarget::DurationUnit::create("ns", timeScale))));
  };
  const auto payload = llvm::cantFail(
      mlir::payloadSpecificationForProgramFormat(QDMI_PROGRAM_FORMAT_QASM3));
  const mlir::TargetEnvironment original(makeTarget(false, {2, 5}, {2, 5}),
                                         payload);
  const mlir::TargetEnvironment calibrated(makeTarget(true, {2, 5}, {2, 5}),
                                           payload);
  EXPECT_FALSE(llvm::errorToBool(
      mlir::validateTargetCompatibility(original, calibrated)));
  for (const auto& target : {
           makeTarget(false, {5, 2}, {2, 5}),
           makeTarget(false, {2, 5}, {5, 2}),
           makeTarget(false, {2, 5}, {2, 5}, 2.),
           makeTarget(false, {2, 5}, {2, 5}, 1., "cnot"),
       }) {
    const mlir::TargetEnvironment changed(target, payload);
    const auto error =
        llvm::toString(mlir::validateTargetCompatibility(original, changed));
    EXPECT_NE(error.find("recompile for this device"), std::string::npos);
  }
  const auto constrained = llvm::cantFail(mlir::PayloadSpecification::create(
      payload.format(),
      {
          {
              .id = "forward-branching",
              .value = 0,
              .constraints =
                  {
                      {.id = "max-control-flow-nesting-depth", .value = 1},
                  },
          },
      }));
  EXPECT_TRUE(llvm::errorToBool(mlir::validateTargetCompatibility(
      original, mlir::TargetEnvironment(original.target(), constrained))));
  EXPECT_FALSE(llvm::errorToBool(mlir::validateTargetCompatibility(
      mlir::TargetEnvironment(original.target(), constrained), original)));
  const auto bounded = [&](uint64_t depth) {
    return mlir::TargetEnvironment(
        original.target(),
        llvm::cantFail(mlir::PayloadSpecification::create(
            payload.format(),
            {
                {
                    .id = "forward-branching",
                    .constraints =
                        {
                            {
                                .id = "max-control-flow-nesting-depth",
                                .value = depth,
                            },
                        },
                },
            })));
  };
  EXPECT_FALSE(llvm::errorToBool(
      mlir::validateTargetCompatibility(bounded(1), bounded(2))));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::validateTargetCompatibility(bounded(2), bounded(1))));
  const auto custom = [&](uint64_t value) {
    return mlir::TargetEnvironment(
        original.target(),
        llvm::cantFail(mlir::PayloadSpecification::create(
            payload.format(), {
                                  {
                                      .id = "forward-branching",
                                      .constraints =
                                          {
                                              {
                                                  .id = "vendor-limit",
                                                  .value = value,
                                              },
                                          },
                                  },
                              })));
  };
  EXPECT_FALSE(llvm::errorToBool(
      mlir::validateTargetCompatibility(custom(1), custom(1))));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::validateTargetCompatibility(custom(2), custom(1))));
}

TEST(CompilerQDMIAdapterTest, CompatibilityRequiresVersionRangeInclusion) {
  const auto target = llvm::cantFail(mlir::CompilerTarget::create(
      1, mlir::CompilerTarget::Connectivity::allToAll(),
      mlir::CompilerTarget::NativeOperations::unrestricted()));
  const auto environment = [&](const char* versions) {
    return mlir::TargetEnvironment(
        target, llvm::cantFail(mlir::PayloadSpecification::create(
                    {.id = "openqasm", .version = versions})));
  };
  EXPECT_FALSE(llvm::errorToBool(mlir::validateTargetCompatibility(
      environment(">=3,<3.1"), environment(">=3,<4"))));
  EXPECT_TRUE(llvm::errorToBool(mlir::validateTargetCompatibility(
      environment(">=3,<4"), environment(">=3,<3.1"))));
  EXPECT_FALSE(llvm::errorToBool(mlir::validateTargetCompatibility(
      environment("<4,>=3"), environment(">=3.0,<4"))));
}

TEST(CompilerQDMIAdapterTest, CompatibilityPreservesFixedParameters) {
  const auto makeEnvironment =
      [](std::vector<std::optional<double>> parameters,
         std::vector<std::optional<
             CompilerTarget::OperationCapability::ParameterBounds>>
             bounds = {}) {
        const auto operation =
            llvm::cantFail(CompilerTarget::OperationCapability::create(
                "rx", 1, 1, {}, std::nullopt, std::nullopt,
                std::move(parameters), std::nullopt, std::move(bounds)));
        return mlir::TargetEnvironment(
            llvm::cantFail(CompilerTarget::create(
                1, CompilerTarget::Connectivity::allToAll(),
                CompilerTarget::NativeOperations::fromOperations({operation}))),
            llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                QDMI_PROGRAM_FORMAT_QASM3)));
      };
  const auto bounded =
      makeEnvironment({}, {std::pair{0., std::numbers::pi / 2.}});
  EXPECT_FALSE(llvm::errorToBool(mlir::validateTargetCompatibility(
      bounded, makeEnvironment({}, {std::pair{0., std::numbers::pi / 2.}}))));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::validateTargetCompatibility(bounded, makeEnvironment({}))));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::validateTargetCompatibility(makeEnvironment({}), bounded)));
  const auto fixed = makeEnvironment({std::numbers::pi / 2.});
  EXPECT_FALSE(llvm::errorToBool(mlir::validateTargetCompatibility(
      fixed, makeEnvironment({std::numbers::pi / 2.}))));
  for (const auto& changed : {
           makeEnvironment({std::numbers::pi / 4.}),
           makeEnvironment({std::nullopt}),
       }) {
    EXPECT_TRUE(
        llvm::errorToBool(mlir::validateTargetCompatibility(fixed, changed)));
    EXPECT_TRUE(
        llvm::errorToBool(mlir::validateTargetCompatibility(changed, fixed)));
  }
  EXPECT_FALSE(llvm::errorToBool(mlir::validateTargetCompatibility(
      makeEnvironment({}), makeEnvironment({std::nullopt}))));
}

TEST(CompilerQDMIAdapterTest,
     IQMSubmissionRejectsRenamedSitesBeforeJobCreation) {
  const auto device =
      llvm::cantFail(qdmi::Session::openDevice("mqt.sc.iqm.garnet"));
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_device_property)*
      queryDevice;
  static thread_local decltype(QDMI_device_session_query_site_property)*
      querySite;
  static thread_local bool renamed = false;
  static thread_local size_t creations = 0;
  queryDevice = api->device_session_query_device_property;
  querySite = api->device_session_query_site_property;
  const auto createJob = api->device_session_create_device_job;
  const auto restore = llvm::scope_exit([&] {
    api->device_session_query_device_property = queryDevice;
    api->device_session_query_site_property = querySite;
    api->device_session_create_device_job = createJob;
  });
  renamed = false;
  creations = 0;
  api->device_session_query_device_property =
      [](QDMI_Device_Session session, QDMI_Device_Property property,
         size_t size, void* value, size_t* sizeRet) -> int {
    if (property != QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS) {
      return queryDevice(session, property, size, value, sizeRet);
    }
    constexpr auto format = QDMI_PROGRAM_FORMAT_IQMJSON;
    if (sizeRet) {
      *sizeRet = sizeof(format);
    }
    if (value) {
      if (size < sizeof(format)) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      std::memcpy(value, &format, sizeof(format));
    }
    return QDMI_SUCCESS;
  };
  api->device_session_query_site_property =
      [](QDMI_Device_Session session, QDMI_Site site,
         QDMI_Site_Property property, size_t size, void* value,
         size_t* sizeRet) {
        const auto result =
            querySite(session, site, property, size, value, sizeRet);
        if (result == QDMI_SUCCESS && renamed && value && size > 1 &&
            property == QDMI_SITE_PROPERTY_NAME) {
          static_cast<char*>(value)[0] = 'X';
        }
        return result;
      };
  api->device_session_create_device_job = [](QDMI_Device_Session,
                                             QDMI_Device_Job*) -> int {
    ++creations;
    return QDMI_ERROR_NOTSUPPORTED;
  };
  auto compiled = mlir::compileProgram(
      mlir::OpenQASMProgram("OPENQASM 3.0; include \"stdgates.inc\"; "
                            "qubit[2] q; bit[2] c; h q[0]; cx q[0],q[1]; "
                            "c[1] = measure q[0]; c[0] = measure q[1];"),
      device);
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_EQ(compiled->programFormat(), QDMI_PROGRAM_FORMAT_IQMJSON);
  const auto json = llvm::cantFail(llvm::json::parse(compiled->payload()));
  const auto& measurement =
      json.getAsObject()->getArray("instructions")->back();
  EXPECT_EQ(measurement.getAsObject()->getString("name"), "measure");
  EXPECT_EQ(measurement.getAsObject()->getObject("args")->getString("key"),
            "c_2_0_1");
  EXPECT_EQ(measurement.getAsObject()->getArray("locus")->size(), 1);
  EXPECT_EQ(creations, 0);
  EXPECT_TRUE(
      llvm::errorToBool(mlir::submitProgram(device, *compiled).takeError()));
  EXPECT_EQ(creations, 1);
  renamed = true;
  auto rejected = mlir::submitProgram(device, *compiled);
  ASSERT_FALSE(static_cast<bool>(rejected));
  EXPECT_NE(
      llvm::toString(rejected.takeError()).find("site name mapping differs"),
      std::string::npos);
  EXPECT_EQ(creations, 1);
}

TEST(CompilerQDMIAdapterTest,
     CompilationCreatesNoJobAndSubmissionChecksContract) {
  const auto device = openTwoQubitDdsimDevice();
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_create_device_job)*
      createJob = nullptr;
  static thread_local size_t creations = 0;
  createJob = api->device_session_create_device_job;
  const auto restore = llvm::scope_exit(
      [&] { api->device_session_create_device_job = createJob; });
  creations = 0;
  api->device_session_create_device_job = [](QDMI_Device_Session session,
                                             QDMI_Device_Job* job) {
    ++creations;
    return createJob(session, job);
  };
  constexpr auto source =
      "OPENQASM 3.0; include \"stdgates.inc\"; "
      "qubit[2] q; bit[2] c; h q[0]; cx q[0],q[1]; c = measure q;";
  const auto compiled = llvm::cantFail(
      mlir::compileProgram(mlir::OpenQASMProgram(source), device));
  EXPECT_EQ(creations, 0);
  EXPECT_EQ(compiled.programFormat(), QDMI_PROGRAM_FORMAT_QASM3);
  ASSERT_GE(compiled.payload().size(), 4);
  EXPECT_TRUE(compiled.payload().starts_with("OPENQASM 3;"));
  const auto destination = llvm::cantFail(
      mlir::prepareProgramSubmission(device, {&compiled, &compiled}));
  EXPECT_EQ(creations, 0);
  EXPECT_FALSE(llvm::errorToBool(
      mlir::validateTargetCompatibility(compiled.environment(), destination)));
  auto job =
      llvm::cantFail(mlir::submitProgram(device, compiled, {.shots = 32}));
  EXPECT_EQ(creations, 1);
  EXPECT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(llvm::cantFail(job.getShots()).size(), 32);
  const auto otherSession = openTwoQubitDdsimDevice();
  auto otherJob = llvm::cantFail(
      mlir::submitProgram(otherSession, compiled, {.shots = 16}));
  EXPECT_TRUE(llvm::cantFail(otherJob.wait()));
  EXPECT_EQ(llvm::cantFail(otherJob.getShots()).size(), 16);

  const auto explicitTarget = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const auto payload =
      llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
          QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE));
  const auto otherArtifact = llvm::cantFail(mlir::CompiledProgram::compile(
      mlir::OpenQASMProgram(source),
      mlir::TargetEnvironment(explicitTarget, payload)));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::submitProgram(device, otherArtifact).takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::trySubmitPrograms(device, {&compiled, &otherArtifact})
          .takeError()));
  EXPECT_EQ(creations, 2);

  const auto restricted = llvm::cantFail(mlir::PayloadSpecification::create(
      payload.format(), {{.id = "forward-branching"}}));
  auto input = mlir::QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(input);
  std::string diagnostics;
  const auto context = input->context();
  const mlir::ScopedDiagnosticHandler handler(
      context.get(), [&](mlir::Diagnostic& diagnostic) {
        llvm::raw_string_ostream stream(diagnostics);
        diagnostic.print(stream);
        return mlir::success();
      });
  const mlir::TargetEnvironment restrictedEnvironment(
      compiled.environment().target(), restricted);
  diagnostics = llvm::toString(
      (mlir::runDefaultPipeline(input->copy(), mlir::ProgramFormat::QIRAdaptive,
                                restrictedEnvironment))
          .takeError());
  EXPECT_FALSE(diagnostics.empty());
  EXPECT_NE(diagnostics.find("qir.arrays"), std::string::npos);
  diagnostics.clear();
  diagnostics = llvm::toString(
      mlir::CompiledProgram::compile(input->copy(), restrictedEnvironment)
          .takeError());
  EXPECT_FALSE(diagnostics.empty());
  EXPECT_NE(diagnostics.find("qir.arrays"), std::string::npos);

  auto mapped = std::move(*input).intoQCO();
  ASSERT_TRUE(mlir::succeeded(mapped));
  ASSERT_TRUE(mlir::succeeded(mapped->compileForTarget(restrictedEnvironment)));
  auto qc = std::move(*mapped).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  diagnostics.clear();
  EXPECT_TRUE(mlir::failed(qc->copy().intoQIR(mlir::QIRProfile::Adaptive)));
  EXPECT_NE(diagnostics.find("qir.arrays"), std::string::npos);
  diagnostics.clear();
  diagnostics = llvm::toString(
      (mlir::runDefaultPipeline(qc->copy(), mlir::ProgramFormat::QIRAdaptive))
          .takeError());
  EXPECT_FALSE(diagnostics.empty());
  EXPECT_NE(diagnostics.find("qir.arrays"), std::string::npos);

  for (const mlir::PayloadFormat& format : {
           mlir::PayloadFormat{
               .id = "openqasm",
               .version = "3.1",
               .profile = "",
           },
           mlir::PayloadFormat{
               .id = "qir",
               .version = "2.1",
               .profile = "base",
           },
       }) {
    mlir::attachTargetEnvironment(
        qc->module(),
        mlir::TargetEnvironment(
            restrictedEnvironment.target(),
            llvm::cantFail(mlir::PayloadSpecification::create(format))));
    EXPECT_TRUE(
        mlir::succeeded(qc->copy().intoQIR(mlir::QIRProfile::Adaptive)));
  }
}

TEST(CompilerQDMIAdapterTest, DynamicQIRIndexingDoesNotRequireLoops) {
  auto input = mlir::QCProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %qs = memref.alloc() : memref<2x!qc.qubit>
      %q0 = memref.load %qs[%zero] : memref<2x!qc.qubit>
      qc.h %q0 : !qc.qubit
      %bit = qc.measure %q0 : !qc.qubit -> i1
      %index = arith.index_castui %bit : i1 to index
      %q = memref.load %qs[%index] : memref<2x!qc.qubit>
      qc.x %q : !qc.qubit
      memref.dealloc %qs : memref<2x!qc.qubit>
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(input);
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const auto baseline =
      llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
          QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE));
  std::vector<mlir::ProgramCapability> capabilities(
      baseline.capabilities().begin(), baseline.capabilities().end());
  llvm::erase_if(capabilities, [](const auto& capability) {
    return capability.id == mlir::ProgramCapability::CONDITIONAL_LOOP ||
           capability.id == mlir::ProgramCapability::COUNTED_ITERATION;
  });
  auto result = mlir::runDefaultPipeline(
      std::move(*input), mlir::ProgramFormat::QIRAdaptive,
      mlir::TargetEnvironment(target,
                              llvm::cantFail(mlir::PayloadSpecification::create(
                                  baseline.format(), capabilities))));
  EXPECT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
}

TEST(CompilerQDMIAdapterTest, CompilesAdaptiveMeasurementControlledLoop) {
  const auto device = openTwoQubitDdsimDevice();
  constexpr auto source =
      "OPENQASM 3.0; include \"stdgates.inc\"; qubit q; bit c; x q; "
      "c = measure q; while (c) { x q; c = measure q; }";
  auto compiled = llvm::cantFail(
      mlir::compileProgram(mlir::OpenQASMProgram(source), device));
  auto job =
      llvm::cantFail(mlir::submitProgram(device, compiled, {.shots = 8}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(llvm::cantFail(job.getCounts()).at("0"), 8);
}

TEST(CompilerQDMIAdapterTest, ExecutesStableRegisterHelpers) {
  auto program = mlir::QCProgram::fromMLIRString(R"mlir(module {
    func.func private @move(%a: memref<1x!qc.qubit>, %b: memref<1x!qc.qubit>) {
      %zero = arith.constant 0 : index
      %left = memref.load %a[%zero] : memref<1x!qc.qubit>
      %right = memref.load %b[%zero] : memref<1x!qc.qubit>
      qc.x %left : !qc.qubit
      qc.swap %left, %right : !qc.qubit, !qc.qubit
      return
    }
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %a = memref.alloc() : memref<1x!qc.qubit>
      %b = memref.alloc() : memref<1x!qc.qubit>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      func.call @move(%a, %b) : (memref<1x!qc.qubit>, memref<1x!qc.qubit>) -> ()
      %bits = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<2>
      %q0 = memref.load %a[%zero] : memref<1x!qc.qubit>
      %q1 = memref.load %b[%zero] : memref<1x!qc.qubit>
      %m0 = qc.measure %q0 : !qc.qubit -> i1
      %m1 = qc.measure %q1 : !qc.qubit -> i1
      cbit.store %m0, %bits[%zero] : !cbit.reg<2>
      cbit.store %m1, %bits[%one] : !cbit.reg<2>
      memref.dealloc %a : memref<1x!qc.qubit>
      memref.dealloc %b : memref<1x!qc.qubit>
      return %bits : !cbit.reg<2>
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(mlir::succeeded(program->cleanup()));
  auto qco = std::move(*program).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto restored = std::move(*qco).intoQC();
  ASSERT_TRUE(mlir::succeeded(restored));
  auto compiled =
      mlir::runDefaultPipeline(mlir::CompilerInput{std::move(*restored)},
                               mlir::ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(compiled);
  auto ir = std::get<mlir::QIRProgram>(std::move(*compiled)).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(ir));
  const auto device = openTwoQubitDdsimDevice();
  auto job = llvm::cantFail(device.submitJob(
      *ir, QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING, {.shots = 8}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(llvm::cantFail(job.getCounts()).at("10"), 8);
}

TEST(CompilerQDMIAdapterTest,
     CompatibilityPreservesOperandsWithinReorderedTuples) {
  const auto makeEnvironment =
      [](llvm::ArrayRef<std::vector<CompilerTarget::SiteId>> tuples,
         CompilerTarget::Connectivity topology =
             CompilerTarget::Connectivity::allToAll()) {
        std::vector<CompilerTarget::SiteTuple> siteTuples;
        siteTuples.reserve(tuples.size());
        for (const auto& tuple : tuples) {
          siteTuples.push_back(
              llvm::cantFail(CompilerTarget::SiteTuple::create(tuple)));
        }
        const auto operation =
            llvm::cantFail(CompilerTarget::OperationCapability::create(
                "cx", 2, 0, std::move(siteTuples)));
        const auto target = llvm::cantFail(CompilerTarget::create(
            {
                llvm::cantFail(CompilerTarget::Site::create(0)),
                llvm::cantFail(CompilerTarget::Site::create(1)),
                llvm::cantFail(CompilerTarget::Site::create(2)),
            },
            std::move(topology),
            CompilerTarget::NativeOperations::fromOperations({operation})));
        return mlir::TargetEnvironment(
            target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                        QDMI_PROGRAM_FORMAT_QASM3)));
      };
  const auto original = makeEnvironment({{0, 1}, {1, 2}, {0, 2}});
  EXPECT_FALSE(llvm::errorToBool(mlir::validateTargetCompatibility(
      original, makeEnvironment({{0, 2}, {1, 2}, {0, 1}}))));
  EXPECT_TRUE(llvm::errorToBool(mlir::validateTargetCompatibility(
      original, makeEnvironment({{0, 2}, {2, 1}, {0, 1}}))));
  const auto global = makeEnvironment({});
  EXPECT_TRUE(
      llvm::errorToBool(mlir::validateTargetCompatibility(global, original)));
  const auto listed = makeEnvironment(
      {{0, 1}, {1, 0}, {1, 2}, {2, 1}, {0, 2}, {2, 0}},
      CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}, {0, 2}}));
  EXPECT_FALSE(
      llvm::errorToBool(mlir::validateTargetCompatibility(global, listed)));
  EXPECT_FALSE(
      llvm::errorToBool(mlir::validateTargetCompatibility(listed, global)));
  const auto line = makeEnvironment(
      {}, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}));
  EXPECT_TRUE(
      llvm::errorToBool(mlir::validateTargetCompatibility(global, line)));
}

TEST(CompilerQDMIAdapterTest, SubmissionQueriesOnlyTheRequiredMetadata) {
  const auto device = openTwoQubitDdsimDevice();
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_device_property)*
      queryDevice = nullptr;
  static thread_local decltype(QDMI_device_session_query_site_property)*
      querySite = nullptr;
  static thread_local decltype(qdmi::DeviceAPI::
                                   device_session_query_operation_property)
      queryOperation;
  queryOperation = api->device_session_query_operation_property;
  static thread_local size_t siteLists = 0;
  static thread_local size_t calibrationQueries = 0;
  queryDevice = api->device_session_query_device_property;
  const auto restore = llvm::scope_exit([&] {
    api->device_session_query_device_property = queryDevice;
    api->device_session_query_site_property = querySite;
    api->device_session_query_operation_property = queryOperation;
  });
  api->device_session_query_operation_property =
      [](QDMI_Device_Session session, QDMI_Operation operation, size_t numSites,
         const QDMI_Site* sites, size_t numParams, const double* params,
         QDMI_Operation_Property property, size_t size, void* value,
         size_t* sizeRet) {
        calibrationQueries += property == QDMI_OPERATION_PROPERTY_SITES ||
                              property == QDMI_OPERATION_PROPERTY_FIDELITY ||
                              property == QDMI_OPERATION_PROPERTY_DURATION;
        return queryOperation(session, operation, numSites, sites, numParams,
                              params, property, size, value, sizeRet);
      };
  querySite = api->device_session_query_site_property;
  api->device_session_query_device_property =
      [](QDMI_Device_Session session, QDMI_Device_Property property,
         size_t size, void* value, size_t* sizeRet) {
        EXPECT_NE(property, QDMI_DEVICE_PROPERTY_COUPLINGMAP);
        siteLists += property == QDMI_DEVICE_PROPERTY_SITES && value != nullptr;
        return queryDevice(session, property, size, value, sizeRet);
      };
  api->device_session_query_site_property =
      [](QDMI_Device_Session session, QDMI_Site site,
         QDMI_Site_Property property, size_t size, void* value,
         size_t* sizeRet) {
        calibrationQueries += property == QDMI_SITE_PROPERTY_NAME ||
                              property == QDMI_SITE_PROPERTY_T1 ||
                              property == QDMI_SITE_PROPERTY_T2;
        return querySite(session, site, property, size, value, sizeRet);
      };
  constexpr auto source = "OPENQASM 3.1; qubit q; bit c = measure q;";
  const auto compiled = llvm::cantFail(
      mlir::compileProgram(mlir::OpenQASMProgram(source), device));
  siteLists = calibrationQueries = 0;
  const auto destination = llvm::cantFail(
      mlir::prepareProgramSubmission(device, {&compiled, &compiled}));
  EXPECT_EQ(siteLists, 1);
  EXPECT_EQ(calibrationQueries, 0);
  siteLists = calibrationQueries = 0;
  auto prepared = llvm::cantFail(
      mlir::trySubmitPrograms(device, {&compiled}, {.shots = 4}, &destination));
  EXPECT_EQ(siteLists, 0);
  EXPECT_EQ(calibrationQueries, 0);
  ASSERT_TRUE(prepared);
  ASSERT_TRUE(llvm::cantFail(prepared->wait()));
  EXPECT_EQ(llvm::cantFail(prepared->getCounts()).at("0"), 4);

  siteLists = calibrationQueries = 0;
  auto job =
      llvm::cantFail(mlir::submitProgram(device, compiled, {.shots = 4}));
  EXPECT_EQ(siteLists, 1);
  EXPECT_EQ(calibrationQueries, 0);
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(llvm::cantFail(job.getCounts()).at("0"), 4);

  siteLists = calibrationQueries = 0;
  auto sourceJob = llvm::cantFail(
      mlir::submitProgram(device, mlir::OpenQASMProgram(source), {.shots = 4}));
  EXPECT_EQ(siteLists, 1);
  EXPECT_GT(calibrationQueries, 0);
  ASSERT_TRUE(llvm::cantFail(sourceJob.wait()));
  EXPECT_EQ(llvm::cantFail(sourceJob.getCounts()).at("0"), 4);
}

TEST(CompilerQDMIAdapterTest, NativeOpenQASMDeclaresStandardGates) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      1, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("rx", 1, 1)),
      })));
  auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; rx(0.3) $0;"));
  auto compiled = mlir::CompiledProgram::serialize(
      std::move(program),
      mlir::TargetEnvironment(
          target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                      QDMI_PROGRAM_FORMAT_QASM3))));
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_TRUE(mlir::openqasm::frontend::analyzeOpenQASM(
      compiled->payload(), mlir::openqasm::frontend::GatePolicy::Strict));
}

TEST(CompilerQDMIAdapterTest, RejectsInvalidNativeOpenQASMNames) {
  struct Case {
    const char* reported = "x";
    const char* canonical;
    size_t arity;
    const char* declaration;
    const char* call;
  };
  for (const auto& test : {
           Case{
               .canonical = "y",
               .arity = 1,
               .declaration = "",
               .call = "qc.y %q0 : !qc.qubit",
           },
           Case{
               .canonical = "y",
               .arity = 1,
               .declaration = "func.func private @y(!qc.qubit)",
               .call = "func.call @y(%q0) : (!qc.qubit) -> ()",
           },
           Case{
               .reported = "pulse-with-dash",
               .canonical = "x",
               .arity = 1,
               .declaration = "func.func private @x(!qc.qubit)",
               .call = "func.call @x(%q0) : (!qc.qubit) -> ()",
           },
           Case{
               .canonical = "x",
               .arity = 2,
               .declaration = "func.func private @X(!qc.qubit, !qc.qubit)",
               .call = "func.call @X(%q0, %q1) : (!qc.qubit, !qc.qubit) -> ()",
           },
       }) {
    SCOPED_TRACE(test.call);
    const auto target = llvm::cantFail(CompilerTarget::create(
        2, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(CompilerTarget::OperationCapability::create(
                test.reported, test.arity, 0, {}, std::nullopt, std::nullopt,
                {}, test.canonical)),
        })));
    auto program = llvm::cantFail(mlir::QCProgram::fromMLIRString(
        llvm::formatv("module {{ {0} func.func @main() attributes "
                      "{{mqt.entry_point} {{ %q0 = qc.static 0 : !qc.qubit "
                      "%q1 = qc.static 1 : !qc.qubit {1} return } }",
                      test.declaration, test.call)
            .str()));
    auto compiled = mlir::CompiledProgram::serialize(
        std::move(program),
        mlir::TargetEnvironment(
            target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                        QDMI_PROGRAM_FORMAT_QASM3))));
    EXPECT_FALSE(static_cast<bool>(compiled));
    llvm::consumeError(compiled.takeError());
  }
}

TEST(CompilerQDMIAdapterTest, EmitsOnlyAdvertisedNativeNames) {
  for (const auto& [single, entangler] : {
           std::pair{"u", "cnot"},
           std::pair{"u3", "cnot"},
           std::pair{"r", "cz"},
           std::pair{"U", "cnot"},
       }) {
    const auto target = llvm::cantFail(CompilerTarget::create(
        2, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(CompilerTarget::OperationCapability::create(
                single, 1, std::string_view(single) == "r" ? 2 : 3)),
            llvm::cantFail(
                CompilerTarget::OperationCapability::create(entangler, 2, 0)),
            llvm::cantFail(
                CompilerTarget::OperationCapability::create("measure", 1, 0)),
        })));
    for (const auto format : {
             QDMI_PROGRAM_FORMAT_QASM3,
             QDMI_PROGRAM_FORMAT_QIRBASESTRING,
             QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
         }) {
      const mlir::TargetEnvironment environment(
          target,
          llvm::cantFail(mlir::payloadSpecificationForProgramFormat(format)));
      auto compiled = mlir::CompiledProgram::compile(
          mlir::OpenQASMProgram("OPENQASM 3; include \"stdgates.inc\"; "
                                "qubit[2] q; h q[0]; cx q[0], q[1]; "
                                "bit[2] c = measure q;"),
          environment);
      if (format == QDMI_PROGRAM_FORMAT_QASM3 &&
          (std::string_view(single) == "U" ||
           std::string_view(single) == "u3")) {
        ASSERT_FALSE(static_cast<bool>(compiled));
        llvm::consumeError(compiled.takeError());
        continue;
      }
      MQT_ASSERT_SUCCESS(compiled);
      const auto& payload = compiled->payload();
      if (format == QDMI_PROGRAM_FORMAT_QASM3) {
        EXPECT_NE(payload.find(std::string(single) + "("), std::string::npos);
        EXPECT_NE(payload.find(std::string(entangler) + " $"),
                  std::string::npos);
        EXPECT_EQ(payload.find("gate "), std::string::npos);
        EXPECT_NE(payload.find("include \"stdgates.inc\";"), std::string::npos);
        EXPECT_EQ(payload.find("gphase"), std::string::npos);
      } else {
        EXPECT_NE(
            payload.find(std::string("__quantum__qis__") + single + "__body"),
            std::string::npos);
        EXPECT_NE(payload.find(std::string("__quantum__qis__") + entangler +
                               "__body"),
                  std::string::npos);
        EXPECT_NE(payload.find("__quantum__qis__measure__body"),
                  std::string::npos);
        EXPECT_EQ(payload.find("__quantum__qis__mz__body"), std::string::npos);
      }
    }
  }
  for (const auto* name : {"u2", "cu3"}) {
    const bool controlled = std::string_view(name) == "cu3";
    const std::string gate =
        controlled ? "qc.ctrl(%q0) targets(%t = %q1) { "
                     "qc.u(%theta, %phi, %lambda) %t : !qc.qubit qc.yield } "
                     ": {!qc.qubit}, {!qc.qubit}"
                   : "qc.u2(%phi, %lambda) %q0 : !qc.qubit";
    auto program = mlir::QCProgram::fromMLIRString(
        "module { func.func @main() attributes {mqt.entry_point} { "
        "%q0 = qc.static 0 : !qc.qubit "
        "%q1 = qc.static 1 : !qc.qubit "
        "%theta = arith.constant 0.37 : f64 "
        "%phi = arith.constant -0.42 : f64 "
        "%lambda = arith.constant 0.19 : f64 " +
        gate + " return } }");
    MQT_ASSERT_SUCCESS(program);
    const auto target = llvm::cantFail(CompilerTarget::create(
        2, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(CompilerTarget::OperationCapability::create(
                name, controlled ? 2 : 1, controlled ? 3 : 2, {}, std::nullopt,
                std::nullopt, {})),
        })));
    mlir::attachTargetEnvironment(
        program->module(),
        mlir::TargetEnvironment(
            target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                        QDMI_PROGRAM_FORMAT_QIRBASESTRING))));
    if (controlled) {
      EXPECT_TRUE(mlir::succeeded(program->copy().intoOpenQASM3()));
    } else {
      EXPECT_TRUE(mlir::failed(program->copy().intoOpenQASM3()));
    }
    auto qir = std::move(*program).intoQIR(mlir::QIRProfile::Base);
    ASSERT_TRUE(mlir::succeeded(qir));
    auto text = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(mlir::succeeded(text));
    EXPECT_NE(text->find(std::string("__quantum__qis__") + name + "__body"),
              std::string::npos);
  }
  for (const auto theta : {0.0, std::numbers::pi / 2}) {
    auto program = mlir::QCProgram::fromMLIRString(
        "module { func.func @main() attributes {mqt.entry_point} { "
        "%q = qc.static 0 : !qc.qubit "
        "%phi = arith.constant -0.42 : f64 "
        "%lambda = arith.constant 0.19 : f64 "
        "qc.u2(%phi, %lambda) %q : !qc.qubit return } }");
    MQT_ASSERT_SUCCESS(program);
    const auto target = llvm::cantFail(CompilerTarget::create(
        1, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(CompilerTarget::OperationCapability::create(
                "u", 1, 3, {}, std::nullopt, std::nullopt,
                {theta, std::nullopt, std::nullopt})),
        })));
    mlir::attachTargetEnvironment(
        program->module(),
        mlir::TargetEnvironment(
            target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                        QDMI_PROGRAM_FORMAT_QASM3))));
    EXPECT_EQ(mlir::succeeded(std::move(*program).intoOpenQASM3()),
              theta != 0.0);
  }
}

TEST(CompilerQDMIAdapterTest, ExecutesNativeAliasPayloadsOnDDSIM) {
  using Capability = CompilerTarget::OperationCapability;
  const auto device = openTwoQubitDdsimDevice();
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("gpi", 1, 1)),
          llvm::cantFail(Capability::create("gpi2", 1, 1)),
          llvm::cantFail(Capability::create("zz", 2, 1)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  for (const auto format : {
           QDMI_PROGRAM_FORMAT_QASM3,
           QDMI_PROGRAM_FORMAT_QIRBASESTRING,
           QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
       }) {
    SCOPED_TRACE(format);
    auto compiled = mlir::CompiledProgram::compile(
        mlir::OpenQASMProgram("OPENQASM 3; include \"stdgates.inc\"; "
                              "qubit[2] q; x q[0]; cx q[0], q[1]; "
                              "bit[2] c = measure q;"),
        mlir::TargetEnvironment(
            target, llvm::cantFail(
                        mlir::payloadSpecificationForProgramFormat(format))));
    MQT_ASSERT_SUCCESS(compiled);
    const auto& payload = compiled->payload();
    EXPECT_NE(payload.find("gpi"), std::string::npos);
    EXPECT_NE(payload.find("zz"), std::string::npos);
    auto job = llvm::cantFail(device.submitJob(payload, format, {.shots = 8}));
    ASSERT_TRUE(llvm::cantFail(job.wait()));
    EXPECT_EQ(llvm::cantFail(job.getShots()),
              std::vector<std::string>(8, "11"));
  }
}

TEST(CompilerQDMIAdapterTest, NativeOpenQASM2RoundTripsOnDDSIM) {
  const auto device = openTwoQubitDdsimDevice();
  constexpr auto format = QDMI_PROGRAM_FORMAT_QASM2;
  constexpr size_t shots = 5;
  const auto submit = [&](const std::string& payload) {
    auto job =
        llvm::cantFail(device.submitJob(payload, format, {.shots = shots}));
    EXPECT_TRUE(llvm::cantFail(job.wait()));
    return job;
  };
  for (const auto& [gates, expected] : {
           std::pair{"h q[0]; x q[1]; cp(pi/2) q[1], q[0]; "
                     "cp(pi/2) q[1], q[0]; x q[1]; h q[0];",
                     "01"},
           // Undo the relative phase of controlled Rx(pi).
           std::pair{"h q[0]; crx(pi) q[0], q[1]; "
                     "barrier q; cx q[0], q[1]; s q[0]; h q[0];",
                     "00"},
       }) {
    SCOPED_TRACE(gates);
    auto source = mlir::OpenQASMProgram(
        std::string{"OPENQASM 3; include \"stdgates.inc\"; qubit[2] q; "
                    "bit[2] c; "} +
        gates + " c = measure q;");
    auto compiled = mlir::compileProgram(source, device, format);
    MQT_ASSERT_SUCCESS(compiled);
    const auto job = submit(compiled->payload());
    ASSERT_EQ(llvm::cantFail(job.check()), QDMI_JOB_STATUS_DONE);
    EXPECT_EQ(
        llvm::cantFail(mlir::decodeCounts(llvm::cantFail(job.getCounts()), 2,
                                          shots, compiled->resultLayout())),
        (std::map<std::string, size_t>{{expected, shots}}));
  }

  // The declared CS must resolve independently of the shadowed base name.
  const auto controlledS =
      submit("OPENQASM 2.0; opaque s(theta) a; opaque cs a,b; "
             "qreg q[2]; creg c[2]; x q[0]; h q[1]; cs q[0],q[1]; "
             "sdg q[1]; h q[1]; measure q -> c;");
  ASSERT_EQ(llvm::cantFail(controlledS.check()), QDMI_JOB_STATUS_DONE);
  EXPECT_EQ(llvm::cantFail(controlledS.getCounts()),
            (std::map<std::string, size_t>{{"01", shots}}));

  // Prepare |01> with the pulses, then interfere sqrt_iSWAP's +i amplitude.
  const auto native =
      submit("OPENQASM 2.0; opaque i a; opaque gpi(t) a; opaque gpi2(t) a; "
             "opaque sqrt_iswap a,b; qreg q[2]; creg c[2]; "
             "h q[0]; gpi(pi/4) q[0]; i q[0]; s q[0]; h q[0]; "
             "gpi2(pi/2) q[1]; h q[1]; sqrt_iswap q[0],q[1]; "
             "sdg q[1]; cx q[0],q[1]; h q[0]; measure q -> c;");
  ASSERT_EQ(llvm::cantFail(native.check()), QDMI_JOB_STATUS_DONE);
  EXPECT_EQ(llvm::cantFail(native.getCounts()),
            (std::map<std::string, size_t>{{"10", shots}}));

  // A known but unadvertised name and a wrong signature must both fail.
  for (const auto* gate : {
           "opaque iswapdg a,b; iswapdg q[0],q[1];",
           "opaque cp(t) a; cp(pi) q[0];",
       }) {
    SCOPED_TRACE(gate);
    const auto job =
        submit(std::string{"OPENQASM 2.0; qreg q[2]; creg c[2]; "} + gate +
               " measure q -> c;");
    EXPECT_EQ(llvm::cantFail(job.check()), QDMI_JOB_STATUS_FAILED);
  }
}

TEST(CompilerQDMIAdapterTest, NativeAliasDevicesUseTheirOwnSignatures) {
  const auto target = llvm::cantFail(
      mlir::compilerTargetFromDevice(openScDevice("native-alias-sc.json")));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->singleQubit,
            CompilerTarget::SingleQubitBasis::GPI);
  ASSERT_TRUE(target.synthesisBasis()->entangler);
  EXPECT_EQ(target.synthesisBasis()->entangler->gate,
            CompilerTarget::GateKind::SQRTISWAP);
  // Moving the excitation with sqrt_iswap twice lets gpi complete "11".
  constexpr std::string_view opaque = R"mlir(module {
    func.func private @gpi(f64, !qc.qubit)
    func.func private @sqrt_iswap(!qc.qubit, !qc.qubit)
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %phi = arith.constant 0.0 : f64
      %q0 = qc.static 0 : !qc.qubit
      %q1 = qc.static 1 : !qc.qubit
      func.call @gpi(%phi, %q0) : (f64, !qc.qubit) -> ()
      func.call @sqrt_iswap(%q0, %q1) : (!qc.qubit, !qc.qubit) -> ()
      func.call @sqrt_iswap(%q0, %q1) : (!qc.qubit, !qc.qubit) -> ()
      func.call @gpi(%phi, %q0) : (f64, !qc.qubit) -> ()
      %bits = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<2>
      %m0 = qc.measure %q0 : !qc.qubit -> i1
      %m1 = qc.measure %q1 : !qc.qubit -> i1
      cbit.store %m0, %bits[%zero] : !cbit.reg<2>
      cbit.store %m1, %bits[%one] : !cbit.reg<2>
      return %bits : !cbit.reg<2>
    }
  })mlir";
  const auto device = openTwoQubitDdsimDevice();
  for (const auto format : {
           QDMI_PROGRAM_FORMAT_QASM2,
           QDMI_PROGRAM_FORMAT_QASM3,
           QDMI_PROGRAM_FORMAT_QIRBASESTRING,
           QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
       }) {
    SCOPED_TRACE(format);
    const mlir::TargetEnvironment environment(
        target,
        llvm::cantFail(mlir::payloadSpecificationForProgramFormat(format)));
    auto synthesized = mlir::CompiledProgram::compile(
        mlir::OpenQASMProgram("OPENQASM 3; include \"stdgates.inc\"; "
                              "qubit[2] q; x q[0]; cx q[0], q[1]; "
                              "bit[2] c = measure q;"),
        environment);
    MQT_ASSERT_SUCCESS(synthesized);
    auto program = mlir::QCProgram::fromMLIRString(opaque);
    MQT_ASSERT_SUCCESS(program);
    auto external =
        mlir::CompiledProgram::serialize(std::move(*program), environment);
    MQT_ASSERT_SUCCESS(external);
    for (const auto* compiled : {&*synthesized, &*external}) {
      const auto& payload = compiled->payload();
      if (format == QDMI_PROGRAM_FORMAT_QASM2) {
        EXPECT_NE(payload.find("opaque gpi(p0) q0;"), std::string::npos);
        EXPECT_NE(payload.find("opaque sqrt_iswap q0, q1;"), std::string::npos);
      } else if (format == QDMI_PROGRAM_FORMAT_QASM3) {
        EXPECT_NE(payload.find("gpi("), std::string::npos);
        EXPECT_NE(payload.find("sqrt_iswap $"), std::string::npos);
      } else {
        // QIR declares each native gate with the device's signature.
        EXPECT_NE(payload.find("declare void @__quantum__qis__gpi__body("
                               "double, ptr)"),
                  std::string::npos);
        EXPECT_NE(payload.find("declare void @__quantum__qis__sqrt_iswap__"
                               "body(ptr, ptr)"),
                  std::string::npos);
      }
      auto job =
          llvm::cantFail(device.submitJob(payload, format, {.shots = 8}));
      ASSERT_TRUE(llvm::cantFail(job.wait()));
      EXPECT_EQ(llvm::cantFail(job.getShots()),
                std::vector<std::string>(8, "11"));
    }
  }
}

TEST(CompilerQDMIAdapterTest, ExecutesControlledGlobalPhaseOnDDSIM) {
  const auto device = openTwoQubitDdsimDevice();
  const mlir::OpenQASMProgram source(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[2] q; h q[0]; h q[1]; "
      "gphase(pi/2); ctrl(2) @ gphase(pi) q[0], q[1];");
  for (const auto format : {
           QDMI_PROGRAM_FORMAT_QASM3,
           QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
       }) {
    SCOPED_TRACE(format);
    auto compiled = mlir::compileProgram(source, device, format);
    MQT_ASSERT_SUCCESS(compiled);
    auto job = llvm::cantFail(
        device.submitJob(compiled->payload(), format, {.shots = 0}));
    ASSERT_TRUE(llvm::cantFail(job.wait()));
    const auto state = llvm::cantFail(job.getDenseStateVector());
    ASSERT_EQ(state.size(), 4U);
    for (size_t i = 0; i < state.size(); ++i) {
      const std::complex<double> expected{0., i == 3 ? -0.5 : 0.5};
      EXPECT_NEAR(std::abs(state[i] - expected), 0., 1e-12) << i;
    }
  }
}

TEST(CompilerQDMIAdapterTest, NativeAliasQIRPreservesGlobalPhase) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      1, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("gpi", 1, 1)),
          llvm::cantFail(Capability::create("gpi2", 1, 1)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  auto compiled = mlir::CompiledProgram::compile(
      // The square is exactly X, including the phase from the inlined gate.
      mlir::OpenQASMProgram("OPENQASM 3; include \"stdgates.inc\"; "
                            "gate root q { gphase(pi/4); rx(pi/2) q; } qubit "
                            "q; pow(2) @ root q;"),
      mlir::TargetEnvironment(
          target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                      QDMI_PROGRAM_FORMAT_QIRBASESTRING))));
  MQT_ASSERT_SUCCESS(compiled);
  ASSERT_NE(compiled->payload().find("__quantum__qis__gpi__body"),
            std::string::npos);
  auto job = llvm::cantFail(openTwoQubitDdsimDevice().submitJob(
      compiled->payload(), QDMI_PROGRAM_FORMAT_QIRBASESTRING, {.shots = 0}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  const auto state = llvm::cantFail(job.getDenseStateVector());
  ASSERT_EQ(state.size(), 2U);
  EXPECT_NEAR(std::abs(state[0]), 0., 1e-12);
  EXPECT_NEAR(std::abs(state[1] - 1.), 0., 1e-12);
}

TEST(CompilerQDMIAdapterTest, RejectsScalarQIROutputs) {
  const auto device = openTwoQubitDdsimDevice();
  for (const auto value : {0, 7}) {
    SCOPED_TRACE(value);
    auto scalar = mlir::QCProgram::fromMLIRString(
        "module { func.func @main() -> i64 attributes {mqt.entry_point} { "
        "%value = arith.constant " +
        std::to_string(value) + " : i64 return %value : i64 } }");
    MQT_ASSERT_SUCCESS(scalar);
    auto compiled = mlir::compileProgram(scalar->copy(), device,
                                         QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING);
    ASSERT_FALSE(static_cast<bool>(compiled));
    llvm::consumeError(compiled.takeError());
    for (const auto profile :
         {mlir::QIRProfile::Base, mlir::QIRProfile::Adaptive}) {
      EXPECT_TRUE(mlir::failed(scalar->copy().intoQIR(profile)));
    }
  }
  for (const auto width : {32, 64}) {
    SCOPED_TRACE(width);
    const auto source = "OPENQASM 3; int[" + std::to_string(width) + "] k = 1;";
    auto qc = mlir::QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto qco = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(qco));
    auto rejected = mlir::compileProgram(qco->copy(), device,
                                         QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE);
    ASSERT_FALSE(static_cast<bool>(rejected));
    llvm::consumeError(rejected.takeError());
    auto portable = std::move(*qco).intoQC();
    ASSERT_TRUE(mlir::succeeded(portable));
    auto qir = std::move(*portable).intoQIR(mlir::QIRProfile::Adaptive);
    EXPECT_TRUE(mlir::failed(qir));
  }
}

TEST(CompilerQDMIAdapterTest, PreservesNativeGateNamesThroughExport) {
  auto program = mlir::QCProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %phase = arith.constant 0.25 : f64
      qc.gphase(%phase)
      %q0 = qc.static 0 : !qc.qubit
      %q1 = qc.static 1 : !qc.qubit
      %q2 = qc.static 2 : !qc.qubit
      qc.ctrl(%q0) targets(%t = %q1) { qc.x %t : !qc.qubit qc.yield }
        : {!qc.qubit}, {!qc.qubit}
      qc.ctrl(%q1) targets(%t = %q2) { qc.x %t : !qc.qubit qc.yield }
        : {!qc.qubit}, {!qc.qubit}
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(CompilerTarget::OperationCapability::create(
              "cnot", 2, 0,
              {
                  llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1})),
                  llvm::cantFail(CompilerTarget::SiteTuple::create({1, 2})),
              })),
      })));
  const mlir::TargetEnvironment environment(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QIRBASESTRING)));
  mlir::attachTargetEnvironment(program->module(), environment);
  auto qasm = program->copy().intoOpenQASM3();
  ASSERT_TRUE(mlir::succeeded(qasm));
  EXPECT_NE(qasm->source().find("cnot $0, $1;"), std::string::npos);
  EXPECT_NE(qasm->source().find("cnot $1, $2;"), std::string::npos);
  EXPECT_EQ(qasm->source().find("gphase("), std::string::npos);
  auto qir = std::move(*program).intoQIR(mlir::QIRProfile::Base);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto references =
      mlir::parseSourceString<mlir::ModuleOp>(R"mlir(module {
    llvm.func @__quantum__qis__retained__body()
    llvm.mlir.global external constant @qis_address() : !llvm.ptr {
      %address = llvm.mlir.addressof @__quantum__qis__retained__body : !llvm.ptr
      llvm.return %address : !llvm.ptr
    }
  })mlir",
                                              qir->module().getContext());
  ASSERT_TRUE(references);
  auto& operations = qir->module().getBody()->getOperations();
  operations.splice(operations.end(), references->getBody()->getOperations());
  for (int repeat = 0; repeat < 2; ++repeat) {
    ASSERT_TRUE(mlir::succeeded(qir->cleanup()));
    auto text = qir->copy().intoLLVMIR();
    ASSERT_TRUE(mlir::succeeded(text));
    EXPECT_EQ(text->find("__quantum__qis__gphase__body"), std::string::npos);
    EXPECT_EQ(text->find("call void @__quantum__qis__cx__body"),
              std::string::npos);
    EXPECT_NE(text->find("call void @__quantum__qis__cnot__body"),
              std::string::npos);
    EXPECT_NE(text->find("@qis_address = constant ptr "
                         "@__quantum__qis__retained__body"),
              std::string::npos);
    EXPECT_NE(text->find("declare void @__quantum__qis__retained__body()"),
              std::string::npos);
    EXPECT_NE(text->find("\"required_num_qubits\"=\"3\""), std::string::npos);
  }
  auto local =
      mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    module {
      llvm.func @__quantum__qis__cnot__body(%c: !llvm.ptr, %t: !llvm.ptr) {
        llvm.return
      }
    })mlir",
                                              qir->module().getContext());
  ASSERT_TRUE(local);
  operations.splice(operations.end(), local->getBody()->getOperations());
  EXPECT_TRUE(mlir::failed(qir->copy().intoLLVMIR()));
  qir->module().walk([](mlir::Operation* op) {
    op->removeAttr(mlir::qir::QIR_NATIVE_NAME_ATTR);
  });
  EXPECT_TRUE(mlir::failed(qir->copy().intoLLVMIR()));
}

TEST(CompilerQDMIAdapterTest, ValidatesOpaqueQIRGatesAgainstNativeSites) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      8, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(CompilerTarget::OperationCapability::create(
              "hop", 2, 1,
              {llvm::cantFail(CompilerTarget::SiteTuple::create({7, 2}))})),
      })));
  for (auto profile : {mlir::QIRProfile::Base, mlir::QIRProfile::Adaptive}) {
    for (const bool reversed : {false, true}) {
      auto program = mlir::QCProgram::fromMLIRString(
          llvm::formatv(R"mlir(
module {{
  func.func private @gate(f64, !qc.qubit, !qc.qubit) attributes {{mqt.source_name = "hop"}
  func.func @main() attributes {{mqt.entry_point} {{
    %q = qc.static {0} : !qc.qubit
    %r = qc.static {1} : !qc.qubit
    %angle = arith.constant 0.25 : f64
    func.call @gate(%angle, %q, %r) : (f64, !qc.qubit, !qc.qubit) -> ()
    return
  }
})mlir",
                        reversed ? 2 : 7, reversed ? 7 : 2)
              .str());
      MQT_ASSERT_SUCCESS(program);
      mlir::attachTargetEnvironment(
          program->module(),
          mlir::TargetEnvironment(
              target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                          profile == mlir::QIRProfile::Base
                              ? QDMI_PROGRAM_FORMAT_QIRBASESTRING
                              : QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING))));
      const auto context = program->context();
      mlir::ScopedDiagnosticHandler handler(context.get(),
                                            [](mlir::Diagnostic&) {});
      auto qir = std::move(*program).intoQIR(profile);
      if (reversed) {
        EXPECT_TRUE(mlir::failed(qir));
      } else {
        ASSERT_TRUE(mlir::succeeded(qir));
        auto text = std::move(*qir).intoLLVMIR();
        ASSERT_TRUE(mlir::succeeded(text));
        EXPECT_NE(text->find("@__quantum__qis__hop__body(double"),
                  std::string::npos);
        EXPECT_NE(text->find("i64 7 to ptr"), std::string::npos);
      }
    }
  }
}

TEST(CompilerQDMIAdapterTest, RejectsGateSetsForExecutablePrograms) {
  const auto target = llvm::cantFail(CompilerTarget::forGateSet(
      CompilerTarget::NativeOperations::unrestricted()));
  const mlir::TargetEnvironment environment(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QASM3)));
  auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit q; x q;"));
  for (const bool compile : {false, true}) {
    auto result =
        compile ? mlir::CompiledProgram::compile(program.copy(), environment)
                : mlir::CompiledProgram::serialize(program.copy(), environment);
    ASSERT_FALSE(result);
    EXPECT_NE(
        llvm::toString(result.takeError()).find("require a device target"),
        std::string::npos);
  }
}

TEST(CompilerQDMIAdapterTest, SerializesNativeProgramsInExecutableFormats) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; bit[1] c; x $0; "
      "c[0] = measure $0;"));
  for (const auto format : {
           QDMI_PROGRAM_FORMAT_QASM3,
           QDMI_PROGRAM_FORMAT_QASM2,
           QDMI_PROGRAM_FORMAT_QIRBASESTRING,
           QDMI_PROGRAM_FORMAT_QIRBASEMODULE,
           QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
           QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE,
       }) {
    const mlir::TargetEnvironment environment(
        target,
        llvm::cantFail(mlir::payloadSpecificationForProgramFormat(format)));
    auto compiled =
        mlir::CompiledProgram::serialize(program.copy(), environment);
    MQT_ASSERT_SUCCESS(compiled);
    EXPECT_EQ(compiled->programFormat(), format);
    EXPECT_FALSE(compiled->payload().empty());
  }
  const mlir::TargetEnvironment iqmEnvironment(
      llvm::cantFail(CompilerTarget::create(
          "IQM", {llvm::cantFail(CompilerTarget::Site::create(0, "QB1"))},
          CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::unrestricted())),
      llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
          QDMI_PROGRAM_FORMAT_IQMJSON)));
  auto nativeIqm = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; bit[2] c; gphase(0.7); c[1] = measure $0; c[0] = measure "
      "$0;"));
  auto iqmPayload =
      mlir::CompiledProgram::serialize(std::move(nativeIqm), iqmEnvironment);
  MQT_ASSERT_SUCCESS(iqmPayload);
  ASSERT_TRUE(iqmPayload->resultLayout());
  EXPECT_EQ(llvm::cantFail(iqmPayload->resultLayout()->decodeBits("1")), "11");
  const auto json = llvm::cantFail(llvm::json::parse(iqmPayload->payload()));
  EXPECT_EQ(json.getAsObject()->getArray("instructions")->size(), 1);
  const mlir::TargetEnvironment qasm(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QASM3)));
  auto normalized = mlir::CompiledProgram::compile(program.copy(), qasm);
  MQT_ASSERT_SUCCESS(normalized);
  EXPECT_NE(normalized->payload().find("$0"), std::string::npos);
}

TEST(CompilerQDMIAdapterTest, ReconstructsTerminalReceiverReadout) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("x", 1, 0)),
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("measure", 1, 0)),
      })));
  const mlir::TargetEnvironment environment(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QASM3)));
  const auto context = mlir::createCompilerContext();
  mlir::qc::QCProgramBuilder builder(context.get());
  builder.initialize();
  auto q0 = builder.staticQubit(0);
  auto q1 = builder.staticQubit(1);
  auto q2 = builder.staticQubit(2);
  auto zebra = builder.allocClassicalBitRegister(4, "zebra");
  auto a = builder.allocClassicalBitRegister(1, "a");
  builder.x(q0).x(q2);
  builder.measure(q2, zebra, 2);
  builder.measure(q2, zebra, 0);
  builder.measure(q2, zebra, 3);
  builder.measure(q1, zebra, 3);
  builder.measure(q2, a, 0);
  auto program =
      mlir::QCProgram::fromModule(context, builder.finalize({zebra, a}));
  ASSERT_TRUE(mlir::succeeded(program));
  auto compiled =
      mlir::CompiledProgram::serialize(program->copy(), environment);
  MQT_ASSERT_SUCCESS(compiled);
  ASSERT_TRUE(compiled->resultLayout());
  const auto& layout = *compiled->resultLayout();
  EXPECT_EQ(layout.rawWidth, 2);
  EXPECT_EQ(layout.bits.size(), 5);
  EXPECT_EQ(llvm::cantFail(layout.decodeBits("10")), "10101");
  EXPECT_EQ(compiled->resultWidth(), 5);
  EXPECT_EQ(compiled->payload().find("output "), std::string::npos);
  EXPECT_EQ(compiled->payload().find("= \""), std::string::npos);
  EXPECT_NE(compiled->payload().find("x $2;"), std::string::npos);
  const auto device = llvm::cantFail(qdmi::openDDSIMDevice(3));
  auto job = llvm::cantFail(device.submitJob(
      compiled->payload(), QDMI_PROGRAM_FORMAT_QASM3, {.shots = 8}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  for (const auto& shot : llvm::cantFail(job.getShots())) {
    EXPECT_EQ(llvm::cantFail(layout.decodeBits(shot)), "10101");
  }
}

TEST(CompilerQDMIAdapterTest, DecodesReadoutInHelpers) {
  const auto device = openTwoQubitDdsimDevice();
  for (const auto format :
       {QDMI_PROGRAM_FORMAT_QASM2, QDMI_PROGRAM_FORMAT_QIRBASESTRING}) {
    SCOPED_TRACE(format);
    auto program = mlir::QCProgram::fromMLIRString(R"mlir(module {
      func.func private @read(%q: !qc.qubit) -> i1 {
        %bit = qc.measure %q : !qc.qubit -> i1
        return %bit : i1
      }
      func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %q0 = qc.static 0 : !qc.qubit
        %q1 = qc.static 1 : !qc.qubit
        %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<3>
        qc.x %q1 : !qc.qubit
        %first = func.call @read(%q1) : (!qc.qubit) -> i1
        cbit.store %first, %bits[%zero] : !cbit.reg<3>
        %second = qc.measure %q0 : !qc.qubit -> i1
        cbit.store %second, %bits[%one] : !cbit.reg<3>
        return %bits : !cbit.reg<3>
      }
    })mlir");
    MQT_ASSERT_SUCCESS(program);
    auto compiled =
        mlir::CompiledProgram::serialize(std::move(*program), device, format);
    MQT_ASSERT_SUCCESS(compiled);
    EXPECT_EQ(compiled->resultWidth(), 3);
    ASSERT_TRUE(compiled->resultLayout());
    auto job = llvm::cantFail(
        device.submitJob(compiled->payload(), format, {.shots = 1}));
    ASSERT_TRUE(llvm::cantFail(job.wait()));
    const auto& layout = *compiled->resultLayout();
    const auto shots = llvm::cantFail(job.getShots());
    ASSERT_EQ(shots.size(), 1U);
    EXPECT_EQ(llvm::cantFail(layout.decodeBits(shots.front())), "001");
  }
}

TEST(CompilerQDMIAdapterTest, PreservesKnownZeroOutputsWithoutMeasurements) {
  const auto device = openTwoQubitDdsimDevice();
  for (const auto format :
       {QDMI_PROGRAM_FORMAT_QASM3, QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING}) {
    SCOPED_TRACE(format);
    auto program =
        llvm::cantFail(mlir::QCProgram::fromMLIRString(R"mlir(module {
      func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
        %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
        %q = qc.static 0 : !qc.qubit
        qc.x %q : !qc.qubit
        return %c : !cbit.reg<2>
      }
    })mlir"));
    auto compiled =
        mlir::CompiledProgram::serialize(std::move(program), device, format);
    MQT_ASSERT_SUCCESS(compiled);
    EXPECT_EQ(compiled->resultWidth(), 2);
    EXPECT_FALSE(compiled->resultLayout());
    auto job = llvm::cantFail(
        device.submitJob(compiled->payload(), format, {.shots = 3}));
    ASSERT_TRUE(llvm::cantFail(job.wait()));
    const auto shots = llvm::cantFail(job.getShots());
    EXPECT_EQ(shots, std::vector<std::string>(3, "00"));
  }
}

TEST(CompilerQDMIAdapterTest, DefaultSerializationPreservesDynamicReadout) {
  auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; bit[1] c; x $0; "
      "c[0] = measure $0; if (c[0]) { x $1; } "
      "reset $0; c[0] = measure $0; c[0] = measure $1;"));
  const auto device = openTwoQubitDdsimDevice();
  auto compiled = mlir::CompiledProgram::serialize(std::move(program), device,
                                                   QDMI_PROGRAM_FORMAT_QASM3);
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_FALSE(compiled->resultLayout());
  EXPECT_EQ(compiled->payload().find("if (true)"), std::string::npos);
  auto job = llvm::cantFail(device.submitJob(
      compiled->payload(), QDMI_PROGRAM_FORMAT_QASM3, {.shots = 8}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(llvm::cantFail(job.getShots()), std::vector<std::string>(8, "1"));
}

TEST(CompilerQDMIAdapterTest, SerializationHonorsPayloadControlFlow) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const auto full = llvm::cantFail(
      mlir::payloadSpecificationForProgramFormat(QDMI_PROGRAM_FORMAT_QASM3));
  const auto restricted =
      llvm::cantFail(mlir::PayloadSpecification::create(full.format()));
  auto input = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; bit[2] c; h $0; "
      "c[0] = measure $0; if (c[0]) { x $1; } c[1] = measure $1;"));
  auto rejected = mlir::CompiledProgram::serialize(
      input.copy(), mlir::TargetEnvironment(target, restricted));
  EXPECT_FALSE(static_cast<bool>(rejected));
  llvm::consumeError(rejected.takeError());
  auto accepted = mlir::CompiledProgram::serialize(
      std::move(input), mlir::TargetEnvironment(target, full));
  MQT_ASSERT_SUCCESS(accepted);
  EXPECT_EQ(accepted->payload().find("output "), std::string::npos);

  auto noOutput = llvm::cantFail(
      mlir::QCProgram::fromOpenQASMString("OPENQASM 3; qubit q; x q;"));
  auto rejectedScope = mlir::CompiledProgram::serialize(
      std::move(noOutput), mlir::TargetEnvironment(target, restricted));
  MQT_ASSERT_SUCCESS(rejectedScope);
  EXPECT_EQ(rejectedScope->payload().find("if (true)"), std::string::npos);

  auto nested = llvm::cantFail(mlir::QCProgram::fromMLIRString(R"mlir(
module {
  func.func private @helper(%c: i1, %q: !qc.qubit) {
    scf.if %c { qc.x %q : !qc.qubit }
    return
  }
  func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
    %zero = arith.constant 0 : index
    %q = qc.alloc : !qc.qubit
    %other = qc.alloc : !qc.qubit
    %c = qc.measure %q : !qc.qubit -> i1
    %r = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
    cbit.store %c, %r[%zero] : !cbit.reg<1>
    scf.if %c {
      %d = qc.measure %other : !qc.qubit -> i1
      func.call @helper(%d, %q) : (i1, !qc.qubit) -> ()
    }
    qc.dealloc %other : !qc.qubit
    qc.dealloc %q : !qc.qubit
    return %r : !cbit.reg<1>
  }
})mlir"));
  const auto bounded = llvm::cantFail(mlir::PayloadSpecification::create(
      full.format(), {
                         {
                             .id = "forward-branching",
                             .constraints =
                                 {
                                     {
                                         .id = "max-control-flow-nesting-depth",
                                         .value = 1,
                                     },
                                 },
                         },
                     }));
  auto singleBranch = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; bit c; c = measure $0; if (c) { x $1; }"));
  auto acceptedBranch = mlir::CompiledProgram::serialize(
      std::move(singleBranch), mlir::TargetEnvironment(target, bounded));
  MQT_ASSERT_SUCCESS(acceptedBranch);
  EXPECT_EQ(acceptedBranch->payload().find("if (true)"), std::string::npos);
  auto acceptedNested = mlir::CompiledProgram::serialize(
      nested.copy(), mlir::TargetEnvironment(target, full));
  MQT_ASSERT_SUCCESS(acceptedNested);
  auto rejectedNested = mlir::CompiledProgram::serialize(
      std::move(nested), mlir::TargetEnvironment(target, bounded));
  EXPECT_FALSE(static_cast<bool>(rejectedNested));
  llvm::consumeError(rejectedNested.takeError());
}

TEST(CompilerQDMIAdapterTest, RejectsNonNativeSerialization) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("x", 1, 0)),
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("measure", 1, 0)),
      })));
  const mlir::TargetEnvironment environment(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QASM3)));
  for (const auto* source : {
           "bit[1] c; h $0; c[0] = measure $0;",
           "bit[1] c; x $2; c[0] = measure $2;",
       }) {
    auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
        std::string("OPENQASM 3; include \"stdgates.inc\"; ") + source));
    auto compiled =
        mlir::CompiledProgram::serialize(std::move(program), environment);
    EXPECT_FALSE(static_cast<bool>(compiled));
    llvm::consumeError(compiled.takeError());
  }
}

TEST(CompilerQDMIAdapterTest, SchedulesReadoutWithoutChangingClassicalResults) {
  using namespace mlir;
  auto input = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; bit[2] a; bit[1] b; "
      "a[0] = measure $2; x $1; a[1] = measure $1; x $0; b[0] = measure $0;");
  MQT_ASSERT_SUCCESS(input);
  auto output =
      runDefaultPipeline(CompilerInput(std::move(*input)), ProgramFormat::QC);
  MQT_ASSERT_SUCCESS(output);
  auto& compiled = std::get<QCProgram>(*output);
  auto function = mlir::mqt::getEntryPoint(compiled.module());
  ASSERT_EQ(function.getNumResults(), 2U);
  bool measured = false;
  for (auto& operation : function.getBody().front()) {
    if (isa<mlir::qc::MeasureOp>(operation)) {
      measured = true;
    } else if (isa<mlir::qc::UnitaryOpInterface, mlir::qc::ResetOp>(
                   operation)) {
      EXPECT_FALSE(measured);
    }
  }
  EXPECT_TRUE(measured);
  auto restored = compiled.copy().intoQCO();
  ASSERT_TRUE(succeeded(restored));
  auto counts =
      qco::sample(mlir::mqt::getEntryPoint(restored->module()), 4, 42);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(*counts, (std::map<std::string, size_t>{{"110", 4}}));
}

TEST(CompilerQDMIAdapterTest, TerminalReadoutAllowsIndependentGates) {
  const mlir::TargetEnvironment environment(
      llvm::cantFail(CompilerTarget::create(
          2, CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::unrestricted())),
      llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
          QDMI_PROGRAM_FORMAT_QASM3)));
  const auto device = openTwoQubitDdsimDevice();
  for (const std::string_view operation : {"x", "reset", "flip", "barrier"}) {
    for (const auto site : {0, 1}) {
      SCOPED_TRACE(llvm::formatv("{0} on site {1}", operation, site).str());
      auto program = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
          llvm::formatv("OPENQASM 3; include \"stdgates.inc\"; "
                        "gate flip q {{ x q; } bit[2] c; x $0; x $1; "
                        "c[0] = measure $0; {0} ${1}; c[1] = measure $1;",
                        operation, site)
              .str()));
      auto compiled =
          mlir::CompiledProgram::serialize(std::move(program), environment);
      MQT_ASSERT_SUCCESS(compiled);
      if (operation == "barrier") {
        const auto barrier = compiled->payload().find("barrier ");
        const auto measurement = compiled->payload().find("measure $0;");
        ASSERT_NE(barrier, std::string::npos);
        ASSERT_NE(measurement, std::string::npos);
        EXPECT_EQ(measurement < barrier, site == 0);
        continue;
      }
      auto job = llvm::cantFail(device.submitJob(
          compiled->payload(), QDMI_PROGRAM_FORMAT_QASM3, {.shots = 8}));
      ASSERT_TRUE(llvm::cantFail(job.wait()));
      EXPECT_EQ(llvm::cantFail(job.getShots()),
                std::vector<std::string>(8, site == 0 ? "11" : "01"));
    }
  }
}

TEST(CompilerQDMIAdapterTest, PreservesClassicalWritesBeforeTerminalReadout) {
  const auto context = mlir::createCompilerContext();
  auto moduleOp = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(module {
    func.func private @write(%c: !cbit.reg<2>) {
      %true = arith.constant true
      %zero = arith.constant 0 : index
      cbit.store %true, %c[%zero] : !cbit.reg<2>
      return
    }
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %one = arith.constant 1 : index
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      func.call @write(%c) : (!cbit.reg<2>) -> ()
      %q = qc.static 0 : !qc.qubit
      %bit = qc.measure %q : !qc.qubit -> i1
      cbit.store %bit, %c[%one] : !cbit.reg<2>
      return %c : !cbit.reg<2>
    }
  })mlir",
                                                          context.get());
  ASSERT_TRUE(moduleOp);
  auto program = mlir::QCProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));
  const auto device = openTwoQubitDdsimDevice();
  auto compiled = mlir::CompiledProgram::serialize(std::move(*program), device,
                                                   QDMI_PROGRAM_FORMAT_QASM3);
  MQT_ASSERT_SUCCESS(compiled);
  auto job = llvm::cantFail(device.submitJob(
      compiled->payload(), QDMI_PROGRAM_FORMAT_QASM3, {.shots = 1}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(llvm::cantFail(job.getShots()), std::vector<std::string>{"01"});
}

TEST(CompilerQDMIAdapterTest, PreservesGeneralCallsAfterMeasurement) {
  const auto context = mlir::createCompilerContext();
  auto moduleOp = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(module {
    func.func private @flip(%unused: !qc.qubit) {
      %q = qc.static 0 : !qc.qubit
      qc.x %q : !qc.qubit
      return
    }
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %q = qc.static 0 : !qc.qubit
      %bit = qc.measure %q : !qc.qubit -> i1
      cbit.store %bit, %c[%zero] : !cbit.reg<1>
      %other = qc.static 1 : !qc.qubit
      func.call @flip(%other) : (!qc.qubit) -> ()
      return %c : !cbit.reg<1>
    }
  })mlir",
                                                          context.get());
  ASSERT_TRUE(moduleOp);
  auto program = mlir::QCProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));
  const auto device = openTwoQubitDdsimDevice();
  auto compiled = mlir::CompiledProgram::serialize(std::move(*program), device,
                                                   QDMI_PROGRAM_FORMAT_QASM3);
  MQT_ASSERT_SUCCESS(compiled);
  auto job = llvm::cantFail(device.submitJob(
      compiled->payload(), QDMI_PROGRAM_FORMAT_QASM3, {.shots = 8}));
  ASSERT_TRUE(llvm::cantFail(job.wait()));
  EXPECT_EQ(llvm::cantFail(job.getShots()), std::vector<std::string>(8, "0"));
}

TEST(CompilerQDMIAdapterTest, RejectsCapturedMeasurementFeedback) {
  const auto context = mlir::createCompilerContext();
  auto moduleOp = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(module {
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %angle0 = arith.constant 0.0 : f64
      %angle1 = arith.constant 3.141592653589793 : f64
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      %q0 = qc.static 0 : !qc.qubit
      %q1 = qc.static 1 : !qc.qubit
      %m = qc.measure %q0 : !qc.qubit -> i1
      cbit.store %m, %c[%zero] : !cbit.reg<2>
      qc.inv(%a = %q1) {
        %theta = arith.select %m, %angle1, %angle0 : f64
        qc.rz(%theta) %a : !qc.qubit
        qc.yield
      } : !qc.qubit
      %n = qc.measure %q1 : !qc.qubit -> i1
      cbit.store %n, %c[%one] : !cbit.reg<2>
      return %c : !cbit.reg<2>
    }
  })mlir",
                                                          context.get());
  ASSERT_TRUE(moduleOp);
  auto program = mlir::QCProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));
  const auto device = openTwoQubitDdsimDevice();
  auto compiled = mlir::CompiledProgram::serialize(std::move(*program), device,
                                                   QDMI_PROGRAM_FORMAT_QASM3);
  ASSERT_FALSE(static_cast<bool>(compiled));
  llvm::consumeError(compiled.takeError());
}

TEST(CompilerQDMIAdapterTest, ValidatesResultLayoutSamples) {
  const mlir::ResultLayout identity{2, {size_t{0}, size_t{1}}};
  EXPECT_TRUE(identity.isIdentity());
  EXPECT_EQ(llvm::cantFail(identity.decodeBits("10")), "10");
  EXPECT_EQ(llvm::cantFail(identity.decodeBits("10", mlir::Endianness::LSB)),
            "01");
  const mlir::ResultLayout layout{2, {size_t{1}, std::nullopt, size_t{1}}};
  EXPECT_FALSE(layout.isIdentity());
  EXPECT_EQ(llvm::cantFail(layout.decodeBits("10")), "101");
  for (const auto* raw : {"", "1", "111", "0x"}) {
    EXPECT_TRUE(llvm::errorToBool(layout.decodeBits(raw).takeError()));
  }
}

TEST(CompilerQDMIAdapterTest, DecodesCountsAndOrderedShots) {
  const mlir::ResultLayout layout{3, {size_t{2}, std::nullopt}};
  const std::map<std::string, size_t> counts{{"10 0", 2}, {"101", 2}};
  EXPECT_EQ(llvm::cantFail(mlir::decodeCounts(counts, 2, 4, layout)),
            (std::map<std::string, size_t>{{"01", 4}}));
  EXPECT_EQ(llvm::cantFail(mlir::decodeCounts(counts, 3, 4)),
            (std::map<std::string, size_t>{{"100", 2}, {"101", 2}}));
  EXPECT_EQ(llvm::cantFail(
                mlir::decodeCounts({{"000", 0}, {"101", 4}}, std::nullopt, 4)),
            (std::map<std::string, size_t>{{"101", 4}}));
  const std::vector<std::string> samples{"10 0", "000", "101"};
  EXPECT_EQ(llvm::cantFail(mlir::decodeShots(samples, 2, 3, layout)),
            (std::vector<std::string>{"01", "00", "01"}));
  for (const auto* raw : {"10", "10x", "10\t0"}) {
    EXPECT_TRUE(
        llvm::errorToBool(mlir::decodeCounts({{raw, 4}}, 3, 4).takeError()));
    EXPECT_TRUE(llvm::errorToBool(mlir::decodeShots({raw}, 3, 1).takeError()));
  }
  EXPECT_TRUE(llvm::errorToBool(mlir::decodeCounts(counts, 3, 3).takeError()));
  EXPECT_TRUE(llvm::errorToBool(mlir::decodeCounts(counts, 3, 5).takeError()));
  EXPECT_TRUE(
      llvm::errorToBool(mlir::decodeCounts(counts, 3, 4, layout).takeError()));
  EXPECT_TRUE(llvm::errorToBool(mlir::decodeShots(samples, 3, 4).takeError()));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::decodeCounts({{"0", 1}, {"11", 1}}, std::nullopt, 2).takeError()));
}

TEST(CompilerQDMIAdapterTest, ExcludesUnsupportedIQMDynamicPrimitives) {
  const auto device =
      llvm::cantFail(qdmi::Session::openDevice("mqt.sc.default"));
  const auto operations = llvm::cantFail(device.getOperations());
  static thread_local QDMI_Operation renamed;
  renamed = *llvm::find_if(operations, [](const auto& operation) {
    return llvm::cantFail(operation.getName()) == "cz";
  });
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_operation_property)*
      query;
  static thread_local std::string name;
  query = api->device_session_query_operation_property;
  const auto restore = llvm::scope_exit(
      [&] { api->device_session_query_operation_property = query; });
  api->device_session_query_operation_property =
      [](QDMI_Device_Session session, QDMI_Operation operation, size_t numSites,
         const QDMI_Site* sites, size_t numParams, const double* params,
         QDMI_Operation_Property property, size_t size, void* value,
         size_t* sizeRet) -> int {
    if (operation == renamed && property == QDMI_OPERATION_PROPERTY_NAME) {
      if (sizeRet != nullptr) {
        *sizeRet = name.size() + 1;
      }
      if (value != nullptr) {
        if (size < name.size() + 1) {
          return QDMI_ERROR_INVALIDARGUMENT;
        }
        std::memcpy(value, name.c_str(), name.size() + 1);
      }
      return QDMI_SUCCESS;
    }
    if (operation == renamed &&
        property == QDMI_OPERATION_PROPERTY_PARAMETERSNUM) {
      return QDMI_ERROR_NOTSUPPORTED;
    }
    return query(session, operation, numSites, sites, numParams, params,
                 property, size, value, sizeRet);
  };
  for (const auto* primitive : {"cc_prx", "measure_ff"}) {
    name = primitive;
    auto target = mlir::compilerTargetFromDevice(device);
    MQT_ASSERT_SUCCESS(target);
    EXPECT_TRUE(target->supportsOperation("r", 1, 2));
    EXPECT_FALSE(target->supportsOperation(primitive, 1));
  }
  name = "unknown_rotation";
  EXPECT_TRUE(
      llvm::errorToBool(mlir::compilerTargetFromDevice(device).takeError()));
}

TEST(CompilerQDMIAdapterTest, SnapshotsOperationParameterDomains) {
  const auto device =
      llvm::cantFail(qdmi::Session::openDevice("mqt.sc.default"));
  const auto operations = llvm::cantFail(device.getOperations());
  const auto operation = *llvm::find_if(operations, [](const auto& candidate) {
    return llvm::cantFail(candidate.getName()) == "r";
  });
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_operation_property)*
      query;
  static thread_local QDMI_Operation constrained;
  static thread_local std::vector<double> endpoints;
  static thread_local int domainStatus;
  domainStatus = QDMI_ERROR_INVALIDARGUMENT; // 1.4.0 or earlier device
  constrained = operation;
  query = api->device_session_query_operation_property;
  const auto restore = llvm::scope_exit(
      [&] { api->device_session_query_operation_property = query; });
  api->device_session_query_operation_property =
      [](QDMI_Device_Session session, QDMI_Operation handle, size_t numSites,
         const QDMI_Site* sites, size_t numParams, const double* params,
         QDMI_Operation_Property property, size_t size, void* value,
         size_t* sizeRet) -> int {
    if (handle != constrained ||
        property != QDMI_OPERATION_PROPERTY_PARAMETERDOMAIN) {
      return query(session, handle, numSites, sites, numParams, params,
                   property, size, value, sizeRet);
    }
    if (domainStatus != QDMI_SUCCESS) {
      return domainStatus;
    }
    const auto bytes = endpoints.size() * sizeof(double);
    if (value != nullptr) {
      if (size < bytes) {
        return static_cast<int>(QDMI_ERROR_INVALIDARGUMENT);
      }
      std::memcpy(value, endpoints.data(), bytes);
    }
    if (sizeRet != nullptr) {
      *sizeRet = bytes;
    }
    return static_cast<int>(QDMI_SUCCESS);
  };
  EXPECT_TRUE(llvm::cantFail(operation.getParameterDomain()).empty());
  domainStatus = QDMI_ERROR_NOTSUPPORTED;
  EXPECT_TRUE(llvm::cantFail(operation.getParameterDomain()).empty());
  domainStatus = QDMI_ERROR_FATAL;
  EXPECT_TRUE(llvm::errorToBool(operation.getParameterDomain().takeError()));
  domainStatus = QDMI_SUCCESS;
  endpoints = {1., 1., -3., 3., -1., -1., 0., 0.};
  const auto standard = llvm::cantFail(mlir::compilerTargetFromDevice(device));
  EXPECT_TRUE(standard.supportsOperation("r", 1, 2, std::nullopt, {1., 2.}));
  EXPECT_TRUE(standard.supportsOperation("r", 1, 2, std::nullopt, {-1., 0.}));
  EXPECT_FALSE(standard.supportsOperation("r", 1, 2, std::nullopt, {-1., 2.}));
  for (const auto& malformed : std::vector<std::vector<double>>{
           {},
           {0., 1.},
           {1., 0., 0., 1.},
           {0., 1., 0., std::numeric_limits<double>::infinity()},
       }) {
    endpoints = malformed;
    EXPECT_TRUE(llvm::errorToBool(operation.getParameterDomain().takeError()));
  }
}

TEST(CompilerQDMIAdapterTest, SerializesNativeIQMMoveWithReadoutLayout) {
  using Site = CompilerTarget::Site;
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      "resonator",
      {
          llvm::cantFail(Site::create(0, "QB1")),
          llvm::cantFail(Site::create(1, "QB2")),
          llvm::cantFail(Site::create(2, "CR1")),
      },
      CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create(
              "move", 2, 0,
              {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 2}))})),
      })));
  const mlir::TargetEnvironment environment(
      target, llvm::cantFail(mlir::payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_IQMJSON)));
  for (const bool reversed : {false, true}) {
    auto program = llvm::cantFail(mlir::QCProgram::fromMLIRString(
        llvm::formatv(R"mlir(module {{
          func.func private @move(!qc.qubit, !qc.qubit)
          func.func @main() -> !cbit.reg<2> attributes {{mqt.entry_point} {{
            %q = qc.static 0 : !qc.qubit
            %b = qc.static 1 : !qc.qubit
            %r = qc.static 2 : !qc.qubit
            %one = arith.constant 1.0 : f64
            %zero = arith.constant 0.0 : f64
            %i0 = arith.constant 0 : index
            %i1 = arith.constant 1 : index
            %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
            qc.r(%one, %zero) %q : !qc.qubit
            func.call @move(%{0}, %{1}) : (!qc.qubit, !qc.qubit) -> ()
            qc.ctrl(%b) targets(%t = %r) {{ qc.z %t : !qc.qubit qc.yield } : {{!qc.qubit}, {{!qc.qubit}
            %m1 = qc.measure %b : !qc.qubit -> i1
            func.call @move(%{0}, %{1}) : (!qc.qubit, !qc.qubit) -> ()
            %m0 = qc.measure %q : !qc.qubit -> i1
            cbit.store %m0, %c[%i1] : !cbit.reg<2>
            cbit.store %m1, %c[%i0] : !cbit.reg<2>
            return %c : !cbit.reg<2>
          }
        })mlir",
                      reversed ? "r" : "q", reversed ? "q" : "r")
            .str()));
    auto compiled =
        mlir::CompiledProgram::serialize(std::move(program), environment);
    if (reversed) {
      ASSERT_FALSE(static_cast<bool>(compiled));
      EXPECT_NE(llvm::toString(compiled.takeError())
                    .find("external gate is not native for the target"),
                std::string::npos);
      continue;
    }
    MQT_ASSERT_SUCCESS(compiled);
    ASSERT_TRUE(compiled->resultLayout());
    EXPECT_EQ(llvm::cantFail(compiled->resultLayout()->decodeBits("01")), "10");
    EXPECT_NE(compiled->payload().find("\"angle\":1.0,\"phase\":0.0"),
              std::string::npos);
    const auto json = llvm::cantFail(llvm::json::parse(compiled->payload()));
    const auto& instructions = *json.getAsObject()->getArray("instructions");
    ASSERT_EQ(instructions.size(), 6);
    bool measured = false;
    for (const auto& instruction : instructions) {
      const auto name = instruction.getAsObject()->getString("name");
      measured |= name == "measure";
      if (name == "move") {
        EXPECT_FALSE(measured);
      }
    }
    EXPECT_EQ(instructions[1].getAsObject()->getString("name"), "move");
    EXPECT_EQ(*instructions[1].getAsObject()->getArray("locus"),
              (llvm::json::Array{"QB1", "CR1"}));
    EXPECT_EQ(instructions[2].getAsObject()->getString("name"), "cz");
  }
}

TEST(CompilerQDMIAdapterTest, RejectsNativeCallsOnMeasuredQubits) {
  auto program = llvm::cantFail(mlir::QCProgram::fromMLIRString(R"mlir(module {
    func.func private @x(!qc.qubit)
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %q = qc.static 0 : !qc.qubit
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %m = qc.measure %q : !qc.qubit -> i1
      cbit.store %m, %c[%zero] : !cbit.reg<1>
      func.call @x(%q) : (!qc.qubit) -> ()
      return %c : !cbit.reg<1>
    }
  })mlir"));
  const auto device = openTwoQubitDdsimDevice();
  auto compiled = mlir::CompiledProgram::serialize(std::move(program), device,
                                                   QDMI_PROGRAM_FORMAT_QASM3);
  ASSERT_FALSE(static_cast<bool>(compiled));
  EXPECT_NE(llvm::toString(compiled.takeError()).find("measured qubit"),
            std::string::npos);
}

TEST(CompilerQDMIAdapterTest, RejectsUnschedulableNativeCallsAfterReadout) {
  auto program = llvm::cantFail(mlir::QCProgram::fromMLIRString(R"mlir(module {
    func.func private @x(!qc.qubit)
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %q = qc.static 0 : !qc.qubit
      %other = qc.static 1 : !qc.qubit
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %m = qc.measure %q : !qc.qubit -> i1
      cbit.store %m, %c[%zero] : !cbit.reg<1>
      scf.if %m {
        func.call @x(%other) : (!qc.qubit) -> ()
      }
      return %c : !cbit.reg<1>
    }
  })mlir"));
  const auto device = openTwoQubitDdsimDevice();
  auto compiled = mlir::CompiledProgram::serialize(std::move(program), device,
                                                   QDMI_PROGRAM_FORMAT_QASM3);
  ASSERT_FALSE(static_cast<bool>(compiled));
  EXPECT_NE(
      llvm::toString(compiled.takeError()).find("static terminal readout"),
      std::string::npos);
}

TEST(CompilerQDMIAdapterTest, SubmitsCompatibleProgramsTogether) {
  const auto device = openTwoQubitDdsimDevice();
  constexpr auto source = "OPENQASM 3.0; include \"stdgates.inc\"; "
                          "qubit[2] q; bit[2] c; x q[0]; c = measure q;";
  const auto binary = llvm::cantFail(
      mlir::compileProgram(mlir::OpenQASMProgram(source), device,
                           QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE));
  const auto text = llvm::cantFail(
      mlir::compileProgram(mlir::OpenQASMProgram(source), device,
                           QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING));
  EXPECT_TRUE(llvm::errorToBool(
      mlir::trySubmitPrograms(device, {&binary, &text}).takeError()));
  for (const auto* program : {&binary, &text}) {
    const auto other = llvm::cantFail(mlir::compileProgram(
        mlir::OpenQASMProgram("OPENQASM 3.0; include \"stdgates.inc\"; "
                              "qubit[2] q; bit[2] c; x q[1]; c = measure q;"),
        device, program->programFormat()));
    auto job = llvm::cantFail(
        mlir::trySubmitPrograms(device, {program, &other}, {.shots = 3}));
    ASSERT_TRUE(job);
    ASSERT_TRUE(llvm::cantFail(job->wait()));
    EXPECT_EQ(llvm::cantFail(job->getShots(0)),
              (std::vector<std::string>{"01", "01", "01"}));
    EXPECT_EQ(llvm::cantFail(job->getShots(1)),
              (std::vector<std::string>{"10", "10", "10"}));
  }
}

TEST(CompilerQDMIAdapterTest, RejectsInvalidDevicePayloadMetadata) {
  const auto device = openTwoQubitDdsimDevice();
  auto* api =
      &const_cast<qdmi::DeviceAPI&>(static_cast<QDMI_Device>(device)->api());
  static thread_local decltype(QDMI_device_session_query_device_property)*
      query;
  static thread_local bool queryFailure;
  static thread_local bool absentMetadata;
  absentMetadata = false;
  query = api->device_session_query_device_property;
  const auto restore = llvm::scope_exit(
      [&] { api->device_session_query_device_property = query; });
  api->device_session_query_device_property =
      [](QDMI_Device_Session session, QDMI_Device_Property property,
         size_t size, void* value, size_t* sizeRet) -> int {
    if (property != QDMI_DEVICE_PROPERTY_CUSTOM3) {
      return query(session, property, size, value, sizeRet);
    }
    if (absentMetadata) {
      return QDMI_ERROR_NOTSUPPORTED;
    }
    if (queryFailure) {
      return QDMI_ERROR_FATAL;
    }
    constexpr std::string_view metadata =
        R"({"schema":"mqt.payload-capabilities.v1","capabilities":null})";
    if (sizeRet != nullptr) {
      *sizeRet = metadata.size() + 1;
    }
    if (value != nullptr) {
      if (size < metadata.size() + 1) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      std::memcpy(value, metadata.data(), metadata.size() + 1);
    }
    return QDMI_SUCCESS;
  };
  for (const bool failure : {false, true}) {
    SCOPED_TRACE(failure);
    queryFailure = failure;
    auto environment =
        mlir::targetEnvironmentFromDevice(device, QDMI_PROGRAM_FORMAT_QASM3);
    EXPECT_FALSE(static_cast<bool>(environment));
    llvm::consumeError(environment.takeError());
  }
  absentMetadata = true;
  const auto environment = llvm::cantFail(
      mlir::targetEnvironmentFromDevice(device, QDMI_PROGRAM_FORMAT_QASM3));
  EXPECT_TRUE(environment.payloadSpecification().capabilities().empty());
  auto conditional = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; bit[1] c; "
      "c[0] = measure $0; if (c[0]) { x $1; }"));
  auto rejected =
      mlir::CompiledProgram::serialize(std::move(conditional), environment);
  EXPECT_FALSE(static_cast<bool>(rejected));
  llvm::consumeError(rejected.takeError());
}

TEST(CompilerQDMIAdapterTest, AppliesDevicePayloadConstraints) {
  const auto baseline = llvm::cantFail(
      mlir::payloadSpecificationForProgramFormat(QDMI_PROGRAM_FORMAT_QASM3));
  constexpr llvm::StringLiteral metadata =
      R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching","constraints":{"max-control-flow-nesting-depth":1,"max-condition-width":32,"requires-register-equality":1,"unitary-only-branches":1}}]})";
  auto restricted = mlir::parsePayloadCapabilities(metadata, baseline);
  ASSERT_TRUE(static_cast<bool>(restricted));
  ASSERT_EQ(restricted->capabilities().size(), 1U);
  EXPECT_EQ(restricted->capabilities().front().id, "forward-branching");
  EXPECT_EQ(restricted->capabilities().front().constraints.size(), 4U);
  for (const auto* const foreign : {
           "vendor metadata",
           R"({"schema":"vendor.v1","note":"mqt.payload-capabilities.v1"})",
       }) {
    auto unrelated = mlir::parsePayloadCapabilities(foreign, baseline);
    ASSERT_TRUE(static_cast<bool>(unrelated));
    EXPECT_TRUE(unrelated->capabilities().empty());
  }
  auto explicitDefault = mlir::parsePayloadCapabilities(
      R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching","value":0}]})",
      baseline);
  ASSERT_TRUE(static_cast<bool>(explicitDefault));
  ASSERT_EQ(explicitDefault->capabilities().size(), 1U);
  EXPECT_EQ(explicitDefault->capabilities().front().value, 0U);
  for (
      const auto* const invalid : {
          R"({"schema":"mqt.payload-capabilities.v1")",
          R"(["mqt.payload-capabilities.v1"])",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":null})",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":[null]})",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching","value":-1}]})",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching","constraints":[]}]})",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching","constraints":{"requires-register-equality":0}}]})",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching"},{"id":"forward-branching"}]})",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{}]})",
          R"({"schema":"mqt.payload-capabilities.v1","capabilities":[{"id":"forward-branching","constraints":{"max-condition-width":-1}}]})",
      }) {
    SCOPED_TRACE(invalid);
    auto rejected = mlir::parsePayloadCapabilities(invalid, baseline);
    EXPECT_FALSE(static_cast<bool>(rejected));
    llvm::consumeError(rejected.takeError());
  }
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      34, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("x", 1, 0)),
          llvm::cantFail(Capability::create("cx", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("reset", 1, 0)),
      })));
  const mlir::TargetEnvironment environment(target, *restricted);
  for (const auto& [condition, body, width, accepted] : {
           std::tuple{"c == 1", "x $0;", 32, true},
           std::tuple{"1 == c", "x $0;", 2, true},
           std::tuple{"c[0]", "x $0;", 2, true},
           std::tuple{"!c[0]", "x $0;", 2, true},
           std::tuple{"c[0] && c[1]", "x $0;", 2, false},
           std::tuple{"c == 1", "x $0;", 33, false},
           std::tuple{"c == 1", "if (c == 2) { x $0; }", 2, false},
           std::tuple{"c == 1", "reset $0;", 2, false},
           std::tuple{"c == 1", "c[0] = measure $0;", 2, false},
           std::tuple{"c < 2", "x $0;", 2, false},
       }) {
    SCOPED_TRACE(condition);
    SCOPED_TRACE(body);
    SCOPED_TRACE(width);
    const auto size = std::to_string(width);
    std::string code =
        "OPENQASM 3; include \"stdgates.inc\"; bit[" + size + "] c;";
    for (int site = 0; site < width; ++site) {
      code += "c[" + std::to_string(site) + "] = measure $" +
              std::to_string(site) + ";";
    }
    code += "if (" + std::string(condition) + ") { " + body + " }";
    auto source = mlir::QCProgram::fromOpenQASMString(code);
    MQT_ASSERT_SUCCESS(source);
    auto serialized =
        mlir::CompiledProgram::serialize(source->copy(), environment);
    const bool succeeded = static_cast<bool>(serialized);
    const auto error =
        succeeded ? std::string{} : llvm::toString(serialized.takeError());
    EXPECT_EQ(succeeded, accepted) << error;
  }
}
