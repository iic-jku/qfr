/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "DeviceRegistry.hpp"
#include "Driver.hpp"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"
#include "qdmi/constants.h"

#include "llvm/Support/Program.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

using mqt::test::errorStatus;
using mqt::test::value;

namespace {

using mqt::test::TemporaryDirectory;

using mqt::test::ScopedEnvironmentVariable;

class ScopedCurrentPath {
public:
  explicit ScopedCurrentPath(const std::filesystem::path& path)
      : previous_(std::filesystem::current_path()) {
    std::filesystem::current_path(path);
  }
  ~ScopedCurrentPath() { std::filesystem::current_path(previous_); }

  ScopedCurrentPath(const ScopedCurrentPath&) = delete;
  ScopedCurrentPath& operator=(const ScopedCurrentPath&) = delete;
  ScopedCurrentPath(ScopedCurrentPath&&) = delete;
  ScopedCurrentPath& operator=(ScopedCurrentPath&&) = delete;

private:
  std::filesystem::path previous_;
};

[[nodiscard]] auto findDefinition(const qdmi::detail::DeviceRegistry& registry,
                                  const std::string_view id)
    -> const qdmi::DeviceDefinition* {
  const auto& definitions = registry.definitions();
  const auto found =
      std::ranges::find(definitions, id, &qdmi::DeviceDefinition::id);
  return found == definitions.end() ? nullptr : &*found;
}

[[nodiscard]] auto emptyConfig(const TemporaryDirectory& directory)
    -> ScopedEnvironmentVariable {
  const auto path =
      directory.write("empty.json", R"({"schema-version": 1, "qdmi": {}})");
  return {"MQT_CORE_QDMI_CONFIG_FILE", path.string()};
}

TEST(DeviceRegistry, ParsesEnvironmentConfigurationWithoutLoadingLibraries) {
  const TemporaryDirectory directory;
  const ScopedCurrentPath currentPath(directory.path());
  const auto configFile = emptyConfig(directory);
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "example.device", "library": "libexample.so", "prefix": "EXAMPLE",
      "session": {"auth-file": "secret.json", "custom1": "value", "request-timeout-ms": 1250}
    }]}
  })");

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  const auto* definition = findDefinition(registry, "example.device");
  ASSERT_NE(definition, nullptr);
  EXPECT_EQ(std::filesystem::weakly_canonical(definition->library),
            std::filesystem::weakly_canonical(directory.path()) /
                "libexample.so");
  ASSERT_TRUE(definition->session.authFile.has_value());
  EXPECT_EQ(std::filesystem::weakly_canonical(*definition->session.authFile),
            std::filesystem::weakly_canonical(directory.path()) /
                "secret.json");
  EXPECT_EQ(definition->session.custom1, "value");
  EXPECT_EQ(definition->session.requestTimeoutMs, 1250U);
}

TEST(DeviceRegistry, RejectsDuplicateIdsAndUnsupportedKeys) {
  const TemporaryDirectory directory;
  const auto configFile = emptyConfig(directory);
  {
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
      "schema-version": 1,
      "qdmi": {"devices": [
        {"id": "duplicate", "library": "one", "prefix": "ONE"},
        {"id": "duplicate", "library": "two", "prefix": "TWO"}
      ]}
    })");
    EXPECT_EQ(
        errorStatus([&] { return qdmi::detail::DeviceRegistry::discover(); }),
        QDMI_ERROR_INVALIDARGUMENT);
  }
  {
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
      "schema-version": 1,
      "qdmi": {"device-config": {"model": "unused"}}
    })");
    EXPECT_EQ(
        errorStatus([&] { return qdmi::detail::DeviceRegistry::discover(); }),
        QDMI_ERROR_INVALIDARGUMENT);
  }
}

TEST(DeviceRegistry, RejectsInvalidCStringAndPathFields) {
  const TemporaryDirectory directory;
  const auto configFile = emptyConfig(directory);
  for (
      const auto* document : {
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.alias\u0000hidden","library":"device","prefix":"TEST"}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.library","library":"device\u0000alias","prefix":"TEST"}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.prefix","library":"device","prefix":"TEST\u0000ALIAS"}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.auth","library":"device","prefix":"TEST","session":{"auth-file":"auth\u0000alias"}}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.backend","library":"device","prefix":"TEST","session":{"backend":"name\u0000alias"}}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.config","library":"device","prefix":"TEST","session":{"device-config":{"file":"config\u0000alias"}}}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.empty-library","library":"","prefix":"TEST"}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.empty-auth","library":"device","prefix":"TEST","session":{"auth-file":""}}]}})",
          R"({"schema-version":1,"qdmi":{"devices":[{"id":"test.conflict","library":"device","prefix":"TEST","session":{"device-config":{"inline":{}},"custom1":"raw"}}]}})",
      }) {
    SCOPED_TRACE(document);
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                               document);
    EXPECT_TRUE(errorStatus([&] {
                  return qdmi::detail::DeviceRegistry::discover();
                }).has_value());
  }
}

TEST(DeviceRegistry, PreservesEmbeddedNullInLengthDelimitedSessionValues) {
  constexpr std::string_view json = R"({"custom3":"x\u0000y"})";
  qdmi::DeviceSessionConfig config;

  ASSERT_EQ(
      qdmi::detail::parseDeviceSessionJson(json.data(), json.size(), config),
      QDMI_SUCCESS);
  ASSERT_TRUE(config.custom3.has_value());
  EXPECT_EQ(*config.custom3, std::string("x\0y", 3));

  constexpr std::string_view malformed = "{";
  EXPECT_EQ(qdmi::detail::parseDeviceSessionJson(malformed.data(),
                                                 malformed.size(), config),
            QDMI_ERROR_INVALIDARGUMENT);
  constexpr std::string_view wrongShape = "[]";
  EXPECT_EQ(qdmi::detail::parseDeviceSessionJson(wrongShape.data(),
                                                 wrongShape.size(), config),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DeviceRegistry, MergesInstalledManifestsAndExplicitConfiguration) {
  const TemporaryDirectory directory;
  const ScopedCurrentPath currentPath(directory.path());
  std::ignore = directory.write("ignored.qdmi.json", "{");
  const auto manifest = directory.write("provider/device.qdmi.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "environment", "library": "file.so", "prefix": "FILE",
      "session": {"backend": "default", "custom1": "from-manifest", "custom2": "preserved", "custom3": "installed"}
    }]}
  })");
  const auto later = directory.write("other/device.qdmi.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "environment", "session": {"backend": "selected", "custom2": "from-second-directory"}
    }]}
  })");
  const auto path = directory.write("environment.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "environment", "session": {"custom1": "from-file", "custom3": "explicit"}
    }]}
  })");
  const ScopedEnvironmentVariable manifestPath(
      "MQT_CORE_QDMI_MANIFEST_DIRS",
      manifest.parent_path().string() + llvm::sys::EnvPathSeparator +
          llvm::sys::EnvPathSeparator + later.parent_path().string());
  const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                             path.string());
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "environment", "session": {"custom1": "from-json"}
    }]}
  })");

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  const auto* definition = findDefinition(registry, "environment");
  ASSERT_NE(definition, nullptr);
  EXPECT_EQ(definition->library, manifest.parent_path() / "file.so");
  EXPECT_EQ(definition->prefix, "FILE");
  EXPECT_EQ(definition->session.backend, "selected");
  EXPECT_EQ(definition->session.custom1, "from-json");
  EXPECT_EQ(definition->session.custom2, "from-second-directory");
  EXPECT_EQ(definition->session.custom3, "explicit");
}

TEST(DeviceRegistry, DeviceConfigurationSourceReplacesAtomically) {
  const TemporaryDirectory directory;
  const ScopedCurrentPath currentPath(directory.path());
  const auto path = directory.write("environment.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "environment", "library": "file.so", "prefix": "FILE",
      "session": {"device-config": {"inline": {
        "schema-version": 1, "name": "inline"
      }}}
    }]}
  })");
  const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                             path.string());
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "environment",
      "session": {"device-config": {"file": "overrides/device.json"}}
    }]}
  })");

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  const auto* definition = findDefinition(registry, "environment");
  ASSERT_NE(definition, nullptr);
  ASSERT_TRUE(definition->session.deviceConfiguration);
  const auto* file = std::get_if<qdmi::FileDeviceConfiguration>(
      &*definition->session.deviceConfiguration);
  ASSERT_NE(file, nullptr);
  EXPECT_EQ(std::filesystem::weakly_canonical(file->path),
            std::filesystem::weakly_canonical(directory.path()) /
                "overrides/device.json");
}

TEST(DeviceRegistry, SerializesInlineDeviceConfigurationCompactly) {
  const TemporaryDirectory directory;
  const auto configFile = emptyConfig(directory);
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "inline", "library": "file.so", "prefix": "FILE",
      "session": {"device-config": {"inline": {
        "schema-version": 1, "name": "inline"
      }}}
    }]}
  })");

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  const auto* definition = findDefinition(registry, "inline");
  ASSERT_NE(definition, nullptr);
  ASSERT_TRUE(definition->session.deviceConfiguration);
  const auto* inlineConfig = std::get_if<qdmi::InlineDeviceConfiguration>(
      &*definition->session.deviceConfiguration);
  ASSERT_NE(inlineConfig, nullptr);
  EXPECT_EQ(inlineConfig->json, R"({"name":"inline","schema-version":1})");
}

TEST(DeviceRegistry, RejectsInvalidDeviceConfigurationSources) {
  const TemporaryDirectory directory;
  const auto configFile = emptyConfig(directory);
  const std::vector<std::string_view> invalidSources{
      R"({})",
      R"({"unknown": true})",
      R"({"inline": []})",
      R"({"file": ""})",
      R"({"file": 1})",
      R"({"inline": {"schema-version": 1}, "file": "device.json"})",
  };
  for (const auto source : invalidSources) {
    SCOPED_TRACE(source);
    const auto json =
        R"({"schema-version":1,"qdmi":{"devices":[{"id":"invalid",)"
        R"("library":"file.so","prefix":"FILE","session":{"device-config":)" +
        std::string(source) + "}}]}}";
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                               json);
    EXPECT_EQ(
        errorStatus([&] { return qdmi::detail::DeviceRegistry::discover(); }),
        QDMI_ERROR_INVALIDARGUMENT);
  }
}

TEST(DeviceRegistry, DisabledEnvironmentEntryMasksExplicitDefinition) {
  const TemporaryDirectory directory;
  const auto path = directory.write("complete.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [
      {"id": "masked", "library": "device.so", "prefix": "DEVICE"}
    ]}
  })");
  const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                             path.string());
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{"id": "masked", "enabled": false}]}
  })");

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  EXPECT_EQ(findDefinition(registry, "masked"), nullptr);
  ASSERT_EQ(registry.disabledIds().size(), 1);
  EXPECT_EQ(registry.disabledIds().front(), "masked");
}

TEST(DeviceRegistry, HigherPrecedenceDefinitionMustExplicitlyReenableDevice) {
  const TemporaryDirectory directory;
  const auto path = directory.write("disabled.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{"id": "masked", "enabled": false}]}
  })");
  const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                             path.string());

  {
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
          "schema-version": 1,
          "qdmi": {"devices": [{
            "id": "masked", "library": "device.so", "prefix": "DEVICE"
          }]}
        })");
    const auto registry = value(qdmi::detail::DeviceRegistry::discover());
    EXPECT_EQ(findDefinition(registry, "masked"), nullptr);
    ASSERT_EQ(registry.disabledIds().size(), 1);
    EXPECT_EQ(registry.disabledIds().front(), "masked");
  }

  {
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", R"({
          "schema-version": 1,
          "qdmi": {"devices": [{
            "id": "masked", "library": "device.so", "prefix": "DEVICE",
            "enabled": true
          }]}
        })");
    const auto registry = value(qdmi::detail::DeviceRegistry::discover());
    const auto* definition = findDefinition(registry, "masked");
    ASSERT_NE(definition, nullptr);
    EXPECT_EQ(definition->library,
              std::filesystem::current_path() / "device.so");
    EXPECT_EQ(definition->prefix, "DEVICE");
    EXPECT_TRUE(registry.disabledIds().empty());
  }
}

TEST(DeviceRegistry, ResolvesRelativeConfigurationPathsBeforeCwdChanges) {
  const TemporaryDirectory directory;
  std::ignore = directory.write("config/device.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "relative", "library": "libdevice.so", "prefix": "RELATIVE",
      "session": {"auth-file": "auth.json"}
    }]}
  })");

  std::filesystem::path library;
  std::filesystem::path authFile;
  {
    const ScopedCurrentPath currentPath(directory.path());
    const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                               "config/device.json");
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                               std::nullopt);
    const auto registry = value(qdmi::detail::DeviceRegistry::discover());
    const auto* definition = findDefinition(registry, "relative");
    ASSERT_NE(definition, nullptr);
    library = definition->library;
    ASSERT_TRUE(definition->session.authFile.has_value());
    authFile = *definition->session.authFile;
  }

  EXPECT_TRUE(library.is_absolute());
  EXPECT_TRUE(authFile.is_absolute());
  EXPECT_EQ(std::filesystem::weakly_canonical(library),
            std::filesystem::weakly_canonical(directory.path()) / "config" /
                "libdevice.so");
  EXPECT_EQ(std::filesystem::weakly_canonical(authFile),
            std::filesystem::weakly_canonical(directory.path()) / "config" /
                "auth.json");
}

TEST(DeviceRegistry, DiscoversGeneratedBuildTreeManifests) {
  const TemporaryDirectory directory;
  const auto configFile = emptyConfig(directory);
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                             std::nullopt);

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  const std::vector<std::string> expectedIds{
      "mqt.ddsim.default",    "mqt.sc.default",     "mqt.sc.ibm.heron",
      "mqt.sc.ibm.nighthawk", "mqt.sc.iqm.emerald", "mqt.sc.iqm.garnet",
  };
  std::vector<std::string> ids;
  for (const auto& definition : registry.definitions()) {
    ids.push_back(definition.id);
    EXPECT_TRUE(std::filesystem::is_regular_file(definition.library));
  }
  EXPECT_EQ(ids, expectedIds);

  const auto assertPackagedModel = [&](const std::string_view id,
                                       const std::string_view filename) {
    const auto* definition = findDefinition(registry, id);
    ASSERT_NE(definition, nullptr);
    ASSERT_TRUE(definition->session.deviceConfiguration);
    const auto* file = std::get_if<qdmi::FileDeviceConfiguration>(
        &*definition->session.deviceConfiguration);
    ASSERT_NE(file, nullptr);
    EXPECT_EQ(file->path.filename(), filename);
    EXPECT_EQ(file->path.parent_path(), definition->library.parent_path());
    EXPECT_TRUE(std::filesystem::is_regular_file(file->path));
  };
  assertPackagedModel("mqt.sc.ibm.heron", "ibm-heron.json");
  assertPackagedModel("mqt.sc.ibm.nighthawk", "ibm-nighthawk.json");
  assertPackagedModel("mqt.sc.iqm.garnet", "iqm-garnet.json");
  assertPackagedModel("mqt.sc.iqm.emerald", "iqm-emerald.json");
}

TEST(DeviceRegistry, ReadsProjectConfigurationFromNearestQdmiJson) {
  const TemporaryDirectory directory;
  std::ignore = directory.write("qdmi.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [
      {"id": "json", "library": "device.so", "prefix": "JSON"}
    ]}
  })");
  const ScopedCurrentPath currentPath(directory.path());
  const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                             std::nullopt);
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                             std::nullopt);

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  const auto* definition = findDefinition(registry, "json");
  ASSERT_NE(definition, nullptr);
  EXPECT_EQ(std::filesystem::weakly_canonical(definition->library),
            std::filesystem::weakly_canonical(directory.path()) / "device.so");
}

TEST(DeviceRegistry, MergesProjectConfigurationOverUserConfiguration) {
  const TemporaryDirectory directory;
  std::ignore = directory.write("user/mqt-core/qdmi.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "layered", "library": "user.so", "prefix": "USER",
      "session": {"custom1": "user-default"}
    }]}
  })");
  std::ignore = directory.write("project/qdmi.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{"id": "layered", "prefix": "PROJECT"}]}
  })");
  const ScopedCurrentPath currentPath(directory.path() / "project");
  const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                             std::nullopt);
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                             std::nullopt);
#ifdef _WIN32
  const ScopedEnvironmentVariable programData("PROGRAMDATA",
                                              directory.path().string());
  const ScopedEnvironmentVariable userConfig(
      "APPDATA", (directory.path() / "user").string());
#else
  const ScopedEnvironmentVariable userConfig(
      "XDG_CONFIG_HOME", (directory.path() / "user").string());
#endif

  const auto registry = value(qdmi::detail::DeviceRegistry::discover());
  const auto* definition = findDefinition(registry, "layered");
  ASSERT_NE(definition, nullptr);
  EXPECT_EQ(definition->library,
            directory.path() / "user" / "mqt-core" / "user.so");
  EXPECT_EQ(definition->prefix, "PROJECT");
  EXPECT_EQ(definition->session.custom1, "user-default");
}

#ifndef _WIN32
TEST(DeviceRegistry, UsesHomeWhenXdgConfigHomeIsUnsetOrEmpty) {
  const TemporaryDirectory directory;
  std::ignore = directory.write(".config/mqt-core/qdmi.json", R"({
    "schema-version": 1,
    "qdmi": {"devices": [{
      "id": "home.device", "library": "home.so", "prefix": "HOME"
    }]}
  })");
  const ScopedCurrentPath currentPath(directory.path());
  const ScopedEnvironmentVariable home("HOME", directory.path().string());
  const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                             std::nullopt);
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                             std::nullopt);
  for (const auto& value :
       {std::optional<std::string>{}, std::optional<std::string>{""}}) {
    const ScopedEnvironmentVariable xdg("XDG_CONFIG_HOME", value);
    const auto registry =
        mqt::test::value(qdmi::detail::DeviceRegistry::discover());
    EXPECT_NE(findDefinition(registry, "home.device"), nullptr);
  }
}
#endif

TEST(DeviceRegistry, ReportsInvalidDocumentsAndDefinitionTypes) {
  const TemporaryDirectory directory;
  const auto configFile = emptyConfig(directory);
  for (
      const auto* document : {
          R"({})",
          R"({"schema-version": 2, "qdmi": {}})",
          R"({"schema-version": 1, "qdmi": {"devices": {}}})",
          R"({"schema-version": 1, "qdmi": {"devices": [{"id": 4}]}})",
          R"({"schema-version": 1, "qdmi": {"devices": [{"id": "invalid", "library": "device", "prefix": "P", "enabled": "yes"}]}})",
          R"({"schema-version": 1, "qdmi": {"devices": [{"id": "invalid", "library": "device", "prefix": "P", "session": {"token": 42}}]}})",
          R"({"schema-version": 1, "qdmi": {"devices": [{"id": "missing", "prefix": "P"}]}})",
          R"({"schema-version": 1, "qdmi": {"devices": [{"id": "missing-prefix", "library": "device"}]}})",
          R"({"schema-version": 1, "qdmi": {"devices": [{"id": "unknown", "library": "device", "prefix": "P", "unexpected": true}]}})",
      }) {
    const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON",
                                               document);
    EXPECT_EQ(
        errorStatus([&] { return qdmi::detail::DeviceRegistry::discover(); }),
        QDMI_ERROR_INVALIDARGUMENT);
  }
}

TEST(DeviceRegistry, RejectsEmptyEnvironmentJson) {
  const TemporaryDirectory directory;
  const auto configFile = emptyConfig(directory);
#ifdef _WIN32
  // Keep a CRT entry so the guard also restores the Windows environment.
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", "{}");
  ASSERT_NE(SetEnvironmentVariableW(L"MQT_CORE_QDMI_CONFIG_JSON", L""), 0);
#else
  const ScopedEnvironmentVariable configJson("MQT_CORE_QDMI_CONFIG_JSON", "");
#endif
  EXPECT_EQ(
      errorStatus([&] { return qdmi::detail::DeviceRegistry::discover(); }),
      QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DeviceRegistry, ReportsInvalidExplicitJson) {
  const TemporaryDirectory directory;
  {
    const ScopedEnvironmentVariable configFile(
        "MQT_CORE_QDMI_CONFIG_FILE",
        (directory.path() / "missing.json").string());
    EXPECT_TRUE(errorStatus([&] {
                  return qdmi::detail::DeviceRegistry::discover();
                }).has_value());
  }
  {
    const auto invalid = directory.write("invalid.json", "{");
    const ScopedEnvironmentVariable configFile("MQT_CORE_QDMI_CONFIG_FILE",
                                               invalid.string());
    EXPECT_EQ(
        errorStatus([&] { return qdmi::detail::DeviceRegistry::discover(); }),
        QDMI_ERROR_INVALIDARGUMENT);
  }
}

} // namespace
