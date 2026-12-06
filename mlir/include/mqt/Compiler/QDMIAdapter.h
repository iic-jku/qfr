/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/ResultLayout.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "qdmi/common/Common.hpp"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qdmi {
class Device;
class Job;
} // namespace qdmi

namespace mlir {

/// Optional QPY exporter installed by the Python bindings.
/// The callback reads the attached target environment, owns its output and
/// must acquire the Python GIL itself.
using QPYExporter = llvm::Expected<std::string> (*)(QCProgram);
void setQPYExporter(QPYExporter exporter);

/// Snapshot a circuit-model QDMI device as an MQT compiler target.
///
/// The returned target owns all queried metadata and remains valid
/// after the originating device and session have been destroyed. Neutral-atom
/// zone models are not supported. Exact ordered operation placements and
/// optional calibration are retained. Compilation separately checks its
/// required synthesis basis and every emitted operation at its assigned sites.
[[nodiscard]] llvm::Expected<CompilerTarget>
compilerTargetFromDevice(const qdmi::Device& device);

/// Open a QDMI device by stable ID and snapshot it as a compiler target.
///
/// The returned target owns all queried metadata. QDMI query errors are
/// returned to the caller.
[[nodiscard]] llvm::Expected<CompilerTarget>
compilerTargetFromDeviceId(std::string_view deviceId);

/// List the stable IDs visible to a fresh QDMI session.
///
/// QDMI session discovery errors are returned to the caller.
[[nodiscard]] llvm::Expected<std::vector<std::string>>
registeredQDMIDeviceIds();

/// Compiler-supported capabilities of a QDMI program format.
[[nodiscard]] llvm::Expected<PayloadSpecification>
payloadSpecificationForProgramFormat(QDMI_Program_Format format);

/// Apply versioned device payload capabilities; unrelated metadata is ignored.
[[nodiscard]] llvm::Expected<PayloadSpecification>
parsePayloadCapabilities(llvm::StringRef text,
                         const PayloadSpecification& baseline);

/// Snapshot the device and select its executable payload before compilation.
///
/// Preference: QPY, OpenQASM 3, Adaptive QIR (binary, text), IQM JSON, Base QIR
/// (binary, text), OpenQASM 2. Selection requires an available local
/// serializer.
[[nodiscard]] llvm::Expected<TargetEnvironment> targetEnvironmentFromDevice(
    const qdmi::Device& device,
    std::optional<QDMI_Program_Format> format = std::nullopt);

/// Snapshot a device's execution formats and features without serializing a
/// program.
///
/// An omitted format uses the device's highest-preference compiler-supported
/// format. Checks before submission can omit calibration, which does not affect
/// compatibility.
[[nodiscard]] llvm::Expected<TargetEnvironment> inspectTargetEnvironment(
    const qdmi::Device& device,
    std::optional<QDMI_Program_Format> format = std::nullopt,
    bool includeCalibration = true);

/// Check hardware compatibility and supported program features, ignoring
/// calibration.
///
/// Ordered site IDs and ordered operation operands retain their meaning.
/// IQM JSON also requires unchanged site names. The destination must support
/// every feature allowed by the compiled program's format specification.
/// Targets that share one snapshot are compatible hardware by construction, so
/// only their payload specifications are compared.
[[nodiscard]] llvm::Error
validateTargetCompatibility(const TargetEnvironment& compiled,
                            const TargetEnvironment& destination);

/// Serialized program and target information used to check submission
/// compatibility.
class CompiledProgram {
public:
  /// Compile and serialize for the selected target and execution format.
  [[nodiscard]] static llvm::Expected<CompiledProgram>
  compile(CompilerInput program, const TargetEnvironment& environment,
          const CompilationOptions& options = {});

  /// Serialize an already native program without routing or gate synthesis.
  ///
  /// The marked entry is the executable root. The caller supplies valid
  /// native operations and placements for it and the functions it calls.
  /// Programs with static device-site references measure each read-out site
  /// once at the end and retain a map back to the program's output bits.
  /// Programs with allocated qubits retain their classical outputs.
  [[nodiscard]] static llvm::Expected<CompiledProgram>
  serialize(QCProgram program, const TargetEnvironment& environment,
            const CompilationOptions& options = {});

  /// Snapshot exact operation placements and serialize for a QDMI device.
  ///
  /// Input wires already denote target site IDs.
  [[nodiscard]] static llvm::Expected<CompiledProgram>
  serialize(QCProgram program, const qdmi::Device& device,
            std::optional<QDMI_Program_Format> format = std::nullopt);

  /// Logical binary output reconstruction; absent for an identity layout.
  [[nodiscard]] const std::optional<ResultLayout>&
  resultLayout() const noexcept {
    return resultLayout_;
  }

  /// Total logical binary output width, absent for non-bit output types.
  [[nodiscard]] std::optional<size_t> resultWidth() const noexcept {
    return resultWidth_;
  }

  [[nodiscard]] const TargetEnvironment& environment() const noexcept {
    return environment_;
  }
  /// Serialized program contents.
  [[nodiscard]] const std::string& payload() const noexcept { return payload_; }
  [[nodiscard]] QDMI_Program_Format programFormat() const noexcept {
    return format_;
  }

private:
  CompiledProgram(TargetEnvironment environment, std::string payload,
                  QDMI_Program_Format format,
                  std::optional<ResultLayout> resultLayout,
                  std::optional<size_t> resultWidth);

  /// Serialize a program whose module already carries `environment`.
  [[nodiscard]] static llvm::Expected<CompiledProgram>
  serializeAttached(QCProgram program, const TargetEnvironment& environment,
                    const CompilationOptions& options);
  TargetEnvironment environment_;
  std::string payload_;
  QDMI_Program_Format format_;
  std::optional<ResultLayout> resultLayout_;
  std::optional<size_t> resultWidth_;
};

/// Detect the QDMI format of a QIR payload from its single entry point.
///
/// Reads only the module header and function attributes. Text that is not
/// LLVM IR yields `std::nullopt` if `otherText` is set, and an error with the
/// parser diagnostic otherwise.
[[nodiscard]] llvm::Expected<std::optional<QDMI_Program_Format>>
detectQIRFormat(llvm::StringRef payload, bool otherText = false);

/// Compile for a QDMI device.
[[nodiscard]] llvm::Expected<CompiledProgram>
compileProgram(CompilerInput program, const qdmi::Device& device,
               std::optional<QDMI_Program_Format> format = std::nullopt,
               const CompilationOptions& options = {});

/// Check the destination supports the program before creating a QDMI job.
/// Raw job results require decoding with the compiled result layout, if
/// present.
///
/// Without a retained destination, snapshot the device without calibration.
[[nodiscard]] llvm::Expected<qdmi::Job>
submitProgram(const qdmi::Device& device, const CompiledProgram& program,
              const qdmi::JobParameters& parameters = {.shots = 1024},
              const TargetEnvironment* destination = nullptr);

/// Check one format group and retain its destination requirements.
///
/// Without a retained destination, snapshot the device without calibration.
/// No job is created. All programs must be non-null and use the same format.
/// A retained destination must belong to the supplied device session.
[[nodiscard]] llvm::Expected<TargetEnvironment>
prepareProgramSubmission(const qdmi::Device& device,
                         llvm::ArrayRef<const CompiledProgram*> programs,
                         const TargetEnvironment* destination = nullptr);

/// Validate and submit compiled programs together when the provider supports
/// it.
///
/// Programs must use the same payload format. An empty optional means the
/// provider declined a multi-program job before submission; other failures
/// return an error. No job is submitted unless every target is compatible.
/// A retained destination snapshot must belong to the supplied device session.
[[nodiscard]] llvm::Expected<std::optional<qdmi::Job>>
trySubmitPrograms(const qdmi::Device& device,
                  llvm::ArrayRef<const CompiledProgram*> programs,
                  const qdmi::JobParameters& parameters = {.shots = 1024},
                  const TargetEnvironment* destination = nullptr);

/// Compile and submit source using one snapshot of the destination.
[[nodiscard]] llvm::Expected<qdmi::Job>
submitProgram(const qdmi::Device& device, CompilerInput program,
              const qdmi::JobParameters& parameters = {.shots = 1024},
              std::optional<QDMI_Program_Format> format = std::nullopt,
              const CompilationOptions& options = {});

} // namespace mlir
