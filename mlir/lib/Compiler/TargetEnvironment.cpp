/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/TargetEnvironment.h"

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Target/QIR/Capabilities.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/VersionTuple.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mlir {

[[nodiscard]] static llvm::Error invalidPayload(const llvm::Twine& message) {
  return llvm::createStringError(llvm::errc::invalid_argument,
                                 "Invalid payload specification: " + message);
}

[[nodiscard]] static bool containsNull(const llvm::StringRef value) {
  return value.contains('\0');
}

bool isControlFlowCapability(const llvm::StringRef id) {
  return id == ProgramCapability::FORWARD_BRANCHING ||
         id == ProgramCapability::COUNTED_ITERATION ||
         id == ProgramCapability::CONDITIONAL_LOOP ||
         id == ProgramCapability::MULTIWAY_BRANCHING ||
         id == ProgramCapability::CLASSICAL_ASSIGNMENT;
}

/// Return the compiler output for a format, if the compiler can emit it.
static std::optional<ProgramFormat>
resolveCompilerOutput(const PayloadFormat& format,
                      const std::optional<mqt::PayloadVersionRange>& versions) {
  const bool text = format.encoding == PayloadEncoding::Text;
  if (format.id == mqt::IQM_JSON_FORMAT_ID && format.version.empty() &&
      format.profile.empty() && text) {
    return ProgramFormat::IQMJSON;
  }
  if (format.id == mqt::OPENQASM_FORMAT_ID && versions &&
      format.profile.empty() && text) {
    if (versions->withinMajor(2) &&
        versions->contains(llvm::VersionTuple(2, 0))) {
      return ProgramFormat::OpenQASM2;
    }
    if (versions->withinMajor(3) &&
        versions->select({llvm::VersionTuple(3, 0), llvm::VersionTuple(3, 1)},
                         llvm::VersionTuple(3))) {
      return ProgramFormat::OpenQASM3;
    }
  }
  if (format.id == mqt::QIR_FORMAT_ID && versions && versions->withinMajor(2) &&
      versions->select({llvm::VersionTuple(2, 0), llvm::VersionTuple(2, 1)},
                       llvm::VersionTuple(2))) {
    if (format.profile == mqt::QIR_BASE_PROFILE) {
      return ProgramFormat::QIRBase;
    }
    if (format.profile == mqt::QIR_ADAPTIVE_PROFILE) {
      return ProgramFormat::QIRAdaptive;
    }
  }
  return std::nullopt;
}

llvm::Expected<PayloadSpecification>
PayloadSpecification::forProgramFormat(ProgramFormat format,
                                       PayloadEncoding encoding) {
  switch (format) {
  case ProgramFormat::OpenQASM2:
    return PayloadSpecification::create(
        {
            .id = mqt::OPENQASM_FORMAT_ID.str(),
            .version = ">=2,<3",
            .encoding = encoding,
        },
        {
            {
                .id = ProgramCapability::FORWARD_BRANCHING.str(),
                .constraints =
                    {
                        {
                            .id = ProgramConstraint::MAX_NESTING_DEPTH.str(),
                            .value = 1,
                        },
                    },
            },
        });
  case ProgramFormat::OpenQASM3:
    return PayloadSpecification::create(
        {
            .id = mqt::OPENQASM_FORMAT_ID.str(),
            .version = ">=3,<4",
            .profile = "",
            .encoding = encoding,
        },
        {
            {.id = ProgramCapability::FORWARD_BRANCHING.str()},
            {.id = ProgramCapability::COUNTED_ITERATION.str()},
            {.id = ProgramCapability::CONDITIONAL_LOOP.str()},
            {.id = ProgramCapability::MULTIWAY_BRANCHING.str()},
            {.id = ProgramCapability::CLASSICAL_ASSIGNMENT.str()},
        });
  case ProgramFormat::IQMJSON:
    return create({.id = mqt::IQM_JSON_FORMAT_ID.str(), .encoding = encoding});
  case ProgramFormat::QIRBase:
    return PayloadSpecification::create({
        .id = mqt::QIR_FORMAT_ID.str(),
        .version = ">=2,<3",
        .profile = mqt::QIR_BASE_PROFILE.str(),
        .encoding = encoding,
    });
  case ProgramFormat::QIRAdaptive: {
    std::vector<ProgramCapability> capabilities{
        {.id = ProgramCapability::FORWARD_BRANCHING.str()},
        {.id = ProgramCapability::COUNTED_ITERATION.str()},
        {.id = ProgramCapability::CONDITIONAL_LOOP.str()},
        {.id = ProgramCapability::CLASSICAL_ASSIGNMENT.str()},
    };
    for (const auto& [flag, id] : qir::OPTIONAL_CAPABILITIES) {
      capabilities.push_back({.id = id});
    }
    return PayloadSpecification::create(
        {
            .id = mqt::QIR_FORMAT_ID.str(),
            .version = ">=2,<3",
            .profile = mqt::QIR_ADAPTIVE_PROFILE.str(),
            .encoding = encoding,
        },
        std::move(capabilities));
  }
  default:
    return llvm::createStringError(
        llvm::errc::invalid_argument,
        "Compiler output has no executable payload specification");
  }
}

llvm::Expected<PayloadSpecification>
PayloadSpecification::create(PayloadFormat format,
                             std::vector<ProgramCapability> capabilities,
                             const bool optionalCapabilitiesKnown) {
  if (format.id.empty()) {
    return invalidPayload("Payload format requires an ID");
  }
  if (containsNull(format.id) || containsNull(format.version) ||
      containsNull(format.profile)) {
    return invalidPayload(
        "Payload format fields must not contain null characters");
  }
  const auto versions = mqt::PayloadVersionRange::parse(format.version);
  if (!format.version.empty()) {
    if (!versions) {
      return invalidPayload("Payload version requires a numeric ceiling or >=, "
                            "<, <= constraints");
    }
    llvm::VersionTuple numeric;
    format.version = !numeric.tryParse(format.version)
                         ? llvm::VersionTuple(numeric.getMajor(),
                                              numeric.getMinor().value_or(0),
                                              numeric.getSubminor().value_or(0))
                               .getAsString()
                         : versions->str();
  }
  switch (format.encoding) {
  case PayloadEncoding::Text:
  case PayloadEncoding::Binary:
    break;
  default:
    return invalidPayload("Payload format encoding is invalid");
  }

  llvm::SmallDenseSet<std::pair<llvm::StringRef, uint64_t>> seenCapabilities;
  seenCapabilities.reserve(capabilities.size());
  for (const ProgramCapability& capability : capabilities) {
    if (capability.id.empty()) {
      return invalidPayload("Program capability ID must not be empty");
    }
    if (containsNull(capability.id)) {
      return invalidPayload(
          "Program capability ID must not contain a null character");
    }
    if (format.id == mqt::OPENQASM_FORMAT_ID && !format.version.empty() &&
        versions->withinMajor(3) &&
        !versions->contains(llvm::VersionTuple(3, 1)) &&
        capability.id == ProgramCapability::MULTIWAY_BRANCHING) {
      return invalidPayload("OpenQASM 3.0 does not support multiway branching");
    }
    const auto capabilityKey =
        std::pair(llvm::StringRef(capability.id), capability.value);
    if (!seenCapabilities.insert(capabilityKey).second) {
      return invalidPayload("Payload specification contains a duplicate "
                            "capability ID/value pair");
    }

    llvm::SmallDenseSet<llvm::StringRef> seenConstraints;
    seenConstraints.reserve(capability.constraints.size());
    for (const ProgramConstraint& constraint : capability.constraints) {
      if (constraint.id.empty()) {
        return invalidPayload("Program constraint ID must not be empty");
      }
      if (containsNull(constraint.id)) {
        return invalidPayload(
            "Program constraint ID must not contain a null character");
      }
      if (!seenConstraints.insert(constraint.id).second) {
        return invalidPayload(
            "Program capability contains a duplicate constraint ID");
      }
    }
  }

  // The compiler's own formats must name an output it can emit.
  const auto output = resolveCompilerOutput(format, versions);
  if ((format.id == mqt::OPENQASM_FORMAT_ID ||
       format.id == mqt::QIR_FORMAT_ID ||
       format.id == mqt::IQM_JSON_FORMAT_ID) &&
      !output) {
    return invalidPayload("MQT Core cannot emit the selected payload format");
  }
  return PayloadSpecification(std::move(format), versions,
                              std::move(capabilities),
                              optionalCapabilitiesKnown, output);
}

llvm::Expected<PayloadSpecification>
PayloadSpecification::create(const mqt::PayloadSpecAttr attribute) {
  if (!attribute) {
    return invalidPayload("Payload specification attribute must not be null");
  }
  const auto formatAttr = attribute.getFormat();
  PayloadEncoding encoding = PayloadEncoding::Text;
  switch (formatAttr.getEncoding()) {
  case mqt::PayloadEncoding::Text:
    encoding = PayloadEncoding::Text;
    break;
  case mqt::PayloadEncoding::Binary:
    encoding = PayloadEncoding::Binary;
    break;
  default:
    return invalidPayload("Payload format encoding is invalid");
  }
  PayloadFormat format{
      .id = formatAttr.getId().getValue().str(),
      .version = formatAttr.getVersion().getValue().str(),
      .profile = formatAttr.getProfile().getValue().str(),
      .encoding = encoding,
  };

  std::vector<ProgramCapability> capabilities;
  capabilities.reserve(attribute.getCapabilities().size());
  for (const mqt::ProgramCapabilityAttr capabilityAttr :
       attribute.getCapabilities()) {
    std::vector<ProgramConstraint> constraints;
    constraints.reserve(capabilityAttr.getConstraints().size());
    for (const mqt::ProgramConstraintAttr constraintAttr :
         capabilityAttr.getConstraints()) {
      constraints.emplace_back(constraintAttr.getId().getValue().str(),
                               constraintAttr.getValue());
    }
    capabilities.push_back({
        .id = capabilityAttr.getId().getValue().str(),
        .value = capabilityAttr.getValue(),
        .constraints = std::move(constraints),
    });
  }
  return create(std::move(format), std::move(capabilities),
                attribute.getOptionalCapabilitiesKnown());
}

PayloadSpecification::PayloadSpecification(
    PayloadFormat format, std::optional<mqt::PayloadVersionRange> versions,
    std::vector<ProgramCapability> capabilities,
    const bool optionalCapabilitiesKnown, std::optional<ProgramFormat> output)
    : format_(std::move(format)), versionRange_(versions),
      capabilities_(std::move(capabilities)),
      optionalCapabilitiesKnown_(optionalCapabilitiesKnown), output_(output) {}

const std::optional<mqt::PayloadVersionRange>&
PayloadSpecification::versionRange() const noexcept {
  return versionRange_;
}

const PayloadFormat& PayloadSpecification::format() const noexcept {
  return format_;
}

std::optional<ProgramFormat>
PayloadSpecification::compilerOutput() const noexcept {
  return output_;
}

llvm::ArrayRef<ProgramCapability>
PayloadSpecification::capabilities() const noexcept {
  return capabilities_;
}

bool PayloadSpecification::optionalCapabilitiesKnown() const noexcept {
  return optionalCapabilitiesKnown_;
}

PayloadSpecification PayloadSpecification::restrictCapabilities(
    const PayloadSpecification& other) const {
  const bool sameFormat = format_.id == other.format_.id &&
                          versionRange_ == other.versionRange_ &&
                          format_.profile == other.format_.profile;
  std::vector<ProgramCapability> capabilities;
  for (const auto& capability : capabilities_) {
    if (!sameFormat && !isControlFlowCapability(capability.id)) {
      capabilities.push_back(capability);
      continue;
    }
    const auto* const found =
        llvm::find_if(other.capabilities(), [&](const auto& entry) {
          return entry.id == capability.id && entry.value == capability.value;
        });
    if (found == other.capabilities().end()) {
      continue;
    }
    auto restricted = capability;
    for (const auto& constraint : found->constraints) {
      const auto existing =
          llvm::find_if(restricted.constraints, [&](const auto& entry) {
            return entry.id == constraint.id;
          });
      if (existing == restricted.constraints.end()) {
        restricted.constraints.push_back(constraint);
      } else {
        existing->value = std::min(existing->value, constraint.value);
      }
    }
    capabilities.push_back(std::move(restricted));
  }
  return {format_, versionRange_, std::move(capabilities),
          optionalCapabilitiesKnown_ && other.optionalCapabilitiesKnown_,
          output_};
}

bool PayloadSpecification::supportsUnrestrictedMultiwayBranching()
    const noexcept {
  return llvm::any_of(capabilities_, [](const auto& capability) {
    return capability.id == ProgramCapability::MULTIWAY_BRANCHING &&
           capability.value == 0 && capability.constraints.empty();
  });
}

mqt::PayloadSpecAttr
PayloadSpecification::materialize(MLIRContext& context) const {
  const auto format = mqt::PayloadFormatAttr::get(
      &context, StringAttr::get(&context, format_.id),
      StringAttr::get(&context, format_.version),
      StringAttr::get(&context, format_.profile),
      format_.encoding == PayloadEncoding::Binary ? mqt::PayloadEncoding::Binary
                                                  : mqt::PayloadEncoding::Text);

  llvm::SmallVector<mqt::ProgramCapabilityAttr> capabilities;
  capabilities.reserve(capabilities_.size());
  for (const ProgramCapability& capability : capabilities_) {
    llvm::SmallVector<mqt::ProgramConstraintAttr> constraints;
    constraints.reserve(capability.constraints.size());
    for (const ProgramConstraint& constraint : capability.constraints) {
      constraints.emplace_back(mqt::ProgramConstraintAttr::get(
          &context, StringAttr::get(&context, constraint.id),
          constraint.value));
    }
    capabilities.emplace_back(mqt::ProgramCapabilityAttr::get(
        &context, StringAttr::get(&context, capability.id), capability.value,
        constraints));
  }
  return mqt::PayloadSpecAttr::get(&context, format, capabilities,
                                   optionalCapabilitiesKnown_);
}

TargetEnvironment::TargetEnvironment(const CompilerTarget& target,
                                     PayloadSpecification payload)
    : target_(target), payloadSpecification_(std::move(payload)) {}

llvm::Expected<TargetEnvironment>
TargetEnvironment::create(const mqt::TargetEnvAttr attribute) {
  if (!attribute) {
    return llvm::createStringError(llvm::errc::invalid_argument,
                                   "Target environment must not be null");
  }
  auto target = CompilerTarget::create(attribute.getRoutingTarget()
                                           ? attribute.getRoutingTarget()
                                           : attribute.getCompilationTarget());
  if (!target) {
    return target.takeError();
  }
  auto payload =
      PayloadSpecification::create(attribute.getPayloadSpecification());
  if (!payload) {
    return payload.takeError();
  }
  return TargetEnvironment(*target, std::move(*payload));
}

const CompilerTarget& TargetEnvironment::target() const noexcept {
  return target_;
}

const PayloadSpecification&
TargetEnvironment::payloadSpecification() const noexcept {
  return payloadSpecification_;
}

bool TargetEnvironment::supportsIndexedQubits() const noexcept {
  return payloadSpecification_.compilerOutput() == ProgramFormat::QIRAdaptive &&
         target_.connectivityKind() ==
             CompilerTarget::Connectivity::Kind::AllToAll &&
         target_.supportsIndexedSynthesis();
}

bool TargetEnvironment::dropsGlobalPhases() const {
  return payloadSpecification_.compilerOutput() == ProgramFormat::IQMJSON ||
         !target_.supportsOperation("gphase", 0, 1);
}

mqt::TargetEnvAttr TargetEnvironment::materialize(MLIRContext& context) const {
  return mqt::TargetEnvAttr::get(&context, target_.materialize(context),
                                 payloadSpecification_.materialize(context));
}

void attachTargetEnvironment(ModuleOp moduleOp,
                             const TargetEnvironment& environment) {
  MLIRContext& context = *moduleOp.getContext();
  moduleOp->setAttr(mqt::TargetEnvAttr::name, environment.materialize(context));
}

TargetEnvironmentAnalysis::TargetEnvironmentAnalysis(Operation* operation)
    : moduleOp_(cast<ModuleOp>(operation)),
      attribute_(moduleOp_->getAttrOfType<mqt::TargetEnvAttr>(
          mqt::TargetEnvAttr::name)) {}

void TargetEnvironmentAnalysis::initialize(
    const TargetEnvironment& environment) {
  attachTargetEnvironment(moduleOp_, environment);
  attribute_ = moduleOp_->getAttr(mqt::TargetEnvAttr::name);
  environment_ = environment;
  error_.clear();
}

void TargetEnvironmentAnalysis::resolve() const {
  if (environment_ || !error_.empty()) {
    return;
  }
  if (!attribute_) {
    error_ = "module does not contain mqt.target_env";
    return;
  }
  auto environment =
      TargetEnvironment::create(llvm::cast<mqt::TargetEnvAttr>(attribute_));
  if (!environment) {
    error_ = llvm::toString(environment.takeError());
    return;
  }
  environment_.emplace(std::move(*environment));
}

TargetEnvironmentAnalysis::operator bool() const noexcept {
  resolve();
  return environment_.has_value();
}

const TargetEnvironment&
TargetEnvironmentAnalysis::environment() const noexcept {
  resolve();
  assert(environment_.has_value());
  return *environment_;
}

llvm::StringRef TargetEnvironmentAnalysis::error() const noexcept {
  resolve();
  return error_;
}

bool TargetEnvironmentAnalysis::isInvalidated(
    const AnalysisManager::PreservedAnalyses& /*analyses*/) const {
  return moduleOp_->getAttr(mqt::TargetEnvAttr::name) != attribute_;
}

} // namespace mlir
