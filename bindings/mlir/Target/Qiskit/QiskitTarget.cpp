/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/NativeGates.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/Transforms/LegalizePayloadControlFlow.h"

#include "Qiskit.h"
#include "QiskitTranslation.h"
#include "QiskitVersion.h"
#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/pair.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/vector.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mqt::bindings::qiskit {
namespace nb = nanobind;

/// GPI and GPI2 are target names for fixed-angle R gates with one phase.
[[nodiscard]] static std::optional<double>
nativeRAngle(nb::handle operation, const std::string_view name) {
  const auto alias = mlir::nativeGateAlias(name);
  if (!alias || alias->canonicalName != "r" ||
      !nb::isinstance(operation,
                      nb::module_::import_("qiskit.circuit").attr("Gate"))) {
    return std::nullopt;
  }
  const nb::object parameters = operation.attr("params");
  if (nb::len(parameters) != 1 ||
      nb::cast<size_t>(operation.attr("num_qubits")) != 1) {
    return std::nullopt;
  }
  try {
    const nb::object body = operation.attr("definition");
    if (body.is_none() || nb::cast<size_t>(body.attr("num_qubits")) != 1U ||
        nb::cast<size_t>(body.attr("num_clbits")) != 0U ||
        nb::cast<size_t>(body.attr("num_vars")) != 0U ||
        !body.attr("global_phase").equal(nb::float_(alias->globalPhase))) {
      return std::nullopt;
    }
    const nb::object data = body.attr("data");
    if (nb::len(data) == 1U) {
      const nb::object gate = data[nb::int_(0)].attr("operation");
      const nb::object angles = gate.attr("params");
      if (gate.type().is(
              nb::module_::import_("qiskit.circuit.library").attr("RGate")) &&
          nb::len(angles) == 2U &&
          angles[nb::int_(0)].equal(nb::float_(*alias->parameters[0])) &&
          angles[nb::int_(1)].equal(parameters[nb::int_(0)])) {
        return alias->parameters[0];
      }
    }
  } catch (const nb::python_error&) {
    // Other custom definitions use normal circuit import.
    return std::nullopt;
  }
  return std::nullopt;
}

static constexpr double SECONDS_PER_CALIBRATION_TICK = 1e-12;

[[nodiscard]] static std::optional<uint64_t> calibrationTime(nb::handle value) {
  double seconds = 0.;
  if (!nb::try_cast(value, seconds) || seconds < 0.) {
    return std::nullopt;
  }
  const double ticks = std::round(seconds / SECONDS_PER_CALIBRATION_TICK);
  if (!(ticks < static_cast<double>(std::numeric_limits<uint64_t>::max()))) {
    return std::nullopt;
  }
  return static_cast<uint64_t>(ticks);
}

[[nodiscard]] static std::optional<double>
calibrationFidelity(nb::handle error) {
  double probability = 0.;
  if (!nb::try_cast(error, probability) ||
      !(0. <= probability && probability <= 1.)) {
    return std::nullopt;
  }
  return 1. - probability;
}

static mlir::CompilerTarget::NativeOperations
readOperations(const VersionedTranslation& translation, nb::handle target,
               nb::handle operationNames, bool strict,
               std::set<mlir::CompilerTarget::SiteId>* activeSites,
               std::optional<size_t> nativeWidth = std::nullopt) {
  using Target = mlir::CompilerTarget;
  const auto circuit = nb::module_::import_("qiskit.circuit");
  const auto controlFlow = nb::module_::import_("qiskit.circuit.controlflow");
  const auto ignoredTypes =
      nb::make_tuple(circuit.attr("Barrier"), circuit.attr("ControlFlowOp"),
                     controlFlow.attr("BreakLoopOp"),
                     controlFlow.attr("ContinueLoopOp"), circuit.attr("Store"));
  const nb::object delayType = circuit.attr("Delay");
  const nb::object measureType = circuit.attr("Measure");
  const nb::object resetType = circuit.attr("Reset");
  const nb::object controlledGateType = circuit.attr("ControlledGate");
  const nb::object parameterExpressionType =
      circuit.attr("ParameterExpression");
  const nb::object available = target.attr("operation_names");
  const bool selected = !operationNames.is_none();
  std::map<std::string, bool> names;
  if (selected) {
    for (auto item : nb::borrow<nb::iterable>(operationNames)) {
      names.try_emplace(nb::cast<std::string>(item), true);
    }
  }
  // Even unselected instructions identify physical sites on a device.
  if (!selected || activeSites != nullptr) {
    for (auto item : nb::borrow<nb::iterable>(available)) {
      names.try_emplace(nb::cast<std::string>(item), !selected);
    }
  }

  const bool selectNamedControls = activeSites == nullptr || selected;
  bool hasGlobalInstruction = false;
  bool hasGlobalDelay = false;
  std::vector<Target::OperationCapability> operations;
  for (const auto& [operationName, include] : names) {
    const auto quotedName = [&] {
      return nb::cast<std::string>(nb::repr(nb::cast(operationName)));
    };
    if (selected && include &&
        !nb::cast<bool>(available.attr("__contains__")(operationName))) {
      throw nb::value_error(
          ("Qiskit target does not expose operation " + quotedName()).c_str());
    }
    const auto instruction = target.attr("operation_from_name")(operationName);
    if (nativeWidth && !instruction.is_type() &&
        nb::cast<size_t>(instruction.attr("num_qubits")) > *nativeWidth) {
      continue;
    }
    const auto properties = nb::cast<nb::dict>(target[nb::cast(operationName)]);
    const bool global = properties.contains(nb::none());
    const auto instructionType =
        instruction.is_type() ? nb::handle(instruction) : instruction.type();
    const auto rAngle = nativeRAngle(instruction, operationName);
    const bool isDelay = nb::isinstance(instruction, delayType);
    const auto nativeName =
        rAngle    ? std::optional<std::string>("r")
        : isDelay ? std::optional<std::string>("delay")
        : nb::isinstance(instruction, measureType)
            ? std::optional<std::string>("measure")
        : nb::isinstance(instruction, resetType)
            ? std::optional<std::string>("reset")
            : translation.nativeGateName(instruction, selectNamedControls);
    if (properties.empty() || nb::issubclass(instructionType, ignoredTypes) ||
        nativeName == "gphase") {
      if (selected && include) {
        throw nb::value_error(("Qiskit target operation " + quotedName() +
                               " has no native gate applicability")
                                  .c_str());
      }
      continue;
    }

    // Unsupported gates still identify physical sites, but cannot supply
    // routing edges. Directives were excluded above.
    if (activeSites != nullptr &&
        (instruction.is_type() ||
         nb::cast<size_t>(instruction.attr("num_qubits")) > 0)) {
      if (global) {
        hasGlobalDelay |= isDelay;
        hasGlobalInstruction |= !isDelay;
      }
      for (const auto [tuple, item] : properties) {
        if (!tuple.is_none()) {
          for (auto site : nb::borrow<nb::iterable>(tuple)) {
            activeSites->insert(nb::cast<Target::SiteId>(site));
          }
        }
      }
    }

    if (!include) {
      continue;
    }

    std::string reason;
    size_t numParameters = 0;
    std::vector<std::optional<double>> fixedParameters;
    std::vector<std::optional<Target::OperationCapability::ParameterBounds>>
        parameterBounds;
    if (nb::isinstance(instruction, controlledGateType) &&
        nb::cast<uint64_t>(instruction.attr("ctrl_state")) !=
            closedControlState(
                nb::cast<uint64_t>(instruction.attr("num_ctrl_qubits")))) {
      reason = "open controls";
    } else if (const auto alias = mlir::nativeGateAlias(operationName);
               !nativeName ||
               (alias && alias->canonicalName == "r" && !rAngle)) {
      reason = "custom or unsupported operation";
    } else if (operationName != *nativeName &&
               (*nativeName == "measure" || *nativeName == "reset" ||
                isDelay)) {
      reason = "custom operation name";
    } else {
      const nb::object parameters = instruction.attr("params");
      numParameters = nb::len(parameters);
      bool supported = true;
      for (auto value : nb::borrow<nb::iterable>(parameters)) {
        if (nb::isinstance(value, parameterExpressionType) &&
            nb::len(nb::borrow<nb::object>(value.attr("parameters"))) != 0) {
          fixedParameters.emplace_back(std::nullopt);
        } else {
          double number = 0.0;
          if (!nb::try_cast(value, number) || !std::isfinite(number)) {
            supported = false;
            break;
          }
          fixedParameters.emplace_back(number);
        }
      }
      // A fixed delay includes its time unit, which a numeric target
      // parameter cannot express.
      if (isDelay && (fixedParameters.size() != 1 || fixedParameters.front())) {
        supported = false;
      }
      if (supported &&
          nb::cast<bool>(target.attr("gate_has_angle_bounds")(operationName))) {
        for (const auto bound : {
                 -std::numeric_limits<double>::infinity(),
                 std::numeric_limits<double>::infinity(),
             }) {
          if (!nb::cast<bool>(target.attr("supported_angle_bound")(
                  operationName, std::vector<double>(numParameters, bound)))) {
            supported = false;
            break;
          }
        }
      }
      if (!supported && numParameters == 1 && fixedParameters.size() == 1 &&
          !fixedParameters[0] &&
          (*nativeName == "rxx" || *nativeName == "ryy" ||
           *nativeName == "rzx" || *nativeName == "rzz") &&
          nb::cast<bool>(target.attr("supported_angle_bound")(
              operationName, std::vector<double>{0.})) &&
          nb::cast<bool>(target.attr("supported_angle_bound")(
              operationName, std::vector<double>{std::numbers::pi / 2.}))) {
        // Public predicates prove that this useful interval is contained in
        // the target's interval; other bounded domains remain unsupported.
        parameterBounds.emplace_back(std::pair{0., std::numbers::pi / 2.});
        supported = true;
      }
      if (!supported) {
        reason = "parameter constraints";
      }
    }
    if (!reason.empty()) {
      auto message = "Cannot represent " + reason;
      message += " for ";
      message += quotedName();
      if (strict || selected) {
        throw nb::value_error(message.c_str());
      }
      message += "; omitting it from the compiler target";
      nb::module_::import_("warnings").attr("warn")(message);
      continue;
    }

    if (rAngle) {
      fixedParameters.insert(fixedParameters.begin(), rAngle);
      ++numParameters;
    }

    const auto arity = nb::cast<size_t>(instruction.attr("num_qubits"));
    std::vector<Target::SiteTuple> siteTuples;
    std::optional<uint64_t> operationDuration;
    std::optional<double> operationFidelity;
    if (activeSites != nullptr) {
      siteTuples.reserve(properties.size());
      for (const auto [tuple, item] : properties) {
        std::optional<uint64_t> duration;
        std::optional<double> fidelity;
        if (!item.is_none()) {
          duration = calibrationTime(item.attr("duration"));
          fidelity = calibrationFidelity(item.attr("error"));
        }
        if (tuple.is_none()) {
          operationDuration = duration;
          operationFidelity = fidelity;
          continue;
        }
        siteTuples.push_back(unwrap(Target::SiteTuple::create(
            nb::cast<std::vector<Target::SiteId>>(tuple), duration, fidelity)));
      }
      std::ranges::sort(siteTuples, [](const auto& lhs, const auto& rhs) {
        return std::ranges::lexicographical_compare(lhs.sites(), rhs.sites());
      });
    }
    // A global gate can also report calibration for individual placements.
    // Keep those placements first for lookup and retain the global fallback.
    if (global && !siteTuples.empty()) {
      operations.push_back(unwrap(Target::OperationCapability::create(
          operationName, arity, numParameters, std::exchange(siteTuples, {}),
          std::nullopt, std::nullopt, fixedParameters, nativeName,
          parameterBounds)));
    }
    auto capability = unwrap(Target::OperationCapability::create(
        operationName, arity, numParameters, std::move(siteTuples),
        operationDuration, operationFidelity, std::move(fixedParameters),
        nativeName, std::move(parameterBounds)));
    operations.push_back(std::move(capability));
  }
  if (operations.empty()) {
    throw nb::value_error(
        "Qiskit target has no representable native operations");
  }
  operations.push_back(unwrap(Target::OperationCapability::create(
      "gphase", Target::OperationCapability::Arity::fixed(0), 1)));
  // A global delay applies to the sites exposed by the other instructions.
  // It can also be the only instruction on a target.
  if (activeSites != nullptr &&
      (hasGlobalInstruction || (hasGlobalDelay && activeSites->empty()))) {
    const auto width = nb::cast<size_t>(target.attr("num_qubits"));
    for (size_t site = 0; site < width; ++site) {
      activeSites->insert(static_cast<Target::SiteId>(site));
    }
  }
  return Target::NativeOperations::fromOperations(operations);
}

[[nodiscard]] static mlir::CompilerTarget
readTarget(const VersionedTranslation& translation, nb::handle target,
           nb::handle operationNames, const std::optional<std::string>& name,
           bool strict) {
  using Target = mlir::CompilerTarget;
  size_t numQubits = 0;
  if (!nb::try_cast(target.attr("num_qubits"), numQubits) || numQubits == 0) {
    throw nb::value_error(
        "Qiskit target must have a known positive qubit count");
  }
  std::set<Target::SiteId> activeSites;
  const auto nativeOperations =
      readOperations(translation, target, operationNames, strict, &activeSites);
  const nb::object qubitProperties = target.attr("qubit_properties");
  const auto coherenceWidth =
      qubitProperties.is_none() ? 0U : nb::len(qubitProperties);
  std::vector<Target::Site> sites;
  sites.reserve(activeSites.size());
  for (const auto site : activeSites) {
    if (site < 0 || std::cmp_greater_equal(site, numQubits)) {
      throw nb::value_error(
          "Qiskit target placement exceeds its address width");
    }
    std::optional<uint64_t> t1;
    std::optional<uint64_t> t2;
    if (std::cmp_less(site, coherenceWidth)) {
      const nb::object properties = qubitProperties[static_cast<size_t>(site)];
      if (!properties.is_none()) {
        t1 = calibrationTime(properties.attr("t1"));
        t2 = calibrationTime(properties.attr("t2"));
      }
    }
    sites.push_back(unwrap(Target::Site::create(site, std::nullopt,
                                                t1 == 0 ? std::nullopt : t1,
                                                t2 == 0 ? std::nullopt : t2)));
  }
  numQubits = sites.size();
  if (numQubits == 0) {
    throw nb::value_error("Qiskit target has no addressable quantum sites");
  }
  std::set<Target::Coupling> couplings;
  bool allToAll = numQubits == 1;
  for (const auto& capability : nativeOperations.operations()) {
    if (capability.arity().value() != 2) {
      continue;
    }
    if (capability.siteTuples().empty()) {
      allToAll = true;
    }
    for (const auto& placement : capability.siteTuples()) {
      const auto tupleSites = placement.sites();
      couplings.emplace(std::min(tupleSites[0], tupleSites[1]),
                        std::max(tupleSites[0], tupleSites[1]));
    }
  }
  if (numQubits - 1 <= std::numeric_limits<size_t>::max() / numQubits &&
      couplings.size() == numQubits * (numQubits - 1) / 2) {
    allToAll = true;
  }
  const auto connectivity =
      allToAll
          ? Target::Connectivity::allToAll()
          : Target::Connectivity::fromCouplings(std::vector<Target::Coupling>(
                couplings.begin(), couplings.end()));
  const bool reportsTiming =
      llvm::any_of(sites,
                   [](const auto& site) { return site.hasCoherenceTimes(); }) ||
      llvm::any_of(nativeOperations.operations(), [](const auto& operation) {
        return operation.duration() ||
               llvm::any_of(operation.siteTuples(), [](const auto& tuple) {
                 return tuple.duration().has_value();
               });
      });
  const auto durationUnit =
      reportsTiming
          ? std::optional(unwrap(Target::DurationUnit::create("ps", 1.)))
          : std::nullopt;
  return unwrap(name ? Target::create(*name, sites, connectivity,
                                      nativeOperations, durationUnit)
                     : Target::create(sites, connectivity, nativeOperations,
                                      durationUnit));
}

static nb::object resolveTarget(nb::handle source,
                                std::optional<std::string>* name = nullptr) {
  auto target = nb::borrow<nb::object>(source);
  if (nb::isinstance(
          source, nb::module_::import_("qiskit.providers").attr("BackendV2"))) {
    target = source.attr("target");
    if (name != nullptr && !*name) {
      *name = nb::cast<std::string>(source.attr("name"));
    }
  }
  if (!nb::isinstance(
          target, nb::module_::import_("qiskit.transpiler").attr("Target"))) {
    throw nb::type_error("Expected a Qiskit Target or BackendV2");
  }
  return target;
}

mlir::CompilerTarget importTarget(nb::handle target, nb::handle operationNames,
                                  const std::optional<std::string>& name) {
  auto targetName = name;
  const auto resolved = resolveTarget(target, &targetName);
  return readTarget(*selectTranslation(), resolved, operationNames, targetName,
                    false);
}

mlir::CompilerTarget::NativeOperations
importNativeOperations(nb::handle target, nb::handle operationNames) {
  const auto translation = selectTranslation();
  return readOperations(*translation, resolveTarget(target), operationNames,
                        false, nullptr);
}

mlir::TargetEnvironment
importTargetEnvironment(nb::handle source, std::optional<size_t> nativeWidth,
                        bool strict) {
  using Target = mlir::CompilerTarget;
  if (nativeWidth == 0U) {
    throw nb::value_error("native_num_qubits must be positive");
  }
  const auto translation = selectTranslation();
  std::optional<std::string> name;
  const auto resolved = resolveTarget(source, nativeWidth ? nullptr : &name);
  auto target =
      nativeWidth
          ? unwrap(Target::forGateSet(readOperations(*translation, resolved,
                                                     nb::none(), strict,
                                                     nullptr, nativeWidth)))
          : readTarget(*translation, resolved, nb::none(), name, strict);
  return {target, translation->payloadSpecification(resolved)};
}

nb::object nativeGate(const std::string_view name, nb::handle standardGates,
                      const nb::list& parameters) {
  const auto alias = mlir::nativeGateAlias(mlir::canonicalOperationName(name));
  if (!alias || alias->numNativeParameters() != nb::len(parameters)) {
    return nb::none();
  }
  const auto circuit = nb::module_::import_("qiskit.circuit");
  nb::list arguments;
  size_t next = 0;
  for (const auto fixed : alias->parameters) {
    arguments.append(fixed ? nb::object(nb::float_(*fixed))
                           : nb::object(parameters[next++]));
  }
  const nb::object standard = standardGates[alias->canonicalName.data()];
  auto definition = circuit.attr("QuantumCircuit")(alias->numQubits);
  definition.attr("append")(standard.attr("base_class")(*arguments),
                            definition.attr("qubits"));
  definition.attr("global_phase") = alias->globalPhase;
  auto gate = circuit.attr("Gate")(nb::str(name.data(), name.size()),
                                   alias->numQubits, parameters);
  gate.attr("definition") = definition;
  return gate;
}

namespace {
/// One Qiskit instruction signature and its merged placement properties.
struct TargetInstruction {
  nb::object operation;
  bool isClass;
  size_t numQubits;
  size_t numParameters;
  std::vector<std::optional<double>> fixed;
  std::vector<std::optional<std::pair<double, double>>> bounds;
  nb::dict properties;
};
} // namespace

bool allowsClassicalAssignment(const mlir::PayloadSpecification& payload) {
  return llvm::any_of(payload.capabilities(), [](const auto& capability) {
    return capability.id == mlir::ProgramCapability::CLASSICAL_ASSIGNMENT &&
           capability.value == 0;
  });
}

nb::object backendTarget(const mlir::TargetEnvironment& environment,
                         const std::string& description) {
  using Target = mlir::CompilerTarget;
  const auto& target = environment.target();
  const auto subset = target.placeableSiteSubset();
  const auto placeable = subset ? llvm::ArrayRef(*subset) : target.siteIds();
  if (placeable.empty()) {
    return nb::none();
  }
  llvm::DenseSet<Target::SiteId> allowed;
  if (subset) {
    allowed.insert(placeable.begin(), placeable.end());
  }
  const auto placeableSite = [&](auto site) {
    return !subset || allowed.contains(site);
  };
  const auto& unit = target.durationUnit();
  const auto secondsPerTick = unit ? unit->seconds() : std::nullopt;
  const auto seconds =
      [secondsPerTick](std::optional<uint64_t> value) -> std::optional<double> {
    return value && secondsPerTick
               ? std::optional(static_cast<double>(*value) * *secondsPerTick)
               : std::nullopt;
  };

  const auto circuit = nb::module_::import_("qiskit.circuit");
  const auto library = nb::module_::import_("qiskit.circuit.library");
  const auto transpiler = nb::module_::import_("qiskit.transpiler");
  const auto qubitProperties =
      nb::module_::import_("qiskit.providers").attr("QubitProperties");
  const auto instructionProperties = transpiler.attr("InstructionProperties");
  const nb::object controlledGate = circuit.attr("ControlledGate");
  const auto standard =
      nb::cast<nb::dict>(library.attr("get_standard_gate_name_mapping")());
  // Index Qiskit gates by compiler name; exact spellings win (`p` over `u1`).
  llvm::StringMap<nb::object> standardByName;
  for (const auto [key, gate] : standard) {
    const auto name = nb::cast<std::string>(key);
    const auto canonical = mlir::canonicalOperationName(name);
    if (canonical == name) {
      standardByName[canonical] = nb::borrow(gate);
    } else {
      standardByName.try_emplace(canonical, nb::borrow(gate));
    }
  }

  llvm::MapVector<std::string, std::vector<TargetInstruction>,
                  llvm::StringMap<unsigned>>
      instructions;
  const auto add = [&](const Target::OperationCapability& capability,
                       const std::string& name, nb::object operation,
                       const nb::dict& placements) {
    const bool isClass = operation.is_type();
    const auto numQubits =
        isClass ? 0 : nb::cast<size_t>(operation.attr("num_qubits"));
    // Native alias gates omit their leading fixed parameters.
    const auto offset = isClass
                            ? 0
                            : capability.numParameters() -
                                  nb::len(nb::object(operation.attr("params")));
    const auto fixed = capability.fixedParameters().drop_front(
        std::min(offset, capability.fixedParameters().size()));
    const auto bounds = capability.parameterBounds().drop_front(
        std::min(offset, capability.parameterBounds().size()));
    auto& variants = instructions[name];
    const auto existing = llvm::find_if(variants, [&](const auto& other) {
      return other.isClass == isClass && other.numQubits == numQubits &&
             other.numParameters == capability.numParameters() &&
             llvm::equal(other.fixed, fixed) &&
             llvm::equal(other.bounds, bounds);
    });
    if (existing != variants.end()) {
      for (const auto [locus, value] : placements) {
        existing->properties.attr("setdefault")(locus, value);
      }
      return;
    }
    if (!isClass && !fixed.empty()) {
      operation = operation.attr("copy")();
      const auto parameters = nb::borrow<nb::list>(operation.attr("params"));
      nb::list values;
      for (const auto [index, value] : llvm::enumerate(fixed)) {
        values.append(value ? nb::object(nb::float_(*value))
                            : nb::object(parameters[index]));
      }
      operation.attr("params") = values;
    }
    // Variadic capabilities also seed controlled gates. Merging a later
    // placement into one signature must not change its siblings.
    auto properties = placements;
    if (capability.arity().kind() ==
        Target::OperationCapability::Arity::Kind::Variadic) {
      properties = nb::cast<nb::dict>(placements.attr("copy")());
    }
    variants.push_back({
        .operation = std::move(operation),
        .isClass = isClass,
        .numQubits = numQubits,
        .numParameters = capability.numParameters(),
        .fixed = {fixed.begin(), fixed.end()},
        .bounds = {bounds.begin(), bounds.end()},
        .properties = std::move(properties),
    });
  };

  for (const auto& capability : target.operations()) {
    if (capability.canonicalName() == "barrier") {
      continue;
    }
    const auto calibration = [&](const Target::SiteTuple* locus) -> nb::object {
      auto duration = locus ? locus->duration() : std::nullopt;
      auto fidelity = locus ? locus->fidelity() : std::nullopt;
      const auto time = seconds(duration ? duration : capability.duration());
      fidelity = fidelity ? fidelity : capability.fidelity();
      const auto error =
          fidelity ? std::optional(1. - *fidelity) : std::nullopt;
      return time || error ? instructionProperties(time, error) : nb::none();
    };
    nb::dict placements;
    if (capability.siteTuples().empty()) {
      placements[nb::none()] = calibration(nullptr);
    }
    for (const auto& placement : capability.siteTuples()) {
      if (llvm::all_of(placement.sites(), placeableSite)) {
        nb::tuple_builder sites(placement.sites().size());
        for (const auto site : placement.sites()) {
          sites.put(site);
        }
        placements[sites.commit()] = calibration(&placement);
      }
    }

    const bool variadic = capability.arity().kind() ==
                          Target::OperationCapability::Arity::Kind::Variadic;
    nb::object gate = nb::none();
    if (const auto alias = capability.nativeAlias()) {
      const auto fixed = capability.fixedParameters();
      nb::list parameters;
      for (const auto [index, value] : llvm::enumerate(alias->parameters)) {
        if (!value) {
          parameters.append(
              index < fixed.size() && fixed[index]
                  ? nb::object(nb::float_(*fixed[index]))
                  : circuit.attr("Parameter")("p" + std::to_string(index)));
        }
      }
      gate = nativeGate(capability.name().str(), standard, parameters);
    } else if (const auto found =
                   standardByName.find(capability.canonicalName());
               found != standardByName.end() &&
               nb::cast<size_t>(found->second.attr("num_qubits")) ==
                   capability.arity().value() &&
               nb::len(nb::object(found->second.attr("params"))) ==
                   capability.numParameters()) {
      gate = found->second;
    }
    if (gate.is_none()) {
      if (variadic) {
        continue;
      }
      nb::list parameters;
      for (size_t index = 0; index < capability.numParameters(); ++index) {
        parameters.append(
            circuit.attr("Parameter")("p" + std::to_string(index)));
      }
      gate = circuit.attr("Gate")(capability.canonicalName().str(),
                                  capability.arity().value(), parameters);
    }
    const auto baseName = nb::cast<std::string>(gate.attr("name"));
    add(capability, baseName, gate, placements);
    if (!variadic) {
      continue;
    }
    // A variadic gate also serves Qiskit's gates with closed controls on it.
    for (const auto [name, controlled] : standard) {
      if (nb::isinstance(controlled, controlledGate) &&
          !controlled.attr("base_gate").is_none() &&
          nb::cast<std::string>(controlled.attr("base_gate").attr("name")) ==
              baseName &&
          nb::len(nb::object(controlled.attr("params"))) ==
              capability.numParameters() &&
          nb::cast<uint64_t>(controlled.attr("ctrl_state")) ==
              (uint64_t{1} << nb::cast<size_t>(
                   controlled.attr("num_ctrl_qubits"))) -
                  1) {
        add(capability, nb::cast<std::string>(name), nb::borrow(controlled),
            placements);
      }
    }
    if (baseName == "x") {
      add(capability, "mcx", library.attr("MCXGate"), placements);
    } else if (baseName == "p") {
      add(capability, "mcphase", library.attr("MCPhaseGate"), placements);
    }
  }

  const auto width =
      static_cast<size_t>(*std::ranges::max_element(placeable)) + 1;
  nb::object coherence = nb::none();
  if (secondsPerTick &&
      llvm::any_of(target.sites(), [&](const Target::Site& site) {
        return site.hasCoherenceTimes() && placeableSite(site.id());
      })) {
    nb::list properties;
    const auto empty = qubitProperties();
    for (size_t index = 0; index < width; ++index) {
      properties.append(empty);
    }
    for (const auto& site : target.sites()) {
      if (site.hasCoherenceTimes() && placeableSite(site.id())) {
        properties[site.id()] =
            qubitProperties(nb::arg("t1") = seconds(site.t1()),
                            nb::arg("t2") = seconds(site.t2()));
      }
    }
    coherence = properties;
  }
  auto result = transpiler.attr("Target")(
      nb::arg("description") = description, nb::arg("num_qubits") = width,
      nb::arg("qubit_properties") = coherence);

  // Signature variants of one name get suffixes; the unrestricted one first.
  for (const auto& [baseName, variants] : instructions) {
    size_t suffix = 0;
    for (const bool restricted : {false, true}) {
      for (const auto& instruction : variants) {
        if (restricted !=
                (!instruction.fixed.empty() || !instruction.bounds.empty()) ||
            nb::len(instruction.properties) == 0) {
          continue;
        }
        auto name = baseName;
        if (suffix != 0) {
          while (instructions.contains(name + "_" + std::to_string(suffix))) {
            ++suffix;
          }
          name += "_" + std::to_string(suffix);
        }
        ++suffix;
        if (instruction.isClass) {
          result.attr("add_instruction")(instruction.operation,
                                         nb::arg("name") = name);
          continue;
        }
        result.attr("add_instruction")(
            instruction.operation, instruction.properties,
            nb::arg("name") = name,
            nb::arg("angle_bounds") = instruction.bounds.empty()
                                          ? nb::none()
                                          : nb::cast(instruction.bounds));
      }
    }
  }

  const auto& payload = environment.payloadSpecification();
  const auto support = mlir::mqt::PayloadControlSupport::forPayload(payload);
  using Feature = mlir::mqt::PayloadControlFeature;
  const auto addInstructionClass = [&](const char* name, const char* type) {
    result.attr("add_instruction")(circuit.attr(type), nb::arg("name") = name);
  };
  if (support.coversDepth(Feature::ForwardBranching, 1U)) {
    addInstructionClass("if_else", "IfElseOp");
  }
  if (support.coversDepth(Feature::CountedIteration, 1U)) {
    addInstructionClass("for_loop", "ForLoopOp");
  }
  if (support.coversDepth(Feature::ConditionalLoop, 1U)) {
    addInstructionClass("while_loop", "WhileLoopOp");
    addInstructionClass("break_loop", "BreakLoopOp");
    addInstructionClass("continue_loop", "ContinueLoopOp");
  }
  if (support.coversDepth(Feature::MultiwayBranching, 1U)) {
    addInstructionClass("switch_case", "SwitchCaseOp");
  }
  if (allowsClassicalAssignment(payload)) {
    addInstructionClass("store", "Store");
  }
  addInstructionClass("barrier", "Barrier");
  return result;
}

} // namespace mqt::bindings::qiskit
