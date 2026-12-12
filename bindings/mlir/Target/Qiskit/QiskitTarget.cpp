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
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mqt::bindings::qiskit {
namespace nb = nanobind;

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
