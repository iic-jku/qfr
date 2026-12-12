/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QiskitTranslation.h"

#include "mqt/Compiler/TargetEnvironment.h"

#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/JSON.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mqt::bindings::qiskit {

uint64_t closedControlState(const uint64_t controls) {
  if (controls == 0U || controls > std::numeric_limits<uint64_t>::digits) {
    throw std::runtime_error(
        "Qiskit control modifiers require between 1 and 64 controls");
  }
  return std::numeric_limits<uint64_t>::max() >>
         (std::numeric_limits<uint64_t>::digits - controls);
}

llvm::StringRef controlFlowCapability(ControlFlowKind kind) {
  using Capability = mlir::ProgramCapability;
  switch (kind) {
  case ControlFlowKind::IfElse:
    return Capability::FORWARD_BRANCHING;
  case ControlFlowKind::For:
    return Capability::COUNTED_ITERATION;
  case ControlFlowKind::While:
    return Capability::CONDITIONAL_LOOP;
  case ControlFlowKind::Switch:
    return Capability::MULTIWAY_BRANCHING;
  case ControlFlowKind::Box:
  case ControlFlowKind::Break:
  case ControlFlowKind::Continue:
    return {};
  }
  llvm_unreachable("unknown Qiskit control-flow kind");
}

void ParameterGroupRegistry::add(const ParameterGroup& group) {
  const auto [known, inserted] = groups.try_emplace(group.identity, group);
  if (inserted) {
    if (group.size > MAX_PARAMETER_GROUP_SIZE - totalSize) {
      throw std::runtime_error(
          "Qiskit circuit translation supports at most " +
          std::to_string(MAX_PARAMETER_GROUP_SIZE) +
          " elements across all distinct parameter vectors");
    }
    totalSize += group.size;
    return;
  }
  if (known->second.name != group.name || known->second.size != group.size) {
    throw std::runtime_error(
        "one Qiskit parameter group has conflicting metadata");
  }
}

void validateRegisterName(const llvm::StringRef name, llvm::StringSet<>& names,
                          const std::string_view kind) {
  if (name.contains('\0') || !llvm::json::isUTF8(name)) {
    throw std::runtime_error(
        "Qiskit register names must be UTF-8 without null characters");
  }
  if (name.empty() || !names.insert(name).second) {
    throw std::runtime_error("Qiskit requires unique, non-empty " +
                             std::string(kind) + " register names");
  }
}

uint32_t validateRegisterLayout(const std::vector<Register>& registers,
                                const uint32_t total,
                                const std::string_view kind) {
  llvm::StringSet<> names;
  for (const auto& reg : registers) {
    validateRegisterName(reg.name, names, kind);
    if (reg.bits.empty()) {
      throw std::runtime_error("Qiskit does not support empty " +
                               std::string(kind) + " registers");
    }
  }
  const auto loose = registers.empty() ? total : registers.front().bits.front();
  uint32_t expected = loose;
  for (const auto& reg : registers) {
    for (const auto bit : reg.bits) {
      if (bit >= total || bit != expected) {
        throw std::runtime_error("Qiskit circuit translation requires loose " +
                                 std::string(kind) +
                                 " bits before contiguous registers");
      }
      ++expected;
    }
  }
  if (expected != total) {
    throw std::runtime_error("Qiskit circuit translation requires loose " +
                             std::string(kind) +
                             " bits before contiguous registers");
  }
  return loose;
}

} // namespace mqt::bindings::qiskit
