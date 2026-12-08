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

// Each minor compiles this implementation with its own C API headers and table.
#include "mqt/Compiler/NativeGates.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "Qiskit.h"
#include "QiskitTranslation.h"
#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/complex.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/vector.h"
#include "qiskit/complex.h"
#include "qiskit/version.h"
#include <qiskit.h> // Must precede the extension function table.
#include <qiskit/funcs_py.h>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

// Qiskit's generated extension-table macros expand to C function-pointer casts
// and indexed table access at every call site. The headers are vendored
// byte-for-byte, so the diagnostics cannot be fixed there. This source contains
// the complete version-specific native API surface; translation-unit scope is
// the smallest containment that does not duplicate every generated signature.
// Private native types must remain local to each minor's C API table.
// NOLINTBEGIN(misc-anonymous-namespace-in-header)
// NOLINTBEGIN(cppcoreguidelines-pro-type-cstyle-cast)
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

namespace mqt::bindings::qiskit {
namespace nb = nanobind;

static_assert(QISKIT_VERSION_MAJOR == 2,
              "Qiskit translation supports major version 2");

constexpr size_t MAX_EXPRESSION_DEPTH = 64U;
constexpr size_t MAX_EXPRESSION_NODES = 16384U;
constexpr size_t MAX_ANNOTATED_OPERATION_DEPTH = 64U;

[[nodiscard]] static nb::object pythonAttribute(const nb::handle object,
                                                const char* name,
                                                const std::string_view error) {
  try {
    return nb::borrow<nb::object>(object).attr(name);
  } catch (const nb::python_error&) {
    throw std::runtime_error(std::string(error));
  }
}

[[nodiscard]] static std::string pythonText(const nb::handle object,
                                            const std::string_view error) {
  try {
    return nb::cast<std::string>(nb::str(object));
  } catch (const nb::python_error&) {
    throw std::runtime_error(std::string(error));
  }
}

[[nodiscard]] static std::string pythonHex(const nb::handle object,
                                           const std::string_view error) {
  try {
    return nb::cast<std::string>(nb::builtins()["hex"](object));
  } catch (const nb::python_error&) {
    throw std::runtime_error(std::string(error));
  }
}

[[nodiscard]] static std::string
pythonStringAttribute(const nb::handle object, const char* name,
                      const std::string_view error) {
  auto text = pythonText(pythonAttribute(object, name, error), error);
  if (text.find('\0') != std::string::npos) {
    throw std::runtime_error("Qiskit names cannot contain null characters");
  }
  return text;
}

[[nodiscard]] static uint64_t
pythonUnsignedAttribute(const nb::handle object, const char* name,
                        const std::string_view error) {
  const auto attribute = pythonAttribute(object, name, error);
  uint64_t result = 0;
  if (!nb::try_cast(attribute, result)) {
    throw std::runtime_error(std::string(error));
  }
  return result;
}

[[nodiscard]] static llvm::APInt
pythonUnsignedValue(const nb::handle object, const uint32_t width,
                    const std::string_view error) {
  if (!nb::isinstance<nb::int_>(object)) {
    throw std::runtime_error(std::string(error));
  }
  // Most values fit 64 bits; wider ones go through their hexadecimal text.
  if (uint64_t value = 0; nb::try_cast(object, value)) {
    llvm::APInt result(64U, value);
    if (result.getActiveBits() > width) {
      throw std::runtime_error(std::string(error));
    }
    return result;
  }
  const auto text = pythonHex(object, error);
  auto value = llvm::StringRef(text);
  llvm::APInt result;
  if (!value.consume_front("0x") || value.getAsInteger(16, result) ||
      result.getActiveBits() > width) {
    throw std::runtime_error(std::string(error));
  }
  return result;
}

[[nodiscard]] static nb::object pythonInteger(const llvm::APInt& value,
                                              const std::string_view error) {
  const auto text = llvm::toString(value, 16, false);
  try {
    return nb::builtins()["int"](nb::str(text.c_str()), nb::int_(16));
  } catch (const nb::python_error&) {
    throw std::runtime_error(std::string(error));
  }
}

[[nodiscard]] static nb::object pythonUuid(const nb::handle uuidType,
                                           const llvm::APInt& identity) {
  return uuidType(nb::arg("int") =
                      pythonInteger(identity, "invalid parameter identity"));
}

[[noreturn]] static void throwPythonError(const std::string_view message) {
  const nb::python_error error;
  throw std::runtime_error(std::string(message) + ": " + error.what());
}

[[noreturn]] static void throwPythonError(const std::string_view message,
                                          const nb::python_error& error) {
  throw std::runtime_error(std::string(message) + ": " + error.what());
}

static void checkExitCode(const QkExitCode code,
                          const std::string_view operation) {
  if (code != QkExitCode_Success) {
    throw std::runtime_error(std::string(operation) +
                             " failed with Qiskit C API exit code " +
                             std::to_string(static_cast<unsigned int>(code)));
  }
}

[[nodiscard]] static OperationKind normalizeKind(const QkOperationKind kind) {
  switch (kind) {
  case QkOperationKind_Gate:
    return OperationKind::Gate;
  case QkOperationKind_Barrier:
    return OperationKind::Barrier;
  case QkOperationKind_Delay:
    return OperationKind::Delay;
  case QkOperationKind_Measure:
    return OperationKind::Measure;
  case QkOperationKind_Reset:
    return OperationKind::Reset;
  case QkOperationKind_Unitary:
    return OperationKind::Unitary;
  case QkOperationKind_ControlFlow:
    return OperationKind::ControlFlow;
  case QkOperationKind_PauliProductMeasurement:
  case QkOperationKind_PauliProductRotation:
  case QkOperationKind_Unknown:
    return OperationKind::Unknown;
  }
  return OperationKind::Unknown;
}

#if QISKIT_VERSION_MINOR >= 6
[[nodiscard]] static std::optional<Parameter>
normalizeNativeNumber(const QkParam* parameter) {
  if (qk_param_kind(parameter) != QkParamKind_Real) {
    return std::nullopt;
  }
  const auto value = qk_param_as_real(parameter);
  if (!std::isfinite(value)) {
    throw std::runtime_error("Qiskit returned a non-finite parameter");
  }
  return Parameter::number(value);
}
#endif

namespace {
/// Python modules and types that one import or export call resolves once.
struct PythonTypes {
  nb::object circuit = nb::module_::import_("qiskit.circuit");
  nb::object library = nb::module_::import_("qiskit.circuit.library");
  nb::object expr = nb::module_::import_("qiskit.circuit.classical.expr");
  nb::object classicalTypes =
      nb::module_::import_("qiskit.circuit.classical.types");
  nb::object uuid = nb::module_::import_("uuid").attr("UUID");
  nb::object parameter = circuit.attr("Parameter");
  nb::object parameterVectorElement = circuit.attr("ParameterVectorElement");
  nb::object gate = circuit.attr("Gate");
  nb::object controlledGate = circuit.attr("ControlledGate");
  nb::object store = circuit.attr("Store");
  nb::object clbit = circuit.attr("Clbit");
  nb::object classicalRegister = circuit.attr("ClassicalRegister");
  nb::object unitaryGate = library.attr("UnitaryGate");
  nb::object permutationGate = library.attr("PermutationGate");
  nb::object expression = expr.attr("Expr");
};
using SharedPythonTypes = std::shared_ptr<const PythonTypes>;
} // namespace

/// Normalize a parameter or number. Only circuit inputs need their `identity`.
[[nodiscard]] static Parameter
normalizePythonParameterLeaf(const PythonTypes& types,
                             const nb::handle parameter, const bool identity) {
  if (nb::hasattr(parameter, "name") &&
      nb::isinstance(parameter, types.parameter)) {
    auto name = pythonStringAttribute(
        parameter, "name", "Qiskit parameter has an invalid symbol name");
    if (name.empty()) {
      throw std::runtime_error("Qiskit parameter has an empty symbol name");
    }
    std::optional<std::string> inputId;
    if (identity) {
      const auto uuid = pythonAttribute(parameter, "uuid",
                                        "Qiskit parameter has no identity");
      inputId = llvm::toString(
          pythonUnsignedValue(
              pythonAttribute(uuid, "int",
                              "Qiskit parameter identity is not a UUID"),
              128U, "Qiskit parameter identity does not fit in 128 bits"),
          16, false);
    }
    if (!nb::isinstance(parameter, types.parameterVectorElement)) {
      return Parameter::symbol(std::move(name), std::nullopt,
                               std::move(inputId));
    }

    const auto vector = pythonAttribute(
        parameter, "vector", "Qiskit parameter-vector element has no vector");
    auto groupName = pythonStringAttribute(
        vector, "name", "Qiskit parameter vector has an invalid name");
    auto groupIdentity =
        pythonText(pythonAttribute(vector, "uuid",
                                   "Qiskit parameter vector has no identity"),
                   "Qiskit parameter vector has an invalid identity");
    const auto groupIndex = pythonUnsignedAttribute(
        parameter, "index",
        "Qiskit parameter-vector element has an invalid index");
    size_t groupSize = 0U;
    try {
      groupSize = nb::len(vector);
    } catch (const nb::python_error& error) {
      throwPythonError("Qiskit parameter vector has an invalid size", error);
    }
    if (groupIdentity.empty() ||
        groupIdentity.find('\0') != std::string::npos ||
        name != groupName + "[" + std::to_string(groupIndex) + "]") {
      throw std::runtime_error(
          "Qiskit parameter-vector element has invalid group metadata");
    }
    return Parameter::symbol(std::move(name),
                             ParameterGroup{
                                 .identity = std::move(groupIdentity),
                                 .name = std::move(groupName),
                                 .index = groupIndex,
                                 .size = groupSize,
                             },
                             std::move(inputId));
  }

  double number = 0.0;
  if (nb::try_cast(parameter, number)) {
    if (!std::isfinite(number)) {
      throw std::runtime_error("Qiskit returned a non-finite parameter");
    }
    return Parameter::number(number);
  }

  std::complex<double> complexNumber;
  if (nb::try_cast(parameter, complexNumber)) {
    if (!std::isfinite(complexNumber.real()) ||
        !std::isfinite(complexNumber.imag())) {
      throw std::runtime_error("Qiskit returned a non-finite parameter");
    }
    if (complexNumber.imag() != 0.0) {
      throw std::runtime_error(
          "Qiskit parameter expressions with complex values are not "
          "supported");
    }
    return Parameter::number(complexNumber.real());
  }

  throw std::runtime_error(
      "Qiskit parameter expression contains an unsupported operand");
}

namespace {
struct ParsedParameter {
  Parameter value;
  size_t depth = 1U;
  std::vector<std::tuple<Parameter, size_t, bool>> sumTerms;
};
} // namespace

[[noreturn]] static void throwParameterExpressionSizeError() {
  throw std::runtime_error(
      "Qiskit parameter expression exceeds the supported " +
      std::to_string(MAX_PARAMETER_EXPRESSION_NODES) + "-node size");
}

[[noreturn]] static void throwParameterExpressionDepthError() {
  throw std::runtime_error(
      "Qiskit parameter expression exceeds the supported " +
      std::to_string(MAX_PARAMETER_EXPRESSION_DEPTH) + "-level nesting depth");
}

static void countParameterExpressionNode(size_t& nodeCount) {
  if (nodeCount >= MAX_PARAMETER_EXPRESSION_NODES) {
    throwParameterExpressionSizeError();
  }
  ++nodeCount;
}

/// Balance additive replay chains before constructing nested expressions.
static void finishParameterSum(ParsedParameter& parameter) {
  auto& terms = parameter.sumTerms;
  if (terms.empty()) {
    return;
  }
  for (size_t stride = 1U; stride < terms.size(); stride *= 2U) {
    for (size_t index = 0U; index + stride < terms.size();
         index += 2U * stride) {
      auto& [left, depth, leftNegative] = terms[index];
      auto& [right, rightDepth, rightNegative] = terms[index + stride];
      depth = std::max(depth, rightDepth) + 1U;
      if (depth > MAX_PARAMETER_EXPRESSION_DEPTH) {
        throwParameterExpressionDepthError();
      }
      left = Parameter::binary(leftNegative == rightNegative
                                   ? BinaryParameterKind::Add
                                   : BinaryParameterKind::Subtract,
                               std::move(left), std::move(right));
    }
  }
  // The first term is positive; subtractions only negate right-hand terms.
  parameter.value = std::move(std::get<0>(terms.front()));
  parameter.depth = std::get<1>(terms.front());
  terms.clear();
}

[[nodiscard]] static ParsedParameter takeParameterExpressionOperand(
    const PythonTypes& types, const nb::handle operand,
    std::vector<ParsedParameter>& stack, size_t& nodeCount) {
  if (operand.is_none()) {
    if (stack.empty()) {
      throw std::runtime_error(
          "Qiskit parameter expression replay has too few operands");
    }
    auto result = std::move(stack.back());
    stack.pop_back();
    return result;
  }
  countParameterExpressionNode(nodeCount);
  return {.value = normalizePythonParameterLeaf(types, operand, false)};
}

[[nodiscard]] static std::string parameterOpcode(const nb::handle replayEntry) {
  auto opcode = pythonText(
      pythonAttribute(replayEntry, "op",
                      "Qiskit parameter replay entry has no operation"),
      "Qiskit parameter replay entry has an invalid operation");
  constexpr std::string_view prefix = "OpCode.";
  if (opcode.starts_with(prefix)) {
    opcode.erase(0U, prefix.size());
  }
  return opcode;
}

[[nodiscard]] static bool
isUnaryParameterOpcode(const std::string_view opcode) {
  return opcode == "NEG" || opcode == "SIN" || opcode == "COS" ||
         opcode == "TAN" || opcode == "ASIN" || opcode == "ACOS" ||
         opcode == "ATAN" || opcode == "EXP" || opcode == "LOG" ||
         opcode == "ABS" || opcode == "CONJ" || opcode == "CONJUGATE";
}

[[nodiscard]] static UnaryParameterKind
unaryParameterKind(const std::string_view opcode) {
  if (opcode == "NEG") {
    return UnaryParameterKind::Negate;
  }
  if (opcode == "SIN") {
    return UnaryParameterKind::Sin;
  }
  if (opcode == "COS") {
    return UnaryParameterKind::Cos;
  }
  if (opcode == "TAN") {
    return UnaryParameterKind::Tan;
  }
  if (opcode == "ASIN") {
    return UnaryParameterKind::ArcSin;
  }
  if (opcode == "ACOS") {
    return UnaryParameterKind::ArcCos;
  }
  if (opcode == "ATAN") {
    return UnaryParameterKind::ArcTan;
  }
  if (opcode == "EXP") {
    return UnaryParameterKind::Exp;
  }
  if (opcode == "LOG") {
    return UnaryParameterKind::Log;
  }
  if (opcode == "ABS") {
    return UnaryParameterKind::Abs;
  }
  return UnaryParameterKind::Conjugate;
}

[[nodiscard]] static bool
isBinaryParameterOpcode(const std::string_view opcode) {
  return opcode == "ADD" || opcode == "SUB" || opcode == "MUL" ||
         opcode == "DIV" || opcode == "POW" || opcode == "RSUB" ||
         opcode == "RDIV" || opcode == "RPOW";
}

[[nodiscard]] static BinaryParameterKind
binaryParameterKind(const std::string_view opcode) {
  if (opcode == "ADD") {
    return BinaryParameterKind::Add;
  }
  if (opcode == "SUB" || opcode == "RSUB") {
    return BinaryParameterKind::Subtract;
  }
  if (opcode == "MUL") {
    return BinaryParameterKind::Multiply;
  }
  if (opcode == "DIV" || opcode == "RDIV") {
    return BinaryParameterKind::Divide;
  }
  return BinaryParameterKind::Power;
}

[[nodiscard]] static Parameter
normalizePythonParameter(const PythonTypes& types, const nb::handle parameter,
                         const bool identity = false) {
  if (nb::hasattr(parameter, "name")) {
    return normalizePythonParameterLeaf(types, parameter, identity);
  }

  bool hasTrackedSymbols = false;
  if (nb::hasattr(parameter, "parameters")) {
    const auto parameters = pythonAttribute(
        parameter, "parameters",
        "Qiskit parameter expression has no tracked-symbol set");
    try {
      hasTrackedSymbols = nb::len(parameters) != 0U;
    } catch (const nb::python_error& error) {
      throwPythonError(
          "Qiskit parameter expression tracked-symbol set is not sized", error);
    }
  }
  if (!hasTrackedSymbols) {
    return normalizePythonParameterLeaf(types, parameter, identity);
  }

  const auto replay = pythonAttribute(
      parameter, "_qpy_replay",
      "Qiskit parameter expression does not expose its operation replay");
  size_t replaySize = 0U;
  try {
    replaySize = nb::len(replay);
  } catch (const nb::python_error& error) {
    throwPythonError("Qiskit parameter expression replay is not sized", error);
  }
  if (replaySize == 0U) {
    throw std::runtime_error("Qiskit parameter expression replay is empty");
  }
  if (replaySize > MAX_PARAMETER_EXPRESSION_NODES) {
    throwParameterExpressionSizeError();
  }

  size_t nodeCount = 0U;
  std::vector<ParsedParameter> stack;
  stack.reserve(replaySize);
  try {
    for (const nb::handle replayEntry : nb::iter(replay)) {
      const auto opcode = parameterOpcode(replayEntry);
      if (opcode == "SIGN" || opcode == "GRAD" || opcode == "SUBSTITUTE") {
        throw std::runtime_error("Qiskit parameter expression operation '" +
                                 opcode + "' is not supported");
      }
      const auto lhs =
          pythonAttribute(replayEntry, "lhs",
                          "Qiskit parameter replay entry has no left operand");
      const auto rhs =
          pythonAttribute(replayEntry, "rhs",
                          "Qiskit parameter replay entry has no right operand");
      if (isUnaryParameterOpcode(opcode)) {
        if (!rhs.is_none()) {
          throw std::runtime_error(
              "Qiskit unary parameter replay entry has a right operand");
        }
        auto operand =
            takeParameterExpressionOperand(types, lhs, stack, nodeCount);
        finishParameterSum(operand);
        countParameterExpressionNode(nodeCount);
        ++operand.depth;
        if (operand.depth > MAX_PARAMETER_EXPRESSION_DEPTH) {
          throwParameterExpressionDepthError();
        }
        operand.value = Parameter::unary(unaryParameterKind(opcode),
                                         std::move(operand.value));
        stack.push_back(std::move(operand));
        continue;
      }
      if (!isBinaryParameterOpcode(opcode)) {
        throw std::runtime_error("Qiskit parameter expression operation '" +
                                 opcode + "' is not supported");
      }
      auto right = takeParameterExpressionOperand(types, rhs, stack, nodeCount);
      auto left = takeParameterExpressionOperand(types, lhs, stack, nodeCount);
      if (opcode == "RSUB" || opcode == "RDIV" || opcode == "RPOW") {
        std::swap(left, right);
      }
      countParameterExpressionNode(nodeCount);
      if (opcode == "ADD" || opcode == "SUB" || opcode == "RSUB") {
        const auto subtract = opcode != "ADD";
        if (left.sumTerms.empty()) {
          left.sumTerms.emplace_back(std::move(left.value), left.depth, false);
        }
        if (right.sumTerms.empty()) {
          left.sumTerms.emplace_back(std::move(right.value), right.depth,
                                     subtract);
        } else {
          for (auto& [value, depth, negative] : right.sumTerms) {
            left.sumTerms.emplace_back(std::move(value), depth,
                                       negative != subtract);
          }
        }
        stack.push_back(std::move(left));
        continue;
      }
      finishParameterSum(left);
      finishParameterSum(right);
      const auto depth = std::max(left.depth, right.depth) + 1U;
      if (depth > MAX_PARAMETER_EXPRESSION_DEPTH) {
        throwParameterExpressionDepthError();
      }
      stack.push_back({
          .value =
              Parameter::binary(binaryParameterKind(opcode),
                                std::move(left.value), std::move(right.value)),
          .depth = depth,
      });
    }
  } catch (const nb::python_error& error) {
    throwPythonError("Qiskit parameter expression replay is not iterable",
                     error);
  }
  if (stack.size() != 1U) {
    throw std::runtime_error(
        "Qiskit parameter expression replay leaves multiple results");
  }
  finishParameterSum(stack.back());
  return std::move(stack.back().value);
}

[[nodiscard]] static uint64_t closedControlState(const uint64_t controls) {
  if (controls == 0U || controls > std::numeric_limits<uint64_t>::digits) {
    throw std::runtime_error(
        "Qiskit control modifiers require between 1 and 64 controls");
  }
  return std::numeric_limits<uint64_t>::max() >>
         (std::numeric_limits<uint64_t>::digits - controls);
}

static void appendControlModifier(const nb::handle object,
                                  std::vector<GateModifier>& modifiers) {
  const auto controls = pythonUnsignedAttribute(
      object, "num_ctrl_qubits",
      "Qiskit control modifier has an invalid control count");
  const auto closedState = closedControlState(controls);
  const auto state = pythonUnsignedAttribute(
      object, "ctrl_state", "Qiskit control modifier has an invalid state");
  if (state != closedState) {
    throw std::runtime_error(
        "Qiskit circuit import does not support open-control modifiers");
  }
  modifiers.push_back({
      .kind = GateModifierKind::Control,
      .numControls = static_cast<uint32_t>(controls),
      .exponent = {},
  });
}

[[nodiscard]] static bool canUnwrapControl(const nb::handle operation) {
  if (!nb::hasattr(operation, "base_gate")) {
    return false;
  }
  const auto qubits = pythonUnsignedAttribute(
      operation, "num_qubits", "Qiskit controlled gate has an invalid width");
  const auto controls = pythonUnsignedAttribute(
      operation, "num_ctrl_qubits",
      "Qiskit controlled gate has an invalid control count");
  const auto base = pythonAttribute(operation, "base_gate",
                                    "Qiskit controlled gate has no base");
  const auto targets = pythonUnsignedAttribute(
      base, "num_qubits", "Qiskit base gate has an invalid width");
  // MCMT's base gate acts on each target, not on the whole target register.
  if (controls > qubits || targets != qubits - controls) {
    return false;
  }
  // Open controls use Qiskit's X-conjugated circuit definition.
  return pythonUnsignedAttribute(
             operation, "ctrl_state",
             "Qiskit controlled gate has an invalid state") ==
         closedControlState(controls);
}

[[nodiscard]] static nb::object terminalPythonGate(const nb::handle operation,
                                                   const size_t depth = 0U) {
  if (depth >= MAX_ANNOTATED_OPERATION_DEPTH) {
    throw std::runtime_error(
        "Qiskit annotated operations exceed the nesting limit of 64");
  }
  if (nb::hasattr(operation, "base_op")) {
    return terminalPythonGate(
        pythonAttribute(operation, "base_op",
                        "Qiskit annotated operation has no base"),
        depth + 1U);
  }
  if (canUnwrapControl(operation)) {
    return terminalPythonGate(
        pythonAttribute(operation, "base_gate",
                        "Qiskit controlled gate has no base"),
        depth + 1U);
  }
  return nb::borrow<nb::object>(operation);
}

[[nodiscard]] static bool isPythonStore(const PythonTypes& types,
                                        const nb::handle operation) {
  return nb::isinstance(operation, types.store);
}

[[nodiscard]] static nb::object
pythonStandardGateIdentity(nb::handle operation) {
  const auto baseClass = pythonAttribute(
      operation, "base_class", "Qiskit Gate does not expose its base class");
  return pythonAttribute(baseClass, "_standard_gate",
                         "Qiskit Gate base class has no standard identity");
}

static void normalizePythonModifier(const PythonTypes& types,
                                    const nb::handle modifier,
                                    std::vector<GateModifier>& modifiers) {
  const auto type = pythonAttribute(modifier, "__class__",
                                    "Qiskit modifier does not expose its type");
  const auto name = pythonStringAttribute(
      type, "__name__", "Qiskit modifier has an invalid type name");
  if (name == "InverseModifier") {
    modifiers.push_back({
        .kind = GateModifierKind::Inverse,
        .numControls = 0,
        .exponent = {},
    });
    return;
  }
  if (name == "ControlModifier") {
    appendControlModifier(modifier, modifiers);
    return;
  }
  if (name == "PowerModifier") {
    auto power = pythonAttribute(modifier, "power",
                                 "Qiskit power modifier has no exponent");
    modifiers.push_back({
        .kind = GateModifierKind::Power,
        .exponent = normalizePythonParameter(types, power),
    });
    return;
  }
  throw std::runtime_error("unsupported Qiskit operation modifier '" + name +
                           "'");
}

static void normalizePythonGate(const PythonTypes& types,
                                const nb::handle operation, Instruction& result,
                                const size_t depth = 0U) {
  if (depth >= MAX_ANNOTATED_OPERATION_DEPTH) {
    throw std::runtime_error(
        "Qiskit annotated operations exceed the nesting limit of 64");
  }
  if (nb::hasattr(operation, "base_op")) {
    const auto base = pythonAttribute(operation, "base_op",
                                      "Qiskit annotated operation has no base");
    normalizePythonGate(types, base, result, depth + 1U);
    const auto modifiers = pythonAttribute(
        operation, "modifiers", "Qiskit annotated operation has no modifiers");
    try {
      for (const nb::handle modifier : nb::iter(modifiers)) {
        normalizePythonModifier(types, modifier, result.modifiers);
      }
    } catch (const nb::python_error& error) {
      throwPythonError("Qiskit operation modifiers are not iterable", error);
    }
    return;
  }

  if (canUnwrapControl(operation)) {
    const auto name = pythonStringAttribute(
        operation, "name", "Qiskit controlled gate has an invalid name");
    if (name == "cu") {
      // CU's fourth parameter is a phase on its controlled U decomposition;
      // flattening it to U plus a generic control would lose that parameter.
      result.name = name;
      return;
    }
    const auto base = pythonAttribute(operation, "base_gate",
                                      "Qiskit controlled gate has no base");
    normalizePythonGate(types, base, result, depth + 1U);
    appendControlModifier(operation, result.modifiers);
    return;
  }

  result.name = pythonStringAttribute(operation, "name",
                                      "Qiskit operation has an invalid name");
}

namespace {
struct VersionGate {
  constexpr VersionGate(const std::string_view name, const QkGate native,
                        const StandardGateMapping translation)
      : name(name), native(native), translation(translation) {}

  std::string_view name;
  QkGate native;
  StandardGateMapping translation;
};
} // namespace

[[nodiscard]] static const auto& gateMap() {
  using Gate = mlir::qc::StandardGate;
  static const std::array GATES{
      VersionGate{"global_phase", QkGate_GlobalPhase, {Gate::GPhase, 0}},
      VersionGate{"h", QkGate_H, {Gate::H, 0}},
      VersionGate{"id", QkGate_I, {Gate::Id, 0}},
      VersionGate{"x", QkGate_X, {Gate::X, 0}},
      VersionGate{"y", QkGate_Y, {Gate::Y, 0}},
      VersionGate{"z", QkGate_Z, {Gate::Z, 0}},
      VersionGate{"p", QkGate_Phase, {Gate::P, 0}},
      VersionGate{"r", QkGate_R, {Gate::R, 0}},
      VersionGate{"rx", QkGate_RX, {Gate::RX, 0}},
      VersionGate{"ry", QkGate_RY, {Gate::RY, 0}},
      VersionGate{"rz", QkGate_RZ, {Gate::RZ, 0}},
      VersionGate{"s", QkGate_S, {Gate::S, 0}},
      VersionGate{"sdg", QkGate_Sdg, {Gate::Sdg, 0}},
      VersionGate{"sx", QkGate_SX, {Gate::SX, 0}},
      VersionGate{"sxdg", QkGate_SXdg, {Gate::SXdg, 0}},
      VersionGate{"t", QkGate_T, {Gate::T, 0}},
      VersionGate{"tdg", QkGate_Tdg, {Gate::Tdg, 0}},
      VersionGate{"u", QkGate_U, {Gate::U, 0}},
      VersionGate{"u1", QkGate_U1, {Gate::P, 0}},
      VersionGate{"u2", QkGate_U2, {Gate::U2, 0}},
      VersionGate{"u3", QkGate_U3, {Gate::U, 0}},
      VersionGate{"ch", QkGate_CH, {Gate::H, 1}},
      VersionGate{"cx", QkGate_CX, {Gate::X, 1}},
      VersionGate{"cy", QkGate_CY, {Gate::Y, 1}},
      VersionGate{"cz", QkGate_CZ, {Gate::Z, 1}},
      VersionGate{"dcx", QkGate_DCX, {Gate::DCX, 0}},
      VersionGate{"ecr", QkGate_ECR, {Gate::ECR, 0}},
      VersionGate{"swap", QkGate_Swap, {Gate::SWAP, 0}},
      VersionGate{"iswap", QkGate_ISwap, {Gate::iSWAP, 0}},
      VersionGate{"cp", QkGate_CPhase, {Gate::P, 1}},
      VersionGate{"crx", QkGate_CRX, {Gate::RX, 1}},
      VersionGate{"cry", QkGate_CRY, {Gate::RY, 1}},
      VersionGate{"crz", QkGate_CRZ, {Gate::RZ, 1}},
      VersionGate{"cs", QkGate_CS, {Gate::S, 1}},
      VersionGate{"csdg", QkGate_CSdg, {Gate::Sdg, 1}},
      VersionGate{"csx", QkGate_CSX, {Gate::SX, 1}},
      VersionGate{"cu", QkGate_CU, {Gate::CU, 0}},
      VersionGate{"cu1", QkGate_CU1, {Gate::P, 1}},
      VersionGate{"cu3", QkGate_CU3, {Gate::U, 1}},
      VersionGate{"rxx", QkGate_RXX, {Gate::RXX, 0}},
      VersionGate{"ryy", QkGate_RYY, {Gate::RYY, 0}},
      VersionGate{"rzz", QkGate_RZZ, {Gate::RZZ, 0}},
      VersionGate{"rzx", QkGate_RZX, {Gate::RZX, 0}},
      VersionGate{"xx_minus_yy", QkGate_XXMinusYY, {Gate::XXMinusYY, 0}},
      VersionGate{"xx_plus_yy", QkGate_XXPlusYY, {Gate::XXPlusYY, 0}},
      VersionGate{"ccx", QkGate_CCX, {Gate::X, 2}},
      VersionGate{"ccz", QkGate_CCZ, {Gate::Z, 2}},
      VersionGate{"cswap", QkGate_CSwap, {Gate::SWAP, 1}},
      VersionGate{"rccx", QkGate_RCCX, {Gate::RCCX, 0}},
      VersionGate{"mcx", QkGate_C3X, {Gate::X, 3}},
      VersionGate{"c3sx", QkGate_C3SX, {Gate::SX, 3}},
  };
  return GATES;
}

[[nodiscard]] static const VersionGate*
versionGate(const std::string_view name) {
  for (const auto& gate : gateMap()) {
    if (gate.name == name) {
      return &gate;
    }
  }
  return nullptr;
}

[[nodiscard]] static const VersionGate*
versionGate(const StandardGateMapping mapping) {
  for (const auto& gate : gateMap()) {
    if (gate.translation == mapping) {
      return &gate;
    }
  }
  return nullptr;
}

[[nodiscard]] static std::optional<StandardGateMapping>
standardGateMapping(const std::string_view name) {
  const auto* gate = versionGate(name);
  return gate == nullptr ? std::nullopt : std::optional{gate->translation};
}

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

namespace {
class NativeControlFlowReader;

class DefinitionRegistry final {
public:
  explicit DefinitionRegistry(SharedPythonTypes python)
      : python(std::move(python)) {}

  /// Python types shared by all readers of one import.
  SharedPythonTypes python;

  struct Definition {
    nb::object circuit;
    uintptr_t identity;
  };

  [[nodiscard]] const Definition& get(const nb::object& circuit,
                                      llvm::StringRef name) {
    const auto [entry, inserted] =
        definitions_[name].try_emplace(circuit.ptr(), circuit, nextIdentity_);
    if (inserted) {
      ++nextIdentity_;
    }
    return entry->second;
  }

private:
  llvm::StringMap<std::unordered_map<PyObject*, Definition>> definitions_;
  uintptr_t nextIdentity_ = 1;
};

class NativeCircuitReader final : public CircuitReader {
public:
  NativeCircuitReader(nb::handle circuit,
                      std::shared_ptr<DefinitionRegistry> definitions)
      : pythonCircuit_(nb::borrow<nb::object>(circuit)),
        data_(pythonAttribute(
            circuit, "_data",
            "expected a Qiskit QuantumCircuit with native CircuitData")),
        circuit_(qk_circuit_borrow_from_python(data_.ptr())),
        definitions_(std::move(definitions)) {
    if (circuit_ == nullptr) {
      throwPythonError("Qiskit rejected QuantumCircuit._data");
    }
  }

  NativeCircuitReader(nb::object pythonCircuit, const QkCircuit* circuit,
                      const QkControlFlowInstruction* parent,
                      std::shared_ptr<DefinitionRegistry> definitions)
      : pythonCircuit_(std::move(pythonCircuit)),
        data_(pythonAttribute(
            pythonCircuit_, "_data",
            "Qiskit control-flow block has no native CircuitData")),
        circuit_(circuit), parent_(parent),
        definitions_(std::move(definitions)) {}

  [[nodiscard]] uint32_t numQubits() const override {
    return qk_circuit_num_qubits(circuit_);
  }
  [[nodiscard]] uint32_t numClbits() const override {
    return qk_circuit_num_clbits(circuit_);
  }
  [[nodiscard]] size_t numInstructions() const override {
    return qk_circuit_num_instructions(circuit_);
  }
  [[nodiscard]] size_t numQuantumRegisters() const override {
    return qk_circuit_num_quantum_registers(circuit_);
  }
  [[nodiscard]] size_t numClassicalRegisters() const override {
    return qk_circuit_num_classical_registers(circuit_);
  }
  [[nodiscard]] std::vector<ClassicalVariable> variables() const override;

  [[nodiscard]] Register quantumRegister(const size_t index) const override {
    if (!quantumRegisters_.is_valid()) {
      quantumRegisters_ = pythonCircuit_.attr("qregs");
    }
    const auto* reg = qk_circuit_get_quantum_register(circuit_, index);
    Register result{
        .name = pythonStringAttribute(quantumRegisters_[index], "name",
                                      "Qiskit register has no name"),
        .bits = {},
    };
    result.bits.resize(qk_quantum_register_num_bits(reg));
    if (!result.bits.empty()) {
      qk_quantum_register_circuit_bits(reg, circuit_, result.bits.data());
    }
    return result;
  }

  [[nodiscard]] Register classicalRegister(const size_t index) const override {
    if (!classicalRegisters_.is_valid()) {
      classicalRegisters_ = pythonCircuit_.attr("cregs");
    }
    const auto* reg = qk_circuit_get_classical_register(circuit_, index);
    Register result{
        .name = pythonStringAttribute(classicalRegisters_[index], "name",
                                      "Qiskit register has no name"),
        .bits = {},
    };
    result.bits.resize(qk_classical_register_num_bits(reg));
    if (!result.bits.empty()) {
      qk_classical_register_circuit_bits(reg, circuit_, result.bits.data());
    }
    return result;
  }

  [[nodiscard]] std::vector<Parameter> parameters() const override {
    std::vector<Parameter> result;
    if (qk_circuit_num_param_symbols(circuit_) == 0U) {
      return result;
    }
    const auto parameters =
        pythonAttribute(pythonCircuit_, "parameters",
                        "Qiskit circuit does not expose its free parameters");
    try {
      result.reserve(nb::len(parameters));
      for (const nb::handle parameter : nb::iter(parameters)) {
        result.push_back(
            normalizePythonParameter(*definitions_->python, parameter, true));
      }
    } catch (const nb::python_error& error) {
      throwPythonError("Qiskit circuit parameters are not iterable", error);
    }
    return result;
  }

  [[nodiscard]] Parameter globalPhase() const override {
#if QISKIT_VERSION_MINOR >= 6
    auto* phase = qk_circuit_global_phase(circuit_);
    const auto guard = llvm::scope_exit([phase] { qk_param_free(phase); });
    if (auto number = normalizeNativeNumber(phase)) {
      return std::move(*number);
    }
#endif
    return normalizePythonParameter(
        *definitions_->python,
        pythonAttribute(pythonCircuit_, "global_phase",
                        "Qiskit circuit does not expose its global phase"));
  }

  [[nodiscard]] std::optional<mlir::mqt::QubitLayout> layout() const override {
    const nb::object metadata = pythonCircuit_.attr("layout");
    if (metadata.is_none()) {
      return std::nullopt;
    }
    const auto transpiler = nb::module_::import_("qiskit.transpiler");
    if (!nb::isinstance(metadata, transpiler.attr("TranspileLayout"))) {
      throw std::runtime_error("unsupported Qiskit layout metadata");
    }
    mlir::mqt::QubitLayout result;
    for (nb::handle site : nb::iter(metadata.attr("initial_index_layout")())) {
      int64_t value = 0;
      if (!nb::try_cast(site, value)) {
        throw std::runtime_error("Qiskit initial layout must be complete");
      }
      result.initial.push_back(value);
    }
    if (result.initial.size() != numQubits()) {
      throw std::runtime_error("Qiskit initial layout must cover every qubit");
    }
    const auto count = metadata.attr("_input_qubit_count");
    // Physical OpenQASM imports leave the count unset: every mapped qubit is
    // an input, with no separately identified transpiler workspace.
    result.inputCount = count.is_none()
                            ? static_cast<int64_t>(result.initial.size())
                            : nb::cast<int64_t>(count);
    if (const auto final = metadata.attr("final_layout"); !final.is_none()) {
      if (metadata.attr("_output_qubit_list").is_none()) {
        throw std::runtime_error(
            "Qiskit routing layout requires output qubit order");
      }
      result.routing.emplace();
      for (nb::handle site : nb::iter(metadata.attr("routing_permutation")())) {
        result.routing->push_back(nb::cast<int64_t>(site));
      }
    }
    return result;
  }

  [[nodiscard]] OperationKind instructionKind(size_t index) const override {
    return normalizeKind(qk_circuit_instruction_kind(circuit_, index));
  }

  [[nodiscard]] Instruction
  instruction(const size_t index, const bool opaque = false) const override {
    const auto kind = instructionKind(index);
    if (kind == OperationKind::Delay) {
      const auto operation = pythonOperation(index);
      auto unit = nb::cast<std::string>(operation.attr("unit"));
      nb::object value = operation.attr("duration");
      if (unit == "expr") {
        if (!nb::isinstance(value, definitions_->python->expr.attr("Value"))) {
          throw std::runtime_error("Qiskit delay requires a duration literal");
        }
        const auto literal = value.attr("value");
        unit = nb::cast<std::string>(literal.attr("unit")());
        value = literal.attr("value")();
      }
      const auto delayUnit = mlir::mqt::symbolizeDelayUnit(unit);
      if (!delayUnit) {
        throw std::runtime_error("Qiskit delay uses unsupported time unit '" +
                                 unit + "'");
      }
      DelayDuration duration{.unit = *delayUnit};
      if (*delayUnit == mlir::mqt::DelayUnit::dt) {
        uint64_t ticks = 0;
        if (!nb::try_cast(value, ticks)) {
          throw std::runtime_error(
              "Qiskit delay requires constant unsigned clock ticks");
        }
        duration.value = ticks;
      } else {
        double amount = 0;
        if (!nb::try_cast(value, amount) || !std::isfinite(amount) ||
            amount < 0) {
          throw std::runtime_error(
              "Qiskit delay requires a finite nonnegative duration");
        }
        duration.value = amount;
      }
      return {
          .kind = kind,
          .name = "delay",
          .qubits = pythonInstructionBits(index, "qubits"),
          .delay = std::make_unique<DelayDuration>(duration),
      };
    }
    if (kind == OperationKind::ControlFlow) {
      return {.kind = kind, .name = "control_flow"};
    }
    if (opaque && kind == OperationKind::Unknown) {
      const auto operation = pythonOperation(index);
      if (nb::isinstance(operation, definitions_->python->controlledGate) &&
          canUnwrapControl(operation)) {
        return instruction(index, false);
      }
      if (nb::isinstance(operation, definitions_->python->gate)) {
        if (nb::cast<size_t>(operation.attr("num_qubits")) == 0U) {
          throw std::runtime_error("Opaque gates must act on device qubits; "
                                   "use circuit.global_phase for global phase");
        }
        Instruction result;
        result.kind = OperationKind::Gate;
        result.name = pythonStringAttribute(operation, "name",
                                            "Qiskit gate has an invalid name");
        result.qubits = pythonInstructionBits(index, "qubits");
        result.clbits = pythonInstructionBits(index, "clbits");
        for (const nb::handle parameter : nb::iter(operation.attr("params"))) {
          result.parameters.push_back(
              normalizePythonParameter(*definitions_->python, parameter));
        }
        return result;
      }
    }
    Instruction result;
    result.kind = kind;
#if QISKIT_VERSION_MINOR >= 6
    QkCircuitInstructionView native{};
    qk_circuit_view_instruction(circuit_, index, &native);
    result.name.assign(native.name, native.name_len);
    if (native.num_qubits != 0U) {
      result.qubits.resize(native.num_qubits);
      std::copy_n(native.qubits, native.num_qubits, result.qubits.begin());
    }
    if (native.num_clbits != 0U) {
      result.clbits.resize(native.num_clbits);
      std::copy_n(native.clbits, native.num_clbits, result.clbits.begin());
    }
#endif
    if (kind == OperationKind::Unknown) {
      const auto operation = pythonOperation(index);
      if (isPythonStore(*definitions_->python, operation)) {
        return {.kind = OperationKind::Store, .name = "store"};
      }
      normalizePythonGate(*definitions_->python, operation, result);
#if QISKIT_VERSION_MINOR < 6
      // Qiskit 2.5's instruction accessor aborts on opaque Python parameters.
      result.qubits = pythonInstructionBits(index, "qubits");
      result.clbits = pythonInstructionBits(index, "clbits");
#endif
      const auto terminal = terminalPythonGate(operation);
      const auto& types = *definitions_->python;
      if (nb::isinstance(terminal, types.unitaryGate)) {
        result.kind = OperationKind::Unitary;
        result.name = "unitary";
      } else if (nb::isinstance(terminal, types.gate)) {
        result.kind = OperationKind::Gate;
        if (nb::isinstance(terminal, types.permutationGate)) {
          result.permutation.emplace();
          for (const nb::handle entry : nb::iter(terminal.attr("pattern"))) {
            uint32_t position = 0;
            if (!nb::try_cast(entry, position)) {
              throw std::runtime_error(
                  "Qiskit permutation has an invalid index");
            }
            result.permutation->push_back(position);
          }
        } else if (!pythonStandardGateIdentity(terminal).is_none()) {
          result.standardGate = standardGateMapping(result.name);
          for (const nb::handle parameter :
               nb::iter(operation.attr("params"))) {
            result.parameters.push_back(
                normalizePythonParameter(*definitions_->python, parameter));
          }
        }
      }
      return result;
    }
#if QISKIT_VERSION_MINOR < 6
    QkCircuitInstruction native{};
    qk_circuit_get_instruction(circuit_, index, &native);
    const auto guard =
        llvm::scope_exit([&native] { qk_circuit_instruction_clear(&native); });
    result.name = native.name == nullptr ? "" : native.name;
    if (native.num_qubits != 0U) {
      result.qubits.resize(native.num_qubits);
      std::copy_n(native.qubits, native.num_qubits, result.qubits.begin());
    }
    if (native.num_clbits != 0U) {
      result.clbits.resize(native.num_clbits);
      std::copy_n(native.clbits, native.num_clbits, result.clbits.begin());
    }
#endif
    if (native.num_params != 0U) {
      if (result.kind != OperationKind::Gate) {
        throw std::runtime_error(
            "Qiskit non-gate instruction has unexpected scalar parameters");
      }
#if QISKIT_VERSION_MINOR >= 6
      std::vector<size_t> symbolic;
      result.parameters.resize(native.num_params);
      const auto stride = qk_param_stride();
      for (size_t parameter = 0U; parameter < native.num_params; ++parameter) {
        // Qiskit specifies byte offsets for its opaque contiguous QkParam
        // array. NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast)
        const auto* value = reinterpret_cast<const QkParam*>(
            reinterpret_cast<const std::byte*>(native.params) +
            parameter * stride);
        // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
        if (auto number = normalizeNativeNumber(value)) {
          result.parameters[parameter] = std::move(*number);
        } else {
          symbolic.push_back(parameter);
        }
      }
      // Keep native numeric values: Python's cached parameters can be stale.
      // Finish reading the borrowed view before invoking Python fallbacks.
      if (!symbolic.empty()) {
        const auto parameters =
            pythonAttribute(data_[index], "params",
                            "Qiskit operation does not expose its parameters");
        if (nb::len(parameters) != native.num_params) {
          throw std::runtime_error(
              "Qiskit Python and native parameter counts do not match");
        }
        for (const auto parameter : symbolic) {
          result.parameters[parameter] = normalizePythonParameter(
              *definitions_->python, parameters[parameter]);
        }
      }
#else
      const auto parameters =
          pythonAttribute(data_[index], "params",
                          "Qiskit operation does not expose its parameters");
      result.parameters.reserve(native.num_params);
      try {
        for (const nb::handle parameter : nb::iter(parameters)) {
          result.parameters.push_back(
              normalizePythonParameter(*definitions_->python, parameter));
        }
      } catch (const nb::python_error& error) {
        throwPythonError("Qiskit operation parameters are not iterable", error);
      }
      if (result.parameters.size() != native.num_params) {
        throw std::runtime_error(
            "Qiskit Python and native parameter counts do not match");
      }
#endif
    }
    if (kind == OperationKind::Barrier) {
      const nb::object label = pythonOperation(index).attr("label");
      if (!label.is_none()) {
        result.barrierLabel = nb::cast<std::string>(label);
      }
    }
    result.standardGate = standardGateMapping(result.name);
    return result;
  }

  [[nodiscard]] std::vector<std::complex<double>>
  unitary(const size_t index,
          const Instruction& instructionData) const override {
    if (instructionData.kind != OperationKind::Unitary) {
      throw std::runtime_error(
          "requested unitary data for a non-unitary instruction");
    }
    const auto nativeKind =
        normalizeKind(qk_circuit_instruction_kind(circuit_, index));
    if (nativeKind == OperationKind::Unknown) {
      size_t numControls = 0U;
      for (const auto& modifier : instructionData.modifiers) {
        if (modifier.kind == GateModifierKind::Control) {
          if (modifier.numControls >
              std::numeric_limits<size_t>::max() - numControls) {
            throw std::runtime_error("Qiskit control count is too large");
          }
          numControls += modifier.numControls;
        }
      }
      if (numControls >= instructionData.qubits.size()) {
        throw std::runtime_error(
            "Qiskit unitary instruction has an unsupported operand arity");
      }
      const auto numTargets = instructionData.qubits.size() - numControls;
      if (numTargets >= std::numeric_limits<size_t>::digits / 2U) {
        throw std::runtime_error(
            "Qiskit unitary is too large to represent safely");
      }
      const auto expectedDimension = size_t{1} << numTargets;
      using Matrix =
          nb::ndarray<nb::numpy, const std::complex<double>, nb::ndim<2>>;
      try {
        const auto terminal = terminalPythonGate(pythonOperation(index));
        const auto matrixObject =
            pythonAttribute(terminal, "to_matrix",
                            "Qiskit unitary does not expose its matrix")();
        const auto matrix = nb::cast<Matrix>(matrixObject);
        if (matrix.shape(0) != expectedDimension ||
            matrix.shape(1) != expectedDimension) {
          throw std::runtime_error(
              "Qiskit unitary matrix has an invalid dimension");
        }
        std::vector<std::complex<double>> result;
        result.reserve(expectedDimension * expectedDimension);
        for (size_t row = 0U; row < expectedDimension; ++row) {
          for (size_t column = 0U; column < expectedDimension; ++column) {
            result.push_back(matrix(row, column));
          }
        }
        return result;
      } catch (const nb::python_error& error) {
        throwPythonError("Qiskit failed to read a wrapped unitary matrix",
                         error);
      }
    }
    if (instructionData.qubits.size() >=
        std::numeric_limits<size_t>::digits / 2U) {
      throw std::runtime_error(
          "Qiskit unitary is too large to represent safely");
    }
    const auto entries = size_t{1} << (2U * instructionData.qubits.size());
    std::vector<QkComplex64> native(entries);
    qk_circuit_inst_unitary(
        // Qiskit's read-only accessor is not const-correct in version 2.5.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        const_cast<QkCircuit*>(circuit_), index, native.data());
    std::vector<std::complex<double>> result;
    result.reserve(entries);
    for (const auto value : native) {
      result.emplace_back(value.re, value.im);
    }
    return result;
  }

  [[nodiscard]] std::unique_ptr<ControlFlowReader>
  controlFlow(size_t index) const override;

  [[nodiscard]] ClassicalAssignment store(size_t index) const override;

  [[nodiscard]] std::unique_ptr<CircuitReader>
  definition(const size_t index) const override {
    return std::make_unique<NativeCircuitReader>(definitionEntry(index).circuit,
                                                 definitions_);
  }

  [[nodiscard]] uintptr_t definitionIdentity(size_t index) const override {
    return definitionEntry(index).identity;
  }

private:
  [[nodiscard]] const DefinitionRegistry::Definition&
  definitionEntry(size_t index) const {
    if (const auto found = definitionEntries_.find(index);
        found != definitionEntries_.end()) {
      return *found->second;
    }
    const auto operation = terminalPythonGate(pythonOperation(index));
    const auto definition = pythonAttribute(
        operation, "definition",
        "Qiskit instruction does not expose a circuit definition");
    const auto name = pythonStringAttribute(
        operation, "name", "Qiskit instruction has no valid name");
    if (definition.is_none()) {
      throw std::runtime_error("Qiskit instruction '" + name +
                               "' has no circuit definition");
    }
    const auto& entry = definitions_->get(definition, name);
    definitionEntries_.emplace(index, &entry);
    return entry;
  }

  [[nodiscard]] std::vector<uint32_t>
  pythonInstructionBits(size_t index, const char* operandKind) const {
    std::vector<uint32_t> result;
    try {
      const auto bits =
          pythonAttribute(data_[index], operandKind,
                          "Qiskit circuit instruction has no operands");
      result.reserve(nb::len(bits));
      const auto findBit =
          pythonAttribute(pythonCircuit_, "find_bit",
                          "Qiskit circuit cannot resolve instruction bits");
      for (const nb::handle bit : nb::iter(bits)) {
        const auto location = findBit(bit);
        const auto position = pythonUnsignedAttribute(
            location, "index", "Qiskit bit has an invalid circuit index");
        if (position > std::numeric_limits<uint32_t>::max()) {
          throw std::runtime_error("Qiskit bit index cannot be represented");
        }
        result.push_back(static_cast<uint32_t>(position));
      }
    } catch (const nb::python_error& error) {
      throwPythonError("Qiskit failed to resolve instruction bits", error);
    }
    return result;
  }

  [[nodiscard]] nb::object pythonOperation(const size_t index) const {
    if (index >= nb::len(data_)) {
      throw std::runtime_error("Qiskit instruction index is out of bounds");
    }
    return pythonAttribute(data_[index], "operation",
                           "Qiskit circuit instruction has no operation");
  }

  nb::object pythonCircuit_;
  nb::object data_;
  // Qiskit rebuilds these lists on access; retain each import's snapshot.
  mutable nb::object quantumRegisters_;
  mutable nb::object classicalRegisters_;
  const QkCircuit* circuit_ = nullptr;
  const QkControlFlowInstruction* parent_ = nullptr;
  std::shared_ptr<DefinitionRegistry> definitions_;
  mutable std::unordered_map<size_t, const DefinitionRegistry::Definition*>
      definitionEntries_;
};
} // namespace

using ClassicalBitResolver = llvm::function_ref<uint32_t(nb::handle)>;

[[nodiscard]] static Register
pythonRegister(const nb::handle reg, const ClassicalBitResolver& resolveBit) {
  Register result{
      .name = pythonStringAttribute(reg, "name",
                                    "Qiskit classical register has no name"),
  };
  result.bits.reserve(nb::len(reg));
  for (const nb::handle bit : nb::iter(reg)) {
    result.bits.push_back(resolveBit(bit));
  }
  return result;
}

static void setPythonExpressionType(Expression& result,
                                    const nb::handle pythonExpression) {
  const auto type = pythonAttribute(pythonExpression, "type",
                                    "Qiskit expression has no type");
  const auto typeName = pythonStringAttribute(
      pythonAttribute(type, "__class__",
                      "Qiskit expression type has no Python class"),
      "__name__", "Qiskit expression type has no class name");
  if (typeName == "Bool") {
    result.type = ClassicalType::Bool;
    result.width = 1U;
    return;
  }
  if (typeName == "Uint") {
    const auto width = pythonUnsignedAttribute(
        type, "width", "Qiskit Uint expression has no width");
    if (width == 0U || width > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error(
          "Qiskit unsigned classical value width is out of range");
    }
    result.type = ClassicalType::Uint;
    result.width = static_cast<uint32_t>(width);
    return;
  }
  if (typeName == "Float") {
    result.type = ClassicalType::Float;
    result.width = 64U;
    return;
  }
  if (typeName == "Duration") {
    throw std::runtime_error(
        "Qiskit circuit import does not support duration expressions");
  }
  throw std::runtime_error("Qiskit expression has an unknown Python type");
}

[[nodiscard]] static BinaryOperation
pythonBinaryOperation(const std::string_view name) {
  const auto operation =
      llvm::StringSwitch<std::optional<BinaryOperation>>(name)
          .Case("BIT_AND", BinaryOperation::BitAnd)
          .Case("BIT_OR", BinaryOperation::BitOr)
          .Case("BIT_XOR", BinaryOperation::BitXor)
          .Case("LOGIC_AND", BinaryOperation::LogicAnd)
          .Case("LOGIC_OR", BinaryOperation::LogicOr)
          .Case("EQUAL", BinaryOperation::Equal)
          .Case("NOT_EQUAL", BinaryOperation::NotEqual)
          .Case("LESS", BinaryOperation::Less)
          .Case("LESS_EQUAL", BinaryOperation::LessEqual)
          .Case("GREATER", BinaryOperation::Greater)
          .Case("GREATER_EQUAL", BinaryOperation::GreaterEqual)
          .Case("SHIFT_LEFT", BinaryOperation::ShiftLeft)
          .Case("SHIFT_RIGHT", BinaryOperation::ShiftRight)
          .Case("ADD", BinaryOperation::Add)
          .Case("SUB", BinaryOperation::Subtract)
          .Case("MUL", BinaryOperation::Multiply)
          .Case("DIV", BinaryOperation::Divide)
          .Default(std::nullopt);
  if (!operation) {
    throw std::runtime_error(
        "Qiskit expression has an unknown Python binary operation");
  }
  return *operation;
}

[[nodiscard]] static UnaryOperation
pythonUnaryOperation(const std::string_view name) {
  const auto operation = llvm::StringSwitch<std::optional<UnaryOperation>>(name)
                             .Case("BIT_NOT", UnaryOperation::BitNot)
                             .Case("LOGIC_NOT", UnaryOperation::LogicNot)
                             .Case("NEGATE", UnaryOperation::Negate)
                             .Default(std::nullopt);
  if (!operation) {
    throw std::runtime_error(
        "Qiskit expression has an unknown Python unary operation");
  }
  return *operation;
}

static void normalizePythonVariable(const PythonTypes& types,
                                    Expression& result,
                                    const nb::handle pythonExpression,
                                    const ClassicalBitResolver& resolveBit) {
  const auto variable = pythonAttribute(
      pythonExpression, "var", "Qiskit variable expression has no value");
  if (nb::isinstance(variable, types.clbit)) {
    if (result.type != ClassicalType::Bool || result.width != 1U) {
      throw std::runtime_error(
          "Qiskit classical-bit variable must have Boolean type");
    }
    result.kind = ExpressionKind::ClassicalBit;
    result.bit = resolveBit(variable);
    return;
  }
  if (nb::isinstance(variable, types.classicalRegister)) {
    if (result.type != ClassicalType::Uint || nb::len(variable) == 0U ||
        result.width < nb::len(variable)) {
      throw std::runtime_error(
          "Qiskit classical-register variable has an invalid type");
    }
    result.kind = ExpressionKind::ClassicalRegister;
    result.reg = pythonRegister(variable, resolveBit);
    return;
  }
  if (!nb::isinstance(variable, types.uuid)) {
    throw std::runtime_error(
        "Qiskit classical variable has an invalid identity");
  }
  result.kind = ExpressionKind::Variable;
  result.variable = nb::cast<std::string>(nb::str(variable));
}

[[nodiscard]] static std::unique_ptr<Expression> normalizePythonExpressionOnly(
    const PythonTypes& types, const nb::handle pythonExpression,
    size_t& nodeCount, const ClassicalBitResolver& resolveBit,
    const size_t depth = 0U) {
  if (depth >= MAX_EXPRESSION_DEPTH) {
    throw std::runtime_error(
        "Qiskit classical expressions exceed the nesting limit of 64");
  }
  if (nodeCount >= MAX_EXPRESSION_NODES) {
    throw std::runtime_error(
        "Qiskit classical expressions exceed the node limit of 16384");
  }
  ++nodeCount;
  auto result = std::make_unique<Expression>();
  setPythonExpressionType(*result, pythonExpression);
  const auto className = pythonStringAttribute(
      pythonAttribute(pythonExpression, "__class__",
                      "Qiskit expression has no Python class"),
      "__name__", "Qiskit expression has no class name");
  if (className == "Var") {
    normalizePythonVariable(types, *result, pythonExpression, resolveBit);
    return result;
  }
  if (className == "Value") {
    result->kind = ExpressionKind::Value;
    const auto value = pythonAttribute(
        pythonExpression, "value", "Qiskit literal expression has no value");
    switch (result->type) {
    case ClassicalType::Bool: {
      uint64_t boolValue = 0U;
      if (!nb::try_cast(value, boolValue) || boolValue > 1U) {
        throw std::runtime_error(
            "Qiskit Boolean expression has an invalid value");
      }
      result->boolValue = boolValue != 0U;
      break;
    }
    case ClassicalType::Uint:
      result->uintValue = pythonUnsignedValue(
          value, result->width,
          "Qiskit Uint literal does not fit its declared width");
      break;
    case ClassicalType::Float:
      if (!nb::try_cast(value, result->floatValue) ||
          !std::isfinite(result->floatValue)) {
        throw std::runtime_error(
            "Qiskit Float expression has an invalid value");
      }
      break;
    }
    return result;
  }
  if (className == "Unary") {
    result->kind = ExpressionKind::Unary;
    result->unaryOperation = pythonUnaryOperation(pythonStringAttribute(
        pythonAttribute(pythonExpression, "op",
                        "Qiskit unary expression has no operation"),
        "name", "Qiskit unary expression operation has no name"));
    result->left = normalizePythonExpressionOnly(
        types,
        pythonAttribute(pythonExpression, "operand",
                        "Qiskit unary expression has no operand"),
        nodeCount, resolveBit, depth + 1U);
    return result;
  }
  if (className == "Binary") {
    result->kind = ExpressionKind::Binary;
    result->binaryOperation = pythonBinaryOperation(pythonStringAttribute(
        pythonAttribute(pythonExpression, "op",
                        "Qiskit binary expression has no operation"),
        "name", "Qiskit binary expression operation has no name"));
    result->left = normalizePythonExpressionOnly(
        types,
        pythonAttribute(pythonExpression, "left",
                        "Qiskit binary expression has no left operand"),
        nodeCount, resolveBit, depth + 1U);
    result->right = normalizePythonExpressionOnly(
        types,
        pythonAttribute(pythonExpression, "right",
                        "Qiskit binary expression has no right operand"),
        nodeCount, resolveBit, depth + 1U);
    return result;
  }
  if (className == "Cast") {
    result->kind = ExpressionKind::Cast;
    result->left = normalizePythonExpressionOnly(
        types,
        pythonAttribute(pythonExpression, "operand",
                        "Qiskit cast expression has no operand"),
        nodeCount, resolveBit, depth + 1U);
    return result;
  }
  if (className == "Index") {
    result->kind = ExpressionKind::Index;
    result->left = normalizePythonExpressionOnly(
        types,
        pythonAttribute(pythonExpression, "target",
                        "Qiskit index expression has no target"),
        nodeCount, resolveBit, depth + 1U);
    result->right = normalizePythonExpressionOnly(
        types,
        pythonAttribute(pythonExpression, "index",
                        "Qiskit index expression has no index"),
        nodeCount, resolveBit, depth + 1U);
    return result;
  }
  if (className == "Stretch") {
    throw std::runtime_error(
        "Qiskit circuit import does not support stretch expressions");
  }
  throw std::runtime_error("Qiskit expression has an unknown Python node");
}

[[nodiscard]] static ClassicalTarget
normalizePythonTarget(const PythonTypes& types, const nb::handle target,
                      const ClassicalBitResolver& resolveBit) {
  ClassicalTarget result;
  if (nb::isinstance(target, types.clbit)) {
    result.kind = ClassicalTargetKind::ClassicalBit;
    result.bit = resolveBit(target);
    return result;
  }
  if (nb::isinstance(target, types.classicalRegister)) {
    const auto size = nb::len(target);
    if (size == 0U || size > std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("Qiskit classical target has an invalid width");
    }
    result.kind = ClassicalTargetKind::ClassicalRegister;
    result.reg = pythonRegister(target, resolveBit);
    result.width = static_cast<uint32_t>(size);
    return result;
  }
  if (nb::isinstance(target, types.expression)) {
    result.kind = ClassicalTargetKind::Expression;
    size_t nodeCount = 0U;
    result.expression =
        normalizePythonExpressionOnly(types, target, nodeCount, resolveBit);
    return result;
  }
  throw std::runtime_error("Qiskit classical target has an unknown type");
}

namespace {
class NativeControlFlowReader final : public ControlFlowReader {
public:
  NativeControlFlowReader(const QkCircuit* circuit, const size_t index,
                          const QkControlFlowInstruction* parent,
                          nb::object instruction,
                          nb::object containingPythonCircuit,
                          std::shared_ptr<DefinitionRegistry> definitions)
      : circuit_(circuit), index_(index), parent_(parent),
        instruction_(std::move(instruction)),
        operation_(pythonAttribute(
            instruction_, "operation",
            "Qiskit circuit instruction has no control-flow operation")),
        containingPythonCircuit_(std::move(containingPythonCircuit)),
        definitions_(std::move(definitions)),
        controlFlow_(
            qk_circuit_get_control_flow_instruction(circuit, index, parent)) {
    if (controlFlow_ == nullptr) {
      throwPythonError("Qiskit failed to inspect a control-flow instruction");
    }
  }

  ~NativeControlFlowReader() override {
    qk_control_flow_instruction_free(controlFlow_);
  }

  [[nodiscard]] ControlFlowKind kind() const override {
    switch (qk_control_flow_kind(controlFlow_)) {
    case QkControlFlowKind_Box:
      return ControlFlowKind::Box;
    case QkControlFlowKind_BreakLoop:
      return ControlFlowKind::Break;
    case QkControlFlowKind_ContinueLoop:
      return ControlFlowKind::Continue;
    case QkControlFlowKind_ForLoop:
      return ControlFlowKind::For;
    case QkControlFlowKind_IfElse:
      return ControlFlowKind::IfElse;
    case QkControlFlowKind_Switch:
      return ControlFlowKind::Switch;
    case QkControlFlowKind_While:
      return ControlFlowKind::While;
    }
    throw std::runtime_error("Qiskit returned an unknown control-flow kind");
  }

  [[nodiscard]] size_t numBlocks() const override {
    return qk_control_flow_num_blocks(controlFlow_);
  }

  [[nodiscard]] std::unique_ptr<CircuitReader>
  block(const size_t index) const override {
    if (index >= numBlocks()) {
      throw std::runtime_error(
          "Qiskit control-flow block index is out of bounds");
    }
    const auto blocks = pythonAttribute(operation_, "blocks",
                                        "Qiskit control flow has no blocks");
    const auto block = nb::borrow<nb::object>(blocks[index]);
    return std::make_unique<NativeCircuitReader>(
        block, qk_control_flow_block_circuit(controlFlow_, index), controlFlow_,
        definitions_);
  }

  [[nodiscard]] std::vector<uint32_t> qubitMap() const override {
    if (numBlocks() == 0U) {
      return {};
    }
    const auto size =
        qk_circuit_num_qubits(qk_control_flow_block_circuit(controlFlow_, 0));
    return bitMap(size, qk_control_flow_qubit_map(controlFlow_), true,
                  "Qiskit control flow has incompatible qubit captures");
  }

  [[nodiscard]] std::vector<uint32_t> clbitMap() const override {
    if (numBlocks() == 0U) {
      return {};
    }
    const auto size =
        qk_circuit_num_clbits(qk_control_flow_block_circuit(controlFlow_, 0));
    return bitMap(
        size, qk_control_flow_clbit_map(controlFlow_), false,
        "Qiskit control flow has incompatible classical-bit captures");
  }

  [[nodiscard]] ClassicalTarget condition() const override {
    // Native conditions can be stale after a public Python condition edit.
    const auto condition = pythonAttribute(
        operation_, "condition", "Qiskit control flow has no condition");
    if (!nb::isinstance<nb::tuple>(condition)) {
      return normalizePythonTarget(condition);
    }
    if (nb::len(condition) != 2U) {
      throw std::runtime_error("Qiskit control-flow condition has an invalid "
                               "shape");
    }
    auto expected = pythonUnsignedValue(
        condition[1], std::numeric_limits<uint32_t>::max(),
        "Qiskit control-flow condition has an invalid value");
    const auto operand = nb::borrow<nb::object>(condition[0]);
    ClassicalTarget result{
        .kind = ClassicalTargetKind::Expression,
        .expression = std::make_unique<Expression>(),
    };
    auto target = std::make_unique<Expression>();
    auto value = std::make_unique<Expression>();
    if (nb::isinstance(operand, definitions_->python->clbit)) {
      if (expected.getActiveBits() > 1U) {
        throw std::runtime_error(
            "Qiskit classical-bit condition must compare against zero or one");
      }
      target->kind = ExpressionKind::ClassicalBit;
      target->bit = rootClbitIndex(operand);
      value->boolValue = !expected.isZero();
    } else if (nb::isinstance(operand,
                              definitions_->python->classicalRegister)) {
      const auto width = nb::len(operand);
      if (width == 0U || width > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(
            "Qiskit classical register has an invalid width");
      }
      target->kind = ExpressionKind::ClassicalRegister;
      target->reg = pythonRegister(
          operand, [&](const nb::handle bit) { return rootClbitIndex(bit); });
      if (expected.getActiveBits() > width) {
        return result;
      }
      target->type = value->type = ClassicalType::Uint;
      target->width = value->width = static_cast<uint32_t>(width);
      value->uintValue = std::move(expected);
    } else {
      throw std::runtime_error("Qiskit control flow has an unknown condition "
                               "target");
    }
    result.expression->kind = ExpressionKind::Binary;
    result.expression->left = std::move(target);
    result.expression->right = std::move(value);
    return result;
  }

  [[nodiscard]] Loop loop() const override {
    Loop result;
    switch (qk_control_flow_loop_collection_type(controlFlow_)) {
    case QkLoopCollectionType_Range:
      result.isRange = true;
      qk_control_flow_loop_range(controlFlow_, &result.start, &result.stop,
                                 &result.step);
      break;
    case QkLoopCollectionType_List: {
      result.isRange = false;
      const auto elements = qk_control_flow_loop_elements(controlFlow_);
      if (elements.len != 0U) {
        result.values.resize(elements.len);
        std::copy_n(elements.elements, elements.len, result.values.begin());
      }
      break;
    }
    }
    switch (qk_control_flow_loop_param_kind(controlFlow_)) {
    case QkLoopParamKind_NoLoopParam:
      break;
    case QkLoopParamKind_Parameter: {
      const auto parameters = pythonAttribute(
          operation_, "params", "Qiskit for-loop operation has no parameters");
      if (nb::len(parameters) < 2U) {
        throw std::runtime_error(
            "Qiskit for-loop operation has no loop parameter");
      }
      result.parameter =
          normalizePythonParameter(*definitions_->python, parameters[1], true);
      if (result.parameter->getSymbol() == nullptr) {
        throw std::runtime_error("Qiskit for-loop parameter is not a symbol");
      }
      break;
    }
    case QkLoopParamKind_Variable:
      throw std::runtime_error(
          "Qiskit classical-variable loop parameters are not supported");
    }
    return result;
  }

  [[nodiscard]] ClassicalTarget switchTarget() const override {
    // The C API does not expose expression-variable identities or wide values.
    return normalizePythonTarget(
        pythonAttribute(operation_, "target", "Qiskit switch has no target"));
  }

  [[nodiscard]] std::vector<SwitchCase> switchCases() const override {
    std::vector<SwitchCase> result;
    result.reserve(qk_control_flow_switch_num_cases(controlFlow_));
    for (size_t index = 0;
         index < qk_control_flow_switch_num_cases(controlFlow_); ++index) {
      if (qk_control_flow_switch_case_labels_bit_width(controlFlow_, index) >
          64U) {
        throw std::runtime_error(
            "Qiskit switch labels wider than 64 bits are not supported");
      }
      auto native =
          qk_control_flow_switch_case_labels_uint(controlFlow_, index);
      SwitchCase entry{
          .isDefault =
              qk_control_flow_switch_is_case_default(controlFlow_, index),
      };
      if (native.num_labels != 0U) {
        entry.labels.resize(native.num_labels);
        std::copy_n(native.labels, native.num_labels, entry.labels.begin());
      }
      qk_control_flow_switch_case_labels_clear(&native);
      result.push_back(std::move(entry));
    }
    return result;
  }

private:
  /// Copy a block's operand map after checking the instruction's operands.
  [[nodiscard]] std::vector<uint32_t> bitMap(const uint32_t size,
                                             const uint32_t* map,
                                             const bool qubits,
                                             const char* error) const {
#if QISKIT_VERSION_MINOR >= 6
    QkCircuitInstructionView view{};
    qk_circuit_view_instruction(circuit_, index_, &view);
    const size_t operands = qubits ? view.num_qubits : view.num_clbits;
#else
    const auto operands = nb::len(
        pythonAttribute(instruction_, qubits ? "qubits" : "clbits", error));
#endif
    if (operands != size || (size != 0U && map == nullptr)) {
      throw std::runtime_error(error);
    }
    return {map, map + size};
  }

  [[nodiscard]] ClassicalTarget
  normalizePythonTarget(const nb::handle target) const {
    return mqt::bindings::qiskit::normalizePythonTarget(
        *definitions_->python, target,
        [&](const nb::handle bit) { return rootClbitIndex(bit); });
  }

  [[nodiscard]] uint32_t rootClbitIndex(const nb::handle bit) const {
    const auto clbits = pythonAttribute(
        instruction_, "clbits",
        "Qiskit control-flow instruction has no classical-bit operands");
    if (numBlocks() == 0U ||
        nb::len(clbits) != qk_circuit_num_clbits(qk_control_flow_block_circuit(
                               controlFlow_, 0U))) {
      throw std::runtime_error(
          "Qiskit control flow has incompatible classical-bit captures");
    }
    const auto* const map = qk_control_flow_clbit_map(controlFlow_);
    if (map == nullptr && nb::len(clbits) != 0U) {
      throw std::runtime_error(
          "Qiskit control flow has no classical-bit capture map");
    }
    // Conditions and switch targets refer to bits in the containing circuit.
    // The current block-operand map is not an identity source: a bit can be
    // absent from all blocks, and a nested map can still use a local index.
    // Resolve the Python bit in the containing circuit, then use the enclosing
    // control flow's native map when that circuit is itself a nested block.
    try {
      const auto findBit = pythonAttribute(
          containingPythonCircuit_, "find_bit",
          "Qiskit containing circuit cannot resolve expression variables");
      const auto location = findBit(bit);
      const auto localIndex = pythonUnsignedAttribute(
          location, "index",
          "Qiskit expression variable has an invalid circuit index");
      if (localIndex >= qk_circuit_num_clbits(circuit_)) {
        throw std::runtime_error(
            "Qiskit expression variable has an invalid circuit index");
      }
      if (parent_ == nullptr) {
        return static_cast<uint32_t>(localIndex);
      }

      const auto* const parentMap = qk_control_flow_clbit_map(parent_);
      if (parentMap == nullptr) {
        throw std::runtime_error(
            "Qiskit enclosing control flow has no classical-bit capture map");
      }
      return parentMap[localIndex];
    } catch (const nb::python_error& error) {
      throwPythonError(
          "Qiskit expression variable is absent from its containing circuit",
          error);
    }
  }

  const QkCircuit* circuit_ = nullptr;
  size_t index_ = 0U;
  const QkControlFlowInstruction* parent_ = nullptr;
  nb::object instruction_;
  nb::object operation_;
  nb::object containingPythonCircuit_;
  std::shared_ptr<DefinitionRegistry> definitions_;
  QkControlFlowInstruction* controlFlow_ = nullptr;
};
} // namespace

std::vector<ClassicalVariable> NativeCircuitReader::variables() const {
  std::vector<ClassicalVariable> result;
  const auto append = [&](const char* method, bool captured, bool input) {
    for (auto variable : nb::iter(pythonCircuit_.attr(method)())) {
      size_t nodes = 0;
      auto normalized = normalizePythonExpressionOnly(
          *definitions_->python, variable, nodes, [](nb::handle) -> uint32_t {
            throw std::runtime_error("expected a standalone Qiskit variable");
          });
      if (normalized->kind != ExpressionKind::Variable) {
        throw std::runtime_error(
            "Qiskit local variable has no stable identity");
      }
      result.push_back({
          .identity = normalized->variable,
          .name = pythonStringAttribute(variable, "name",
                                        "Qiskit variable has no name"),
          .type = normalized->type,
          .width = normalized->width,
          .captured = captured,
          .input = input,
      });
    }
  };
  append("iter_declared_vars", false, false);
  append("iter_captured_vars", true, false);
  append("iter_input_vars", false, true);
  return result;
}

ClassicalAssignment NativeCircuitReader::store(const size_t index) const {
  const auto operation = pythonOperation(index);
  if (!isPythonStore(*definitions_->python, operation)) {
    throw std::runtime_error(
        "requested classical assignment for a non-Store instruction");
  }
  const auto resolveBit = [&](const nb::handle bit) -> uint32_t {
    try {
      const auto location =
          pythonAttribute(pythonCircuit_, "find_bit",
                          "Qiskit circuit cannot resolve Store variables")(bit);
      const auto position = pythonUnsignedAttribute(
          location, "index", "Qiskit Store variable has an invalid index");
      if (position >= numClbits()) {
        throw std::runtime_error(
            "Qiskit Store variable has an invalid classical-bit index");
      }
      return static_cast<uint32_t>(position);
    } catch (const nb::python_error& error) {
      throwPythonError("Qiskit Store variable is absent from its circuit",
                       error);
    }
  };
  auto target = normalizePythonTarget(
      *definitions_->python,
      pythonAttribute(operation, "lvalue", "Qiskit Store has no lvalue"),
      resolveBit);
  if (target.kind == ClassicalTargetKind::Expression && target.expression) {
    if (target.expression->kind == ExpressionKind::ClassicalBit) {
      target.kind = ClassicalTargetKind::ClassicalBit;
      target.bit = target.expression->bit;
      target.expression.reset();
    } else if (target.expression->kind == ExpressionKind::ClassicalRegister) {
      target.kind = ClassicalTargetKind::ClassicalRegister;
      target.width = target.expression->width;
      target.reg = std::move(target.expression->reg);
      target.expression.reset();
    }
  }
  size_t nodeCount = 0U;
  return {
      .target = std::move(target),
      .value = normalizePythonExpressionOnly(
          *definitions_->python,
          pythonAttribute(operation, "rvalue", "Qiskit Store has no rvalue"),
          nodeCount, resolveBit),
  };
}

std::unique_ptr<ControlFlowReader>
NativeCircuitReader::controlFlow(const size_t index) const {
  return std::make_unique<NativeControlFlowReader>(
      circuit_, index, parent_, nb::borrow<nb::object>(data_[index]),
      pythonCircuit_, definitions_);
}

namespace {
using PythonVariables = llvm::StringMap<nb::object>;

class PythonClassicalBuilder final {
public:
  PythonClassicalBuilder(const nb::handle circuit,
                         const PythonVariables& variables,
                         const PythonTypes& python)
      : circuit_(nb::borrow<nb::object>(circuit)), variables_(variables),
        clbits_(pythonAttribute(circuit, "clbits",
                                "Qiskit circuit has no classical bits")),
        expressionModule_(python.expr), typesModule_(python.classicalTypes) {
    const auto registers = pythonAttribute(
        circuit, "cregs", "Qiskit circuit has no classical registers");
    for (const nb::handle reg : nb::iter(registers)) {
      cregs_.try_emplace(
          pythonStringAttribute(reg, "name",
                                "Qiskit classical register has no name"),
          nb::borrow<nb::object>(reg));
    }
  }

  [[nodiscard]] nb::object expression(const Expression& value) const {
    return expression(value, 0U);
  }

  [[nodiscard]] nb::object lvalue(const ClassicalTarget& target) const {
    switch (target.kind) {
    case ClassicalTargetKind::ClassicalBit:
      return expressionModule_.attr("lift")(classicalBit(target.bit));
    case ClassicalTargetKind::ClassicalRegister:
      return expressionModule_.attr("lift")(
          registeredClassicalRegister(target.reg),
          classicalType(ClassicalType::Uint,
                        static_cast<uint32_t>(target.reg.bits.size())));
    case ClassicalTargetKind::Expression:
      if (!target.expression) {
        throw std::runtime_error("Qiskit Store has no lvalue expression");
      }
      return expression(*target.expression);
    }
    throw std::runtime_error("Qiskit Store has an unknown lvalue");
  }

  [[nodiscard]] nb::object condition(const ClassicalTarget& target) const {
    if (target.kind != ClassicalTargetKind::Expression || !target.expression) {
      throw std::runtime_error(
          "Qiskit control-flow condition has no expression");
    }
    if (target.expression->type != ClassicalType::Bool) {
      throw std::runtime_error(
          "Qiskit control-flow condition expression must be Boolean");
    }
    return expression(*target.expression);
  }

  [[nodiscard]] nb::object switchTarget(const ClassicalTarget& target) const {
    switch (target.kind) {
    case ClassicalTargetKind::ClassicalBit:
      return classicalBit(target.bit);
    case ClassicalTargetKind::ClassicalRegister:
      if (target.reg.bits.empty() || target.reg.bits.size() > 64U) {
        throw std::runtime_error(
            "Qiskit switch registers must contain between 1 and 64 bits");
      }
      return registeredClassicalRegister(target.reg);
    case ClassicalTargetKind::Expression:
      if (!target.expression) {
        throw std::runtime_error("Qiskit switch target has no expression");
      }
      if (target.expression->type == ClassicalType::Float) {
        throw std::runtime_error(
            "Qiskit switch target expression cannot be floating-point");
      }
      return expression(*target.expression);
    }
    throw std::runtime_error(
        "Qiskit control flow has an unknown switch target");
  }

  [[nodiscard]] nb::object classicalType(const ClassicalType type,
                                         const uint32_t width) const {
    switch (type) {
    case ClassicalType::Bool:
      if (width != 1U) {
        throw std::runtime_error("Qiskit Boolean expressions require width 1");
      }
      return typesModule_.attr("Bool")();
    case ClassicalType::Uint:
      if (width == 0U) {
        throw std::runtime_error("Qiskit unsigned expressions require a width");
      }
      return typesModule_.attr("Uint")(width);
    case ClassicalType::Float:
      if (width != 64U) {
        throw std::runtime_error(
            "Qiskit floating-point expressions require width 64");
      }
      return typesModule_.attr("Float")();
    }
    throw std::runtime_error("Qiskit expression has an unknown type");
  }

private:
  [[nodiscard]] nb::object classicalBit(const uint32_t bit) const {
    if (bit >= nb::len(clbits_)) {
      throw std::runtime_error(
          "Qiskit classical expression references an invalid bit");
    }
    return nb::borrow<nb::object>(clbits_[bit]);
  }

  [[nodiscard]] nb::object
  registeredClassicalRegister(const Register& reg) const {
    if (const auto found = cregs_.find(reg.name); found != cregs_.end()) {
      return found->second;
    }
    throw std::runtime_error(
        "Qiskit classical expression references a missing register");
  }

  [[nodiscard]] static const char* binaryFunction(const BinaryOperation op) {
    switch (op) {
    case BinaryOperation::BitAnd:
      return "bit_and";
    case BinaryOperation::BitOr:
      return "bit_or";
    case BinaryOperation::BitXor:
      return "bit_xor";
    case BinaryOperation::LogicAnd:
      return "logic_and";
    case BinaryOperation::LogicOr:
      return "logic_or";
    case BinaryOperation::Equal:
      return "equal";
    case BinaryOperation::NotEqual:
      return "not_equal";
    case BinaryOperation::Less:
      return "less";
    case BinaryOperation::LessEqual:
      return "less_equal";
    case BinaryOperation::Greater:
      return "greater";
    case BinaryOperation::GreaterEqual:
      return "greater_equal";
    case BinaryOperation::ShiftLeft:
      return "shift_left";
    case BinaryOperation::ShiftRight:
      return "shift_right";
    case BinaryOperation::Add:
      return "add";
    case BinaryOperation::Subtract:
      return "sub";
    case BinaryOperation::Multiply:
      return "mul";
    case BinaryOperation::Divide:
      return "div";
    }
    throw std::runtime_error(
        "Qiskit expression has an unknown binary operation");
  }

  [[nodiscard]] static const char* unaryFunction(const UnaryOperation op) {
    switch (op) {
    case UnaryOperation::BitNot:
      return "bit_not";
    case UnaryOperation::LogicNot:
      return "logic_not";
    case UnaryOperation::Negate:
      return "negate";
    }
    throw std::runtime_error(
        "Qiskit expression has an unknown unary operation");
  }

  [[nodiscard]] nb::object expression(const Expression& value,
                                      const size_t depth) const {
    if (depth >= MAX_EXPRESSION_DEPTH) {
      throw std::runtime_error(
          "Qiskit classical expressions exceed the nesting limit of 64");
    }
    const auto requireOperand = [](const std::unique_ptr<Expression>& operand) {
      if (!operand) {
        throw std::runtime_error(
            "Qiskit classical expression has a missing operand");
      }
      return operand.get();
    };
    switch (value.kind) {
    case ExpressionKind::Variable: {
      const auto found = variables_.find(value.variable);
      if (found == variables_.end()) {
        throw std::runtime_error("Qiskit expression refers to an unavailable "
                                 "local variable capture");
      }
      if (!nb::cast<bool>(circuit_.attr("has_var")(found->second))) {
        circuit_.attr("add_capture")(found->second);
      }
      return found->second;
    }
    case ExpressionKind::Value: {
      const auto type = classicalType(value.type, value.width);
      switch (value.type) {
      case ClassicalType::Bool:
        return expressionModule_.attr("lift")(nb::bool_(value.boolValue), type);
      case ClassicalType::Uint: {
        if (value.uintValue.getActiveBits() > value.width) {
          throw std::runtime_error(
              "Qiskit unsigned expression value exceeds its width");
        }
        return expressionModule_.attr("lift")(
            pythonInteger(value.uintValue,
                          "Qiskit failed to convert a Uint literal"),
            type);
      }
      case ClassicalType::Float:
        if (!std::isfinite(value.floatValue)) {
          throw std::runtime_error(
              "Qiskit floating-point expression value must be finite");
        }
        return expressionModule_.attr("lift")(nb::float_(value.floatValue),
                                              type);
      }
      break;
    }
    case ExpressionKind::ClassicalBit:
      if (value.type != ClassicalType::Bool || value.width != 1U) {
        throw std::runtime_error(
            "Qiskit classical-bit expression must have Boolean type");
      }
      return expressionModule_.attr("lift")(classicalBit(value.bit));
    case ExpressionKind::ClassicalRegister:
      if (value.type != ClassicalType::Uint || value.width == 0U ||
          value.width < value.reg.bits.size()) {
        throw std::runtime_error(
            "Qiskit classical-register expression has an invalid type");
      }
      return expressionModule_.attr("lift")(
          registeredClassicalRegister(value.reg),
          classicalType(ClassicalType::Uint, value.width));
    case ExpressionKind::Unary:
      return expressionModule_.attr(unaryFunction(value.unaryOperation))(
          expression(*requireOperand(value.left), depth + 1U));
    case ExpressionKind::Binary:
      return expressionModule_.attr(binaryFunction(value.binaryOperation))(
          expression(*requireOperand(value.left), depth + 1U),
          expression(*requireOperand(value.right), depth + 1U));
    case ExpressionKind::Cast:
      return expressionModule_.attr("cast")(
          expression(*requireOperand(value.left), depth + 1U),
          classicalType(value.type, value.width));
    case ExpressionKind::Index:
      return expressionModule_.attr("index")(
          expression(*requireOperand(value.left), depth + 1U),
          expression(*requireOperand(value.right), depth + 1U));
    }
    throw std::runtime_error("Qiskit classical expression has an unknown kind");
  }

  nb::object circuit_;
  const PythonVariables& variables_;
  nb::object clbits_;
  llvm::StringMap<nb::object> cregs_;
  nb::object expressionModule_;
  nb::object typesModule_;
};

using PythonParameterGroups = llvm::StringMap<nb::object>;
using PythonSymbols = llvm::StringMap<nb::object>;
struct OutputGate {
  nb::object operation;
  std::string nativeName;
};
using NativeGateRegistry = llvm::StringMap<OutputGate>;

struct OutputParameters {
  PythonSymbols symbols;
  PythonParameterGroups groups;
};

class NativeCircuitWriter final : public CircuitWriter {
public:
  NativeCircuitWriter(uint32_t looseQubits, uint32_t looseClbits,
                      SharedPythonTypes python,
                      std::shared_ptr<OutputParameters> parameters,
                      std::shared_ptr<NativeGateRegistry> gates,
                      const mlir::CompilerTarget* target)
      : NativeCircuitWriter(qk_circuit_new(looseQubits, looseClbits),
                            std::move(python), std::move(parameters),
                            std::move(gates), {}, target) {}

  NativeCircuitWriter(QkCircuit* circuit, SharedPythonTypes python,
                      std::shared_ptr<OutputParameters> parameters,
                      std::shared_ptr<NativeGateRegistry> gates,
                      PythonVariables variables,
                      const mlir::CompilerTarget* target)
      : data_(nb::steal<nb::object>(qk_circuit_to_python(circuit))),
        variables_(std::move(variables)), python_(std::move(python)),
        parameters_(std::move(parameters)), gates_(std::move(gates)),
        target_(target) {
    if (!data_.is_valid()) {
      throwPythonError("Qiskit failed to construct output CircuitData");
    }
    // Keep Python's generated circuit names; to_python_full uses "unnamed".
    pythonCircuit_ = python_->circuit.attr("QuantumCircuit")();
    pythonCircuit_.attr("_data") = data_;
    circuit_ = qk_circuit_borrow_from_python(data_.ptr());
    if (circuit_ == nullptr) {
      throwPythonError("Qiskit rejected output CircuitData");
    }
  }

  [[nodiscard]] std::unique_ptr<CircuitWriter> createBlock() const override {
    return std::make_unique<NativeCircuitWriter>(
        qk_circuit_copy_empty_like(circuit_, QkVarsMode_Drop,
                                   QkBlocksMode_Drop),
        python_, parameters_, gates_, variables_, target_);
  }

  void addQuantumRegister(std::string_view name, uint32_t size) override {
    auto* reg = qk_quantum_register_new(size, std::string(name).c_str());
    qk_circuit_add_quantum_register(circuit_, reg);
    qk_quantum_register_free(reg);
  }

  void addClassicalRegister(std::string_view name, uint32_t size) override {
    auto* reg = qk_classical_register_new(size, std::string(name).c_str());
    qk_circuit_add_classical_register(circuit_, reg);
    qk_classical_register_free(reg);
  }

  void setGlobalPhase(const Parameter& phase) override {
    if (const auto* number = phase.getNumber()) {
      if (!std::isfinite(number->value)) {
        throw std::runtime_error(
            "cannot construct a non-finite Qiskit parameter");
      }
      auto* native = qk_param_from_double(number->value);
      const auto guard = llvm::scope_exit([native] { qk_param_free(native); });
      checkExitCode(qk_circuit_set_global_phase(circuit_, native),
                    "setting global phase");
      return;
    }
    pythonCircuit_.attr("global_phase") = pythonParameter(phase);
  }

  void setLayout(const mlir::mqt::QubitLayout& layout) override {
    const auto physical = nb::cast<nb::list>(pythonCircuit_.attr("qubits"));
    if (nb::len(physical) != layout.initial.size()) {
      throw std::runtime_error("qubit layout no longer matches circuit "
                               "resources");
    }
    const auto transpiler = nb::module_::import_("qiskit.transpiler");
    const auto circuitModule = python_->circuit;
    const auto input =
        circuitModule.attr("QuantumRegister")(layout.initial.size(), "input");
    nb::dict initial;
    nb::dict indices;
    for (auto [index, site] : llvm::enumerate(layout.initial)) {
      const auto bit = input[nb::int_(index)];
      initial[nb::int_(site)] = bit;
      indices[bit] = nb::int_(index);
    }
    nb::object final = nb::none();
    if (layout.routing) {
      nb::dict positions;
      for (auto [site, output] : llvm::enumerate(*layout.routing)) {
        positions[nb::int_(output)] = physical[site];
      }
      final = transpiler.attr("Layout")(positions);
    }
    pythonCircuit_.attr("_layout") = transpiler.attr("TranspileLayout")(
        transpiler.attr("Layout")(initial), indices, final,
        nb::arg("_input_qubit_count") = layout.inputCount,
        nb::arg("_output_qubit_list") = physical);
  }

  void addGate(const StandardGateMapping mapping,
               const std::vector<uint32_t>& qubits,
               const std::vector<Parameter>& parameters) override {
    if (target_ == nullptr ||
        target_->nativeOperationsKind() !=
            mlir::CompilerTarget::NativeOperations::Kind::Explicit) {
      addGate(mapping, qubits, parameters, nullptr);
      return;
    }
    llvm::SmallVector<mlir::CompilerTarget::SiteId, 4> sites(qubits.begin(),
                                                             qubits.end());
    const auto parameterAt = [&](size_t index) -> std::optional<double> {
      return parameters[index].numericValue();
    };
    const auto base =
        mlir::qc::getStandardGateDescriptor(mapping.gate).operationSymbol;
    const auto selected =
        target_->findOperation(base, qubits.size(), parameters.size(),
                               parameterAt, sites, mapping.controls);
    if (selected.capability == nullptr && target_->hasDeviceConstraints()) {
      const auto* gate = versionGate(mapping);
      throw std::runtime_error(
          "target operation cannot be emitted as native Qiskit " +
          (gate != nullptr ? std::string(gate->name) : base.str()) +
          " on qubits (" +
          llvm::join(
              llvm::map_range(qubits,
                              [](auto qubit) { return std::to_string(qubit); }),
              ", ") +
          ")");
    }
    addGate(mapping, qubits, parameters,
            selected.genericControls ? nullptr : selected.capability);
  }

  void addGate(const StandardGateMapping mapping,
               const std::vector<uint32_t>& qubits,
               const std::vector<Parameter>& parameters,
               const mlir::CompilerTarget::OperationCapability* capability) {
    const auto* gate = versionGate(mapping);
    std::string nativeName;
    std::optional<mlir::NativeGateAlias> alias;
    if (capability != nullptr) {
      if (const auto* named = versionGate(capability->name());
          named != nullptr && named->translation == mapping) {
        gate = named;
      }
      nativeName = capability->name().str();
      alias = capability->nativeAlias();
    }
    const auto extraControls = gate == nullptr ? mapping.controls : 0;
    if (extraControls != 0) {
      gate = versionGate({mapping.gate, 0});
    }
    if (gate == nullptr) {
      const auto& descriptor =
          mlir::qc::getStandardGateDescriptor(mapping.gate);
      throw std::runtime_error("Qiskit " QISKIT_VERSION
                               " output cannot construct standard gate '" +
                               descriptor.operationSymbol.str() + "' with " +
                               std::to_string(mapping.controls) + " controls");
    }
    if (qk_gate_num_qubits(gate->native) + extraControls != qubits.size() ||
        qk_gate_num_params(gate->native) != parameters.size()) {
      throw std::runtime_error("Qiskit gate '" + std::string(gate->name) +
                               "' has incompatible arity");
    }
    if (alias) {
      if (alias->parameters.size() != parameters.size()) {
        throw std::runtime_error("Qiskit native gate '" + nativeName +
                                 "' has incompatible arity");
      }
      nb::list open;
      for (const auto [fixed, parameter] :
           llvm::zip_equal(alias->parameters, parameters)) {
        if (!fixed) {
          open.append(pythonParameter(parameter));
        } else if (const auto* number = parameter.getNumber();
                   number == nullptr ||
                   !(std::abs(number->value - *fixed) <=
                     mlir::mqt::PARAMETER_COMPARISON_TOLERANCE)) {
          throw std::runtime_error("Qiskit native gate '" + nativeName +
                                   "' requires its fixed parameters");
        }
      }
      if (alias->globalPhase != 0.) {
        pythonCircuit_.attr("global_phase") =
            pythonCircuit_.attr("global_phase")
                .attr("__sub__")(alias->globalPhase);
      }
      pythonCircuit_.attr("append")(
          nativeGate(nativeName, standardGates(), open), pythonQubits(qubits));
      return;
    }
    if (extraControls != 0 ||
        (!nativeName.empty() && nativeName != gate->name)) {
      auto operation =
          standardGates()[nb::str(gate->name.data(), gate->name.size())].attr(
              "to_mutable")();
      nb::list values;
      for (const auto& parameter : parameters) {
        values.append(pythonParameter(parameter));
      }
      operation.attr("params") = values;
      if (extraControls != 0) {
        operation = operation.attr("control")(extraControls,
                                              nb::arg("annotated") = false);
      } else {
        // QPY restores renamed standard gates under their standard names.
        const auto circuitModule = python_->circuit;
        auto definition = circuitModule.attr("QuantumCircuit")(qubits.size());
        definition.attr("append")(operation, definition.attr("qubits"),
                                  nb::arg("copy") = false);
        auto alias =
            circuitModule.attr("Gate")(nativeName, qubits.size(), values);
        alias.attr("definition") = definition;
        operation = std::move(alias);
      }
      pythonCircuit_.attr("append")(operation, pythonQubits(qubits),
                                    nb::arg("copy") = false);
      return;
    }
    if (std::ranges::all_of(parameters, [](const Parameter& parameter) {
          return parameter.getNumber() != nullptr;
        })) {
      llvm::SmallVector<double, 4> numbers;
      for (const auto& parameter : parameters) {
        const auto value = parameter.getNumber()->value;
        if (!std::isfinite(value)) {
          throw std::runtime_error(
              "cannot construct a non-finite Qiskit parameter");
        }
        numbers.push_back(value);
      }
      checkExitCode(qk_circuit_gate(circuit_, gate->native, qubits.data(),
                                    numbers.data()),
                    "adding gate");
      return;
    }
    nb::list values;
    for (const auto& parameter : parameters) {
      values.append(pythonParameter(parameter));
    }
    if (!standardInstruction_.is_valid()) {
      standardGateIds_ = nb::module_::import_("qiskit._accelerate.circuit")
                             .attr("StandardGate")
                             .attr("all_gates")();
      standardInstruction_ =
          python_->circuit.attr("CircuitInstruction").attr("from_standard");
    }
    // Qiskit's Python and C gate enums share the all_gates() order.
    auto instruction = standardInstruction_(
        standardGateIds_[static_cast<size_t>(gate->native)],
        pythonQubits(qubits), values);
    // As with numeric appends, this private circuit has no builder scope or
    // cached duration.
    data_.attr("append")(instruction);
  }

  void addCustomGate(std::string_view name, const std::vector<uint32_t>& qubits,
                     const std::vector<Parameter>& parameters,
                     const std::vector<GateModifier>& gateModifiers) override {
    const auto circuitModule = python_->circuit;
    const auto gate = gates_->find(std::string(name));
    if (gate == gates_->end()) {
      throw std::runtime_error("Qiskit custom Gate '" + std::string(name) +
                               "' has no registered definition");
    }
    if (!gate->second.nativeName.empty()) {
      if (target_ == nullptr || !gateModifiers.empty()) {
        throw std::runtime_error(
            "Qiskit native gates require an explicit target and no modifiers");
      }
      llvm::SmallVector<mlir::CompilerTarget::SiteId, 4> sites(qubits.begin(),
                                                               qubits.end());
      const auto values =
          llvm::map_to_vector<4>(parameters, [](const auto& parameter) {
            return parameter.numericValue();
          });
      const auto* selected = target_->findNativeCall(
          gate->second.nativeName, qubits.size(), values, sites);
      if (selected == nullptr) {
        throw std::runtime_error(
            "external gate is not native for the target: " +
            gate->second.nativeName);
      }
      const auto& capability = *selected;
      const auto alias = capability.nativeAlias();
      if (const auto* standard = versionGate(capability.canonicalName());
          !alias && standard != nullptr &&
          qk_gate_num_qubits(standard->native) == qubits.size() &&
          qk_gate_num_params(standard->native) == parameters.size()) {
        addGate(standard->translation, qubits, parameters, &capability);
        return;
      }
      nb::list actualParameters;
      for (const auto& parameter : parameters) {
        actualParameters.append(pythonParameter(parameter));
      }
      auto operation =
          alias
              ? nativeGate(capability.name(), standardGates(), actualParameters)
              : circuitModule.attr("Gate")(capability.name().str(),
                                           qubits.size(), actualParameters);
      pythonCircuit_.attr("append")(operation, pythonQubits(qubits));
      return;
    }
    const nb::object formalParameters = gate->second.operation.attr("params");
    if (nb::len(formalParameters) != parameters.size()) {
      throw std::runtime_error("Qiskit custom Gate '" + std::string(name) +
                               "' has incompatible parameters");
    }
    nb::object operation = gate->second.operation;
    if (!parameters.empty()) {
      nb::dict parameterMap;
      for (size_t index = 0U; index < parameters.size(); ++index) {
        parameterMap[formalParameters[index]] =
            pythonParameter(parameters[index]);
      }
      auto bound =
          operation.attr("definition").attr("assign_parameters")(parameterMap);
      operation = circuitModule.attr("Gate")(operation.attr("name"),
                                             operation.attr("num_qubits"),
                                             parameterMap.attr("values")());
      operation.attr("definition") = std::move(bound);
    }
    if (!gateModifiers.empty()) {
      nb::list modifiers;
      for (const auto& modifier : gateModifiers) {
        switch (modifier.kind) {
        case GateModifierKind::Inverse:
          modifiers.append(circuitModule.attr("InverseModifier")());
          break;
        case GateModifierKind::Control:
          modifiers.append(
              circuitModule.attr("ControlModifier")(modifier.numControls));
          break;
        case GateModifierKind::Power: {
          const auto* exponent = modifier.exponent.getNumber();
          if (exponent == nullptr) {
            throw std::runtime_error(
                "Qiskit custom Gate power must be numeric");
          }
          modifiers.append(
              circuitModule.attr("PowerModifier")(exponent->value));
          break;
        }
        }
      }
      operation =
          circuitModule.attr("AnnotatedOperation")(operation, modifiers);
    }
    pythonCircuit_.attr("append")(operation, pythonQubits(qubits));
  }

  void addMeasure(const uint32_t qubit, const uint32_t clbit) override {
    checkExitCode(qk_circuit_measure(circuit_, qubit, clbit),
                  "adding measurement");
  }

  void addReset(const uint32_t qubit) override {
    checkExitCode(qk_circuit_reset(circuit_, qubit), "adding reset");
  }

  void addDelay(const uint32_t qubit, const DelayDuration& duration) override {
    if (target_ != nullptr &&
        target_->nativeOperationsKind() ==
            mlir::CompilerTarget::NativeOperations::Kind::Explicit) {
      const mlir::CompilerTarget::SiteId site = qubit;
      if (!target_->supportsOperation("delay", 1, 1, llvm::ArrayRef(site))) {
        throw std::runtime_error(
            "target operation cannot be emitted as native Qiskit delay on "
            "qubit " +
            std::to_string(qubit));
      }
    }
    if (const auto* ticks = std::get_if<uint64_t>(&duration.value)) {
      pythonCircuit_.attr("delay")(*ticks, qubit, "dt");
    } else {
      // QPY preserves SI units in typed duration literals.
      const auto literal =
          python_->circuit.attr("Duration")
              .attr(mlir::mqt::stringifyDelayUnit(duration.unit).data())(
                  std::get<double>(duration.value));
      const auto expression = python_->expr.attr("lift")(literal);
      pythonCircuit_.attr("delay")(expression, qubit);
    }
  }

  void addBarrier(const std::vector<uint32_t>& qubits,
                  const std::optional<std::string>& label) override {
    if (label) {
      auto operation = python_->circuit.attr("Barrier")(
          qubits.size(), nb::arg("label") = *label);
      pythonCircuit_.attr("append")(operation, pythonQubits(qubits));
      return;
    }
    checkExitCode(qk_circuit_barrier(circuit_, qubits.data(),
                                     static_cast<uint32_t>(qubits.size())),
                  "adding barrier");
  }

  void addStore(ClassicalTarget target,
                std::unique_ptr<Expression> value) override {
    if (!value) {
      throw std::runtime_error("Qiskit Store has no rvalue");
    }
    const auto& classical = classicalBuilder();
    pythonCircuit_.attr("store")(classical.lvalue(target),
                                 classical.expression(*value));
  }

  void addUnitary(const std::vector<std::complex<double>>& matrix,
                  const std::vector<uint32_t>& qubits,
                  const uint32_t numControls) override {
    if (numControls >= qubits.size()) {
      throw std::runtime_error("Qiskit unitary has an invalid control count");
    }
    const std::vector targets(qubits.begin() + numControls, qubits.end());
    std::vector<QkComplex64> native;
    native.reserve(matrix.size());
    for (const auto value : matrix) {
      native.push_back({.re = value.real(), .im = value.imag()});
    }
    checkExitCode(qk_circuit_unitary(circuit_, native.data(), targets.data(),
                                     static_cast<uint32_t>(targets.size()),
                                     true),
                  "adding unitary");
    if (numControls != 0U) {
      nb::object data = pythonCircuit_.attr("data");
      auto instruction = data[nb::len(data) - 1U];
      auto controlled =
          instruction.attr("operation")
              .attr("control")(numControls, nb::arg("annotated") = true);
      data[nb::len(data) - 1U] =
          instruction.attr("replace")(nb::arg("operation") = controlled,
                                      nb::arg("qubits") = pythonQubits(qubits));
    }
  }

  void declareVariable(ClassicalVariable variable) override {
    const auto& classical = classicalBuilder();
    auto local = python_->expr.attr("Var").attr("new")(
        variable.name, classical.classicalType(variable.type, variable.width));
    pythonCircuit_.attr("add_uninitialized_var")(local);
    if (!variables_.try_emplace(variable.identity, local).second) {
      throw std::runtime_error(
          "Qiskit export contains a duplicate local variable identity");
    }
  }

  void
  addControlFlow(const ControlFlowKind kind, ClassicalTarget target, Loop loop,
                 std::vector<SwitchCase> switchCases,
                 std::vector<std::unique_ptr<CircuitWriter>> blocks) override {
    const bool validBlockCount = [&] {
      switch (kind) {
      case ControlFlowKind::IfElse:
        return blocks.size() == 1U || blocks.size() == 2U;
      case ControlFlowKind::While:
      case ControlFlowKind::For:
        return blocks.size() == 1U;
      case ControlFlowKind::Switch:
        return !blocks.empty() && blocks.size() == switchCases.size();
      case ControlFlowKind::Break:
      case ControlFlowKind::Continue:
        return blocks.empty();
      case ControlFlowKind::Box:
        return false;
      }
      return false;
    }();
    if (!validBlockCount) {
      throw std::runtime_error(
          "Qiskit control flow has an unexpected number of blocks");
    }
    const auto numQubits = qk_circuit_num_qubits(circuit_);
    const auto numClbits = qk_circuit_num_clbits(circuit_);
    std::vector<nb::object> pythonBlocks;
    for (auto& block : blocks) {
      auto body = block->finish();
      if (nb::cast<uint32_t>(body.attr("num_qubits")) != numQubits ||
          nb::cast<uint32_t>(body.attr("num_clbits")) != numClbits) {
        throw std::runtime_error(
            "Qiskit control-flow block has incompatible bit counts");
      }
      for (auto captured : nb::iter(body.attr("iter_captured_vars")())) {
        if (!nb::cast<bool>(pythonCircuit_.attr("has_var")(captured))) {
          pythonCircuit_.attr("add_capture")(captured);
        }
      }
      pythonBlocks.push_back(std::move(body));
    }
    const auto& classical = classicalBuilder();
    auto operation = constructControlFlowOperation(
        kind, target, loop, switchCases, pythonBlocks, classical,
        python_->circuit, numQubits, numClbits);
    pythonCircuit_.attr("append")(operation, pythonCircuit_.attr("qubits"),
                                  pythonCircuit_.attr("clbits"));
  }

  [[nodiscard]] nb::object finish() override {
    return std::move(pythonCircuit_);
  }

private:
  [[nodiscard]] PythonClassicalBuilder& classicalBuilder() {
    // Register resources are fixed before classical operations are emitted.
    if (!classical_) {
      classical_.emplace(pythonCircuit_, variables_, *python_);
    }
    return *classical_;
  }

  [[nodiscard]] nb::list pythonQubits(const std::vector<uint32_t>& qubits) {
    nb::list result;
    if (!qubits_.is_valid()) {
      qubits_ = pythonCircuit_.attr("qubits");
    }
    for (auto qubit : qubits) {
      result.append(qubits_[qubit]);
    }
    return result;
  }

  /// Before export, check node-count and depth limits after expanding
  /// definitions.
  ///
  /// Retain shared children so cached identities remain valid across gates.
  [[nodiscard]] nb::object
  pythonParameter(const std::shared_ptr<const Parameter>& parameter) {
    if (parameter->getNumber() != nullptr ||
        parameter->getSymbol() != nullptr) {
      return pythonParameter(*parameter);
    }
    if (const auto found = expressions_.find(parameter);
        found != expressions_.end()) {
      return found->second;
    }
    auto value = pythonParameter(*parameter);
    expressions_.emplace(parameter, value);
    return value;
  }

  [[nodiscard]] nb::object pythonParameter(const Parameter& parameter) {
    auto& symbols = parameters_->symbols;
    if (const auto* number = parameter.getNumber()) {
      if (!std::isfinite(number->value)) {
        throw std::runtime_error(
            "cannot construct a non-finite Qiskit parameter");
      }
      return nb::float_(number->value);
    }
    if (const auto* symbol = parameter.getSymbol()) {
      auto pythonSymbol = symbols.find(symbol->name);
      if (pythonSymbol == symbols.end()) {
        nb::object value;
        nb::object uuid = nb::none();
        if (symbol->identity) {
          uuid = pythonUuid(python_->uuid,
                            llvm::APInt(128, *symbol->identity, 16));
        }
        if (symbol->group) {
          const auto& metadata = *symbol->group;
          const auto [group, inserted] =
              parameters_->groups.try_emplace(metadata.identity);
          if (inserted) {
            nb::object groupUuid = nb::none();
            if (symbol->identity) {
              auto root = llvm::APInt(128, *symbol->identity, 16);
              root -= metadata.index;
              groupUuid = pythonUuid(python_->uuid, root);
            } else {
              try {
                groupUuid = python_->uuid(metadata.identity);
              } catch (const nb::python_error& error) {
                // Other frontends can use non-UUID group identities.
                if (!error.matches(nb::builtins()["ValueError"])) {
                  throw;
                }
              }
            }
            group->second = python_->circuit.attr("ParameterVector")(
                metadata.name, metadata.size, nb::arg("uuid") = groupUuid);
          }
          value = python_->circuit.attr("ParameterVectorElement")(
              group->second, metadata.index);
          if (!uuid.is_none() && !value.attr("uuid").equal(uuid)) {
            throw std::runtime_error(
                "inconsistent parameter-vector input identities");
          }
        } else {
          value = python_->circuit.attr("Parameter")(symbol->name,
                                                     nb::arg("uuid") = uuid);
        }
        pythonSymbol =
            symbols.try_emplace(symbol->name, std::move(value)).first;
      }
      return nb::borrow<nb::object>(pythonSymbol->second);
    }
    if (const auto* unary = parameter.getUnary()) {
      auto operand = pythonParameter(unary->operand);
      if (nb::isinstance<nb::float_>(operand)) {
        auto numeric = nb::cast<double>(operand);
        switch (unary->operation) {
        case UnaryParameterKind::Negate:
          numeric = -numeric;
          break;
        case UnaryParameterKind::Sin:
          numeric = std::sin(numeric);
          break;
        case UnaryParameterKind::Cos:
          numeric = std::cos(numeric);
          break;
        case UnaryParameterKind::Tan:
          numeric = std::tan(numeric);
          break;
        case UnaryParameterKind::ArcSin:
          numeric = std::asin(numeric);
          break;
        case UnaryParameterKind::ArcCos:
          numeric = std::acos(numeric);
          break;
        case UnaryParameterKind::ArcTan:
          numeric = std::atan(numeric);
          break;
        case UnaryParameterKind::Exp:
          numeric = std::exp(numeric);
          break;
        case UnaryParameterKind::Log:
          numeric = std::log(numeric);
          break;
        case UnaryParameterKind::Abs:
          numeric = std::abs(numeric);
          break;
        case UnaryParameterKind::Conjugate:
          break;
        }
        if (!std::isfinite(numeric)) {
          throw std::runtime_error(
              "cannot construct a non-finite Qiskit parameter");
        }
        return nb::float_(numeric);
      }
      switch (unary->operation) {
      case UnaryParameterKind::Negate:
        return -operand;
      case UnaryParameterKind::Sin:
        return operand.attr("sin")();
      case UnaryParameterKind::Cos:
        return operand.attr("cos")();
      case UnaryParameterKind::Tan:
        return operand.attr("tan")();
      case UnaryParameterKind::ArcSin:
        return operand.attr("arcsin")();
      case UnaryParameterKind::ArcCos:
        return operand.attr("arccos")();
      case UnaryParameterKind::ArcTan:
        return operand.attr("arctan")();
      case UnaryParameterKind::Exp:
        return operand.attr("exp")();
      case UnaryParameterKind::Log:
        return operand.attr("log")();
      case UnaryParameterKind::Abs:
        return operand.attr("abs")();
      case UnaryParameterKind::Conjugate:
        return operand.attr("conjugate")();
      }
    }
    if (const auto* binary = parameter.getBinary()) {
      if (binary->operation == BinaryParameterKind::Add ||
          binary->operation == BinaryParameterKind::Subtract) {
        // Qiskit 2.5 recursively reoptimizes balanced sums. Append their terms
        // incrementally until upstream handles balanced additions efficiently.
        std::vector<std::pair<std::shared_ptr<const Parameter>, bool>> pending{
            {
                binary->right,
                binary->operation == BinaryParameterKind::Subtract,
            },
            {binary->left, false},
        };
        nb::object sum;
        while (!pending.empty()) {
          const auto [term, negative] = pending.back();
          pending.pop_back();
          if (const auto* add = term->getBinary();
              add != nullptr &&
              (add->operation == BinaryParameterKind::Add ||
               add->operation == BinaryParameterKind::Subtract)) {
            pending.emplace_back(
                add->right,
                negative != (add->operation == BinaryParameterKind::Subtract));
            pending.emplace_back(add->left, negative);
          } else {
            auto value = pythonParameter(term);
            if (!sum.is_valid()) {
              sum = std::move(value);
            } else {
              sum = negative ? sum - value : sum + value;
            }
          }
        }
        return sum;
      }
      auto left = pythonParameter(binary->left);
      auto right = pythonParameter(binary->right);
      switch (binary->operation) {
      case BinaryParameterKind::Add:
        return left + right;
      case BinaryParameterKind::Subtract:
        return left - right;
      case BinaryParameterKind::Multiply:
        return left * right;
      case BinaryParameterKind::Divide:
        return left / right;
      case BinaryParameterKind::Power:
        return nb::builtins()["pow"](left, right);
      }
    }
    throw std::runtime_error("unknown normalized parameter expression");
  }

  [[nodiscard]] static nb::object loopIndexSet(const Loop& loop) {
    if (!loop.isRange) {
      throw std::runtime_error(
          "Qiskit circuit export supports only range-based for loops");
    }
    return nb::builtins()["range"](loop.start, loop.stop, loop.step);
  }

  [[nodiscard]] static nb::object loopParameter(const Loop& loop,
                                                const nb::handle body) {
    if (!loop.parameter) {
      return nb::borrow<nb::object>(nb::none());
    }
    const auto* symbol = loop.parameter->getSymbol();
    if (symbol == nullptr) {
      throw std::runtime_error(
          "Qiskit for-loop parameter has invalid symbol metadata");
    }
    const auto parameterName =
        symbol->group ? symbol->group->name + "[" +
                            std::to_string(symbol->group->index) + "]"
                      : symbol->name;
    return pythonAttribute(body, "get_parameter",
                           "Qiskit circuit cannot find its loop parameter")(
        parameterName);
  }

  [[nodiscard]] static nb::object constructControlFlowOperation(
      ControlFlowKind kind, const ClassicalTarget& target, const Loop& loop,
      const std::vector<SwitchCase>& switchCases,
      const std::vector<nb::object>& blocks,
      const PythonClassicalBuilder& classical, const nb::handle circuitModule,
      uint32_t numQubits, uint32_t numClbits) {
    switch (kind) {
    case ControlFlowKind::IfElse:
      return circuitModule.attr("IfElseOp")(
          classical.condition(target), blocks.front(),
          blocks.size() == 2U ? blocks[1] : nb::borrow<nb::object>(nb::none()));
    case ControlFlowKind::While:
      return circuitModule.attr("WhileLoopOp")(classical.condition(target),
                                               blocks.front());
    case ControlFlowKind::For:
      return circuitModule.attr("ForLoopOp")(
          loopIndexSet(loop), loopParameter(loop, blocks.front()),
          blocks.front());
    case ControlFlowKind::Switch: {
      nb::list cases;
      for (size_t index = 0U; index < switchCases.size(); ++index) {
        const auto& switchCase = switchCases[index];
        nb::object labels;
        if (switchCase.isDefault) {
          labels = nb::borrow<nb::object>(circuitModule.attr("CASE_DEFAULT"));
        } else {
          if (switchCase.labels.size() != 1U) {
            throw std::runtime_error(
                "Qiskit circuit export requires one label per switch case");
          }
          labels = nb::int_(switchCase.labels.front());
        }
        cases.append(nb::make_tuple(labels, blocks[index]));
      }
      return circuitModule.attr("SwitchCaseOp")(classical.switchTarget(target),
                                                cases);
    }
    case ControlFlowKind::Break:
      return circuitModule.attr("BreakLoopOp")(numQubits, numClbits);
    case ControlFlowKind::Continue:
      return circuitModule.attr("ContinueLoopOp")(numQubits, numClbits);
    case ControlFlowKind::Box:
      break;
    }
    throw std::runtime_error(
        "Qiskit circuit export encountered an unsupported control-flow kind");
  }

  [[nodiscard]] nb::handle standardGates() {
    if (!standardGates_.is_valid()) {
      standardGates_ =
          python_->library.attr("get_standard_gate_name_mapping")();
    }
    return standardGates_;
  }

  nb::object pythonCircuit_;
  nb::object qubits_;
  // Writer operations mutate this owned CircuitData; they must not replace it.
  nb::object data_;
  QkCircuit* circuit_;
  nb::object standardGates_;
  nb::object standardGateIds_;
  nb::object standardInstruction_;
  PythonVariables variables_;
  std::optional<PythonClassicalBuilder> classical_;
  std::unordered_map<std::shared_ptr<const Parameter>, nb::object> expressions_;
  SharedPythonTypes python_;
  std::shared_ptr<OutputParameters> parameters_;
  std::shared_ptr<NativeGateRegistry> gates_;
  const mlir::CompilerTarget* target_;
};

class NativeTranslation final : public VersionedTranslation {
  static constexpr double SECONDS_PER_CALIBRATION_TICK = 1e-12;

  [[nodiscard]] static std::optional<uint64_t>
  calibrationTime(nb::handle value) {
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

public:
  [[nodiscard]] std::unique_ptr<CircuitReader>
  openCircuit(const nb::handle circuit) const override {
    return std::make_unique<NativeCircuitReader>(
        circuit, std::make_shared<DefinitionRegistry>(python_));
  }
  [[nodiscard]] bool
  supportsGate(const StandardGateMapping gate) const override {
    return versionGate(gate) != nullptr ||
           (gate.controls != 0 && versionGate({gate.gate, 0}) != nullptr);
  }

  static mlir::CompilerTarget::NativeOperations
  readOperations(nb::handle target, nb::handle operationNames, bool strict,
                 std::set<mlir::CompilerTarget::SiteId>* activeSites,
                 std::optional<size_t> nativeWidth = std::nullopt) {
    using Target = mlir::CompilerTarget;
    const auto circuit = nb::module_::import_("qiskit.circuit");
    const auto controlFlow = nb::module_::import_("qiskit.circuit.controlflow");
    const auto ignoredTypes = nb::make_tuple(
        circuit.attr("Barrier"), circuit.attr("ControlFlowOp"),
        controlFlow.attr("BreakLoopOp"), controlFlow.attr("ContinueLoopOp"),
        circuit.attr("Store"));
    const auto available = target.attr("operation_names");
    std::set<std::string> names;
    for (auto item : nb::borrow<nb::iterable>(operationNames.is_none()
                                                  ? nb::handle(available)
                                                  : operationNames)) {
      names.insert(nb::cast<std::string>(item));
    }

    const auto selectedNames = names;
    if (activeSites != nullptr) {
      for (auto item : nb::borrow<nb::iterable>(available)) {
        names.insert(nb::cast<std::string>(item));
      }
    }

    const bool selectNamedControls =
        activeSites == nullptr || !operationNames.is_none();
    bool hasGlobalInstruction = false;
    bool hasGlobalDelay = false;
    std::vector<Target::OperationCapability> operations;
    for (const auto& operationName : names) {
      const auto quotedName =
          nb::cast<std::string>(nb::repr(nb::cast(operationName)));
      if (!nb::cast<bool>(available.attr("__contains__")(operationName))) {
        throw nb::value_error(
            ("Qiskit target does not expose operation " + quotedName).c_str());
      }
      const auto instruction =
          target.attr("operation_from_name")(operationName);
      if (nativeWidth && !instruction.is_type() &&
          nb::cast<size_t>(instruction.attr("num_qubits")) > *nativeWidth) {
        continue;
      }
      const auto properties =
          nb::cast<nb::dict>(target[nb::cast(operationName)]);
      const bool global = properties.contains(nb::none());
      const auto instructionType =
          instruction.is_type() ? nb::handle(instruction) : instruction.type();
      const auto rAngle = nativeRAngle(instruction, operationName);
      const bool isDelay = nb::isinstance(instruction, circuit.attr("Delay"));
      const auto nativeName =
          rAngle    ? std::optional<std::string>("r")
          : isDelay ? std::optional<std::string>("delay")
          : nb::isinstance(instruction, circuit.attr("Measure"))
              ? std::optional<std::string>("measure")
          : nb::isinstance(instruction, circuit.attr("Reset"))
              ? std::optional<std::string>("reset")
              : nativeGateName(instruction, selectNamedControls);
      if (properties.empty() || nb::issubclass(instructionType, ignoredTypes) ||
          nativeName == "gphase") {
        if (!operationNames.is_none() &&
            selectedNames.contains(operationName)) {
          throw nb::value_error(("Qiskit target operation " + quotedName +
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

      if (!selectedNames.contains(operationName)) {
        continue;
      }

      std::string reason;
      size_t numParameters = 0;
      std::vector<std::optional<double>> fixedParameters;
      std::vector<std::optional<Target::OperationCapability::ParameterBounds>>
          parameterBounds;
      if (nb::isinstance(instruction, circuit.attr("ControlledGate")) &&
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
          if (nb::isinstance(value, circuit.attr("ParameterExpression")) &&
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
        if (isDelay &&
            (fixedParameters.size() != 1 || fixedParameters.front())) {
          supported = false;
        }
        if (supported && nb::cast<bool>(target.attr("gate_has_angle_bounds")(
                             operationName))) {
          for (const auto bound : {
                   -std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::infinity(),
               }) {
            if (!nb::cast<bool>(target.attr("supported_angle_bound")(
                    operationName,
                    std::vector<double>(numParameters, bound)))) {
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
        message += quotedName;
        if (strict || !operationNames.is_none()) {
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
              nb::cast<std::vector<Target::SiteId>>(tuple), duration,
              fidelity)));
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

  [[nodiscard]] mlir::CompilerTarget::NativeOperations
  importNativeOperations(nb::handle source, nb::handle operationNames,
                         bool strict,
                         std::optional<size_t> nativeWidth) const override {
    return readOperations(source, operationNames, strict, nullptr, nativeWidth);
  }

  [[nodiscard]] mlir::PayloadSpecification
  payloadSpecification(nb::handle target) const override {
    using Capability = mlir::ProgramCapability;
    const auto circuit = nb::module_::import_("qiskit.circuit");
    std::vector<Capability> capabilities;
    const auto supports = [&](const char* name, const char* type) {
      return target.is_none() ||
             (nb::cast<bool>(
                  target.attr("operation_names").attr("__contains__")(name)) &&
              target.attr("operation_from_name")(name).is(circuit.attr(type)));
    };
    for (const auto& [name, type, kind] : {
             std::tuple{"if_else", "IfElseOp", ControlFlowKind::IfElse},
             std::tuple{"for_loop", "ForLoopOp", ControlFlowKind::For},
             std::tuple{"while_loop", "WhileLoopOp", ControlFlowKind::While},
             std::tuple{"switch_case", "SwitchCaseOp", ControlFlowKind::Switch},
         }) {
      if (supports(name, type)) {
        capabilities.push_back({.id = controlFlowCapability(kind).str()});
      }
    }
    if (supports("store", "Store")) {
      capabilities.push_back({.id = Capability::CLASSICAL_ASSIGNMENT.str()});
    }
    return unwrap(mlir::PayloadSpecification::create(
        {
            .id = "qiskit",
            .version = std::to_string(QISKIT_VERSION_MAJOR) + "." +
                       std::to_string(QISKIT_VERSION_MINOR),
            .profile = "",
            .encoding = mlir::PayloadEncoding::Binary,
        },
        std::move(capabilities), true));
  }

  [[nodiscard]] mlir::CompilerTarget
  importTarget(nb::handle target, nb::handle operationNames,
               const std::optional<std::string>& name,
               bool strict) const override {
    using Target = mlir::CompilerTarget;
    size_t numQubits = 0;
    if (!nb::try_cast(target.attr("num_qubits"), numQubits) || numQubits == 0) {
      throw nb::value_error(
          "Qiskit target must have a known positive qubit count");
    }
    std::set<Target::SiteId> activeSites;
    const auto nativeOperations =
        readOperations(target, operationNames, strict, &activeSites);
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
        const nb::object properties =
            qubitProperties[static_cast<size_t>(site)];
        if (!properties.is_none()) {
          t1 = calibrationTime(properties.attr("t1"));
          t2 = calibrationTime(properties.attr("t2"));
        }
      }
      sites.push_back(unwrap(
          Target::Site::create(site, std::nullopt, t1 == 0 ? std::nullopt : t1,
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
        llvm::any_of(
            sites, [](const auto& site) { return site.hasCoherenceTimes(); }) ||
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

  [[nodiscard]] std::unique_ptr<CircuitWriter>
  createCircuit(const uint32_t looseQubits, const uint32_t looseClbits,
                const mlir::CompilerTarget* target) const override {
    return std::make_unique<NativeCircuitWriter>(
        looseQubits, looseClbits, python_, parameters_, gates_, target);
  }

  void registerNativeGate(std::string_view symbol,
                          std::string_view name) override {
    gates_->try_emplace(symbol, OutputGate{.nativeName = std::string(name)});
  }

  void registerCustomGate(std::string_view symbol, std::string_view name,
                          const std::vector<std::string>& formalParameters,
                          std::unique_ptr<CircuitWriter> definition) override {
    if (gates_->contains(symbol)) {
      throw std::runtime_error("Qiskit custom Gate '" + std::string(symbol) +
                               "' is already registered");
    }
    auto circuit = definition->finish();
    circuit.attr("name") = nb::str(name.data(), name.size());
    nb::list parameters;
    try {
      for (const auto& parameter : formalParameters) {
        parameters.append(pythonAttribute(
            circuit, "get_parameter",
            "Qiskit custom definition cannot resolve a formal parameter")(
            parameter));
      }
    } catch (const nb::python_error& error) {
      throwPythonError(
          "Qiskit custom definition cannot resolve a formal parameter", error);
    }
    auto gate = nb::module_::import_("qiskit.circuit")
                    .attr("Gate")(nb::str(name.data(), name.size()),
                                  circuit.attr("num_qubits"), parameters);
    gate.attr("definition") = circuit;
    gates_->try_emplace(
        symbol, OutputGate{.operation = std::move(gate), .nativeName = {}});
  }

private:
  [[nodiscard]] static std::optional<std::string>
  nativeGateName(nb::handle operation, bool selectNamedControls) {
    if (!nb::isinstance(operation,
                        nb::module_::import_("qiskit.circuit").attr("Gate")) ||
        (nb::hasattr(operation, "base_gate") && !canUnwrapControl(operation))) {
      return std::nullopt;
    }
    const auto identity = pythonStandardGateIdentity(operation);
    if (identity.is_none()) {
      return std::nullopt;
    }
    const auto name = pythonStringAttribute(
        identity, "name", "Qiskit standard gate has an invalid name");
    const auto* gate = versionGate(name);
    if (gate == nullptr) {
      return std::nullopt;
    }
    const auto& base =
        mlir::qc::getStandardGateDescriptor(gate->translation.gate);
    const auto controls = gate->translation.controls + base.controlCount;
    // Default device discovery keeps routing edges to controlled Paulis.
    if (controls != 0 &&
        (controls != 1 || base.targetCount != 1 ||
         (!selectNamedControls &&
          !llvm::is_contained({"x", "y", "z"}, base.operationSymbol)))) {
      return std::nullopt;
    }
    return mlir::canonicalOperationName(name);
  }

  SharedPythonTypes python_ = std::make_shared<const PythonTypes>();
  std::shared_ptr<OutputParameters> parameters_ =
      std::make_shared<OutputParameters>();
  std::shared_ptr<NativeGateRegistry> gates_ =
      std::make_shared<NativeGateRegistry>();
};

} // namespace

[[nodiscard]] static inline std::unique_ptr<VersionedTranslation>
createTranslation() {
  static const auto VERSION = [] {
    if (qk_import() < 0) {
      throwPythonError("failed to initialize the Qiskit " QISKIT_VERSION
                       " C API");
    }
    return qk_api_version();
  }();
  const auto major = (VERSION >> 24U) & 0xffU;
  if (major != 2U ||
      VERSION !=
          nb::cast<uint32_t>(nb::module_::import_("qiskit._accelerate.capi")
                                 .attr("API_VERSION")) ||
      // Qiskit's version macro uses signed shifts.
      // NOLINTNEXTLINE(bugprone-signed-bitwise)
      VERSION < static_cast<uint32_t>(QISKIT_VERSION_HEX)) {
    throw std::runtime_error("Qiskit C API capsule version does not match the "
                             "selected " QISKIT_VERSION " translation");
  }
  return std::make_unique<NativeTranslation>();
}

} // namespace mqt::bindings::qiskit

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
// NOLINTEND(cppcoreguidelines-pro-type-cstyle-cast)
// NOLINTEND(misc-anonymous-namespace-in-header)
