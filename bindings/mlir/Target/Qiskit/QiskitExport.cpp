/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

// Keep the public declaration visible so this definition is type-checked.
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Transforms/LegalizePayloadControlFlow.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/MeasurementStores.h"
#include "mqt/Dialect/QC/Translation/QubitReferences.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Support/IntegerExpressions.h"

#include "Qiskit.h" // IWYU pragma: keep
#include "QiskitTranslation.h"
#include "QiskitVersion.h"

#include "nanobind/nanobind.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Casting.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bindings::qiskit {

constexpr size_t MAX_EXPORT_CONTROL_FLOW_DEPTH = 64U;
constexpr size_t MAX_EXPORT_EXPRESSION_DEPTH = 64U;
// Bounded bit-based casts between jeff native widths expand expression trees.
constexpr size_t MAX_EXPORT_EXPRESSION_NODES = 16384U;
constexpr size_t MAX_EXPORT_GATE_CALL_DEPTH = 64U;

namespace {
struct ExportedControlFlow;

struct ExportedInstruction {
  enum class Kind : uint8_t {
    Gate,
    CustomGate,
    Measure,
    Reset,
    Delay,
    Barrier,
    Unitary,
    Store,
    ControlFlow,
  };
  Kind kind = Kind::Gate;
  StandardGateMapping gate;
  std::string customGate;
  std::vector<uint32_t> qubits;
  std::optional<std::string> barrierLabel = std::nullopt;
  std::unique_ptr<DelayDuration> delay;
  uint32_t clbit = 0;
  std::vector<Parameter> parameters;
  std::vector<std::complex<double>> matrix;
  std::vector<GateModifier> modifiers;
  uint32_t unitaryControls = 0;
  ClassicalTarget target;
  std::unique_ptr<Expression> value;
  std::unique_ptr<ExportedControlFlow> controlFlow;
};

using ExportedParameters = llvm::DenseMap<mlir::Value, Parameter>;

struct ExportedCircuit {
  Parameter globalPhase = Parameter::number(0.0);
  std::vector<ClassicalVariable> variables;
  std::vector<ExportedInstruction> instructions;
};

struct ExportedGateDefinition {
  std::string symbol;
  std::string name;
  std::vector<std::string> formalParameters;
  uint32_t numQubits = 0U;
  ExportedCircuit circuit;
};

struct ExportedControlFlow {
  ControlFlowKind kind = ControlFlowKind::IfElse;
  ClassicalTarget target;
  Loop loop;
  std::vector<SwitchCase> switchCases;
  std::vector<ExportedCircuit> blocks;
};
} // namespace

[[noreturn]] static void throwExportedParameterExpressionSizeError() {
  throw std::runtime_error("QC parameter expression exceeds the supported " +
                           std::to_string(MAX_PARAMETER_EXPRESSION_NODES) +
                           "-node size");
}

[[noreturn]] static void throwExportedParameterExpressionDepthError() {
  throw std::runtime_error("QC parameter expression exceeds the supported " +
                           std::to_string(MAX_PARAMETER_EXPRESSION_DEPTH) +
                           "-level nesting depth");
}

[[nodiscard]] static Parameter
exportParameterImpl(mlir::Value value, ExportedParameters& parameters,
                    const size_t depth, size_t& nodes) {
  if (depth > MAX_PARAMETER_EXPRESSION_DEPTH) {
    throwExportedParameterExpressionDepthError();
  }
  if (const auto cached = parameters.find(value); cached != parameters.end()) {
    return cached->second;
  }
  if (++nodes > MAX_PARAMETER_EXPRESSION_NODES) {
    throwExportedParameterExpressionSizeError();
  }
  if (const auto number = mlir::mqt::valueToDouble(value)) {
    auto result = Parameter::number(*number);
    if (!value.hasOneUse()) {
      parameters.try_emplace(value, result);
    }
    return result;
  }
  if (!value.getType().isF64()) {
    throw std::runtime_error(
        "Qiskit circuit export requires f64 scalar parameters");
  }
  auto* const operation = value.getDefiningOp();
  if (operation == nullptr || operation->getNumResults() != 1U ||
      operation->getResult(0) != value) {
    throw std::runtime_error(
        "Qiskit runtime classical gate parameters are not supported; use a "
        "constant or symbolic gate parameter");
  }
  const auto unary = [&](const UnaryParameterKind kind) {
    if (operation->getNumOperands() != 1U) {
      throw std::runtime_error("QC parameter operation '" +
                               operation->getName().getStringRef().str() +
                               "' has invalid arity");
    }
    return Parameter::unary(kind,
                            exportParameterImpl(operation->getOperand(0),
                                                parameters, depth + 1U, nodes));
  };
  const auto binary = [&](const BinaryParameterKind kind) {
    if (operation->getNumOperands() != 2U) {
      throw std::runtime_error("QC parameter operation '" +
                               operation->getName().getStringRef().str() +
                               "' has invalid arity");
    }
    auto left = exportParameterImpl(operation->getOperand(0), parameters,
                                    depth + 1U, nodes);
    auto right = exportParameterImpl(operation->getOperand(1), parameters,
                                     depth + 1U, nodes);
    return Parameter::binary(kind, std::move(left), std::move(right));
  };

  Parameter result;
  if (llvm::isa<mlir::arith::AddFOp>(*operation)) {
    result = binary(BinaryParameterKind::Add);
  } else if (llvm::isa<mlir::arith::SubFOp>(*operation)) {
    result = binary(BinaryParameterKind::Subtract);
  } else if (llvm::isa<mlir::arith::MulFOp>(*operation)) {
    result = binary(BinaryParameterKind::Multiply);
  } else if (llvm::isa<mlir::arith::DivFOp>(*operation)) {
    result = binary(BinaryParameterKind::Divide);
  } else if (llvm::isa<mlir::math::PowFOp>(*operation)) {
    result = binary(BinaryParameterKind::Power);
  } else if (llvm::isa<mlir::arith::NegFOp>(*operation)) {
    result = unary(UnaryParameterKind::Negate);
  } else if (llvm::isa<mlir::math::SinOp>(*operation)) {
    result = unary(UnaryParameterKind::Sin);
  } else if (llvm::isa<mlir::math::CosOp>(*operation)) {
    result = unary(UnaryParameterKind::Cos);
  } else if (llvm::isa<mlir::math::TanOp>(*operation)) {
    result = unary(UnaryParameterKind::Tan);
  } else if (llvm::isa<mlir::math::AsinOp>(*operation)) {
    result = unary(UnaryParameterKind::ArcSin);
  } else if (llvm::isa<mlir::math::AcosOp>(*operation)) {
    result = unary(UnaryParameterKind::ArcCos);
  } else if (llvm::isa<mlir::math::AtanOp>(*operation)) {
    result = unary(UnaryParameterKind::ArcTan);
  } else if (llvm::isa<mlir::math::ExpOp>(*operation)) {
    result = unary(UnaryParameterKind::Exp);
  } else if (llvm::isa<mlir::math::LogOp>(*operation)) {
    result = unary(UnaryParameterKind::Log);
  } else if (llvm::isa<mlir::math::AbsFOp>(*operation)) {
    result = unary(UnaryParameterKind::Abs);
  } else {
    throw std::runtime_error(
        "Qiskit circuit export does not support scalar parameter operation '" +
        operation->getName().getStringRef().str() + "'");
  }
  parameters.try_emplace(value, result);
  return result;
}

[[nodiscard]] static Parameter exportParameter(mlir::Value value,
                                               ExportedParameters& parameters) {
  size_t nodes = 0U;
  return exportParameterImpl(value, parameters, 1U, nodes);
}

static void validateExportParameterImpl(const Parameter& parameter,
                                        const size_t depth, size_t& nodes,
                                        llvm::StringSet<>& names) {
  if (depth > MAX_PARAMETER_EXPRESSION_DEPTH) {
    throwExportedParameterExpressionDepthError();
  }
  if (++nodes > MAX_PARAMETER_EXPRESSION_NODES) {
    throwExportedParameterExpressionSizeError();
  }
  if (parameter.getNumber() != nullptr) {
    return;
  }
  if (const auto* symbol = parameter.getSymbol()) {
    if (symbol->name.empty()) {
      throw std::runtime_error("QC parameter symbol has an invalid name");
    }
    if (symbol->name.find('\0') != std::string::npos) {
      throw std::runtime_error(
          "QC parameter symbol name contains a null character");
    }
    names.insert(symbol->name);
    return;
  }
  if (const auto* unary = parameter.getUnary()) {
    validateExportParameterImpl(*unary->operand, depth + 1U, nodes, names);
    return;
  }
  if (const auto* binary = parameter.getBinary()) {
    validateExportParameterImpl(*binary->left, depth + 1U, nodes, names);
    validateExportParameterImpl(*binary->right, depth + 1U, nodes, names);
    return;
  }
  throw std::runtime_error("unknown QC parameter expression");
}

static void validateExportParameter(const Parameter& parameter,
                                    llvm::StringSet<>& names) {
  size_t nodes = 0U;
  validateExportParameterImpl(parameter, 1U, nodes, names);
}

[[nodiscard]] static bool
isParameterExpressionOperation(mlir::Operation& operation) {
  return llvm::isa<mlir::arith::AddFOp, mlir::arith::SubFOp,
                   mlir::arith::MulFOp, mlir::arith::DivFOp,
                   mlir::arith::NegFOp, mlir::math::PowFOp, mlir::math::SinOp,
                   mlir::math::CosOp, mlir::math::TanOp, mlir::math::AsinOp,
                   mlir::math::AcosOp, mlir::math::AtanOp, mlir::math::ExpOp,
                   mlir::math::LogOp, mlir::math::AbsFOp>(operation);
}

[[nodiscard]] static uint32_t checkedIndex(const int64_t index,
                                           const std::string_view kind) {
  if (index < 0 ||
      std::cmp_greater(index, std::numeric_limits<uint32_t>::max())) {
    throw std::runtime_error(std::string(kind) +
                             " index cannot be represented by Qiskit");
  }
  return static_cast<uint32_t>(index);
}

[[nodiscard]] static uint32_t checkedIndex(const uint64_t index,
                                           const std::string_view kind) {
  if (index > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error(std::string(kind) +
                             " index cannot be represented by Qiskit");
  }
  return static_cast<uint32_t>(index);
}

[[nodiscard]] static mlir::CompilerTarget::SiteId
checkedTargetSiteId(const uint64_t index) {
  using SiteId = mlir::CompilerTarget::SiteId;
  if (!std::in_range<SiteId>(index)) {
    throw std::runtime_error(
        "QC static qubit index cannot be represented by a compiler target "
        "site ID");
  }
  return static_cast<SiteId>(index);
}

[[nodiscard]] static uint32_t checkedAdd(const uint32_t left,
                                         const uint32_t right,
                                         const std::string_view kind) {
  if (right > std::numeric_limits<uint32_t>::max() - left) {
    throw std::runtime_error(std::string(kind) +
                             " count cannot be represented by Qiskit");
  }
  return left + right;
}

using mlir::mqt::PayloadControlFeature;
using mlir::mqt::PayloadControlSupport;

namespace {
struct QuantumRegister {
  std::string name;
  uint32_t start;
  uint32_t size;
};

struct ExportState {
  explicit ExportState(const PayloadControlSupport* support)
      : controlSupport(support) {}

  const PayloadControlSupport* controlSupport;

  struct ClassicalRegisterInfo {
    size_t registerIndex;
    uint32_t base;
    uint32_t size;
  };

  llvm::DenseMap<mlir::Value, uint32_t> qubits;
  llvm::DenseMap<mlir::Value, uint32_t> quantumBases;
  llvm::DenseMap<mlir::Value, uint32_t> quantumSizes;
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> qubitReferences;
  llvm::DenseMap<mlir::Value, ClassicalRegisterInfo> classicalRegisterInfo;
  llvm::DenseSet<mlir::Operation*> expressionOperations;
  llvm::DenseMap<mlir::Value, size_t> expressionDepths;
  std::vector<QuantumRegister> quantumRegisters;
  std::vector<Register> classicalRegisters;
  ExportedParameters parameters;
  llvm::DenseMap<mlir::Value, ClassicalVariable> locals;
  size_t nextVariable = 0;
  using BlockWrites =
      llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Operation*>>;
  using WriteIndex = llvm::DenseMap<mlir::Block*, BlockWrites>;
  WriteIndex writes;
  std::vector<Parameter> inputParameters;
  llvm::StringSet<> parameterNames;
  ParameterGroupRegistry parameterGroups;
  size_t nextLoopParameter = 0U;
  uint32_t numQubits = 0;
  uint32_t numClbits = 0;
};
} // namespace

[[nodiscard]] static ParameterGroup
parameterGroup(const mlir::Attribute attribute) {
  const auto metadata = llvm::dyn_cast<mlir::DictionaryAttr>(attribute);
  if (!metadata || metadata.size() != 4U) {
    throw std::runtime_error(
        "Qiskit circuit export requires complete and valid parameter-group "
        "metadata");
  }
  const auto identity = metadata.getAs<mlir::StringAttr>("identity");
  const auto name = metadata.getAs<mlir::StringAttr>("name");
  const auto index = metadata.getAs<mlir::IntegerAttr>("index");
  const auto size = metadata.getAs<mlir::IntegerAttr>("size");
  if (!identity || !name || !index || !size || identity.getValue().empty() ||
      identity.getValue().contains('\0') || name.getValue().contains('\0') ||
      !index.getType().isInteger(64) || index.getInt() < 0 ||
      !size.getType().isInteger(64) || size.getInt() < 0) {
    throw std::runtime_error(
        "Qiskit circuit export requires complete and valid parameter-group "
        "metadata");
  }
  return {
      .identity = identity.str(),
      .name = name.str(),
      .index = static_cast<uint64_t>(index.getInt()),
      .size = static_cast<uint64_t>(size.getInt()),
  };
}

[[nodiscard]] static bool parameterUsesName(const Parameter& parameter,
                                            const std::string_view name) {
  if (const auto* symbol = parameter.getSymbol()) {
    return symbol->name == name;
  }
  if (const auto* unary = parameter.getUnary()) {
    return parameterUsesName(*unary->operand, name);
  }
  if (const auto* binary = parameter.getBinary()) {
    return parameterUsesName(*binary->left, name) ||
           parameterUsesName(*binary->right, name);
  }
  return false;
}

[[nodiscard]] static bool
circuitUsesParameterName(const ExportedCircuit& circuit,
                         const std::string_view name) {
  if (parameterUsesName(circuit.globalPhase, name)) {
    return true;
  }
  for (const auto& instruction : circuit.instructions) {
    if (llvm::any_of(instruction.parameters, [&](const auto& parameter) {
          return parameterUsesName(parameter, name);
        })) {
      return true;
    }
    if (!instruction.controlFlow) {
      continue;
    }
    if (llvm::any_of(instruction.controlFlow->blocks, [&](const auto& block) {
          return circuitUsesParameterName(block, name);
        })) {
      return true;
    }
  }
  return false;
}

static void validateExportParameters(const ExportedCircuit& circuit,
                                     llvm::StringSet<>& usedNames) {
  const auto validate = [&](const Parameter& parameter) {
    validateExportParameter(parameter, usedNames);
  };
  validate(circuit.globalPhase);
  for (const auto& instruction : circuit.instructions) {
    for (const auto& parameter : instruction.parameters) {
      validate(parameter);
    }
    if (!instruction.controlFlow) {
      continue;
    }
    if (instruction.controlFlow->loop.parameter) {
      validate(*instruction.controlFlow->loop.parameter);
    }
    for (const auto& block : instruction.controlFlow->blocks) {
      validateExportParameters(block, usedNames);
    }
  }
}

static void validateExportParameters(const ExportedCircuit& circuit,
                                     const std::vector<Parameter>& inputs) {
  llvm::StringSet<> usedNames;
  validateExportParameters(circuit, usedNames);
  for (const auto& input : inputs) {
    const auto* symbol = input.getSymbol();
    if (symbol == nullptr) {
      throw std::runtime_error("QC program input is not a parameter symbol");
    }
    if (!usedNames.contains(symbol->name)) {
      throw std::runtime_error(
          "Qiskit circuit export cannot preserve unused named f64 program "
          "input '" +
          symbol->name + "'");
    }
  }
}

static void collectParameters(mlir::func::FuncOp function, ExportState& state) {
  for (auto argument : function.getArguments()) {
    const auto index = argument.getArgNumber();
    const auto name = function.getArgAttrOfType<mlir::StringAttr>(
        index, mlir::mqt::MQTDialect::InputNameAttrHelper::getNameStr());
    if (!argument.getType().isF64() || !name) {
      throw std::runtime_error(
          "Qiskit circuit export requires named f64 program inputs");
    }
    if (name.getValue().contains('\0')) {
      throw std::runtime_error(
          "Qiskit circuit export does not support parameter names with null "
          "characters");
    }
    if (!state.parameterNames.insert(name.getValue()).second) {
      throw std::runtime_error(
          "Qiskit circuit export requires unique parameter names");
    }

    const auto groupAttribute = function.getArgAttr(
        index, mlir::mqt::MQTDialect::ParameterGroupAttrHelper::getNameStr());
    std::optional<ParameterGroup> group;
    if (groupAttribute) {
      group = parameterGroup(groupAttribute);
      if (name.getValue() !=
          group->name + "[" + std::to_string(group->index) + "]") {
        throw std::runtime_error(
            "Qiskit parameter input name does not match its group and index");
      }
      state.parameterGroups.add(*group);
    }
    std::optional<std::string> identity;
    if (const auto id = function.getArgAttrOfType<mlir::IntegerAttr>(
            index, mlir::mqt::MQTDialect::InputIdAttrHelper::getNameStr())) {
      identity = llvm::toString(id.getValue(), 16, false);
    }
    state.parameters[argument] =
        Parameter::symbol(name.str(), std::move(group), std::move(identity));
  }
}

static void addGlobalPhase(ExportedCircuit& circuit, const Parameter& phase) {
  if (const auto* number = phase.getNumber()) {
    if (const auto* globalNumber = circuit.globalPhase.getNumber()) {
      const auto sum = globalNumber->value + number->value;
      if (!std::isfinite(sum)) {
        throw std::runtime_error(
            "QC global phase cannot be represented by Qiskit");
      }
      circuit.globalPhase = Parameter::number(sum);
      return;
    }
    if (std::abs(number->value) <= mlir::mqt::PARAMETER_COMPARISON_TOLERANCE) {
      return;
    }
  } else if (const auto* globalNumber = circuit.globalPhase.getNumber();
             globalNumber != nullptr &&
             std::abs(globalNumber->value) <=
                 mlir::mqt::PARAMETER_COMPARISON_TOLERANCE) {
    circuit.globalPhase = phase;
    return;
  }
  circuit.globalPhase = Parameter::binary(
      BinaryParameterKind::Add, std::move(circuit.globalPhase), phase);
}

[[nodiscard]] static std::vector<uint32_t>
mapQubits(mlir::ValueRange values,
          const llvm::DenseMap<mlir::Value, uint32_t>& qubits) {
  std::vector<uint32_t> result;
  result.reserve(values.size());
  for (auto value : values) {
    const auto found = qubits.find(value);
    if (found == qubits.end()) {
      throw std::runtime_error(
          "QC to Qiskit export could not resolve a qubit operand");
    }
    result.push_back(found->second);
  }
  return result;
}

[[nodiscard]] static ExportedInstruction
collectUnitaryInstruction(mlir::Operation& operation,
                          const llvm::DenseMap<mlir::Value, uint32_t>& qubits,
                          ExportedParameters& parameters);

[[nodiscard]] static std::vector<mlir::Operation*>
modifierBodyOperations(mlir::Region& region) {
  if (!llvm::hasSingleElement(region)) {
    throw std::runtime_error(
        "QC to Qiskit export requires single-block modifier regions");
  }
  std::vector<mlir::Operation*> operations;
  for (auto& operation : region.front()) {
    if (!llvm::isa<mlir::qc::YieldOp, mlir::arith::ConstantOp>(operation) &&
        !isParameterExpressionOperation(operation)) {
      operations.push_back(&operation);
    }
  }
  return operations;
}

[[nodiscard]] static llvm::DenseMap<mlir::Value, uint32_t>
modifierQubitMap(const llvm::DenseMap<mlir::Value, uint32_t>& outer,
                 mlir::Block& block, mlir::ValueRange operands) {
  if (block.getNumArguments() != operands.size()) {
    throw std::runtime_error(
        "QC modifier block arguments do not match its qubit operands");
  }
  llvm::DenseMap<mlir::Value, uint32_t> result;
  for (auto [argument, operand] :
       llvm::zip_equal(block.getArguments(), operands)) {
    const auto mapped = outer.find(operand);
    if (mapped == outer.end()) {
      throw std::runtime_error(
          "QC to Qiskit export could not resolve a modifier qubit");
    }
    result[argument] = mapped->second;
  }
  return result;
}

static void invertGate(ExportedInstruction& instruction) {
  if (instruction.kind == ExportedInstruction::Kind::Unitary) {
    if (instruction.unitaryControls > instruction.qubits.size()) {
      throw std::runtime_error("QC unitary has an invalid control count");
    }
    const auto numTargets =
        instruction.qubits.size() - instruction.unitaryControls;
    if (numTargets >= std::numeric_limits<size_t>::digits / 2U) {
      throw std::runtime_error("QC unitary matrix is too large to represent");
    }
    const auto dimension = size_t{1} << numTargets;
    if (dimension * dimension != instruction.matrix.size()) {
      throw std::runtime_error("QC unitary matrix has an invalid dimension");
    }
    for (size_t row = 0U; row < dimension; ++row) {
      instruction.matrix[row * dimension + row] =
          std::conj(instruction.matrix[row * dimension + row]);
      for (size_t column = row + 1U; column < dimension; ++column) {
        auto& upper = instruction.matrix[row * dimension + column];
        auto& lower = instruction.matrix[column * dimension + row];
        std::swap(upper, lower);
        upper = std::conj(upper);
        lower = std::conj(lower);
      }
    }
    return;
  }
  using Gate = mlir::qc::StandardGate;
  switch (instruction.gate.gate) {
  case Gate::Id:
  case Gate::X:
  case Gate::Y:
  case Gate::Z:
  case Gate::H:
  case Gate::SWAP:
  case Gate::ECR:
    return;
  case Gate::S:
    instruction.gate.gate = Gate::Sdg;
    return;
  case Gate::Sdg:
    instruction.gate.gate = Gate::S;
    return;
  case Gate::T:
    instruction.gate.gate = Gate::Tdg;
    return;
  case Gate::Tdg:
    instruction.gate.gate = Gate::T;
    return;
  case Gate::SX:
    instruction.gate.gate = Gate::SXdg;
    return;
  case Gate::SXdg:
    instruction.gate.gate = Gate::SX;
    return;
  default:
    break;
  }

  if (instruction.gate.gate == Gate::GPhase ||
      instruction.gate.gate == Gate::P || instruction.gate.gate == Gate::RX ||
      instruction.gate.gate == Gate::RY || instruction.gate.gate == Gate::RZ ||
      instruction.gate.gate == Gate::RXX ||
      instruction.gate.gate == Gate::RYY ||
      instruction.gate.gate == Gate::RZZ ||
      instruction.gate.gate == Gate::RZX) {
    if (instruction.parameters.empty()) {
      throw std::runtime_error("QC inverse modifier has invalid arity");
    }
    instruction.parameters.front() = Parameter::unary(
        UnaryParameterKind::Negate, std::move(instruction.parameters.front()));
    return;
  }
  if (instruction.gate.gate == Gate::U && instruction.parameters.size() == 3U) {
    auto parameters = std::move(instruction.parameters);
    instruction.parameters = {
        Parameter::unary(UnaryParameterKind::Negate, std::move(parameters[0])),
        Parameter::unary(UnaryParameterKind::Negate, std::move(parameters[2])),
        Parameter::unary(UnaryParameterKind::Negate, std::move(parameters[1])),
    };
    return;
  }
  throw std::runtime_error(
      "QC inverse modifier has no supported Qiskit gate equivalent");
}

[[nodiscard]] ExportedInstruction
collectUnitaryInstruction(mlir::Operation& operation,
                          const llvm::DenseMap<mlir::Value, uint32_t>& qubits,
                          ExportedParameters& parameters) {
  if (auto call = llvm::dyn_cast<mlir::func::CallOp>(operation)) {
    if (call.getNumResults() != 0) {
      throw std::runtime_error("Qiskit gate calls cannot return values");
    }
    ExportedInstruction result{
        .kind = ExportedInstruction::Kind::CustomGate,
        .customGate = call.getCallee().str(),
    };
    for (auto operand : call.getOperands()) {
      if (operand.getType().isF64()) {
        result.parameters.push_back(exportParameter(operand, parameters));
      } else if (mlir::isa<mlir::qc::QubitType>(operand.getType())) {
        result.qubits.push_back(qubits.at(operand));
      } else {
        throw std::runtime_error(
            "Qiskit gate calls require f64 parameters and qubits");
      }
    }
    return result;
  }
  if (auto call = llvm::dyn_cast<mlir::qc::CallOp>(operation)) {
    ExportedInstruction result{
        .kind = ExportedInstruction::Kind::CustomGate,
        .customGate = call.getCallee().str(),
        .qubits = mapQubits(call.getQubits(), qubits),
    };
    for (auto parameter : call.getParameters()) {
      result.parameters.push_back(exportParameter(parameter, parameters));
    }
    return result;
  }
  if (auto control = llvm::dyn_cast<mlir::qc::CtrlOp>(operation)) {
    auto bodyOperations = modifierBodyOperations(control.getRegion());
    const auto controls = mapQubits(control.getControls(), qubits);
    auto nestedMap = modifierQubitMap(qubits, control.getRegion().front(),
                                      control.getTargets());
    if (controls.size() == 1U && bodyOperations.size() == 2U &&
        llvm::isa<mlir::qc::GPhaseOp>(*bodyOperations[0]) &&
        llvm::isa<mlir::qc::UOp>(*bodyOperations[1])) {
      auto phase = llvm::cast<mlir::qc::GPhaseOp>(*bodyOperations[0]);
      auto unitary = llvm::cast<mlir::qc::UOp>(*bodyOperations[1]);
      auto targets = mapQubits(unitary.getTargets(), nestedMap);
      if (targets.size() != 1U) {
        throw std::runtime_error("QC controlled-U modifier has invalid arity");
      }
      ExportedInstruction result{
          .kind = ExportedInstruction::Kind::Gate,
          .gate = {mlir::qc::StandardGate::CU, 0},
          .qubits = {controls.front(), targets.front()},
      };
      for (auto parameter : unitary.getParameters()) {
        result.parameters.push_back(exportParameter(parameter, parameters));
      }
      result.parameters.push_back(
          exportParameter(phase.getTheta(), parameters));
      return result;
    }
    if (bodyOperations.size() != 1U) {
      throw std::runtime_error(
          "QC control export requires one gate in the modifier body");
    }
    auto result = collectUnitaryInstruction(*bodyOperations.front(), nestedMap,
                                            parameters);
    if (result.kind == ExportedInstruction::Kind::CustomGate) {
      result.modifiers.push_back({
          .kind = GateModifierKind::Control,
          .numControls =
              checkedIndex(static_cast<uint64_t>(controls.size()), "control"),
      });
      result.qubits.insert(result.qubits.begin(), controls.begin(),
                           controls.end());
      return result;
    }
    auto& numControls = result.kind == ExportedInstruction::Kind::Unitary
                            ? result.unitaryControls
                            : result.gate.controls;
    if (std::cmp_greater(controls.size(),
                         std::numeric_limits<uint32_t>::max() - numControls)) {
      throw std::runtime_error("QC control count cannot be represented");
    }
    numControls += static_cast<uint32_t>(controls.size());
    result.qubits.insert(result.qubits.begin(), controls.begin(),
                         controls.end());
    return result;
  }
  if (auto inverse = llvm::dyn_cast<mlir::qc::InvOp>(operation)) {
    auto bodyOperations = modifierBodyOperations(inverse.getRegion());
    if (bodyOperations.size() != 1U) {
      throw std::runtime_error(
          "QC inverse export requires one gate in the modifier body");
    }
    auto nestedMap = modifierQubitMap(qubits, inverse.getRegion().front(),
                                      inverse.getQubits());
    auto result = collectUnitaryInstruction(*bodyOperations.front(), nestedMap,
                                            parameters);
    if (result.kind == ExportedInstruction::Kind::CustomGate) {
      result.modifiers.push_back({.kind = GateModifierKind::Inverse});
    } else {
      invertGate(result);
    }
    return result;
  }
  if (auto power = llvm::dyn_cast<mlir::qc::PowOp>(operation)) {
    auto bodyOperations = modifierBodyOperations(power.getRegion());
    if (bodyOperations.size() != 1U) {
      throw std::runtime_error(
          "QC power export requires one gate in the modifier body");
    }
    const auto exponent = exportParameter(power.getExponent(), parameters);
    const auto* number = exponent.getNumber();
    auto nestedMap =
        modifierQubitMap(qubits, power.getRegion().front(), power.getQubits());
    auto result = collectUnitaryInstruction(*bodyOperations.front(), nestedMap,
                                            parameters);
    if (result.kind == ExportedInstruction::Kind::CustomGate) {
      if (number == nullptr || !std::isfinite(number->value)) {
        throw std::runtime_error(
            "Qiskit custom Gate power must have a finite numeric exponent");
      }
      result.modifiers.push_back(
          {.kind = GateModifierKind::Power, .exponent = exponent});
      return result;
    }
    if (number == nullptr || (number->value != 1.0 && number->value != -1.0)) {
      throw std::runtime_error(
          "QC power export supports only constant exponents 1 and -1 for "
          "standard gates and dense unitaries");
    }
    if (number->value == -1.0) {
      invertGate(result);
    }
    return result;
  }
  if (auto unitary = llvm::dyn_cast<mlir::qc::UnitaryOp>(operation)) {
    const auto matrix =
        llvm::cast<mlir::DenseElementsAttr>(unitary.getMatrix());
    const auto entries = matrix.getValues<std::complex<double>>();
    std::vector<std::complex<double>> values(entries.begin(), entries.end());
    auto targetQubits = mapQubits(unitary.getQubits(), qubits);
    std::ranges::reverse(targetQubits);
    return {
        .kind = ExportedInstruction::Kind::Unitary,
        .qubits = std::move(targetQubits),
        .matrix = std::move(values),
    };
  }
  auto gate = llvm::dyn_cast<mlir::qc::UnitaryOpInterface>(operation);
  if (!gate || llvm::isa<mlir::qc::BarrierOp>(operation)) {
    throw std::runtime_error(
        "QC modifier body is not a constructible standard Qiskit gate");
  }
  ExportedInstruction result{
      .kind = ExportedInstruction::Kind::Gate,
      .qubits = mapQubits(gate.getTargets(), qubits),
  };
  const auto standardGate = mlir::qc::getStandardGate(&operation);
  if (!standardGate) {
    throw std::runtime_error(
        "QC operation has no constructible standard Qiskit gate");
  }
  result.gate.gate = *standardGate;
  for (auto parameter : gate.getParameters()) {
    result.parameters.push_back(exportParameter(parameter, parameters));
  }
  return result;
}

namespace {
enum class TargetUse : uint8_t {
  /// Explicit device mapping with one full-width physical register.
  Explicit,
  /// An attached target can accompany program qubits before placement.
  Inspection,
  /// A QPY circuit for a device must use physical site IDs.
  QPY,
};
} // namespace

[[nodiscard]] static const mlir::CompilerTarget*
collectResources(mlir::func::FuncOp function, ExportState& state,
                 const mlir::CompilerTarget* target, TargetUse use) {
  bool deviceTarget = target != nullptr && target->hasDeviceConstraints();
  llvm::StringSet<> usedNames;
  for (const auto& parameter : state.parameterNames) {
    usedNames.insert(parameter.getKey());
  }
  // Debug names must yield to declared registers, regardless of operation
  // order.
  for (auto& operation : function.getBody().front()) {
    if (const auto name = operation.getAttrOfType<mlir::StringAttr>(
            mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())) {
      usedNames.insert(name.getValue());
    }
    if (deviceTarget) {
      auto alloc = llvm::dyn_cast<mlir::memref::AllocOp>(operation);
      if (llvm::isa<mlir::qc::AllocOp>(operation) ||
          (alloc &&
           llvm::isa<mlir::qc::QubitType>(alloc.getType().getElementType()))) {
        if (use != TargetUse::Inspection) {
          throw std::runtime_error(
              "target-aware Qiskit export requires statically mapped qubits");
        }
        // An attached target can accompany program qubits before placement.
        deviceTarget = false;
        target = nullptr;
      }
    }
  }
  if (deviceTarget) {
    const auto lastQubit = checkedIndex(*target->maxSiteId(), "target site");
    state.numQubits = checkedAdd(lastQubit, 1U, "target qubit");
  }
  llvm::DenseSet<uint32_t> staticIndices;
  for (auto& operation : function.getBody().front()) {
    if (auto staticQubit = llvm::dyn_cast<mlir::qc::StaticOp>(operation)) {
      if (deviceTarget) {
        const auto vertex =
            target->vertexForSite(checkedTargetSiteId(staticQubit.getIndex()));
        if (!vertex) {
          throw std::runtime_error(
              "QC static qubit is not a site of the supplied compiler target");
        }
      }
      const auto index = checkedIndex(staticQubit.getIndex(), "qubit");
      if (!staticIndices.insert(index).second) {
        throw std::runtime_error(
            "QC to Qiskit export does not support aliased static qubits");
      }
      state.qubits[staticQubit.getQubit()] = index;
      state.numQubits =
          std::max(state.numQubits, checkedAdd(index, 1U, "qubit"));
    }
  }
  for (auto& operation : function.getBody().front()) {
    if (auto alloc = llvm::dyn_cast<mlir::qc::AllocOp>(operation)) {
      state.qubits[alloc.getResult()] = state.numQubits;
      if (const auto location = llvm::dyn_cast<mlir::NameLoc>(alloc.getLoc())) {
        const auto name = location.getName().getValue();
        if (!name.empty() && usedNames.insert(name).second) {
          state.quantumRegisters.push_back(
              {.name = name.str(), .start = state.numQubits, .size = 1U});
        }
      }
      state.numQubits = checkedAdd(state.numQubits, 1U, "qubit");
      continue;
    }
    auto alloc = llvm::dyn_cast<mlir::memref::AllocOp>(operation);
    if (!alloc) {
      continue;
    }
    const auto type = alloc.getType();
    if (type.getRank() != 1 || type.isDynamicDim(0)) {
      throw std::runtime_error(
          "QC to Qiskit export supports only static one-dimensional resource "
          "allocations");
    }
    if (llvm::isa<mlir::qc::QubitType>(type.getElementType())) {
      const auto size = checkedIndex(type.getShape()[0], "qubit-register size");
      state.quantumBases[alloc.getResult()] = state.numQubits;
      state.quantumSizes[alloc.getResult()] = size;
      if (const auto name = operation.getAttrOfType<mlir::StringAttr>(
              mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())) {
        if (size == 0U) {
          throw std::runtime_error(
              "Qiskit does not support empty quantum registers");
        }
        state.quantumRegisters.push_back(
            {.name = name.str(), .start = state.numQubits, .size = size});
      }
      state.numQubits = checkedAdd(state.numQubits, size, "qubit");
    } else {
      throw std::runtime_error(
          "QC to Qiskit export encountered an unsupported memory allocation");
    }
  }
  for (auto storage :
       function.getBody().front().getOps<mlir::memref::AllocaOp>()) {
    auto references = mlir::qc::collectQubitReferences(storage);
    if (mlir::failed(references)) {
      throw std::runtime_error(
          "QC to Qiskit export encountered invalid qubit references");
    }
    state.qubitReferences.try_emplace(storage.getResult(),
                                      std::move(*references));
  }
  function.walk([&](mlir::memref::LoadOp load) {
    if (!llvm::isa<mlir::qc::QubitType>(load.getResult().getType()) ||
        load.getIndices().size() != 1U) {
      return;
    }
    const auto index = mlir::getConstantIntValue(load.getIndices().front());
    if (!index) {
      throw std::runtime_error(
          "QC to Qiskit export does not support dynamic qubit indices");
    }
    const auto checked = checkedIndex(*index, "qubit");
    if (const auto references = state.qubitReferences.find(load.getMemRef());
        references != state.qubitReferences.end()) {
      if (checked >= references->second.size()) {
        throw std::runtime_error(
            "QC to Qiskit export encountered an out-of-bounds qubit index");
      }
      const auto qubit = state.qubits.find(references->second[checked]);
      if (qubit == state.qubits.end()) {
        throw std::runtime_error(
            "QC to Qiskit export could not resolve a qubit reference");
      }
      state.qubits[load.getResult()] = qubit->second;
      return;
    }
    const auto base = state.quantumBases.find(load.getMemRef());
    if (base == state.quantumBases.end()) {
      throw std::runtime_error(
          "QC to Qiskit export could not resolve a qubit-register allocation");
    }
    const auto size = state.quantumSizes.find(load.getMemRef());
    if (size == state.quantumSizes.end() || checked >= size->second) {
      throw std::runtime_error(
          "QC to Qiskit export encountered an out-of-bounds qubit index");
    }
    state.qubits[load.getResult()] = checkedAdd(base->second, checked, "qubit");
  });

  for (const auto& [storage, references] : state.qubitReferences) {
    if (const auto name =
            storage.getDefiningOp()->getAttrOfType<mlir::StringAttr>(
                mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())) {
      const auto indices = mapQubits(references, state.qubits);
      if (indices.empty()) {
        throw std::runtime_error(
            "Qiskit does not support empty quantum registers");
      }
      for (auto [offset, bit] : llvm::enumerate(indices)) {
        if (bit != indices.front() + offset) {
          throw std::runtime_error(
              "Qiskit quantum registers require consecutive qubits");
        }
      }
      state.quantumRegisters.push_back({
          .name = name.str(),
          .start = indices.front(),
          .size = static_cast<uint32_t>(indices.size()),
      });
    }
  }

  auto returnOp =
      llvm::cast<mlir::func::ReturnOp>(function.front().getTerminator());
  mlir::ValueRange returnedValues = returnOp.getOperands();
  llvm::DenseSet<mlir::Value> returnedRegisters;
  for (auto result : returnedValues) {
    if (!returnedRegisters.insert(result).second) {
      throw std::runtime_error(
          "QC to Qiskit export does not support duplicate result registers");
    }
  }
  size_t generated = 0;
  const auto nextQuantumName = [&] {
    std::string name;
    do {
      name = "_mqt_q" + std::to_string(generated++);
    } while (!usedNames.insert(name).second);
    return name;
  };
  if (deviceTarget &&
      (use == TargetUse::Explicit || state.quantumRegisters.empty())) {
    state.quantumRegisters.push_back({
        .name = usedNames.insert("q").second ? "q" : nextQuantumName(),
        .start = 0U,
        .size = state.numQubits,
    });
  }
  if (!state.quantumRegisters.empty()) {
    std::ranges::sort(state.quantumRegisters, {}, &QuantumRegister::start);
    std::vector<QuantumRegister> registers;
    uint32_t next = state.quantumRegisters.front().start;
    const auto addGap = [&](const uint32_t end) {
      registers.push_back(
          {.name = nextQuantumName(), .start = next, .size = end - next});
    };
    llvm::StringSet<> registerNames;
    for (auto& reg : state.quantumRegisters) {
      validateRegisterName(reg.name, registerNames, "quantum");
      if (reg.start < next) {
        throw std::runtime_error("Qiskit quantum registers must not overlap");
      }
      if (next < reg.start) {
        addGap(reg.start);
      }
      next = reg.start + reg.size;
      registers.push_back(std::move(reg));
    }
    if (next < state.numQubits) {
      addGap(state.numQubits);
    }
    state.quantumRegisters = std::move(registers);
  }
  llvm::SmallVector<mlir::Value> registers;
  function.walk([&](mlir::cbit::AllocOp alloc) {
    if (!alloc.getResult().use_empty() &&
        !returnedRegisters.contains(alloc.getResult())) {
      registers.push_back(alloc.getResult());
    }
  });
  llvm::append_range(registers, returnedValues);
  // Qiskit exposes all register storage. Put observable outputs last in count
  // order.
  auto reservedNames = usedNames;
  for (auto result : registers) {
    if (auto alloc = result.getDefiningOp<mlir::cbit::AllocOp>()) {
      if (const auto location = llvm::dyn_cast<mlir::NameLoc>(alloc.getLoc())) {
        usedNames.insert(location.getName().getValue());
      }
    }
  }
  size_t generatedRegister = 0U;
  llvm::StringSet<> assignedRegisterNames;
  for (auto result : registers) {
    const auto type =
        llvm::dyn_cast<mlir::cbit::RegisterType>(result.getType());
    if (!type) {
      throw std::runtime_error("QC to Qiskit export supports only Boolean and "
                               "CBit function return values");
    }
    auto alloc = result.getDefiningOp<mlir::cbit::AllocOp>();
    if (!alloc || (returnedRegisters.contains(result) &&
                   alloc->getBlock() != &function.getBody().front())) {
      throw std::runtime_error(
          "QC to Qiskit export requires direct result-register allocations");
    }
    const auto size = checkedIndex(type.getWidth(), "classical-register size");
    state.classicalRegisterInfo[result] = {
        .registerIndex = state.classicalRegisters.size(),
        .base = state.numClbits,
        .size = size,
    };
    auto sourceName = alloc->getAttrOfType<mlir::StringAttr>(
        mlir::mqt::MQTDialect::RegisterNameAttrHelper::getNameStr());
    if (!sourceName) {
      if (const auto location = llvm::dyn_cast<mlir::NameLoc>(alloc.getLoc())) {
        if (!location.getName().getValue().empty() &&
            !reservedNames.contains(location.getName().getValue())) {
          sourceName = location.getName();
        }
      }
    }
    std::string name;
    if (sourceName &&
        assignedRegisterNames.insert(sourceName.getValue()).second) {
      name = sourceName.str();
    } else {
      do {
        name = "_mqt_c" + std::to_string(generatedRegister++);
      } while (!usedNames.insert(name).second);
    }
    Register reg{.name = std::move(name)};
    reg.bits.resize(size);
    std::iota(reg.bits.begin(), reg.bits.end(), state.numClbits);
    state.classicalRegisters.push_back(std::move(reg));
    state.numClbits = checkedAdd(state.numClbits, size, "classical-bit");
  }
  return target;
}

[[nodiscard]] static std::optional<uint64_t>
constantUnsignedInteger(mlir::Value value) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantOp>();
  const auto integer =
      constant ? llvm::dyn_cast<mlir::IntegerAttr>(constant.getValue())
               : mlir::IntegerAttr{};
  if (!integer || integer.getValue().getBitWidth() > 64U) {
    return std::nullopt;
  }
  return integer.getValue().getZExtValue();
}

static void setExpressionType(Expression& expression, const mlir::Type type) {
  if (type.isInteger(1)) {
    expression.type = ClassicalType::Bool;
    expression.width = 1U;
    return;
  }
  if (const auto integer = llvm::dyn_cast<mlir::IntegerType>(type)) {
    expression.type = ClassicalType::Uint;
    expression.width = integer.getWidth();
    return;
  }
  if (type.isF64()) {
    expression.type = ClassicalType::Float;
    expression.width = 64U;
    return;
  }
  throw std::runtime_error(
      "Qiskit classical expressions support only Bool, Uint, and Float");
}

[[nodiscard]] static const Register&
classicalRegister(mlir::Value value, const ExportState& state) {
  const auto info = state.classicalRegisterInfo.find(value);
  if (info == state.classicalRegisterInfo.end() || info->second.size == 0U) {
    throw std::runtime_error("Qiskit classical register could not be resolved");
  }
  return state.classicalRegisters[info->second.registerIndex];
}

[[nodiscard]] static BinaryOperation
comparisonOperation(const mlir::arith::CmpIPredicate predicate) {
  switch (predicate) {
  case mlir::arith::CmpIPredicate::eq:
    return BinaryOperation::Equal;
  case mlir::arith::CmpIPredicate::ne:
    return BinaryOperation::NotEqual;
  case mlir::arith::CmpIPredicate::ult:
    return BinaryOperation::Less;
  case mlir::arith::CmpIPredicate::ule:
    return BinaryOperation::LessEqual;
  case mlir::arith::CmpIPredicate::ugt:
    return BinaryOperation::Greater;
  case mlir::arith::CmpIPredicate::uge:
    return BinaryOperation::GreaterEqual;
  default:
    throw std::runtime_error(
        "Qiskit Uint expressions do not support signed comparisons");
  }
}

[[noreturn]] static void throwClassicalExpressionSizeError() {
  throw std::runtime_error(
      "QC classical expression exceeds the size limit of 16384 nodes");
}

[[noreturn]] static void throwClassicalExpressionDepthError() {
  throw std::runtime_error(
      "QC classical expressions exceed the nesting limit of 64");
}

static void countExpressionNode(size_t& nodeCount) {
  if (++nodeCount > MAX_EXPORT_EXPRESSION_NODES) {
    throwClassicalExpressionSizeError();
  }
}

[[nodiscard]] static std::unique_ptr<Expression>
variableExpression(const ClassicalVariable& variable) {
  auto expression = std::make_unique<Expression>();
  expression->kind = ExpressionKind::Variable;
  expression->variable = variable.identity;
  expression->type = variable.type;
  expression->width = variable.width;
  return expression;
}

[[nodiscard]] static std::unique_ptr<Expression>
castBoolToUintOne(std::unique_ptr<Expression> expression) {
  if (expression->type != ClassicalType::Bool) {
    return expression;
  }
  auto cast = std::make_unique<Expression>();
  cast->kind = ExpressionKind::Cast;
  cast->type = ClassicalType::Uint;
  cast->width = 1U;
  cast->left = std::move(expression);
  return cast;
}

[[nodiscard]] static std::unique_ptr<Expression>
uintCast(std::unique_ptr<Expression> operand, unsigned width,
         size_t& nodeCount) {
  if (operand->type == ClassicalType::Uint && operand->width == width) {
    return operand;
  }
  if (operand->kind == ExpressionKind::ClassicalRegister) {
    // Qiskit's OpenQASM exporter needs a matching-width register cast first.
    countExpressionNode(nodeCount);
    auto exact = std::make_unique<Expression>();
    exact->kind = ExpressionKind::Cast;
    exact->type = ClassicalType::Uint;
    exact->width = operand->width;
    exact->left = std::move(operand);
    operand = std::move(exact);
  }
  countExpressionNode(nodeCount);
  auto cast = std::make_unique<Expression>();
  cast->kind = ExpressionKind::Cast;
  cast->type = ClassicalType::Uint;
  cast->width = width;
  cast->left = std::move(operand);
  return cast;
}

[[nodiscard]] static std::unique_ptr<Expression>
exportExpressionImpl(mlir::Value value, ExportState& state,
                     mlir::Block& evaluationBlock, size_t depth,
                     size_t& nodeCount);

[[nodiscard]] static Expression
exportClassicalBit(mlir::Value reg, mlir::Value index, ExportState& state,
                   mlir::Block& evaluationBlock, const size_t depth,
                   size_t& nodeCount) {
  const auto info = state.classicalRegisterInfo.find(reg);
  if (info == state.classicalRegisterInfo.end()) {
    throw std::runtime_error("Qiskit classical register could not be resolved");
  }
  Expression result;
  result.type = ClassicalType::Bool;
  result.width = 1U;
  if (const auto constant = mlir::getConstantIntValue(index)) {
    const auto checked = checkedIndex(*constant, "classical-bit");
    if (checked >= info->second.size) {
      throw std::runtime_error(
          "Qiskit classical access uses an out-of-bounds index");
    }
    result.kind = ExpressionKind::ClassicalBit;
    result.bit = checkedAdd(info->second.base, checked, "classical-bit");
    return result;
  }
  auto cast = index.getDefiningOp<mlir::arith::IndexCastUIOp>();
  if (!cast) {
    throw std::runtime_error(
        "Qiskit dynamic classical indices require an unsigned integer-to-index "
        "cast");
  }
  state.expressionOperations.insert(cast);
  result.kind = ExpressionKind::Index;
  result.left = std::make_unique<Expression>();
  result.left->kind = ExpressionKind::ClassicalRegister;
  result.left->type = ClassicalType::Uint;
  result.left->width = info->second.size;
  result.left->reg = classicalRegister(reg, state);
  result.right = castBoolToUintOne(exportExpressionImpl(
      cast.getIn(), state, evaluationBlock, depth + 1U, nodeCount));
  if (result.right->type != ClassicalType::Uint) {
    throw std::runtime_error("Qiskit dynamic classical index must be Uint");
  }
  if (result.right->width > 64U) {
    result.right = uintCast(std::move(result.right), 64U, nodeCount);
  }
  return result;
}

[[nodiscard]] static std::unique_ptr<Expression>
exportExpressionImpl(mlir::Value value, ExportState& state,
                     mlir::Block& evaluationBlock, const size_t depth,
                     size_t& nodeCount) {
  if (depth >= MAX_EXPORT_EXPRESSION_DEPTH) {
    throwClassicalExpressionDepthError();
  }
  countExpressionNode(nodeCount);
  if (auto found = state.locals.find(value); found != state.locals.end()) {
    return variableExpression(found->second);
  }
  auto* operation = value.getDefiningOp();
  if (operation == nullptr) {
    throw std::runtime_error(
        "Qiskit classical expressions cannot capture an SSA block argument");
  }
  if (!llvm::isa<mlir::arith::ConstantOp>(operation) &&
      operation->getBlock() != &evaluationBlock) {
    throw std::runtime_error(
        "Qiskit classical expressions cannot capture a computed SSA value "
        "across a control-flow region");
  }

  auto result = std::make_unique<Expression>();
  setExpressionType(*result, value.getType());
  if (auto constant = llvm::dyn_cast<mlir::arith::ConstantOp>(operation)) {
    result->kind = ExpressionKind::Value;
    if (const auto integer =
            llvm::dyn_cast<mlir::IntegerAttr>(constant.getValue())) {
      if (result->type == ClassicalType::Bool) {
        result->boolValue = !integer.getValue().isZero();
      } else if (result->type == ClassicalType::Uint) {
        result->uintValue = integer.getValue();
      } else {
        throw std::runtime_error(
            "Qiskit Float expressions require a floating-point constant");
      }
      return result;
    }
    const auto floating = llvm::dyn_cast<mlir::FloatAttr>(constant.getValue());
    if (!floating || result->type != ClassicalType::Float) {
      throw std::runtime_error(
          "Qiskit classical expression contains an unsupported constant");
    }
    result->floatValue = floating.getValueAsDouble();
    if (!std::isfinite(result->floatValue)) {
      throw std::runtime_error(
          "Qiskit classical floating-point literals must be finite");
    }
    return result;
  }
  if (auto load = llvm::dyn_cast<mlir::cbit::LoadOp>(operation)) {
    state.expressionOperations.insert(operation);
    *result = exportClassicalBit(load.getReg(), load.getIndex(), state,
                                 evaluationBlock, depth, nodeCount);
    return result;
  }
  if (auto read = llvm::dyn_cast<mlir::cbit::ReadOp>(operation)) {
    result->kind = ExpressionKind::ClassicalRegister;
    result->reg = classicalRegister(read.getReg(), state);
    if (read.getType().isInteger(1)) {
      result->kind = ExpressionKind::ClassicalBit;
      result->bit = result->reg.bits.front();
    }
    state.expressionOperations.insert(operation);
    return result;
  }
  if (auto ifOp = llvm::dyn_cast<mlir::scf::IfOp>(operation)) {
    if (ifOp.getNumResults() != 1U || !value.getType().isInteger(1) ||
        ifOp.getElseRegion().empty()) {
      throw std::runtime_error(
          "Qiskit classical expressions support only canonical "
          "short-circuit Boolean scf.if results");
    }
    auto& thenBlock = ifOp.getThenRegion().front();
    auto& elseBlock = ifOp.getElseRegion().front();
    auto thenYield = llvm::cast<mlir::scf::YieldOp>(thenBlock.getTerminator());
    auto elseYield = llvm::cast<mlir::scf::YieldOp>(elseBlock.getTerminator());
    auto thenValue = thenYield.getOperand(0);
    auto elseValue = elseYield.getOperand(0);
    mlir::Value right;
    if (mlir::matchPattern(elseValue, mlir::m_Zero())) {
      result->binaryOperation = BinaryOperation::LogicAnd;
      right = thenValue;
    } else if (mlir::matchPattern(thenValue, mlir::m_One())) {
      result->binaryOperation = BinaryOperation::LogicOr;
      right = elseValue;
    } else {
      throw std::runtime_error(
          "Qiskit classical expressions support only canonical "
          "short-circuit Boolean scf.if results");
    }
    auto condition = exportExpressionImpl(
        ifOp.getCondition(), state, *ifOp->getBlock(), depth + 1U, nodeCount);
    auto rightExpression = exportExpressionImpl(
        right, state,
        result->binaryOperation == BinaryOperation::LogicAnd ? thenBlock
                                                             : elseBlock,
        depth + 1U, nodeCount);
    const auto validateBranch = [&](mlir::Block& branch) {
      for (auto& nested : branch.without_terminator()) {
        if (!llvm::isa<mlir::arith::ConstantOp>(nested) &&
            !state.expressionOperations.contains(&nested)) {
          throw std::runtime_error(
              "Qiskit Boolean scf.if expressions must be side-effect free");
        }
      }
    };
    validateBranch(thenBlock);
    validateBranch(elseBlock);
    state.expressionOperations.insert(operation);
    result->kind = ExpressionKind::Binary;
    result->left = std::move(condition);
    result->right = std::move(rightExpression);
    return result;
  }

  const auto unary = [&](const ExpressionKind kind, mlir::Value operand) {
    result->kind = kind;
    result->left = exportExpressionImpl(operand, state, evaluationBlock,
                                        depth + 1U, nodeCount);
    state.expressionOperations.insert(operation);
    return std::move(result);
  };
  const auto binary = [&](const BinaryOperation kind, mlir::Value left,
                          mlir::Value right,
                          const std::optional<unsigned> bitVectorWidth =
                              std::nullopt) {
    result->kind = ExpressionKind::Binary;
    result->binaryOperation = kind;
    result->left = exportExpressionImpl(left, state, evaluationBlock,
                                        depth + 1U, nodeCount);
    result->right = exportExpressionImpl(right, state, evaluationBlock,
                                         depth + 1U, nodeCount);
    const auto requireUint = [&](std::unique_ptr<Expression>& operand) {
      if (!bitVectorWidth) {
        return;
      }
      if (operand->type == ClassicalType::Uint &&
          operand->width == *bitVectorWidth) {
        return;
      }
      if (operand->kind == ExpressionKind::Value &&
          operand->type == ClassicalType::Bool && *bitVectorWidth == 1U) {
        operand->type = ClassicalType::Uint;
        operand->uintValue = llvm::APInt(1U, operand->boolValue);
        return;
      }
      countExpressionNode(nodeCount);
      auto cast = std::make_unique<Expression>();
      cast->kind = ExpressionKind::Cast;
      cast->type = ClassicalType::Uint;
      cast->width = *bitVectorWidth;
      cast->left = std::move(operand);
      operand = std::move(cast);
    };
    requireUint(result->left);
    requireUint(result->right);
    state.expressionOperations.insert(operation);
    if (bitVectorWidth == 1U && !llvm::isa<mlir::arith::CmpIOp>(operation)) {
      result->type = ClassicalType::Uint;
      countExpressionNode(nodeCount);
      auto boolean = std::make_unique<Expression>();
      boolean->kind = ExpressionKind::Cast;
      boolean->left = std::move(result);
      return boolean;
    }
    return std::move(result);
  };

  const auto uintLiteral = [&](const llvm::APInt& bits) {
    countExpressionNode(nodeCount);
    auto literal = std::make_unique<Expression>();
    literal->type = ClassicalType::Uint;
    literal->width = bits.getBitWidth();
    literal->uintValue = bits;
    return literal;
  };
  const auto uintBinary = [&](BinaryOperation kind, unsigned width,
                              std::unique_ptr<Expression> lhs,
                              std::unique_ptr<Expression> rhs) {
    countExpressionNode(nodeCount);
    auto expression = std::make_unique<Expression>();
    expression->kind = ExpressionKind::Binary;
    expression->type = ClassicalType::Uint;
    expression->width = width;
    expression->binaryOperation = kind;
    expression->left = std::move(lhs);
    expression->right = std::move(rhs);
    return expression;
  };
  if (auto cast = llvm::dyn_cast<mlir::arith::ExtSIOp>(operation)) {
    const auto sourceWidth =
        llvm::cast<mlir::IntegerType>(cast.getIn().getType()).getWidth();
    const auto width = result->width;
    auto operand =
        uintCast(exportExpressionImpl(cast.getIn(), state, evaluationBlock,
                                      depth + 1U, nodeCount),
                 width, nodeCount);
    const auto sign = llvm::APInt::getOneBitSet(width, sourceWidth - 1U);
    state.expressionOperations.insert(operation);
    return uintBinary(BinaryOperation::Subtract, width,
                      uintBinary(BinaryOperation::BitXor, width,
                                 std::move(operand), uintLiteral(sign)),
                      uintLiteral(sign));
  }
  if (auto select = llvm::dyn_cast<mlir::arith::SelectOp>(operation)) {
    if (!llvm::isa<mlir::IntegerType>(value.getType())) {
      throw std::runtime_error("Qiskit selection requires integer values");
    }
    const auto width = result->width;
    const auto operand = [&](mlir::Value input) {
      return uintCast(exportExpressionImpl(input, state, evaluationBlock,
                                           depth + 1U, nodeCount),
                      width, nodeCount);
    };
    auto mask = uintBinary(BinaryOperation::Subtract, width,
                           uintLiteral(llvm::APInt::getZero(width)),
                           operand(select.getCondition()));
    auto difference = uintBinary(BinaryOperation::BitXor, width,
                                 operand(select.getTrueValue()),
                                 operand(select.getFalseValue()));
    auto selected = uintBinary(
        BinaryOperation::BitXor, width, operand(select.getFalseValue()),
        uintBinary(BinaryOperation::BitAnd, width, std::move(difference),
                   std::move(mask)));
    state.expressionOperations.insert(operation);
    if (width != 1U) {
      return selected;
    }
    result->kind = ExpressionKind::Cast;
    result->left = std::move(selected);
    return result;
  }

  if (auto cast = llvm::dyn_cast<mlir::arith::ExtUIOp>(operation)) {
    state.expressionOperations.insert(operation);
    return uintCast(exportExpressionImpl(cast.getIn(), state, evaluationBlock,
                                         depth + 1U, nodeCount),
                    result->width, nodeCount);
  }
  if (llvm::isa<mlir::arith::UIToFPOp, mlir::arith::FPToUIOp>(operation)) {
    return unary(ExpressionKind::Cast, operation->getOperand(0));
  }
  if (auto cast = llvm::dyn_cast<mlir::arith::TruncIOp>(operation)) {
    if (!cast.getType().isInteger(1)) {
      state.expressionOperations.insert(operation);
      return uintCast(exportExpressionImpl(cast.getIn(), state, evaluationBlock,
                                           depth + 1U, nodeCount),
                      result->width, nodeCount);
    }
    result->kind = ExpressionKind::Index;
    if (auto shift = cast.getIn().getDefiningOp<mlir::arith::ShRUIOp>()) {
      result->left = exportExpressionImpl(
          shift.getLhs(), state, evaluationBlock, depth + 1U, nodeCount);
      result->right = exportExpressionImpl(
          shift.getRhs(), state, evaluationBlock, depth + 1U, nodeCount);
      state.expressionOperations.insert(shift);
    } else {
      result->left = exportExpressionImpl(cast.getIn(), state, evaluationBlock,
                                          depth + 1U, nodeCount);
      countExpressionNode(nodeCount);
      auto zero = std::make_unique<Expression>();
      setExpressionType(*zero, cast.getIn().getType());
      zero->kind = ExpressionKind::Value;
      zero->uintValue = llvm::APInt::getZero(zero->width);
      result->right = std::move(zero);
    }
    state.expressionOperations.insert(operation);
    return result;
  }
  if (auto cast = llvm::dyn_cast<mlir::arith::IndexCastUIOp>(operation)) {
    state.expressionOperations.insert(operation);
    return exportExpressionImpl(cast.getIn(), state, evaluationBlock,
                                depth + 1U, nodeCount);
  }
  if (auto op = llvm::dyn_cast<mlir::arith::CmpIOp>(operation)) {
    const auto type = llvm::dyn_cast<mlir::IntegerType>(op.getLhs().getType());
    if (!type) {
      throw std::runtime_error(
          "Qiskit integer comparisons require integer operands");
    }
    const auto width = type.getWidth();
    auto comparison = binary(
        comparisonOperation(mlir::mqt::unsignedPredicate(op.getPredicate())),
        op.getLhs(), op.getRhs(), width);
    if (mlir::mqt::unsignedPredicate(op.getPredicate()) != op.getPredicate()) {
      for (auto* operand : {&comparison->left, &comparison->right}) {
        *operand =
            uintBinary(BinaryOperation::BitXor, width, std::move(*operand),
                       uintLiteral(llvm::APInt::getSignMask(width)));
      }
    }
    return comparison;
  }
  if (auto op = llvm::dyn_cast<mlir::arith::CmpFOp>(operation)) {
    auto kind = BinaryOperation::Equal;
    switch (op.getPredicate()) {
    case mlir::arith::CmpFPredicate::OEQ:
      kind = BinaryOperation::Equal;
      break;
    case mlir::arith::CmpFPredicate::UNE:
      kind = BinaryOperation::NotEqual;
      break;
    case mlir::arith::CmpFPredicate::OLT:
      kind = BinaryOperation::Less;
      break;
    case mlir::arith::CmpFPredicate::OLE:
      kind = BinaryOperation::LessEqual;
      break;
    case mlir::arith::CmpFPredicate::OGT:
      kind = BinaryOperation::Greater;
      break;
    case mlir::arith::CmpFPredicate::OGE:
      kind = BinaryOperation::GreaterEqual;
      break;
    default:
      throw std::runtime_error(
          "Qiskit Float expressions require ordered comparisons");
    }
    return binary(kind, op.getLhs(), op.getRhs());
  }
  if (auto op = llvm::dyn_cast<mlir::arith::AndIOp>(operation)) {
    const bool bitVector = !value.getType().isInteger(1);
    return binary(
        bitVector ? BinaryOperation::BitAnd : BinaryOperation::LogicAnd,
        op.getLhs(), op.getRhs(),
        bitVector ? std::optional<unsigned>(result->width) : std::nullopt);
  }
  if (auto op = llvm::dyn_cast<mlir::arith::OrIOp>(operation)) {
    const bool bitVector = !value.getType().isInteger(1);
    return binary(bitVector ? BinaryOperation::BitOr : BinaryOperation::LogicOr,
                  op.getLhs(), op.getRhs(),
                  bitVector ? std::optional<unsigned>(result->width)
                            : std::nullopt);
  }
  if (auto op = llvm::dyn_cast<mlir::arith::XOrIOp>(operation)) {
    const bool bitVector = !value.getType().isInteger(1);
    return binary(BinaryOperation::BitXor, op.getLhs(), op.getRhs(),
                  bitVector ? std::optional<unsigned>(result->width)
                            : std::nullopt);
  }
  if (auto op = llvm::dyn_cast<mlir::arith::ShLIOp>(operation)) {
    return binary(BinaryOperation::ShiftLeft, op.getLhs(), op.getRhs(),
                  result->width);
  }
  if (auto op = llvm::dyn_cast<mlir::arith::ShRUIOp>(operation)) {
    return binary(BinaryOperation::ShiftRight, op.getLhs(), op.getRhs(),
                  result->width);
  }
  if (auto op = llvm::dyn_cast<mlir::arith::ShRSIOp>(operation)) {
    const auto width = result->width;
    const auto operand = [&](mlir::Value input) {
      return uintCast(exportExpressionImpl(input, state, evaluationBlock,
                                           depth + 1U, nodeCount),
                      width, nodeCount);
    };
    const auto sign = llvm::APInt::getSignMask(width);
    auto shifted =
        uintBinary(BinaryOperation::ShiftRight, width,
                   uintBinary(BinaryOperation::BitXor, width,
                              operand(op.getLhs()), uintLiteral(sign)),
                   operand(op.getRhs()));
    auto bias = uintBinary(BinaryOperation::ShiftRight, width,
                           uintLiteral(sign), operand(op.getRhs()));
    auto difference = uintBinary(BinaryOperation::Subtract, width,
                                 std::move(shifted), std::move(bias));
    state.expressionOperations.insert(operation);
    if (width != 1U) {
      return difference;
    }
    result->kind = ExpressionKind::Cast;
    result->left = std::move(difference);
    return result;
  }
  if (auto op = llvm::dyn_cast<mlir::arith::RemUIOp>(operation)) {
    const auto width = result->width;
    const auto operand = [&](mlir::Value input) {
      return uintCast(exportExpressionImpl(input, state, evaluationBlock,
                                           depth + 1U, nodeCount),
                      width, nodeCount);
    };
    auto quotient = uintBinary(BinaryOperation::Divide, width,
                               operand(op.getLhs()), operand(op.getRhs()));
    auto product = uintBinary(BinaryOperation::Multiply, width,
                              std::move(quotient), operand(op.getRhs()));
    state.expressionOperations.insert(operation);
    auto remainder = uintBinary(BinaryOperation::Subtract, width,
                                operand(op.getLhs()), std::move(product));
    if (width != 1U) {
      return remainder;
    }
    result->kind = ExpressionKind::Cast;
    result->left = std::move(remainder);
    return result;
  }
  if (llvm::isa<mlir::arith::AddIOp, mlir::arith::AddFOp>(operation)) {
    return binary(BinaryOperation::Add, operation->getOperand(0),
                  operation->getOperand(1),
                  llvm::isa<mlir::IntegerType>(value.getType())
                      ? std::optional<unsigned>(result->width)
                      : std::nullopt);
  }
  if (llvm::isa<mlir::arith::SubIOp, mlir::arith::SubFOp>(operation)) {
    return binary(BinaryOperation::Subtract, operation->getOperand(0),
                  operation->getOperand(1),
                  llvm::isa<mlir::IntegerType>(value.getType())
                      ? std::optional<unsigned>(result->width)
                      : std::nullopt);
  }
  if (llvm::isa<mlir::arith::MulIOp, mlir::arith::MulFOp>(operation)) {
    return binary(BinaryOperation::Multiply, operation->getOperand(0),
                  operation->getOperand(1),
                  llvm::isa<mlir::IntegerType>(value.getType())
                      ? std::optional<unsigned>(result->width)
                      : std::nullopt);
  }
  if (llvm::isa<mlir::arith::DivUIOp, mlir::arith::DivFOp>(operation)) {
    return binary(BinaryOperation::Divide, operation->getOperand(0),
                  operation->getOperand(1),
                  llvm::isa<mlir::IntegerType>(value.getType())
                      ? std::optional<unsigned>(result->width)
                      : std::nullopt);
  }
  if (auto op = llvm::dyn_cast<mlir::arith::NegFOp>(operation)) {
    result->unaryOperation = UnaryOperation::Negate;
    return unary(ExpressionKind::Unary, op.getOperand());
  }
  throw std::runtime_error(
      "unsupported QC classical operation in Qiskit export: " +
      operation->getName().getStringRef().str());
}

static void validateExpressionDepth(const Expression& expression,
                                    const size_t depth = 0U) {
  if (depth >= MAX_EXPORT_EXPRESSION_DEPTH) {
    throwClassicalExpressionDepthError();
  }
  if (expression.left) {
    validateExpressionDepth(*expression.left, depth + 1U);
  }
  if (expression.right) {
    validateExpressionDepth(*expression.right, depth + 1U);
  }
}

[[nodiscard]] static std::unique_ptr<Expression>
exportExpression(mlir::Value value, ExportState& state,
                 mlir::Block& evaluationBlock) {
  size_t nodeCount = 0U;
  auto result =
      exportExpressionImpl(value, state, evaluationBlock, 0U, nodeCount);
  validateExpressionDepth(*result);
  return result;
}

/// Index writes in block order, including effects of nested operations.
static void indexWrites(mlir::Block& block, ExportState::WriteIndex& index) {
  index.try_emplace(&block);
  for (auto& operation : block) {
    llvm::DenseSet<mlir::Value> modified;
    if (auto store = llvm::dyn_cast<mlir::cbit::StoreOp>(operation)) {
      modified.insert(store.getReg());
    } else if (auto write = llvm::dyn_cast<mlir::cbit::WriteOp>(operation)) {
      modified.insert(write.getReg());
    }
    for (auto& region : operation.getRegions()) {
      for (auto& nested : region) {
        indexWrites(nested, index);
        for (auto& [reg, operations] : index.at(&nested)) {
          modified.insert(reg);
        }
      }
    }
    for (auto reg : modified) {
      index[&block][reg].push_back(&operation);
    }
  }
}

[[nodiscard]] static bool needsScalarSnapshot(mlir::Value value,
                                              const ExportState& state) {
  auto* operation = value.getDefiningOp();
  if (llvm::any_of(value.getUsers(), [&](mlir::Operation* user) {
        return user->getBlock() != operation->getBlock() ||
               llvm::isa<mlir::scf::YieldOp, mlir::scf::ConditionOp>(user);
      })) {
    return true;
  }
  mlir::Value reg;
  if (auto load = llvm::dyn_cast<mlir::cbit::LoadOp>(operation)) {
    reg = load.getReg();
  } else if (auto read = llvm::dyn_cast<mlir::cbit::ReadOp>(operation)) {
    reg = read.getReg();
  }
  if (!reg) {
    return false;
  }
  const auto& writes = state.writes.at(operation->getBlock());
  const auto found = writes.find(reg);
  if (found == writes.end()) {
    return false;
  }
  const auto* const next =
      std::upper_bound(found->second.begin(), found->second.end(), operation,
                       [](mlir::Operation* first, mlir::Operation* second) {
                         return first->isBeforeInBlock(second);
                       });
  if (next == found->second.end()) {
    return false;
  }
  llvm::DenseSet<mlir::Operation*> visited;
  llvm::SmallVector<mlir::Operation*> users(value.getUsers());
  while (!users.empty()) {
    auto* user = users.pop_back_val();
    if (!visited.insert(user).second) {
      continue;
    }
    if (user->getBlock() != operation->getBlock() ||
        (*next)->isBeforeInBlock(user)) {
      return true;
    }
    for (auto result : user->getResults()) {
      llvm::append_range(users, result.getUsers());
    }
  }
  return false;
}

static void validateClassicalSnapshot(mlir::Value expression,
                                      mlir::Operation& consumer,
                                      const ExportState& state) {
  llvm::DenseSet<mlir::Value> visited;
  llvm::SmallVector<std::pair<mlir::Operation*, mlir::Value>> reads;
  llvm::SmallVector<mlir::Value> worklist{expression};
  while (!worklist.empty()) {
    auto value = worklist.pop_back_val();
    if (!visited.insert(value).second || state.locals.contains(value)) {
      continue;
    }
    if (visited.size() > MAX_EXPORT_EXPRESSION_NODES) {
      throwClassicalExpressionSizeError();
    }
    auto* operation = value.getDefiningOp();
    if (operation == nullptr) {
      continue;
    }
    if (auto load = llvm::dyn_cast<mlir::cbit::LoadOp>(operation)) {
      reads.emplace_back(load, load.getReg());
      worklist.push_back(load.getIndex());
      continue;
    }
    if (auto read = llvm::dyn_cast<mlir::cbit::ReadOp>(operation)) {
      reads.emplace_back(read, read.getReg());
      continue;
    }
    if (auto ifOp = llvm::dyn_cast<mlir::scf::IfOp>(operation)) {
      const auto resultIndex =
          llvm::cast<mlir::OpResult>(value).getResultNumber();
      for (auto& region : ifOp->getRegions()) {
        auto yield =
            llvm::cast<mlir::scf::YieldOp>(region.front().getTerminator());
        worklist.push_back(yield.getOperand(resultIndex));
      }
    }
    worklist.append(operation->operand_begin(), operation->operand_end());
  }
  for (auto [read, reg] : reads) {
    mlir::Operation* anchor = read;
    auto* anchorBlock = read->getBlock();
    while (anchorBlock != consumer.getBlock()) {
      auto* parent = anchorBlock->getParentOp();
      auto parentIf = llvm::dyn_cast_if_present<mlir::scf::IfOp>(parent);
      if (!parentIf || parentIf.getNumResults() == 0U) {
        throw std::runtime_error(
            "Qiskit control-flow expressions cannot capture a classical "
            "snapshot across a region");
      }
      anchor = parent;
      anchorBlock = parent->getBlock();
    }
    if (anchor == &consumer) {
      continue;
    }
    if (!anchor->isBeforeInBlock(&consumer)) {
      throw std::runtime_error(
          "Qiskit control-flow expressions cannot capture a classical "
          "snapshot across a region");
    }
    const auto& writes = state.writes.at(anchorBlock);
    if (const auto found = writes.find(reg); found != writes.end()) {
      const auto* const next =
          std::upper_bound(found->second.begin(), found->second.end(), anchor,
                           [](mlir::Operation* first, mlir::Operation* second) {
                             return first->isBeforeInBlock(second);
                           });
      if (next != found->second.end() && (*next)->isBeforeInBlock(&consumer)) {
        throw std::runtime_error("Qiskit control-flow export cannot preserve a "
                                 "stale classical snapshot");
      }
    }
  }
}

[[nodiscard]] static ClassicalTarget
exportStoreTarget(mlir::cbit::StoreOp store, ExportState& state,
                  mlir::Block& evaluationBlock) {
  size_t nodeCount = 0U;
  auto target = exportClassicalBit(store.getReg(), store.getIndex(), state,
                                   evaluationBlock, 0U, nodeCount);
  if (target.kind == ExpressionKind::ClassicalBit) {
    return {.kind = ClassicalTargetKind::ClassicalBit, .bit = target.bit};
  }
  validateClassicalSnapshot(store.getIndex(), *store.getOperation(), state);
  validateExpressionDepth(target);
  return {
      .kind = ClassicalTargetKind::Expression,
      .width = 1U,
      .expression = std::make_unique<Expression>(std::move(target)),
  };
}

[[nodiscard]] static ClassicalTarget
exportCondition(mlir::Value value, ExportState& state,
                mlir::Block& evaluationBlock, mlir::Operation& consumer) {
  if (!value.getType().isInteger(1)) {
    throw std::runtime_error(
        "Qiskit control-flow conditions must have Boolean type");
  }
  validateClassicalSnapshot(value, consumer, state);
  ClassicalTarget target{.kind = ClassicalTargetKind::Expression};
  target.expression = exportExpression(value, state, evaluationBlock);
  return target;
}

[[nodiscard]] static ClassicalTarget
exportSwitchTarget(mlir::Value value, ExportState& state,
                   mlir::Block& evaluationBlock, mlir::Operation& consumer) {
  validateClassicalSnapshot(value, consumer, state);
  if (auto cast = value.getDefiningOp<mlir::arith::IndexCastUIOp>()) {
    state.expressionOperations.insert(cast);
    value = cast.getIn();
  } else if (value.getType().isIndex()) {
    if (const auto constant = constantUnsignedInteger(value)) {
      auto expression = std::make_unique<Expression>();
      expression->kind = ExpressionKind::Value;
      expression->type = ClassicalType::Uint;
      expression->width = 64U;
      expression->uintValue = llvm::APInt(64U, *constant);
      return {
          .kind = ClassicalTargetKind::Expression,
          .width = 64U,
          .expression = std::move(expression),
      };
    }
    throw std::runtime_error(
        "Qiskit switch targets require a constant index or an unsigned "
        "integer-to-index cast");
  }
  ClassicalTarget target{.kind = ClassicalTargetKind::Expression};
  target.expression = exportExpression(value, state, evaluationBlock);
  if (target.expression->type == ClassicalType::Float) {
    throw std::runtime_error("Qiskit switch targets must be Boolean or Uint");
  }
  target.width = target.expression->width;
  if (target.width > 64U) {
    throw std::runtime_error("Qiskit switch targets support at most 64 bits");
  }
  return target;
}

[[nodiscard]] static int64_t checkedAffine(const int64_t multiplier,
                                           const int64_t value,
                                           const int64_t offset,
                                           const std::string_view kind) {
  const llvm::APInt wideMultiplier(128U, static_cast<uint64_t>(multiplier),
                                   true);
  const llvm::APInt wideValue(128U, static_cast<uint64_t>(value), true);
  const llvm::APInt wideOffset(128U, static_cast<uint64_t>(offset), true);
  const auto result = (wideMultiplier * wideValue) + wideOffset;
  if (!result.isSignedIntN(64U)) {
    throw std::runtime_error(std::string(kind) +
                             " cannot be represented safely by Qiskit");
  }
  return result.getSExtValue();
}

[[nodiscard]] static uint64_t
rangeLength(const int64_t lower, const int64_t upper, const int64_t step) {
  if (lower >= upper) {
    return 0U;
  }
  const auto distance =
      static_cast<uint64_t>(upper) - static_cast<uint64_t>(lower);
  return ((distance - 1U) / static_cast<uint64_t>(step)) + 1U;
}

namespace {
struct LoopParameterProjection {
  mlir::Value value;
  int64_t multiplier = 1;
  int64_t offset = 0;
  llvm::SmallPtrSet<mlir::Operation*, 4> operations;
};
} // namespace

[[nodiscard]] static mlir::Operation* uniqueUser(mlir::Value value) {
  return value.hasOneUse() ? *value.getUsers().begin() : nullptr;
}

[[nodiscard]] static std::optional<LoopParameterProjection>
matchLoopParameterProjection(mlir::scf::ForOp loop) {
  auto* castOperation = uniqueUser(loop.getInductionVar());
  auto cast =
      llvm::dyn_cast_if_present<mlir::arith::IndexCastOp>(castOperation);
  if (!cast || !cast.getOut().getType().isInteger(64)) {
    return std::nullopt;
  }
  LoopParameterProjection projection;
  projection.operations.insert(castOperation);
  auto current = cast.getOut();

  if (auto* user = uniqueUser(current)) {
    if (auto multiply = llvm::dyn_cast<mlir::arith::MulIOp>(user)) {
      auto other =
          multiply.getLhs() == current ? multiply.getRhs() : multiply.getLhs();
      const auto constant = mlir::getConstantIntValue(other);
      if (!constant) {
        return std::nullopt;
      }
      projection.multiplier = *constant;
      projection.operations.insert(user);
      current = multiply.getResult();
    }
  }
  if (auto* user = uniqueUser(current)) {
    if (auto add = llvm::dyn_cast<mlir::arith::AddIOp>(user)) {
      auto other = add.getLhs() == current ? add.getRhs() : add.getLhs();
      const auto constant = mlir::getConstantIntValue(other);
      if (!constant) {
        return std::nullopt;
      }
      projection.offset = *constant;
      projection.operations.insert(user);
      current = add.getResult();
    }
  }
  auto* conversionOperation = uniqueUser(current);
  auto conversion =
      llvm::dyn_cast_if_present<mlir::arith::SIToFPOp>(conversionOperation);
  if (!conversion || !conversion.getOut().getType().isF64()) {
    return std::nullopt;
  }
  projection.operations.insert(conversionOperation);
  projection.value = conversion.getOut();
  return projection;
}

[[nodiscard]] static ExportedCircuit
collectBlock(mlir::Block& block, ExportState& state, size_t controlFlowDepth);

static void validateControlFlowDepth(const size_t controlFlowDepth) {
  if (controlFlowDepth >= MAX_EXPORT_CONTROL_FLOW_DEPTH) {
    throw std::runtime_error("QC control flow exceeds the nesting limit of 64");
  }
}

static void materializeBooleanResults(mlir::func::FuncOp function) {
  auto returnOp =
      llvm::dyn_cast<mlir::func::ReturnOp>(function.front().getTerminator());
  if (!returnOp) {
    throw std::runtime_error(
        "QC to Qiskit export requires an entry-function return");
  }
  mlir::OpBuilder builder(function.getContext());
  for (auto& operand : returnOp->getOpOperands()) {
    auto value = operand.get();
    if (!value.getType().isInteger(1)) {
      continue;
    }
    builder.setInsertionPointToStart(&function.front());
    auto reg = mlir::cbit::AllocOp::create(
        builder, value.getLoc(),
        mlir::cbit::RegisterType::get(function.getContext(), 1),
        mlir::cbit::Initialization::Undefined);
    auto zero =
        mlir::arith::ConstantIndexOp::create(builder, value.getLoc(), 0);
    builder.setInsertionPoint(returnOp);
    mlir::cbit::StoreOp::create(builder, value.getLoc(), value, reg, zero);
    operand.set(reg);
  }
  function.setFunctionType(mlir::FunctionType::get(function.getContext(),
                                                   function.getArgumentTypes(),
                                                   returnOp.getOperandTypes()));
}

/// Give each measurement a static destination and share its snapshot across
/// uses.
static void prepareMeasurementStores(mlir::func::FuncOp function) {
  const auto destinations =
      mlir::qc::findMeasurementStores(function, /*allowOtherUses=*/true);
  function.walk([&](mlir::qc::MeasureOp measure) {
    auto destination = destinations.lookup(measure);
    mlir::OpBuilder builder(measure);
    if (destination) {
      // Scan the few operations up to the store instead of querying the block
      // order, which each move invalidates for the whole block.
      auto* const definition = destination.getIndex().getDefiningOp();
      for (auto* between = measure->getNextNode();
           between != nullptr && between != destination.getOperation();
           between = between->getNextNode()) {
        if (between == definition) {
          destination.getIndexMutable().assign(
              mlir::arith::ConstantIndexOp::create(
                  builder, measure.getLoc(),
                  *mlir::getConstantIntValue(destination.getIndex())));
          break;
        }
      }
      destination->moveAfter(measure);
    } else {
      builder.setInsertionPointToStart(&function.front());
      auto reg = mlir::cbit::AllocOp::create(
          builder, measure.getLoc(),
          mlir::cbit::RegisterType::get(function.getContext(), 1),
          mlir::cbit::Initialization::Zero);
      auto index =
          mlir::arith::ConstantIndexOp::create(builder, measure.getLoc(), 0);
      builder.setInsertionPointAfter(measure);
      destination = mlir::cbit::StoreOp::create(
          builder, measure.getLoc(), measure.getResult(), reg, index);
    }
    if (!measure.getResult().hasOneUse()) {
      builder.setInsertionPointAfter(destination);
      auto snapshot = mlir::cbit::LoadOp::create(
          builder, measure.getLoc(), builder.getI1Type(), destination.getReg(),
          destination.getIndex());
      measure.getResult().replaceAllUsesExcept(snapshot, destination);
    }
  });
}

[[nodiscard]] static ClassicalVariable
declareLocal(mlir::Type type, ExportedCircuit& circuit, ExportState& state) {
  Expression expression;
  setExpressionType(expression, type);
  std::string name;
  do {
    name = "_mqt_v" + std::to_string(state.nextVariable++);
  } while (state.parameterNames.contains(name) ||
           llvm::any_of(state.classicalRegisters,
                        [&](const auto& reg) { return reg.name == name; }) ||
           llvm::any_of(state.quantumRegisters,
                        [&](const auto& reg) { return reg.name == name; }));
  ClassicalVariable variable{
      .identity = name,
      .name = name,
      .type = expression.type,
      .width = expression.width,
  };
  circuit.variables.push_back(variable);
  return variable;
}

static void storeLocal(const ClassicalVariable& destination,
                       std::unique_ptr<Expression> value,
                       ExportedCircuit& circuit) {
  circuit.instructions.push_back({
      .kind = ExportedInstruction::Kind::Store,
      .target =
          {
              .kind = ClassicalTargetKind::Expression,
              .width = destination.width,
              .expression = variableExpression(destination),
          },
      .value = std::move(value),
  });
}

static void declareLocals(mlir::ValueRange values, ExportedCircuit& circuit,
                          ExportState& state) {
  for (auto value : values) {
    state.locals[value] = declareLocal(value.getType(), circuit, state);
  }
}

static void assignEdge(mlir::ValueRange destinations, mlir::ValueRange sources,
                       ExportedCircuit& circuit, ExportState& state,
                       mlir::Operation& terminator) {
  std::vector<ClassicalVariable> temporaries;
  for (auto source : sources) {
    validateClassicalSnapshot(source, terminator, state);
    auto expression = exportExpression(source, state, *terminator.getBlock());
    auto temporary = declareLocal(source.getType(), circuit, state);
    storeLocal(temporary, std::move(expression), circuit);
    temporaries.push_back(std::move(temporary));
  }
  for (auto [destination, temporary] :
       llvm::zip_equal(destinations, temporaries)) {
    storeLocal(state.locals.at(destination), variableExpression(temporary),
               circuit);
  }
}

static void materialize(mlir::Value value, mlir::Operation& consumer,
                        ExportedCircuit& circuit, ExportState& state) {
  validateClassicalSnapshot(value, consumer, state);
  auto expression = exportExpression(value, state, *consumer.getBlock());
  auto variable = declareLocal(value.getType(), circuit, state);
  storeLocal(variable, std::move(expression), circuit);
  state.locals[value] = std::move(variable);
}

[[nodiscard]] static ExportedCircuit
collectResultBlock(mlir::Block& block, mlir::ValueRange results,
                   ExportState& state, size_t depth) {
  auto body = collectBlock(block, state, depth);
  assignEdge(results, block.getTerminator()->getOperands(), body, state,
             *block.getTerminator());
  return body;
}

[[nodiscard]] static bool isConditionOperation(mlir::Operation& operation) {
  auto conditional = llvm::dyn_cast<mlir::scf::IfOp>(operation);
  if (!conditional) {
    return llvm::isa<mlir::cbit::LoadOp, mlir::cbit::ReadOp>(operation) ||
           operation.getDialect() ==
               operation.getContext()
                   ->getLoadedDialect<mlir::arith::ArithDialect>();
  }
  if (conditional.getNumResults() != 1 ||
      !conditional.getResult(0).getType().isInteger(1) ||
      conditional.getElseRegion().empty()) {
    return false;
  }
  auto& thenBlock = conditional.getThenRegion().front();
  auto& elseBlock = conditional.getElseRegion().front();
  if (!mlir::matchPattern(thenBlock.getTerminator()->getOperand(0),
                          mlir::m_One()) &&
      !mlir::matchPattern(elseBlock.getTerminator()->getOperand(0),
                          mlir::m_Zero())) {
    return false;
  }
  return llvm::all_of(conditional->getRegions(), [](mlir::Region& region) {
    return llvm::all_of(region.front().without_terminator(),
                        isConditionOperation);
  });
}

[[nodiscard]] static bool isOrdinaryWhile(mlir::scf::WhileOp loop) {
  return loop.getInits().empty() && loop.getNumResults() == 0 &&
         llvm::all_of(loop.getBefore().front().without_terminator(),
                      isConditionOperation);
}

[[noreturn]] static void throwControlFlowCapabilityError(ControlFlowKind kind) {
  throw std::runtime_error("Qiskit output requires target capability '" +
                           controlFlowCapability(kind).str() +
                           "' and must meet its limits");
}

[[nodiscard]] static bool isUnitaryBranch(const ExportedCircuit& circuit) {
  return llvm::all_of(circuit.instructions, [](const auto& instruction) {
    switch (instruction.kind) {
    case ExportedInstruction::Kind::Measure:
    case ExportedInstruction::Kind::Reset:
    case ExportedInstruction::Kind::Store:
      return false;
    default:
      return !instruction.controlFlow ||
             llvm::all_of(instruction.controlFlow->blocks, isUnitaryBranch);
    }
  });
}

static void validateBranch(const PayloadControlSupport* support,
                           mlir::Value condition, size_t depth,
                           const ExportedControlFlow& branch) {
  if (support != nullptr && !support->coversBranch(condition, depth, [&] {
        return llvm::all_of(branch.blocks, isUnitaryBranch);
      })) {
    throwControlFlowCapabilityError(ControlFlowKind::IfElse);
  }
}

[[nodiscard]] static std::unique_ptr<ExportedControlFlow>
collectIf(mlir::scf::IfOp ifOp, ExportedCircuit& containing, ExportState& state,
          const size_t controlFlowDepth) {
  declareLocals(ifOp.getResults(), containing, state);
  validateControlFlowDepth(controlFlowDepth);
  auto result = std::make_unique<ExportedControlFlow>();
  result->kind = ControlFlowKind::IfElse;
  result->target = exportCondition(ifOp.getCondition(), state,
                                   *ifOp->getBlock(), *ifOp.getOperation());
  result->blocks.push_back(collectResultBlock(ifOp.getThenRegion().front(),
                                              ifOp.getResults(), state,
                                              controlFlowDepth + 1U));
  if (!ifOp.getElseRegion().empty()) {
    result->blocks.push_back(collectResultBlock(ifOp.getElseRegion().front(),
                                                ifOp.getResults(), state,
                                                controlFlowDepth + 1U));
  }
  validateBranch(state.controlSupport, ifOp.getCondition(),
                 controlFlowDepth + 1U, *result);
  return result;
}

[[nodiscard]] static std::unique_ptr<ExportedControlFlow>
collectFor(mlir::scf::ForOp loop, ExportedCircuit& containing,
           ExportState& state, const size_t controlFlowDepth) {
  declareLocals(loop.getResults(), containing, state);
  assignEdge(loop.getResults(), loop.getInitArgs(), containing, state,
             *loop.getOperation());
  for (auto [argument, result] :
       llvm::zip_equal(loop.getRegionIterArgs(), loop.getResults())) {
    state.locals[argument] = state.locals.at(result);
  }
  validateControlFlowDepth(controlFlowDepth);
  const auto lower = mlir::getConstantIntValue(loop.getLowerBound());
  const auto upper = mlir::getConstantIntValue(loop.getUpperBound());
  const auto step = mlir::getConstantIntValue(loop.getStep());
  if (!lower || !upper || !step || *step <= 0) {
    throw std::runtime_error(
        "Qiskit for-loop export requires constant bounds and a positive step");
  }

  const auto count = rangeLength(*lower, *upper, *step);
  if (state.controlSupport != nullptr &&
      !state.controlSupport->coversIteration(
          PayloadControlFeature::CountedIteration, controlFlowDepth + 1U,
          llvm::APInt(64U, count))) {
    throwControlFlowCapabilityError(ControlFlowKind::For);
  }
  auto result = std::make_unique<ExportedControlFlow>();
  result->kind = ControlFlowKind::For;
  result->loop = {
      .isRange = true,
      .start = *lower,
      .stop = *upper,
      .step = *step,
  };
  std::optional<ParameterGroup> sourceGroup;
  if (const auto attribute = loop->getAttr(
          mlir::mqt::MQTDialect::ParameterGroupAttrHelper::getNameStr())) {
    sourceGroup = parameterGroup(attribute);
    state.parameterGroups.add(*sourceGroup);
  }
  std::optional<LoopParameterProjection> projection;
  std::optional<Parameter> loopParameter;
  std::string loopParameterName;
  if (!loop.getInductionVar().use_empty()) {
    projection = matchLoopParameterProjection(loop);
    if (!projection) {
      throw std::runtime_error(
          "Qiskit for-loop export supports only a loop induction value used "
          "as an f64 gate parameter");
    }
    state.expressionOperations.insert(projection->operations.begin(),
                                      projection->operations.end());
    if (!projection->value.use_empty()) {
      size_t identity = 0U;
      do {
        identity = state.nextLoopParameter++;
        loopParameterName = "_mqt_loop_" + std::to_string(identity);
      } while (state.parameterNames.contains(loopParameterName));
      state.parameterNames.insert(loopParameterName);
      loopParameter = Parameter::symbol(loopParameterName, sourceGroup);
      state.parameters[projection->value] = *loopParameter;
    }
  }
  auto body = collectResultBlock(*loop.getBody(), loop.getResults(), state,
                                 controlFlowDepth + 1U);
  if (projection && loopParameter &&
      circuitUsesParameterName(body, loopParameterName)) {
    result->loop.parameter = *loopParameter;
    if (count != 0U) {
      result->loop.start =
          checkedAffine(projection->multiplier, *lower, projection->offset,
                        "scf.for induction start");
      result->loop.step = checkedAffine(projection->multiplier, *step, 0,
                                        "scf.for induction step");
      if (result->loop.step == 0) {
        throw std::runtime_error(
            "Qiskit for-loop export cannot represent a constant induction "
            "projection");
      }
      if (count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(
            "scf.for iteration count is too large for Qiskit");
      }
      result->loop.stop =
          checkedAffine(result->loop.step, static_cast<int64_t>(count),
                        result->loop.start, "scf.for induction stop");
    }
  }
  result->blocks.push_back(std::move(body));
  return result;
}

[[nodiscard]] static std::unique_ptr<ExportedControlFlow>
collectWhile(mlir::scf::WhileOp loop, ExportedCircuit& containing,
             ExportState& state, const size_t controlFlowDepth) {
  validateControlFlowDepth(controlFlowDepth);
  if (state.controlSupport != nullptr &&
      !state.controlSupport->coversIteration(
          PayloadControlFeature::ConditionalLoop, controlFlowDepth + 1U,
          std::nullopt)) {
    throwControlFlowCapabilityError(ControlFlowKind::While);
  }
  auto& before = loop.getBefore().front();
  auto& after = loop.getAfter().front();
  auto condition = llvm::cast<mlir::scf::ConditionOp>(before.getTerminator());
  auto yield = llvm::cast<mlir::scf::YieldOp>(after.getTerminator());
  auto result = std::make_unique<ExportedControlFlow>();
  result->kind = ControlFlowKind::While;
  if (isOrdinaryWhile(loop)) {
    result->target = exportCondition(condition.getCondition(), state, before,
                                     *condition.getOperation());
    for (auto& operation : before.without_terminator()) {
      if (!llvm::isa<mlir::arith::ConstantOp>(operation) &&
          !state.expressionOperations.contains(&operation)) {
        throw std::runtime_error(
            "Qiskit while condition contains an unsupported operation: " +
            operation.getName().getStringRef().str());
      }
    }
    result->blocks.push_back(collectBlock(after, state, controlFlowDepth + 1));
    return result;
  }
  declareLocals(before.getArguments(), containing, state);
  declareLocals(loop.getResults(), containing, state);
  assignEdge(before.getArguments(), loop.getInits(), containing, state,
             *loop.getOperation());
  for (auto [argument, output] :
       llvm::zip_equal(after.getArguments(), loop.getResults())) {
    state.locals[argument] = state.locals.at(output);
  }
  auto body = collectBlock(before, state, controlFlowDepth + 1);
  auto exit = std::make_unique<ExportedControlFlow>();
  exit->kind = ControlFlowKind::IfElse;
  auto predicate = exportCondition(condition.getCondition(), state, before,
                                   *condition.getOperation());
  auto savedCondition =
      declareLocal(condition.getCondition().getType(), body, state);
  storeLocal(savedCondition, std::move(predicate.expression), body);
  assignEdge(loop.getResults(), condition.getArgs(), body, state,
             *condition.getOperation());
  auto negated = std::make_unique<Expression>();
  negated->kind = ExpressionKind::Unary;
  negated->unaryOperation = UnaryOperation::LogicNot;
  negated->left = variableExpression(savedCondition);
  exit->target = {
      .kind = ClassicalTargetKind::Expression,
      .expression = std::move(negated),
  };
  ExportedCircuit breakBody;
  auto breakOp = std::make_unique<ExportedControlFlow>();
  breakOp->kind = ControlFlowKind::Break;
  breakBody.instructions.push_back({
      .kind = ExportedInstruction::Kind::ControlFlow,
      .controlFlow = std::move(breakOp),
  });
  exit->blocks.push_back(std::move(breakBody));
  validateControlFlowDepth(controlFlowDepth + 1U);
  auto tail = collectBlock(after, state, controlFlowDepth + 2U);
  assignEdge(before.getArguments(), yield.getResults(), tail, state,
             *yield.getOperation());
  exit->blocks.push_back(std::move(tail));
  validateBranch(state.controlSupport, {}, controlFlowDepth + 2U, *exit);
  body.instructions.push_back({
      .kind = ExportedInstruction::Kind::ControlFlow,
      .controlFlow = std::move(exit),
  });
  auto truth = std::make_unique<Expression>();
  truth->boolValue = true;
  result->target = {
      .kind = ClassicalTargetKind::Expression,
      .expression = std::move(truth),
  };
  result->blocks.push_back(std::move(body));
  return result;
}

[[nodiscard]] static std::unique_ptr<ExportedControlFlow>
collectSwitch(mlir::scf::IndexSwitchOp switchOp, ExportedCircuit& containing,
              ExportState& state, const size_t controlFlowDepth) {
  declareLocals(switchOp.getResults(), containing, state);
  validateControlFlowDepth(controlFlowDepth);
  if (state.controlSupport != nullptr &&
      !state.controlSupport->coversMultiwayBranching(controlFlowDepth + 1U,
                                                     switchOp.getNumCases())) {
    throwControlFlowCapabilityError(ControlFlowKind::Switch);
  }
  auto result = std::make_unique<ExportedControlFlow>();
  result->kind = ControlFlowKind::Switch;
  result->target =
      exportSwitchTarget(switchOp.getArg(), state, *switchOp->getBlock(),
                         *switchOp.getOperation());
  const uint32_t targetWidth = result->target.width;
  for (const auto [index, label] : llvm::enumerate(switchOp.getCases())) {
    if (label < 0) {
      throw std::runtime_error(
          "Qiskit switch export does not support negative case labels");
    }
    if (targetWidth < 64U &&
        static_cast<uint64_t>(label) >= (uint64_t{1} << targetWidth)) {
      throw std::runtime_error("Qiskit switch case label " +
                               std::to_string(label) + " does not fit the " +
                               std::to_string(targetWidth) + "-bit target");
    }
    result->switchCases.push_back({.labels = {static_cast<uint64_t>(label)}});
    result->blocks.push_back(collectResultBlock(
        switchOp.getCaseRegions()[index].front(), switchOp.getResults(), state,
        controlFlowDepth + 1U));
  }
  result->switchCases.push_back({.isDefault = true});
  result->blocks.push_back(
      collectResultBlock(switchOp.getDefaultRegion().front(),
                         switchOp.getResults(), state, controlFlowDepth + 1U));
  return result;
}

[[nodiscard]] ExportedCircuit collectBlock(mlir::Block& block,
                                           ExportState& state,
                                           const size_t controlFlowDepth) {
  const bool topLevel = controlFlowDepth == 0U;
  ExportedCircuit circuit;
  llvm::SmallVector<mlir::Operation*> deferredExpressions;
  for (auto& operation : block) {
    try {
      size_t expressionDepth = 0U;
      if (operation.getNumResults() == 1U) {
        for (auto operand : operation.getOperands()) {
          expressionDepth =
              std::max(expressionDepth, state.expressionDepths.lookup(operand));
        }
        state.expressionDepths[operation.getResult(0)] = ++expressionDepth;
      }
      if (operation.getNumResults() == 1U &&
          (needsScalarSnapshot(operation.getResult(0), state) ||
           expressionDepth >= MAX_EXPORT_EXPRESSION_DEPTH / 2U) &&
          !operation.getResult(0).getType().isIndex() &&
          !operation.getResult(0).use_empty() &&
          (llvm::isa<mlir::cbit::LoadOp, mlir::cbit::ReadOp>(operation) ||
           operation.getDialect() ==
               operation.getContext()
                   ->getLoadedDialect<mlir::arith::ArithDialect>()) &&
          !llvm::isa<mlir::arith::ConstantOp>(operation) &&
          !state.expressionOperations.contains(&operation) &&
          !state.parameters.contains(operation.getResult(0)) &&
          !(isParameterExpressionOperation(operation) &&
            llvm::all_of(
                operation.getResult(0).getUsers(), [](mlir::Operation* user) {
                  return isParameterExpressionOperation(*user) ||
                         llvm::isa<mlir::qc::UnitaryOpInterface,
                                   mlir::qc::GPhaseOp, mlir::func::CallOp>(
                             user);
                }))) {
        materialize(operation.getResult(0), operation, circuit, state);
        state.expressionDepths[operation.getResult(0)] = 0U;
        continue;
      }
      if (llvm::isa<mlir::arith::ConstantOp>(operation) ||
          isParameterExpressionOperation(operation)) {
        continue;
      }
      if (auto alloc = llvm::dyn_cast<mlir::cbit::AllocOp>(operation)) {
        if (!topLevel && !alloc.getResult().use_empty() &&
            alloc.getInitialization() == mlir::cbit::Initialization::Zero) {
          const auto& info = state.classicalRegisterInfo.at(alloc.getResult());
          // Circuit storage is global; restore each block entry's fresh value.
          for (uint32_t index = 0; index < info.size; ++index) {
            circuit.instructions.push_back({
                .kind = ExportedInstruction::Kind::Store,
                .target =
                    {
                        .kind = ClassicalTargetKind::ClassicalBit,
                        .bit = info.base + index,
                    },
                .value = std::make_unique<Expression>(),
            });
          }
        }
        continue;
      }
      if (llvm::isa<mlir::memref::AllocOp, mlir::qc::AllocOp,
                    mlir::qc::DeallocOp, mlir::qc::StaticOp,
                    mlir::func::ReturnOp>(operation)) {
        if (!topLevel) {
          throw std::runtime_error(
              "Qiskit control-flow blocks cannot allocate or release circuit "
              "resources; allocate them before the loop or conditional");
        }
        continue;
      }
      if (auto storage = llvm::dyn_cast<mlir::memref::AllocaOp>(operation);
          storage && topLevel &&
          state.qubitReferences.contains(storage.getResult())) {
        continue;
      }
      if (auto store = llvm::dyn_cast<mlir::memref::StoreOp>(operation);
          store && topLevel &&
          state.qubitReferences.contains(store.getMemRef())) {
        continue;
      }
      if (auto load = llvm::dyn_cast<mlir::memref::LoadOp>(operation)) {
        if (state.qubits.contains(load.getResult())) {
          continue;
        }
        deferredExpressions.push_back(&operation);
        continue;
      }
      if (llvm::isa<mlir::cbit::LoadOp, mlir::cbit::ReadOp>(operation)) {
        deferredExpressions.push_back(&operation);
        continue;
      }
      if (auto dealloc = llvm::dyn_cast<mlir::memref::DeallocOp>(operation)) {
        if (topLevel && state.quantumBases.contains(dealloc.getMemref())) {
          continue;
        }
        throw std::runtime_error("QC to Qiskit export encountered an "
                                 "unsupported memory deallocation");
      }
      if (auto store = llvm::dyn_cast<mlir::cbit::StoreOp>(operation)) {
        if (store.getValue().getDefiningOp<mlir::qc::MeasureOp>()) {
          continue;
        }
        validateClassicalSnapshot(store.getValue(), operation, state);
        auto target = exportStoreTarget(store, state, block);
        auto value = exportExpression(store.getValue(), state, block);
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::Store,
            .target = std::move(target),
            .value = std::move(value),
        });
        continue;
      }
      if (auto write = llvm::dyn_cast<mlir::cbit::WriteOp>(operation)) {
        validateClassicalSnapshot(write.getValue(), operation, state);
        const auto info = state.classicalRegisterInfo.find(write.getReg());
        if (info == state.classicalRegisterInfo.end()) {
          throw std::runtime_error(
              "Qiskit Store uses an unsupported classical register");
        }
        auto value = exportExpression(write.getValue(), state, block);
        if (info->second.size == 1U) {
          value = castBoolToUintOne(std::move(value));
        }
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::Store,
            .target =
                {
                    .kind = ClassicalTargetKind::ClassicalRegister,
                    .reg = classicalRegister(write.getReg(), state),
                    .width = info->second.size,
                },
            .value = std::move(value),
        });
        continue;
      }
      if (auto phase = llvm::dyn_cast<mlir::qc::GPhaseOp>(operation)) {
        addGlobalPhase(circuit,
                       exportParameter(phase.getTheta(), state.parameters));
        continue;
      }
      if (auto measure = llvm::dyn_cast<mlir::qc::MeasureOp>(operation)) {
        auto destination = llvm::cast<mlir::cbit::StoreOp>(
            *measure.getResult().getUsers().begin());
        const auto info =
            state.classicalRegisterInfo.find(destination.getReg());
        const auto index = mlir::getConstantIntValue(destination.getIndex());
        if (info == state.classicalRegisterInfo.end()) {
          throw std::runtime_error(
              "QC measurement uses an unsupported classical destination");
        }
        if (!index) {
          throw std::runtime_error(
              "QC measurement uses a dynamic classical destination");
        }
        const auto checked = checkedIndex(*index, "classical-bit");
        if (checked >= info->second.size) {
          throw std::runtime_error(
              "QC measurement uses an out-of-bounds classical destination");
        }
        const auto destinationBit =
            checkedAdd(info->second.base, checked, "classical-bit");
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::Measure,
            .qubits = mapQubits(measure.getQubit(), state.qubits),
            .clbit = destinationBit,
        });
        continue;
      }
      if (auto delay = llvm::dyn_cast<mlir::qc::DelayOp>(operation)) {
        DelayDuration duration{.unit = delay.getUnit()};
        if (const auto ticks =
                llvm::dyn_cast<mlir::IntegerAttr>(delay.getDuration())) {
          duration.value = ticks.getValue().getZExtValue();
        } else {
          duration.value = llvm::cast<mlir::FloatAttr>(delay.getDuration())
                               .getValueAsDouble();
        }
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::Delay,
            .qubits = mapQubits(delay.getQubit(), state.qubits),
            .delay = std::make_unique<DelayDuration>(duration),
        });
        continue;
      }
      if (auto reset = llvm::dyn_cast<mlir::qc::ResetOp>(operation)) {
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::Reset,
            .qubits = mapQubits(reset.getQubit(), state.qubits),
        });
        continue;
      }
      if (auto barrier = llvm::dyn_cast<mlir::qc::BarrierOp>(operation)) {
        const auto label = barrier.getLabelAttr();
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::Barrier,
            .qubits = mapQubits(barrier.getQubits(), state.qubits),
            .barrierLabel =
                label ? std::optional(label.getValue().str()) : std::nullopt,
        });
        continue;
      }
      if (llvm::isa<mlir::qc::UnitaryOp>(operation)) {
        circuit.instructions.push_back(collectUnitaryInstruction(
            operation, state.qubits, state.parameters));
        continue;
      }
      if (auto ifOp = llvm::dyn_cast<mlir::scf::IfOp>(operation)) {
        if (isConditionOperation(*ifOp.getOperation()) &&
            !needsScalarSnapshot(ifOp.getResult(0), state)) {
          deferredExpressions.push_back(&operation);
          continue;
        }
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::ControlFlow,
            .controlFlow = collectIf(ifOp, circuit, state, controlFlowDepth),
        });
        continue;
      }
      if (auto loop = llvm::dyn_cast<mlir::scf::ForOp>(operation)) {
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::ControlFlow,
            .controlFlow = collectFor(loop, circuit, state, controlFlowDepth),
        });
        continue;
      }
      if (auto loop = llvm::dyn_cast<mlir::scf::WhileOp>(operation)) {
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::ControlFlow,
            .controlFlow = collectWhile(loop, circuit, state, controlFlowDepth),
        });
        continue;
      }
      if (auto switchOp = llvm::dyn_cast<mlir::scf::IndexSwitchOp>(operation)) {
        circuit.instructions.push_back({
            .kind = ExportedInstruction::Kind::ControlFlow,
            .controlFlow =
                collectSwitch(switchOp, circuit, state, controlFlowDepth),
        });
        continue;
      }
      if (llvm::isa<mlir::qc::UnitaryOpInterface, mlir::func::CallOp>(
              operation)) {
        circuit.instructions.push_back(collectUnitaryInstruction(
            operation, state.qubits, state.parameters));
        continue;
      }
      if (llvm::isa<mlir::scf::YieldOp, mlir::scf::ConditionOp>(operation)) {
        continue;
      }
      if (operation.getDialect() ==
          operation.getContext()
              ->getLoadedDialect<mlir::arith::ArithDialect>()) {
        deferredExpressions.push_back(&operation);
        continue;
      }
      if (operation.getNumResults() == 1U &&
          operation.getResult(0).getType().isF64()) {
        throw std::runtime_error(
            "Qiskit circuit export does not support scalar "
            "parameter operation '" +
            operation.getName().getStringRef().str() + "'");
      }
      throw std::runtime_error("unsupported QC operation in Qiskit export: " +
                               operation.getName().getStringRef().str());
    } catch (const std::runtime_error& error) {
      if (std::string_view(error.what()).starts_with("Qiskit export of ")) {
        throw;
      }
      std::string message;
      llvm::raw_string_ostream stream(message);
      stream << "Qiskit export of '" << operation.getName() << "'";
      if (!llvm::isa<mlir::UnknownLoc>(operation.getLoc())) {
        stream << " at " << operation.getLoc();
      }
      stream << ": " << error.what();
      throw std::runtime_error(message);
    }
  }
  for (auto* operation : deferredExpressions) {
    if (!state.expressionOperations.contains(operation)) {
      throw std::runtime_error(
          "QC to Qiskit export found classical execution outside a supported "
          "control-flow expression");
    }
  }
  return circuit;
}

static void
validateCircuit(const ExportedCircuit& circuit,
                const VersionedTranslation& translation, bool allowsAssignment,
                llvm::StringSet<>& calledGates,
                const mlir::CompilerTarget* executableTarget = nullptr) {
  using Kind = ExportedInstruction::Kind;
  for (const auto& instruction : circuit.instructions) {
    if (instruction.kind == ExportedInstruction::Kind::Gate &&
        !translation.supportsGate(instruction.gate)) {
      const auto& descriptor =
          mlir::qc::getStandardGateDescriptor(instruction.gate.gate);
      throw std::runtime_error(
          "Qiskit output cannot construct standard gate '" +
          descriptor.operationSymbol.str() + "' with " +
          std::to_string(instruction.gate.controls) + " controls");
    }
    if (instruction.kind == ExportedInstruction::Kind::CustomGate) {
      llvm::DenseSet<uint32_t> qubits;
      if (instruction.customGate.empty()) {
        throw std::runtime_error("Qiskit custom Gate has an empty name");
      }
      calledGates.insert(instruction.customGate);
      for (const auto qubit : instruction.qubits) {
        if (!qubits.insert(qubit).second) {
          throw std::runtime_error("Qiskit custom Gate '" +
                                   instruction.customGate +
                                   "' uses the same qubit more than once");
        }
      }
    }
    if (!allowsAssignment &&
        instruction.kind == ExportedInstruction::Kind::Store) {
      throw std::runtime_error(
          "Qiskit output requires target capability 'classical-assignment'");
    }
    if (executableTarget != nullptr && (instruction.kind == Kind::Measure ||
                                        instruction.kind == Kind::Reset)) {
      const llvm::StringRef name =
          instruction.kind == Kind::Measure ? "measure" : "reset";
      const mlir::CompilerTarget::SiteId site = instruction.qubits.front();
      if (!executableTarget->supportsOperation(name, 1, 0,
                                               llvm::ArrayRef(site))) {
        throw std::runtime_error(
            ("target operation cannot be emitted as native Qiskit " + name +
             " on qubit " + llvm::Twine(site))
                .str());
      }
    }
    if (instruction.controlFlow) {
      for (const auto& block : instruction.controlFlow->blocks) {
        validateCircuit(block, translation, allowsAssignment, calledGates,
                        executableTarget);
      }
    }
  }
}

static void emitCircuit(ExportedCircuit& circuit, CircuitWriter& writer) {
  writer.setGlobalPhase(circuit.globalPhase);
  for (const auto& variable : circuit.variables) {
    writer.declareVariable(variable);
  }
  for (auto& instruction : circuit.instructions) {
    switch (instruction.kind) {
    case ExportedInstruction::Kind::Gate:
      writer.addGate(instruction.gate, instruction.qubits,
                     instruction.parameters);
      break;
    case ExportedInstruction::Kind::CustomGate:
      writer.addCustomGate(instruction.customGate, instruction.qubits,
                           instruction.parameters, instruction.modifiers);
      break;
    case ExportedInstruction::Kind::Measure:
      writer.addMeasure(instruction.qubits.at(0), instruction.clbit);
      break;
    case ExportedInstruction::Kind::Delay:
      writer.addDelay(instruction.qubits.front(), *instruction.delay);
      break;
    case ExportedInstruction::Kind::Reset:
      writer.addReset(instruction.qubits.at(0));
      break;
    case ExportedInstruction::Kind::Barrier:
      writer.addBarrier(instruction.qubits, instruction.barrierLabel);
      break;
    case ExportedInstruction::Kind::Unitary:
      writer.addUnitary(instruction.matrix, instruction.qubits,
                        instruction.unitaryControls);
      break;
    case ExportedInstruction::Kind::Store:
      writer.addStore(std::move(instruction.target),
                      std::move(instruction.value));
      break;
    case ExportedInstruction::Kind::ControlFlow: {
      auto& control = *instruction.controlFlow;
      std::vector<std::unique_ptr<CircuitWriter>> blocks;
      blocks.reserve(control.blocks.size());
      for (auto& block : control.blocks) {
        auto blockWriter = writer.createBlock();
        emitCircuit(block, *blockWriter);
        blocks.push_back(std::move(blockWriter));
      }
      writer.addControlFlow(control.kind, std::move(control.target),
                            std::move(control.loop),
                            std::move(control.switchCases), std::move(blocks));
      break;
    }
    }
  }
}

[[nodiscard]] static size_t gateParameterCount(mlir::func::FuncOp function) {
  size_t numParameters = 0U;
  while (numParameters < function.getNumArguments() &&
         function.getArgumentTypes()[numParameters].isF64()) {
    ++numParameters;
  }
  return numParameters;
}

static void validateGateFunction(mlir::func::FuncOp function) {
  if (!mlir::mqt::isUnitaryFunction(function)) {
    throw std::runtime_error(
        "Qiskit custom Gates require private, defined, single-block unitary "
        "functions with no results");
  }
  if (function
          .walk(
              [](mlir::qc::BarrierOp) { return mlir::WalkResult::interrupt(); })
          .wasInterrupted()) {
    throw std::runtime_error(
        "Qiskit custom Gate definitions cannot contain barriers");
  }
}

[[nodiscard]] static std::vector<mlir::func::FuncOp>
collectGateFunctions(mlir::ModuleOp moduleOp, mlir::func::FuncOp entryPoint) {
  const mlir::CallGraph graph(moduleOp);
  llvm::DenseMap<mlir::CallGraphNode*, size_t> gateCallDepths;
  std::vector<mlir::func::FuncOp> ordered;
  for (auto component =
           llvm::scc_iterator<mlir::CallGraphNode*,
                              llvm::GraphTraits<const mlir::CallGraphNode*>>::
               begin(graph.lookupNode(&entryPoint.getBody()));
       !component.isAtEnd(); ++component) {
    auto* node = component->front();
    if (node->isExternal()) {
      continue;
    }
    if (component.hasCycle()) {
      throw std::runtime_error(
          "Qiskit custom Gates require defined, non-recursive functions");
    }
    auto function = mlir::dyn_cast<mlir::func::FuncOp>(
        node->getCallableRegion()->getParentOp());
    if (!function) {
      throw std::runtime_error(
          "Qiskit custom Gates require func.func definitions");
    }
    const auto ownDepth = function == entryPoint ? 0U : 1U;
    size_t depth = ownDepth;
    for (const auto& edge : *node) {
      depth =
          std::max(depth, gateCallDepths.lookup(edge.getTarget()) + ownDepth);
    }
    if (depth > MAX_EXPORT_GATE_CALL_DEPTH) {
      throw std::runtime_error(
          "Qiskit custom Gate calls exceed the nesting limit of 64");
    }
    gateCallDepths[node] = depth;
    if (function != entryPoint) {
      validateGateFunction(function);
      ordered.push_back(function);
    }
  }
  return ordered;
}

[[nodiscard]] static ExportedGateDefinition
collectGateDefinition(mlir::func::FuncOp function,
                      const PayloadControlSupport* controlSupport) {
  const auto numParameters = gateParameterCount(function);
  ExportState state(controlSupport);
  for (auto argument : function.getArguments().take_front(numParameters)) {
    auto parameter =
        Parameter::symbol("p" + std::to_string(argument.getArgNumber()));
    state.parameters[argument] = parameter;
    state.inputParameters.push_back(std::move(parameter));
  }
  const auto numQubits = function.getNumArguments() - numParameters;
  state.numQubits = checkedIndex(static_cast<uint64_t>(numQubits), "qubit");
  for (auto [index, argument] :
       llvm::enumerate(function.getArguments().drop_front(numParameters))) {
    state.qubits[argument] =
        checkedIndex(static_cast<uint64_t>(index), "qubit");
  }
  auto circuit = collectBlock(function.getBody().front(), state, 0U);
  validateExportParameters(circuit, state.inputParameters);
  std::vector<std::string> formalParameters;
  formalParameters.reserve(state.inputParameters.size());
  for (const auto& parameter : state.inputParameters) {
    formalParameters.push_back(parameter.getSymbol()->name);
  }
  auto sourceName = function->getAttrOfType<mlir::StringAttr>(
      mlir::mqt::MQTDialect::SourceNameAttrHelper::getNameStr());
  return {
      .symbol = function.getName().str(),
      .name = sourceName ? sourceName.str() : function.getName().str(),
      .formalParameters = std::move(formalParameters),
      .numQubits = state.numQubits,
      .circuit = std::move(circuit),
  };
}

[[nodiscard]] static nb::object
exportCircuitImpl(mlir::QCProgram program, const mlir::CompilerTarget* target,
                  const mlir::PayloadSpecification* const payload,
                  const TargetUse use) {
  auto moduleOp = program.module();
  auto function = mlir::mqt::getEntryPoint(moduleOp);
  std::optional<mlir::mqt::QubitLayout> layout;
  if (const auto attr = moduleOp->getAttr(mlir::mqt::kLayoutAttr)) {
    auto parsed = mlir::mqt::QubitLayout::fromAttr(
        attr, [&] { return moduleOp.emitError(); });
    if (failed(parsed)) {
      throw std::runtime_error("invalid qubit layout metadata");
    }
    layout = std::move(*parsed);
  }
  mlir::RewritePatternSet patterns(moduleOp.getContext());
  mlir::mqt::populateIntegerExpansionPatterns(patterns);
  mlir::scf::IfOp::getCanonicalizationPatterns(patterns, moduleOp.getContext());
  mlir::scf::WhileOp::getCanonicalizationPatterns(patterns,
                                                  moduleOp.getContext());
  // Fold scalar control flow without applying resource or snapshot rewrites.
  // Gates and constants have neither folders nor matching patterns, so only
  // the remaining operations need a visit.
  llvm::SmallVector<mlir::Operation*> scalarOperations;
  moduleOp.walk([&](mlir::Operation* operation) {
    if (operation != moduleOp &&
        !llvm::isa<mlir::qc::UnitaryOpInterface, mlir::arith::ConstantOp>(
            operation)) {
      scalarOperations.push_back(operation);
    }
  });
  if (mlir::failed(mlir::applyOpPatternsGreedily(scalarOperations,
                                                 std::move(patterns)))) {
    throw std::runtime_error("failed to normalize arithmetic for Qiskit");
  }
  if (function.getBody().empty() ||
      !llvm::hasSingleElement(function.getBody())) {
    throw std::runtime_error(
        "QC to Qiskit export requires a single-block entry function");
  }
  const auto support =
      payload != nullptr
          ? std::optional(PayloadControlSupport::forPayload(*payload))
          : std::nullopt;
  const auto* controlSupport = support ? &*support : nullptr;
  const auto gateFunctions = collectGateFunctions(moduleOp, function);
  std::vector<ExportedGateDefinition> gateDefinitions;
  gateDefinitions.reserve(gateFunctions.size());
  for (auto gateFunction : gateFunctions) {
    gateDefinitions.push_back(
        collectGateDefinition(gateFunction, controlSupport));
  }
  ExportState state(controlSupport);
  collectParameters(function, state);
  materializeBooleanResults(function);
  prepareMeasurementStores(function);
  target = collectResources(function, state, target, use);
  indexWrites(function.getBody().front(), state.writes);
  auto circuit = collectBlock(function.getBody().front(), state, 0U);
  llvm::StringSet<> usedNames;
  validateExportParameters(circuit, usedNames);
  const auto looseQubits = state.quantumRegisters.empty()
                               ? state.numQubits
                               : state.quantumRegisters.front().start;
  const auto looseClbits = validateRegisterLayout(state.classicalRegisters,
                                                  state.numClbits, "classical");

  auto translation = selectTranslation();
  const bool allowsAssignment =
      payload == nullptr ||
      llvm::any_of(payload->capabilities(), [](const auto& capability) {
        return capability.id == mlir::ProgramCapability::CLASSICAL_ASSIGNMENT &&
               capability.value == 0;
      });
  llvm::StringSet<> calledGates;
  for (const auto& definition : gateDefinitions) {
    validateCircuit(definition.circuit, *translation, allowsAssignment,
                    calledGates);
  }
  const auto* executableTarget = use == TargetUse::QPY && target != nullptr &&
                                         target->hasDeviceConstraints()
                                     ? target
                                     : nullptr;
  validateCircuit(circuit, *translation, allowsAssignment, calledGates,
                  executableTarget);
  for (auto external : moduleOp.getOps<mlir::func::FuncOp>()) {
    if (!external.isExternal() || !calledGates.contains(external.getName())) {
      continue;
    }
    if (payload == nullptr ||
        payload->format().id != mlir::mqt::QPY_FORMAT_ID) {
      throw std::runtime_error("Opaque native calls require QPY serialization");
    }
    const auto numParameters = gateParameterCount(external);
    if (external.getNumResults() != 0 ||
        !llvm::all_of(external.getArgumentTypes().drop_front(numParameters),
                      [](mlir::Type type) {
                        return mlir::isa<mlir::qc::QubitType>(type);
                      })) {
      throw std::runtime_error(
          "Qiskit external gates require f64 parameters followed by qubits");
    }
    auto sourceName = external->getAttrOfType<mlir::StringAttr>(
        mlir::mqt::MQTDialect::SourceNameAttrHelper::getNameStr());
    translation->registerNativeGate(external.getName().str(),
                                    sourceName ? sourceName.str()
                                               : external.getName().str());
  }
  for (auto& definition : gateDefinitions) {
    auto definitionWriter =
        translation->createCircuit(definition.numQubits, 0U);
    emitCircuit(definition.circuit, *definitionWriter);
    translation->registerCustomGate(definition.symbol, definition.name,
                                    definition.formalParameters,
                                    std::move(definitionWriter));
  }
  auto writer = translation->createCircuit(looseQubits, looseClbits, target);
  for (const auto& reg : state.quantumRegisters) {
    writer->addQuantumRegister(reg.name, reg.size);
  }
  for (const auto& reg : state.classicalRegisters) {
    writer->addClassicalRegister(reg.name,
                                 static_cast<uint32_t>(reg.bits.size()));
  }
  emitCircuit(circuit, *writer);
  if (layout && layout->sites && target != nullptr &&
      llvm::all_of(*layout->sites, [&](auto site) {
        return target->vertexForSite(site).has_value();
      })) {
    const auto& sites = *layout->sites;
    for (auto& site : layout->initial) {
      site = sites[static_cast<size_t>(site)];
    }
    if (sites.size() < state.numQubits) {
      llvm::BitVector occupied(state.numQubits);
      for (const auto site : sites) {
        occupied.set(static_cast<uint32_t>(site));
      }
      layout->initial.reserve(state.numQubits);
      for (uint32_t site = 0; site < state.numQubits; ++site) {
        if (!occupied.test(site)) {
          layout->initial.push_back(site);
        }
      }
    }
    if (layout->routing) {
      auto positions = std::move(*layout->routing);
      layout->routing->resize(state.numQubits);
      std::iota(layout->routing->begin(), layout->routing->end(), int64_t{0});
      for (auto [index, site] : llvm::enumerate(sites)) {
        (*layout->routing)[static_cast<size_t>(site)] =
            sites[static_cast<size_t>(positions[index])];
      }
    }
    layout->sites.reset();
    writer->setLayout(*layout);
  } else if (layout && !layout->sites &&
             (layout->initial.size() == state.numQubits ||
              (target != nullptr && target->hasDeviceConstraints() &&
               layout->initial.size() < state.numQubits))) {
    // Circuit-wire layouts already use physical indices. Extra target wires
    // keep their own positions in both permutations.
    const auto extend = [&](std::vector<int64_t>& permutation) {
      const auto width = static_cast<ptrdiff_t>(permutation.size());
      permutation.resize(state.numQubits);
      std::iota(permutation.begin() + width, permutation.end(), width);
    };
    extend(layout->initial);
    if (layout->routing) {
      extend(*layout->routing);
    }
    writer->setLayout(*layout);
  }
  return writer->finish();
}

[[nodiscard]] static nb::object exportAttachedCircuit(mlir::QCProgram program,
                                                      TargetUse use) {
  if (!program.module()->hasAttr(mlir::mqt::TargetEnvAttr::name)) {
    return exportCircuitImpl(std::move(program), nullptr, nullptr, use);
  }
  const mlir::TargetEnvironmentAnalysis attached(program.module());
  if (!attached) {
    throw nb::value_error(attached.error().str().c_str());
  }
  const auto& environment = attached.environment();
  if (environment.dropsGlobalPhases() &&
      failed(mlir::mqt::normalizeAndDropEntryPhase(program.module()))) {
    throw std::runtime_error("failed to discard the global phase");
  }
  return exportCircuitImpl(std::move(program), &environment.target(),
                           &environment.payloadSpecification(), use);
}

nb::object exportCircuit(mlir::QCProgram program,
                         const mlir::CompilerTarget* target) {
  return target != nullptr
             ? exportCircuitImpl(std::move(program), target, nullptr,
                                 TargetUse::Explicit)
             : exportAttachedCircuit(std::move(program), TargetUse::Inspection);
}

nb::object exportCircuitForQPY(mlir::QCProgram program) {
  return exportAttachedCircuit(std::move(program), TargetUse::QPY);
}

} // namespace mqt::bindings::qiskit
