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
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Support/IntegerExpressions.h"

#include "Qiskit.h" // IWYU pragma: keep
#include "QiskitTranslation.h"
#include "QiskitVersion.h"

#include "nanobind/nanobind.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bindings::qiskit {

using ParameterValue = mlir::mqt::FloatParameter;
using mlir::mqt::FloatExpression;

namespace {
/// A parameter in scope: its value and the symbol that declares it.
struct ScopedParameter {
  mlir::Value value;
  const Parameter::Symbol* declaration = nullptr;
};
} // namespace
using LocalParameters = llvm::StringMap<ScopedParameter>;
using GlobalParameters = llvm::StringMap<ScopedParameter>;
using ParameterIdentities = llvm::StringMap<std::optional<std::string>>;

namespace {
struct GateImportState {
  bool native = false;
  /// Parameter and register names with their input IDs (none for registers).
  ParameterIdentities parameterNames;
  llvm::StringMap<mlir::func::FuncOp> opaqueGates;
  // Equal bodies may share a function while binding different source symbols.
  struct Gate {
    mlir::func::FuncOp function;
    std::vector<Parameter> parameters;
  };
  llvm::DenseMap<uintptr_t, Gate> gates;
  llvm::DenseMap<std::pair<mlir::StringAttr, size_t>,
                 llvm::SmallVector<mlir::func::FuncOp, 1>>
      gateBodies;
  llvm::DenseMap<llvm::SmallVector<uint32_t, 0>, mlir::func::FuncOp,
                 llvm::DenseMapInfo<llvm::ArrayRef<uint32_t>>>
      permutations;
  llvm::StringSet<> functionNames;
  llvm::StringMap<size_t> nextFunctionSuffix;

  std::string uniqueName(llvm::StringRef name) {
    if (functionNames.insert(name).second) {
      return name.str();
    }
    auto& suffix = nextFunctionSuffix[name];
    for (;; ++suffix) {
      auto symbol = (name + "_" + llvm::Twine(suffix)).str();
      if (functionNames.insert(symbol).second) {
        return symbol;
      }
    }
  }

  mlir::func::FuncOp internGate(mlir::func::FuncOp function,
                                mlir::StringAttr name) {
    // Callees already have canonical symbols. Hash lowered operations, then
    // compare their regions to check exact attributes and SSA wiring.
    using Equivalence = mlir::OperationEquivalence;
    constexpr auto flags =
        Equivalence::IgnoreLocations | Equivalence::IgnoreCommutativity;
    const auto hashOperand = [](mlir::Value value) -> llvm::hash_code {
      if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value)) {
        return argument.getArgNumber();
      }
      return Equivalence::ignoreHashValue(value);
    };
    llvm::hash_code hash = hash_value(function.getFunctionType());
    function.getBody().walk([&](mlir::Operation* op) {
      hash = llvm::hash_combine(
          hash, Equivalence::computeHash(op, hashOperand,
                                         Equivalence::ignoreHashValue, flags));
    });
    auto& candidates = gateBodies[{name, hash}];
    for (auto candidate : candidates) {
      if (Equivalence::isRegionEquivalentTo(&function.getBody(),
                                            &candidate.getBody(), flags)) {
        functionNames.erase(function.getName());
        function.erase();
        return candidate;
      }
    }
    candidates.push_back(function);
    return function;
  }

  mlir::func::FuncOp opaqueGate(mlir::qc::QCProgramBuilder& builder,
                                llvm::StringRef name,
                                mlir::ValueRange operands) {
    auto& function = opaqueGates[name];
    if (function) {
      if (function.getArgumentTypes() != operands.getTypes()) {
        throw std::runtime_error((llvm::Twine("opaque gate '") + name +
                                  "' has conflicting signatures")
                                     .str());
      }
      return function;
    }
    mlir::OpBuilder::InsertionGuard guard(builder);
    auto moduleOp = builder.getInsertionBlock()
                        ->getParentOp()
                        ->getParentOfType<mlir::ModuleOp>();
    builder.setInsertionPointToStart(moduleOp.getBody());
    function = mlir::func::FuncOp::create(
        builder, builder.getLoc(), uniqueName("opaque"),
        builder.getFunctionType(operands.getTypes(), {}));
    function.setPrivate();
    function->setAttr(mlir::mqt::MQTDialect::SourceNameAttrHelper::getNameStr(),
                      builder.getStringAttr(name));
    return function;
  }
};
} // namespace

constexpr size_t MAX_DEFINITION_DEPTH = 64U;
constexpr size_t MAX_CONTROL_FLOW_DEPTH = 64U;
constexpr size_t MAX_EXPANDED_OPERATIONS = 10'000'000U;

[[nodiscard]] static mlir::DictionaryAttr
parameterGroupAttribute(mlir::Builder& builder, const ParameterGroup& group) {
  if (group.index >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      group.size > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error(
        "Qiskit parameter-vector metadata cannot be represented by MLIR");
  }
  return builder.getDictionaryAttr({
      builder.getNamedAttr("identity", builder.getStringAttr(group.identity)),
      builder.getNamedAttr("name", builder.getStringAttr(group.name)),
      builder.getNamedAttr("index", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(group.index))),
      builder.getNamedAttr(
          "size", builder.getI64IntegerAttr(static_cast<int64_t>(group.size))),
  });
}

[[noreturn]] static void throwImportedParameterExpressionSizeError() {
  throw std::runtime_error(
      "Qiskit parameter expression exceeds the supported " +
      std::to_string(MAX_PARAMETER_EXPRESSION_NODES) + "-node size");
}

[[noreturn]] static void throwImportedParameterExpressionDepthError() {
  throw std::runtime_error(
      "Qiskit parameter expression exceeds the supported " +
      std::to_string(MAX_PARAMETER_EXPRESSION_DEPTH) + "-level nesting depth");
}

[[nodiscard]] static ParameterValue
parameterValueImpl(mlir::qc::QCProgramBuilder& builder,
                   const Parameter& parameter,
                   const LocalParameters& localParameters,
                   const GlobalParameters& globalParameters, const size_t depth,
                   size_t& nodes) {
  if (depth > MAX_PARAMETER_EXPRESSION_DEPTH) {
    throwImportedParameterExpressionDepthError();
  }
  if (++nodes > MAX_PARAMETER_EXPRESSION_NODES) {
    throwImportedParameterExpressionSizeError();
  }
  if (const auto* number = parameter.getNumber()) {
    if (!std::isfinite(number->value)) {
      throw std::runtime_error("Qiskit returned a non-finite parameter");
    }
    return number->value;
  }
  if (const auto* symbol = parameter.getSymbol()) {
    if (symbol->name.empty()) {
      throw std::runtime_error(
          "Qiskit returned a parameter with invalid symbol metadata");
    }
    auto found = localParameters.find(symbol->name);
    if (found == localParameters.end()) {
      found = globalParameters.find(symbol->name);
      if (found == globalParameters.end()) {
        throw std::runtime_error("Qiskit parameter symbol '" + symbol->name +
                                 "' is not defined in this circuit scope");
      }
    }
    const auto* declaration = found->second.declaration;
    if (declaration == nullptr || declaration->group != symbol->group) {
      throw std::runtime_error("Qiskit parameter symbol '" + symbol->name +
                               "' has conflicting group metadata");
    }
    return found->second.value;
  }

  if (const auto* unary = parameter.getUnary()) {
    if (unary->operation == UnaryParameterKind::Conjugate) {
      // QC scalar parameters are real-valued, so conjugation is the identity.
      return parameterValueImpl(builder, *unary->operand, localParameters,
                                globalParameters, depth + 1U, nodes);
    }
    const FloatExpression operand(
        builder, builder.getLoc(),
        parameterValueImpl(builder, *unary->operand, localParameters,
                           globalParameters, depth + 1U, nodes));
    switch (unary->operation) {
    case UnaryParameterKind::Negate:
      return (-operand).getValue();
    case UnaryParameterKind::Sin:
      return operand.sin().getValue();
    case UnaryParameterKind::Cos:
      return operand.cos().getValue();
    case UnaryParameterKind::Tan:
      return operand.tan().getValue();
    case UnaryParameterKind::ArcSin:
      return builder.createOrFold<mlir::math::AsinOp>(operand.getValue());
    case UnaryParameterKind::ArcCos:
      return builder.createOrFold<mlir::math::AcosOp>(operand.getValue());
    case UnaryParameterKind::ArcTan:
      return operand.atan().getValue();
    case UnaryParameterKind::Exp:
      return builder.createOrFold<mlir::math::ExpOp>(operand.getValue());
    case UnaryParameterKind::Log:
      return builder.createOrFold<mlir::math::LogOp>(operand.getValue());
    case UnaryParameterKind::Abs:
      return operand.abs().getValue();
    case UnaryParameterKind::Conjugate:
      break;
    }
  }

  if (const auto* binary = parameter.getBinary()) {
    const FloatExpression left(
        builder, builder.getLoc(),
        parameterValueImpl(builder, *binary->left, localParameters,
                           globalParameters, depth + 1U, nodes));
    const FloatExpression right(
        builder, builder.getLoc(),
        parameterValueImpl(builder, *binary->right, localParameters,
                           globalParameters, depth + 1U, nodes));
    switch (binary->operation) {
    case BinaryParameterKind::Add:
      return (left + right).getValue();
    case BinaryParameterKind::Subtract:
      return (left - right).getValue();
    case BinaryParameterKind::Multiply:
      return (left * right).getValue();
    case BinaryParameterKind::Divide:
      return (left / right).getValue();
    case BinaryParameterKind::Power:
      return left.pow(right).getValue();
    }
  }
  throw std::runtime_error("unknown normalized Qiskit parameter expression");
}

[[nodiscard]] static ParameterValue
parameterValue(mlir::qc::QCProgramBuilder& builder, const Parameter& parameter,
               const LocalParameters& localParameters,
               const GlobalParameters& globalParameters) {
  size_t nodes = 0U;
  return parameterValueImpl(builder, parameter, localParameters,
                            globalParameters, 1U, nodes);
}

static void requireArity(const Instruction& instruction, const size_t qubits,
                         const size_t parameters) {
  if (instruction.qubits.size() != qubits ||
      instruction.parameters.size() != parameters) {
    throw std::runtime_error("Qiskit instruction '" + instruction.name +
                             "' has an unsupported operand arity");
  }
}

using GateArity = std::pair<size_t, size_t>;

namespace {
struct ModifiedQubitArity {
  size_t controls;
  size_t targets;
};
} // namespace

[[nodiscard]] static size_t
modifierControlCount(const Instruction& instruction) {
  size_t controls = 0U;
  for (const auto& modifier : instruction.modifiers) {
    if (modifier.kind != GateModifierKind::Control) {
      continue;
    }
    if (modifier.numControls > std::numeric_limits<size_t>::max() - controls) {
      throw std::runtime_error("Qiskit control count is too large");
    }
    controls += modifier.numControls;
  }
  return controls;
}

[[nodiscard]] static ModifiedQubitArity
modifiedQubitArity(const Instruction& instruction, const size_t targets) {
  const auto controls = modifierControlCount(instruction);
  if (targets > std::numeric_limits<size_t>::max() - controls ||
      instruction.qubits.size() != controls + targets) {
    throw std::runtime_error("Qiskit instruction '" + instruction.name +
                             "' has an unsupported modified operand arity");
  }
  return {.controls = controls, .targets = targets};
}

[[nodiscard]] static ModifiedQubitArity
denseUnitaryArity(const Instruction& instruction) {
  if (!instruction.parameters.empty() || !instruction.clbits.empty()) {
    throw std::runtime_error(
        "Qiskit unitary instruction has an unsupported operand arity");
  }
  const auto controls = modifierControlCount(instruction);
  if (instruction.qubits.size() <= controls) {
    throw std::runtime_error(
        "Qiskit unitary instruction has an unsupported operand arity");
  }
  const auto targets = instruction.qubits.size() - controls;
  if (targets > mlir::mqt::MAX_DENSE_UNITARY_QUBITS) {
    throw std::runtime_error(
        "Qiskit unitary supports at most " +
        std::to_string(mlir::mqt::MAX_DENSE_UNITARY_QUBITS) + " qubits");
  }
  return {.controls = controls, .targets = targets};
}

[[nodiscard]] static std::optional<GateArity>
gateArity(const Instruction& instruction) {
  if (!instruction.standardGate) {
    return std::nullopt;
  }
  const auto& descriptor =
      mlir::qc::getStandardGateDescriptor(instruction.standardGate->gate);
  return GateArity{instruction.standardGate->controls +
                       descriptor.controlCount + descriptor.targetCount,
                   descriptor.parameterCount};
}

static void emitBaseGate(mlir::qc::QCProgramBuilder& builder,
                         const mlir::qc::StandardGate gate,
                         mlir::ValueRange qubits,
                         const llvm::ArrayRef<ParameterValue> parameters) {
  llvm::SmallVector<mlir::Value> parameterValues;
  parameterValues.reserve(parameters.size());
  for (const auto& parameter : parameters) {
    parameterValues.push_back(
        mlir::mqt::variantToValue(builder, builder.getLoc(), parameter));
  }
  if (failed(mlir::qc::emitStandardGate(builder, builder.getLoc(), gate,
                                        parameterValues, qubits))) {
    throw std::runtime_error(
        "Qiskit instruction has an unsupported operand arity");
  }
}

static void emitStandardGate(mlir::qc::QCProgramBuilder& builder,
                             const Instruction& instruction,
                             mlir::ValueRange qubits,
                             llvm::ArrayRef<ParameterValue> parameters);

static void
emitModifiedOperation(mlir::qc::QCProgramBuilder& builder,
                      const Instruction& instruction, mlir::ValueRange qubits,
                      const ModifiedQubitArity arity,
                      const LocalParameters& localParameters,
                      const GlobalParameters& globalParameters,
                      llvm::function_ref<void(mlir::ValueRange)> emitBase) {
  auto targets = qubits.drop_front(arity.controls);
  const auto emitModifiers = [&](auto&& self, const size_t count,
                                 mlir::ValueRange targetArguments) -> void {
    if (count == 0U) {
      emitBase(targetArguments);
      return;
    }
    const auto& modifier = instruction.modifiers[count - 1U];
    switch (modifier.kind) {
    case GateModifierKind::Control:
      // Closed controls commute with the other supported Qiskit modifiers and
      // are represented together by the outer qc.ctrl below.
      self(self, count - 1U, targetArguments);
      return;
    case GateModifierKind::Inverse:
      builder.inv(targetArguments, [&](mlir::ValueRange innerArguments) {
        self(self, count - 1U, innerArguments);
      });
      return;
    case GateModifierKind::Power: {
      const auto exponent = parameterValue(builder, modifier.exponent,
                                           localParameters, globalParameters);
      builder.pow(exponent, targetArguments,
                  [&](mlir::ValueRange innerArguments) {
                    self(self, count - 1U, innerArguments);
                  });
      return;
    }
    }
    throw std::runtime_error("unknown normalized Qiskit gate modifier");
  };

  builder.withGateModifiers(
      qubits.take_front(arity.controls), targets, /*openControls=*/{},
      /*adjoint=*/false, [&](mlir::ValueRange targetArguments) {
        emitModifiers(emitModifiers, instruction.modifiers.size(),
                      targetArguments);
      });
}

static void emitModifiedGate(mlir::qc::QCProgramBuilder& builder,
                             const Instruction& instruction,
                             mlir::ValueRange qubits,
                             const llvm::ArrayRef<ParameterValue> parameters,
                             const LocalParameters& localParameters,
                             const GlobalParameters& globalParameters) {
  const auto arity = gateArity(instruction);
  if (!arity) {
    throw std::runtime_error("unsupported modified Qiskit standard gate '" +
                             instruction.name + "'");
  }
  if (instruction.parameters.size() != arity->second) {
    throw std::runtime_error("Qiskit instruction '" + instruction.name +
                             "' has an unsupported modified operand arity");
  }
  emitModifiedOperation(
      builder, instruction, qubits,
      modifiedQubitArity(instruction, arity->first), localParameters,
      globalParameters, [&](mlir::ValueRange targetArguments) {
        emitStandardGate(builder, instruction, targetArguments, parameters);
      });
}

void emitStandardGate(mlir::qc::QCProgramBuilder& builder,
                      const Instruction& instruction, mlir::ValueRange qubits,
                      const llvm::ArrayRef<ParameterValue> parameters) {
  const auto& name = instruction.name;
  const auto arity = gateArity(instruction);
  if (!arity || !instruction.standardGate) {
    throw std::runtime_error("unsupported Qiskit standard gate '" + name + "'");
  }
  if (qubits.size() != arity->first || parameters.size() != arity->second) {
    throw std::runtime_error("Qiskit instruction '" + name +
                             "' has an unsupported operand arity");
  }
  const auto mapping = *instruction.standardGate;
  builder.withGateModifiers(
      qubits.take_front(mapping.controls), qubits.drop_front(mapping.controls),
      /*openControls=*/{}, /*adjoint=*/false, [&](mlir::ValueRange targets) {
        emitBaseGate(builder, mapping.gate, targets, parameters);
      });
}

/// Return a root qubit; native imports create static qubits on first use.
[[nodiscard]] static mlir::Value
qubitValue(mlir::qc::QCProgramBuilder& builder,
           const llvm::ArrayRef<mlir::Value> allQubits, const uint32_t site) {
  const auto qubit = allQubits[site];
  return qubit ? qubit : builder.staticQubit(site);
}

[[nodiscard]] static std::vector<Register>
circuitRegisters(const CircuitReader& circuit, const bool quantum) {
  std::vector<Register> result;
  const auto count =
      quantum ? circuit.numQuantumRegisters() : circuit.numClassicalRegisters();
  result.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    result.push_back(quantum ? circuit.quantumRegister(index)
                             : circuit.classicalRegister(index));
  }
  return result;
}

[[nodiscard]] static mlir::Type expressionType(mlir::OpBuilder& builder,
                                               const ClassicalType type,
                                               const uint32_t width) {
  switch (type) {
  case ClassicalType::Bool:
    return builder.getI1Type();
  case ClassicalType::Uint:
    if (width == 0U) {
      throw std::runtime_error(
          "Qiskit unsigned classical values require a nonzero width");
    }
    if (width > mlir::IntegerType::kMaxWidth) {
      throw std::runtime_error(
          "Qiskit integer width exceeds MLIR's type limit");
    }
    return builder.getIntegerType(width);
  case ClassicalType::Float:
    return builder.getF64Type();
  }
  throw std::runtime_error("unknown normalized Qiskit classical type");
}

[[nodiscard]] static mlir::Value
integerConstant(mlir::ImplicitLocOpBuilder& builder, const uint32_t width,
                const llvm::APInt& value) {
  if (value.getActiveBits() > width) {
    throw std::runtime_error(
        "Qiskit Uint literal does not fit its declared width");
  }
  const auto type = expressionType(builder, ClassicalType::Uint, width);
  const auto attribute = builder.getIntegerAttr(type, value.zextOrTrunc(width));
  return mlir::arith::ConstantOp::create(builder, attribute).getResult();
}

[[nodiscard]] static mlir::Value
integerConstant(mlir::ImplicitLocOpBuilder& builder, const uint32_t width,
                const uint64_t value) {
  return integerConstant(builder, width, llvm::APInt(width, value, false));
}

[[nodiscard]] static mlir::Value
castInteger(mlir::ImplicitLocOpBuilder& builder, mlir::Value value,
            const mlir::IntegerType target) {
  const auto source = llvm::dyn_cast<mlir::IntegerType>(value.getType());
  if (!source) {
    throw std::runtime_error(
        "Qiskit classical integer cast has a non-integer operand");
  }
  if (source == target) {
    return value;
  }
  if (source.getWidth() < target.getWidth()) {
    return mlir::arith::ExtUIOp::create(builder, target, value).getResult();
  }
  return mlir::arith::TruncIOp::create(builder, target, value).getResult();
}

namespace {
struct ClassicalBitRef {
  mlir::Value storage;
  int64_t index;
};
} // namespace

[[nodiscard]] static const ClassicalBitRef&
classicalBitRef(const llvm::ArrayRef<ClassicalBitRef> classicalBits,
                const llvm::ArrayRef<uint32_t> rootClbitMap, uint32_t index) {
  if (index >= rootClbitMap.size() ||
      rootClbitMap[index] >= classicalBits.size()) {
    throw std::runtime_error(
        "Qiskit control flow references an invalid classical bit");
  }
  return classicalBits[rootClbitMap[index]];
}

[[nodiscard]] static mlir::Value
loadClassicalBit(mlir::qc::QCProgramBuilder& builder,
                 const llvm::ArrayRef<ClassicalBitRef> classicalBits,
                 const llvm::ArrayRef<uint32_t> rootClbitMap,
                 const uint32_t index) {
  const auto& bit = classicalBitRef(classicalBits, rootClbitMap, index);
  return builder.loadClassicalBit(bit.storage, bit.index);
}

[[nodiscard]] static mlir::Value
registerStorage(const llvm::ArrayRef<ClassicalBitRef> classicalBits,
                const llvm::ArrayRef<uint32_t> rootClbitMap,
                const RegisterReference& reg) {
  mlir::Value storage;
  for (size_t index = 0U; index < reg.bits.size(); ++index) {
    const auto& bit =
        classicalBitRef(classicalBits, rootClbitMap, reg.bits[index]);
    if (std::cmp_not_equal(bit.index, index) ||
        (storage && bit.storage != storage)) {
      return {};
    }
    storage = bit.storage;
  }
  if (!storage ||
      llvm::cast<mlir::cbit::RegisterType>(storage.getType()).getWidth() !=
          static_cast<int64_t>(reg.bits.size())) {
    return {};
  }
  return storage;
}

[[nodiscard]] static mlir::Value
packRegister(mlir::qc::QCProgramBuilder& builder,
             const llvm::ArrayRef<ClassicalBitRef> classicalBits,
             const llvm::ArrayRef<uint32_t> rootClbitMap,
             const RegisterReference& reg) {
  const auto width = static_cast<uint32_t>(reg.bits.size());
  const auto type = llvm::cast<mlir::IntegerType>(
      expressionType(builder, ClassicalType::Uint, width));
  if (auto storage = registerStorage(classicalBits, rootClbitMap, reg)) {
    return mlir::cbit::ReadOp::create(builder, type, storage).getResult();
  }
  llvm::SmallVector<mlir::Value> terms;
  terms.reserve(reg.bits.size());
  for (size_t index = 0; index < reg.bits.size(); ++index) {
    auto bit = castInteger(
        builder,
        loadClassicalBit(builder, classicalBits, rootClbitMap, reg.bits[index]),
        type);
    if (index != 0U) {
      bit = mlir::arith::ShLIOp::create(builder, bit,
                                        integerConstant(builder, width, index))
                .getResult();
    }
    terms.push_back(bit);
  }
  while (terms.size() > 1U) {
    const auto reducedSize = (terms.size() + 1U) / 2U;
    for (size_t index = 0U; index < reducedSize; ++index) {
      const auto left = 2U * index;
      if (left + 1U < terms.size()) {
        terms[index] =
            mlir::arith::OrIOp::create(builder, terms[left], terms[left + 1U])
                .getResult();
      } else {
        terms[index] = terms[left];
      }
    }
    terms.resize(reducedSize);
  }
  return terms.front();
}

namespace {

struct ImportedVariables {
  struct Entry {
    mlir::Value value;
    bool initialized = false;
  };
  using Environment = llvm::StringMap<Entry>;
  Environment variables;
  mlir::qc::QCProgramBuilder::LoopBuilder* loop = nullptr;
  std::vector<std::string> loopSlots;
  llvm::SmallVector<mlir::Value> loopPrefix;
  std::vector<Environment> exits;
  std::vector<Environment> continues;
  bool reachable = true;
  bool structuringLoop = false;

  [[nodiscard]] std::vector<std::string> slots() const {
    std::vector<std::string> result;
    for (const auto& [identity, entry] : variables) {
      result.push_back(identity.str());
    }
    llvm::sort(result);
    return result;
  }
  [[nodiscard]] llvm::SmallVector<mlir::Value>
  values(const std::vector<std::string>& keys) const {
    llvm::SmallVector<mlir::Value> result;
    for (const auto& key : keys) {
      result.push_back(variables.find(key)->second.value);
    }
    return result;
  }
  void assign(const std::vector<std::string>& keys, mlir::ValueRange values) {
    for (auto [key, value] : llvm::zip_equal(keys, values)) {
      variables.find(key)->second.value = value;
    }
  }
  void jumpLoop(bool continuing) {
    if (loop == nullptr) {
      throw std::runtime_error(
          continuing
              ? "Qiskit ContinueLoopOp must be inside a for or while loop"
              : "Qiskit BreakLoopOp must be inside a for or while loop");
    }
    auto state = loopPrefix;
    llvm::append_range(state, values(loopSlots));
    loop->branch(continuing, state);
    (continuing ? continues : exits).push_back(variables);
    reachable = false;
  }
  void conditional(mlir::qc::QCProgramBuilder& builder, mlir::Value condition,
                   llvm::function_ref<void()> thenBody,
                   llvm::function_ref<void()> elseBody) {
    if ((!variables.empty() || loop != nullptr) &&
        mlir::matchPattern(condition, mlir::m_One())) {
      thenBody();
      return;
    }
    if ((!variables.empty() || loop != nullptr) &&
        mlir::matchPattern(condition, mlir::m_Zero())) {
      elseBody();
      return;
    }
    const auto saved = variables;
    const auto keys = slots();
    const auto initial = values(keys);
    Environment thenValues, elseValues;
    bool thenReachable = true, elseReachable = true;
    const auto emitBranch =
        [&](mlir::Block* block, llvm::function_ref<void()> body,
            Environment& output, bool& fallsThrough, mlir::Block* join) {
          variables = saved;
          reachable = true;
          builder.setInsertionPointToEnd(block);
          if (!block->empty() &&
              block->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
            block->back().erase();
          }
          body();
          output = variables;
          fallsThrough = reachable;
          if (reachable) {
            if (join) {
              mlir::cf::BranchOp::create(builder, join, values(keys));
            } else {
              mlir::scf::YieldOp::create(builder, values(keys));
            }
          }
        };
    llvm::SmallVector<mlir::Value> results;
    if (loop != nullptr) {
      auto* entry = builder.getInsertionBlock();
      auto* region = entry->getParent();
      auto* thenBlock = builder.createBlock(region);
      auto* elseBlock = builder.createBlock(region);
      auto* join = builder.createBlock(
          region, {}, mlir::ValueRange(initial).getTypes(),
          llvm::SmallVector<mlir::Location>(keys.size(), builder.getLoc()));
      builder.setInsertionPointToEnd(entry);
      mlir::cf::CondBranchOp::create(builder, condition, thenBlock, elseBlock);
      emitBranch(thenBlock, thenBody, thenValues, thenReachable, join);
      emitBranch(elseBlock, elseBody, elseValues, elseReachable, join);
      builder.setInsertionPointToEnd(join);
      llvm::append_range(results, join->getArguments());
      if (!thenReachable && !elseReachable) {
        variables = saved;
        auto state = loopPrefix;
        llvm::append_range(state, values(loopSlots));
        loop->branch(false, state);
      }
    } else {
      auto ifOp = mlir::scf::IfOp::create(
          builder, mlir::ValueRange(initial).getTypes(), condition, true);
      emitBranch(&ifOp.getThenRegion().front(), thenBody, thenValues,
                 thenReachable, nullptr);
      emitBranch(&ifOp.getElseRegion().front(), elseBody, elseValues,
                 elseReachable, nullptr);
      builder.setInsertionPointAfter(ifOp);
      llvm::append_range(results, ifOp.getResults());
    }
    variables = saved;
    assign(keys, results);
    for (auto& [key, entry] : variables) {
      entry.initialized =
          (!thenReachable || thenValues.find(key)->second.initialized) &&
          (!elseReachable || elseValues.find(key)->second.initialized);
    }
    reachable = thenReachable || elseReachable;
  }
};

} // namespace

[[nodiscard]] static mlir::Value emitExpression(
    mlir::qc::QCProgramBuilder& builder, const Expression& expression,
    const llvm::ArrayRef<ClassicalBitRef> classicalBits,
    const llvm::ArrayRef<uint32_t> rootClbitMap, ImportedVariables& variables) {
  const auto resultType =
      expressionType(builder, expression.type, expression.width);
  switch (expression.kind) {
  case ExpressionKind::Variable: {
    const auto found = variables.variables.find(expression.variable);
    if (found == variables.variables.end()) {
      throw std::runtime_error(
          "Qiskit expression refers to an invalid local variable capture");
    }
    if (!found->second.initialized) {
      throw std::runtime_error(
          "Qiskit local variable is read before initialization");
    }
    if (found->second.value.getType() != resultType) {
      throw std::runtime_error(
          "Qiskit variable reference has an inconsistent type");
    }
    return found->second.value;
  }
  case ExpressionKind::Value:
    switch (expression.type) {
    case ClassicalType::Bool:
      return builder.boolConstant(expression.boolValue);
    case ClassicalType::Uint:
      return integerConstant(builder, expression.width, expression.uintValue);
    case ClassicalType::Float:
      return mlir::mqt::constantFromScalar(builder, builder.getLoc(),
                                           expression.floatValue);
    }
    break;
  case ExpressionKind::ClassicalBit:
    return loadClassicalBit(builder, classicalBits, rootClbitMap,
                            expression.bit);
  case ExpressionKind::ClassicalRegister: {
    const auto target = llvm::dyn_cast<mlir::IntegerType>(resultType);
    if (!target) {
      throw std::runtime_error(
          "Qiskit classical-register expressions must have Uint type");
    }
    return castInteger(
        builder,
        packRegister(builder, classicalBits, rootClbitMap, expression.reg),
        target);
  }
  case ExpressionKind::Cast: {
    auto operand = emitExpression(builder, *expression.left, classicalBits,
                                  rootClbitMap, variables);
    if (operand.getType() == resultType) {
      return operand;
    }
    if (expression.type == ClassicalType::Bool) {
      if (const auto source =
              llvm::dyn_cast<mlir::IntegerType>(operand.getType())) {
        return mlir::arith::CmpIOp::create(
                   builder, mlir::arith::CmpIPredicate::ne, operand,
                   integerConstant(builder, source.getWidth(), 0U))
            .getResult();
      }
      if (operand.getType().isF64()) {
        return mlir::arith::CmpFOp::create(
                   builder, mlir::arith::CmpFPredicate::UNE, operand,
                   mlir::mqt::constantFromScalar(builder, builder.getLoc(),
                                                 0.0))
            .getResult();
      }
    }
    if (const auto target = llvm::dyn_cast<mlir::IntegerType>(resultType)) {
      if (llvm::isa<mlir::IntegerType>(operand.getType())) {
        return castInteger(builder, operand, target);
      }
      if (operand.getType().isF64()) {
        return mlir::arith::FPToUIOp::create(builder, target, operand)
            .getResult();
      }
    }
    if (resultType.isF64() && llvm::isa<mlir::IntegerType>(operand.getType())) {
      return mlir::arith::UIToFPOp::create(builder, resultType, operand)
          .getResult();
    }
    throw std::runtime_error("unsupported Qiskit classical-expression cast");
  }
  case ExpressionKind::Unary: {
    auto operand = emitExpression(builder, *expression.left, classicalBits,
                                  rootClbitMap, variables);
    switch (expression.unaryOperation) {
    case UnaryOperation::BitNot: {
      const auto type = llvm::dyn_cast<mlir::IntegerType>(operand.getType());
      if (!type) {
        throw std::runtime_error(
            "Qiskit bitwise not requires an integer operand");
      }
      auto ones = mlir::arith::ConstantOp::create(
          builder, builder.getIntegerAttr(
                       type, llvm::APInt::getAllOnes(type.getWidth())));
      return mlir::arith::XOrIOp::create(builder, operand, ones.getResult())
          .getResult();
    }
    case UnaryOperation::LogicNot:
      if (!operand.getType().isInteger(1)) {
        throw std::runtime_error(
            "Qiskit logical not requires a Boolean operand");
      }
      return mlir::arith::XOrIOp::create(builder, operand,
                                         builder.boolConstant(true))
          .getResult();
    case UnaryOperation::Negate:
      if (operand.getType().isF64()) {
        return mlir::arith::NegFOp::create(builder, operand).getResult();
      }
      if (const auto type =
              llvm::dyn_cast<mlir::IntegerType>(operand.getType())) {
        return mlir::arith::SubIOp::create(
                   builder, integerConstant(builder, type.getWidth(), 0U),
                   operand)
            .getResult();
      }
      throw std::runtime_error(
          "Qiskit arithmetic negation has an unsupported type");
    }
    break;
  }
  case ExpressionKind::Binary: {
    auto left = emitExpression(builder, *expression.left, classicalBits,
                               rootClbitMap, variables);
    if (expression.binaryOperation == BinaryOperation::LogicAnd ||
        expression.binaryOperation == BinaryOperation::LogicOr) {
      if (!left.getType().isInteger(1)) {
        throw std::runtime_error(
            "Qiskit logical operation requires Boolean operands");
      }
      const auto emitRight = [&] {
        auto right = emitExpression(builder, *expression.right, classicalBits,
                                    rootClbitMap, variables);
        if (!right.getType().isInteger(1)) {
          throw std::runtime_error(
              "Qiskit logical operation requires Boolean operands");
        }
        return right;
      };
      const auto isAnd =
          expression.binaryOperation == BinaryOperation::LogicAnd;
      return mlir::scf::IfOp::create(
                 builder, left,
                 [&](mlir::OpBuilder&, mlir::Location) {
                   mlir::scf::YieldOp::create(
                       builder,
                       isAnd ? emitRight() : builder.boolConstant(true));
                 },
                 [&](mlir::OpBuilder&, mlir::Location) {
                   mlir::scf::YieldOp::create(
                       builder,
                       isAnd ? builder.boolConstant(false) : emitRight());
                 })
          .getResult(0);
    }
    auto right = emitExpression(builder, *expression.right, classicalBits,
                                rootClbitMap, variables);
    const auto comparison = [&]() -> std::optional<mlir::Value> {
      mlir::arith::CmpIPredicate integerPredicate;
      mlir::arith::CmpFPredicate floatPredicate;
      switch (expression.binaryOperation) {
      case BinaryOperation::Equal:
        integerPredicate = mlir::arith::CmpIPredicate::eq;
        floatPredicate = mlir::arith::CmpFPredicate::OEQ;
        break;
      case BinaryOperation::NotEqual:
        integerPredicate = mlir::arith::CmpIPredicate::ne;
        floatPredicate = mlir::arith::CmpFPredicate::UNE;
        break;
      case BinaryOperation::Less:
        integerPredicate = mlir::arith::CmpIPredicate::ult;
        floatPredicate = mlir::arith::CmpFPredicate::OLT;
        break;
      case BinaryOperation::LessEqual:
        integerPredicate = mlir::arith::CmpIPredicate::ule;
        floatPredicate = mlir::arith::CmpFPredicate::OLE;
        break;
      case BinaryOperation::Greater:
        integerPredicate = mlir::arith::CmpIPredicate::ugt;
        floatPredicate = mlir::arith::CmpFPredicate::OGT;
        break;
      case BinaryOperation::GreaterEqual:
        integerPredicate = mlir::arith::CmpIPredicate::uge;
        floatPredicate = mlir::arith::CmpFPredicate::OGE;
        break;
      default:
        return std::nullopt;
      }
      if (left.getType().isF64() && right.getType().isF64()) {
        return mlir::arith::CmpFOp::create(builder, floatPredicate, left, right)
            .getResult();
      }
      if (left.getType() != right.getType() ||
          !llvm::isa<mlir::IntegerType>(left.getType())) {
        throw std::runtime_error(
            "Qiskit classical comparison has incompatible operand types");
      }
      return mlir::arith::CmpIOp::create(builder, integerPredicate, left, right)
          .getResult();
    }();
    if (comparison) {
      return *comparison;
    }
    if (left.getType().isF64() && right.getType().isF64()) {
      switch (expression.binaryOperation) {
      case BinaryOperation::Add:
        return mlir::arith::AddFOp::create(builder, left, right).getResult();
      case BinaryOperation::Subtract:
        return mlir::arith::SubFOp::create(builder, left, right).getResult();
      case BinaryOperation::Multiply:
        return mlir::arith::MulFOp::create(builder, left, right).getResult();
      case BinaryOperation::Divide:
        return mlir::arith::DivFOp::create(builder, left, right).getResult();
      default:
        throw std::runtime_error(
            "unsupported floating-point Qiskit classical operation");
      }
    }
    const auto integerType = llvm::dyn_cast<mlir::IntegerType>(left.getType());
    if (!integerType) {
      throw std::runtime_error(
          "Qiskit classical operation requires integer operands");
    }
    if (expression.binaryOperation == BinaryOperation::ShiftLeft ||
        expression.binaryOperation == BinaryOperation::ShiftRight) {
      const auto shiftType = llvm::dyn_cast<mlir::IntegerType>(right.getType());
      if (!shiftType) {
        throw std::runtime_error(
            "Qiskit shift distance must have integer type");
      }
      return mlir::mqt::buildZeroFillingShift(
          builder, builder.getUnknownLoc(), left, right,
          expression.binaryOperation == BinaryOperation::ShiftLeft);
    }
    right = castInteger(builder, right, integerType);
    switch (expression.binaryOperation) {
    case BinaryOperation::BitAnd:
      return mlir::arith::AndIOp::create(builder, left, right).getResult();
    case BinaryOperation::BitOr:
      return mlir::arith::OrIOp::create(builder, left, right).getResult();
    case BinaryOperation::BitXor:
      return mlir::arith::XOrIOp::create(builder, left, right).getResult();
    case BinaryOperation::Add:
      return mlir::arith::AddIOp::create(builder, left, right).getResult();
    case BinaryOperation::Subtract:
      return mlir::arith::SubIOp::create(builder, left, right).getResult();
    case BinaryOperation::Multiply:
      return mlir::arith::MulIOp::create(builder, left, right).getResult();
    case BinaryOperation::Divide:
      return mlir::arith::DivUIOp::create(builder, left, right).getResult();
    default:
      break;
    }
    throw std::runtime_error("unsupported Qiskit classical binary operation");
  }
  case ExpressionKind::Index: {
    auto target = emitExpression(builder, *expression.left, classicalBits,
                                 rootClbitMap, variables);
    auto index = emitExpression(builder, *expression.right, classicalBits,
                                rootClbitMap, variables);
    const auto targetType = llvm::dyn_cast<mlir::IntegerType>(target.getType());
    if (!targetType) {
      throw std::runtime_error(
          "Qiskit index expressions require a Uint target");
    }
    const auto indexType = llvm::dyn_cast<mlir::IntegerType>(index.getType());
    if (!indexType) {
      throw std::runtime_error("Qiskit index expressions require a Uint index");
    }
    auto shifted = mlir::mqt::buildZeroFillingShift(
        builder, builder.getLoc(), target, index, /*left=*/false);
    const auto integerResult = llvm::dyn_cast<mlir::IntegerType>(resultType);
    if (!integerResult) {
      throw std::runtime_error(
          "Qiskit index expressions must produce a Boolean or Uint value");
    }
    return castInteger(builder, shifted, integerResult);
  }
  }
  throw std::runtime_error("unsupported normalized Qiskit expression");
}

static void emitStore(mlir::qc::QCProgramBuilder& builder,
                      const ClassicalAssignment& assignment,
                      const llvm::ArrayRef<ClassicalBitRef> classicalBits,
                      const llvm::ArrayRef<uint32_t> clbitMap,
                      ImportedVariables& variables) {
  auto value = emitExpression(builder, *assignment.value, classicalBits,
                              clbitMap, variables);
  switch (assignment.target.kind) {
  case ClassicalTargetKind::ClassicalBit: {
    if (!value.getType().isInteger(1)) {
      throw std::runtime_error("Qiskit Clbit Store requires a Boolean rvalue");
    }
    const auto& bit =
        classicalBitRef(classicalBits, clbitMap, assignment.target.bit);
    builder.storeClassicalBit(value, bit.storage, bit.index);
    return;
  }
  case ClassicalTargetKind::ClassicalRegister: {
    auto storage =
        registerStorage(classicalBits, clbitMap, assignment.target.reg);
    if (!storage ||
        value.getType() != builder.getIntegerType(static_cast<unsigned>(
                               assignment.target.reg.bits.size()))) {
      throw std::runtime_error(
          "Qiskit register Store requires a matching canonical register");
    }
    mlir::cbit::WriteOp::create(builder, value, storage);
    return;
  }
  case ClassicalTargetKind::Expression:
    break;
  }
  const auto* target = assignment.target.expression.get();
  if (target != nullptr && target->kind == ExpressionKind::Variable) {
    const auto found = variables.variables.find(target->variable);
    if (found == variables.variables.end() ||
        found->second.value.getType() != value.getType()) {
      throw std::runtime_error(
          "Qiskit Store refers to an invalid local variable or capture type");
    }
    found->second = {.value = value, .initialized = true};
    return;
  }
  if (target == nullptr || target->kind != ExpressionKind::Index ||
      target->left == nullptr || target->right == nullptr ||
      target->left->kind != ExpressionKind::ClassicalRegister ||
      !value.getType().isInteger(1)) {
    throw std::runtime_error(
        "Qiskit Store supports only register-index lvalue expressions");
  }
  auto storage = registerStorage(classicalBits, clbitMap, target->left->reg);
  if (!storage) {
    throw std::runtime_error(
        "Qiskit indexed Store requires a canonical classical register");
  }
  auto index = emitExpression(builder, *target->right, classicalBits, clbitMap,
                              variables);
  if (!llvm::isa<mlir::IntegerType>(index.getType())) {
    throw std::runtime_error("Qiskit Store index must have Uint type");
  }
  index =
      mlir::arith::IndexCastUIOp::create(builder, builder.getIndexType(), index)
          .getResult();
  builder.storeClassicalBit(value, storage, index);
}

[[nodiscard]] static mlir::Value emitCondition(
    mlir::qc::QCProgramBuilder& builder, const ClassicalTarget& target,
    const llvm::ArrayRef<ClassicalBitRef> classicalBits,
    const llvm::ArrayRef<uint32_t> rootClbitMap, ImportedVariables& variables) {
  if (target.kind != ClassicalTargetKind::Expression || !target.expression) {
    throw std::runtime_error(
        "Qiskit control-flow condition has no classical expression");
  }
  auto condition = emitExpression(builder, *target.expression, classicalBits,
                                  rootClbitMap, variables);
  if (!condition.getType().isInteger(1)) {
    throw std::runtime_error(
        "Qiskit control-flow condition expression must have Boolean type");
  }
  return condition;
}

[[nodiscard]] static mlir::Value emitSwitchTarget(
    mlir::qc::QCProgramBuilder& builder, const ClassicalTarget& target,
    const llvm::ArrayRef<ClassicalBitRef> classicalBits,
    const llvm::ArrayRef<uint32_t> rootClbitMap, ImportedVariables& variables) {
  mlir::Value value;
  switch (target.kind) {
  case ClassicalTargetKind::ClassicalBit:
    value = loadClassicalBit(builder, classicalBits, rootClbitMap, target.bit);
    break;
  case ClassicalTargetKind::ClassicalRegister:
    value = packRegister(builder, classicalBits, rootClbitMap, target.reg);
    break;
  case ClassicalTargetKind::Expression:
    value = emitExpression(builder, *target.expression, classicalBits,
                           rootClbitMap, variables);
    break;
  }
  if (!llvm::isa<mlir::IntegerType>(value.getType())) {
    throw std::runtime_error("Qiskit switch targets must be Boolean or Uint");
  }
  return value;
}

static void translateCircuit(
    mlir::qc::QCProgramBuilder& builder, const CircuitReader& circuit,
    llvm::ArrayRef<uint32_t> qubitMap, llvm::ArrayRef<uint32_t> clbitMap,
    llvm::ArrayRef<uint32_t> rootQubitMap,
    llvm::ArrayRef<uint32_t> rootClbitMap,
    llvm::ArrayRef<mlir::Value> allQubits,
    llvm::ArrayRef<ClassicalBitRef> classicalBits,
    const LocalParameters& localParameters,
    const GlobalParameters& globalParameters, GateImportState& gateState,
    size_t definitionDepth, size_t controlFlowDepth,
    ImportedVariables& variables, bool gateDefinition = false);

[[nodiscard]] static int64_t rangeLength(const Loop& loop) {
  if (loop.step == 0) {
    throw std::runtime_error("Qiskit for-loop range has a zero step");
  }
  if ((loop.step > 0 && loop.start >= loop.stop) ||
      (loop.step < 0 && loop.start <= loop.stop)) {
    return 0;
  }
  const auto distance = loop.step > 0 ? static_cast<uint64_t>(loop.stop) -
                                            static_cast<uint64_t>(loop.start)
                                      : static_cast<uint64_t>(loop.start) -
                                            static_cast<uint64_t>(loop.stop);
  const auto magnitude = loop.step > 0
                             ? static_cast<uint64_t>(loop.step)
                             : static_cast<uint64_t>(-(loop.step + 1)) + 1U;
  const auto count = ((distance - 1U) / magnitude) + 1U;
  if (count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error(
        "Qiskit for-loop range is too large to represent safely");
  }
  return static_cast<int64_t>(count);
}

static void requireExactLoopParameter(const int64_t value) {
  constexpr auto maxExactDoubleInteger = static_cast<int64_t>(1ULL << 53U);
  if (value < -maxExactDoubleInteger || value > maxExactDoubleInteger) {
    throw std::runtime_error(
        "Qiskit loop parameter integer cannot be represented exactly as f64");
  }
}

[[nodiscard]] static mlir::Value
loopParameterValue(mlir::qc::QCProgramBuilder& builder, mlir::Value iteration,
                   const Loop& loop) {
  auto counter = iteration;
  if (iteration.getType().isIndex()) {
    counter = mlir::arith::IndexCastOp::create(builder, builder.getI64Type(),
                                               iteration);
  }
  auto offset = mlir::arith::MulIOp::create(builder, counter,
                                            builder.intConstant(loop.step))
                    .getResult();
  auto value = mlir::arith::AddIOp::create(
                   builder, builder.intConstant(loop.start), offset)
                   .getResult();
  return mlir::arith::SIToFPOp::create(builder, builder.getF64Type(), value)
      .getResult();
}

[[nodiscard]] static bool containsLoopJump(const CircuitReader& circuit) {
  for (size_t index = 0; index < circuit.numInstructions(); ++index) {
    if (circuit.instructionKind(index) != OperationKind::ControlFlow) {
      continue;
    }
    auto control = circuit.controlFlow(index);
    if (control->kind() == ControlFlowKind::Break ||
        control->kind() == ControlFlowKind::Continue) {
      return true;
    }
    if (control->kind() == ControlFlowKind::For ||
        control->kind() == ControlFlowKind::While) {
      continue;
    }
    for (size_t block = 0; block < control->numBlocks(); ++block) {
      if (containsLoopJump(*control->block(block))) {
        return true;
      }
    }
  }
  return false;
}

static void normalizeLoopRange(Loop& result) {
  if (!result.isRange) {
    int64_t step = 1;
    int64_t stop = 0;
    bool progression =
        result.values.size() < 2U ||
        (llvm::SubOverflow(result.values[1], result.values[0], step) == 0);
    progression &= step != 0;
    for (size_t i = 2; progression && i < result.values.size(); ++i) {
      int64_t difference = 0;
      progression = (llvm::SubOverflow(result.values[i], result.values[i - 1],
                                       difference) == 0) &&
                    difference == step;
    }
    if (progression &&
        (result.values.empty() ||
         (llvm::AddOverflow(result.values.back(), step, stop) == 0))) {
      constexpr auto maxExactInteger = static_cast<int64_t>(1ULL << 53U);
      const auto bound = stop - (step > 0 ? 1 : -1);
      if (result.parameter && !result.values.empty() &&
          (bound < -maxExactInteger || bound > maxExactInteger)) {
        return;
      }
      result.isRange = true;
      result.start = result.values.empty() ? 0 : result.values.front();
      result.stop = stop;
      result.step = step;
      result.values.clear();
    }
  }
}

static void validateCondition(const ClassicalTarget& condition,
                              uint32_t rootClbits);
static void validateLoop(const Loop& loop, ParameterIdentities& names);
static void validateSwitch(const std::vector<SwitchCase>& cases,
                           size_t blockCount, const ClassicalTarget& target,
                           uint32_t rootClbits);
static void validateStore(const ClassicalAssignment& assignment,
                          uint32_t clbits);
static void validateInstruction(const Instruction& instruction,
                                size_t numQubits, size_t numClbits,
                                bool gateDefinition, bool native);

static void translateControlFlow(mlir::qc::QCProgramBuilder& builder,
                                 const ControlFlowReader& controlFlow,
                                 llvm::ArrayRef<mlir::Value> allQubits,
                                 llvm::ArrayRef<ClassicalBitRef> classicalBits,
                                 llvm::ArrayRef<uint32_t> rootQubitMap,
                                 llvm::ArrayRef<uint32_t> rootClbitMap,
                                 const LocalParameters& localParameters,
                                 const GlobalParameters& globalParameters,
                                 GateImportState& gateState,
                                 const size_t definitionDepth,
                                 const size_t controlFlowDepth,
                                 ImportedVariables& variables) {
  if (controlFlowDepth >= MAX_CONTROL_FLOW_DEPTH) {
    throw std::runtime_error(
        "Qiskit control flow exceeds the nesting limit of 64");
  }
  const auto mapToGlobal = [](const std::vector<uint32_t>& localToRoot,
                              const llvm::ArrayRef<uint32_t> rootToGlobal,
                              const std::string_view kind) {
    std::vector<uint32_t> result;
    result.reserve(localToRoot.size());
    for (const auto root : localToRoot) {
      if (root >= rootToGlobal.size()) {
        throw std::runtime_error("Qiskit control flow references an invalid " +
                                 std::string(kind));
      }
      result.push_back(rootToGlobal[root]);
    }
    return result;
  };
  const auto qubitMap =
      mapToGlobal(controlFlow.qubitMap(), rootQubitMap, "qubit");
  const auto clbitMap =
      mapToGlobal(controlFlow.clbitMap(), rootClbitMap, "classical bit");
  // Region builders run before their operation joins the function, so create
  // the static qubits of all captured sites first.
  for (const auto site : qubitMap) {
    if (site >= allQubits.size()) {
      throw std::runtime_error(
          "Qiskit control flow references an invalid qubit");
    }
    static_cast<void>(qubitValue(builder, allQubits, site));
  }
  const auto rootClbits = static_cast<uint32_t>(rootClbitMap.size());
  const auto translateBlock = [&](const CircuitReader& block,
                                  const LocalParameters& parameters) {
    if (block.numQubits() != qubitMap.size() ||
        block.numClbits() != clbitMap.size()) {
      throw std::runtime_error(
          "Qiskit control-flow block operands do not match its bit mapping");
    }
    translateCircuit(builder, block, qubitMap, clbitMap, rootQubitMap,
                     rootClbitMap, allQubits, classicalBits, parameters,
                     globalParameters, gateState, definitionDepth,
                     controlFlowDepth + 1U, variables);
  };

  const auto translateLoopWithJumps =
      [&](mlir::Value initialCounter,
          llvm::function_ref<mlir::Value(mlir::Value)> condition,
          llvm::function_ref<void(mlir::Value)> body, bool guaranteedFirst) {
        const auto keys = variables.slots();
        const auto saved = variables.variables;
        llvm::SmallVector<mlir::Value> initial;
        if (initialCounter) {
          initial.push_back(initialCounter);
        }
        llvm::append_range(initial, variables.values(keys));
        mlir::qc::QCProgramBuilder::LoopBuilder cfg(
            builder, initial,
            initialCounter ? mlir::Value(mlir::arith::ConstantIntOp::create(
                                 builder, 1, 64))
                           : mlir::Value{});
        llvm::SaveAndRestore loopScope(variables.loop, &cfg);
        llvm::SaveAndRestore structuringScope(variables.structuringLoop, true);
        llvm::SaveAndRestore slotsScope(variables.loopSlots,
                                        std::vector<std::string>(keys));
        llvm::SaveAndRestore prefixScope(variables.loopPrefix,
                                         llvm::SmallVector<mlir::Value>{});
        llvm::SaveAndRestore exitsScope(
            variables.exits, std::vector<ImportedVariables::Environment>{});
        llvm::SaveAndRestore continuesScope(
            variables.continues, std::vector<ImportedVariables::Environment>{});
        auto arguments = cfg.arguments();
        mlir::Value counter;
        if (initialCounter) {
          counter = arguments.front();
          variables.loopPrefix.push_back(counter);
          variables.assign(keys, arguments.drop_front());
        } else {
          variables.assign(keys, arguments);
        }
        cfg.enterBody(condition(counter), arguments);
        body(counter);
        if (variables.reachable) {
          auto state = variables.loopPrefix;
          llvm::append_range(state, variables.values(keys));
          cfg.branch(true, state);
        }
        auto finalVariables = variables.variables;
        auto exits = std::move(variables.exits);
        if (initialCounter) {
          llvm::append_range(exits, variables.continues);
        }
        auto results = cfg.finish();
        if (mlir::failed(results)) {
          throw std::runtime_error(
              "Qiskit loop CFG could not be normalized to SCF");
        }
        variables.variables = saved;
        variables.assign(keys, initialCounter
                                   ? mlir::ValueRange(*results).drop_front()
                                   : mlir::ValueRange(*results));
        if (guaranteedFirst && (!exits.empty() || initialCounter)) {
          for (auto& [key, entry] : variables.variables) {
            entry.initialized =
                (!initialCounter || !variables.reachable ||
                 finalVariables.find(key)->second.initialized) &&
                llvm::all_of(exits, [&](const auto& exit) {
                  return exit.find(key)->second.initialized;
                });
          }
        }
        variables.reachable = true;
      };

  switch (controlFlow.kind()) {
  case ControlFlowKind::Box:
    throw std::runtime_error("Qiskit box instructions are not supported");
  case ControlFlowKind::Break:
  case ControlFlowKind::Continue:
    if (controlFlow.numBlocks() != 0U) {
      throw std::runtime_error(
          "Qiskit break/continue instructions must not contain blocks");
    }
    variables.jumpLoop(controlFlow.kind() == ControlFlowKind::Continue);
    return;
  case ControlFlowKind::IfElse: {
    if (controlFlow.numBlocks() < 1U || controlFlow.numBlocks() > 2U) {
      throw std::runtime_error("Qiskit if/else has an invalid block count");
    }
    const auto condition = controlFlow.condition();
    validateCondition(condition, rootClbits);
    auto value = emitCondition(builder, condition, classicalBits, rootClbitMap,
                               variables);
    const auto thenBlock = controlFlow.block(0);
    const auto elseBlock =
        controlFlow.numBlocks() == 2U ? controlFlow.block(1) : nullptr;
    variables.conditional(
        builder, value, [&] { translateBlock(*thenBlock, localParameters); },
        [&] {
          if (elseBlock) {
            translateBlock(*elseBlock, localParameters);
          }
        });
    return;
  }
  case ControlFlowKind::While: {
    if (controlFlow.numBlocks() != 1U) {
      throw std::runtime_error("Qiskit while loop has an invalid block count");
    }
    const auto condition = controlFlow.condition();
    validateCondition(condition, rootClbits);
    const auto body = controlFlow.block(0);
    if (containsLoopJump(*body)) {
      const bool always = condition.kind == ClassicalTargetKind::Expression &&
                          condition.expression &&
                          condition.expression->kind == ExpressionKind::Value &&
                          condition.expression->boolValue;
      translateLoopWithJumps(
          {},
          [&](mlir::Value) {
            return emitCondition(builder, condition, classicalBits,
                                 rootClbitMap, variables);
          },
          [&](mlir::Value) { translateBlock(*body, localParameters); }, always);
      return;
    }
    llvm::SaveAndRestore<mlir::qc::QCProgramBuilder::LoopBuilder*> loopScope(
        variables.loop, nullptr);
    const auto keys = variables.slots();
    const auto saved = variables.variables;
    auto initial = variables.values(keys);
    auto loop = mlir::scf::WhileOp::create(
        builder, mlir::ValueRange(initial).getTypes(), initial,
        [&](mlir::OpBuilder& nested, mlir::Location,
            mlir::ValueRange arguments) {
          mlir::OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(nested.getInsertionBlock(),
                                    nested.getInsertionPoint());
          variables.variables = saved;
          variables.assign(keys, arguments);
          mlir::scf::ConditionOp::create(builder,
                                         emitCondition(builder, condition,
                                                       classicalBits,
                                                       rootClbitMap, variables),
                                         arguments);
        },
        [&](mlir::OpBuilder& nested, mlir::Location,
            mlir::ValueRange arguments) {
          mlir::OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(nested.getInsertionBlock(),
                                    nested.getInsertionPoint());
          variables.variables = saved;
          variables.assign(keys, arguments);
          translateBlock(*body, localParameters);
          mlir::scf::YieldOp::create(builder, variables.values(keys));
        });
    variables.variables = saved;
    variables.assign(keys, loop.getResults());
    return;
  }
  case ControlFlowKind::For: {
    if (controlFlow.numBlocks() != 1U) {
      throw std::runtime_error("Qiskit for loop has an invalid block count");
    }
    auto loop = controlFlow.loop();
    validateLoop(loop, gateState.parameterNames);
    const auto body = controlFlow.block(0);
    if (containsLoopJump(*body)) {
      const auto count = loop.isRange
                             ? rangeLength(loop)
                             : static_cast<int64_t>(loop.values.size());
      auto limit = mlir::arith::ConstantIntOp::create(builder, count, 64);
      translateLoopWithJumps(
          mlir::arith::ConstantIntOp::create(builder, 0, 64),
          [&](mlir::Value counter) {
            return mlir::arith::CmpIOp::create(
                       builder, mlir::arith::CmpIPredicate::slt, counter, limit)
                .getResult();
          },
          [&](mlir::Value counter) {
            if (loop.isRange || !loop.parameter) {
              auto parameters = localParameters;
              if (loop.parameter) {
                requireExactLoopParameter(loop.start);
                requireExactLoopParameter(loop.step > 0 ? loop.stop - 1
                                                        : loop.stop + 1);
                const auto* symbol = loop.parameter->getSymbol();
                parameters[symbol->name] = {
                    loopParameterValue(builder, counter, loop),
                    symbol,
                };
              }
              translateBlock(*body, parameters);
            } else {
              const auto emitElements = [&](auto&& self, size_t begin,
                                            size_t end) -> void {
                if (begin == end) {
                  return;
                }
                if (end - begin == 1U) {
                  requireExactLoopParameter(loop.values[begin]);
                  auto parameters = localParameters;
                  const auto* symbol = loop.parameter->getSymbol();
                  parameters[symbol->name] = {
                      mlir::mqt::constantFromScalar(
                          builder, builder.getLoc(),
                          static_cast<double>(loop.values[begin])),
                      symbol,
                  };
                  translateBlock(*body, parameters);
                  return;
                }
                const auto middle = begin + (end - begin) / 2U;
                auto lower = mlir::arith::CmpIOp::create(
                    builder, mlir::arith::CmpIPredicate::slt, counter,
                    mlir::arith::ConstantIntOp::create(
                        builder, static_cast<int64_t>(middle), 64));
                variables.conditional(
                    builder, lower, [&] { self(self, begin, middle); },
                    [&] { self(self, middle, end); });
              };
              emitElements(emitElements, 0U, loop.values.size());
            }
          },
          count > 0);
      return;
    }
    normalizeLoopRange(loop);
    llvm::SaveAndRestore<mlir::qc::QCProgramBuilder::LoopBuilder*> loopScope(
        variables.loop, nullptr);
    if (!loop.isRange) {
      for (const auto value : loop.values) {
        auto parameters = localParameters;
        if (loop.parameter) {
          requireExactLoopParameter(value);
          const auto* symbol = loop.parameter->getSymbol();
          parameters[symbol->name] = {
              mlir::mqt::constantFromScalar(builder, builder.getLoc(),
                                            static_cast<double>(value)),
              symbol,
          };
        }
        translateBlock(*body, parameters);
      }
      return;
    }
    const auto count = rangeLength(loop);
    if (loop.parameter && count != 0) {
      requireExactLoopParameter(loop.start);
      requireExactLoopParameter(loop.step > 0 ? loop.stop - 1 : loop.stop + 1);
    }
    const auto keys = variables.slots();
    const auto saved = variables.variables;
    auto initial = variables.values(keys);
    auto forOp = mlir::scf::ForOp::create(
        builder, mlir::arith::ConstantIndexOp::create(builder, 0),
        mlir::arith::ConstantIndexOp::create(builder, count),
        mlir::arith::ConstantIndexOp::create(builder, 1), initial);
    {
      mlir::OpBuilder::InsertionGuard guard(builder);
      auto* block = forOp.getBody();
      if (!block->empty()) {
        block->back().erase();
      }
      builder.setInsertionPointToEnd(block);
      variables.assign(keys, forOp.getRegionIterArgs());
      auto parameters = localParameters;
      if (loop.parameter) {
        const auto* symbol = loop.parameter->getSymbol();
        parameters[symbol->name] = {
            loopParameterValue(builder, forOp.getInductionVar(), loop),
            symbol,
        };
      }
      translateBlock(*body, parameters);
      mlir::scf::YieldOp::create(builder, variables.values(keys));
    }
    if (count == 0) {
      variables.variables = saved;
    }
    variables.assign(keys, forOp.getResults());
    if (loop.parameter) {
      const auto* symbol = loop.parameter->getSymbol();
      if (symbol != nullptr && symbol->group) {
        forOp->setAttr(
            mlir::mqt::MQTDialect::ParameterGroupAttrHelper::getNameStr(),
            parameterGroupAttribute(builder, *symbol->group));
      }
    }
    return;
  }
  case ControlFlowKind::Switch: {
    const auto cases = controlFlow.switchCases();
    const auto switchTarget = controlFlow.switchTarget();
    validateSwitch(cases, controlFlow.numBlocks(), switchTarget, rootClbits);
    auto target = emitSwitchTarget(builder, switchTarget, classicalBits,
                                   rootClbitMap, variables);
    std::vector<std::unique_ptr<CircuitReader>> blocks;
    blocks.reserve(controlFlow.numBlocks());
    for (size_t index = 0; index < controlFlow.numBlocks(); ++index) {
      blocks.push_back(controlFlow.block(index));
    }
    if (variables.loop != nullptr || !variables.variables.empty()) {
      std::vector<std::pair<uint64_t, size_t>> labels;
      std::optional<size_t> fallback;
      const auto width =
          mlir::cast<mlir::IntegerType>(target.getType()).getWidth();
      for (size_t index = 0; index < cases.size(); ++index) {
        if (cases[index].isDefault) {
          fallback = index;
        }
        for (auto label : cases[index].labels) {
          if (width < 64U && (label >> width) != 0U) {
            throw std::runtime_error(
                "Qiskit switch label does not fit the target type");
          }
          labels.emplace_back(label, index);
        }
      }
      std::ranges::sort(labels);
      const auto compare = [&](uint64_t label,
                               mlir::arith::CmpIPredicate predicate) {
        auto constant = mlir::arith::ConstantOp::create(
            builder, builder.getIntegerAttr(target.getType(),
                                            static_cast<int64_t>(label)));
        return mlir::arith::CmpIOp::create(builder, predicate, target, constant)
            .getResult();
      };
      const auto matches = [&](auto&& self, size_t begin,
                               size_t end) -> mlir::Value {
        if (begin == end) {
          return builder.boolConstant(false);
        }
        if (end - begin == 1U) {
          return compare(labels[begin].first, mlir::arith::CmpIPredicate::eq);
        }
        const auto middle = begin + (end - begin) / 2U;
        auto left = self(self, begin, middle);
        auto right = self(self, middle, end);
        return mlir::arith::OrIOp::create(builder, left, right).getResult();
      };
      const auto emitCases = [&](auto&& self, size_t begin,
                                 size_t end) -> void {
        if (begin == end) {
          return;
        }
        if (end - begin == 1U) {
          translateBlock(*blocks[labels[begin].second], localParameters);
          return;
        }
        const auto middle = begin + (end - begin) / 2U;
        variables.conditional(
            builder,
            compare(labels[middle].first, mlir::arith::CmpIPredicate::ult),
            [&] { self(self, begin, middle); },
            [&] { self(self, middle, end); });
      };
      variables.conditional(
          builder, matches(matches, 0U, labels.size()),
          [&] { emitCases(emitCases, 0U, labels.size()); },
          [&] {
            if (fallback) {
              translateBlock(*blocks[*fallback], localParameters);
            }
          });
      return;
    }
    llvm::SmallVector<int64_t> labels;
    llvm::SmallVector<std::function<void()>> ownedBodies;
    std::optional<size_t> defaultBlock;
    for (size_t caseIndex = 0; caseIndex < cases.size(); ++caseIndex) {
      if (cases[caseIndex].isDefault) {
        defaultBlock = caseIndex;
      }
      for (const auto label : cases[caseIndex].labels) {
        labels.push_back(static_cast<int64_t>(label));
        ownedBodies.emplace_back([&, caseIndex] {
          translateBlock(*blocks[caseIndex], localParameters);
        });
      }
    }
    llvm::SmallVector<llvm::function_ref<void()>> bodies;
    bodies.reserve(ownedBodies.size());
    for (auto& body : ownedBodies) {
      bodies.emplace_back(body);
    }
    std::function<void()> ownedDefault = [&] {
      if (defaultBlock) {
        translateBlock(*blocks[*defaultBlock], localParameters);
      }
    };
    const llvm::function_ref<void()> defaultBody(ownedDefault);
    auto index = mlir::arith::IndexCastUIOp::create(
        builder, builder.getIndexType(), target);
    builder.scfIndexSwitch(index, labels, bodies, defaultBody);
    return;
  }
  }
}

void translateCircuit(mlir::qc::QCProgramBuilder& builder,
                      const CircuitReader& circuit,
                      const llvm::ArrayRef<uint32_t> qubitMap,
                      const llvm::ArrayRef<uint32_t> clbitMap,
                      const llvm::ArrayRef<uint32_t> rootQubitMap,
                      const llvm::ArrayRef<uint32_t> rootClbitMap,
                      const llvm::ArrayRef<mlir::Value> allQubits,
                      const llvm::ArrayRef<ClassicalBitRef> classicalBits,
                      const LocalParameters& localParameters,
                      const GlobalParameters& globalParameters,
                      GateImportState& gateState, const size_t definitionDepth,
                      const size_t controlFlowDepth,
                      ImportedVariables& variables, const bool gateDefinition) {
  const auto circuitVariables = circuit.variables();
  if (gateDefinition && !circuitVariables.empty()) {
    throw std::runtime_error(
        "Qiskit Gate definitions must not contain classical variables");
  }
  // importCircuit checks the root registers; captured blocks use bit maps.
  if (definitionDepth != 0U && controlFlowDepth == 0U) {
    static_cast<void>(validateRegisterLayout(circuitRegisters(circuit, true),
                                             circuit.numQubits(), "quantum"));
    static_cast<void>(validateRegisterLayout(circuitRegisters(circuit, false),
                                             circuit.numClbits(), "classical"));
  }
  std::vector<std::string> declared;
  for (const auto& variable : circuitVariables) {
    if (variable.input) {
      throw std::runtime_error(
          "Qiskit external runtime input variables are not supported; use an "
          "initialized local variable");
    }
    auto found = variables.variables.find(variable.identity);
    auto type = expressionType(builder, variable.type, variable.width);
    if (variable.captured) {
      if (found == variables.variables.end() ||
          found->second.value.getType() != type) {
        throw std::runtime_error(
            "Qiskit circuit has an invalid capture from its enclosing circuit");
      }
    } else {
      if (found != variables.variables.end()) {
        throw std::runtime_error(
            "Qiskit variable is declared more than once in an enclosing scope");
      }
      // Definite initialization rejects reads until a store. The initial loop
      // state still needs a representable, unobservable scalar placeholder.
      variables.variables.try_emplace(
          variable.identity, ImportedVariables::Entry{
                                 .value = mlir::arith::ConstantOp::create(
                                     builder, type, builder.getZeroAttr(type)),
                             });
      declared.push_back(variable.identity);
    }
  }
  llvm::scope_exit scope([&] {
    for (const auto& identity : declared) {
      variables.variables.erase(identity);
    }
  });
  const auto phase = circuit.globalPhase();
  if (const auto* number = phase.getNumber();
      number == nullptr || number->value != 0.0) {
    builder.gphase(
        parameterValue(builder, phase, localParameters, globalParameters));
  }
  const auto getQubit = [&](const uint32_t local) {
    if (local >= qubitMap.size() || qubitMap[local] >= allQubits.size()) {
      throw std::runtime_error(
          "Qiskit instruction references an invalid mapped qubit");
    }
    return qubitValue(builder, allQubits, qubitMap[local]);
  };
  const auto getClbit = [&](const uint32_t local) {
    if (local >= clbitMap.size() || clbitMap[local] >= classicalBits.size()) {
      throw std::runtime_error(
          "Qiskit instruction references an invalid mapped classical bit");
    }
    return clbitMap[local];
  };
  const auto translateDefinition = [&](const size_t index,
                                       const Instruction& instruction) {
    if (definitionDepth >= MAX_DEFINITION_DEPTH) {
      throw std::runtime_error(
          "Qiskit instruction definitions exceed the nesting limit of 64");
    }
    auto definition = circuit.definition(index);
    llvm::SmallVector<uint32_t> definitionQubits;
    definitionQubits.reserve(instruction.qubits.size());
    for (const auto qubit : instruction.qubits) {
      if (qubit >= qubitMap.size()) {
        throw std::runtime_error(
            "Qiskit instruction definition references an invalid qubit");
      }
      definitionQubits.push_back(qubitMap[qubit]);
    }
    llvm::SmallVector<uint32_t> definitionClbits;
    definitionClbits.reserve(instruction.clbits.size());
    for (const auto clbit : instruction.clbits) {
      definitionClbits.push_back(getClbit(clbit));
    }
    translateCircuit(builder, *definition, definitionQubits, definitionClbits,
                     definitionQubits, definitionClbits, allQubits,
                     classicalBits, localParameters, globalParameters,
                     gateState, definitionDepth + 1U, controlFlowDepth,
                     variables);
  };
  const auto translateGate = [&](size_t index, const Instruction& instruction) {
    if (definitionDepth >= MAX_DEFINITION_DEPTH) {
      throw std::runtime_error(
          "Qiskit instruction definitions exceed the nesting limit of 64");
    }
    const auto identity = circuit.definitionIdentity(index);
    auto known = gateState.gates.find(identity);
    if (known == gateState.gates.end()) {
      auto definition = circuit.definition(index);
      if (definition->numClbits() != 0U) {
        throw std::runtime_error(
            "Qiskit Gate definitions must not contain classical bits");
      }
      auto definitionParameters = definition->parameters();
      llvm::SmallVector<mlir::Type> argumentTypes(definitionParameters.size(),
                                                  builder.getF64Type());
      argumentTypes.append(definition->numQubits(),
                           mlir::qc::QubitType::get(builder.getContext()));
      const auto symbol = gateState.uniqueName(instruction.name);
      auto function = builder.createUnitaryFunction(
          symbol, argumentTypes, [&](mlir::ValueRange arguments) {
            LocalParameters formalParameters;
            for (const auto [parameterIndex, parameter] :
                 llvm::enumerate(definitionParameters)) {
              const auto* symbol = parameter.getSymbol();
              if (symbol == nullptr || symbol->name.empty() ||
                  !formalParameters
                       .try_emplace(
                           symbol->name,
                           ScopedParameter{arguments[parameterIndex], symbol})
                       .second) {
                throw std::runtime_error(
                    "Qiskit Gate definition has invalid formal parameters");
              }
            }
            llvm::SmallVector<mlir::Value> definitionQubits(
                arguments.drop_front(definitionParameters.size()));
            llvm::SmallVector<uint32_t> definitionQubitMap(
                definitionQubits.size());
            std::iota(definitionQubitMap.begin(), definitionQubitMap.end(), 0U);
            ImportedVariables gateVariables;
            translateCircuit(builder, *definition, definitionQubitMap, {},
                             definitionQubitMap, {}, definitionQubits, {},
                             formalParameters, {}, gateState,
                             definitionDepth + 1U, controlFlowDepth,
                             gateVariables, /*gateDefinition=*/true);
          });
      const auto name = builder.getStringAttr(instruction.name);
      if (symbol != instruction.name) {
        function->setAttr(
            mlir::mqt::MQTDialect::SourceNameAttrHelper::getNameStr(), name);
      }
      known = gateState.gates
                  .try_emplace(identity, gateState.internGate(function, name),
                               std::move(definitionParameters))
                  .first;
    }

    auto& [function, definitionParameters] = known->second;
    const auto qubits = llvm::map_to_vector(instruction.qubits, getQubit);
    auto operands =
        llvm::map_to_vector(definitionParameters, [&](const auto& parameter) {
          auto value = parameterValue(builder, parameter, localParameters,
                                      globalParameters);
          return mlir::mqt::variantToValue(builder, builder.getLoc(), value);
        });
    emitModifiedOperation(
        builder, instruction, qubits,
        modifiedQubitArity(instruction, function.getNumArguments() -
                                            definitionParameters.size()),
        localParameters, globalParameters,
        [&](mlir::ValueRange targetArguments) {
          llvm::append_range(operands, targetArguments);
          builder.call(function, operands);
        });
  };

  const auto instructionCount = circuit.numInstructions();
  const auto numQubits = circuit.numQubits();
  const auto numClbits = circuit.numClbits();
  for (size_t index = 0; index < instructionCount; ++index) {
    if (!variables.reachable) {
      break;
    }
    auto instruction = circuit.instruction(index, gateState.native);
    validateInstruction(instruction, numQubits, numClbits, gateDefinition,
                        gateState.native);
    switch (instruction.kind) {
    case OperationKind::Gate:
      // A compound standard gate (CU) expands during logical import. Native
      // submission must retain the device instruction and its relative phase.
      if (gateState.native && !instruction.qubits.empty() &&
          (!instruction.standardGate ||
           mlir::qc::getStandardGateDescriptor(instruction.standardGate->gate)
               .operationName.empty())) {
        llvm::SmallVector<mlir::Value> operands;
        for (const auto& parameter : instruction.parameters) {
          operands.push_back(mlir::mqt::variantToValue(
              builder, builder.getLoc(),
              parameterValue(builder, parameter, localParameters,
                             globalParameters)));
        }
        llvm::append_range(operands,
                           llvm::map_range(instruction.qubits, getQubit));
        auto function =
            gateState.opaqueGate(builder, instruction.name, operands);
        mlir::func::CallOp::create(builder, builder.getLoc(), function,
                                   operands);
      } else if (instruction.permutation) {
        const auto& pattern = *instruction.permutation;
        auto cached = gateState.permutations.find_as(llvm::ArrayRef(pattern));
        if (cached == gateState.permutations.end()) {
          cached = gateState.permutations
                       .try_emplace(llvm::SmallVector<uint32_t, 0>(
                           pattern.begin(), pattern.end()))
                       .first;
        }
        auto& function = cached->second;
        if (!function) {
          const auto name = gateState.uniqueName("permutation");
          llvm::SmallVector<mlir::Type> types(
              pattern.size(), mlir::qc::QubitType::get(builder.getContext()));
          function = builder.createUnitaryFunction(
              name, types, [&](mlir::ValueRange targets) {
                // Place each requested input at its output position. Track
                // inverse positions so a cycle takes linear time to lower.
                llvm::SmallVector<uint32_t> inputs(pattern.size());
                std::iota(inputs.begin(), inputs.end(), 0U);
                auto positions = inputs;
                for (size_t output = 0; output < pattern.size(); ++output) {
                  const auto source = positions[pattern[output]];
                  if (source == output) {
                    continue;
                  }
                  builder.swap(targets[output], targets[source]);
                  positions[inputs[output]] = source;
                  positions[inputs[source]] = static_cast<uint32_t>(output);
                  std::swap(inputs[output], inputs[source]);
                }
              });
        }
        const auto operands = llvm::map_to_vector(instruction.qubits, getQubit);
        emitModifiedOperation(
            builder, instruction, operands,
            modifiedQubitArity(instruction, pattern.size()), localParameters,
            globalParameters,
            [&](mlir::ValueRange targets) { builder.call(function, targets); });
      } else if (instruction.standardGate) {
        const auto qubits = llvm::map_to_vector(instruction.qubits, getQubit);
        const auto parameters = llvm::map_to_vector(
            instruction.parameters, [&](const auto& parameter) {
              return parameterValue(builder, parameter, localParameters,
                                    globalParameters);
            });
        if (instruction.modifiers.empty()) {
          emitStandardGate(builder, instruction, qubits, parameters);
        } else {
          emitModifiedGate(builder, instruction, qubits, parameters,
                           localParameters, globalParameters);
        }
      } else {
        translateGate(index, instruction);
      }
      break;
    case OperationKind::Barrier: {
      llvm::SmallVector<mlir::Value> operands;
      for (const auto qubit : instruction.qubits) {
        operands.push_back(getQubit(qubit));
      }
      const auto label = instruction.barrierLabel
                             ? builder.getStringAttr(*instruction.barrierLabel)
                             : mlir::StringAttr{};
      mlir::qc::BarrierOp::create(builder, operands, label);
      break;
    }
    case OperationKind::Measure: {
      const auto& destination = classicalBits[getClbit(instruction.clbits[0])];
      builder.measure(getQubit(instruction.qubits[0]), destination.storage,
                      destination.index);
      break;
    }
    case OperationKind::Reset:
      builder.reset(getQubit(instruction.qubits[0]));
      break;
    case OperationKind::Unitary: {
      auto operands = llvm::map_to_vector(instruction.qubits, getQubit);
      const auto arity = denseUnitaryArity(instruction);
      auto targets = std::span{operands}.subspan(arity.controls);
      std::ranges::reverse(targets);
      const auto dimension = static_cast<int64_t>(uint64_t{1} << arity.targets);
      const auto type = mlir::RankedTensorType::get(
          {dimension, dimension}, mlir::ComplexType::get(builder.getF64Type()));
      const auto values = circuit.unitary(index, instruction);
      const auto matrix = mlir::DenseElementsAttr::get(
          type, llvm::ArrayRef<std::complex<double>>(values));
      emitModifiedOperation(builder, instruction, operands, arity,
                            localParameters, globalParameters,
                            [&](mlir::ValueRange targetArguments) {
                              builder.unitary(targetArguments, matrix);
                            });
    } break;
    case OperationKind::Store: {
      const auto assignment = circuit.store(index);
      validateStore(assignment, circuit.numClbits());
      emitStore(builder, assignment, classicalBits, clbitMap, variables);
      break;
    }
    case OperationKind::ControlFlow: {
      const auto controlFlow = circuit.controlFlow(index);
      translateControlFlow(builder, *controlFlow, allQubits, classicalBits,
                           rootQubitMap, rootClbitMap, localParameters,
                           globalParameters, gateState, definitionDepth,
                           controlFlowDepth, variables);
      break;
    }
    case OperationKind::Delay: {
      const auto& delay = *instruction.delay;
      mlir::Attribute duration;
      if (const auto* ticks = std::get_if<uint64_t>(&delay.value)) {
        duration = builder.getIntegerAttr(builder.getIntegerType(64, false),
                                          llvm::APInt(64, *ticks));
      } else {
        duration = builder.getF64FloatAttr(std::get<double>(delay.value));
      }
      mlir::qc::DelayOp::create(builder, getQubit(instruction.qubits.front()),
                                duration, delay.unit);
      break;
    }
    case OperationKind::Unknown:
      translateDefinition(index, instruction);
      break;
    }
  }
}

namespace {
struct ExpansionSummary {
  size_t operations = 0U;
  size_t definitionDepth = 0U;
  size_t controlFlowDepth = 0U;
};

struct ExpansionCountState {
  bool native = false;
  struct Definition {
    uint32_t qubits = 0;
    uint32_t clbits = 0;
    // A definition without a summary is still on the recursion stack.
    std::optional<ExpansionSummary> summary;
    bool materialized = false;
  };
  llvm::DenseMap<uintptr_t, Definition> definitions;
  size_t materializedDefinitionOperations = 0U;
};
} // namespace

static void addExpandedOperations(size_t& total, const size_t additional) {
  if (additional > MAX_EXPANDED_OPERATIONS - total) {
    throw std::runtime_error(
        "Qiskit instruction expansion exceeds 10000000 operations");
  }
  total += additional;
}

[[nodiscard]] static size_t repeatedOperations(const size_t operations,
                                               const size_t repetitions) {
  if (repetitions != 0U && operations > MAX_EXPANDED_OPERATIONS / repetitions) {
    throw std::runtime_error(
        "Qiskit instruction expansion exceeds 10000000 operations");
  }
  return operations * repetitions;
}

[[nodiscard]] static ExpansionSummary
expansionSummary(const CircuitReader& circuit, ExpansionCountState& state,
                 const size_t definitionDepth = 0U,
                 const size_t controlFlowDepth = 0U) {
  ExpansionSummary result;
  const auto instructionCount = circuit.numInstructions();
  addExpandedOperations(result.operations, instructionCount);
  for (size_t index = 0; index < instructionCount; ++index) {
    const auto kind = circuit.instructionKind(index);
    // Native import never expands definitions. Only control flow can grow.
    if (kind == OperationKind::Unknown && !state.native) {
      const auto instruction = circuit.instruction(index);
      const bool customGate = instruction.kind == OperationKind::Gate &&
                              !instruction.standardGate &&
                              !instruction.permutation;
      if (!customGate && instruction.kind != OperationKind::Unknown) {
        continue;
      }
      if (instruction.kind == OperationKind::Unknown &&
          !instruction.modifiers.empty()) {
        throw std::runtime_error(
            "Qiskit circuit import does not support modifiers on custom "
            "instructions");
      }
      const auto identity = circuit.definitionIdentity(index);
      auto [entry, inserted] = state.definitions.try_emplace(identity);
      if (!inserted && !entry->second.summary) {
        throw std::runtime_error(
            "Qiskit instruction definitions contain a cycle");
      }
      if (definitionDepth >= MAX_DEFINITION_DEPTH) {
        throw std::runtime_error(
            "Qiskit instruction definitions exceed the nesting limit of 64");
      }
      std::unique_ptr<CircuitReader> definition;
      if (inserted) {
        definition = circuit.definition(index);
        entry->second.qubits = definition->numQubits();
        entry->second.clbits = definition->numClbits();
      }
      const auto controls = customGate ? modifierControlCount(instruction) : 0U;
      if (entry->second.qubits + controls != instruction.qubits.size() ||
          entry->second.clbits != instruction.clbits.size()) {
        throw std::runtime_error("Qiskit instruction '" + instruction.name +
                                 "' does not match its definition arity");
      }
      if (customGate && instruction.name.empty()) {
        throw std::runtime_error("Qiskit Gate has an empty name");
      }
      if (inserted) {
        const auto summary = expansionSummary(
            *definition, state, definitionDepth + 1U, controlFlowDepth);
        // Recursion may have grown the map.
        entry = state.definitions.find(identity);
        entry->second.summary = summary;
      }
      const auto& definitionSummary = *entry->second.summary;
      if (definitionSummary.definitionDepth >=
          MAX_DEFINITION_DEPTH - definitionDepth) {
        throw std::runtime_error(
            "Qiskit instruction definitions exceed the nesting limit of 64");
      }
      result.definitionDepth = std::max(result.definitionDepth,
                                        definitionSummary.definitionDepth + 1U);
      if (definitionSummary.controlFlowDepth >
          MAX_CONTROL_FLOW_DEPTH - controlFlowDepth) {
        throw std::runtime_error(
            "Qiskit control flow exceeds the nesting limit of 64");
      }
      result.controlFlowDepth =
          std::max(result.controlFlowDepth, definitionSummary.controlFlowDepth);
      if (customGate) {
        if (!std::exchange(entry->second.materialized, true)) {
          addExpandedOperations(state.materializedDefinitionOperations,
                                definitionSummary.operations);
        }
      } else {
        addExpandedOperations(result.operations, definitionSummary.operations);
      }
      continue;
    }
    if (kind != OperationKind::ControlFlow) {
      continue;
    }
    if (controlFlowDepth >= MAX_CONTROL_FLOW_DEPTH) {
      throw std::runtime_error(
          "Qiskit control flow exceeds the nesting limit of 64");
    }
    const auto controlFlow = circuit.controlFlow(index);
    size_t repetitions = 1U;
    if (controlFlow->kind() == ControlFlowKind::For) {
      const auto loop = controlFlow->loop();
      if (!loop.isRange) {
        repetitions = loop.values.size();
      }
    }
    const auto cases = controlFlow->kind() == ControlFlowKind::Switch
                           ? controlFlow->switchCases()
                           : std::vector<SwitchCase>{};
    for (size_t blockIndex = 0; blockIndex < controlFlow->numBlocks();
         ++blockIndex) {
      const auto blockSummary =
          expansionSummary(*controlFlow->block(blockIndex), state,
                           definitionDepth, controlFlowDepth + 1U);
      result.definitionDepth =
          std::max(result.definitionDepth, blockSummary.definitionDepth);
      result.controlFlowDepth =
          std::max(result.controlFlowDepth, blockSummary.controlFlowDepth + 1U);
      addExpandedOperations(
          result.operations,
          repeatedOperations(
              blockSummary.operations + 4U,
              cases.empty()
                  ? repetitions
                  : std::max(size_t{1}, cases.at(blockIndex).labels.size())));
    }
  }
  return result;
}

static void validateExpression(const Expression& expression,
                               const uint32_t rootClbits) {
  if ((expression.type == ClassicalType::Bool && expression.width != 1U) ||
      (expression.type == ClassicalType::Uint && expression.width == 0U) ||
      (expression.type == ClassicalType::Float && expression.width != 64U)) {
    throw std::runtime_error(
        "Qiskit classical expression has an invalid type width");
  }
  const auto requireOperand = [&](const std::unique_ptr<Expression>& operand) {
    if (!operand) {
      throw std::runtime_error(
          "Qiskit classical expression has a missing operand");
    }
    validateExpression(*operand, rootClbits);
  };
  const auto sameType = [](const Expression& first, const Expression& second) {
    return first.type == second.type && first.width == second.width;
  };
  const auto hasType = [](const Expression& value, const ClassicalType type) {
    return value.type == type;
  };
  const auto requireCompatible = [](const bool compatible) {
    if (!compatible) {
      throw std::runtime_error(
          "Qiskit classical expression has incompatible operator and operand "
          "types");
    }
  };
  switch (expression.kind) {
  case ExpressionKind::Variable:
    if (expression.variable.empty()) {
      throw std::runtime_error("Qiskit variable reference has no identity");
    }
    return;
  case ExpressionKind::Value:
    if (expression.type == ClassicalType::Uint &&
        expression.uintValue.getActiveBits() > expression.width) {
      throw std::runtime_error(
          "Qiskit Uint literal does not fit its declared width");
    }
    return;
  case ExpressionKind::ClassicalBit:
    if (expression.type != ClassicalType::Bool || expression.width != 1U ||
        expression.bit >= rootClbits) {
      throw std::runtime_error(
          "Qiskit classical-bit expression has an invalid reference");
    }
    return;
  case ExpressionKind::ClassicalRegister: {
    if (expression.type != ClassicalType::Uint || expression.reg.bits.empty() ||
        expression.width < expression.reg.bits.size()) {
      throw std::runtime_error(
          "Qiskit classical-register expression has an invalid type");
    }
    llvm::DenseSet<uint32_t> seen;
    for (const auto bit : expression.reg.bits) {
      if (bit >= rootClbits || !seen.insert(bit).second) {
        throw std::runtime_error(
            "Qiskit classical-register expression has an invalid bit");
      }
    }
    return;
  }
  case ExpressionKind::Unary: {
    requireOperand(expression.left);
    const auto& operand = *expression.left;
    switch (expression.unaryOperation) {
    case UnaryOperation::BitNot:
      requireCompatible((hasType(operand, ClassicalType::Bool) ||
                         hasType(operand, ClassicalType::Uint)) &&
                        sameType(expression, operand));
      return;
    case UnaryOperation::LogicNot:
      requireCompatible(hasType(expression, ClassicalType::Bool) &&
                        hasType(operand, ClassicalType::Bool));
      return;
    case UnaryOperation::Negate:
      requireCompatible(hasType(expression, ClassicalType::Float) &&
                        hasType(operand, ClassicalType::Float));
      return;
    }
    return;
  }
  case ExpressionKind::Cast:
    requireOperand(expression.left);
    return;
  case ExpressionKind::Binary: {
    requireOperand(expression.left);
    requireOperand(expression.right);
    const auto& left = *expression.left;
    const auto& right = *expression.right;
    switch (expression.binaryOperation) {
    case BinaryOperation::BitAnd:
    case BinaryOperation::BitOr:
    case BinaryOperation::BitXor:
      requireCompatible(sameType(left, right) && sameType(expression, left) &&
                        (hasType(left, ClassicalType::Bool) ||
                         hasType(left, ClassicalType::Uint)));
      return;
    case BinaryOperation::LogicAnd:
    case BinaryOperation::LogicOr:
      requireCompatible(hasType(expression, ClassicalType::Bool) &&
                        hasType(left, ClassicalType::Bool) &&
                        hasType(right, ClassicalType::Bool));
      return;
    case BinaryOperation::Equal:
    case BinaryOperation::NotEqual:
      requireCompatible(hasType(expression, ClassicalType::Bool) &&
                        sameType(left, right));
      return;
    case BinaryOperation::Less:
    case BinaryOperation::LessEqual:
    case BinaryOperation::Greater:
    case BinaryOperation::GreaterEqual:
      requireCompatible(hasType(expression, ClassicalType::Bool) &&
                        sameType(left, right) &&
                        (hasType(left, ClassicalType::Uint) ||
                         hasType(left, ClassicalType::Float)));
      return;
    case BinaryOperation::ShiftLeft:
    case BinaryOperation::ShiftRight:
      requireCompatible(hasType(left, ClassicalType::Uint) &&
                        hasType(right, ClassicalType::Uint) &&
                        sameType(expression, left));
      return;
    case BinaryOperation::Add:
    case BinaryOperation::Subtract:
    case BinaryOperation::Multiply:
    case BinaryOperation::Divide:
      requireCompatible(sameType(left, right) && sameType(expression, left) &&
                        (hasType(left, ClassicalType::Uint) ||
                         hasType(left, ClassicalType::Float)));
      return;
    }
    return;
  }
  case ExpressionKind::Index:
    requireOperand(expression.left);
    requireOperand(expression.right);
    requireCompatible(hasType(expression, ClassicalType::Bool) &&
                      hasType(*expression.left, ClassicalType::Uint) &&
                      hasType(*expression.right, ClassicalType::Uint));
    return;
  }
}

static void validateTarget(const ClassicalTarget& target,
                           const uint32_t rootClbits) {
  switch (target.kind) {
  case ClassicalTargetKind::ClassicalBit:
    if (target.bit >= rootClbits) {
      throw std::runtime_error(
          "Qiskit control flow references an invalid classical bit");
    }
    return;
  case ClassicalTargetKind::ClassicalRegister:
    if (target.reg.bits.empty()) {
      throw std::runtime_error("Qiskit classical registers must not be empty");
    }
    for (const auto bit : target.reg.bits) {
      if (bit >= rootClbits) {
        throw std::runtime_error(
            "Qiskit control flow references an invalid classical bit");
      }
    }
    return;
  case ClassicalTargetKind::Expression:
    if (!target.expression) {
      throw std::runtime_error(
          "Qiskit control flow contains an empty classical expression");
    }
    validateExpression(*target.expression, rootClbits);
    return;
  }
}

static void validateCondition(const ClassicalTarget& condition,
                              const uint32_t rootClbits) {
  validateTarget(condition, rootClbits);
  if (condition.kind == ClassicalTargetKind::Expression &&
      condition.expression->type != ClassicalType::Bool) {
    throw std::runtime_error(
        "Qiskit control-flow condition expression must have Boolean type");
  }
}

static void validateLoop(const Loop& loop, ParameterIdentities& names) {
  if (loop.isRange) {
    const auto count = rangeLength(loop);
    if (loop.parameter && count != 0) {
      requireExactLoopParameter(loop.start);
      requireExactLoopParameter(loop.step > 0 ? loop.stop - 1 : loop.stop + 1);
    }
  } else if (loop.parameter) {
    for (const auto value : loop.values) {
      requireExactLoopParameter(value);
    }
  }
  if (!loop.parameter) {
    return;
  }
  const auto* symbol = loop.parameter->getSymbol();
  if (symbol == nullptr || symbol->name.empty()) {
    throw std::runtime_error(
        "Qiskit for-loop parameter has invalid symbol metadata");
  }
  const auto [known, inserted] =
      names.try_emplace(symbol->name, symbol->identity);
  if (!inserted && known->second != symbol->identity) {
    // Registers carry no input ID.
    throw std::runtime_error(
        known->second ? "Qiskit circuit contains distinct parameters with the "
                        "same name"
                      : "Qiskit circuit requires unique parameter and register "
                        "names");
  }
}

static void validateSwitch(const std::vector<SwitchCase>& cases,
                           const size_t blockCount,
                           const ClassicalTarget& target,
                           const uint32_t rootClbits) {
  if (cases.size() != blockCount) {
    throw std::runtime_error(
        "Qiskit switch case metadata does not match its blocks");
  }
  auto hasDefault = false;
  for (const auto& switchCase : cases) {
    if (switchCase.isDefault && std::exchange(hasDefault, true)) {
      throw std::runtime_error("Qiskit switch has more than one default case");
    }
    for (const auto label : switchCase.labels) {
      if (label > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error("Qiskit switch label cannot be represented "
                                 "safely by scf.index_switch");
      }
    }
  }
  validateTarget(target, rootClbits);
  if ((target.kind == ClassicalTargetKind::ClassicalRegister &&
       target.reg.bits.size() > 64U) ||
      (target.kind == ClassicalTargetKind::Expression &&
       target.expression->width > 64U)) {
    throw std::runtime_error("Qiskit switch targets support at most 64 bits");
  }
  if (target.kind == ClassicalTargetKind::Expression &&
      target.expression->type == ClassicalType::Float) {
    throw std::runtime_error("Qiskit switch targets must be Boolean or Uint");
  }
}

static void validateStore(const ClassicalAssignment& assignment,
                          const uint32_t clbits) {
  if (!assignment.value) {
    throw std::runtime_error("Qiskit Store has no rvalue");
  }
  validateTarget(assignment.target, clbits);
  validateExpression(*assignment.value, clbits);
  switch (assignment.target.kind) {
  case ClassicalTargetKind::ClassicalBit:
    if (assignment.value->type != ClassicalType::Bool) {
      throw std::runtime_error("Qiskit Clbit Store requires a Boolean rvalue");
    }
    return;
  case ClassicalTargetKind::ClassicalRegister:
    if (assignment.value->type != ClassicalType::Uint ||
        assignment.value->width != assignment.target.reg.bits.size()) {
      throw std::runtime_error(
          "Qiskit register Store requires a matching Uint rvalue");
    }
    return;
  case ClassicalTargetKind::Expression: {
    const auto* target = assignment.target.expression.get();
    if (target != nullptr && target->kind == ExpressionKind::Variable) {
      if (target->type != assignment.value->type ||
          target->width != assignment.value->width) {
        throw std::runtime_error(
            "Qiskit variable Store requires a matching rvalue type");
      }
      return;
    }
    if (target == nullptr || target->kind != ExpressionKind::Index ||
        target->left == nullptr || target->right == nullptr ||
        target->left->kind != ExpressionKind::ClassicalRegister ||
        target->left->type != ClassicalType::Uint ||
        target->left->width != target->left->reg.bits.size() ||
        target->right->type != ClassicalType::Uint ||
        assignment.value->type != ClassicalType::Bool) {
      throw std::runtime_error(
          "Qiskit Store supports only register-index lvalues");
    }
    return;
  }
  }
}

/// Check one decoded instruction. Translation checks nested definitions and
/// control-flow blocks when it reaches them.
static void validateInstruction(const Instruction& instruction,
                                size_t numQubits, size_t numClbits,
                                bool gateDefinition, bool native) {
  for (const auto qubit : instruction.qubits) {
    if (qubit >= numQubits) {
      throw std::runtime_error(
          "Qiskit instruction references an invalid qubit");
    }
  }
  for (const auto clbit : instruction.clbits) {
    if (clbit >= numClbits) {
      throw std::runtime_error(
          "Qiskit instruction references an invalid classical bit");
    }
  }
  for (const auto& modifier : instruction.modifiers) {
    if (modifier.kind == GateModifierKind::Power) {
      const auto* number = modifier.exponent.getNumber();
      if (number == nullptr || !std::isfinite(number->value)) {
        throw std::runtime_error(
            "Qiskit Gate power must have a finite numeric exponent");
      }
    }
  }
  if (gateDefinition && instruction.kind != OperationKind::Gate &&
      instruction.kind != OperationKind::Unitary) {
    throw std::runtime_error(
        "Qiskit Gate definitions may contain only Gate and "
        "unitary operations");
  }
  if (native &&
      (instruction.kind == OperationKind::Unknown ||
       (!instruction.modifiers.empty() &&
        (!instruction.standardGate ||
         !llvm::all_of(instruction.modifiers, [](const GateModifier& modifier) {
           return modifier.kind == GateModifierKind::Control;
         }))))) {
    throw std::runtime_error("Native import requires concrete gates; lower "
                             "annotated operations and instructions first");
  }
  if (native && instruction.kind == OperationKind::Gate &&
      !instruction.qubits.empty()) {
    if (!instruction.clbits.empty()) {
      throw std::runtime_error("Opaque gates cannot have classical operands");
    }
    return;
  }
  switch (instruction.kind) {
  case OperationKind::Gate:
    if (instruction.permutation) {
      const auto& pattern = *instruction.permutation;
      static_cast<void>(modifiedQubitArity(instruction, pattern.size()));
      if (!instruction.clbits.empty() || !instruction.parameters.empty()) {
        throw std::runtime_error("Qiskit permutation has an invalid arity");
      }
      llvm::SmallBitVector seen(pattern.size());
      for (const auto input : pattern) {
        if (input >= pattern.size() || seen[input]) {
          throw std::runtime_error("Qiskit permutation must be a bijection");
        }
        seen[input] = true;
      }
      return;
    }
    if (const auto arity = gateArity(instruction)) {
      if (instruction.qubits.size() !=
              arity->first + modifierControlCount(instruction) ||
          instruction.parameters.size() != arity->second) {
        throw std::runtime_error("Qiskit instruction '" + instruction.name +
                                 "' has an unsupported operand arity");
      }
    }
    return;
  case OperationKind::Unknown:
    if (!instruction.modifiers.empty()) {
      throw std::runtime_error("Qiskit circuit import does not support "
                               "modifiers on custom instructions");
    }
    return;
  case OperationKind::Barrier:
    if (!instruction.parameters.empty() || !instruction.clbits.empty()) {
      throw std::runtime_error("Qiskit barrier has an invalid operand arity");
    }
    return;
  case OperationKind::Measure:
    requireArity(instruction, 1U, 0U);
    if (instruction.clbits.size() != 1U) {
      throw std::runtime_error(
          "Qiskit measurement has an invalid classical destination");
    }
    return;
  case OperationKind::Reset:
    requireArity(instruction, 1U, 0U);
    if (!instruction.clbits.empty()) {
      throw std::runtime_error("Qiskit reset has an invalid operand arity");
    }
    return;
  case OperationKind::Unitary:
    static_cast<void>(denseUnitaryArity(instruction));
    return;
  case OperationKind::Store:
    if (!instruction.qubits.empty() || !instruction.clbits.empty() ||
        !instruction.parameters.empty() || !instruction.modifiers.empty()) {
      throw std::runtime_error("Qiskit Store has an invalid operand arity");
    }
    return;
  case OperationKind::ControlFlow:
    return;
  case OperationKind::Delay:
    requireArity(instruction, 1, 0);
    return;
  }
}

/// Source dispatch can add SCF nesting even when the source circuit is shallow.
static void validateGeneratedControlFlow(mlir::Operation* operation,
                                         size_t depth = 0U) {
  if (llvm::isa<mlir::scf::IfOp, mlir::scf::ForOp, mlir::scf::WhileOp,
                mlir::scf::IndexSwitchOp>(operation) &&
      ++depth > MAX_CONTROL_FLOW_DEPTH) {
    throw std::runtime_error(
        "Qiskit generated control flow exceeds the nesting limit of 64");
  }
  for (auto& region : operation->getRegions()) {
    for (auto& block : region) {
      for (auto& nested : block) {
        validateGeneratedControlFlow(&nested, depth);
      }
    }
  }
}

mlir::QCProgram importCircuit(const nb::handle circuit, const bool native,
                              const bool ignoreLayout) {
  auto translation = selectTranslation();
  auto view = translation->openCircuit(circuit);
  const auto freeParameters = view->parameters();
  ParameterIdentities parameterNames;
  ParameterGroupRegistry parameterGroups;
  for (const auto& parameter : freeParameters) {
    const auto* symbol = parameter.getSymbol();
    if (symbol == nullptr || symbol->name.empty()) {
      throw std::runtime_error(
          "Qiskit circuit returned an invalid free parameter");
    }
    if (!parameterNames.try_emplace(symbol->name, symbol->identity).second) {
      throw std::runtime_error(
          "Qiskit circuit contains distinct parameters with the same name");
    }
    if (symbol->group) {
      const auto& group = *symbol->group;
      if (group.index >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(
            "Qiskit parameter-vector index cannot be represented by MLIR");
      }
      parameterGroups.add(group);
    }
  }

  {
    ExpansionCountState expansion;
    expansion.native = native;
    auto expanded = expansionSummary(*view, expansion);
    addExpandedOperations(expanded.operations,
                          expansion.materializedDefinitionOperations);
  }
  const auto quantumRegisters = circuitRegisters(*view, true);
  const auto classicalRegisters = circuitRegisters(*view, false);
  for (const auto& reg :
       llvm::concat<const Register>(quantumRegisters, classicalRegisters)) {
    if (!parameterNames.try_emplace(reg.name, std::nullopt).second) {
      throw std::runtime_error(
          "Qiskit circuit requires unique parameter and register names");
    }
  }
  const auto looseQubits =
      validateRegisterLayout(quantumRegisters, view->numQubits(), "quantum");
  const auto looseClbits = validateRegisterLayout(
      classicalRegisters, view->numClbits(), "classical");

  auto context = mlir::createCompilerContext();
  const auto layout = ignoreLayout ? std::nullopt : view->layout();
  mlir::qc::QCProgramBuilder builder(context.get());
  builder.initialize();
  auto function = llvm::cast<mlir::func::FuncOp>(
      builder.getInsertionBlock()->getParentOp());
  llvm::SmallVector<mlir::DictionaryAttr> parameterAttributes;
  parameterAttributes.reserve(freeParameters.size());
  for (const auto& parameter : freeParameters) {
    const auto* symbol = parameter.getSymbol();
    llvm::SmallVector<mlir::NamedAttribute> argumentAttributes{
        builder.getNamedAttr(
            mlir::mqt::MQTDialect::InputNameAttrHelper::getNameStr(),
            builder.getStringAttr(symbol->name)),
    };
    if (symbol->identity) {
      argumentAttributes.push_back(builder.getNamedAttr(
          mlir::mqt::MQTDialect::InputIdAttrHelper::getNameStr(),
          builder.getIntegerAttr(builder.getIntegerType(128),
                                 llvm::APInt(128, *symbol->identity, 16))));
    }
    if (symbol->group) {
      argumentAttributes.push_back(builder.getNamedAttr(
          mlir::mqt::MQTDialect::ParameterGroupAttrHelper::getNameStr(),
          parameterGroupAttribute(builder, *symbol->group)));
    }
    parameterAttributes.push_back(
        builder.getDictionaryAttr(argumentAttributes));
  }
  if (failed(function.insertArguments(
          llvm::SmallVector<unsigned>(freeParameters.size(), 0U),
          llvm::SmallVector<mlir::Type>(freeParameters.size(),
                                        builder.getF64Type()),
          parameterAttributes,
          llvm::SmallVector<mlir::Location>(freeParameters.size(),
                                            builder.getLoc())))) {
    throw std::runtime_error(
        "failed to create compiler inputs for Qiskit parameters");
  }
  GlobalParameters globalParameters;
  for (auto [index, parameter] : llvm::enumerate(freeParameters)) {
    const auto* symbol = parameter.getSymbol();
    globalParameters[symbol->name] = {function.getArgument(index), symbol};
  }

  llvm::SmallVector<mlir::Value> qubits;
  qubits.reserve(view->numQubits());
  if (native) {
    // Translation creates each referenced static qubit on first use.
    qubits.resize(view->numQubits());
  } else {
    if (looseQubits != 0U) {
      const auto loose =
          builder.allocQubitRegister(static_cast<int64_t>(looseQubits));
      llvm::append_range(qubits, loose.qubits);
    }
    for (const auto& reg : quantumRegisters) {
      const auto allocated = builder.allocQubitRegister(
          static_cast<int64_t>(reg.bits.size()), reg.name);
      llvm::append_range(qubits, allocated.qubits);
    }
  }

  llvm::SmallVector<ClassicalBitRef> classicalBits;
  llvm::SmallVector<mlir::Value> classicalStorage;
  classicalBits.reserve(view->numClbits());
  const auto allocateClassical = [&](const uint32_t size,
                                     const std::string_view name) {
    auto storage =
        builder.allocClassicalBitRegister(static_cast<int64_t>(size), name);
    classicalStorage.push_back(storage);
    for (uint32_t index = 0U; index < size; ++index) {
      classicalBits.push_back(
          {.storage = storage, .index = static_cast<int64_t>(index)});
    }
  };
  if (looseClbits != 0U) {
    allocateClassical(looseClbits, "");
  }
  for (const auto& reg : classicalRegisters) {
    allocateClassical(static_cast<uint32_t>(reg.bits.size()), reg.name);
  }

  std::vector<uint32_t> qubitMap(view->numQubits());
  std::vector<uint32_t> clbitMap(view->numClbits());
  std::iota(qubitMap.begin(), qubitMap.end(), 0U);
  std::iota(clbitMap.begin(), clbitMap.end(), 0U);
  ImportedVariables variables;
  GateImportState gateState;
  gateState.native = native;
  gateState.parameterNames = std::move(parameterNames);
  gateState.functionNames.insert(function.getName());
  translateCircuit(builder, *view, qubitMap, clbitMap, qubitMap, clbitMap,
                   qubits, classicalBits, {}, globalParameters, gateState, 0U,
                   0U, variables);

  auto moduleOp = builder.finalize(classicalStorage);
  if (layout) {
    (*moduleOp)->setAttr(mlir::mqt::kLayoutAttr, layout->toAttr(context.get()));
  }
  validateGeneratedControlFlow(moduleOp->getOperation());
  return mlir::QCProgram::fromBuiltModule(std::move(context),
                                          std::move(moduleOp));
}

} // namespace mqt::bindings::qiskit
