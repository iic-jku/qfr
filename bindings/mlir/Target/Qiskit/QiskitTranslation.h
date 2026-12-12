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

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Utils/DelayUnit.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "nanobind/nanobind.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bindings::qiskit {

namespace nb = nanobind;

enum class OperationKind : uint8_t {
  Gate,
  Barrier,
  Delay,
  Measure,
  Reset,
  Unitary,
  Store,
  ControlFlow,
  Unknown,
};

struct Register {
  std::string name;
  std::vector<uint32_t> bits;
};

struct RegisterReference {
  // Import resolves individual bits, including reordered block operands.
  std::vector<uint32_t> bits;
  // Export creates registers in circuit order, also in nested blocks.
  size_t index = 0;
};

void validateRegisterName(llvm::StringRef name, llvm::StringSet<>& names,
                          std::string_view kind);

/// Validate canonical register membership and return the leading loose bits.
[[nodiscard]] uint32_t
validateRegisterLayout(const std::vector<Register>& registers, uint32_t total,
                       std::string_view kind);

inline constexpr size_t MAX_PARAMETER_EXPRESSION_DEPTH = 64U;
/// Allow expanded synthesis expressions while bounding import and export work.
inline constexpr size_t MAX_PARAMETER_EXPRESSION_NODES = 32768U;
inline constexpr uint64_t MAX_PARAMETER_GROUP_SIZE = 65'536U;

/// Source-level vector metadata for one scalar parameter.
struct ParameterGroup {
  std::string identity;
  std::string name;
  uint64_t index = 0U;
  uint64_t size = 0U;

  [[nodiscard]] bool operator==(const ParameterGroup&) const = default;
};

class ParameterGroupRegistry {
public:
  void add(const ParameterGroup& group);

private:
  llvm::StringMap<ParameterGroup> groups;
  uint64_t totalSize = 0U;
};

enum class UnaryParameterKind : uint8_t {
  Negate,
  Sin,
  Cos,
  Tan,
  ArcSin,
  ArcCos,
  ArcTan,
  Exp,
  Log,
  Abs,
  Conjugate,
};

enum class BinaryParameterKind : uint8_t {
  Add,
  Subtract,
  Multiply,
  Divide,
  Power,
};

/// One normalized scalar parameter-expression tree.
class Parameter {
public:
  struct Number {
    double value;
  };

  struct Symbol {
    std::string name;
    std::optional<ParameterGroup> group;
    /// Hexadecimal input ID.
    ///
    /// String storage keeps expression moves noexcept.
    std::optional<std::string> identity;
  };

  struct Unary {
    UnaryParameterKind operation;
    std::shared_ptr<const Parameter> operand;
  };

  struct Binary {
    BinaryParameterKind operation;
    std::shared_ptr<const Parameter> left;
    std::shared_ptr<const Parameter> right;
  };

  Parameter() = default;

  [[nodiscard]] static Parameter number(const double value) {
    return Parameter(Number{value});
  }

  [[nodiscard]] static Parameter
  symbol(std::string name, std::optional<ParameterGroup> group = std::nullopt,
         std::optional<std::string> identity = std::nullopt) {
    return Parameter(Symbol{
        .name = std::move(name),
        .group = std::move(group),
        .identity = std::move(identity),
    });
  }

  [[nodiscard]] static Parameter unary(const UnaryParameterKind operation,
                                       Parameter operand) {
    return Parameter(Unary{
        .operation = operation,
        .operand = std::make_shared<const Parameter>(std::move(operand)),
    });
  }

  [[nodiscard]] static Parameter binary(const BinaryParameterKind operation,
                                        Parameter left, Parameter right) {
    return Parameter(Binary{
        .operation = operation,
        .left = std::make_shared<const Parameter>(std::move(left)),
        .right = std::make_shared<const Parameter>(std::move(right)),
    });
  }

  [[nodiscard]] const Number* getNumber() const {
    return std::get_if<Number>(&storage_);
  }

  [[nodiscard]] std::optional<double> numericValue() const {
    if (const auto* number = getNumber()) {
      return number->value;
    }
    return std::nullopt;
  }

  [[nodiscard]] const Symbol* getSymbol() const {
    return std::get_if<Symbol>(&storage_);
  }

  [[nodiscard]] const Unary* getUnary() const {
    return std::get_if<Unary>(&storage_);
  }

  [[nodiscard]] const Binary* getBinary() const {
    return std::get_if<Binary>(&storage_);
  }

private:
  using Value = std::variant<Number, Symbol, Unary, Binary>;

  explicit Parameter(Value value) : storage_(std::move(value)) {}

  Value storage_ = Number{0.0};
};

enum class GateModifierKind : uint8_t {
  Control,
  Inverse,
  Power,
};

struct GateModifier {
  GateModifierKind kind = GateModifierKind::Inverse;
  uint32_t numControls = 0;
  Parameter exponent;
};

struct StandardGateMapping {
  constexpr StandardGateMapping() = default;
  constexpr StandardGateMapping(const mlir::qc::StandardGate gate,
                                const uint32_t controls)
      : gate(gate), controls(controls) {}

  mlir::qc::StandardGate gate = mlir::qc::StandardGate::Id;
  uint32_t controls = 0;

  [[nodiscard]] bool operator==(const StandardGateMapping&) const = default;
};

struct DelayDuration {
  std::variant<uint64_t, double> value;
  mlir::mqt::DelayUnit unit;
};

struct Instruction {
  OperationKind kind = OperationKind::Unknown;
  std::string name;
  std::vector<uint32_t> qubits;
  std::vector<uint32_t> clbits;
  std::vector<Parameter> parameters;
  std::vector<GateModifier> modifiers;
  std::optional<StandardGateMapping> standardGate;
  /// Output position i carries input position permutation[i].
  std::optional<std::vector<uint32_t>> permutation = std::nullopt;
  std::optional<std::string> barrierLabel = std::nullopt;
  std::unique_ptr<DelayDuration> delay;
};

enum class ClassicalType : uint8_t {
  Bool,
  Uint,
  Float,
};
enum class ExpressionKind : uint8_t {
  Unary,
  Binary,
  Cast,
  Value,
  Index,
  ClassicalBit,
  ClassicalRegister,
  Variable,
};
enum class BinaryOperation : uint8_t {
  BitAnd,
  BitOr,
  BitXor,
  LogicAnd,
  LogicOr,
  Equal,
  NotEqual,
  Less,
  LessEqual,
  Greater,
  GreaterEqual,
  ShiftLeft,
  ShiftRight,
  Add,
  Subtract,
  Multiply,
  Divide,
};
enum class UnaryOperation : uint8_t {
  BitNot,
  LogicNot,
  Negate,
};

struct ClassicalVariable {
  std::string identity;
  std::string name;
  ClassicalType type = ClassicalType::Bool;
  uint32_t width = 1;
  bool captured = false;
  bool input = false;
};

/// One normalized Qiskit classical-expression tree.
struct Expression {
  ExpressionKind kind = ExpressionKind::Value;
  ClassicalType type = ClassicalType::Bool;
  uint32_t width = 1;
  BinaryOperation binaryOperation = BinaryOperation::Equal;
  UnaryOperation unaryOperation = UnaryOperation::LogicNot;
  bool boolValue = false;
  llvm::APInt uintValue;
  double floatValue = 0.0;
  uint32_t bit = 0;
  RegisterReference reg;
  std::string variable;
  std::unique_ptr<Expression> left;
  std::unique_ptr<Expression> right;
};

enum class ControlFlowKind : uint8_t {
  Box,
  Break,
  Continue,
  For,
  IfElse,
  Switch,
  While,
};

/// Return the execution capability for a structured control-flow instruction.
[[nodiscard]] llvm::StringRef controlFlowCapability(ControlFlowKind kind);

enum class ClassicalTargetKind : uint8_t {
  ClassicalBit,
  ClassicalRegister,
  Expression,
};

struct ClassicalTarget {
  ClassicalTargetKind kind = ClassicalTargetKind::ClassicalBit;
  uint32_t bit = 0;
  RegisterReference reg;
  uint32_t width = 1;
  std::unique_ptr<Expression> expression;
};

struct ClassicalAssignment {
  ClassicalTarget target;
  std::unique_ptr<Expression> value;
};

struct Loop {
  bool isRange = true;
  int64_t start = 0;
  int64_t stop = 0;
  int64_t step = 1;
  std::vector<int64_t> values;
  std::optional<Parameter> parameter;
};

struct SwitchCase {
  bool isDefault = false;
  std::vector<uint64_t> labels;
};

class ControlFlowReader;

class CircuitReader {
public:
  CircuitReader() = default;
  CircuitReader(const CircuitReader&) = delete;
  CircuitReader& operator=(const CircuitReader&) = delete;
  CircuitReader(CircuitReader&&) = delete;
  CircuitReader& operator=(CircuitReader&&) = delete;
  virtual ~CircuitReader() = default;

  [[nodiscard]] virtual uint32_t numQubits() const = 0;
  [[nodiscard]] virtual uint32_t numClbits() const = 0;
  [[nodiscard]] virtual size_t numInstructions() const = 0;
  /// Classify native primitives without decoding their parameters.
  [[nodiscard]] virtual OperationKind instructionKind(size_t index) const = 0;
  [[nodiscard]] virtual size_t numQuantumRegisters() const = 0;
  [[nodiscard]] virtual size_t numClassicalRegisters() const = 0;
  [[nodiscard]] virtual std::vector<ClassicalVariable> variables() const = 0;
  [[nodiscard]] virtual Register quantumRegister(size_t index) const = 0;
  [[nodiscard]] virtual Register classicalRegister(size_t index) const = 0;
  /// Return the circuit's free scalar parameters in a stable order.
  [[nodiscard]] virtual std::vector<Parameter> parameters() const = 0;
  [[nodiscard]] virtual Parameter globalPhase() const = 0;
  [[nodiscard]] virtual std::optional<mlir::mqt::QubitLayout>
  layout() const = 0;
  /// Opaque gates retain their spellings instead of normalizing modifiers.
  [[nodiscard]] virtual Instruction instruction(size_t index,
                                                bool opaque = false) const = 0;
  [[nodiscard]] virtual ClassicalAssignment store(size_t index) const = 0;
  [[nodiscard]] virtual std::vector<std::complex<double>>
  unitary(size_t index, const Instruction& instruction) const = 0;
  [[nodiscard]] virtual std::unique_ptr<ControlFlowReader>
  controlFlow(size_t index) const = 0;
  [[nodiscard]] virtual std::unique_ptr<CircuitReader>
  definition(size_t index) const = 0;
  [[nodiscard]] virtual uintptr_t definitionIdentity(size_t index) const = 0;
};

class ControlFlowReader {
public:
  ControlFlowReader() = default;
  ControlFlowReader(const ControlFlowReader&) = delete;
  ControlFlowReader& operator=(const ControlFlowReader&) = delete;
  ControlFlowReader(ControlFlowReader&&) = delete;
  ControlFlowReader& operator=(ControlFlowReader&&) = delete;
  virtual ~ControlFlowReader() = default;

  [[nodiscard]] virtual ControlFlowKind kind() const = 0;
  [[nodiscard]] virtual size_t numBlocks() const = 0;
  [[nodiscard]] virtual std::unique_ptr<CircuitReader>
  block(size_t index) const = 0;
  [[nodiscard]] virtual std::vector<uint32_t> qubitMap() const = 0;
  [[nodiscard]] virtual std::vector<uint32_t> clbitMap() const = 0;
  [[nodiscard]] virtual ClassicalTarget condition() const = 0;
  [[nodiscard]] virtual Loop loop() const = 0;
  [[nodiscard]] virtual ClassicalTarget switchTarget() const = 0;
  [[nodiscard]] virtual std::vector<SwitchCase> switchCases() const = 0;
};

class CircuitWriter {
public:
  CircuitWriter() = default;
  CircuitWriter(const CircuitWriter&) = delete;
  CircuitWriter& operator=(const CircuitWriter&) = delete;
  CircuitWriter(CircuitWriter&&) = delete;
  CircuitWriter& operator=(CircuitWriter&&) = delete;
  virtual ~CircuitWriter() = default;

  virtual void addQuantumRegister(std::string_view name, uint32_t size) = 0;
  virtual void addClassicalRegister(std::string_view name, uint32_t size) = 0;
  virtual void declareVariable(ClassicalVariable variable) = 0;
  virtual void setGlobalPhase(const Parameter& phase) = 0;
  virtual void setLayout(const mlir::mqt::QubitLayout& layout) = 0;
  virtual void addGate(StandardGateMapping gate,
                       llvm::ArrayRef<uint32_t> qubits,
                       const std::vector<Parameter>& parameters) = 0;
  virtual void addCustomGate(std::string_view name,
                             llvm::ArrayRef<uint32_t> qubits,
                             const std::vector<Parameter>& parameters,
                             const std::vector<GateModifier>& modifiers) = 0;
  virtual void addMeasure(uint32_t qubit, uint32_t clbit) = 0;
  virtual void addReset(uint32_t qubit) = 0;
  virtual void addDelay(uint32_t qubit, const DelayDuration& duration) = 0;
  virtual void addBarrier(llvm::ArrayRef<uint32_t> qubits,
                          const std::optional<std::string>& label) = 0;
  virtual void addStore(ClassicalTarget target,
                        std::unique_ptr<Expression> value) = 0;
  virtual void addUnitary(const std::vector<std::complex<double>>& matrix,
                          llvm::ArrayRef<uint32_t> qubits,
                          uint32_t numControls) = 0;
  virtual void
  addControlFlow(ControlFlowKind kind, ClassicalTarget target, Loop loop,
                 std::vector<SwitchCase> switchCases,
                 std::vector<std::unique_ptr<CircuitWriter>> blocks) = 0;
  /// Create a block sharing this circuit's resources and lexical scope.
  [[nodiscard]] virtual std::unique_ptr<CircuitWriter> createBlock() const = 0;
  /// Return the completed, owned Python QuantumCircuit.
  [[nodiscard]] virtual nb::object finish() = 0;
};

class VersionedTranslation {
public:
  VersionedTranslation() = default;
  VersionedTranslation(const VersionedTranslation&) = delete;
  VersionedTranslation& operator=(const VersionedTranslation&) = delete;
  VersionedTranslation(VersionedTranslation&&) = delete;
  VersionedTranslation& operator=(VersionedTranslation&&) = delete;
  virtual ~VersionedTranslation() = default;

  [[nodiscard]] virtual std::unique_ptr<CircuitReader>
  openCircuit(nb::handle circuit) const = 0;
  [[nodiscard]] virtual bool supportsGate(StandardGateMapping gate) const = 0;
  [[nodiscard]] virtual mlir::CompilerTarget
  importTarget(nb::handle target, nb::handle operationNames,
               const std::optional<std::string>& name, bool strict) const = 0;
  [[nodiscard]] virtual mlir::CompilerTarget::NativeOperations
  importNativeOperations(nb::handle target, nb::handle operationNames,
                         bool strict,
                         std::optional<size_t> nativeWidth) const = 0;
  [[nodiscard]] virtual mlir::PayloadSpecification
  payloadSpecification(nb::handle target) const = 0;
  [[nodiscard]] virtual std::unique_ptr<CircuitWriter>
  createCircuit(uint32_t looseQubits, uint32_t looseClbits,
                const mlir::CompilerTarget* target = nullptr) const = 0;
  virtual void registerNativeGate(std::string_view symbol,
                                  std::string_view name) = 0;
  virtual void
  registerCustomGate(std::string_view symbol, std::string_view name,
                     const std::vector<std::string>& formalParameters,
                     std::unique_ptr<CircuitWriter> definition) = 0;
};

#define MQT_QISKIT_VERSION(minor, minimumPatch, minimum, range)                \
  [[nodiscard]] std::unique_ptr<VersionedTranslation> createQiskit2_##minor();
#include "SupportedVersions.inc"
#undef MQT_QISKIT_VERSION

} // namespace mqt::bindings::qiskit
