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

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace llvm {
class SourceMgr;
} // namespace llvm

namespace mlir::openqasm::frontend {

/// Builtin floating constants reserved by the source language.
[[nodiscard]] std::optional<double> getBuiltinConstant(llvm::StringRef name);
/// Whether the whole spelling is an identifier that can be declared.
[[nodiscard]] bool isValidIdentifier(llvm::StringRef name);

using ExpressionId = uint32_t;
using BitVectorExpressionId = uint32_t;
using RegisterId = uint32_t;
using ScalarId = uint32_t;
using ArrayId = uint32_t;
using ConditionId = uint32_t;
using StatementId = uint32_t;
using SubroutineCallId = uint32_t;

struct SourceLocation {
  std::string filename = "<input>";
  uint32_t line = 1;
  uint32_t column = 1;
  struct IncludeFrame {
    std::string filename;
    uint32_t line = 1;
    uint32_t column = 1;
  };
  /// Include sites from the immediate parent through the main source.
  std::vector<IncludeFrame> includeStack;
};

struct Diagnostic {
  SourceLocation location;
  std::string message;
};

enum class GatePolicy : uint8_t {
  Strict,
  MQTCompatibility,
};

struct AnalysisResult;
struct ParseResult;

class ParsedProgram {
public:
  ParsedProgram(ParsedProgram&&) noexcept;
  ParsedProgram& operator=(ParsedProgram&&) noexcept;
  ~ParsedProgram();

  ParsedProgram(const ParsedProgram&) = delete;
  ParsedProgram& operator=(const ParsedProgram&) = delete;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;

  explicit ParsedProgram(std::unique_ptr<Impl> implementation);

  friend ParseResult parseOpenQASM(llvm::StringRef source);
  friend ParseResult parseOpenQASM(llvm::SourceMgr& sourceMgr);
  friend AnalysisResult analyzeOpenQASM(const ParsedProgram& program,
                                        GatePolicy gatePolicy);
};

struct ParseResult {
  std::unique_ptr<ParsedProgram> program;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] explicit operator bool() const { return program != nullptr; }
};

enum class ScalarType : uint8_t {
  Bool,
  Int,
  Uint,
  Float,
  Angle,
};

enum class ExpressionKind : uint8_t {
  Constant,
  Call,
  GateParameter,
  Variable,
  ArrayLoad,
  ArraySize,
  Cast,
  BitVectorCast,
  Condition,
  BitNot,
  BitAnd,
  BitOr,
  BitXor,
  ShiftLeft,
  ShiftRight,
  Negate,
  ArcCos,
  ArcSin,
  ArcTan,
  Ceiling,
  Sin,
  Cos,
  Floor,
  Tan,
  Exp,
  Log,
  Sqrt,
  PopCount,
  Add,
  Subtract,
  Multiply,
  Divide,
  Modulo,
  Power,
};

struct ScalarExpression {
  ExpressionKind kind = ExpressionKind::Constant;
  ScalarType type = ScalarType::Float;
  std::variant<bool, int64_t, uint64_t, double> constant = 0.0;
  uint32_t parameter = 0;
  ScalarId variable = 0;
  ArrayId array = 0;
  uint32_t arraySizeQuery = 0;
  std::vector<ExpressionId> indices{};
  ExpressionId lhs = 0;
  ExpressionId rhs = 0;
  BitVectorExpressionId bitVector = 0;
  /// Zero denotes the default 64-bit machine integer type.
  unsigned integerWidth = 0;
  ConditionId condition = 0;
  SubroutineCallId call = 0;
};

enum class BitVectorExpressionKind : uint8_t {
  Call,
  ScalarCast,
  Constant,
  Register,
  Not,
  And,
  Or,
  Xor,
  ShiftLeft,
  ShiftRight,
  RotateLeft,
  RotateRight,
};

struct BitReference {
  RegisterId reg = 0;
  uint64_t index = 0;
  std::optional<ExpressionId> dynamicIndex;
  /// Semantic analysis proved bounds for this nonconstant index.
  bool provenInBounds = false;
};

struct BitVectorExpression {
  BitVectorExpressionKind kind = BitVectorExpressionKind::Register;
  uint64_t width = 0;
  llvm::APInt constant = llvm::APInt(1, 0);
  RegisterId reg = 0;
  BitVectorExpressionId operand = 0;
  BitVectorExpressionId rhs = 0;
  ExpressionId distance = 0;
  ExpressionId scalar = 0;
  /// Empty for a whole-register read; otherwise in selection order.
  std::vector<BitReference> selection;
  SubroutineCallId call = 0;
};

struct ScalarDeclaration {
  ScalarType type = ScalarType::Int;
  unsigned integerWidth = 0;
  std::string name;
  SourceLocation location;
};

struct ArrayDeclaration {
  ScalarType type = ScalarType::Int;
  unsigned elementWidth = 0;
  std::vector<int64_t> shape;
  std::string name;
  SourceLocation location;
  bool borrowed = false;
  bool readonly = false;
};

enum class RegisterKind : uint8_t {
  Qubit,
  Bit,
};

struct RegisterDeclaration {
  RegisterKind kind = RegisterKind::Qubit;
  std::string name;
  uint64_t width = 0;
  bool isScalar = false;
  SourceLocation location;
  bool zeroInitialize = false;
};

enum class QubitReferenceKind : uint8_t {
  Register,
  GateArgument,
  Hardware,
};

struct QubitReference {
  QubitReferenceKind kind = QubitReferenceKind::Register;
  uint32_t symbol = 0;
  uint64_t index = 0;
  /// A nonconstant register index proven safe by semantic analysis.
  std::optional<ExpressionId> provenIndex;

  bool operator==(const QubitReference&) const = default;
};

enum class ComparisonKind : uint8_t {
  Equal,
  NotEqual,
  Less,
  LessEqual,
  Greater,
  GreaterEqual,
};

enum class ConditionKind : uint8_t {
  Literal,
  Scalar,
  Bit,
  Measurement,
  Not,
  And,
  Or,
  BitVectorComparison,
  Comparison,
};

struct ConditionExpression {
  ConditionKind kind = ConditionKind::Literal;
  SourceLocation location;
  bool literal = false;
  ScalarId scalar = 0;
  BitReference bit;
  QubitReference measurement;
  ConditionId lhs = 0;
  ConditionId rhs = 0;
  BitVectorExpressionId bitVectorComparisonLhs = 0;
  BitVectorExpressionId bitVectorComparisonRhs = 0;
  ExpressionId comparisonLhs = 0;
  ExpressionId comparisonRhs = 0;
  ComparisonKind comparison = ComparisonKind::Equal;
};

enum class ModifierKind : uint8_t {
  Inv,
  Ctrl,
  NegCtrl,
  Pow,
};

struct GateModifier {
  ModifierKind kind = ModifierKind::Inv;
  std::optional<ExpressionId> operand;
};

struct GateCatalogEntry;
using GateId = uint32_t;
/// A process-lifetime catalog entry or an index into TypedProgram::gates.
using GateCallee = std::variant<const GateCatalogEntry*, GateId>;

struct GateApplication {
  GateCallee callee;
  std::vector<ExpressionId> parameters;
  std::vector<QubitReference> qubits;
  std::vector<GateModifier> modifiers;
};

struct GateDefinition {
  bool opaque = false;
  std::string name;
  size_t parameterCount = 0;
  size_t qubitCount = 0;
  std::vector<StatementId> body;
  SourceLocation location;
};

/// Inclusive bounds of a runtime-sized range in one array dimension.
struct ArrayRange {
  std::optional<ExpressionId> start;
  std::optional<ExpressionId> stop;
  ExpressionId step = 0;
};

struct ArraySizeQuery {
  ArrayRange range;
  int64_t extent = 0;
  /// Used when extent is dynamic (-1).
  ArrayId array = 0;
  uint32_t dimension = 0;
};

/// A scalar index (size -2), fixed range, or runtime range (size -1).
struct ArraySelection {
  ExpressionId offset = 0;
  int64_t size = -2;
  int64_t stride = 1;
  std::optional<ArrayRange> runtime;

  [[nodiscard]] bool isScalar() const { return size == -2; }
};

struct ArrayCopySource {
  ArrayId array = 0;
  std::vector<ArraySelection> indices;
};

struct SubroutineArrayType {
  bool readonly = false;
  /// A #dim signature has the given rank and dynamic (-1) extents.
  std::vector<int64_t> shape;
};

struct SubroutineType {
  bool bitVector = false;
  bool scalarBit = false;
  ScalarType scalar = ScalarType::Int;
  unsigned width = 0;
  std::optional<SubroutineArrayType> array;
};

struct SubroutineParameter {
  SubroutineType type;
  /// ArrayId for a reference, RegisterId for a bit value, otherwise ScalarId.
  uint32_t symbol = 0;
};

struct SubroutineDefinition {
  std::string name;
  std::vector<SubroutineParameter> parameters;
  std::optional<SubroutineType> result;
  std::vector<StatementId> body;
  SourceLocation location;
};

struct SubroutineArgument {
  bool bitVector = false;
  /// ExpressionId, or BitVectorExpressionId for a bit value.
  uint32_t value = 0;
  std::optional<ArrayCopySource> array;
};

struct SubroutineCall {
  uint32_t callee = 0;
  std::vector<SubroutineArgument> arguments;
  SourceLocation location;
};

struct SubroutineCallStatement {
  SubroutineCallId call = 0;
};

struct ReturnStatement {
  std::optional<SubroutineArgument> value;
};

struct DeclarationStatement {
  RegisterId reg = 0;
};

struct ScalarDeclarationStatement {
  ScalarId scalar = 0;
  std::optional<ExpressionId> initializer;
  std::optional<ConditionId> conditionInitializer;
};

struct ScalarAssignmentStatement {
  ScalarId scalar = 0;
  std::optional<ExpressionId> value;
  std::optional<ConditionId> condition;
};

struct BitAssignmentStatement {
  BitReference target;
  ConditionId value = 0;
};

struct ArrayDeclarationStatement {
  ArrayId array = 0;
  std::vector<ExpressionId> initializer;
};

struct ArrayAssignmentStatement {
  ArrayId array = 0;
  std::vector<ExpressionId> indices;
  ExpressionId value = 0;
  std::optional<ExpressionId> compoundLhs;
};

struct ArrayCopyStatement {
  /// Multiple sources concatenate along the first retained dimension.
  std::vector<ArrayCopySource> sources;
  ArrayId target = 0;
  std::vector<ArraySelection> targetIndices;
};

struct BitVectorAssignmentStatement {
  RegisterId target = 0;
  BitVectorExpressionId value = 0;
  /// Empty for a whole-register write; otherwise in selection order.
  std::vector<BitReference> selection;
};

struct MeasurementStatement {
  std::vector<BitReference> targets;
  std::vector<QubitReference> qubits;
};

struct ResetStatement {
  std::vector<QubitReference> qubits;
};

struct DelayStatement {
  QubitReference qubit;
  std::variant<uint64_t, double> duration;
  std::string unit;
};

struct BarrierStatement {
  std::vector<QubitReference> qubits;
};

struct IfStatement {
  ConditionId condition = 0;
  std::vector<StatementId> thenStatements;
  std::vector<StatementId> elseStatements;
};

struct ForStatement {
  ScalarId inductionVariable = 0;
  std::optional<ArrayCopySource> iterable;
  ExpressionId start = 0;
  ExpressionId step = 0;
  ExpressionId stop = 0;
  /// Whether the inclusive range has a positive constant step and all range
  /// arithmetic is proven to fit the frontend's signed 64-bit index model.
  bool provenPositiveRange = false;
  std::vector<StatementId> body;
};

struct BreakStatement {};
struct ContinueStatement {};

struct WhileStatement {
  ConditionId condition = 0;
  std::vector<StatementId> body;
};

struct SwitchCase {
  std::vector<int64_t> labels;
  std::vector<StatementId> body;
};

struct SwitchStatement {
  ExpressionId control = 0;
  std::vector<SwitchCase> cases;
  std::vector<StatementId> defaultStatements;
};

using StatementData = std::variant<
    DeclarationStatement, ScalarDeclarationStatement, ArrayDeclarationStatement,
    ArrayAssignmentStatement, ArrayCopyStatement, ScalarAssignmentStatement,
    BitAssignmentStatement, BitVectorAssignmentStatement, GateApplication,
    MeasurementStatement, ResetStatement, DelayStatement, BarrierStatement,
    IfStatement, ForStatement, WhileStatement, SwitchStatement, BreakStatement,
    ContinueStatement, SubroutineCallStatement, ReturnStatement>;

struct Statement {
  StatementData data;
  SourceLocation location;
};

enum class OutputKind : uint8_t {
  Scalar,
  BitRegister,
};

struct ProgramOutput {
  OutputKind kind = OutputKind::Scalar;
  uint32_t symbol = 0;
};

struct TypedProgram {
  bool openQASM2 = false;
  bool stdGatesIncluded = false;
  bool qelib1Included = false;
  std::vector<ScalarExpression> expressions;
  std::vector<BitVectorExpression> bitVectorExpressions;
  std::vector<ConditionExpression> conditions;
  std::vector<ScalarDeclaration> scalars;
  std::vector<ScalarId> inputs;
  std::vector<ArrayDeclaration> arrays;
  std::vector<ArraySizeQuery> arraySizeQueries;
  std::vector<RegisterDeclaration> registers;
  std::vector<GateDefinition> gates;
  std::vector<SubroutineDefinition> subroutines;
  std::vector<SubroutineCall> calls;
  std::vector<Statement> statements;
  std::vector<StatementId> body;
  std::vector<ProgramOutput> outputs;
};

struct AnalysisResult {
  std::unique_ptr<TypedProgram> program;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] explicit operator bool() const { return program != nullptr; }
};

[[nodiscard]] ParseResult parseOpenQASM(llvm::SourceMgr& sourceMgr);

[[nodiscard]] ParseResult parseOpenQASM(llvm::StringRef source);

[[nodiscard]] AnalysisResult
analyzeOpenQASM(const ParsedProgram& program,
                GatePolicy gatePolicy = GatePolicy::MQTCompatibility);

[[nodiscard]] AnalysisResult
analyzeOpenQASM(llvm::SourceMgr& sourceMgr,
                GatePolicy gatePolicy = GatePolicy::MQTCompatibility);

[[nodiscard]] AnalysisResult
analyzeOpenQASM(llvm::StringRef source,
                GatePolicy gatePolicy = GatePolicy::MQTCompatibility);

} // namespace mlir::openqasm::frontend
