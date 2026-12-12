/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/OpenQASM/Detail/OpenQASMSemantics.h"

#include "mqt/Target/OpenQASM/Detail/OpenQASMParser.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"
#include "mqt/Target/OpenQASM/Frontend.h"
#include "mqt/Target/OpenQASM/GateCatalog.h"

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerSpace.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/SourceMgr.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::openqasm::frontend::detail {

bool areDisjoint(StaticArraySlice lhs, StaticArraySlice rhs) {
  const auto last = [](StaticArraySlice slice, int64_t& end) {
    return slice.size > 0 && slice.stride != 0 &&
           slice.stride != std::numeric_limits<int64_t>::min() &&
           !llvm::MulOverflow(slice.size - 1, slice.stride, end) &&
           !llvm::AddOverflow(slice.offset, end, end);
  };
  int64_t leftLast = 0;
  int64_t rightLast = 0;
  if (lhs.offset < 0 || rhs.offset < 0 || !last(lhs, leftLast) ||
      !last(rhs, rightLast)) {
    return false;
  }
  return std::max(lhs.offset, leftLast) < std::min(rhs.offset, rightLast) ||
         std::max(rhs.offset, rightLast) < std::min(lhs.offset, leftLast) ||
         (lhs.offset - rhs.offset) % std::gcd(lhs.stride, rhs.stride) != 0;
}

static SourceLocation sourcePosition(const llvm::SourceMgr& sources,
                                     llvm::SMLoc location);

namespace {

// Classical arrays lower to stack storage; registers do not share this budget.
constexpr uint64_t ARRAY_ELEMENT_LIMIT = 100'000;
constexpr size_t EXPRESSION_DEPTH_LIMIT = 256;
constexpr size_t TYPED_STATEMENT_LIMIT = 100'000'000;
constexpr size_t AFFINE_DISTINCTNESS_COMPARISON_LIMIT = 1'024;
constexpr uint32_t DEFAULT_ANGLE_WIDTH = 52;
constexpr uint32_t MAX_ANGLE_WIDTH = 52;
constexpr double TWO_PI = 2.0 * std::numbers::pi;
constexpr uint64_t TWO_PI_BITS = 0x401921FB54442D18ULL;
constexpr uint64_t TWO_PI_ODD_SIGNIFICAND = 0x3243F6A8885A3ULL;
constexpr uint64_t DOUBLE_FRACTION_MASK = (uint64_t{1} << 52U) - 1U;
constexpr uint64_t DOUBLE_EXPONENT_MASK = 0x7FFU;

static_assert(std::bit_cast<uint64_t>(TWO_PI) == TWO_PI_BITS);

struct FixedAngle {
  uint64_t bits = 0;
  uint32_t bitWidth = DEFAULT_ANGLE_WIDTH;
};

struct Constant {
  ScalarType type = ScalarType::Int;
  unsigned integerWidth = 0;
  std::variant<bool, int64_t, uint64_t, double, FixedAngle> value = int64_t{0};
};

enum class SymbolKind : uint8_t {
  Scalar,
  Array,
  GateLocalScalar,
  Constant,
  Register,
  GateParameter,
  GateQubit,
};

struct Symbol {
  SymbolKind kind = SymbolKind::Scalar;
  ScalarType type = ScalarType::Int;
  uint32_t id = 0;
  std::optional<Constant> constant;
  unsigned integerWidth = 0;
  unsigned angleWidth = 0;
};

} // namespace

[[nodiscard]] static uint64_t angleMask(const uint32_t bitWidth) {
  assert(bitWidth >= 1 && bitWidth <= MAX_ANGLE_WIDTH);
  return (uint64_t{1} << bitWidth) - 1U;
}

[[nodiscard]] static llvm::APInt
roundUnsignedQuotient(const llvm::APInt& numerator,
                      const llvm::APInt& denominator) {
  const auto quotient = numerator.udiv(denominator);
  const auto remainder = numerator.urem(denominator);
  const auto twiceRemainder = remainder.shl(1U);
  const auto roundUp = twiceRemainder.ugt(denominator) ||
                       (twiceRemainder == denominator && quotient[0]);
  return roundUp ? quotient + 1U : quotient;
}

[[nodiscard]] static uint64_t
quantizeAngleMagnitude(const uint64_t significand, const int32_t binaryExponent,
                       const uint32_t bitWidth) {
  constexpr unsigned workingWidth = 128;
  const llvm::APInt modulus(workingWidth, TWO_PI_ODD_SIGNIFICAND);
  const llvm::APInt magnitude(workingWidth, significand);
  llvm::APInt rounded(workingWidth, 0);

  if (binaryExponent >= 0) {
    auto power = llvm::APInt(workingWidth, 2);
    auto factor = llvm::APInt(workingWidth, 1);
    auto exponent = static_cast<uint32_t>(binaryExponent);
    while (exponent != 0) {
      if ((exponent & 1U) != 0) {
        factor = (factor * power).urem(modulus);
      }
      power = (power * power).urem(modulus);
      exponent >>= 1U;
    }
    const auto remainder = (magnitude.urem(modulus) * factor).urem(modulus);
    rounded = roundUnsignedQuotient(remainder.shl(bitWidth), modulus);
  } else {
    const auto scaledExponent = binaryExponent + static_cast<int32_t>(bitWidth);
    if (scaledExponent >= 0) {
      rounded = roundUnsignedQuotient(
          magnitude.shl(static_cast<unsigned>(scaledExponent)), modulus);
    } else {
      const auto denominatorShift = static_cast<unsigned>(-scaledExponent);
      // The numerator has at most 53 bits and the odd denominator has 50.
      // Five more denominator bits put even the largest numerator below half.
      if (denominatorShift >= 5U) {
        return 0;
      }
      rounded = roundUnsignedQuotient(magnitude, modulus.shl(denominatorShift));
    }
  }

  return rounded.trunc(bitWidth).getZExtValue();
}

[[nodiscard]] static std::optional<uint64_t>
quantizeAngle(const double radians, const uint32_t bitWidth) {
  if (bitWidth < 1 || bitWidth > MAX_ANGLE_WIDTH || !std::isfinite(radians)) {
    return std::nullopt;
  }

  const auto representation = std::bit_cast<uint64_t>(radians);
  const auto exponent =
      static_cast<uint32_t>((representation >> 52U) & DOUBLE_EXPONENT_MASK);
  const auto fraction = representation & DOUBLE_FRACTION_MASK;
  if (exponent == 0 && fraction == 0) {
    return 0;
  }

  const auto significand =
      exponent == 0 ? fraction : fraction | (uint64_t{1} << 52U);
  // The binary64 value of 2*π is TWO_PI_ODD_SIGNIFICAND * 2^-47.
  const auto binaryExponent =
      exponent == 0 ? -1027 : static_cast<int32_t>(exponent) - 1028;
  auto result = quantizeAngleMagnitude(significand, binaryExponent, bitWidth);
  if ((representation >> 63U) != 0) {
    result = (uint64_t{0} - result) & angleMask(bitWidth);
  }
  return result;
}

[[nodiscard]] static double angleToRadians(const FixedAngle angle) {
  assert(angle.bitWidth >= 1 && angle.bitWidth <= MAX_ANGLE_WIDTH);
  return static_cast<double>(angle.bits) *
         std::ldexp(TWO_PI, -static_cast<int>(angle.bitWidth));
}

[[nodiscard]] static FixedAngle resizeAngle(const FixedAngle angle,
                                            const uint32_t targetWidth) {
  assert(targetWidth >= 1 && targetWidth <= MAX_ANGLE_WIDTH);
  if (angle.bitWidth == targetWidth) {
    return angle;
  }
  if (angle.bitWidth < targetWidth) {
    return {
        .bits = angle.bits << (targetWidth - angle.bitWidth),
        .bitWidth = targetWidth,
    };
  }

  const auto discardedWidth = angle.bitWidth - targetWidth;
  auto retained = angle.bits >> discardedWidth;
  const auto discarded = angle.bits & ((uint64_t{1} << discardedWidth) - 1U);
  const auto halfway = uint64_t{1} << (discardedWidth - 1U);
  if (discarded > halfway || (discarded == halfway && (retained & 1U) != 0)) {
    ++retained;
  }
  return {.bits = retained & angleMask(targetWidth), .bitWidth = targetWidth};
}

[[nodiscard]] static ScalarType scalarType(const ScalarKind kind) {
  switch (kind) {
  case ScalarKind::Bool:
    return ScalarType::Bool;
  case ScalarKind::Int:
    return ScalarType::Int;
  case ScalarKind::Uint:
    return ScalarType::Uint;
  case ScalarKind::Float:
    return ScalarType::Float;
  case ScalarKind::Angle:
    return ScalarType::Angle;
  }
  llvm_unreachable("unknown syntax scalar kind");
}

[[nodiscard]] static bool isInteger(const ScalarType type) {
  return type == ScalarType::Int || type == ScalarType::Uint;
}

[[nodiscard]] static StringRef scalarTypeName(const ScalarType type) {
  switch (type) {
  case ScalarType::Bool:
    return "bool";
  case ScalarType::Int:
    return "int";
  case ScalarType::Uint:
    return "uint";
  case ScalarType::Float:
    return "float";
  case ScalarType::Angle:
    return "angle";
  }
  llvm_unreachable("unknown scalar type");
}

[[nodiscard]] static bool
belongsToStdGates(const GateAvailability availability) {
  return availability == GateAvailability::StandardLibrary ||
         availability == GateAvailability::StandardLibraryAndQELib1;
}

[[nodiscard]] static bool belongsToQELib1(const GateAvailability availability) {
  return availability == GateAvailability::QELib1 ||
         availability == GateAvailability::StandardLibraryAndQELib1;
}

[[nodiscard]] static double asDouble(const Constant& constant) {
  return std::visit(
      [](const auto value) {
        using T = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_same_v<T, FixedAngle>) {
          return angleToRadians(value);
        } else {
          return static_cast<double>(value);
        }
      },
      constant.value);
}

[[nodiscard]] static std::optional<int64_t> asSigned(const Constant& constant) {
  if (constant.type == ScalarType::Uint) {
    const auto value = std::get<uint64_t>(constant.value);
    if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return std::nullopt;
    }
    return static_cast<int64_t>(value);
  }
  return std::get<int64_t>(constant.value);
}

/// Qiskit emits untyped integer literals in otherwise typed bitwise
/// expressions.
///
/// Accept a nonnegative constant when its value fits the chosen unsigned width.
static bool coerceUnsignedConstant(Constant& constant, unsigned width) {
  if (constant.type != ScalarType::Uint && constant.type != ScalarType::Int) {
    return false;
  }
  if (constant.type == ScalarType::Int &&
      std::get<int64_t>(constant.value) < 0) {
    return false;
  }
  const auto bits =
      constant.type == ScalarType::Uint
          ? std::get<uint64_t>(constant.value)
          : static_cast<uint64_t>(std::get<int64_t>(constant.value));
  if (!llvm::isUIntN(width, bits)) {
    return false;
  }
  constant = {.type = ScalarType::Uint, .integerWidth = width, .value = bits};
  return true;
}

[[nodiscard]] static bool canImplicitlyPromote(const Constant& initializer,
                                               const ScalarType destination) {
  if (initializer.type == destination) {
    return true;
  }
  switch (initializer.type) {
  case ScalarType::Bool:
    return destination == ScalarType::Int || destination == ScalarType::Uint ||
           destination == ScalarType::Float;
  case ScalarType::Int:
    return destination == ScalarType::Float ||
           (destination == ScalarType::Uint &&
            std::get<int64_t>(initializer.value) >= 0);
  case ScalarType::Uint:
    return destination == ScalarType::Float ||
           (destination == ScalarType::Int &&
            std::get<uint64_t>(initializer.value) <=
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
  case ScalarType::Float:
    return destination == ScalarType::Angle;
  case ScalarType::Angle:
    return false;
  }
  llvm_unreachable("unknown scalar type");
}

/// Every narrower unsigned integer fits the language's signed machine integer.
static void promoteIntegerConstant(Constant& value) {
  if (value.type == ScalarType::Uint && value.integerWidth > 0 &&
      value.integerWidth < 64) {
    value.type = ScalarType::Int;
    value.value = static_cast<int64_t>(std::get<uint64_t>(value.value));
  }
}

// The lexer has already checked digits and separators; scalar widths remain
// restricted to 64 bits, but bit-register literals may be wider.
[[nodiscard]] static llvm::APInt parseWideInteger(StringRef spelling) {
  llvm::SmallString<64> digits;
  for (const char digit : spelling) {
    if (digit != '_') {
      digits.push_back(digit);
    }
  }
  StringRef normalized(digits);
  const uint8_t radix = normalized.consume_front_insensitive("0x")   ? 16
                        : normalized.consume_front_insensitive("0o") ? 8
                        : normalized.consume_front_insensitive("0b") ? 2
                                                                     : 10;
  // The constructor avoids the costly full-width multiply in getAsInteger.
  return {static_cast<unsigned>(normalized.size() * 4), normalized, radix};
}

[[nodiscard]] static int compareNumericConstants(Constant lhs, Constant rhs) {
  promoteIntegerConstant(lhs);
  promoteIntegerConstant(rhs);
  if (lhs.type == ScalarType::Float || lhs.type == ScalarType::Angle ||
      rhs.type == ScalarType::Float || rhs.type == ScalarType::Angle) {
    const auto left = asDouble(lhs);
    const auto right = asDouble(rhs);
    if (left < right) {
      return -1;
    }
    return left > right ? 1 : 0;
  }
  if (lhs.type == ScalarType::Uint || rhs.type == ScalarType::Uint) {
    const auto asUnsigned = [](const Constant& constant) {
      if (constant.type == ScalarType::Uint) {
        return std::get<uint64_t>(constant.value);
      }
      return static_cast<uint64_t>(std::get<int64_t>(constant.value));
    };
    const auto left = asUnsigned(lhs);
    const auto right = asUnsigned(rhs);
    if (left < right) {
      return -1;
    }
    return left > right ? 1 : 0;
  }
  const auto left = std::get<int64_t>(lhs.value);
  const auto right = std::get<int64_t>(rhs.value);
  if (left < right) {
    return -1;
  }
  return left > right ? 1 : 0;
}

namespace {

#define MQT_OQ3_TRY_ASSIGN(NAME, EXPRESSION)                                   \
  auto NAME##Result = (EXPRESSION);                                            \
  if (::mlir::failed(NAME##Result)) {                                          \
    return ::mlir::failure();                                                  \
  }                                                                            \
  /* NOLINTNEXTLINE(bugprone-macro-parentheses) */                             \
  auto NAME = std::move(*NAME##Result)

class SemanticAnalyzer {
public:
  SemanticAnalyzer(const SyntaxProgram& syntaxProgram,
                   const llvm::SourceMgr& sourceManager, GatePolicy policy)
      : syntax(syntaxProgram), sources(sourceManager), gatePolicy(policy),
        constantExpressionStatus(syntax.expressions.size(), 0),
        constantValues(syntax.expressions.size()),
        constantTypes(syntax.expressions.size()) {
    // Typed programs mirror the syntax closely; avoid regrowing them.
    program.expressions.reserve(syntax.expressions.size());
    program.statements.reserve(syntax.statements.size());
    enterScope();
  }

  [[nodiscard]] AnalysisResult run() {
    if (failed(analyzeVersion()) || failed(validateExpressionDepth()) ||
        failed(analyzeTopLevelBody()) || failed(finalizeOutputs())) {
      assert(failureDiagnostic.has_value());
      return {
          .program = nullptr,
          .diagnostics = {std::move(*failureDiagnostic)},
      };
    }
    return {
        .program = std::make_unique<TypedProgram>(std::move(program)),
        .diagnostics = {},
    };
  }

private:
  struct AffineForm {
    SmallVector<llvm::DynamicAPInt> coefficients;
    llvm::DynamicAPInt constant{0};
  };

  // One bit per initialized bit-register or classical-array element.
  using BitInitialization = llvm::BitVector;
  struct InitializationState {
    std::vector<std::shared_ptr<BitInitialization>> bits;
    std::vector<bool> scalars;
    std::vector<uint64_t> scalarGenerations;
    bool continuing = false;
  };
  SmallVector<SmallVector<InitializationState>> loopExits;
  bool reachable = true;
  bool activePath = true;

  void mergeExitGenerations(ArrayRef<InitializationState> exits,
                            size_t scalars) {
    for (const auto& exit : exits) {
      for (size_t scalar = 0; scalar < scalars; ++scalar) {
        scalarGenerations[scalar] =
            std::max(scalarGenerations[scalar], exit.scalarGenerations[scalar]);
      }
    }
  }

  void intersectInitialization(const InitializationState& state,
                               size_t registers, size_t scalars) {
    for (size_t reg = 0; reg < registers; ++reg) {
      if (initializedBits[reg] != state.bits[reg]) {
        mutableBitInitialization(reg) &= *state.bits[reg];
      }
    }
    for (size_t scalar = 0; scalar < scalars; ++scalar) {
      initializedScalars[scalar] =
          initializedScalars[scalar] && state.scalars[scalar];
    }
  }

  // The analyzed syntax and source manager are mandatory and outlive this run.
  const SyntaxProgram& syntax;
  const llvm::SourceMgr& sources;
  GatePolicy gatePolicy;
  TypedProgram program;
  struct Scope {
    llvm::StringMap<Symbol> symbols;
    size_t registers;
    size_t scalars;
  };
  SmallVector<Scope> scopes;
  llvm::StringMap<GateId> customGates;
  llvm::StringMap<uint32_t> subroutines_;
  StringRef activeSubroutine_;
  std::vector<std::shared_ptr<BitInitialization>> initializedBits;
  std::vector<bool> initializedScalars;
  std::vector<uint64_t> scalarGenerations;
  std::vector<std::optional<ExpressionId>> affineScalarValues;
  /// Typed IDs remain stable; analysis slots are reused after lexical scope
  /// exit.
  std::vector<size_t> registerStateSlots_;
  std::vector<size_t> scalarStateSlots_;
  std::vector<size_t> arrayStateSlots_;
  // A completed initializer establishes initialization on every later path.
  llvm::BitVector arraysWithInitializers_;
  llvm::DenseMap<ScalarId, unsigned> activeInductions;
  llvm::DenseSet<ScalarId> loopVariantScalars;
  presburger::IntegerPolyhedron affineDomain{
      presburger::PresburgerSpace::getSetSpace()};
  std::vector<ProgramOutput> implicitOutputs;
  std::vector<ProgramOutput> explicitOutputs;
  mutable std::vector<int8_t> constantExpressionStatus;
  mutable std::vector<std::optional<Constant>> constantValues;
  mutable std::vector<std::optional<ScalarType>> constantTypes;
  // Reuse the nodes created while deciding whether sizeof is constant.
  llvm::DenseMap<SyntaxExpressionId, ExpressionId> sizeOfExpressions_;
  std::optional<std::pair<SyntaxExpressionId, ExpressionId>> assignmentLhs_;
  StringRef activeGate_;
  std::set<uint64_t> hardwareQubits;
  uint64_t totalArrayElements = 0;
  std::optional<SyntaxIncludeContextId> currentIncludeContext;
  mutable std::optional<Diagnostic> failureDiagnostic;

  void enterScope() {
    scopes.push_back({
        .symbols = {},
        .registers = initializedBits.size(),
        .scalars = initializedScalars.size(),
    });
  }

  void leaveScope() {
    const auto& scope = scopes.back();
    for (const auto& entry : scope.symbols) {
      const auto& symbol = entry.getValue();
      if (symbol.kind == SymbolKind::Register) {
        registerStateSlots_[symbol.id] = std::numeric_limits<size_t>::max();
      } else if (symbol.kind == SymbolKind::Array) {
        arrayStateSlots_[symbol.id] = std::numeric_limits<size_t>::max();
      } else if (symbol.kind == SymbolKind::Scalar ||
                 symbol.kind == SymbolKind::GateLocalScalar) {
        scalarStateSlots_[symbol.id] = std::numeric_limits<size_t>::max();
      }
    }
    initializedBits.resize(scope.registers);
    initializedScalars.resize(scope.scalars);
    scalarGenerations.resize(scope.scalars);
    affineScalarValues.resize(scope.scalars);
    scopes.pop_back();
  }

  [[nodiscard]] std::optional<ExpressionId>
  affineScalarValue(ScalarId scalar) const {
    if (scalar < scalarStateSlots_.size()) {
      const auto slot = scalarStateSlots_[scalar];
      if (slot < affineScalarValues.size()) {
        return affineScalarValues[slot];
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] SourceLocation getSourceLocation(const SMLoc location) const {
    if (!currentIncludeContext) {
      return sourceLocation(sources, location);
    }
    auto result = sourcePosition(sources, location);
    auto context = currentIncludeContext;
    while (context) {
      const auto& include = syntax.includeContexts.at(*context);
      const auto includeLocation = sourcePosition(sources, include.location);
      result.includeStack.push_back({
          .filename = includeLocation.filename,
          .line = includeLocation.line,
          .column = includeLocation.column,
      });
      context = include.parent;
    }
    return result;
  }

  [[nodiscard]] LogicalResult fail(SourceLocation location,
                                   const Twine& message) const {
    assert(!failureDiagnostic.has_value());
    failureDiagnostic =
        Diagnostic{.location = std::move(location), .message = message.str()};
    return failure();
  }

  [[nodiscard]] LogicalResult fail(const SMLoc location,
                                   const Twine& message) const {
    return fail(getSourceLocation(location), message);
  }

  [[nodiscard]] static llvm::DynamicAPInt
  unsignedCoefficient(const uint64_t value) {
    return llvm::DynamicAPInt(llvm::APInt(65, value));
  }

  [[nodiscard]] static llvm::DynamicAPInt signedMinimum() {
    return llvm::DynamicAPInt(llvm::APInt::getSignedMinValue(64));
  }

  [[nodiscard]] static llvm::DynamicAPInt signedMaximum() {
    return llvm::DynamicAPInt(llvm::APInt::getSignedMaxValue(64));
  }

  [[nodiscard]] AffineForm
  constantAffineForm(const llvm::DynamicAPInt& value) const {
    return {
        .coefficients = SmallVector<llvm::DynamicAPInt>(
            affineDomain.getNumDimVars(), llvm::DynamicAPInt(0)),
        .constant = value,
    };
  }

  [[nodiscard]] static bool isAffineConstant(const AffineForm& form) {
    return llvm::all_of(form.coefficients,
                        [](const auto& value) { return value == 0; });
  }

  [[nodiscard]] static AffineForm addAffineForms(const AffineForm& lhs,
                                                 const AffineForm& rhs) {
    assert(lhs.coefficients.size() == rhs.coefficients.size());
    auto result = lhs;
    for (const auto [index, value] : llvm::enumerate(rhs.coefficients)) {
      result.coefficients[index] += value;
    }
    result.constant += rhs.constant;
    return result;
  }

  [[nodiscard]] static AffineForm negateAffineForm(const AffineForm& form) {
    auto result = form;
    for (auto& coefficient : result.coefficients) {
      coefficient = -coefficient;
    }
    result.constant = -result.constant;
    return result;
  }

  [[nodiscard]] static AffineForm
  scaleAffineForm(const AffineForm& form, const llvm::DynamicAPInt& scale) {
    auto result = form;
    for (auto& coefficient : result.coefficients) {
      coefficient *= scale;
    }
    result.constant *= scale;
    return result;
  }

  [[nodiscard]] static SmallVector<llvm::DynamicAPInt>
  affineConstraint(const AffineForm& form) {
    SmallVector<llvm::DynamicAPInt> result(form.coefficients);
    result.push_back(form.constant);
    return result;
  }

  [[nodiscard]] bool
  domainIsEmptyWithInequality(const AffineForm& inequality) const {
    if (isAffineConstant(inequality)) {
      return inequality.constant < 0 || affineDomain.isIntegerEmpty();
    }
    presburger::IntegerPolyhedron candidate(affineDomain);
    candidate.addInequality(affineConstraint(inequality));
    return candidate.isIntegerEmpty();
  }

  [[nodiscard]] bool
  domainIsEmptyWithEquality(const AffineForm& equality) const {
    if (isAffineConstant(equality)) {
      return equality.constant != 0 || affineDomain.isIntegerEmpty();
    }
    presburger::IntegerPolyhedron candidate(affineDomain);
    candidate.addEquality(affineConstraint(equality));
    return candidate.isIntegerEmpty();
  }

  [[nodiscard]] bool provesLowerBound(const AffineForm& form,
                                      const llvm::DynamicAPInt& lower) const {
    auto counterexample = negateAffineForm(form);
    counterexample.constant += lower - 1;
    return domainIsEmptyWithInequality(counterexample);
  }

  [[nodiscard]] bool provesUpperBound(const AffineForm& form,
                                      const llvm::DynamicAPInt& upper) const {
    auto counterexample = form;
    counterexample.constant -= upper + 1;
    return domainIsEmptyWithInequality(counterexample);
  }

  [[nodiscard]] bool affineFormFitsType(const AffineForm& form,
                                        const ScalarType type) const {
    if (type != ScalarType::Int && type != ScalarType::Uint) {
      return false;
    }
    return provesLowerBound(form, type == ScalarType::Int
                                      ? signedMinimum()
                                      : llvm::DynamicAPInt(0)) &&
           provesUpperBound(form, signedMaximum());
  }

  [[nodiscard]] std::optional<AffineForm>
  buildAffineForm(ExpressionId expression) const {
    // Facts depend on the active scope and induction domains.
    llvm::DenseMap<ExpressionId, std::optional<AffineForm>> cache;
    return buildAffineForm(expression, cache, 0);
  }

  [[nodiscard]] std::optional<AffineForm> buildAffineForm(
      ExpressionId expression,
      llvm::DenseMap<ExpressionId, std::optional<AffineForm>>& cache,
      size_t depth) const {
    if (const auto found = cache.find(expression); found != cache.end()) {
      return found->second;
    }
    if (depth == 256 || cache.size() == 4096) {
      return std::nullopt;
    }
    cache.try_emplace(expression, std::nullopt);
    const auto& value = program.expressions.at(expression);
    if (value.integerWidth != 0 && value.integerWidth != 64) {
      return std::nullopt;
    }
    std::optional<AffineForm> result;
    switch (value.kind) {
    case ExpressionKind::Constant:
      if (value.type == ScalarType::Int) {
        result = constantAffineForm(
            llvm::DynamicAPInt(std::get<int64_t>(value.constant)));
      } else if (value.type == ScalarType::Uint) {
        result = constantAffineForm(
            unsignedCoefficient(std::get<uint64_t>(value.constant)));
      }
      break;
    case ExpressionKind::Variable: {
      if (loopVariantScalars.contains(value.variable)) {
        break;
      }
      const auto induction = activeInductions.find(value.variable);
      if (induction != activeInductions.end()) {
        result = constantAffineForm(llvm::DynamicAPInt(0));
        result->coefficients[induction->second] = llvm::DynamicAPInt(1);
        break;
      }
      if (const auto known = affineScalarValue(value.variable)) {
        result = buildAffineForm(*known, cache, depth + 1);
      }
      break;
    }
    case ExpressionKind::Cast:
      if (isInteger(value.type) &&
          isInteger(program.expressions.at(value.lhs).type)) {
        result = buildAffineForm(value.lhs, cache, depth + 1);
      }
      break;
    case ExpressionKind::Negate:
      if (auto operand = buildAffineForm(value.lhs, cache, depth + 1)) {
        result = negateAffineForm(*operand);
      }
      break;
    case ExpressionKind::Add:
    case ExpressionKind::Subtract: {
      auto lhs = buildAffineForm(value.lhs, cache, depth + 1);
      auto rhs = buildAffineForm(value.rhs, cache, depth + 1);
      if (lhs && rhs) {
        result = addAffineForms(*lhs, value.kind == ExpressionKind::Add
                                          ? *rhs
                                          : negateAffineForm(*rhs));
      }
      break;
    }
    case ExpressionKind::Multiply: {
      auto lhs = buildAffineForm(value.lhs, cache, depth + 1);
      auto rhs = buildAffineForm(value.rhs, cache, depth + 1);
      if (!lhs || !rhs) {
        break;
      }
      if (isAffineConstant(*lhs)) {
        result = scaleAffineForm(*rhs, lhs->constant);
      } else if (isAffineConstant(*rhs)) {
        result = scaleAffineForm(*lhs, rhs->constant);
      }
      break;
    }
    default:
      break;
    }
    if (!result || !affineFormFitsType(*result, value.type)) {
      return std::nullopt;
    }
    cache[expression] = result;
    return result;
  }

  [[nodiscard]] std::optional<ExpressionId>
  expandAffineScalarValues(const ExpressionId expression) {
    const auto value = program.expressions.at(expression);
    switch (value.kind) {
    case ExpressionKind::Constant:
      return expression;
    case ExpressionKind::Variable:
      if (activeInductions.contains(value.variable)) {
        return expression;
      }
      return affineScalarValue(value.variable);
    case ExpressionKind::Cast:
    case ExpressionKind::Negate: {
      auto operand = expandAffineScalarValues(value.lhs);
      if (!operand) {
        return std::nullopt;
      }
      if (*operand == value.lhs) {
        return expression;
      }
      auto expanded = value;
      expanded.lhs = *operand;
      return addExpression(expanded);
    }
    case ExpressionKind::Add:
    case ExpressionKind::Subtract:
    case ExpressionKind::Multiply: {
      auto lhs = expandAffineScalarValues(value.lhs);
      auto rhs = expandAffineScalarValues(value.rhs);
      if (!lhs || !rhs) {
        return std::nullopt;
      }
      if (*lhs == value.lhs && *rhs == value.rhs) {
        return expression;
      }
      auto expanded = value;
      expanded.lhs = *lhs;
      expanded.rhs = *rhs;
      return addExpression(expanded);
    }
    default:
      return std::nullopt;
    }
  }

  [[nodiscard]] bool sameAffineValue(const ExpressionId lhs,
                                     const ExpressionId rhs) const {
    const auto left = buildAffineForm(lhs);
    const auto right = buildAffineForm(rhs);
    return left && right && left->coefficients == right->coefficients &&
           left->constant == right->constant;
  }

  void
  collectLoopMutations(const ArrayRef<SyntaxStatementId> statements,
                       llvm::DenseSet<ScalarId>& mutations,
                       llvm::DenseSet<StringRef>& blockLocalScalars) const {
    const auto collectNested = [&](const ArrayRef<SyntaxStatementId> body,
                                   llvm::DenseSet<StringRef> locals) {
      collectLoopMutations(body, mutations, locals);
    };
    for (const auto statement : statements) {
      const auto& data = syntax.statements[statement].data;
      if (const auto* assignment = std::get_if<SyntaxAssignment>(&data)) {
        if (!assignment->target.index &&
            !blockLocalScalars.contains(assignment->target.identifier)) {
          const auto* symbol = lookup(assignment->target.identifier);
          if (symbol != nullptr && symbol->kind == SymbolKind::Scalar) {
            mutations.insert(symbol->id);
          }
        }
        continue;
      }
      if (const auto* declaration =
              std::get_if<SyntaxScalarDeclaration>(&data)) {
        if (!declaration->isConst) {
          blockLocalScalars.insert(declaration->identifier);
        }
        continue;
      }
      if (const auto* conditional = std::get_if<SyntaxIf>(&data)) {
        collectNested(conditional->thenStatements, blockLocalScalars);
        collectNested(conditional->elseStatements, blockLocalScalars);
        continue;
      }
      if (const auto* loop = std::get_if<SyntaxFor>(&data)) {
        auto locals = blockLocalScalars;
        locals.insert(loop->inductionVariable);
        collectNested(loop->body, std::move(locals));
        continue;
      }
      if (const auto* loop = std::get_if<SyntaxWhile>(&data)) {
        collectNested(loop->body, blockLocalScalars);
        continue;
      }
      if (const auto* switchStatement = std::get_if<SyntaxSwitch>(&data)) {
        for (const auto& switchCase : switchStatement->cases) {
          collectNested(switchCase.body, blockLocalScalars);
        }
        collectNested(switchStatement->defaultStatements, blockLocalScalars);
      }
    }
  }

  [[nodiscard]] bool proveDistinct(const QubitReference& lhs,
                                   const QubitReference& rhs,
                                   size_t& affineComparisons) const {
    if (lhs.kind != rhs.kind) {
      return true;
    }
    if (lhs.kind == QubitReferenceKind::GateArgument) {
      return lhs.symbol != rhs.symbol;
    }
    if (lhs.kind == QubitReferenceKind::Hardware) {
      return lhs.index != rhs.index;
    }
    if (lhs.symbol != rhs.symbol) {
      return true;
    }
    if (!lhs.provenIndex && !rhs.provenIndex) {
      return lhs.index != rhs.index;
    }
    const auto indexForm =
        [&](const QubitReference& reference) -> std::optional<AffineForm> {
      if (reference.provenIndex) {
        return buildAffineForm(*reference.provenIndex);
      }
      return constantAffineForm(unsignedCoefficient(reference.index));
    };
    auto left = indexForm(lhs);
    auto right = indexForm(rhs);
    if (!left || !right) {
      return false;
    }
    const auto difference = addAffineForms(*left, negateAffineForm(*right));
    if (isAffineConstant(difference)) {
      return difference.constant != 0;
    }
    if (affineComparisons >= AFFINE_DISTINCTNESS_COMPARISON_LIMIT) {
      return false;
    }
    ++affineComparisons;
    return domainIsEmptyWithEquality(difference);
  }

  [[nodiscard]] LogicalResult validateExpressionDepth() const {
    std::vector<size_t> depths(syntax.expressions.size(), 1);
    for (const auto [id, expression] : llvm::enumerate(syntax.expressions)) {
      auto depth = size_t{1};
      if (expression.lhs) {
        depth = std::max(depth, depths[*expression.lhs] + 1);
      }
      if (expression.rhs) {
        depth = std::max(depth, depths[*expression.rhs] + 1);
      }
      for (const auto index : expression.additionalIndices) {
        depth = std::max(depth, depths[index] + 1);
      }
      for (const auto argument : expression.arguments) {
        depth = std::max(depth, depths[argument] + 1);
      }
      if (depth > EXPRESSION_DEPTH_LIMIT) {
        return fail(expression.location,
                    Twine("expression depth exceeds the limit of ") +
                        Twine(static_cast<unsigned>(EXPRESSION_DEPTH_LIMIT)));
      }
      depths[id] = depth;
    }
    return success();
  }

  void restoreStatePrefix(
      const std::vector<std::shared_ptr<BitInitialization>>& bitsInitialized,
      const std::vector<bool>& scalarsInitialized,
      const std::vector<uint64_t>& generations) {
    for (size_t reg = 0; reg < bitsInitialized.size(); ++reg) {
      initializedBits[reg] = bitsInitialized[reg];
    }
    for (size_t scalar = 0; scalar < scalarsInitialized.size(); ++scalar) {
      initializedScalars[scalar] = scalarsInitialized[scalar];
      scalarGenerations[scalar] = generations[scalar];
    }
  }

  void restoreAffineScalarValuesPrefix(
      const std::vector<std::optional<ExpressionId>>& values) {
    const auto size = affineScalarValues.size();
    affineScalarValues = values;
    affineScalarValues.resize(size);
  }

  [[nodiscard]] BitInitialization& mutableBitInitialization(size_t reg) {
    if (initializedBits[reg].use_count() != 1) {
      initializedBits[reg] =
          std::make_shared<BitInitialization>(*initializedBits[reg]);
    }
    return *initializedBits[reg];
  }

  void markElementInitialized(size_t slot, size_t index) {
    if (!(*initializedBits[slot])[index]) {
      mutableBitInitialization(slot).set(index);
    }
  }

  [[nodiscard]] FailureOr<std::optional<bool>>
  constantCondition(const SyntaxExpressionId expression) {
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(expression));
    if (!isConstant) {
      return std::optional<bool>{};
    }
    MQT_OQ3_TRY_ASSIGN(value, evaluateConstant(expression));
    if (value.type != ScalarType::Bool) {
      return std::optional<bool>{};
    }
    return std::optional<bool>(std::get<bool>(value.value));
  }

  [[nodiscard]] const Symbol* lookup(StringRef name) const {
    for (const auto& scope : llvm::reverse(scopes)) {
      if (const auto found = scope.symbols.find(name);
          found != scope.symbols.end()) {
        if (!activeSubroutine_.empty() && &scope == &scopes.front() &&
            found->second.kind != SymbolKind::Constant) {
          return nullptr;
        }
        return &found->second;
      }
    }
    return nullptr;
  }

  [[nodiscard]] bool isGateDeclared(const GateCatalogEntry& gate) const {
    return gate.availability == GateAvailability::Language ||
           (belongsToStdGates(gate.availability) && program.stdGatesIncluded) ||
           (belongsToQELib1(gate.availability) && program.qelib1Included) ||
           (program.openQASM2 && gate.name == "CX");
  }

  [[nodiscard]] LogicalResult declare(SMLoc location, StringRef name,
                                      Symbol symbol) {
    const auto* catalog = lookupGate(name);
    const bool catalogNameReserved =
        catalog != nullptr && isGateDeclared(*catalog);
    if (builtinConstant(name) ||
        (scopes.size() == 1 &&
         (customGates.contains(name) || subroutines_.contains(name) ||
          catalogNameReserved))) {
      return fail(location, "identifier '" + name + "' is already declared");
    }
    if (!scopes.back().symbols.insert({name, symbol}).second) {
      return fail(location, "identifier '" + name + "' is already declared");
    }
    return success();
  }

  [[nodiscard]] bool isGateAvailable(const GateCatalogEntry& gate) const {
    return gatePolicy == GatePolicy::MQTCompatibility || isGateDeclared(gate);
  }

  [[nodiscard]] LogicalResult analyzeVersion() {
    if (!syntax.version) {
      return success();
    }
    const auto version = *syntax.version;
    if (version.major == 2) {
      program.openQASM2 = true;
      return success();
    }
    if (version.major == 3) {
      return success();
    }
    return fail(syntax.versionLocation, "Unsupported OpenQASM version " +
                                            std::to_string(version.major) +
                                            "." +
                                            std::to_string(version.minor));
  }

  [[nodiscard]] FailureOr<StatementId> addStatement(SMLoc location,
                                                    StatementData data) {
    return addStatement(
        {.data = std::move(data), .location = getSourceLocation(location)});
  }

  [[nodiscard]] FailureOr<StatementId> addStatement(Statement statement) {
    if (program.statements.size() >= TYPED_STATEMENT_LIMIT) {
      return fail(std::move(statement.location),
                  Twine("typed OpenQASM program exceeds the "
                        "statement limit of ") +
                      Twine(static_cast<unsigned>(TYPED_STATEMENT_LIMIT)));
    }
    const auto id = static_cast<StatementId>(program.statements.size());
    program.statements.push_back(std::move(statement));
    return id;
  }

  [[nodiscard]] ExpressionId addExpression(ScalarExpression expression) {
    const auto id = static_cast<ExpressionId>(program.expressions.size());
    program.expressions.push_back(std::move(expression));
    return id;
  }

  [[nodiscard]] LogicalResult checkRegisterExpansion(uint64_t count,
                                                     SMLoc location) {
    if (count > TYPED_STATEMENT_LIMIT) {
      return fail(location, "register operand expansion exceeds the limit of " +
                                Twine(TYPED_STATEMENT_LIMIT));
    }
    return success();
  }

  [[nodiscard]] BitVectorExpressionId
  addBitVectorExpression(BitVectorExpression expression) {
    const auto id =
        static_cast<BitVectorExpressionId>(program.bitVectorExpressions.size());
    program.bitVectorExpressions.push_back(std::move(expression));
    return id;
  }

  [[nodiscard]] ConditionId addCondition(ConditionExpression condition) {
    const auto id = static_cast<ConditionId>(program.conditions.size());
    program.conditions.push_back(std::move(condition));
    return id;
  }

  [[nodiscard]] ExpressionId addConstant(const Constant& constant) {
    if (constant.type == ScalarType::Angle) {
      return addExpression({
          .kind = ExpressionKind::Constant,
          .type = ScalarType::Angle,
          .constant = angleToRadians(std::get<FixedAngle>(constant.value)),
      });
    }
    return std::visit(
        [&](const auto value) -> ExpressionId {
          using T = std::remove_cvref_t<decltype(value)>;
          if constexpr (std::is_same_v<T, FixedAngle>) {
            llvm_unreachable("fixed angles require angle type");
          } else {
            return addExpression({
                .kind = ExpressionKind::Constant,
                .type = constant.type,
                .constant = value,
                .integerWidth = constant.integerWidth,
            });
          }
        },
        constant.value);
  }

  [[nodiscard]] static bool canImplicitlyConvert(const ScalarType source,
                                                 const ScalarType target) {
    if (source == target) {
      return true;
    }
    switch (source) {
    case ScalarType::Bool:
      return target == ScalarType::Int || target == ScalarType::Uint ||
             target == ScalarType::Float;
    case ScalarType::Int:
    case ScalarType::Uint:
      return target == ScalarType::Int || target == ScalarType::Uint ||
             target == ScalarType::Float || target == ScalarType::Angle;
    case ScalarType::Float:
      return target == ScalarType::Int || target == ScalarType::Uint ||
             target == ScalarType::Angle;
    case ScalarType::Angle:
      return target == ScalarType::Float;
    }
    llvm_unreachable("unknown scalar type");
  }

  [[nodiscard]] FailureOr<ExpressionId>
  castExpression(const ExpressionId expression, const ScalarType target,
                 const SMLoc location, const unsigned width = 0) {
    const auto source = program.expressions[expression].type;
    if (source == target &&
        program.expressions[expression].integerWidth == width) {
      return expression;
    }
    if (!canImplicitlyConvert(source, target)) {
      return fail(location, "expression of type '" + scalarTypeName(source) +
                                "' cannot be implicitly converted to '" +
                                scalarTypeName(target) + "'");
    }
    return addExpression({
        .kind = ExpressionKind::Cast,
        .type = target,
        .lhs = expression,
        .integerWidth = width,
    });
  }

  [[nodiscard]] FailureOr<ExpressionId>
  promoteIntegerExpression(ExpressionId expression, SMLoc location) {
    const auto& value = program.expressions[expression];
    if (isInteger(value.type) && value.integerWidth > 0 &&
        value.integerWidth < 64) {
      if (value.kind == ExpressionKind::Constant) {
        return addConstant({
            .type = ScalarType::Int,
            .value =
                value.type == ScalarType::Uint
                    ? static_cast<int64_t>(std::get<uint64_t>(value.constant))
                    : std::get<int64_t>(value.constant),
        });
      }
      return castExpression(expression, ScalarType::Int, location);
    }
    return expression;
  }

  [[nodiscard]] FailureOr<Constant>
  promoteConstInitializer(const Constant& initializer,
                          const ScalarType destination,
                          const SMLoc location) const {
    if (!canImplicitlyPromote(initializer, destination)) {
      return fail(location, "constant initializer of type '" +
                                scalarTypeName(initializer.type) +
                                "' cannot be implicitly promoted to '" +
                                scalarTypeName(destination) + "'");
    }
    if (initializer.type == destination) {
      return initializer;
    }
    switch (destination) {
    case ScalarType::Bool:
      llvm_unreachable("only bool constants can initialize bool constants");
    case ScalarType::Int:
      if (initializer.type == ScalarType::Bool) {
        return Constant{
            .type = ScalarType::Int,
            .value = static_cast<int64_t>(std::get<bool>(initializer.value)),
        };
      }
      return Constant{
          .type = ScalarType::Int,
          .value = static_cast<int64_t>(std::get<uint64_t>(initializer.value)),
      };
    case ScalarType::Uint:
      if (initializer.type == ScalarType::Bool) {
        return Constant{
            .type = ScalarType::Uint,
            .value = static_cast<uint64_t>(std::get<bool>(initializer.value)),
        };
      }
      return Constant{
          .type = ScalarType::Uint,
          .value = static_cast<uint64_t>(std::get<int64_t>(initializer.value)),
      };
    case ScalarType::Float:
      return Constant{
          .type = ScalarType::Float,
          .value = asDouble(initializer),
      };
    case ScalarType::Angle:
      llvm_unreachable("fixed angle initializers require an explicit width");
    }
    llvm_unreachable("unknown scalar type");
  }

  [[nodiscard]] FailureOr<uint32_t>
  angleWidth(const std::optional<SyntaxExpressionId> size,
             const SMLoc location) {
    if (!size) {
      return DEFAULT_ANGLE_WIDTH;
    }
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(*size));
    if (!isConstant) {
      return fail(location,
                  "angle width must be a constant integer expression");
    }
    MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(*size));
    if (!isInteger(constant.type)) {
      return fail(location, "angle width must be an integer expression");
    }
    const auto width = asSigned(constant);
    if (!width || *width < 1 || std::cmp_greater(*width, MAX_ANGLE_WIDTH)) {
      return fail(location, Twine("angle width must be between 1 and ") +
                                Twine(MAX_ANGLE_WIDTH));
    }
    return static_cast<uint32_t>(*width);
  }

  [[nodiscard]] FailureOr<Constant>
  convertToFixedAngle(const Constant& source, const uint32_t bitWidth,
                      const SMLoc location) const {
    if (source.type == ScalarType::Angle) {
      return Constant{
          .type = ScalarType::Angle,
          .value = resizeAngle(std::get<FixedAngle>(source.value), bitWidth),
      };
    }
    if (source.type != ScalarType::Float) {
      return fail(location,
                  "angle conversion requires a float or angle operand");
    }
    const auto bits = quantizeAngle(std::get<double>(source.value), bitWidth);
    if (!bits) {
      return fail(location, "angle conversion requires a finite float value");
    }
    return Constant{
        .type = ScalarType::Angle,
        .value = FixedAngle{.bits = *bits, .bitWidth = bitWidth},
    };
  }

  [[nodiscard]] FailureOr<uint64_t>
  angleIntegerLiteral(const SyntaxExpressionId id,
                      const uint32_t bitWidth) const {
    const auto& expression = syntax.expressions[id];
    if (expression.kind != Expr::Kind::Int || !expression.wideInteger.empty() ||
        expression.integer > angleMask(bitWidth)) {
      return fail(expression.location,
                  "angle multiplication and division require a nonnegative "
                  "integer literal that fits the angle width");
    }
    return expression.integer;
  }

  [[nodiscard]] FailureOr<uint64_t>
  bitVectorCastWidth(std::optional<SyntaxExpressionId> size, SMLoc location,
                     const uint64_t maxWidth = 64) {
    if (!size) {
      return 64;
    }
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(*size));
    if (!isConstant) {
      return fail(location,
                  "bit-register cast width must be a constant integer "
                  "expression");
    }
    MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(*size));
    if (!isInteger(constant.type)) {
      return fail(location,
                  "bit-register cast width must be an integer expression");
    }
    const auto width = asSigned(constant);
    if (!width || *width < 1 || std::cmp_greater(*width, maxWidth)) {
      return fail(location,
                  "bit-register cast supports widths from 1 through " +
                      std::to_string(maxWidth));
    }
    return static_cast<uint64_t>(*width);
  }

  [[nodiscard]] bool expressionProducesBool(const SyntaxExpressionId id) const {
    const auto& expression = syntax.expressions[id];
    switch (expression.kind) {
    case Expr::Kind::Bool:
    case Expr::Kind::BoolCast:
    case Expr::Kind::Not:
    case Expr::Kind::And:
    case Expr::Kind::Or:
    case Expr::Kind::Equal:
    case Expr::Kind::NotEqual:
    case Expr::Kind::Less:
    case Expr::Kind::LessEqual:
    case Expr::Kind::Greater:
    case Expr::Kind::GreaterEqual:
      return true;
    case Expr::Kind::Identifier: {
      const auto* symbol = lookup(expression.identifier);
      return symbol != nullptr &&
             ((symbol->kind == SymbolKind::Scalar &&
               symbol->type == ScalarType::Bool) ||
              (symbol->kind == SymbolKind::Constant && symbol->constant &&
               symbol->constant->type == ScalarType::Bool) ||
              (symbol->kind == SymbolKind::Register &&
               program.registers[symbol->id].kind == RegisterKind::Bit));
    }
    case Expr::Kind::Index: {
      const auto* symbol = lookup(expression.identifier);
      return symbol == nullptr || symbol->kind != SymbolKind::Array ||
             symbol->type == ScalarType::Bool;
    }
    default:
      return false;
    }
  }

  [[nodiscard]] FailureOr<ConditionId>
  analyzeBoolValue(const SyntaxExpressionId syntaxId) {
    if (isBitVectorExpression(syntaxId)) {
      MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(syntaxId));
      const auto width = program.bitVectorExpressions[value].width;
      const auto zero = addBitVectorExpression({
          .kind = BitVectorExpressionKind::Constant,
          .width = width,
          .constant = llvm::APInt(static_cast<unsigned>(width), 0),
      });
      return addCondition({
          .kind = ConditionKind::BitVectorComparison,
          .location = getSourceLocation(syntax.expressions[syntaxId].location),
          .bit = {},
          .measurement = {},
          .bitVectorComparisonLhs = value,
          .bitVectorComparisonRhs = zero,
          .comparison = ComparisonKind::NotEqual,
      });
    }
    if (expressionProducesBool(syntaxId)) {
      return analyzeCondition(syntaxId);
    }
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(syntaxId));
    if (isConstant) {
      MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(syntaxId));
      return addCondition({
          .kind = ConditionKind::Literal,
          .location = getSourceLocation(syntax.expressions[syntaxId].location),
          .literal = asDouble(constant) != 0.0,
          .bit = {},
          .measurement = {},
      });
    }
    MQT_OQ3_TRY_ASSIGN(value, analyzeExpression(syntaxId));
    const auto type = program.expressions[value].type;
    auto zeroValue = Constant{.type = ScalarType::Int, .value = int64_t{0}};
    if (type == ScalarType::Bool) {
      zeroValue = Constant{.type = type, .value = false};
    } else if (type == ScalarType::Float) {
      zeroValue = Constant{.type = type, .value = 0.0};
    } else if (type == ScalarType::Angle) {
      zeroValue = Constant{.type = type, .value = FixedAngle{}};
    } else if (type == ScalarType::Uint) {
      zeroValue = Constant{.type = ScalarType::Uint, .value = uint64_t{0}};
    }
    zeroValue.integerWidth = program.expressions[value].integerWidth;
    const auto zero = addConstant(zeroValue);
    return addCondition({
        .kind = ConditionKind::Comparison,
        .location = getSourceLocation(syntax.expressions[syntaxId].location),
        .bit = {},
        .measurement = {},
        .comparisonLhs = value,
        .comparisonRhs = zero,
        .comparison = ComparisonKind::NotEqual,
    });
  }

  [[nodiscard]] static std::optional<Constant>
  builtinConstant(StringRef identifier) {
    if (const auto value = getBuiltinConstant(identifier)) {
      return Constant{.type = ScalarType::Float, .value = *value};
    }
    return std::nullopt;
  }

  [[nodiscard]] FailureOr<Constant>
  evaluateConstant(const SyntaxExpressionId id) {
    if (constantValues[id]) {
      return *constantValues[id];
    }
    const auto result = [&]() -> FailureOr<Constant> {
      const auto& expression = syntax.expressions[id];
      switch (expression.kind) {
      case Expr::Kind::Int:
        if (!expression.wideInteger.empty()) {
          return fail(expression.location,
                      "integer literal exceeds 64-bit constant evaluation");
        }
        if (expression.integer <=
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          return Constant{
              .type = ScalarType::Int,
              .value = static_cast<int64_t>(expression.integer),
          };
        }
        return Constant{.type = ScalarType::Uint, .value = expression.integer};
      case Expr::Kind::Float:
        return Constant{
            .type = ScalarType::Float,
            .value = expression.floatingPoint,
        };
      case Expr::Kind::Bool:
        return Constant{.type = ScalarType::Bool, .value = expression.boolean};
      case Expr::Kind::SizeOf: {
        MQT_OQ3_TRY_ASSIGN(size, analyzeSizeOf(id));
        const auto& value = program.expressions[size];
        if (value.kind != ExpressionKind::Constant) {
          return fail(expression.location,
                      "sizeof requires a compile-time extent in this context");
        }
        return Constant{
            .type = ScalarType::Uint,
            .value = std::get<uint64_t>(value.constant),
        };
      }
      case Expr::Kind::Identifier: {
        if (const auto builtin = builtinConstant(expression.identifier)) {
          return *builtin;
        }
        const auto* symbol = lookup(expression.identifier);
        if (symbol == nullptr || symbol->kind != SymbolKind::Constant ||
            !symbol->constant) {
          return fail(expression.location,
                      "expression is not a compile-time constant");
        }
        return *symbol->constant;
      }
      case Expr::Kind::FloatCast: {
        MQT_OQ3_TRY_ASSIGN(
            width, bitVectorCastWidth(expression.lhs, expression.location));
        if (width != 64) {
          return fail(expression.location, "float casts support only width 64");
        }
        MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
        return Constant{.type = ScalarType::Float, .value = asDouble(operand)};
      }
      case Expr::Kind::AngleCast: {
        MQT_OQ3_TRY_ASSIGN(width,
                           angleWidth(expression.lhs, expression.location));
        MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
        return convertToFixedAngle(operand, width, expression.location);
      }
      case Expr::Kind::BoolCast: {
        if (expression.lhs) {
          return fail(expression.location, "bool casts do not have a width");
        }
        MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
        return Constant{
            .type = ScalarType::Bool,
            .value = asDouble(operand) != 0,
        };
      }
      case Expr::Kind::BitString:
      case Expr::Kind::BitCast:
        return fail(expression.location,
                    "bit-register value is not a scalar constant");
      case Expr::Kind::IntCast:
      case Expr::Kind::UintCast: {
        MQT_OQ3_TRY_ASSIGN(
            width, bitVectorCastWidth(expression.lhs, expression.location));
        MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
        if (!isInteger(operand.type) && operand.type != ScalarType::Bool) {
          return fail(expression.location,
                      "integer casts require integer or bool operands");
        }
        const auto bits =
            operand.type == ScalarType::Int
                ? static_cast<uint64_t>(std::get<int64_t>(operand.value))
            : operand.type == ScalarType::Bool
                ? static_cast<uint64_t>(std::get<bool>(operand.value))
                : std::get<uint64_t>(operand.value);
        const auto narrowed =
            llvm::APInt(64, bits).trunc(static_cast<unsigned>(width));
        const auto resultWidth =
            expression.lhs ? static_cast<unsigned>(width) : 0;
        if (expression.kind == Expr::Kind::IntCast) {
          return Constant{
              .type = ScalarType::Int,
              .integerWidth = resultWidth,
              .value = narrowed.getSExtValue(),
          };
        }
        return Constant{
            .type = ScalarType::Uint,
            .integerWidth = resultWidth,
            .value = narrowed.getZExtValue(),
        };
      }
      case Expr::Kind::Neg: {
        MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.lhs));
        promoteIntegerConstant(operand);
        if (operand.type == ScalarType::Bool) {
          return fail(expression.location,
                      "numeric negation requires a numeric operand");
        }
        if (operand.type == ScalarType::Angle) {
          const auto angle = std::get<FixedAngle>(operand.value);
          return Constant{
              .type = ScalarType::Angle,
              .value =
                  FixedAngle{
                      .bits = (uint64_t{0} - angle.bits) &
                              angleMask(angle.bitWidth),
                      .bitWidth = angle.bitWidth,
                  },
          };
        }
        if (operand.type == ScalarType::Float) {
          return Constant{
              .type = ScalarType::Float,
              .value = -std::get<double>(operand.value),
          };
        }
        if (operand.type == ScalarType::Uint) {
          const auto value = std::get<uint64_t>(operand.value);
          if (syntax.expressions[*expression.lhs].kind == Expr::Kind::Int) {
            if (value > (1ULL << 63U)) {
              return fail(expression.location,
                          "integer negation overflows i64");
            }
            return Constant{
                .type = ScalarType::Int,
                .value = std::numeric_limits<int64_t>::min(),
            };
          }
          return Constant{.type = ScalarType::Uint, .value = 0ULL - value};
        }
        const auto value = std::get<int64_t>(operand.value);
        if (value == std::numeric_limits<int64_t>::min()) {
          return fail(expression.location, "integer negation overflows i64");
        }
        return Constant{.type = ScalarType::Int, .value = -value};
      }
      case Expr::Kind::Not: {
        MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.lhs));
        if (operand.type != ScalarType::Bool) {
          return fail(expression.location,
                      "logical negation requires a bool operand");
        }
        return Constant{
            .type = ScalarType::Bool,
            .value = !std::get<bool>(operand.value),
        };
      }
      case Expr::Kind::BitNot:
        return evaluateConstantBitwise(expression);
      case Expr::Kind::And:
      case Expr::Kind::Or: {
        MQT_OQ3_TRY_ASSIGN(lhs, evaluateConstant(*expression.lhs));
        if (lhs.type != ScalarType::Bool) {
          return fail(expression.location,
                      "logical operators require bool operands");
        }
        const auto left = std::get<bool>(lhs.value);
        const auto shortCircuits =
            expression.kind == Expr::Kind::And ? !left : left;
        if (shortCircuits) {
          MQT_OQ3_TRY_ASSIGN(rhsType, constantExpressionType(*expression.rhs));
          if (rhsType != ScalarType::Bool) {
            return fail(expression.location,
                        "logical operators require bool operands");
          }
          return Constant{.type = ScalarType::Bool, .value = left};
        }
        MQT_OQ3_TRY_ASSIGN(rhs, evaluateConstant(*expression.rhs));
        if (rhs.type != ScalarType::Bool) {
          return fail(expression.location,
                      "logical operators require bool operands");
        }
        const auto right = std::get<bool>(rhs.value);
        return Constant{
            .type = ScalarType::Bool,
            .value = expression.kind == Expr::Kind::And ? left && right
                                                        : left || right,
        };
      }
      case Expr::Kind::Equal:
      case Expr::Kind::NotEqual:
      case Expr::Kind::Less:
      case Expr::Kind::LessEqual:
      case Expr::Kind::Greater:
      case Expr::Kind::GreaterEqual: {
        MQT_OQ3_TRY_ASSIGN(lhs, evaluateConstant(*expression.lhs));
        MQT_OQ3_TRY_ASSIGN(rhs, evaluateConstant(*expression.rhs));
        bool result = false;
        if (lhs.type == ScalarType::Bool || rhs.type == ScalarType::Bool) {
          if (lhs.type != ScalarType::Bool || rhs.type != ScalarType::Bool ||
              (expression.kind != Expr::Kind::Equal &&
               expression.kind != Expr::Kind::NotEqual)) {
            return fail(
                expression.location,
                "bool values only support equality comparisons with bool "
                "values");
          }
          const auto equal =
              std::get<bool>(lhs.value) == std::get<bool>(rhs.value);
          result = expression.kind == Expr::Kind::Equal ? equal : !equal;
        } else {
          auto ordering = 0;
          if (lhs.type == ScalarType::Angle || rhs.type == ScalarType::Angle) {
            if ((lhs.type != ScalarType::Angle &&
                 lhs.type != ScalarType::Float) ||
                (rhs.type != ScalarType::Angle &&
                 rhs.type != ScalarType::Float)) {
              return fail(expression.location,
                          "angles can only be compared with angles or finite "
                          "float constants");
            }
            uint32_t commonWidth = 0;
            if (lhs.type == ScalarType::Angle) {
              commonWidth = std::get<FixedAngle>(lhs.value).bitWidth;
            }
            if (rhs.type == ScalarType::Angle) {
              commonWidth = std::max(commonWidth,
                                     std::get<FixedAngle>(rhs.value).bitWidth);
            }
            MQT_OQ3_TRY_ASSIGN(
                leftAngle,
                convertToFixedAngle(lhs, commonWidth, expression.location));
            MQT_OQ3_TRY_ASSIGN(
                rightAngle,
                convertToFixedAngle(rhs, commonWidth, expression.location));
            const auto left =
                resizeAngle(std::get<FixedAngle>(leftAngle.value), commonWidth);
            const auto right = resizeAngle(
                std::get<FixedAngle>(rightAngle.value), commonWidth);
            if (left.bits < right.bits) {
              ordering = -1;
            } else if (left.bits > right.bits) {
              ordering = 1;
            }
          } else {
            ordering = compareNumericConstants(lhs, rhs);
          }
          switch (expression.kind) {
          case Expr::Kind::Equal:
            result = ordering == 0;
            break;
          case Expr::Kind::NotEqual:
            result = ordering != 0;
            break;
          case Expr::Kind::Less:
            result = ordering < 0;
            break;
          case Expr::Kind::LessEqual:
            result = ordering <= 0;
            break;
          case Expr::Kind::Greater:
            result = ordering > 0;
            break;
          case Expr::Kind::GreaterEqual:
            result = ordering >= 0;
            break;
          default:
            llvm_unreachable("not a comparison expression");
          }
        }
        return Constant{.type = ScalarType::Bool, .value = result};
      }
      case Expr::Kind::ArcCos:
      case Expr::Kind::ArcSin:
      case Expr::Kind::ArcTan:
      case Expr::Kind::Ceiling:
      case Expr::Kind::Cos:
      case Expr::Kind::Exp:
      case Expr::Kind::Floor:
      case Expr::Kind::Log:
      case Expr::Kind::Sin:
      case Expr::Kind::Sqrt:
      case Expr::Kind::Tan: {
        MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.lhs));
        if (operand.type == ScalarType::Bool) {
          return fail(expression.location,
                      "math functions require numeric operands");
        }
        const bool inverseTrig = expression.kind == Expr::Kind::ArcCos ||
                                 expression.kind == Expr::Kind::ArcSin ||
                                 expression.kind == Expr::Kind::ArcTan;
        const bool trig = expression.kind == Expr::Kind::Cos ||
                          expression.kind == Expr::Kind::Sin ||
                          expression.kind == Expr::Kind::Tan;
        if (operand.type == ScalarType::Angle && !trig) {
          return fail(
              expression.location,
              inverseTrig
                  ? "inverse trigonometric functions require a float operand"
                  : "this math function does not accept an angle operand");
        }
        const auto value = asDouble(operand);
        double result = 0.0;
        switch (expression.kind) {
        case Expr::Kind::ArcCos:
          result = std::acos(value);
          break;
        case Expr::Kind::ArcSin:
          result = std::asin(value);
          break;
        case Expr::Kind::ArcTan:
          result = std::atan(value);
          break;
        case Expr::Kind::Ceiling:
          result = std::ceil(value);
          break;
        case Expr::Kind::Cos:
          result = std::cos(value);
          break;
        case Expr::Kind::Exp:
          result = std::exp(value);
          break;
        case Expr::Kind::Floor:
          result = std::floor(value);
          break;
        case Expr::Kind::Log:
          result = std::log(value);
          break;
        case Expr::Kind::Sin:
          result = std::sin(value);
          break;
        case Expr::Kind::Sqrt:
          result = std::sqrt(value);
          break;
        case Expr::Kind::Tan:
          result = std::tan(value);
          break;
        default:
          llvm_unreachable("not a unary math expression");
        }
        if (!std::isfinite(result)) {
          return fail(expression.location,
                      "constant math expression has a non-finite result");
        }
        return Constant{.type = ScalarType::Float, .value = result};
      }
      case Expr::Kind::Add:
      case Expr::Kind::Sub:
      case Expr::Kind::Mul:
      case Expr::Kind::Div:
      case Expr::Kind::Mod:
      case Expr::Kind::BuiltinMod:
      case Expr::Kind::BuiltinPow:
      case Expr::Kind::Pow:
        return evaluateConstantBinary(expression);
      case Expr::Kind::BitAnd:
      case Expr::Kind::BitOr:
      case Expr::Kind::BitXor:
      case Expr::Kind::ShiftLeft:
      case Expr::Kind::ShiftRight:
        return evaluateConstantBitwise(expression);
      case Expr::Kind::Index:
      case Expr::Kind::Call:
      case Expr::Kind::Slice:
      case Expr::Kind::Range:
      case Expr::Kind::Concat:
        return fail(expression.location,
                    "expression is not a compile-time constant");
      case Expr::Kind::PopCount:
      case Expr::Kind::RotateLeft:
      case Expr::Kind::RotateRight:
        return fail(expression.location,
                    "bit-register expressions are not compile-time constants");
      }
      llvm_unreachable("unknown syntax expression kind");
    }();
    if (failed(result)) {
      return failure();
    }
    constantValues[id] = *result;
    return *result;
  }

  [[nodiscard]] FailureOr<ScalarType>
  constantExpressionType(const SyntaxExpressionId id) {
    if (constantTypes[id]) {
      return *constantTypes[id];
    }
    const auto result = [&]() -> FailureOr<ScalarType> {
      const auto& expression = syntax.expressions[id];
      switch (expression.kind) {
      case Expr::Kind::Int:
        if (!expression.wideInteger.empty()) {
          return fail(expression.location,
                      "integer literal exceeds 64-bit constant evaluation");
        }
        return expression.integer <= static_cast<uint64_t>(
                                         std::numeric_limits<int64_t>::max())
                   ? ScalarType::Int
                   : ScalarType::Uint;
      case Expr::Kind::Float:
        return ScalarType::Float;
      case Expr::Kind::Bool:
        return ScalarType::Bool;
      case Expr::Kind::Identifier: {
        if (const auto builtin = builtinConstant(expression.identifier)) {
          return builtin->type;
        }
        const auto* symbol = lookup(expression.identifier);
        if (symbol == nullptr || symbol->kind != SymbolKind::Constant ||
            !symbol->constant) {
          return fail(expression.location,
                      "expression is not a compile-time constant");
        }
        return symbol->constant->type;
      }
      case Expr::Kind::FloatCast:
      case Expr::Kind::BoolCast:
      case Expr::Kind::BitString:
      case Expr::Kind::BitCast:
      case Expr::Kind::SizeOf:
      case Expr::Kind::AngleCast: {
        MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(id));
        return constant.type;
      }
      case Expr::Kind::IntCast:
        return ScalarType::Int;
      case Expr::Kind::UintCast:
        return ScalarType::Uint;
      case Expr::Kind::Neg: {
        MQT_OQ3_TRY_ASSIGN(type, constantExpressionType(*expression.lhs));
        if (type == ScalarType::Bool) {
          return fail(expression.location,
                      "numeric negation requires a numeric operand");
        }
        return type;
      }
      case Expr::Kind::Not: {
        MQT_OQ3_TRY_ASSIGN(type, constantExpressionType(*expression.lhs));
        if (type != ScalarType::Bool) {
          return fail(expression.location,
                      "logical negation requires a bool operand");
        }
        return ScalarType::Bool;
      }
      case Expr::Kind::And:
      case Expr::Kind::Or: {
        MQT_OQ3_TRY_ASSIGN(lhs, constantExpressionType(*expression.lhs));
        MQT_OQ3_TRY_ASSIGN(rhs, constantExpressionType(*expression.rhs));
        if (lhs != ScalarType::Bool || rhs != ScalarType::Bool) {
          return fail(expression.location,
                      "logical operators require bool operands");
        }
        return ScalarType::Bool;
      }
      case Expr::Kind::Equal:
      case Expr::Kind::NotEqual:
      case Expr::Kind::Less:
      case Expr::Kind::LessEqual:
      case Expr::Kind::Greater:
      case Expr::Kind::GreaterEqual: {
        MQT_OQ3_TRY_ASSIGN(lhs, constantExpressionType(*expression.lhs));
        MQT_OQ3_TRY_ASSIGN(rhs, constantExpressionType(*expression.rhs));
        const bool hasBoolOperand =
            lhs == ScalarType::Bool || rhs == ScalarType::Bool;
        const bool isBoolEquality = lhs == ScalarType::Bool &&
                                    rhs == ScalarType::Bool &&
                                    (expression.kind == Expr::Kind::Equal ||
                                     expression.kind == Expr::Kind::NotEqual);
        if (hasBoolOperand && !isBoolEquality) {
          return fail(
              expression.location,
              "bool values only support equality comparisons with bool values");
        }
        return ScalarType::Bool;
      }
      case Expr::Kind::ArcCos:
      case Expr::Kind::ArcSin:
      case Expr::Kind::ArcTan: {
        MQT_OQ3_TRY_ASSIGN(type, constantExpressionType(*expression.lhs));
        if (type == ScalarType::Angle) {
          return fail(
              expression.location,
              "inverse trigonometric functions require a float operand");
        }
        if (type == ScalarType::Bool) {
          return fail(expression.location,
                      "math functions require numeric operands");
        }
        return ScalarType::Float;
      }
      case Expr::Kind::Ceiling:
      case Expr::Kind::Exp:
      case Expr::Kind::Floor:
      case Expr::Kind::Log:
      case Expr::Kind::Sqrt: {
        MQT_OQ3_TRY_ASSIGN(type, constantExpressionType(*expression.lhs));
        if (type == ScalarType::Bool) {
          return fail(expression.location,
                      "math functions require numeric operands");
        }
        if (type == ScalarType::Angle) {
          return fail(expression.location,
                      "this math function does not accept an angle operand");
        }
        return ScalarType::Float;
      }
      case Expr::Kind::Cos:
      case Expr::Kind::Sin:
      case Expr::Kind::Tan: {
        MQT_OQ3_TRY_ASSIGN(type, constantExpressionType(*expression.lhs));
        if (type == ScalarType::Bool) {
          return fail(expression.location,
                      "math functions require numeric operands");
        }
        return ScalarType::Float;
      }
      case Expr::Kind::Add:
      case Expr::Kind::Sub:
      case Expr::Kind::Mul:
      case Expr::Kind::Div:
      case Expr::Kind::Mod:
      case Expr::Kind::BuiltinMod:
      case Expr::Kind::BuiltinPow:
      case Expr::Kind::Pow: {
        MQT_OQ3_TRY_ASSIGN(lhs, constantExpressionType(*expression.lhs));
        MQT_OQ3_TRY_ASSIGN(rhs, constantExpressionType(*expression.rhs));
        if (lhs == ScalarType::Bool || rhs == ScalarType::Bool) {
          return fail(expression.location,
                      "arithmetic operators require numeric operands");
        }
        if (expression.kind == Expr::Kind::Mod &&
            (lhs == ScalarType::Float || rhs == ScalarType::Float)) {
          return fail(expression.location,
                      "the '%' operator requires integer operands; use mod() "
                      "for floating-point remainder");
        }
        if (lhs == ScalarType::Angle || rhs == ScalarType::Angle) {
          if (expression.kind == Expr::Kind::Add ||
              expression.kind == Expr::Kind::Sub ||
              (expression.kind == Expr::Kind::Mul &&
               lhs != ScalarType::Angle) ||
              (expression.kind == Expr::Kind::Mul &&
               rhs != ScalarType::Angle) ||
              (expression.kind == Expr::Kind::Div && lhs == ScalarType::Angle &&
               rhs != ScalarType::Angle)) {
            return ScalarType::Angle;
          }
          if (expression.kind == Expr::Kind::Div && lhs == ScalarType::Angle &&
              rhs == ScalarType::Angle) {
            return ScalarType::Float;
          }
          return fail(expression.location,
                      "unsupported arithmetic operation on angle operands");
        }
        if (lhs == ScalarType::Float || rhs == ScalarType::Float) {
          return ScalarType::Float;
        }
        if (expression.kind == Expr::Kind::BuiltinPow &&
            lhs == ScalarType::Int) {
          MQT_OQ3_TRY_ASSIGN(rhsConstant, evaluateConstant(*expression.rhs));
          if (rhs == ScalarType::Int &&
              std::get<int64_t>(rhsConstant.value) < 0) {
            return ScalarType::Float;
          }
          return ScalarType::Int;
        }
        return lhs == ScalarType::Uint || rhs == ScalarType::Uint
                   ? ScalarType::Uint
                   : ScalarType::Int;
      }
      case Expr::Kind::BitNot:
      case Expr::Kind::BitAnd:
      case Expr::Kind::BitOr:
      case Expr::Kind::BitXor:
      case Expr::Kind::ShiftLeft:
      case Expr::Kind::ShiftRight: {
        MQT_OQ3_TRY_ASSIGN(constant, evaluateConstantBitwise(expression));
        return constant.type;
      }
      case Expr::Kind::Index:
      case Expr::Kind::Slice:
      case Expr::Kind::Range:
      case Expr::Kind::Concat:
      case Expr::Kind::Call:
        return fail(expression.location,
                    "expression is not a compile-time constant");
      case Expr::Kind::PopCount:
        return ScalarType::Uint;
      case Expr::Kind::RotateLeft:
      case Expr::Kind::RotateRight:
        return fail(expression.location,
                    "bit-register rotations are not scalar expressions");
      }
      llvm_unreachable("unknown syntax expression kind");
    }();
    if (failed(result)) {
      return failure();
    }
    constantTypes[id].emplace(*result);
    return *result;
  }

  [[nodiscard]] FailureOr<Constant>
  evaluateConstantBitwise(const SyntaxExpression& expression) {
    MQT_OQ3_TRY_ASSIGN(lhs, evaluateConstant(*expression.lhs));
    const auto width = lhs.integerWidth != 0 ? lhs.integerWidth : 64;
    if (!coerceUnsignedConstant(lhs, width)) {
      return fail(expression.location,
                  "bitwise operands require explicitly sized uint");
    }
    llvm::APInt result(lhs.integerWidth, std::get<uint64_t>(lhs.value));
    if (expression.kind == Expr::Kind::BitNot) {
      result.flipAllBits();
    } else {
      MQT_OQ3_TRY_ASSIGN(rhs, evaluateConstant(*expression.rhs));
      const bool shift = expression.kind == Expr::Kind::ShiftLeft ||
                         expression.kind == Expr::Kind::ShiftRight;
      if (shift) {
        if (!isInteger(rhs.type)) {
          return fail(expression.location,
                      "shift distance must be a nonnegative integer");
        }
        auto distance = asSigned(rhs);
        if (rhs.type == ScalarType::Int && (!distance || *distance < 0)) {
          return fail(expression.location,
                      "shift distance must be a nonnegative integer");
        }
        const auto count = rhs.type == ScalarType::Uint
                               ? std::get<uint64_t>(rhs.value)
                               : static_cast<uint64_t>(*distance);
        result = count >= lhs.integerWidth ? llvm::APInt(lhs.integerWidth, 0)
                 : expression.kind == Expr::Kind::ShiftLeft
                     ? result.shl(count)
                     : result.lshr(count);
      } else {
        if (!coerceUnsignedConstant(rhs, lhs.integerWidth)) {
          return fail(
              expression.location,
              "bitwise operands require matching explicitly sized uint");
        }
        llvm::APInt right(rhs.integerWidth, std::get<uint64_t>(rhs.value));
        result = expression.kind == Expr::Kind::BitAnd  ? result & right
                 : expression.kind == Expr::Kind::BitOr ? result | right
                                                        : result ^ right;
      }
    }
    return Constant{
        .type = ScalarType::Uint,
        .integerWidth = lhs.integerWidth,
        .value = result.getZExtValue(),
    };
  }

  [[nodiscard]] FailureOr<Constant>
  evaluateConstantBinary(const SyntaxExpression& expression) {
    MQT_OQ3_TRY_ASSIGN(lhs, evaluateConstant(*expression.lhs));
    MQT_OQ3_TRY_ASSIGN(rhs, evaluateConstant(*expression.rhs));
    promoteIntegerConstant(lhs);
    promoteIntegerConstant(rhs);
    if (lhs.type == ScalarType::Bool || rhs.type == ScalarType::Bool) {
      return fail(expression.location,
                  "arithmetic operators require numeric operands");
    }
    const bool builtinFloatPower = expression.kind == Expr::Kind::BuiltinPow &&
                                   rhs.type == ScalarType::Int &&
                                   std::get<int64_t>(rhs.value) < 0;
    if (lhs.type == ScalarType::Angle || rhs.type == ScalarType::Angle) {
      if (expression.kind == Expr::Kind::Add ||
          expression.kind == Expr::Kind::Sub) {
        if (lhs.type != ScalarType::Angle || rhs.type != ScalarType::Angle) {
          return fail(expression.location,
                      "angle addition and subtraction require angle operands");
        }
        const auto lhsAngle = std::get<FixedAngle>(lhs.value);
        const auto rhsAngle = std::get<FixedAngle>(rhs.value);
        const auto bitWidth = std::max(lhsAngle.bitWidth, rhsAngle.bitWidth);
        const auto left = resizeAngle(lhsAngle, bitWidth).bits;
        const auto right = resizeAngle(rhsAngle, bitWidth).bits;
        const auto bits =
            expression.kind == Expr::Kind::Add ? left + right : left - right;
        return Constant{
            .type = ScalarType::Angle,
            .value =
                FixedAngle{
                    .bits = bits & angleMask(bitWidth),
                    .bitWidth = bitWidth,
                },
        };
      }
      if (expression.kind == Expr::Kind::Mul &&
          (lhs.type == ScalarType::Angle) != (rhs.type == ScalarType::Angle)) {
        const auto angle = std::get<FixedAngle>(
            lhs.type == ScalarType::Angle ? lhs.value : rhs.value);
        const auto literalId =
            lhs.type == ScalarType::Angle ? *expression.rhs : *expression.lhs;
        MQT_OQ3_TRY_ASSIGN(factor,
                           angleIntegerLiteral(literalId, angle.bitWidth));
        return Constant{
            .type = ScalarType::Angle,
            .value =
                FixedAngle{
                    .bits = (angle.bits * factor) & angleMask(angle.bitWidth),
                    .bitWidth = angle.bitWidth,
                },
        };
      }
      if (expression.kind == Expr::Kind::Div && lhs.type == ScalarType::Angle &&
          rhs.type != ScalarType::Angle) {
        const auto angle = std::get<FixedAngle>(lhs.value);
        MQT_OQ3_TRY_ASSIGN(
            divisor, angleIntegerLiteral(*expression.rhs, angle.bitWidth));
        if (divisor == 0) {
          return fail(expression.location, "division by zero");
        }
        return Constant{
            .type = ScalarType::Angle,
            .value =
                FixedAngle{
                    .bits = angle.bits / divisor,
                    .bitWidth = angle.bitWidth,
                },
        };
      }
      return fail(expression.location,
                  "unsupported compile-time arithmetic on angle operands");
    }
    if (lhs.type == ScalarType::Float || rhs.type == ScalarType::Float ||
        builtinFloatPower) {
      if (expression.kind == Expr::Kind::Mod) {
        return fail(expression.location,
                    "the '%' operator requires integer operands; use mod() "
                    "for floating-point remainder");
      }
      const auto left = asDouble(lhs);
      const auto right = asDouble(rhs);
      double result = 0.0;
      switch (expression.kind) {
      case Expr::Kind::Add:
        result = left + right;
        break;
      case Expr::Kind::Sub:
        result = left - right;
        break;
      case Expr::Kind::Mul:
        result = left * right;
        break;
      case Expr::Kind::Div:
        if (right == 0.0) {
          return fail(expression.location, "division by zero");
        }
        result = left / right;
        break;
      case Expr::Kind::BuiltinMod:
        if (right == 0.0) {
          return fail(expression.location, "modulo by zero");
        }
        result = std::fmod(left, right);
        break;
      case Expr::Kind::Pow:
      case Expr::Kind::BuiltinPow:
        result = std::pow(left, right);
        break;
      default:
        llvm_unreachable("not a binary expression");
      }
      if (!std::isfinite(result)) {
        return fail(expression.location,
                    "constant arithmetic has a non-finite result");
      }
      return Constant{.type = ScalarType::Float, .value = result};
    }

    if (expression.kind == Expr::Kind::BuiltinPow &&
        lhs.type == ScalarType::Int && rhs.type == ScalarType::Uint) {
      auto result = int64_t{1};
      auto base = std::get<int64_t>(lhs.value);
      auto exponent = std::get<uint64_t>(rhs.value);
      bool overflow = false;
      while (exponent != 0 && !overflow) {
        if ((exponent & 1U) != 0) {
          overflow = llvm::MulOverflow(result, base, result) != 0;
        }
        exponent >>= 1U;
        if (exponent != 0 && !overflow) {
          overflow = llvm::MulOverflow(base, base, base) != 0;
        }
      }
      if (overflow) {
        return fail(expression.location,
                    "constant integer arithmetic overflows i64");
      }
      return Constant{.type = ScalarType::Int, .value = result};
    }

    if (lhs.type == ScalarType::Uint || rhs.type == ScalarType::Uint) {
      const auto asUnsigned = [](const Constant& constant) {
        return constant.type == ScalarType::Uint
                   ? std::get<uint64_t>(constant.value)
                   : static_cast<uint64_t>(std::get<int64_t>(constant.value));
      };
      const auto left = asUnsigned(lhs);
      const auto right = asUnsigned(rhs);
      uint64_t result = 0;
      switch (expression.kind) {
      case Expr::Kind::Add:
        result = left + right;
        break;
      case Expr::Kind::Sub:
        result = left - right;
        break;
      case Expr::Kind::Mul:
        result = left * right;
        break;
      case Expr::Kind::Div:
        if (right == 0) {
          return fail(expression.location, "division by zero");
        }
        result = left / right;
        break;
      case Expr::Kind::Mod:
      case Expr::Kind::BuiltinMod:
        if (right == 0) {
          return fail(expression.location, "modulo by zero");
        }
        result = left % right;
        break;
      case Expr::Kind::Pow:
      case Expr::Kind::BuiltinPow:
        result = 1;
        for (auto base = left, exponent = right; exponent != 0;
             exponent >>= 1U, base *= base) {
          if ((exponent & 1U) != 0) {
            result *= base;
          }
        }
        break;
      default:
        llvm_unreachable("not a binary expression");
      }
      return Constant{.type = ScalarType::Uint, .value = result};
    }

    const auto left = std::get<int64_t>(lhs.value);
    const auto right = std::get<int64_t>(rhs.value);
    int64_t result = 0;
    bool overflow = false;
    switch (expression.kind) {
    case Expr::Kind::Add:
      overflow = llvm::AddOverflow(left, right, result) != 0;
      break;
    case Expr::Kind::Sub:
      overflow = llvm::SubOverflow(left, right, result) != 0;
      break;
    case Expr::Kind::Mul:
      overflow = llvm::MulOverflow(left, right, result) != 0;
      break;
    case Expr::Kind::Div:
      if (right == 0) {
        return fail(expression.location, "division by zero");
      }
      if (left == std::numeric_limits<int64_t>::min() && right == -1) {
        overflow = true;
      } else {
        result = left / right;
      }
      break;
    case Expr::Kind::Mod:
    case Expr::Kind::BuiltinMod:
      if (right == 0) {
        return fail(expression.location, "modulo by zero");
      }
      if (left == std::numeric_limits<int64_t>::min() && right == -1) {
        overflow = true;
      } else {
        result = left % right;
      }
      break;
    case Expr::Kind::Pow:
    case Expr::Kind::BuiltinPow: {
      if (right < 0) {
        assert(expression.kind == Expr::Kind::Pow &&
               "negative built-in powers use the floating overload");
        return fail(expression.location,
                    "integer power requires a nonnegative exponent");
      }
      result = 1;
      auto base = left;
      auto exponent = static_cast<uint64_t>(right);
      while (exponent != 0 && !overflow) {
        if ((exponent & 1U) != 0) {
          overflow = llvm::MulOverflow(result, base, result) != 0;
        }
        exponent >>= 1U;
        if (exponent != 0 && !overflow) {
          overflow = llvm::MulOverflow(base, base, base) != 0;
        }
      }
      break;
    }
    default:
      llvm_unreachable("not a binary expression");
    }
    if (overflow) {
      return fail(expression.location,
                  "constant integer arithmetic overflows i64");
    }
    return Constant{.type = ScalarType::Int, .value = result};
  }

  [[nodiscard]] FailureOr<bool>
  isConstantExpression(const SyntaxExpressionId id) {
    if (constantExpressionStatus[id] != 0) {
      return constantExpressionStatus[id] > 0;
    }
    const auto& expression = syntax.expressions[id];
    const auto result = [&]() -> FailureOr<bool> {
      switch (expression.kind) {
      case Expr::Kind::Identifier: {
        if (builtinConstant(expression.identifier)) {
          return true;
        }
        const auto* symbol = lookup(expression.identifier);
        return symbol != nullptr && symbol->kind == SymbolKind::Constant;
      }
      case Expr::Kind::Int:
      case Expr::Kind::Float:
      case Expr::Kind::Bool:
        return true;
      case Expr::Kind::SizeOf: {
        MQT_OQ3_TRY_ASSIGN(size, analyzeSizeOf(id));
        return program.expressions[size].kind == ExpressionKind::Constant;
      }
      case Expr::Kind::Call:
      case Expr::Kind::Index:
      case Expr::Kind::Slice:
      case Expr::Kind::Range:
      case Expr::Kind::Concat:
      case Expr::Kind::PopCount:
      case Expr::Kind::BitString:
      case Expr::Kind::BitCast:
      case Expr::Kind::RotateLeft:
      case Expr::Kind::RotateRight:
        return false;
      default:
        for (const auto operand : {expression.lhs, expression.rhs}) {
          if (operand) {
            MQT_OQ3_TRY_ASSIGN(constant, isConstantExpression(*operand));
            if (!constant) {
              return false;
            }
          }
        }
        return true;
      }
    }();
    if (succeeded(result)) {
      constantExpressionStatus[id] = *result ? 1 : -1;
    }
    return result;
  }

  [[nodiscard]] LogicalResult
  validateGateExpression(const SyntaxExpressionId id) const {
    const auto& expression = syntax.expressions[id];
    if (expression.kind == Expr::Kind::Call) {
      return fail(expression.location,
                  "subroutine calls are not supported in gate definitions");
    }
    if (expression.kind == Expr::Kind::Identifier &&
        !builtinConstant(expression.identifier)) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol == nullptr || (symbol->kind != SymbolKind::GateParameter &&
                                symbol->kind != SymbolKind::GateLocalScalar &&
                                symbol->kind != SymbolKind::Constant)) {
        return fail(expression.location,
                    "gate definitions cannot capture outer scalar '" +
                        expression.identifier + "'");
      }
    }
    return success();
  }

  [[nodiscard]] bool
  isBitVectorExpression(const SyntaxExpressionId syntaxId) const {
    const auto& expression = syntax.expressions[syntaxId];
    if (expression.kind == Expr::Kind::Call) {
      const auto function = subroutines_.find(expression.identifier);
      return function != subroutines_.end() &&
             program.subroutines[function->second].result &&
             program.subroutines[function->second].result->bitVector &&
             !program.subroutines[function->second].result->scalarBit;
    }
    if (expression.kind == Expr::Kind::Identifier) {
      const auto* symbol = lookup(expression.identifier);
      return symbol != nullptr && symbol->kind == SymbolKind::Register &&
             program.registers[symbol->id].kind == RegisterKind::Bit &&
             !program.registers[symbol->id].isScalar;
    }
    switch (expression.kind) {
    case Expr::Kind::Slice:
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
      return true;
    case Expr::Kind::BitNot:
    case Expr::Kind::ShiftLeft:
    case Expr::Kind::ShiftRight:
    case Expr::Kind::RotateLeft:
    case Expr::Kind::RotateRight:
      return expression.lhs && isBitVectorExpression(*expression.lhs);
    case Expr::Kind::BitAnd:
    case Expr::Kind::BitOr:
    case Expr::Kind::BitXor:
      return (expression.lhs && isBitVectorExpression(*expression.lhs)) ||
             (expression.rhs && isBitVectorExpression(*expression.rhs));
    default:
      return false;
    }
  }

  [[nodiscard]] FailureOr<BitVectorExpressionId> analyzeBitVectorExpression(
      const SyntaxExpressionId syntaxId,
      const std::optional<uint64_t> expectedWidth = std::nullopt) {
    const auto& expression = syntax.expressions[syntaxId];
    if (expression.kind == Expr::Kind::Call) {
      MQT_OQ3_TRY_ASSIGN(call, analyzeSubroutineCall(expression));
      const auto& result =
          program.subroutines[program.calls[call].callee].result;
      if (!result || !result->bitVector || result->scalarBit ||
          (expectedWidth && *expectedWidth != result->width)) {
        return fail(expression.location,
                    "subroutine result must be a matching-width bit value");
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Call,
          .width = result->width,
          .call = call,
      });
    }
    if (expression.kind == Expr::Kind::BitString) {
      llvm::SmallString<64> digits;
      for (char digit : expression.identifier) {
        if (digit != '_') {
          digits.push_back(digit);
        }
      }
      if (digits.size() > IntegerType::kMaxWidth ||
          (expectedWidth && *expectedWidth != digits.size())) {
        return fail(expression.location,
                    "bit-string width must match the supported register width");
      }
      // Setting bits directly avoids a full-width shift for each digit.
      llvm::APInt value(static_cast<unsigned>(digits.size()), 0);
      for (const auto [index, digit] : llvm::enumerate(digits)) {
        if (digit == '1') {
          value.setBit(static_cast<unsigned>(digits.size() - index - 1));
        }
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Constant,
          .width = digits.size(),
          .constant = std::move(value),
      });
    }
    if (expression.kind == Expr::Kind::BitCast) {
      MQT_OQ3_TRY_ASSIGN(
          width, bitVectorCastWidth(expression.lhs, expression.location));
      if (expectedWidth && *expectedWidth != width) {
        return fail(expression.location,
                    "bit-vector operand widths must match");
      }
      if (isBitVectorExpression(*expression.rhs)) {
        return analyzeBitVectorExpression(*expression.rhs, width);
      }
      MQT_OQ3_TRY_ASSIGN(scalar, analyzeExpression(*expression.rhs));
      if (program.expressions[scalar].type == ScalarType::Bool) {
        scalar = addExpression({
            .kind = ExpressionKind::Cast,
            .type = ScalarType::Uint,
            .lhs = scalar,
            .integerWidth = static_cast<unsigned>(width),
        });
      }
      if (!isInteger(program.expressions[scalar].type) ||
          program.expressions[scalar].integerWidth != width) {
        return fail(expression.location,
                    "bit-register casts require a matching-width integer");
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::ScalarCast,
          .width = width,
          .scalar = scalar,
      });
    }
    if (expression.kind == Expr::Kind::Identifier ||
        expression.kind == Expr::Kind::Slice) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
          program.registers[symbol->id].kind != RegisterKind::Bit) {
        return fail(expression.location,
                    "bit-vector expression requires a bit register");
      }
      const auto reg = static_cast<RegisterId>(symbol->id);
      if (program.registers[reg].isScalar) {
        return fail(
            expression.location,
            "bit-vector expression requires a bit register, not scalar bit");
      }
      if (failed(checkBitRegisterScope(reg, expression.location))) {
        return failure();
      }
      auto width = program.registers[reg].width;
      std::vector<frontend::BitReference> selection;
      if (expression.slice) {
        MQT_OQ3_TRY_ASSIGN(
            bits, resolveBits(
                      {
                          .location = expression.location,
                          .identifier = expression.identifier,
                          .slice = expression.slice,
                          .additionalIndices = expression.additionalIndices,
                      },
                      /*collapseWholeRegisterSlice=*/true));
        selection = std::move(bits);
      }
      if (!selection.empty()) {
        width = selection.size();
        for (const auto& bit : selection) {
          if (failed(ensureBitInitialized(bit, expression.location))) {
            return failure();
          }
        }
      } else if (!ensureBitsInitialized(reg)) {
        return fail(expression.location,
                    "classical condition bit has not been initialized");
      }
      if (expectedWidth && *expectedWidth != width) {
        return fail(expression.location,
                    "bit-vector operand widths must match");
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Register,
          .width = width,
          .reg = reg,
          .selection = std::move(selection),
      });
    }

    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(syntaxId));
    if (expectedWidth && isConstant && expression.kind != Expr::Kind::BitNot &&
        expression.kind != Expr::Kind::BitAnd &&
        expression.kind != Expr::Kind::BitOr &&
        expression.kind != Expr::Kind::BitXor &&
        expression.kind != Expr::Kind::ShiftLeft &&
        expression.kind != Expr::Kind::ShiftRight) {
      llvm::APInt value(static_cast<unsigned>(*expectedWidth), 0);
      if (expression.kind == Expr::Kind::Int &&
          !expression.wideInteger.empty()) {
        const auto parsed = parseWideInteger(expression.wideInteger);
        if (parsed.getActiveBits() > *expectedWidth) {
          return fail(expression.location,
                      "bit-vector constant does not fit the operand width");
        }
        value = parsed.zextOrTrunc(static_cast<unsigned>(*expectedWidth));
      } else {
        MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(syntaxId));
        std::optional<uint64_t> integer;
        if (constant.type == ScalarType::Uint) {
          integer = std::get<uint64_t>(constant.value);
        } else if (constant.type == ScalarType::Int) {
          const auto signedValue = std::get<int64_t>(constant.value);
          if (signedValue >= 0) {
            integer = static_cast<uint64_t>(signedValue);
          }
        }
        if (!integer ||
            (*expectedWidth < 64 && !llvm::isUIntN(*expectedWidth, *integer))) {
          return fail(expression.location,
                      "bit-vector constant must be nonnegative and fit the "
                      "operand width");
        }
        value = llvm::APInt(static_cast<unsigned>(*expectedWidth), *integer);
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Constant,
          .width = *expectedWidth,
          .constant = std::move(value),
      });
    }

    if (expression.kind == Expr::Kind::BitNot) {
      MQT_OQ3_TRY_ASSIGN(
          operand, analyzeBitVectorExpression(*expression.lhs, expectedWidth));
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Not,
          .width = program.bitVectorExpressions[operand].width,
          .operand = operand,
      });
    }

    if (expression.kind == Expr::Kind::BitAnd ||
        expression.kind == Expr::Kind::BitOr ||
        expression.kind == Expr::Kind::BitXor) {
      auto width = expectedWidth;
      std::optional<BitVectorExpressionId> lhs;
      std::optional<BitVectorExpressionId> rhs;
      if (!width && isBitVectorExpression(*expression.lhs)) {
        MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(*expression.lhs));
        lhs = value;
        width = program.bitVectorExpressions[*lhs].width;
      } else if (!width && isBitVectorExpression(*expression.rhs)) {
        MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(*expression.rhs));
        rhs = value;
        width = program.bitVectorExpressions[*rhs].width;
      }
      if (!width) {
        return fail(expression.location,
                    "bit-vector operators require a bit-register operand");
      }
      if (!lhs) {
        MQT_OQ3_TRY_ASSIGN(value,
                           analyzeBitVectorExpression(*expression.lhs, width));
        lhs = value;
      }
      if (!rhs) {
        MQT_OQ3_TRY_ASSIGN(value,
                           analyzeBitVectorExpression(*expression.rhs, width));
        rhs = value;
      }
      auto kind = BitVectorExpressionKind::And;
      if (expression.kind == Expr::Kind::BitOr) {
        kind = BitVectorExpressionKind::Or;
      } else if (expression.kind == Expr::Kind::BitXor) {
        kind = BitVectorExpressionKind::Xor;
      }
      return addBitVectorExpression(
          {.kind = kind, .width = *width, .operand = *lhs, .rhs = *rhs});
    }

    const bool shift = expression.kind == Expr::Kind::ShiftLeft ||
                       expression.kind == Expr::Kind::ShiftRight;
    const bool rotation = expression.kind == Expr::Kind::RotateLeft ||
                          expression.kind == Expr::Kind::RotateRight;
    if (!shift && !rotation) {
      return fail(expression.location,
                  "bit-vector expression requires a bit register or bitwise "
                  "operation");
    }
    MQT_OQ3_TRY_ASSIGN(
        operand, analyzeBitVectorExpression(*expression.lhs, expectedWidth));
    std::optional<ExpressionId> distance;
    if (shift && isBitVectorExpression(*expression.rhs)) {
      MQT_OQ3_TRY_ASSIGN(bitVector,
                         analyzeBitVectorExpression(*expression.rhs));
      const auto width = program.bitVectorExpressions[bitVector].width;
      if (width > 64) {
        return fail(syntax.expressions[*expression.rhs].location,
                    "bit-register shift distance supports at most 64 bits");
      }
      distance = addExpression({
          .kind = ExpressionKind::BitVectorCast,
          .type = ScalarType::Uint,
          .bitVector = bitVector,
      });
    } else {
      MQT_OQ3_TRY_ASSIGN(value, analyzeExpression(*expression.rhs));
      distance = value;
    }
    const auto& distanceExpression = program.expressions[*distance];
    if (shift) {
      if (!isInteger(distanceExpression.type) ||
          (distanceExpression.kind != ExpressionKind::Constant &&
           distanceExpression.type != ScalarType::Uint)) {
        return fail(syntax.expressions[*expression.rhs].location,
                    "bit-register shift distance must have unsigned integer "
                    "type");
      }
      if (distanceExpression.type == ScalarType::Int &&
          std::get<int64_t>(distanceExpression.constant) < 0) {
        return fail(syntax.expressions[*expression.rhs].location,
                    "bit-register shift distance must be nonnegative");
      }
    } else if (distanceExpression.type != ScalarType::Int) {
      return fail(syntax.expressions[*expression.rhs].location,
                  "bit-register rotation distance must have signed int type");
    }
    auto kind = expression.kind == Expr::Kind::ShiftLeft
                    ? BitVectorExpressionKind::ShiftLeft
                : expression.kind == Expr::Kind::ShiftRight
                    ? BitVectorExpressionKind::ShiftRight
                : expression.kind == Expr::Kind::RotateLeft
                    ? BitVectorExpressionKind::RotateLeft
                    : BitVectorExpressionKind::RotateRight;
    return addBitVectorExpression({
        .kind = kind,
        .width = program.bitVectorExpressions[operand].width,
        .operand = operand,
        .distance = *distance,
    });
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeExpression(const SyntaxExpressionId syntaxId,
                    const bool allowWideBitVectorCast = false) {
    if (assignmentLhs_ && assignmentLhs_->first == syntaxId) {
      return assignmentLhs_->second;
    }
    const auto& expression = syntax.expressions[syntaxId];
    if (expression.kind == Expr::Kind::Range) {
      return fail(expression.location,
                  "array range is not a scalar expression");
    }
    if (!activeGate_.empty() && failed(validateGateExpression(syntaxId))) {
      return failure();
    }
    if (expression.kind == Expr::Kind::Call) {
      MQT_OQ3_TRY_ASSIGN(call, analyzeSubroutineCall(expression));
      const auto& result =
          program.subroutines[program.calls[call].callee].result;
      if (!result || (result->bitVector && result->width != 1)) {
        return fail(expression.location,
                    "subroutine call does not return a scalar value");
      }
      const auto type = result->bitVector ? ScalarType::Bool : result->scalar;
      return addExpression({
          .kind = ExpressionKind::Call,
          .type = type,
          .integerWidth = isInteger(type) ? result->width : 0,
          .call = call,
      });
    }
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(syntaxId));
    if (isConstant) {
      MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(syntaxId));
      return addConstant(constant);
    }
    if (expression.kind == Expr::Kind::SizeOf) {
      return analyzeSizeOf(syntaxId);
    }
    if (expression.kind == Expr::Kind::Index) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol != nullptr && symbol->kind == SymbolKind::Array) {
        return analyzeArrayLoad(symbol->id, expression);
      }
      if (!expression.additionalIndices.empty()) {
        return fail(expression.location,
                    "only arrays support multiple indices");
      }
    }
    if (expression.kind == Expr::Kind::FloatCast) {
      MQT_OQ3_TRY_ASSIGN(
          width, bitVectorCastWidth(expression.lhs, expression.location));
      if (width != 64) {
        return fail(expression.location, "float casts support only width 64");
      }
      MQT_OQ3_TRY_ASSIGN(operand, analyzeExpression(*expression.rhs));
      return castExpression(operand, ScalarType::Float, expression.location);
    }
    if (expression.kind == Expr::Kind::PopCount) {
      MQT_OQ3_TRY_ASSIGN(bitVector,
                         analyzeBitVectorExpression(*expression.lhs));
      return addExpression({
          .kind = ExpressionKind::PopCount,
          .type = ScalarType::Uint,
          .bitVector = bitVector,
      });
    }
    if (expression.kind == Expr::Kind::BoolCast) {
      if (expression.lhs) {
        return fail(expression.location, "bool casts do not have a width");
      }
      MQT_OQ3_TRY_ASSIGN(condition, analyzeBoolValue(*expression.rhs));
      return addExpression({
          .kind = ExpressionKind::Condition,
          .type = ScalarType::Bool,
          .condition = condition,
      });
    }
    if (expression.kind == Expr::Kind::IntCast ||
        expression.kind == Expr::Kind::UintCast) {
      const auto bitVectorOperand = isBitVectorExpression(*expression.rhs);
      // Wide bit-register views must be narrowed by the enclosing integer cast.
      const auto maxWidth = allowWideBitVectorCast && bitVectorOperand
                                ? IntegerType::kMaxWidth
                                : 64;
      MQT_OQ3_TRY_ASSIGN(
          width,
          bitVectorCastWidth(expression.lhs, expression.location, maxWidth));
      const auto target = expression.kind == Expr::Kind::IntCast
                              ? ScalarType::Int
                              : ScalarType::Uint;
      if (bitVectorOperand) {
        MQT_OQ3_TRY_ASSIGN(bitVector,
                           analyzeBitVectorExpression(*expression.rhs));
        if (program.bitVectorExpressions[bitVector].width != width) {
          return fail(
              expression.location,
              "bit-register cast width must match the bit-register width");
        }
        return addExpression({
            .kind = ExpressionKind::BitVectorCast,
            .type = target,
            .bitVector = bitVector,
            .integerWidth = static_cast<unsigned>(width),
        });
      }
      MQT_OQ3_TRY_ASSIGN(operand, analyzeExpression(*expression.rhs, true));
      if (isRuntimeAngle(operand)) {
        return fail(expression.location,
                    "cast runtime angles to float before integer conversion");
      }
      return addExpression({
          .kind = ExpressionKind::Cast,
          .type = target,
          .lhs = operand,
          .integerWidth = expression.lhs ? static_cast<unsigned>(width) : 0,
      });
    }
    if (expressionProducesBool(syntaxId)) {
      MQT_OQ3_TRY_ASSIGN(condition, analyzeCondition(syntaxId));
      return addExpression({
          .kind = ExpressionKind::Condition,
          .type = ScalarType::Bool,
          .condition = condition,
      });
    }
    if (expression.kind == Expr::Kind::Identifier) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol == nullptr) {
        return fail(expression.location, "unknown scalar identifier '" +
                                             expression.identifier + "'");
      }
      if (symbol->kind == SymbolKind::GateParameter) {
        return addExpression({
            .kind = ExpressionKind::GateParameter,
            .type = symbol->type,
            .parameter = symbol->id,
        });
      }
      if (symbol->kind != SymbolKind::Scalar &&
          symbol->kind != SymbolKind::GateLocalScalar) {
        return fail(expression.location, "identifier '" +
                                             expression.identifier +
                                             "' is not a scalar value");
      }
      if (!initializedScalars.at(scalarStateSlots_[symbol->id])) {
        return fail(expression.location,
                    "scalar '" + expression.identifier + "' is uninitialized");
      }
      return addExpression({
          .kind = ExpressionKind::Variable,
          .type = symbol->type,
          .variable = symbol->id,
          .integerWidth = symbol->integerWidth,
      });
    }

    auto kind = ExpressionKind::Constant;
    switch (expression.kind) {
    case Expr::Kind::FloatCast:
    case Expr::Kind::IntCast:
    case Expr::Kind::UintCast:
    case Expr::Kind::BoolCast:
      llvm_unreachable("handled cast");
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
      return fail(expression.location, "expected a scalar, not a bit register");
    case Expr::Kind::AngleCast:
      return fail(expression.location,
                  "runtime angle conversions are not supported");
    case Expr::Kind::Neg:
      kind = ExpressionKind::Negate;
      break;
    case Expr::Kind::BitNot:
      kind = ExpressionKind::BitNot;
      break;
    case Expr::Kind::Add:
      kind = ExpressionKind::Add;
      break;
    case Expr::Kind::Sub:
      kind = ExpressionKind::Subtract;
      break;
    case Expr::Kind::Mul:
      kind = ExpressionKind::Multiply;
      break;
    case Expr::Kind::Div:
      kind = ExpressionKind::Divide;
      break;
    case Expr::Kind::Mod:
    case Expr::Kind::BuiltinMod:
      kind = ExpressionKind::Modulo;
      break;
    case Expr::Kind::Pow:
    case Expr::Kind::BuiltinPow:
      kind = ExpressionKind::Power;
      break;
    case Expr::Kind::BitAnd:
      kind = ExpressionKind::BitAnd;
      break;
    case Expr::Kind::BitOr:
      kind = ExpressionKind::BitOr;
      break;
    case Expr::Kind::BitXor:
      kind = ExpressionKind::BitXor;
      break;
    case Expr::Kind::ShiftLeft:
      kind = ExpressionKind::ShiftLeft;
      break;
    case Expr::Kind::ShiftRight:
      kind = ExpressionKind::ShiftRight;
      break;
    case Expr::Kind::RotateLeft:
    case Expr::Kind::RotateRight:
      return fail(expression.location,
                  "bit-register rotations require a whole-register assignment");
    case Expr::Kind::PopCount:
      llvm_unreachable("handled bit-register population count");
    case Expr::Kind::ArcCos:
      kind = ExpressionKind::ArcCos;
      break;
    case Expr::Kind::ArcSin:
      kind = ExpressionKind::ArcSin;
      break;
    case Expr::Kind::ArcTan:
      kind = ExpressionKind::ArcTan;
      break;
    case Expr::Kind::Ceiling:
      kind = ExpressionKind::Ceiling;
      break;
    case Expr::Kind::Cos:
      kind = ExpressionKind::Cos;
      break;
    case Expr::Kind::Exp:
      kind = ExpressionKind::Exp;
      break;
    case Expr::Kind::Floor:
      kind = ExpressionKind::Floor;
      break;
    case Expr::Kind::Log:
      kind = ExpressionKind::Log;
      break;
    case Expr::Kind::Sin:
      kind = ExpressionKind::Sin;
      break;
    case Expr::Kind::Sqrt:
      kind = ExpressionKind::Sqrt;
      break;
    case Expr::Kind::Tan:
      kind = ExpressionKind::Tan;
      break;
    case Expr::Kind::Not:
    case Expr::Kind::Equal:
    case Expr::Kind::NotEqual:
    case Expr::Kind::Less:
    case Expr::Kind::LessEqual:
    case Expr::Kind::Greater:
    case Expr::Kind::GreaterEqual:
    case Expr::Kind::And:
    case Expr::Kind::Or:
    case Expr::Kind::Index:
    case Expr::Kind::Concat:
      return fail(expression.location,
                  "expected a scalar arithmetic expression");
    case Expr::Kind::Slice:
      return fail(expression.location,
                  "slice is not a scalar arithmetic expression");
    case Expr::Kind::Int:
    case Expr::Kind::Float:
    case Expr::Kind::Bool:
    case Expr::Kind::Identifier:
    case Expr::Kind::Range:
    case Expr::Kind::SizeOf:
      llvm_unreachable("handled expression kind");
    }
    MQT_OQ3_TRY_ASSIGN(lhs, analyzeExpression(*expression.lhs));
    std::optional<ExpressionId> rhs;
    if (expression.rhs) {
      MQT_OQ3_TRY_ASSIGN(evaluatedRhs, analyzeExpression(*expression.rhs));
      rhs = evaluatedRhs;
    }
    auto lhsType = program.expressions[lhs].type;
    auto rhsType =
        rhs ? std::optional<ScalarType>(program.expressions[*rhs].type)
            : std::nullopt;
    if (lhsType == ScalarType::Bool ||
        (rhsType && *rhsType == ScalarType::Bool)) {
      return fail(expression.location,
                  "arithmetic operators require numeric operands");
    }

    const bool shift =
        kind == ExpressionKind::ShiftLeft || kind == ExpressionKind::ShiftRight;
    const bool bitwise = shift || kind == ExpressionKind::BitNot ||
                         kind == ExpressionKind::BitAnd ||
                         kind == ExpressionKind::BitOr ||
                         kind == ExpressionKind::BitXor;
    if (bitwise) {
      const auto width = lhsType == ScalarType::Uint
                             ? (program.expressions[lhs].integerWidth != 0
                                    ? program.expressions[lhs].integerWidth
                                    : 64)
                         : rhs && *rhsType == ScalarType::Uint
                             ? (program.expressions[*rhs].integerWidth != 0
                                    ? program.expressions[*rhs].integerWidth
                                    : 64)
                             : 64;
      const auto convertLiteral = [&](SyntaxExpressionId syntaxId,
                                      ExpressionId& id) -> LogicalResult {
        if (program.expressions[id].kind != ExpressionKind::Constant) {
          return success();
        }
        MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(syntaxId));
        if (coerceUnsignedConstant(constant, width)) {
          id = addConstant(constant);
        }
        return success();
      };
      if (failed(convertLiteral(*expression.lhs, lhs)) ||
          (rhs && !shift && failed(convertLiteral(*expression.rhs, *rhs)))) {
        return failure();
      }
      lhsType = program.expressions[lhs].type;
      rhsType = rhs ? std::optional<ScalarType>(program.expressions[*rhs].type)
                    : std::nullopt;
      if (lhsType != ScalarType::Uint || width == 0 ||
          (rhs &&
           ((!shift && *rhsType != ScalarType::Uint) || !isInteger(*rhsType) ||
            (!shift && (program.expressions[*rhs].integerWidth != 0
                            ? program.expressions[*rhs].integerWidth
                            : 64) != width)))) {
        return fail(expression.location,
                    "bitwise operands require matching explicitly sized uint");
      }
      if (shift && *rhsType == ScalarType::Int &&
          (program.expressions[*rhs].kind != ExpressionKind::Constant ||
           std::get<int64_t>(program.expressions[*rhs].constant) < 0)) {
        return fail(expression.location,
                    "runtime shift distance must be unsigned");
      }
      return addExpression({
          .kind = kind,
          .type = lhsType,
          .lhs = lhs,
          .rhs = rhs.value_or(0),
          .integerWidth = width,
      });
    }
    MQT_OQ3_TRY_ASSIGN(promotedLhs,
                       promoteIntegerExpression(lhs, expression.location));
    lhs = promotedLhs;
    lhsType = program.expressions[lhs].type;
    if (rhs) {
      MQT_OQ3_TRY_ASSIGN(promotedRhs,
                         promoteIntegerExpression(*rhs, expression.location));
      *rhs = promotedRhs;
      rhsType = program.expressions[*rhs].type;
    }
    const bool inverseTrig = kind == ExpressionKind::ArcCos ||
                             kind == ExpressionKind::ArcSin ||
                             kind == ExpressionKind::ArcTan;
    const bool trig = kind == ExpressionKind::Cos ||
                      kind == ExpressionKind::Sin ||
                      kind == ExpressionKind::Tan;
    const bool otherMath =
        kind == ExpressionKind::Ceiling || kind == ExpressionKind::Exp ||
        kind == ExpressionKind::Floor || kind == ExpressionKind::Log ||
        kind == ExpressionKind::Sqrt;
    if (inverseTrig || trig || otherMath) {
      if (lhsType == ScalarType::Angle && !trig) {
        return fail(
            expression.location,
            inverseTrig
                ? "inverse trigonometric functions require a float operand"
                : "this math function does not accept an angle operand");
      }
      MQT_OQ3_TRY_ASSIGN(
          convertedLhs,
          castExpression(lhs, trig ? ScalarType::Angle : ScalarType::Float,
                         expression.location));
      lhs = convertedLhs;
      return addExpression(
          {.kind = kind, .type = ScalarType::Float, .lhs = lhs});
    }
    if (isRuntimeAngle(lhs) || (rhs && isRuntimeAngle(*rhs))) {
      return fail(expression.location,
                  "runtime fixed-width angle arithmetic is not supported; "
                  "cast runtime angles to float first");
    }
    if (!rhs) {
      return addExpression({.kind = kind, .type = lhsType, .lhs = lhs});
    }

    if (expression.kind == Expr::Kind::Mod &&
        (lhsType == ScalarType::Float || lhsType == ScalarType::Angle ||
         *rhsType == ScalarType::Float || *rhsType == ScalarType::Angle)) {
      return fail(expression.location,
                  "the '%' operator requires integer operands; use mod() for "
                  "floating-point remainder");
    }

    if (lhsType == ScalarType::Angle || *rhsType == ScalarType::Angle) {
      ScalarType type = ScalarType::Angle;
      if (kind == ExpressionKind::Add || kind == ExpressionKind::Subtract) {
        MQT_OQ3_TRY_ASSIGN(convertedLhs, castExpression(lhs, ScalarType::Angle,
                                                        expression.location));
        MQT_OQ3_TRY_ASSIGN(convertedRhs, castExpression(*rhs, ScalarType::Angle,
                                                        expression.location));
        lhs = convertedLhs;
        *rhs = convertedRhs;
      } else if (kind == ExpressionKind::Multiply &&
                 (lhsType == ScalarType::Angle) !=
                     (*rhsType == ScalarType::Angle)) {
        if (lhsType != ScalarType::Angle) {
          MQT_OQ3_TRY_ASSIGN(
              convertedLhs,
              castExpression(lhs, ScalarType::Float, expression.location));
          lhs = convertedLhs;
        } else {
          MQT_OQ3_TRY_ASSIGN(
              convertedRhs,
              castExpression(*rhs, ScalarType::Float, expression.location));
          *rhs = convertedRhs;
        }
      } else if (kind == ExpressionKind::Divide &&
                 lhsType == ScalarType::Angle) {
        if (*rhsType == ScalarType::Angle) {
          type = ScalarType::Float;
        } else {
          MQT_OQ3_TRY_ASSIGN(
              convertedRhs,
              castExpression(*rhs, ScalarType::Float, expression.location));
          *rhs = convertedRhs;
        }
      } else {
        return fail(expression.location,
                    "unsupported arithmetic operation on angle operands");
      }
      return addExpression(
          {.kind = kind, .type = type, .lhs = lhs, .rhs = *rhs});
    }

    if (expression.kind == Expr::Kind::BuiltinPow) {
      auto type = ScalarType::Float;
      if (lhsType == ScalarType::Int && *rhsType == ScalarType::Uint) {
        type = ScalarType::Int;
      } else if (lhsType == ScalarType::Int && *rhsType == ScalarType::Int &&
                 program.expressions[*rhs].kind == ExpressionKind::Constant &&
                 std::get<int64_t>(program.expressions[*rhs].constant) >= 0) {
        type = ScalarType::Int;
        MQT_OQ3_TRY_ASSIGN(convertedRhs, castExpression(*rhs, ScalarType::Uint,
                                                        expression.location));
        *rhs = convertedRhs;
      } else if (lhsType == ScalarType::Uint &&
                 (*rhsType == ScalarType::Uint ||
                  (*rhsType == ScalarType::Int &&
                   program.expressions[*rhs].kind == ExpressionKind::Constant &&
                   std::get<int64_t>(program.expressions[*rhs].constant) >=
                       0))) {
        type = ScalarType::Uint;
        MQT_OQ3_TRY_ASSIGN(convertedRhs, castExpression(*rhs, ScalarType::Uint,
                                                        expression.location));
        *rhs = convertedRhs;
      } else {
        MQT_OQ3_TRY_ASSIGN(convertedLhs, castExpression(lhs, ScalarType::Float,
                                                        expression.location));
        MQT_OQ3_TRY_ASSIGN(convertedRhs, castExpression(*rhs, ScalarType::Float,
                                                        expression.location));
        lhs = convertedLhs;
        *rhs = convertedRhs;
      }
      return addExpression(
          {.kind = kind, .type = type, .lhs = lhs, .rhs = *rhs});
    }

    auto type = ScalarType::Int;
    if (lhsType == ScalarType::Float || *rhsType == ScalarType::Float) {
      type = ScalarType::Float;
    } else if (lhsType == ScalarType::Uint || *rhsType == ScalarType::Uint) {
      type = ScalarType::Uint;
    }
    MQT_OQ3_TRY_ASSIGN(convertedLhs,
                       castExpression(lhs, type, expression.location));
    MQT_OQ3_TRY_ASSIGN(convertedRhs,
                       castExpression(*rhs, type, expression.location));
    lhs = convertedLhs;
    *rhs = convertedRhs;
    return addExpression({.kind = kind, .type = type, .lhs = lhs, .rhs = *rhs});
  }

  [[nodiscard]] FailureOr<uint64_t>
  constantWidth(const std::optional<SyntaxExpressionId> size, SMLoc location,
                StringRef description = "register width",
                bool allowEmpty = false,
                uint64_t limit = std::numeric_limits<int64_t>::max()) {
    if (!size) {
      return 1;
    }
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(*size));
    if (!isConstant) {
      return fail(location,
                  description + " must be a constant integer expression");
    }
    MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(*size));
    if (!isInteger(constant.type)) {
      return fail(location, description + " must be an integer expression");
    }
    const auto value =
        constant.type == ScalarType::Uint
            ? std::get<uint64_t>(constant.value)
            : static_cast<uint64_t>(std::get<int64_t>(constant.value));
    if ((!allowEmpty && value == 0) ||
        (constant.type == ScalarType::Int &&
         std::get<int64_t>(constant.value) < 0)) {
      return fail(location,
                  description + (allowEmpty ? " must be non-negative"
                                            : " must be greater than zero"));
    }
    if (value > limit) {
      return fail(location,
                  description + " exceeds the limit of " + Twine(limit));
    }
    return value;
  }

  [[nodiscard]] FailureOr<std::optional<uint64_t>>
  constantIndex(const SyntaxExpressionId id, const uint64_t width,
                SMLoc location) {
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(id));
    if (!isConstant) {
      return std::optional<uint64_t>{};
    }
    MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(id));
    if (!isInteger(constant.type)) {
      return fail(location, "index must be an integer expression");
    }
    auto value = asSigned(constant);
    if (!value) {
      return fail(location, "unsigned value does not fit in signed i64");
    }
    if (*value < 0) {
      *value += static_cast<int64_t>(width);
    }
    if (*value < 0) {
      return fail(location, "index is out of bounds");
    }
    return std::optional<uint64_t>(static_cast<uint64_t>(*value));
  }

  [[nodiscard]] LogicalResult analyzeTopLevelBody() {
    assert(syntax.bodyIncludeContexts.empty() ||
           syntax.body.size() == syntax.bodyIncludeContexts.size());
    for (const auto [index, id] : llvm::enumerate(syntax.body)) {
      // Repeated includes share syntax IDs but bind fresh local variables.
      sizeOfExpressions_.clear();
      if (!syntax.bodyIncludeContexts.empty()) {
        currentIncludeContext = syntax.bodyIncludeContexts[index];
      }
      if (failed(analyzeStatement(syntax.statements[id], program.body,
                                  /*global=*/true))) {
        currentIncludeContext.reset();
        return failure();
      }
    }
    currentIncludeContext.reset();
    return success();
  }

  [[nodiscard]] std::optional<ExpressionId>
  normalizeProvenIndex(ExpressionId index, uint64_t width) {
    auto form = buildAffineForm(index);
    if (!form) {
      return std::nullopt;
    }
    const bool negative = provesUpperBound(*form, llvm::DynamicAPInt(-1));
    if (negative) {
      form->constant += unsignedCoefficient(width);
    }
    if (!provesLowerBound(*form, llvm::DynamicAPInt(0)) ||
        !provesUpperBound(*form, unsignedCoefficient(width - 1))) {
      return std::nullopt;
    }
    if (isAffineConstant(*form)) {
      return addConstant({
          .type = ScalarType::Int,
          .value = static_cast<int64_t>(form->constant),
      });
    }
    const auto expanded = expandAffineScalarValues(index);
    assert(expanded && "affine indices must have expandable expressions");
    if (!negative) {
      return expanded;
    }
    return addExpression({
        .kind = ExpressionKind::Add,
        .type = ScalarType::Int,
        .lhs = *expanded,
        .rhs = addConstant(
            {.type = ScalarType::Int, .value = static_cast<int64_t>(width)}),
    });
  }

  /// Expand a bounded affine selection with a known length.
  ///
  /// Bounds and distinctness remain frontend proof obligations, including
  /// nonconstant indices. Bit-vector operations may request an empty selection
  /// for a whole-register slice instead of expanding its indices.
  [[nodiscard]] FailureOr<std::vector<ExpressionId>>
  resolveSliceIndices(const Slice& slice, uint64_t width, SMLoc location,
                      bool collapseWholeRegisterSlice = false) {
    bool positive = true;
    uint64_t stride = 1;
    if (slice.step) {
      Constant constant;
      MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(*slice.step));
      if (isConstant) {
        MQT_OQ3_TRY_ASSIGN(value, evaluateConstant(*slice.step));
        constant = value;
      } else {
        MQT_OQ3_TRY_ASSIGN(step, analyzeExpression(*slice.step));
        const auto form = buildAffineForm(step);
        if (!form || !isAffineConstant(*form)) {
          return fail(location, "register slice step must be statically known");
        }
        constant = {
            .type = ScalarType::Int,
            .value = static_cast<int64_t>(form->constant),
        };
      }
      if (!isInteger(constant.type)) {
        return fail(location,
                    "register slice step must be an integer expression");
      }
      if (constant.type == ScalarType::Uint) {
        stride = std::get<uint64_t>(constant.value);
      } else {
        const auto step = std::get<int64_t>(constant.value);
        positive = step > 0;
        // Unsigned magnitude also handles INT64_MIN without signed overflow.
        stride = positive ? static_cast<uint64_t>(step)
                          : uint64_t{0} - static_cast<uint64_t>(step);
      }
    }
    if (stride == 0) {
      return fail(location, "register slice step must not be zero");
    }
    const auto endpoint = [&](std::optional<SyntaxExpressionId> id,
                              uint64_t fallback) -> FailureOr<ExpressionId> {
      if (!id) {
        return addConstant(
            {.type = ScalarType::Int, .value = static_cast<int64_t>(fallback)});
      }
      MQT_OQ3_TRY_ASSIGN(value, constantIndex(*id, width, location));
      if (value) {
        if (*value >= width) {
          return fail(location, "register slice index is out of bounds");
        }
        return addConstant(
            {.type = ScalarType::Int, .value = static_cast<int64_t>(*value)});
      }
      MQT_OQ3_TRY_ASSIGN(index, analyzeExpression(*id));
      if (!isInteger(program.expressions[index].type)) {
        return fail(location,
                    "register slice index must be an integer expression");
      }
      const auto normalized = normalizeProvenIndex(index, width);
      if (!normalized) {
        return fail(location,
                    "cannot prove that register slice index is in bounds");
      }
      return *normalized;
    };
    MQT_OQ3_TRY_ASSIGN(start, endpoint(slice.start, positive ? 0 : width - 1));
    MQT_OQ3_TRY_ASSIGN(stop, endpoint(slice.stop, positive ? width - 1 : 0));
    const auto startForm = buildAffineForm(start);
    const auto stopForm = buildAffineForm(stop);
    assert(startForm && stopForm && "slice endpoints must be affine");
    auto difference = addAffineForms(*stopForm, negateAffineForm(*startForm));
    if (!positive) {
      difference = negateAffineForm(difference);
    }
    if (!isAffineConstant(difference)) {
      return fail(location, "register slice length must be statically known");
    }
    if (difference.constant < 0) {
      return fail(location, "register slice must not be empty");
    }
    const auto distance =
        static_cast<uint64_t>(static_cast<int64_t>(difference.constant));
    std::vector<ExpressionId> indices;
    if (collapseWholeRegisterSlice && positive && stride == 1 &&
        distance == width - 1 && isAffineConstant(*startForm) &&
        startForm->constant == 0) {
      return indices;
    }
    const auto count = distance / stride + 1;
    if (failed(checkRegisterExpansion(count, location))) {
      return failure();
    }
    indices.reserve(count);
    for (uint64_t offset = 0; offset <= distance;) {
      const auto signedOffset = positive ? static_cast<int64_t>(offset)
                                         : -static_cast<int64_t>(offset);
      if (isAffineConstant(*startForm)) {
        indices.push_back(addConstant({
            .type = ScalarType::Int,
            .value = static_cast<int64_t>(startForm->constant) + signedOffset,
        }));
      } else if (offset == 0) {
        indices.push_back(start);
      } else {
        indices.push_back(addExpression({
            .kind = ExpressionKind::Add,
            .type = ScalarType::Int,
            .lhs = start,
            .rhs =
                addConstant({.type = ScalarType::Int, .value = signedOffset}),
        }));
      }
      if (stride > distance - offset) {
        break;
      }
      offset += stride;
    }
    return indices;
  }

  [[nodiscard]] LogicalResult analyzeBody(ArrayRef<SyntaxStatementId> source,
                                          std::vector<StatementId>& destination,
                                          const bool global) {
    for (const auto id : source) {
      if (!reachable) {
        break;
      }
      if (failed(
              analyzeStatement(syntax.statements[id], destination, global))) {
        return failure();
      }
    }
    return success();
  }

  [[nodiscard]] LogicalResult
  analyzeStatement(const SyntaxStatement& statement,
                   std::vector<StatementId>& destination, const bool global) {
    return std::visit(
        [&](const auto& data) -> LogicalResult {
          using T = std::decay_t<decltype(data)>;
          if constexpr (!std::is_same_v<T, SyntaxGateCall> &&
                        !std::is_same_v<T, SyntaxFor> &&
                        !std::is_same_v<T, SyntaxWhile>) {
            if (!activeGate_.empty() &&
                !(program.openQASM2 && std::is_same_v<T, SyntaxBarrier>)) {
              return fail(
                  statement.location,
                  "gate bodies may contain only gate calls and loops over "
                  "gate calls");
            }
          }
          if constexpr (std::is_same_v<T, SyntaxStandardLibraryInclude>) {
            return activateStandardLibrary(statement.location, data.kind);
          } else if constexpr (std::is_same_v<T, SyntaxScalarDeclaration>) {
            return analyzeScalarDeclaration(statement.location, data,
                                            destination, global);
          } else if constexpr (std::is_same_v<T, SyntaxArrayDeclaration>) {
            return analyzeArrayDeclaration(statement.location, data,
                                           destination, global);
          } else if constexpr (std::is_same_v<T, SyntaxAssignment>) {
            return analyzeAssignment(statement.location, data, destination);
          } else if constexpr (std::is_same_v<T, SyntaxQubitDeclaration> ||
                               std::is_same_v<T, SyntaxBitDeclaration>) {
            return analyzeRegisterDeclaration(statement.location, data,
                                              destination, global);
          } else if constexpr (std::is_same_v<T, SyntaxMeasurement>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeMeasurement(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxDelay>) {
            if (program.openQASM2) {
              return fail(statement.location, "delay requires OpenQASM 3");
            }
            MQT_OQ3_TRY_ASSIGN(qubits, resolveQubitOperand(data.operand));
            if (qubits.size() != 1) {
              return fail(data.operand.location,
                          "delay requires a single qubit");
            }
            MQT_OQ3_TRY_ASSIGN(
                analyzed,
                addStatement(statement.location, DelayStatement{
                                                     .qubit = qubits.front(),
                                                     .duration = data.duration,
                                                     .unit = data.unit.str(),
                                                 }));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxReset>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeReset(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxBarrier>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeBarrier(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxGateCall>) {
            return analyzeGateApplication(data, destination);
          } else if constexpr (std::is_same_v<T, SyntaxGateDefinition>) {
            if (!global) {
              return fail(statement.location,
                          "gate definitions are only allowed at global scope");
            }
            return analyzeGateDefinition(statement.location, data);
          } else if constexpr (std::is_same_v<T, SyntaxSubroutineDefinition>) {
            if (!global) {
              return fail(
                  statement.location,
                  "subroutine definitions are only allowed at global scope");
            }
            return analyzeSubroutineDefinition(statement.location, data);
          } else if constexpr (std::is_same_v<T,
                                              SyntaxSubroutineCallStatement>) {
            MQT_OQ3_TRY_ASSIGN(
                call, analyzeSubroutineCall(syntax.expressions[data.call]));
            MQT_OQ3_TRY_ASSIGN(typed,
                               addStatement(statement.location,
                                            SubroutineCallStatement{call}));
            destination.push_back(typed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxReturn>) {
            return fail(
                statement.location,
                "only a final top-level subroutine return is supported");
          } else if constexpr (std::is_same_v<T, SyntaxIf>) {
            MQT_OQ3_TRY_ASSIGN(analyzed, analyzeIf(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxFor>) {
            MQT_OQ3_TRY_ASSIGN(analyzed, analyzeFor(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxBreak> ||
                               std::is_same_v<T, SyntaxContinue>) {
            constexpr bool continuing = std::is_same_v<T, SyntaxContinue>;
            if (loopExits.empty()) {
              return fail(
                  statement.location,
                  continuing
                      ? "continue requires an enclosing for or while loop"
                      : "break requires an enclosing for or while loop");
            }
            if (activePath) {
              loopExits.back().push_back({
                  .bits = initializedBits,
                  .scalars = initializedScalars,
                  .scalarGenerations = scalarGenerations,

                  .continuing = continuing,
              });
            }
            reachable = false;
            using Jump = std::conditional_t<continuing, ContinueStatement,
                                            BreakStatement>;
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               addStatement(statement.location, Jump{}));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxWhile>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeWhile(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxSwitch>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeSwitch(statement.location, data));
            destination.push_back(analyzed);
            return success();
          }
          llvm_unreachable("unknown syntax statement kind");
        },
        statement.data);
  }

  [[nodiscard]] LogicalResult
  activateStandardLibrary(SMLoc location, const StandardLibraryKind kind) {
    auto& alreadyIncluded = kind == StandardLibraryKind::StdGates
                                ? program.stdGatesIncluded
                                : program.qelib1Included;
    if (alreadyIncluded) {
      return fail(location, kind == StandardLibraryKind::StdGates
                                ? "stdgates.inc is included more than once"
                                : "qelib1.inc is included more than once");
    }
    for (const auto& gate : getGateCatalog()) {
      const bool belongsToLibrary = kind == StandardLibraryKind::StdGates
                                        ? belongsToStdGates(gate.availability)
                                        : belongsToQELib1(gate.availability);
      if (!belongsToLibrary) {
        continue;
      }
      if (customGates.contains(gate.name) || subroutines_.contains(gate.name) ||
          lookup(gate.name) != nullptr) {
        return fail(location, "standard-library gate '" + gate.name +
                                  "' is already declared");
      }
    }
    alreadyIncluded = true;
    return success();
  }

  [[nodiscard]] LogicalResult analyzeScalarDeclaration(
      SMLoc location, const SyntaxScalarDeclaration& declaration,
      std::vector<StatementId>& destination, const bool global) {
    const bool isInput = declaration.io == IOQualifier::Input;
    const bool isOutput = declaration.io == IOQualifier::Output;
    if ((isInput || isOutput) && !global) {
      return fail(location,
                  "inputs and outputs must be declared at global scope");
    }
    if (isInput && program.openQASM2) {
      return fail(location, "OpenQASM 2 does not support input declarations");
    }
    const auto type = scalarType(declaration.kind);
    if (isInput && declaration.identifier.starts_with("_mqt_")) {
      return fail(location,
                  "the '_mqt_' prefix is reserved for generated names");
    }
    if (type == ScalarType::Float && declaration.size) {
      MQT_OQ3_TRY_ASSIGN(width, constantWidth(declaration.size, location));
      if (width != 64) {
        return fail(location, "float declarations require a width of 64");
      }
    }
    unsigned integerWidth = 0;
    if (isInteger(type) && declaration.size) {
      MQT_OQ3_TRY_ASSIGN(width, bitVectorCastWidth(declaration.size, location));
      integerWidth = static_cast<unsigned>(width);
    }
    if (type == ScalarType::Angle) {
      if (isOutput) {
        return fail(location, "angle outputs are not supported");
      }
      if (!declaration.initializer) {
        return fail(location,
                    "angle declarations require a compile-time initializer");
      }
      MQT_OQ3_TRY_ASSIGN(isConstant,
                         isConstantExpression(*declaration.initializer));
      if (!isConstant) {
        return fail(location,
                    "angle declarations require a compile-time initializer");
      }
      MQT_OQ3_TRY_ASSIGN(width, angleWidth(declaration.size, location));
      MQT_OQ3_TRY_ASSIGN(initializer,
                         evaluateConstant(*declaration.initializer));
      MQT_OQ3_TRY_ASSIGN(constant,
                         convertToFixedAngle(initializer, width, location));
      return declare(location, declaration.identifier,
                     {
                         .kind = SymbolKind::Constant,
                         .type = ScalarType::Angle,
                         .constant = constant,
                     });
    }
    if (declaration.isConst) {
      MQT_OQ3_TRY_ASSIGN(isConstant,
                         declaration.initializer
                             ? isConstantExpression(*declaration.initializer)
                             : FailureOr<bool>(false));
      if (!isConstant) {
        return fail(location,
                    "const declaration requires a constant initializer");
      }
      MQT_OQ3_TRY_ASSIGN(initializer,
                         evaluateConstant(*declaration.initializer));
      MQT_OQ3_TRY_ASSIGN(constant,
                         promoteConstInitializer(initializer, type, location));
      if (integerWidth != 0) {
        const auto bits =
            type == ScalarType::Int
                ? static_cast<uint64_t>(std::get<int64_t>(constant.value))
                : std::get<uint64_t>(constant.value);
        const auto narrowed = llvm::APInt(64, bits).trunc(integerWidth);
        if (type == ScalarType::Int) {
          constant.value = narrowed.getSExtValue();
        } else {
          constant.value = narrowed.getZExtValue();
        }
        constant.integerWidth = integerWidth;
      }
      return declare(location, declaration.identifier,
                     {
                         .kind = SymbolKind::Constant,
                         .type = type,
                         .constant = constant,
                         .integerWidth = integerWidth,
                     });
    }

    const auto id = static_cast<ScalarId>(program.scalars.size());
    program.scalars.push_back({
        .type = type,
        .integerWidth = integerWidth,
        .name = declaration.identifier.str(),
        .location = getSourceLocation(location),
    });
    scalarStateSlots_.push_back(initializedScalars.size());
    initializedScalars.push_back(false);
    scalarGenerations.push_back(0);
    affineScalarValues.emplace_back();
    if (failed(declare(location, declaration.identifier,
                       {
                           .kind = SymbolKind::Scalar,
                           .type = type,
                           .id = id,
                           .constant = std::nullopt,
                           .integerWidth = integerWidth,
                       }))) {
      return failure();
    }
    if (isInput) {
      initializedScalars[scalarStateSlots_[id]] = true;
      program.inputs.push_back(id);
      return success();
    }
    if (global) {
      const ProgramOutput output{.kind = OutputKind::Scalar, .symbol = id};
      implicitOutputs.push_back(output);
      if (isOutput) {
        explicitOutputs.push_back(output);
      }
    }
    ScalarDeclarationStatement typed{
        .scalar = id,
        .initializer = std::nullopt,
        .conditionInitializer = std::nullopt,
    };
    if (declaration.initializer) {
      if (type == ScalarType::Bool) {
        MQT_OQ3_TRY_ASSIGN(conditionInitializer,
                           analyzeBoolValue(*declaration.initializer));
        typed.conditionInitializer = conditionInitializer;
      } else {
        MQT_OQ3_TRY_ASSIGN(initializer,
                           analyzeExpression(*declaration.initializer));
        MQT_OQ3_TRY_ASSIGN(
            convertedInitializer,
            castExpression(
                initializer, type,
                syntax.expressions[*declaration.initializer].location,
                integerWidth));
        typed.initializer = convertedInitializer;
        if (buildAffineForm(convertedInitializer)) {
          affineScalarValues[scalarStateSlots_[id]] =
              expandAffineScalarValues(convertedInitializer);
        }
      }
      initializedScalars[scalarStateSlots_[id]] = true;
    }
    MQT_OQ3_TRY_ASSIGN(statement, addStatement(location, typed));
    destination.push_back(statement);
    return success();
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeArrayValue(ArrayId array, SyntaxExpressionId value) {
    const auto& declaration = program.arrays[array];
    return analyzeElementValue(declaration.type, declaration.elementWidth,
                               value);
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeElementValue(ScalarType type, unsigned width,
                      SyntaxExpressionId value) {
    const auto location = syntax.expressions[value].location;
    if (type == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(value));
      if (!isConstant) {
        return fail(location, "angle values require compile-time values");
      }
      MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(value));
      MQT_OQ3_TRY_ASSIGN(converted,
                         convertToFixedAngle(constant, width, location));
      return addConstant(converted);
    }
    if (type == ScalarType::Bool) {
      MQT_OQ3_TRY_ASSIGN(condition, analyzeBoolValue(value));
      return addExpression({
          .kind = ExpressionKind::Condition,
          .type = ScalarType::Bool,
          .condition = condition,
      });
    }
    MQT_OQ3_TRY_ASSIGN(expression, analyzeExpression(value));
    return castExpression(expression, type, location, width);
  }

  [[nodiscard]] bool isRuntimeAngle(ExpressionId value) const {
    const auto& expression = program.expressions[value];
    return (expression.kind == ExpressionKind::ArrayLoad ||
            expression.kind == ExpressionKind::Variable) &&
           expression.type == ScalarType::Angle;
  }

  [[nodiscard]] LogicalResult
  analyzeArrayInitializer(ArrayId array,
                          const SyntaxArrayInitializer& initializer,
                          size_t dimension, std::vector<ExpressionId>& values) {
    const auto& shape = program.arrays[array].shape;
    if (dimension == shape.size()) {
      const auto* value = std::get_if<SyntaxExpressionId>(&initializer.value);
      if (value == nullptr) {
        return fail(initializer.location,
                    "array initializer requires a scalar element");
      }
      MQT_OQ3_TRY_ASSIGN(converted, analyzeArrayValue(array, *value));
      values.push_back(converted);
      return success();
    }
    const auto* elements =
        std::get_if<std::vector<SyntaxArrayInitializer>>(&initializer.value);
    if (elements == nullptr ||
        elements->size() != static_cast<size_t>(shape[dimension])) {
      return fail(
          initializer.location,
          "array initializer length must match each declared dimension");
    }
    for (const auto& element : *elements) {
      if (failed(
              analyzeArrayInitializer(array, element, dimension + 1, values))) {
        return failure();
      }
    }
    return success();
  }

  [[nodiscard]] FailureOr<std::vector<ArraySelection>>
  analyzeArraySelection(ArrayId array, std::optional<SyntaxExpressionId> index,
                        ArrayRef<SyntaxExpressionId> additional,
                        SMLoc location) {
    const auto& shape = program.arrays[array].shape;
    const auto count = index ? additional.size() + 1 : 0;
    if (count > shape.size()) {
      return fail(location,
                  "array element access requires one index per dimension");
    }
    std::vector<ArraySelection> selection;
    for (const auto [dimension, extent] : llvm::enumerate(shape)) {
      if (dimension >= count) {
        ArraySelection whole{
            .offset = addConstant({
                .type = ScalarType::Int,
                .value = int64_t{0},
            }),
            .size = extent,
        };
        if (extent < 0) {
          whole.runtime = ArrayRange{
              .step =
                  addConstant({.type = ScalarType::Int, .value = int64_t{1}}),
          };
        }
        selection.push_back(whole);
        continue;
      }
      const auto id = dimension == 0 ? *index : additional[dimension - 1];
      const auto& expression = syntax.expressions[id];
      if (expression.kind != Expr::Kind::Range) {
        MQT_OQ3_TRY_ASSIGN(offset, analyzeArrayIndex(id, extent, location));
        selection.push_back({.offset = offset});
        continue;
      }
      const auto constant = [&](std::optional<SyntaxExpressionId> bound,
                                int64_t fallback) -> FailureOr<int64_t> {
        if (!bound) {
          return fallback;
        }
        MQT_OQ3_TRY_ASSIGN(value, evaluateConstant(*bound));
        if (!isInteger(value.type) || !asSigned(value)) {
          return fail(location,
                      "array range requires integers that fit in i64");
        }
        return *asSigned(value);
      };
      bool runtime = extent < 0;
      for (const auto bound :
           {expression.lhs, expression.rhs, expression.step}) {
        if (bound) {
          MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(*bound));
          runtime |= !isConstant;
        }
      }
      if (runtime) {
        ArrayRange range;
        if (expression.lhs) {
          MQT_OQ3_TRY_ASSIGN(
              start, analyzeArrayIndex(*expression.lhs, extent, location));
          range.start = start;
        }
        if (expression.rhs) {
          MQT_OQ3_TRY_ASSIGN(
              stop, analyzeArrayIndex(*expression.rhs, extent, location));
          range.stop = stop;
        }
        MQT_OQ3_TRY_ASSIGN(constantStep,
                           expression.step
                               ? isConstantExpression(*expression.step)
                               : FailureOr<bool>(true));
        if (constantStep) {
          MQT_OQ3_TRY_ASSIGN(step, constant(expression.step, 1));
          if (step == 0) {
            return fail(location, "array range step must not be zero");
          }
          range.step = addConstant({.type = ScalarType::Int, .value = step});
        } else {
          MQT_OQ3_TRY_ASSIGN(step, analyzeExpression(*expression.step));
          if (!isInteger(program.expressions[step].type)) {
            return fail(location, "array range step must be an integer");
          }
          range.step = step;
        }
        selection.push_back({.size = -1, .runtime = range});
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(stride, constant(expression.step, 1));
      if (stride == 0) {
        return fail(location, "array range step must not be zero");
      }
      if (extent == 0 && !expression.lhs && !expression.rhs) {
        selection.push_back({
            .offset =
                addConstant({.type = ScalarType::Int, .value = int64_t{0}}),
            .size = 0,
        });
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(start,
                         constant(expression.lhs, stride > 0 ? 0 : extent - 1));
      MQT_OQ3_TRY_ASSIGN(stop,
                         constant(expression.rhs, stride > 0 ? extent - 1 : 0));
      start += start < 0 ? extent : 0;
      stop += stop < 0 ? extent : 0;
      if (start < 0 || start >= extent || stop < 0 || stop >= extent) {
        return fail(location, "array range is out of bounds");
      }
      if ((stride > 0 && start > stop) || (stride < 0 && start < stop)) {
        return fail(location, "array range must not be empty");
      }
      const auto size = 1 + (stop - start) / stride;
      selection.push_back({
          .offset = addConstant({.type = ScalarType::Int, .value = start}),
          .size = size,
          // A one-element range has no observable stride.
          .stride = size == 1 ? 1 : stride,
      });
    }
    return selection;
  }

  [[nodiscard]] FailureOr<ArrayCopySource>
  analyzeArraySource(const SyntaxExpression& expression, SMLoc location,
                     StringRef diagnostic) {
    const auto* symbol = (expression.kind == Expr::Kind::Identifier ||
                          expression.kind == Expr::Kind::Index ||
                          expression.kind == Expr::Kind::Slice)
                             ? lookup(expression.identifier)
                             : nullptr;
    if (symbol == nullptr || symbol->kind != SymbolKind::Array) {
      return fail(location, diagnostic);
    }
    MQT_OQ3_TRY_ASSIGN(indices,
                       analyzeArraySelection(symbol->id, expression.lhs,
                                             expression.additionalIndices,
                                             expression.location));
    return ArrayCopySource{.array = symbol->id, .indices = std::move(indices)};
  }

  [[nodiscard]] static SmallVector<int64_t>
  selectedShape(ArrayRef<ArraySelection> selection) {
    SmallVector<int64_t> result;
    for (const auto& index : selection) {
      if (!index.isScalar()) {
        result.push_back(index.size);
      }
    }
    return result;
  }

  [[nodiscard]] FailureOr<ExpressionId> analyzeSizeOf(SyntaxExpressionId id) {
    if (const auto found = sizeOfExpressions_.find(id);
        found != sizeOfExpressions_.end()) {
      return found->second;
    }
    const auto& expression = syntax.expressions[id];
    MQT_OQ3_TRY_ASSIGN(
        source, analyzeArraySource(
                    syntax.expressions[*expression.lhs], expression.location,
                    "sizeof requires an array or subarray argument"));
    SmallVector<size_t> dimensions;
    for (const auto [dimension, index] : llvm::enumerate(source.indices)) {
      if (!index.isScalar()) {
        dimensions.push_back(dimension);
      }
    }
    if (dimensions.empty()) {
      return fail(expression.location,
                  "sizeof requires an array or subarray argument");
    }
    int64_t dimension = 0;
    if (expression.rhs) {
      MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(*expression.rhs));
      if (!isConstant) {
        return fail(expression.location,
                    "sizeof dimension must be a compile-time integer");
      }
      MQT_OQ3_TRY_ASSIGN(value, evaluateConstant(*expression.rhs));
      if (!isInteger(value.type) || !asSigned(value)) {
        return fail(expression.location,
                    "sizeof dimension must be an integer that fits in i64");
      }
      dimension = *asSigned(value);
    }
    if (dimension < 0 || std::cmp_greater_equal(dimension, dimensions.size())) {
      return fail(expression.location, "sizeof dimension is out of bounds");
    }
    const auto sourceDimension = dimensions[dimension];
    const auto& index = source.indices[sourceDimension];
    ExpressionId size = 0;
    if (index.runtime) {
      const auto query = static_cast<uint32_t>(program.arraySizeQueries.size());
      program.arraySizeQueries.push_back({
          .range = *index.runtime,
          .extent = program.arrays[source.array].shape[sourceDimension],
          .array = source.array,
          .dimension = static_cast<uint32_t>(sourceDimension),
      });
      size = addExpression({
          .kind = ExpressionKind::ArraySize,
          .type = ScalarType::Uint,
          .arraySizeQuery = query,
      });
    } else {
      size = addConstant({
          .type = ScalarType::Uint,
          .value = static_cast<uint64_t>(index.size),
      });
    }
    sizeOfExpressions_.try_emplace(id, size);
    return size;
  }

  /// Return false for a dynamic selection or a rejected contiguous run.
  template <typename Visitor>
  [[nodiscard]] bool visitArraySelectionRuns(ArrayId array,
                                             ArrayRef<ArraySelection> selection,
                                             const Visitor& visit) const {
    SmallVector<int64_t> offsets;
    for (const auto& index : selection) {
      if (index.runtime) {
        return false;
      }
      const auto& offset = program.expressions[index.offset];
      if (offset.kind != ExpressionKind::Constant) {
        return false;
      }
      offsets.push_back(std::get<int64_t>(offset.constant));
    }
    const auto& shape = program.arrays[array].shape;
    const auto traverse = [&](auto&& self, size_t dimension,
                              int64_t offset) -> bool {
      const auto& index = selection[dimension];
      const auto first = offset * shape[dimension] + offsets[dimension];
      const auto size = (index.isScalar() ? 1 : index.size);
      if (dimension + 1 == selection.size() && index.stride == 1) {
        return visit(static_cast<unsigned>(first),
                     static_cast<unsigned>(first + size));
      }
      for (int64_t i = 0; i < size; ++i) {
        const auto selected = first + i * index.stride;
        const auto accepted = dimension + 1 == selection.size()
                                  ? visit(static_cast<unsigned>(selected),
                                          static_cast<unsigned>(selected + 1))
                                  : self(self, dimension + 1, selected);
        if (!accepted) {
          return false;
        }
      }
      return true;
    };
    return traverse(traverse, 0, 0);
  }

  [[nodiscard]] LogicalResult
  analyzeArrayCopy(ArrayId target, std::vector<ArraySelection> targetIndices,
                   SyntaxExpressionId value, SMLoc location,
                   std::vector<StatementId>& destination) {
    const auto targetShape = selectedShape(targetIndices);
    const auto mismatch = [&] {
      return fail(location,
                  "array copy requires matching shapes and element types");
    };
    const auto& to = program.arrays[target];
    std::vector<ArrayCopySource> sources;
    SmallVector<SyntaxExpressionId> pending{value};
    int64_t extent = 0;
    while (!pending.empty()) {
      const auto& expression = syntax.expressions[pending.pop_back_val()];
      if (expression.kind == Expr::Kind::Concat) {
        pending.push_back(*expression.rhs);
        pending.push_back(*expression.lhs);
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(
          source, analyzeArraySource(
                      expression, location,
                      "array copy requires an array or subarray source"));
      const auto shape = selectedShape(source.indices);
      const auto& from = program.arrays[source.array];
      if (shape.empty() || shape.size() != targetShape.size() ||
          from.type != to.type ||
          (from.elementWidth == 0 ? 64 : from.elementWidth) !=
              (to.elementWidth == 0 ? 64 : to.elementWidth)) {
        return mismatch();
      }
      for (size_t dimension = 1; dimension < shape.size(); ++dimension) {
        if (shape[dimension] >= 0 && targetShape[dimension] >= 0 &&
            shape[dimension] != targetShape[dimension]) {
          return mismatch();
        }
      }
      extent = extent < 0 || shape.front() < 0 ? -1 : extent + shape.front();
      if (std::cmp_greater(extent, ARRAY_ELEMENT_LIMIT)) {
        return mismatch();
      }
      const auto& initialized =
          *initializedBits[arrayStateSlots_[source.array]];
      if (!initialized.all() &&
          !visitArraySelectionRuns(
              source.array, source.indices, [&](unsigned first, unsigned last) {
                return initialized.find_first_unset_in(first, last) == -1;
              })) {
        return fail(location, "array copy source has uninitialized elements");
      }
      sources.push_back(std::move(source));
    }
    if (extent >= 0 && targetShape.front() >= 0 &&
        extent != targetShape.front()) {
      return mismatch();
    }
    if (!initializedBits[arrayStateSlots_[target]]->all()) {
      BitInitialization* initialized = nullptr;
      std::ignore = visitArraySelectionRuns(
          target, targetIndices, [&](unsigned first, unsigned last) {
            if (initialized == nullptr) {
              initialized = &mutableBitInitialization(arrayStateSlots_[target]);
            }
            if (last == first + 1) {
              initialized->set(first);
            } else {
              initialized->set(first, last);
            }
            return true;
          });
    }
    MQT_OQ3_TRY_ASSIGN(
        statement,
        addStatement(location, ArrayCopyStatement{
                                   .sources = std::move(sources),
                                   .target = target,
                                   .targetIndices = std::move(targetIndices),
                               }));
    destination.push_back(statement);
    return success();
  }

  [[nodiscard]] LogicalResult
  analyzeArrayDeclaration(SMLoc location,
                          const SyntaxArrayDeclaration& declaration,
                          std::vector<StatementId>& destination, bool global) {
    if (program.openQASM2) {
      return fail(location, "array declarations require OpenQASM 3");
    }
    if (!global) {
      return fail(location, "arrays must be declared at global scope");
    }
    std::vector<int64_t> shape;
    for (const auto dimension : declaration.dimensions) {
      MQT_OQ3_TRY_ASSIGN(
          extent, constantWidth(dimension, location, "array dimension",
                                /*allowEmpty=*/true, ARRAY_ELEMENT_LIMIT));
      shape.push_back(static_cast<int64_t>(extent));
    }
    uint64_t length = llvm::is_contained(shape, 0) ? 0 : 1;
    for (const auto dimension : shape) {
      const auto extent = static_cast<uint64_t>(dimension);
      if (extent != 0 && length > ARRAY_ELEMENT_LIMIT / extent) {
        return fail(location, "array element count exceeds the limit of " +
                                  Twine(ARRAY_ELEMENT_LIMIT));
      }
      length *= extent;
    }
    if (length > ARRAY_ELEMENT_LIMIT - totalArrayElements) {
      return fail(location, "total array elements exceed the limit of " +
                                Twine(ARRAY_ELEMENT_LIMIT));
    }
    totalArrayElements += length;
    const auto type = scalarType(declaration.kind);
    unsigned width = 0;
    if (type == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(bits, angleWidth(declaration.elementWidth, location));
      width = bits;
    } else if (declaration.elementWidth) {
      if (type == ScalarType::Bool) {
        return fail(location, "bool array elements do not have a width");
      }
      MQT_OQ3_TRY_ASSIGN(
          bits, bitVectorCastWidth(declaration.elementWidth, location));
      if (type == ScalarType::Float && bits != 64) {
        return fail(location, "float array elements support only width 64");
      }
      width = static_cast<unsigned>(bits);
    }
    const auto id = static_cast<ArrayId>(program.arrays.size());
    program.arrays.push_back({
        .type = type,
        .elementWidth = width,
        .shape = std::move(shape),
        .name = declaration.identifier.str(),
        .location = getSourceLocation(location),
    });
    arrayStateSlots_.push_back(initializedBits.size());
    arraysWithInitializers_.push_back(false);
    initializedBits.push_back(
        std::make_shared<BitInitialization>(length, false));
    if (failed(declare(location, declaration.identifier,
                       {
                           .kind = SymbolKind::Array,
                           .type = type,
                           .id = id,
                           .constant = std::nullopt,
                       }))) {
      return failure();
    }
    ArrayDeclarationStatement typed{.array = id, .initializer = {}};
    std::optional<SyntaxExpressionId> copySource;
    if (declaration.initializer) {
      if (const auto* value = std::get_if<SyntaxExpressionId>(
              &declaration.initializer->value)) {
        copySource = *value;
      } else {
        typed.initializer.reserve(length);
        if (failed(analyzeArrayInitializer(id, *declaration.initializer, 0,
                                           typed.initializer))) {
          return failure();
        }
        mutableBitInitialization(arrayStateSlots_[id]).set();
      }
    }
    MQT_OQ3_TRY_ASSIGN(statement, addStatement(location, std::move(typed)));
    destination.push_back(statement);
    if (copySource) {
      MQT_OQ3_TRY_ASSIGN(selection,
                         analyzeArraySelection(id, std::nullopt, {}, location));
      if (failed(analyzeArrayCopy(id, std::move(selection), *copySource,
                                  location, destination))) {
        return failure();
      }
    }
    if (declaration.initializer) {
      arraysWithInitializers_.set(id);
    }
    return success();
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeArrayIndex(SyntaxExpressionId source, int64_t length, SMLoc location) {
    if (length < 0) {
      MQT_OQ3_TRY_ASSIGN(dynamic, analyzeExpression(source));
      if (!isInteger(program.expressions[dynamic].type)) {
        return fail(location, "array index must be an integer expression");
      }
      return dynamic;
    }
    MQT_OQ3_TRY_ASSIGN(
        constant,
        constantIndex(source, static_cast<uint64_t>(length), location));
    if (constant) {
      if (std::cmp_greater_equal(*constant, length)) {
        return fail(location, "array index is out of bounds");
      }
      return addConstant(
          {.type = ScalarType::Int, .value = static_cast<int64_t>(*constant)});
    }
    MQT_OQ3_TRY_ASSIGN(dynamic, analyzeExpression(source));
    if (!isInteger(program.expressions[dynamic].type)) {
      return fail(location, "array index must be an integer expression");
    }
    return dynamic;
  }

  [[nodiscard]] FailureOr<std::vector<ExpressionId>>
  analyzeArrayIndices(ArrayId array, std::optional<SyntaxExpressionId> index,
                      ArrayRef<SyntaxExpressionId> additional, SMLoc location) {
    if (!index) {
      return fail(location, "array access requires an element index");
    }
    const auto& shape = program.arrays[array].shape;
    const auto count = index ? additional.size() + 1 : 0;
    if (count != shape.size()) {
      return fail(location,
                  "array element access requires one index per dimension");
    }
    std::vector<ExpressionId> indices;
    for (size_t dimension = 0; dimension < count; ++dimension) {
      const auto source = dimension == 0 ? *index : additional[dimension - 1];
      const auto length = shape[dimension];
      MQT_OQ3_TRY_ASSIGN(value, analyzeArrayIndex(source, length, location));
      indices.push_back(value);
    }
    return indices;
  }

  [[nodiscard]] std::optional<size_t>
  constantArrayOffset(ArrayId array, ArrayRef<ExpressionId> indices) const {
    if (program.arrays[array].borrowed) {
      return std::nullopt;
    }
    size_t offset = 0;
    for (const auto [dimension, index] : llvm::enumerate(indices)) {
      const auto& expression = program.expressions[index];
      if (expression.kind != ExpressionKind::Constant) {
        return std::nullopt;
      }
      offset =
          offset * static_cast<size_t>(program.arrays[array].shape[dimension]) +
          static_cast<size_t>(std::get<int64_t>(expression.constant));
    }
    return offset;
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeArrayLoad(ArrayId array, const SyntaxExpression& expression) {
    if (!activeGate_.empty()) {
      return fail(expression.location,
                  "gate definitions cannot capture array entries");
    }
    MQT_OQ3_TRY_ASSIGN(indices,
                       analyzeArrayIndices(array, expression.lhs,
                                           expression.additionalIndices,
                                           expression.location));
    const auto& initialized = *initializedBits[arrayStateSlots_[array]];
    if (const auto offset = constantArrayOffset(array, indices)) {
      if (!initialized[*offset]) {
        return fail(expression.location, "array element is uninitialized");
      }
    } else if (!arraysWithInitializers_[array] && !initialized.all()) {
      return fail(expression.location,
                  "dynamic array index may read an uninitialized element");
    }
    const auto& declaration = program.arrays[array];
    return addExpression({
        .kind = ExpressionKind::ArrayLoad,
        .type = declaration.type,
        .array = array,
        .indices = std::move(indices),
        .integerWidth =
            isInteger(declaration.type) ? declaration.elementWidth : 0,
    });
  }

  void markBitInitialized(const frontend::BitReference& target) {
    if (!target.dynamicIndex) {
      markElementInitialized(registerStateSlots_[target.reg], target.index);
    }
  }

  [[nodiscard]] LogicalResult
  analyzeAssignment(SMLoc location, const SyntaxAssignment& assignment,
                    std::vector<StatementId>& destination) {
    const auto* symbol = lookup(assignment.target.identifier);
    if (symbol != nullptr && symbol->kind == SymbolKind::Array) {
      const auto array = symbol->id;
      if (program.arrays[array].readonly) {
        return fail(location,
                    "cannot write through a readonly array reference");
      }
      std::vector<ExpressionId> indices;
      std::optional<ExpressionId> compoundLhs;
      llvm::SaveAndRestore lhsScope(assignmentLhs_);
      if (assignment.compoundLhs && assignment.target.index) {
        MQT_OQ3_TRY_ASSIGN(lhs, analyzeExpression(*assignment.compoundLhs));
        compoundLhs = lhs;
        indices = program.expressions[lhs].indices;
        assignmentLhs_ = std::pair(*assignment.compoundLhs, lhs);
      } else {
        MQT_OQ3_TRY_ASSIGN(selection,
                           analyzeArraySelection(
                               array, assignment.target.index,
                               assignment.target.additionalIndices, location));
        if (llvm::any_of(selection,
                         [](const auto& index) { return !index.isScalar(); })) {
          return analyzeArrayCopy(array, std::move(selection), assignment.value,
                                  location, destination);
        }
        for (const auto& index : selection) {
          indices.push_back(index.offset);
        }
      }
      MQT_OQ3_TRY_ASSIGN(value, analyzeArrayValue(array, assignment.value));
      if (const auto offset = constantArrayOffset(array, indices)) {
        markElementInitialized(arrayStateSlots_[array], *offset);
      }
      MQT_OQ3_TRY_ASSIGN(
          statement, addStatement(location, ArrayAssignmentStatement{
                                                .array = array,
                                                .indices = std::move(indices),
                                                .value = value,
                                                .compoundLhs = compoundLhs,
                                            }));
      destination.push_back(statement);
      return success();
    }
    if (symbol != nullptr && symbol->kind == SymbolKind::Scalar) {
      if (assignment.target.index || assignment.target.slice) {
        return fail(location, "scalar assignments cannot have an index");
      }
      ScalarAssignmentStatement typed{
          .scalar = symbol->id,
          .value = std::nullopt,
          .condition = std::nullopt,
      };
      if (symbol->type == ScalarType::Bool) {
        MQT_OQ3_TRY_ASSIGN(condition, analyzeBoolValue(assignment.value));
        typed.condition = condition;
        affineScalarValues[scalarStateSlots_[symbol->id]].reset();
      } else if (symbol->type == ScalarType::Angle) {
        MQT_OQ3_TRY_ASSIGN(value,
                           analyzeElementValue(symbol->type, symbol->angleWidth,
                                               assignment.value));
        typed.value = value;
      } else {
        MQT_OQ3_TRY_ASSIGN(value, analyzeExpression(assignment.value));
        MQT_OQ3_TRY_ASSIGN(
            convertedValue,
            castExpression(value, symbol->type,
                           syntax.expressions[assignment.value].location,
                           symbol->integerWidth));
        typed.value = convertedValue;
        affineScalarValues[scalarStateSlots_[symbol->id]] =
            buildAffineForm(convertedValue)
                ? expandAffineScalarValues(convertedValue)
                : std::nullopt;
      }
      initializedScalars[scalarStateSlots_[symbol->id]] = true;
      ++scalarGenerations[scalarStateSlots_[symbol->id]];
      MQT_OQ3_TRY_ASSIGN(statement, addStatement(location, typed));
      destination.push_back(statement);
      return success();
    }
    if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
        program.registers[symbol->id].kind != RegisterKind::Bit) {
      return fail(location,
                  "cannot assign to '" + assignment.target.identifier + "'");
    }
    const auto targetReg = static_cast<RegisterId>(symbol->id);
    if ((!assignment.target.index || assignment.target.slice) &&
        !program.registers[targetReg].isScalar) {
      auto width = program.registers[targetReg].width;
      std::vector<frontend::BitReference> selection;
      if (assignment.target.slice) {
        MQT_OQ3_TRY_ASSIGN(targets,
                           resolveBits(assignment.target,
                                       /*collapseWholeRegisterSlice=*/true));
        selection = std::move(targets);
        if (!selection.empty()) {
          width = selection.size();
        }
      }
      MQT_OQ3_TRY_ASSIGN(bitVector,
                         analyzeBitVectorExpression(assignment.value, width));
      if (selection.empty()) {
        mutableBitInitialization(registerStateSlots_[targetReg]).set();
      } else {
        for (const auto& target : selection) {
          markBitInitialized(target);
        }
      }
      MQT_OQ3_TRY_ASSIGN(
          statement,
          addStatement(location, BitVectorAssignmentStatement{
                                     .target = targetReg,
                                     .value = bitVector,
                                     .selection = std::move(selection),
                                 }));
      destination.push_back(statement);
      return success();
    }
    MQT_OQ3_TRY_ASSIGN(targets, resolveBits(assignment.target));
    if (targets.size() > 1) {
      return fail(
          location,
          "whole-register bit assignment requires a bit-register value");
    }
    MQT_OQ3_TRY_ASSIGN(condition, analyzeBoolValue(assignment.value));
    markBitInitialized(targets.front());
    MQT_OQ3_TRY_ASSIGN(
        statement,
        addStatement(location, BitAssignmentStatement{.target = targets.front(),
                                                      .value = condition}));
    destination.push_back(statement);
    return success();
  }

  [[nodiscard]] LogicalResult analyzeRegisterDeclaration(
      SMLoc location, StringRef identifier,
      const std::optional<SyntaxExpressionId> size,
      const std::optional<SyntaxExpressionId> initializer, const bool output,
      const bool isQubit, std::vector<StatementId>& destination,
      const bool global) {
    if (isQubit && !global) {
      return fail(location, "qubits must be declared at global scope");
    }
    if (!isQubit && output && !global) {
      return fail(location, "outputs must be declared at global scope");
    }
    // Quantum register shapes use signed i64. Bit-register expressions and
    // outputs must also fit in an MLIR integer type.
    MQT_OQ3_TRY_ASSIGN(
        width,
        constantWidth(size, location,
                      isQubit ? "qubit register width" : "bit register width",
                      /*allowEmpty=*/false,
                      isQubit ? std::numeric_limits<int64_t>::max()
                              : IntegerType::kMaxWidth));
    const auto id = static_cast<RegisterId>(program.registers.size());
    const bool zeroInitialize = !isQubit && program.openQASM2;
    program.registers.push_back({
        .kind = isQubit ? RegisterKind::Qubit : RegisterKind::Bit,
        .name = identifier.str(),
        .width = width,
        .isScalar = !size.has_value(),
        .location = getSourceLocation(location),
        .zeroInitialize = zeroInitialize,
    });
    registerStateSlots_.push_back(initializedBits.size());
    initializedBits.push_back(std::make_shared<BitInitialization>(
        isQubit ? 0 : width, zeroInitialize));
    if (failed(declare(location, identifier,
                       {
                           .kind = SymbolKind::Register,
                           .id = id,
                           .constant = std::nullopt,
                       }))) {
      return failure();
    }
    if (!isQubit && global) {
      const ProgramOutput programOutput{
          .kind = OutputKind::BitRegister,
          .symbol = id,
      };
      implicitOutputs.push_back(programOutput);
      if (output || program.openQASM2) {
        explicitOutputs.push_back(programOutput);
      }
    }
    MQT_OQ3_TRY_ASSIGN(statement,
                       addStatement(location, DeclarationStatement{.reg = id}));
    destination.push_back(statement);
    if (!isQubit && initializer) {
      return analyzeAssignment(location,
                               SyntaxAssignment{
                                   .target =
                                       BitReference{
                                           .location = location,
                                           .identifier = identifier,
                                           .index = std::nullopt,
                                       },
                                   .value = *initializer,
                               },
                               destination);
    }
    return success();
  }

  [[nodiscard]] LogicalResult analyzeRegisterDeclaration(
      SMLoc location, const SyntaxQubitDeclaration& declaration,
      std::vector<StatementId>& destination, const bool global) {
    return analyzeRegisterDeclaration(location, declaration.identifier,
                                      declaration.size, std::nullopt, false,
                                      true, destination, global);
  }

  [[nodiscard]] LogicalResult analyzeRegisterDeclaration(
      SMLoc location, const SyntaxBitDeclaration& declaration,
      std::vector<StatementId>& destination, const bool global) {
    return analyzeRegisterDeclaration(location, declaration.identifier,
                                      declaration.size, declaration.initializer,
                                      declaration.output, false, destination,
                                      global);
  }

  [[nodiscard]] LogicalResult
  analyzeSubroutineDefinition(SMLoc location,
                              const SyntaxSubroutineDefinition& declaration) {
    if (program.openQASM2) {
      return fail(location, "OpenQASM 2 does not support subroutines");
    }
    if (lookup(declaration.identifier) != nullptr ||
        customGates.contains(declaration.identifier) ||
        subroutines_.contains(declaration.identifier) ||
        builtinConstant(declaration.identifier) ||
        getMathFunctionKind(declaration.identifier) ||
        lookupGate(declaration.identifier) != nullptr) {
      return fail(location, "subroutine name '" + declaration.identifier +
                                "' is already declared or reserved");
    }
    SubroutineDefinition definition{
        .name = declaration.identifier.str(),
        .location = getSourceLocation(location),
    };
    if (declaration.result) {
      MQT_OQ3_TRY_ASSIGN(type,
                         analyzeSubroutineType(*declaration.result, location));
      definition.result = type;
    }
    const SyntaxReturn* finalReturn = nullptr;
    if (!declaration.body.empty()) {
      finalReturn = std::get_if<SyntaxReturn>(
          &syntax.statements[declaration.body.back()].data);
    }
    if (definition.result && (finalReturn == nullptr || !finalReturn->value)) {
      return fail(location,
                  "value-returning subroutine requires a final return value");
    }
    if (!definition.result && finalReturn != nullptr && finalReturn->value) {
      return fail(location, "void subroutine cannot return a value");
    }
    auto body = ArrayRef(declaration.body);
    if (finalReturn != nullptr) {
      body = body.drop_back();
    }
    SmallVector<SyntaxStatementId> pending(body);
    while (!pending.empty()) {
      const auto& statement = syntax.statements[pending.pop_back_val()];
      const auto supported = std::visit(
          [&](const auto& data) -> LogicalResult {
            using T = std::decay_t<decltype(data)>;
            if constexpr (std::is_same_v<T, SyntaxReturn>) {
              return fail(
                  statement.location,
                  "only a final top-level subroutine return is supported");
            } else if constexpr (std::is_same_v<T, SyntaxGateCall> ||
                                 std::is_same_v<T, SyntaxMeasurement> ||
                                 std::is_same_v<T, SyntaxReset> ||
                                 std::is_same_v<T, SyntaxDelay> ||
                                 std::is_same_v<T, SyntaxBarrier> ||
                                 std::is_same_v<T, SyntaxQubitDeclaration>) {
              return fail(
                  statement.location,
                  "quantum statements are not supported in scalar subroutines");
            } else if constexpr (std::is_same_v<T, SyntaxArrayDeclaration>) {
              return fail(
                  statement.location,
                  "local arrays are not supported in scalar subroutines");
            } else if constexpr (std::is_same_v<T,
                                                SyntaxSubroutineDefinition> ||
                                 std::is_same_v<T, SyntaxGateDefinition>) {
              return fail(
                  statement.location,
                  "function definitions are only allowed at global scope");
            } else if constexpr (std::is_same_v<T, SyntaxIf>) {
              llvm::append_range(pending, data.thenStatements);
              llvm::append_range(pending, data.elseStatements);
            } else if constexpr (std::is_same_v<T, SyntaxFor> ||
                                 std::is_same_v<T, SyntaxWhile>) {
              llvm::append_range(pending, data.body);
            } else if constexpr (std::is_same_v<T, SyntaxSwitch>) {
              llvm::append_range(pending, data.defaultStatements);
              for (const auto& branch : data.cases) {
                llvm::append_range(pending, branch.body);
              }
            }
            return success();
          },
          statement.data);
      if (failed(supported)) {
        return failure();
      }
    }
    const bool entryReachable = reachable;
    const bool entryActive = activePath;
    enterScope();
    activeSubroutine_ = declaration.identifier;
    auto scopeGuard = llvm::scope_exit([&] {
      activeSubroutine_ = {};
      reachable = entryReachable;
      activePath = entryActive;
      leaveScope();
    });
    for (const auto& parameter : declaration.parameters) {
      MQT_OQ3_TRY_ASSIGN(type, analyzeSubroutineType(parameter.type, location));
      std::vector<StatementId> ignored;
      uint32_t symbol = 0;
      if (type.array) {
        symbol = static_cast<ArrayId>(program.arrays.size());
        program.arrays.push_back({
            .type = type.scalar,
            .elementWidth = type.width,
            .shape = type.array->shape,
            .name = parameter.identifier.str(),
            .location = getSourceLocation(location),
            .borrowed = true,
            .readonly = type.array->readonly,
        });
        arrayStateSlots_.push_back(initializedBits.size());
        arraysWithInitializers_.push_back(true);
        // Callers establish complete initialization for each borrowed view.
        initializedBits.push_back(std::make_shared<BitInitialization>(1, true));
        if (failed(declare(location, parameter.identifier,
                           {
                               .kind = SymbolKind::Array,
                               .type = type.scalar,
                               .id = symbol,
                           }))) {
          return failure();
        }
      } else if (type.bitVector) {
        symbol = static_cast<RegisterId>(program.registers.size());
        if (failed(analyzeRegisterDeclaration(
                location, parameter.identifier, parameter.type.width,
                std::nullopt, false, false, ignored, false))) {
          return failure();
        }
        mutableBitInitialization(registerStateSlots_[symbol]).set();
      } else {
        symbol = static_cast<ScalarId>(program.scalars.size());
        if (failed(
                analyzeScalarDeclaration(location,
                                         {
                                             .kind = parameter.type.scalar,
                                             .identifier = parameter.identifier,
                                             .size = parameter.type.width,
                                         },
                                         ignored, false))) {
          return failure();
        }
        initializedScalars[scalarStateSlots_[symbol]] = true;
      }
      definition.parameters.push_back(
          {.type = std::move(type), .symbol = symbol});
    }
    if (failed(analyzeBody(body, definition.body, false))) {
      return failure();
    }
    if (finalReturn != nullptr) {
      ReturnStatement result;
      if (finalReturn->value) {
        MQT_OQ3_TRY_ASSIGN(value, analyzeSubroutineValue(*finalReturn->value,
                                                         *definition.result));
        result.value = value;
      }
      MQT_OQ3_TRY_ASSIGN(
          typed,
          addStatement(syntax.statements[declaration.body.back()].location,
                       result));
      definition.body.push_back(typed);
    }
    subroutines_.try_emplace(declaration.identifier,
                             static_cast<uint32_t>(program.subroutines.size()));
    program.subroutines.push_back(std::move(definition));
    return success();
  }

  [[nodiscard]] FailureOr<SubroutineType>
  analyzeSubroutineType(const SyntaxSubroutineType& syntaxType,
                        SMLoc location) {
    SubroutineType type{
        .bitVector = syntaxType.bitVector,
        .scalarBit = syntaxType.bitVector && !syntaxType.width,
        .scalar = scalarType(syntaxType.scalar),
    };
    if (syntaxType.readonly) {
      type.array = SubroutineArrayType{.readonly = *syntaxType.readonly};
      if (syntaxType.rank) {
        MQT_OQ3_TRY_ASSIGN(rank,
                           constantWidth(syntaxType.rank, location,
                                         "array reference rank", false, 7));
        type.array->shape.assign(rank, -1);
      } else {
        for (const auto dimension : syntaxType.dimensions) {
          MQT_OQ3_TRY_ASSIGN(extent, constantWidth(dimension, location,
                                                   "array dimension", true,
                                                   ARRAY_ELEMENT_LIMIT));
          type.array->shape.push_back(static_cast<int64_t>(extent));
        }
      }
    }
    if (type.bitVector) {
      MQT_OQ3_TRY_ASSIGN(width, constantWidth(syntaxType.width, location,
                                              "bit parameter width", false,
                                              IntegerType::kMaxWidth));
      type.width = static_cast<unsigned>(width);
    } else if (type.scalar == ScalarType::Bool) {
      if (syntaxType.width) {
        return fail(location, "bool subroutine types do not have a width");
      }
      type.width = 1;
    } else if (isInteger(type.scalar)) {
      MQT_OQ3_TRY_ASSIGN(width, bitVectorCastWidth(syntaxType.width, location));
      type.width = static_cast<unsigned>(width);
    } else if (type.scalar == ScalarType::Float) {
      type.width = 64;
      if (syntaxType.width) {
        MQT_OQ3_TRY_ASSIGN(width, constantWidth(syntaxType.width, location));
        if (width != 64) {
          return fail(location, "float subroutine types require width 64");
        }
      }
    } else if (type.array && type.scalar == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(width, angleWidth(syntaxType.width, location));
      type.width = width;
    } else {
      return fail(location, "runtime angle subroutine types are not supported");
    }
    return type;
  }

  [[nodiscard]] FailureOr<SubroutineArgument>
  analyzeSubroutineValue(SyntaxExpressionId expression,
                         const SubroutineType& type) {
    if (type.array) {
      const auto location = syntax.expressions[expression].location;
      MQT_OQ3_TRY_ASSIGN(
          source, analyzeArraySource(
                      syntax.expressions[expression], location,
                      "array reference argument requires an array or slice"));
      const auto& declaration = program.arrays[source.array];
      const auto shape = selectedShape(source.indices);
      if (declaration.type != type.scalar ||
          (type.scalar != ScalarType::Bool &&
           (declaration.elementWidth == 0 ? 64 : declaration.elementWidth) !=
               type.width) ||
          shape.size() != type.array->shape.size()) {
        return fail(
            location,
            "array argument must match the parameter element type and rank");
      }
      for (const auto [actual, expected] :
           llvm::zip_equal(shape, type.array->shape)) {
        if (expected >= 0 && actual != expected) {
          return fail(location,
                      "array argument must match the parameter shape");
        }
      }
      if (!type.array->readonly && declaration.readonly) {
        return fail(location,
                    "readonly array cannot bind to a mutable parameter");
      }
      const auto& initialized =
          *initializedBits[arrayStateSlots_[source.array]];
      if (!initialized.all() &&
          !visitArraySelectionRuns(
              source.array, source.indices, [&](unsigned first, unsigned last) {
                return initialized.find_first_unset_in(first, last) == -1;
              })) {
        return fail(location, "array argument has uninitialized elements");
      }
      return SubroutineArgument{.array = std::move(source)};
    }
    if (type.bitVector) {
      if (type.scalarBit) {
        MQT_OQ3_TRY_ASSIGN(condition, analyzeBoolValue(expression));
        const auto scalar = addExpression({
            .kind = ExpressionKind::Condition,
            .type = ScalarType::Bool,
            .condition = condition,
        });
        return SubroutineArgument{
            .bitVector = true,
            .value = addBitVectorExpression({
                .kind = BitVectorExpressionKind::ScalarCast,
                .width = 1,
                .scalar = scalar,
            }),
        };
      }
      MQT_OQ3_TRY_ASSIGN(value,
                         analyzeBitVectorExpression(expression, type.width));
      return SubroutineArgument{.bitVector = true, .value = value};
    }
    MQT_OQ3_TRY_ASSIGN(
        value, analyzeElementValue(type.scalar,
                                   isInteger(type.scalar) ? type.width : 0,
                                   expression));
    return SubroutineArgument{.bitVector = false, .value = value};
  }

  [[nodiscard]] bool arrayArgumentsDisjoint(const ArrayCopySource& lhs,
                                            const ArrayCopySource& rhs) const {
    if (lhs.array != rhs.array) {
      return true;
    }
    for (const auto& [left, right] :
         llvm::zip_equal(lhs.indices, rhs.indices)) {
      if (left.size == 0 || right.size == 0) {
        return true;
      }
      if (left.runtime || right.runtime) {
        continue;
      }
      const auto& leftOffset = program.expressions[left.offset];
      const auto& rightOffset = program.expressions[right.offset];
      if (leftOffset.kind != ExpressionKind::Constant ||
          rightOffset.kind != ExpressionKind::Constant) {
        continue;
      }
      const auto* leftConstant = std::get_if<int64_t>(&leftOffset.constant);
      const auto* rightConstant = std::get_if<int64_t>(&rightOffset.constant);
      if (leftConstant == nullptr || rightConstant == nullptr) {
        continue;
      }
      if (areDisjoint(
              {
                  .offset = *leftConstant,
                  .size = left.isScalar() ? 1 : left.size,
                  .stride = left.stride,
              },
              {
                  .offset = *rightConstant,
                  .size = right.isScalar() ? 1 : right.size,
                  .stride = right.stride,
              })) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] FailureOr<SubroutineCallId>
  analyzeSubroutineCall(const SyntaxExpression& expression) {
    if (lookup(expression.identifier) != nullptr) {
      return fail(expression.location, "identifier '" + expression.identifier +
                                           "' is not a subroutine");
    }
    if (expression.identifier == activeSubroutine_) {
      return fail(expression.location,
                  "recursive subroutine calls are not supported");
    }
    const auto found = subroutines_.find(expression.identifier);
    if (found == subroutines_.end()) {
      return fail(expression.location, "unknown subroutine '" +
                                           expression.identifier +
                                           "'; definitions must precede calls");
    }
    const auto& definition = program.subroutines[found->second];
    if (expression.arguments.size() != definition.parameters.size()) {
      return fail(expression.location,
                  "subroutine argument count does not match its definition");
    }
    SubroutineCall call{
        .callee = found->second,
        .location = getSourceLocation(expression.location),
    };
    for (const auto [argument, parameter] :
         llvm::zip_equal(expression.arguments, definition.parameters)) {
      MQT_OQ3_TRY_ASSIGN(value,
                         analyzeSubroutineValue(argument, parameter.type));
      if (value.array) {
        for (const auto [index, previous] : llvm::enumerate(call.arguments)) {
          if (previous.array &&
              (!parameter.type.array->readonly ||
               !definition.parameters[index].type.array->readonly) &&
              !arrayArgumentsDisjoint(*value.array, *previous.array)) {
            return fail(expression.location,
                        "mutable array arguments must be provably disjoint "
                        "from other array arguments");
          }
        }
      }
      call.arguments.push_back(std::move(value));
    }
    const auto id = static_cast<SubroutineCallId>(program.calls.size());
    program.calls.push_back(std::move(call));
    return id;
  }

  [[nodiscard]] LogicalResult
  analyzeGateDefinition(SMLoc location,
                        const SyntaxGateDefinition& declaration) {
    if (declaration.opaque && !program.openQASM2) {
      return fail(location, "opaque declarations require OpenQASM 2");
    }
    if (customGates.contains(declaration.identifier) ||
        subroutines_.contains(declaration.identifier) ||
        lookup(declaration.identifier) != nullptr) {
      return fail(location,
                  "gate '" + declaration.identifier + "' is already declared");
    }
    if (const auto* catalog = lookupGate(declaration.identifier);
        catalog != nullptr &&
        (declaration.opaque ? isGateDeclared(*catalog)
                            : isGateAvailable(*catalog))) {
      // OpenQASM 2 programs often repeat standard library gate definitions
      // (e.g. `gate sx`). Prefer the standard-library entry and skip the
      // duplicate body to avoid later inlining overhead.
      if (program.openQASM2 && !declaration.opaque) {
        return success();
      }
      // MQT-compatible OpenQASM 3 may carry portable definitions for gates
      // that the compatibility catalog lowers directly. Prefer the native
      // lowering when the declaration has the catalog signature. Strict mode
      // does not make compatibility entries available and analyzes the body as
      // an ordinary custom gate.
      if (!declaration.opaque &&
          catalog->availability == GateAvailability::Compatibility) {
        if (declaration.parameters.size() != catalog->parameterCount ||
            declaration.qubits.size() != catalog->qubitCount()) {
          return fail(location,
                      "gate '" + declaration.identifier +
                          "' does not match its compatibility signature");
        }
        return success();
      }
      // Implicit compatibility availability does not declare a library gate.
      if (isGateDeclared(*catalog)) {
        return fail(location, "gate '" + declaration.identifier +
                                  "' is already declared");
      }
    }
    customGates[declaration.identifier] =
        static_cast<GateId>(program.gates.size());
    GateDefinition definition{
        .opaque = declaration.opaque,
        .name = declaration.identifier.str(),
        .parameterCount = declaration.parameters.size(),
        .qubitCount = declaration.qubits.size(),
        .body = {},
        .location = getSourceLocation(location),
    };
    enterScope();
    for (const auto [index, parameter] :
         llvm::enumerate(declaration.parameters)) {
      if (failed(declare(location, parameter,
                         {
                             .kind = SymbolKind::GateParameter,
                             .type = program.openQASM2 ? ScalarType::Float
                                                       : ScalarType::Angle,
                             .id = static_cast<uint32_t>(index),
                             .constant = std::nullopt,
                         }))) {
        leaveScope();
        return failure();
      }
    }
    for (const auto [index, qubit] : llvm::enumerate(declaration.qubits)) {
      if (failed(declare(location, qubit,
                         {
                             .kind = SymbolKind::GateQubit,
                             .id = static_cast<uint32_t>(index),
                             .constant = std::nullopt,
                         }))) {
        leaveScope();
        return failure();
      }
    }
    activeGate_ = declaration.identifier;
    const auto bodyResult =
        analyzeBody(declaration.body, definition.body, /*global=*/false);
    activeGate_ = {};
    leaveScope();
    if (failed(bodyResult)) {
      return failure();
    }
    program.gates.push_back(std::move(definition));
    return success();
  }

  [[nodiscard]] FailureOr<StatementId>
  analyzeMeasurement(SMLoc location, const SyntaxMeasurement& measurement) {
    MQT_OQ3_TRY_ASSIGN(qubits, resolveQubitOperand(measurement.source));
    if (!measurement.target) {
      return addStatement(location, MeasurementStatement{
                                        .targets = {},
                                        .qubits = std::move(qubits),
                                    });
    }
    const auto* destination = lookup(measurement.target->identifier);
    if (destination != nullptr && destination->kind == SymbolKind::Scalar) {
      if (destination->type == ScalarType::Bool) {
        return fail(
            location,
            "measurement results have type 'bit' and cannot be assigned to "
            "'bool' without an explicit cast");
      }
      return fail(location,
                  "measurement assignment requires a bit-register destination");
    }
    MQT_OQ3_TRY_ASSIGN(targets, resolveBits(*measurement.target));
    if (targets.size() != qubits.size()) {
      return fail(
          location,
          "measurement target and qubit operand must have the same width");
    }
    for (const auto& target : targets) {
      markBitInitialized(target);
    }
    return addStatement(location, MeasurementStatement{
                                      .targets = std::move(targets),
                                      .qubits = std::move(qubits),
                                  });
  }

  [[nodiscard]] FailureOr<StatementId> analyzeReset(SMLoc location,
                                                    const SyntaxReset& reset) {
    MQT_OQ3_TRY_ASSIGN(qubits, resolveQubitOperand(reset.operand));
    return addStatement(location, ResetStatement{.qubits = std::move(qubits)});
  }

  [[nodiscard]] FailureOr<StatementId>
  analyzeBarrier(SMLoc location, const SyntaxBarrier& barrier) {
    std::vector<QubitReference> qubits;
    if (barrier.operands.empty()) {
      for (const auto [registerId, declaration] :
           llvm::enumerate(program.registers)) {
        if (declaration.kind != RegisterKind::Qubit) {
          continue;
        }
        if (failed(checkRegisterExpansion(qubits.size() + declaration.width,
                                          location))) {
          return failure();
        }
        for (uint64_t index = 0; index < declaration.width; ++index) {
          qubits.push_back({
              .kind = QubitReferenceKind::Register,
              .symbol = static_cast<RegisterId>(registerId),
              .index = index,
              .provenIndex = std::nullopt,
          });
        }
      }
      if (failed(checkRegisterExpansion(qubits.size() + hardwareQubits.size(),
                                        location))) {
        return failure();
      }
      for (const auto index : hardwareQubits) {
        qubits.push_back({
            .kind = QubitReferenceKind::Hardware,
            .index = index,
            .provenIndex = std::nullopt,
        });
      }
    }
    for (const auto& operand : barrier.operands) {
      MQT_OQ3_TRY_ASSIGN(selection, resolveQubitOperand(operand));
      if (failed(checkRegisterExpansion(qubits.size() + selection.size(),
                                        location))) {
        return failure();
      }
      qubits.insert(qubits.end(), selection.begin(), selection.end());
    }

    if (barrier.operands.size() > 1) {
      llvm::DenseSet<std::pair<RegisterId, uint64_t>> staticRegisterQubits;
      llvm::DenseSet<std::pair<RegisterId, ExpressionId>> provenRegisterQubits;
      llvm::DenseSet<uint32_t> gateArguments;
      llvm::DenseSet<uint64_t> hardwareQubitOperands;
      llvm::DenseMap<RegisterId, size_t> staticRegisterQubitCounts;

      for (const auto& qubit : qubits) {
        bool inserted = false;
        switch (qubit.kind) {
        case QubitReferenceKind::Register:
          if (qubit.provenIndex) {
            inserted =
                provenRegisterQubits.insert({qubit.symbol, *qubit.provenIndex})
                    .second;
          } else {
            inserted =
                staticRegisterQubits.insert({qubit.symbol, qubit.index}).second;
            if (inserted) {
              ++staticRegisterQubitCounts[qubit.symbol];
            }
          }
          break;
        case QubitReferenceKind::GateArgument:
          inserted = gateArguments.insert(qubit.symbol).second;
          break;
        case QubitReferenceKind::Hardware:
          inserted = hardwareQubitOperands.insert(qubit.index).second;
          break;
        }
        if (!inserted) {
          return fail(
              location,
              "barrier operands must not reference the same qubit more than "
              "once");
        }
      }

      for (const auto& provenRegisterQubit : provenRegisterQubits) {
        const auto reg = provenRegisterQubit.first;
        if (staticRegisterQubitCounts.lookup(reg) ==
            program.registers.at(reg).width) {
          return fail(
              location,
              "barrier operands must not reference the same qubit more than "
              "once");
        }
      }

      if (!provenRegisterQubits.empty()) {
        size_t affineComparisons = 0;
        if (!affineOperandsAreDistinct(qubits, affineComparisons)) {
          return fail(location, "cannot prove that barrier operands "
                                "reference distinct qubits");
        }
      }
    }

    return addStatement(location,
                        BarrierStatement{.qubits = std::move(qubits)});
  }

  [[nodiscard]] FailureOr<StatementId> analyzeIf(SMLoc location,
                                                 const SyntaxIf& conditional) {
    MQT_OQ3_TRY_ASSIGN(condition, analyzeCondition(conditional.condition));
    IfStatement result{
        .condition = condition,
        .thenStatements = {},
        .elseStatements = {},
    };
    MQT_OQ3_TRY_ASSIGN(knownCondition,
                       constantCondition(conditional.condition));
    const bool entryReachable = reachable;
    const bool entryActive = activePath;
    activePath = entryActive && (!knownCondition || *knownCondition);
    reachable = entryReachable;
    const auto beforeBitsInitialized = initializedBits;
    const auto beforeInitialized = initializedScalars;
    const auto beforeGenerations = scalarGenerations;
    const auto beforeAffineScalarValues = affineScalarValues;
    enterScope();
    const auto thenResult =
        analyzeBody(conditional.thenStatements, result.thenStatements,
                    /*global=*/false);
    if (failed(thenResult)) {
      leaveScope();
      return failure();
    }
    const bool thenReachable =
        reachable && (!knownCondition || *knownCondition);
    leaveScope();
    const auto afterThenBitsInitialized = initializedBits;
    const auto afterThenInitialized = initializedScalars;
    const auto afterThenGenerations = scalarGenerations;
    const auto afterThenAffineScalarValues = affineScalarValues;

    restoreStatePrefix(beforeBitsInitialized, beforeInitialized,
                       beforeGenerations);
    restoreAffineScalarValuesPrefix(beforeAffineScalarValues);
    activePath = entryActive && (!knownCondition || !*knownCondition);
    reachable = entryReachable;
    enterScope();
    const auto elseResult =
        analyzeBody(conditional.elseStatements, result.elseStatements,
                    /*global=*/false);
    if (failed(elseResult)) {
      leaveScope();
      return failure();
    }
    const bool elseReachable =
        reachable && (!knownCondition || !*knownCondition);
    activePath = entryActive;
    reachable = thenReachable || elseReachable;
    leaveScope();
    const auto afterElseBitsInitialized = initializedBits;
    const auto afterElseInitialized = initializedScalars;
    const auto afterElseGenerations = scalarGenerations;
    const auto afterElseAffineScalarValues = affineScalarValues;

    if (!thenReachable && elseReachable) {
      return addStatement(location, std::move(result));
    }
    if (thenReachable && !elseReachable) {
      restoreStatePrefix(afterThenBitsInitialized, afterThenInitialized,
                         afterThenGenerations);
      restoreAffineScalarValuesPrefix(afterThenAffineScalarValues);
      return addStatement(location, std::move(result));
    }
    if (knownCondition) {
      const auto& knownBitsInitialized =
          *knownCondition ? afterThenBitsInitialized : afterElseBitsInitialized;
      const auto& knownInitialized =
          *knownCondition ? afterThenInitialized : afterElseInitialized;
      const auto& knownGenerations =
          *knownCondition ? afterThenGenerations : afterElseGenerations;
      const auto& knownAffineScalarValues = *knownCondition
                                                ? afterThenAffineScalarValues
                                                : afterElseAffineScalarValues;
      restoreStatePrefix(knownBitsInitialized, knownInitialized,
                         knownGenerations);
      restoreAffineScalarValuesPrefix(knownAffineScalarValues);
      return addStatement(location, std::move(result));
    }

    restoreStatePrefix(beforeBitsInitialized, beforeInitialized,
                       beforeGenerations);
    restoreAffineScalarValuesPrefix(beforeAffineScalarValues);
    for (size_t reg = 0; reg < beforeBitsInitialized.size(); ++reg) {
      initializedBits[reg] = afterThenBitsInitialized[reg];
      if (initializedBits[reg] != afterElseBitsInitialized[reg]) {
        mutableBitInitialization(reg) &= *afterElseBitsInitialized[reg];
      }
    }
    for (size_t scalar = 0; scalar < beforeInitialized.size(); ++scalar) {
      initializedScalars[scalar] =
          afterThenInitialized[scalar] && afterElseInitialized[scalar];
      scalarGenerations[scalar] =
          std::max(afterThenGenerations[scalar], afterElseGenerations[scalar]);
      if (afterThenGenerations[scalar] == beforeGenerations[scalar] &&
          afterElseGenerations[scalar] == beforeGenerations[scalar]) {
        continue;
      }
      if (afterThenAffineScalarValues[scalar] &&
          afterElseAffineScalarValues[scalar] &&
          sameAffineValue(*afterThenAffineScalarValues[scalar],
                          *afterElseAffineScalarValues[scalar])) {
        affineScalarValues[scalar] = afterThenAffineScalarValues[scalar];
      } else {
        affineScalarValues[scalar].reset();
      }
    }
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] FailureOr<StatementId> analyzeFor(SMLoc location,
                                                  const SyntaxFor& loop) {
    const auto type = scalarType(loop.type);
    unsigned integerWidth = 0;
    unsigned angleBits = 0;
    if (isInteger(type) && loop.width) {
      MQT_OQ3_TRY_ASSIGN(width, bitVectorCastWidth(loop.width, location));
      integerWidth = static_cast<unsigned>(width);
    } else if (type == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(width, angleWidth(loop.width, location));
      angleBits = width;
    } else if (type == ScalarType::Float && loop.width) {
      MQT_OQ3_TRY_ASSIGN(width,
                         constantWidth(loop.width, location, "float width"));
      if (width != 64) {
        return fail(location, "only float[64] is supported");
      }
    }
    ForStatement result;
    std::optional<AffineForm> startForm, stopForm;
    std::optional<bool> nonempty;
    if (loop.iterable) {
      if (!activeGate_.empty()) {
        return fail(location, "gate definitions cannot capture arrays");
      }
      MQT_OQ3_TRY_ASSIGN(
          source,
          analyzeArraySource(
              syntax.expressions[*loop.iterable], location,
              "for-loop iterable must be a one-dimensional array or slice"));
      const auto rank = llvm::count_if(
          source.indices, [](const auto& index) { return !index.isScalar(); });
      if (rank != 1) {
        return fail(
            location,
            "for-loop iterable must be a one-dimensional array or slice");
      }
      for (const auto& index : source.indices) {
        if (!index.isScalar() && index.size >= 0) {
          nonempty = index.size != 0;
        }
      }
      const auto& declaration = program.arrays[source.array];
      if (!canImplicitlyConvert(declaration.type, type) ||
          (type == ScalarType::Angle &&
           (declaration.type != ScalarType::Angle ||
            declaration.elementWidth > angleBits))) {
        return fail(
            location,
            "array elements cannot be converted to the loop variable type");
      }
      const auto& initialized =
          *initializedBits[arrayStateSlots_[source.array]];
      if (!initialized.all() &&
          !visitArraySelectionRuns(
              source.array, source.indices, [&](unsigned first, unsigned last) {
                return initialized.find_first_unset_in(first, last) == -1;
              })) {
        return fail(location, "for-loop iterable has uninitialized elements");
      }
      result.iterable = std::move(source);
    } else {
      if (!isInteger(type) || loop.width) {
        return fail(location,
                    "for-loop ranges require an unsized int or uint variable");
      }
      MQT_OQ3_TRY_ASSIGN(start, analyzeExpression(loop.start));
      MQT_OQ3_TRY_ASSIGN(step, analyzeExpression(loop.step));
      MQT_OQ3_TRY_ASSIGN(stop, analyzeExpression(loop.stop));
      result.start = start;
      result.step = step;
      result.stop = stop;
      for (auto* expression : {&result.start, &result.step, &result.stop}) {
        if (!isInteger(program.expressions[*expression].type)) {
          return fail(location, "for-loop ranges require integer expressions");
        }
        MQT_OQ3_TRY_ASSIGN(promoted,
                           promoteIntegerExpression(*expression, location));
        *expression = promoted;
      }
      startForm = buildAffineForm(result.start);
      const auto stepForm = buildAffineForm(result.step);
      stopForm = buildAffineForm(result.stop);
      if (stepForm && isAffineConstant(*stepForm) && stepForm->constant == 0) {
        return fail(location, "for-loop range step must not be zero");
      }
      const bool unsignedEndpoints =
          program.expressions[result.start].type == ScalarType::Uint ||
          program.expressions[result.stop].type == ScalarType::Uint;
      const bool endpointValuesPreserved =
          !unsignedEndpoints ||
          (startForm && stopForm &&
           provesLowerBound(*startForm, llvm::DynamicAPInt(0)) &&
           provesLowerBound(*stopForm, llvm::DynamicAPInt(0)));
      std::optional<llvm::DynamicAPInt> positiveStep;
      if (stepForm && isAffineConstant(*stepForm) && stepForm->constant > 0) {
        positiveStep = stepForm->constant;
      }
      result.provenPositiveRange =
          startForm && stopForm && endpointValuesPreserved && positiveStep &&
          *positiveStep <= signedMaximum() &&
          provesUpperBound(*stopForm, signedMaximum() - *positiveStep);
      if (result.provenPositiveRange) {
        const auto expandedStart = expandAffineScalarValues(result.start);
        const auto expandedStep = expandAffineScalarValues(result.step);
        const auto expandedStop = expandAffineScalarValues(result.stop);
        assert(expandedStart && expandedStep && expandedStop &&
               "proven affine ranges must have expandable expressions");
        result.start = *expandedStart;
        result.step = *expandedStep;
        result.stop = *expandedStop;
      }
    }

    const auto beforeBitsInitialized = initializedBits;
    const auto beforeInitialized = initializedScalars;
    const auto beforeGenerations = scalarGenerations;
    const auto beforeAffineScalarValues = affineScalarValues;
    enterScope();
    const auto scalar = static_cast<ScalarId>(program.scalars.size());
    program.scalars.push_back({
        .type = type,
        .integerWidth = integerWidth,
        .name = loop.inductionVariable.str(),
        .location = {},
    });
    scalarStateSlots_.push_back(initializedScalars.size());
    initializedScalars.push_back(true);
    scalarGenerations.push_back(0);
    affineScalarValues.emplace_back();
    if (failed(declare(location, loop.inductionVariable,
                       {
                           .kind = !activeGate_.empty()
                                       ? SymbolKind::GateLocalScalar
                                       : SymbolKind::Scalar,
                           .type = type,
                           .id = scalar,
                           .constant = std::nullopt,
                           .integerWidth = integerWidth,
                           .angleWidth = angleBits,
                       }))) {
      leaveScope();
      return failure();
    }
    result.inductionVariable = scalar;
    const auto outerDomain = affineDomain;
    const auto outerLoopVariantScalars = loopVariantScalars;
    llvm::DenseSet<StringRef> blockLocalScalars;
    collectLoopMutations(loop.body, loopVariantScalars, blockLocalScalars);
    if (result.provenPositiveRange) {
      affineDomain.appendVar(presburger::VarKind::SetDim);
      auto lower = *startForm;
      auto upper = *stopForm;
      lower.coefficients.push_back(llvm::DynamicAPInt(0));
      upper.coefficients.push_back(llvm::DynamicAPInt(0));
      auto induction = constantAffineForm(llvm::DynamicAPInt(0));
      induction.coefficients.back() = llvm::DynamicAPInt(1);
      affineDomain.addInequality(
          affineConstraint(addAffineForms(induction, negateAffineForm(lower))));
      affineDomain.addInequality(
          affineConstraint(addAffineForms(upper, negateAffineForm(induction))));
      activeInductions.insert({scalar, affineDomain.getNumDimVars() - 1});
    }
    const bool entryReachable = reachable;
    loopExits.emplace_back();
    const auto bodyResult =
        analyzeBody(loop.body, result.body, /*global=*/false);
    auto exits = std::move(loopExits.back());
    loopExits.pop_back();
    reachable = entryReachable;
    if (failed(bodyResult)) {
      activeInductions.erase(scalar);
      affineDomain = outerDomain;
      loopVariantScalars = outerLoopVariantScalars;
      leaveScope();
      return failure();
    }
    const auto afterBodyBitsInitialized = initializedBits;
    const auto afterBodyInitialized = initializedScalars;
    mergeExitGenerations(exits, beforeGenerations.size());
    const auto afterBodyGenerations = scalarGenerations;
    activeInductions.erase(scalar);
    affineDomain = outerDomain;
    loopVariantScalars = outerLoopVariantScalars;
    leaveScope();
    restoreStatePrefix(beforeBitsInitialized, beforeInitialized,
                       beforeGenerations);
    restoreAffineScalarValuesPrefix(beforeAffineScalarValues);
    bool rangeMayExecute = true;
    if (!loop.iterable) {
      MQT_OQ3_TRY_ASSIGN(constantStart, isConstantExpression(loop.start));
      MQT_OQ3_TRY_ASSIGN(constantStep, isConstantExpression(loop.step));
      MQT_OQ3_TRY_ASSIGN(constantStop, isConstantExpression(loop.stop));
      if (constantStart && constantStep && constantStop) {
        MQT_OQ3_TRY_ASSIGN(startConstant, evaluateConstant(loop.start));
        MQT_OQ3_TRY_ASSIGN(stepConstant, evaluateConstant(loop.step));
        MQT_OQ3_TRY_ASSIGN(stopConstant, evaluateConstant(loop.stop));
        promoteIntegerConstant(stepConstant);
        const bool positiveStep = stepConstant.type == ScalarType::Uint ||
                                  std::get<int64_t>(stepConstant.value) > 0;
        const auto endpointOrder =
            compareNumericConstants(startConstant, stopConstant);
        nonempty = positiveStep ? endpointOrder <= 0 : endpointOrder >= 0;
      }
    }
    if (nonempty) {
      rangeMayExecute = *nonempty;
      if (*nonempty) {
        for (size_t reg = 0; reg < beforeBitsInitialized.size(); ++reg) {
          initializedBits[reg] = afterBodyBitsInitialized[reg];
        }
        for (size_t scalar = 0; scalar < beforeInitialized.size(); ++scalar) {
          initializedScalars[scalar] = afterBodyInitialized[scalar];
        }
      }
    }
    if (rangeMayExecute) {
      for (size_t scalar = 0; scalar < beforeGenerations.size(); ++scalar) {
        if (afterBodyGenerations[scalar] != beforeGenerations[scalar]) {
          affineScalarValues[scalar].reset();
        }
        scalarGenerations[scalar] = afterBodyGenerations[scalar];
      }
      for (const auto& state : exits) {
        intersectInitialization(state, beforeBitsInitialized.size(),
                                beforeInitialized.size());
      }
    }
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] FailureOr<StatementId> analyzeWhile(SMLoc location,
                                                    const SyntaxWhile& loop) {
    MQT_OQ3_TRY_ASSIGN(condition, analyzeCondition(loop.condition));
    WhileStatement result{
        .condition = condition,
        .body = {},
    };
    const auto beforeBitsInitialized = initializedBits;
    const auto beforeInitialized = initializedScalars;
    const auto beforeGenerations = scalarGenerations;
    const auto beforeAffineScalarValues = affineScalarValues;
    enterScope();
    const auto outerLoopVariantScalars = loopVariantScalars;
    llvm::DenseSet<StringRef> blockLocalScalars;
    collectLoopMutations(loop.body, loopVariantScalars, blockLocalScalars);
    const bool entryReachable = reachable;
    loopExits.emplace_back();
    const auto bodyResult =
        analyzeBody(loop.body, result.body, /*global=*/false);
    auto exits = std::move(loopExits.back());
    loopExits.pop_back();
    reachable = entryReachable;
    loopVariantScalars = outerLoopVariantScalars;
    leaveScope();
    if (failed(bodyResult)) {
      return failure();
    }
    mergeExitGenerations(exits, beforeGenerations.size());
    const auto afterBodyGenerations = scalarGenerations;
    restoreStatePrefix(beforeBitsInitialized, beforeInitialized,
                       beforeGenerations);
    restoreAffineScalarValuesPrefix(beforeAffineScalarValues);
    for (size_t scalar = 0; scalar < beforeGenerations.size(); ++scalar) {
      scalarGenerations[scalar] =
          std::max(beforeGenerations[scalar], afterBodyGenerations[scalar]);
      if (afterBodyGenerations[scalar] != beforeGenerations[scalar]) {
        affineScalarValues[scalar].reset();
      }
    }
    llvm::erase_if(exits, [](const auto& state) { return state.continuing; });
    MQT_OQ3_TRY_ASSIGN(knownCondition, constantCondition(loop.condition));
    if (knownCondition && *knownCondition && !exits.empty()) {
      for (size_t reg = 0; reg < beforeBitsInitialized.size(); ++reg) {
        initializedBits[reg] = exits.front().bits[reg];
      }
      for (size_t scalar = 0; scalar < beforeInitialized.size(); ++scalar) {
        initializedScalars[scalar] = exits.front().scalars[scalar];
      }
      for (const auto& state : exits) {
        intersectInitialization(state, beforeBitsInitialized.size(),
                                beforeInitialized.size());
      }
    }
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] FailureOr<StatementId>
  analyzeSwitch(SMLoc location, const SyntaxSwitch& switchSyntax) {
    MQT_OQ3_TRY_ASSIGN(control, analyzeExpression(switchSyntax.control));
    SwitchStatement result{
        .control = control,
        .cases = {},
        .defaultStatements = {},
    };
    const bool entryReachable = reachable;
    bool anyFallthrough = false;
    if (!isInteger(program.expressions[result.control].type)) {
      return fail(location, "switch control expression must have integer type");
    }

    std::set<int64_t> labels;
    const auto beforeBitsInitialized = initializedBits;
    const auto beforeInitialized = initializedScalars;
    const auto beforeGenerations = scalarGenerations;
    const auto beforeAffineScalarValues = affineScalarValues;
    InitializationState merged{
        .bits = beforeBitsInitialized,
        .scalars = beforeInitialized,
        .scalarGenerations = beforeGenerations,
    };
    auto mergedAffineScalarValues = beforeAffineScalarValues;
    const auto analyzeBranch =
        [&](const ArrayRef<SyntaxStatementId> syntaxStatements,
            std::vector<StatementId>& statements) -> LogicalResult {
      restoreStatePrefix(beforeBitsInitialized, beforeInitialized,
                         beforeGenerations);
      restoreAffineScalarValuesPrefix(beforeAffineScalarValues);
      reachable = entryReachable;
      enterScope();
      const auto branchResult =
          analyzeBody(syntaxStatements, statements, /*global=*/false);
      leaveScope();
      if (failed(branchResult)) {
        return failure();
      }
      if (!reachable) {
        return success();
      }
      if (anyFallthrough) {
        intersectInitialization(merged, beforeBitsInitialized.size(),
                                beforeInitialized.size());
        for (size_t scalar = 0; scalar < beforeInitialized.size(); ++scalar) {
          if (merged.scalarGenerations[scalar] == beforeGenerations[scalar] &&
              scalarGenerations[scalar] == beforeGenerations[scalar]) {
            continue;
          }
          const auto previous = mergedAffineScalarValues[scalar];
          const auto current = affineScalarValues[scalar];
          if (!previous || !current || !sameAffineValue(*previous, *current)) {
            affineScalarValues[scalar].reset();
          }
        }
      }
      anyFallthrough = true;
      merged.bits = initializedBits;
      merged.scalars = initializedScalars;
      mergedAffineScalarValues = affineScalarValues;
      for (size_t index = 0; index < beforeGenerations.size(); ++index) {
        merged.scalarGenerations[index] =
            std::max(merged.scalarGenerations[index], scalarGenerations[index]);
      }
      return success();
    };

    result.cases.reserve(switchSyntax.cases.size());
    for (const auto& syntaxCase : switchSyntax.cases) {
      SwitchCase switchCase;
      switchCase.labels.reserve(syntaxCase.labels.size());
      for (const auto labelExpression : syntaxCase.labels) {
        MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(labelExpression));
        if (!isConstant) {
          return fail(
              syntax.expressions[labelExpression].location,
              "switch case labels must be constant integer expressions");
        }
        MQT_OQ3_TRY_ASSIGN(label, evaluateConstant(labelExpression));
        if (!isInteger(label.type)) {
          return fail(syntax.expressions[labelExpression].location,
                      "switch case labels must have integer type");
        }
        if (label.type == ScalarType::Uint &&
            std::get<uint64_t>(label.value) >
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          return fail(syntax.expressions[labelExpression].location,
                      "switch case label does not fit in signed i64");
        }
        const auto value = asSigned(label);
        assert(value.has_value() && "label range checked above");
        if (!labels.insert(*value).second) {
          return fail(syntax.expressions[labelExpression].location,
                      "duplicate switch case label");
        }
        switchCase.labels.push_back(*value);
      }
      if (failed(analyzeBranch(syntaxCase.body, switchCase.body))) {
        return failure();
      }
      result.cases.push_back(std::move(switchCase));
    }
    if (failed(analyzeBranch(switchSyntax.defaultStatements,
                             result.defaultStatements))) {
      return failure();
    }

    restoreStatePrefix(merged.bits, merged.scalars, merged.scalarGenerations);
    restoreAffineScalarValuesPrefix(mergedAffineScalarValues);
    if (!anyFallthrough) {
      // An absent fallthrough path must not constrain loop-exit initialization.
      for (size_t reg = 0; reg < beforeBitsInitialized.size(); ++reg) {
        mutableBitInitialization(reg).set();
      }
      llvm::fill(initializedScalars, true);
    }
    reachable = anyFallthrough;
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] static ComparisonKind comparisonKind(const Expr::Kind kind) {
    switch (kind) {
    case Expr::Kind::Equal:
      return ComparisonKind::Equal;
    case Expr::Kind::NotEqual:
      return ComparisonKind::NotEqual;
    case Expr::Kind::Less:
      return ComparisonKind::Less;
    case Expr::Kind::LessEqual:
      return ComparisonKind::LessEqual;
    case Expr::Kind::Greater:
      return ComparisonKind::Greater;
    case Expr::Kind::GreaterEqual:
      return ComparisonKind::GreaterEqual;
    default:
      llvm_unreachable("not a comparison expression");
    }
  }

  [[nodiscard]] static ComparisonKind
  swapComparison(const ComparisonKind comparison) {
    switch (comparison) {
    case ComparisonKind::Equal:
    case ComparisonKind::NotEqual:
      return comparison;
    case ComparisonKind::Less:
      return ComparisonKind::Greater;
    case ComparisonKind::LessEqual:
      return ComparisonKind::GreaterEqual;
    case ComparisonKind::Greater:
      return ComparisonKind::Less;
    case ComparisonKind::GreaterEqual:
      return ComparisonKind::LessEqual;
    }
    llvm_unreachable("unknown comparison");
  }

  [[nodiscard]] FailureOr<ConditionId>
  analyzeCondition(const SyntaxExpressionId syntaxId) {
    const auto& condition = syntax.expressions[syntaxId];
    ConditionExpression typed{};
    typed.location = getSourceLocation(condition.location);
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(syntaxId));
    if (isConstant) {
      MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(syntaxId));
      if (constant.type != ScalarType::Bool) {
        return fail(condition.location, "condition must have bool type");
      }
      typed.kind = ConditionKind::Literal;
      typed.literal = std::get<bool>(constant.value);
      return addCondition(std::move(typed));
    }
    switch (condition.kind) {
    case Expr::Kind::Call: {
      MQT_OQ3_TRY_ASSIGN(value, analyzeExpression(syntaxId));
      if (program.expressions[value].type != ScalarType::Bool) {
        return fail(condition.location, "condition must have bool type");
      }
      typed.kind = ConditionKind::Comparison;
      typed.comparisonLhs = value;
      typed.comparisonRhs =
          addConstant({.type = ScalarType::Bool, .value = false});
      typed.comparison = ComparisonKind::NotEqual;
      break;
    }
    case Expr::Kind::BoolCast:
      if (condition.lhs) {
        return fail(condition.location, "bool casts do not have a width");
      }
      return analyzeBoolValue(*condition.rhs);
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
      return fail(condition.location,
                  "bit registers require an explicit comparison");
    case Expr::Kind::Identifier: {
      const auto* symbol = lookup(condition.identifier);
      if (symbol == nullptr) {
        return fail(condition.location, "unknown condition identifier '" +
                                            condition.identifier + "'");
      }
      if (symbol->kind == SymbolKind::Scalar &&
          symbol->type == ScalarType::Bool) {
        if (!initializedScalars.at(scalarStateSlots_[symbol->id])) {
          return fail(condition.location,
                      "scalar '" + condition.identifier + "' is uninitialized");
        }
        typed.kind = ConditionKind::Scalar;
        typed.scalar = symbol->id;
        break;
      }
      if (symbol->kind != SymbolKind::Register ||
          program.registers[symbol->id].kind != RegisterKind::Bit) {
        return fail(condition.location, "identifier '" + condition.identifier +
                                            "' is not bool or a classical bit");
      }
      MQT_OQ3_TRY_ASSIGN(bits, resolveBits({.location = condition.location,
                                            .identifier = condition.identifier,
                                            .index = std::nullopt}));
      if (bits.size() != 1) {
        return fail(condition.location,
                    "condition must select exactly one classical bit");
      }
      if (failed(ensureBitInitialized(bits.front(), condition.location))) {
        return failure();
      }
      typed.kind = ConditionKind::Bit;
      typed.bit = bits.front();
      break;
    }
    case Expr::Kind::Index: {
      const auto* symbol = lookup(condition.identifier);
      if (symbol != nullptr && symbol->kind == SymbolKind::Array) {
        if (symbol->type != ScalarType::Bool) {
          return fail(condition.location, "condition must have bool type");
        }
        MQT_OQ3_TRY_ASSIGN(value, analyzeArrayLoad(symbol->id, condition));
        typed.kind = ConditionKind::Comparison;
        typed.comparisonLhs = value;
        typed.comparisonRhs =
            addConstant({.type = ScalarType::Bool, .value = true});
        break;
      }
      MQT_OQ3_TRY_ASSIGN(bits, resolveBits({.location = condition.location,
                                            .identifier = condition.identifier,
                                            .index = condition.lhs,
                                            .additionalIndices =
                                                condition.additionalIndices}));
      if (bits.size() != 1) {
        return fail(condition.location,
                    "condition must select exactly one classical bit");
      }
      if (failed(ensureBitInitialized(bits.front(), condition.location))) {
        return failure();
      }
      typed.kind = ConditionKind::Bit;
      typed.bit = bits.front();
      break;
    }
    case Expr::Kind::Not: {
      typed.kind = ConditionKind::Not;
      MQT_OQ3_TRY_ASSIGN(lhs, analyzeCondition(*condition.lhs));
      typed.lhs = lhs;
      break;
    }
    case Expr::Kind::And:
    case Expr::Kind::Or: {
      typed.kind = condition.kind == Expr::Kind::And ? ConditionKind::And
                                                     : ConditionKind::Or;
      MQT_OQ3_TRY_ASSIGN(lhs, analyzeCondition(*condition.lhs));
      MQT_OQ3_TRY_ASSIGN(rhs, analyzeCondition(*condition.rhs));
      typed.lhs = lhs;
      typed.rhs = rhs;
      break;
    }
    case Expr::Kind::Equal:
    case Expr::Kind::NotEqual:
    case Expr::Kind::Less:
    case Expr::Kind::LessEqual:
    case Expr::Kind::Greater:
    case Expr::Kind::GreaterEqual: {
      typed.comparison = comparisonKind(condition.kind);
      const auto& lhsSyntax = syntax.expressions[*condition.lhs];
      const auto& rhsSyntax = syntax.expressions[*condition.rhs];
      const auto* lhsSymbol = lhsSyntax.kind == Expr::Kind::Identifier
                                  ? lookup(lhsSyntax.identifier)
                                  : nullptr;
      const auto* constantSyntax = &rhsSyntax;
      auto constantSyntaxId = *condition.rhs;
      auto registerComparison = typed.comparison;
      const auto* registerSymbol = lhsSymbol;
      MQT_OQ3_TRY_ASSIGN(constantRhs, isConstantExpression(constantSyntaxId));
      bool directRegisterComparison =
          registerSymbol != nullptr &&
          registerSymbol->kind == SymbolKind::Register &&
          program.registers[registerSymbol->id].kind == RegisterKind::Bit &&
          constantRhs;
      if (!directRegisterComparison) {
        const auto* rhsSymbol = rhsSyntax.kind == Expr::Kind::Identifier
                                    ? lookup(rhsSyntax.identifier)
                                    : nullptr;
        MQT_OQ3_TRY_ASSIGN(constantLhs, isConstantExpression(*condition.lhs));
        if (rhsSymbol != nullptr && rhsSymbol->kind == SymbolKind::Register &&
            program.registers[rhsSymbol->id].kind == RegisterKind::Bit &&
            constantLhs) {
          constantSyntax = &lhsSyntax;
          constantSyntaxId = *condition.lhs;
          registerComparison = swapComparison(registerComparison);
          registerSymbol = rhsSymbol;
          directRegisterComparison = true;
        }
      }
      if (directRegisterComparison) {
        const auto regId = static_cast<RegisterId>(registerSymbol->id);
        if (failed(checkBitRegisterScope(regId, condition.location))) {
          return failure();
        }
        const auto width = program.registers[regId].width;
        if (!ensureBitsInitialized(regId)) {
          return fail(condition.location,
                      "classical condition bit has not been initialized");
        }
        llvm::APInt expectedBits;
        if (constantSyntax->kind == Expr::Kind::Int &&
            !constantSyntax->wideInteger.empty()) {
          expectedBits = parseWideInteger(constantSyntax->wideInteger);
        } else {
          MQT_OQ3_TRY_ASSIGN(expected, evaluateConstant(constantSyntaxId));
          if (!isInteger(expected.type) ||
              (expected.type == ScalarType::Int &&
               std::get<int64_t>(expected.value) < 0)) {
            return fail(
                condition.location,
                "classical register conditions require an unsigned integer");
          }
          const auto expectedValue =
              expected.type == ScalarType::Uint
                  ? std::get<uint64_t>(expected.value)
                  : static_cast<uint64_t>(std::get<int64_t>(expected.value));
          expectedBits = llvm::APInt(/*numBits=*/64, expectedValue);
        }
        if (expectedBits.getActiveBits() > width) {
          const bool result = registerComparison == ComparisonKind::NotEqual ||
                              registerComparison == ComparisonKind::Less ||
                              registerComparison == ComparisonKind::LessEqual;
          return addCondition({
              .kind = ConditionKind::Literal,
              .location = getSourceLocation(condition.location),
              .literal = result,
              .bit = {},
              .measurement = {},
          });
        }
        expectedBits = expectedBits.zextOrTrunc(static_cast<unsigned>(width));
        const auto reg = addBitVectorExpression({
            .kind = BitVectorExpressionKind::Register,
            .width = width,
            .reg = regId,
        });
        const auto expected = addBitVectorExpression({
            .kind = BitVectorExpressionKind::Constant,
            .width = width,
            .constant = std::move(expectedBits),
        });
        return addCondition({
            .kind = ConditionKind::BitVectorComparison,
            .location = getSourceLocation(condition.location),
            .bit = {},
            .measurement = {},
            .bitVectorComparisonLhs = reg,
            .bitVectorComparisonRhs = expected,
            .comparison = registerComparison,
        });
      }
      if (isBitVectorExpression(*condition.lhs) ||
          isBitVectorExpression(*condition.rhs)) {
        std::optional<BitVectorExpressionId> lhs;
        std::optional<BitVectorExpressionId> rhs;
        uint64_t width = 0;
        if (isBitVectorExpression(*condition.lhs)) {
          MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(*condition.lhs));
          lhs = value;
          width = program.bitVectorExpressions[*lhs].width;
          MQT_OQ3_TRY_ASSIGN(other,
                             analyzeBitVectorExpression(*condition.rhs, width));
          rhs = other;
        } else {
          MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(*condition.rhs));
          rhs = value;
          width = program.bitVectorExpressions[*rhs].width;
          MQT_OQ3_TRY_ASSIGN(other,
                             analyzeBitVectorExpression(*condition.lhs, width));
          lhs = other;
        }
        return addCondition({
            .kind = ConditionKind::BitVectorComparison,
            .location = getSourceLocation(condition.location),
            .bit = {},
            .measurement = {},
            .bitVectorComparisonLhs = *lhs,
            .bitVectorComparisonRhs = *rhs,
            .comparison = typed.comparison,
        });
      }
      typed.kind = ConditionKind::Comparison;
      MQT_OQ3_TRY_ASSIGN(comparisonLhs, analyzeExpression(*condition.lhs));
      MQT_OQ3_TRY_ASSIGN(comparisonRhs, analyzeExpression(*condition.rhs));
      typed.comparisonLhs = comparisonLhs;
      typed.comparisonRhs = comparisonRhs;
      const auto lhsType = program.expressions[typed.comparisonLhs].type;
      const auto rhsType = program.expressions[typed.comparisonRhs].type;
      if ((isRuntimeAngle(comparisonLhs) && rhsType != ScalarType::Angle) ||
          (isRuntimeAngle(comparisonRhs) && lhsType != ScalarType::Angle)) {
        return fail(condition.location,
                    "cast runtime angles to float for mixed-type comparisons");
      }
      const bool boolComparison =
          lhsType == ScalarType::Bool || rhsType == ScalarType::Bool;
      if (boolComparison &&
          (lhsType != ScalarType::Bool || rhsType != ScalarType::Bool ||
           (condition.kind != Expr::Kind::Equal &&
            condition.kind != Expr::Kind::NotEqual))) {
        return fail(
            condition.location,
            "bool values only support equality comparisons with bool values");
      }
      if (!boolComparison) {
        auto comparisonType = ScalarType::Int;
        if (lhsType == ScalarType::Angle || rhsType == ScalarType::Angle) {
          comparisonType = ScalarType::Angle;
        } else if (lhsType == ScalarType::Float ||
                   rhsType == ScalarType::Float) {
          comparisonType = ScalarType::Float;
        } else if ((lhsType == ScalarType::Uint &&
                    (program.expressions[typed.comparisonLhs].integerWidth ==
                         0 ||
                     program.expressions[typed.comparisonLhs].integerWidth ==
                         64)) ||
                   (rhsType == ScalarType::Uint &&
                    (program.expressions[typed.comparisonRhs].integerWidth ==
                         0 ||
                     program.expressions[typed.comparisonRhs].integerWidth ==
                         64))) {
          comparisonType = ScalarType::Uint;
        }
        MQT_OQ3_TRY_ASSIGN(
            convertedLhs,
            castExpression(typed.comparisonLhs, comparisonType,
                           syntax.expressions[*condition.lhs].location));
        MQT_OQ3_TRY_ASSIGN(
            convertedRhs,
            castExpression(typed.comparisonRhs, comparisonType,
                           syntax.expressions[*condition.rhs].location));
        typed.comparisonLhs = convertedLhs;
        typed.comparisonRhs = convertedRhs;
      }
      break;
    }
    default:
      return fail(condition.location, "condition must have bool type");
    }
    return addCondition(std::move(typed));
  }

  [[nodiscard]] LogicalResult
  analyzeGateApplication(const SyntaxGateCall& call,
                         std::vector<StatementId>& destination) {
    auto callee = call.identifier;
    const GateCatalogEntry* standard = lookupGate(callee);
    auto custom = customGates.find(callee);
    uint64_t compatibilityControls = 0;
    if (standard == nullptr && custom == customGates.end() &&
        program.openQASM2) {
      auto stripped = callee;
      while (stripped.consume_front("c")) {
        ++compatibilityControls;
      }
      standard = lookupGate(stripped);
      custom = customGates.find(stripped);
      if (standard != nullptr || custom != customGates.end()) {
        callee = stripped;
      }
    }
    if (standard != nullptr && !isGateAvailable(*standard)) {
      standard = nullptr;
    }
    // Explicit definitions take precedence over implicit catalog availability.
    if (custom != customGates.end()) {
      standard = nullptr;
    }
    if (custom != customGates.end() && callee == activeGate_) {
      return fail(call.location,
                  "recursive custom gate definition involving '" + callee +
                      "'");
    }
    if (standard == nullptr && custom == customGates.end()) {
      return fail(call.location, "No OpenQASM definition found for gate '" +
                                     call.identifier + "'.");
    }

    const auto parameterCount =
        standard != nullptr ? standard->parameterCount
                            : program.gates[custom->second].parameterCount;
    if (parameterCount != call.parameters.size()) {
      return fail(call.location, "Invalid number of parameters for gate '" +
                                     call.identifier + "'.");
    }
    std::vector<ExpressionId> parameters;
    parameters.reserve(call.parameters.size());
    for (const auto expression : call.parameters) {
      MQT_OQ3_TRY_ASSIGN(parameter, analyzeExpression(expression));
      if (program.expressions[parameter].type == ScalarType::Bool) {
        return fail(call.location,
                    "gate parameters require numeric expressions");
      }
      MQT_OQ3_TRY_ASSIGN(
          convertedParameter,
          castExpression(parameter,
                         program.openQASM2 ? ScalarType::Float
                                           : ScalarType::Angle,
                         syntax.expressions[expression].location));
      parameters.push_back(convertedParameter);
    }

    std::vector<GateModifier> modifiers;
    size_t addedControls = compatibilityControls;
    if (addedControls > call.operands.size()) {
      return fail(call.location, "Invalid number of qubit operands for gate '" +
                                     call.identifier + "'.");
    }
    for (const auto& modifier : call.modifiers) {
      switch (modifier.kind) {
      case Modifier::Kind::Inv:
        modifiers.push_back({
            .kind = ModifierKind::Inv,
            .operand = std::nullopt,
        });
        break;
      case Modifier::Kind::Pow:
        if (!modifier.argument) {
          return fail(call.location, "pow modifier requires an argument");
        }
        {
          MQT_OQ3_TRY_ASSIGN(operand, analyzeExpression(*modifier.argument));
          if (program.expressions[operand].type == ScalarType::Bool ||
              program.expressions[operand].type == ScalarType::Angle) {
            return fail(call.location,
                        "pow modifier requires a numeric argument");
          }
          modifiers.push_back({.kind = ModifierKind::Pow, .operand = operand});
        }
        break;
      case Modifier::Kind::Ctrl:
      case Modifier::Kind::NegCtrl: {
        uint64_t count = 1;
        std::optional<ExpressionId> operand;
        if (modifier.argument) {
          MQT_OQ3_TRY_ASSIGN(isConstant,
                             isConstantExpression(*modifier.argument));
          if (!isConstant) {
            return fail(call.location,
                        "gate control count must be a constant integer");
          }
          MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(*modifier.argument));
          const auto signedCount =
              isInteger(constant.type) ? asSigned(constant) : std::nullopt;
          if (!signedCount || *signedCount <= 0) {
            return fail(call.location, "gate control count must be positive");
          }
          count = static_cast<uint64_t>(*signedCount);
          operand = addConstant(
              {.type = ScalarType::Int, .value = static_cast<int64_t>(count)});
        }
        if (count > call.operands.size() - addedControls) {
          return fail(call.location,
                      "Invalid number of qubit operands for gate '" +
                          call.identifier + "'.");
        }
        addedControls += static_cast<size_t>(count);
        modifiers.push_back({
            .kind = modifier.kind == Modifier::Kind::Ctrl
                        ? ModifierKind::Ctrl
                        : ModifierKind::NegCtrl,
            .operand = operand,
        });
        break;
      }
      }
    }
    if (compatibilityControls != 0) {
      modifiers.insert(
          modifiers.begin(),
          {
              .kind = ModifierKind::Ctrl,
              .operand = addConstant({
                  .type = ScalarType::Int,
                  .value = static_cast<int64_t>(compatibilityControls),
              }),
          });
    }

    const auto baseOperandCount = call.operands.size() - addedControls;
    const auto qubitCount = standard != nullptr
                                ? standard->qubitCount()
                                : program.gates[custom->second].qubitCount;
    const bool variadic = standard != nullptr && standard->variadicControls;
    if (variadic ? baseOperandCount < qubitCount
                 : baseOperandCount != qubitCount) {
      return fail(call.location, "Invalid number of qubit operands for gate '" +
                                     call.identifier + "'.");
    }

    size_t emittedOperandCount = call.operands.size();
    if (variadic) {
      size_t activeBaseOperands = baseOperandCount;
      if (standard->name == "mcx_vchain") {
        if (baseOperandCount < 5) {
          return fail(call.location,
                      "mcx_vchain requires controls, a target, and ancillas");
        }
        const auto ancillas = ((baseOperandCount + 1) / 2) - 2;
        activeBaseOperands -= ancillas;
      } else if (standard->name == "mcx_recursive" && baseOperandCount > 5) {
        --activeBaseOperands;
      }
      if (activeBaseOperands <= standard->targetCount) {
        return fail(call.location, "Invalid number of controls for gate '" +
                                       call.identifier + "'.");
      }
      const auto intrinsicControls = activeBaseOperands - standard->targetCount;
      modifiers.push_back({
          .kind = ModifierKind::Ctrl,
          .operand = addConstant({
              .type = ScalarType::Int,
              .value = static_cast<int64_t>(intrinsicControls),
          }),
      });
      standard = lookupGate(canonicalGateName(standard->gate));
      assert(standard && "variadic gate requires a catalog primitive");
      emittedOperandCount = addedControls + activeBaseOperands;
    }

    SmallVector<std::vector<QubitReference>, 3> selections;
    std::optional<size_t> registerWidth;
    for (const auto& operand : call.operands) {
      MQT_OQ3_TRY_ASSIGN(selection, resolveQubitOperand(operand));
      // Registers and slices are nonempty, even when they have only one lane.
      const auto& first = selection.front();
      const bool registerOperand = !operand.index &&
                                   first.kind == QubitReferenceKind::Register &&
                                   !program.registers[first.symbol].isScalar;
      if (registerOperand) {
        if (registerWidth && *registerWidth != selection.size()) {
          return fail(call.location,
                      "all broadcasting operands must have the same width");
        }
        registerWidth = selection.size();
      }
      selections.push_back(std::move(selection));
    }

    const auto broadcastWidth = registerWidth.value_or(1);
    Statement statement{
        .data =
            GateApplication{
                .callee = standard != nullptr ? GateCallee{standard}
                                              : GateCallee{custom->second},
                .parameters = std::move(parameters),
                .qubits = {},
                .modifiers = std::move(modifiers),
            },
        .location = getSourceLocation(call.location),
    };
    auto& qubits = std::get<GateApplication>(statement.data).qubits;
    qubits.reserve(emittedOperandCount);
    size_t affineComparisons = 0;
    for (size_t index = 0; index < broadcastWidth; ++index) {
      qubits.clear();
      for (const auto& selection :
           ArrayRef(selections).take_front(emittedOperandCount)) {
        qubits.push_back(selection[selection.size() == 1 ? 0 : index]);
      }
      if (!gateOperandsAreDistinct(qubits, affineComparisons)) {
        return fail(
            call.location,
            "cannot prove that gate operands reference distinct qubits");
      }
      // Only intermediate lanes need a copy. Move the final lane below.
      if (index + 1 == broadcastWidth) {
        break;
      }
      MQT_OQ3_TRY_ASSIGN(id, addStatement(statement));
      destination.push_back(id);
    }
    MQT_OQ3_TRY_ASSIGN(last, addStatement(std::move(statement)));
    destination.push_back(last);
    return success();
  }

  [[nodiscard]] bool gateOperandsAreDistinct(ArrayRef<QubitReference> qubits,
                                             size_t& affineComparisons) const {
    if (qubits.size() < 2) {
      return true;
    }
    if (qubits.size() == 2) {
      return proveDistinct(qubits.front(), qubits.back(), affineComparisons);
    }
    llvm::DenseSet<std::tuple<QubitReferenceKind, uint32_t, uint64_t>> seen;
    bool hasAffineOperand = false;
    for (const auto& qubit : qubits) {
      if (qubit.provenIndex) {
        hasAffineOperand = true;
      } else if (!seen.insert({qubit.kind, qubit.symbol, qubit.index}).second) {
        return false;
      }
    }
    return !hasAffineOperand ||
           affineOperandsAreDistinct(qubits, affineComparisons);
  }

  [[nodiscard]] bool
  affineOperandsAreDistinct(ArrayRef<QubitReference> qubits,
                            size_t& affineComparisons) const {
    llvm::DenseMap<RegisterId, SmallVector<const QubitReference*>> byRegister;
    for (const auto& qubit : qubits) {
      if (qubit.kind == QubitReferenceKind::Register) {
        byRegister[qubit.symbol].push_back(&qubit);
      }
    }
    for (const auto& qubit : qubits) {
      if (!qubit.provenIndex) {
        continue;
      }
      for (const auto* other : byRegister[qubit.symbol]) {
        if (other == &qubit || (other->provenIndex && other < &qubit)) {
          continue;
        }
        if (!proveDistinct(*other, qubit, affineComparisons)) {
          return false;
        }
      }
    }
    return true;
  }

  [[nodiscard]] FailureOr<std::vector<QubitReference>>
  resolveQubitOperand(const Operand& operand) {
    if (operand.hardwareQubit) {
      if (!activeGate_.empty()) {
        return fail(operand.location,
                    "hardware qubits are not allowed in gate definitions");
      }
      hardwareQubits.insert(*operand.hardwareQubit);
      return std::vector<QubitReference>{
          {
              .kind = QubitReferenceKind::Hardware,
              .index = *operand.hardwareQubit,
              .provenIndex = std::nullopt,
          },
      };
    }
    const auto* symbol = lookup(operand.identifier);
    if (!activeGate_.empty()) {
      if (symbol == nullptr || symbol->kind != SymbolKind::GateQubit) {
        return fail(operand.location,
                    "unknown gate-local qubit '" + operand.identifier + "'");
      }
      if (operand.index || operand.slice) {
        return fail(operand.location, "gate-local qubits cannot be indexed");
      }
      return std::vector<QubitReference>{
          {
              .kind = QubitReferenceKind::GateArgument,
              .symbol = symbol->id,
              .provenIndex = std::nullopt,
          },
      };
    }
    if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
        program.registers[symbol->id].kind != RegisterKind::Qubit) {
      return fail(operand.location,
                  "unknown qubit register '" + operand.identifier + "'");
    }
    const auto reg = static_cast<RegisterId>(symbol->id);
    const auto width = program.registers[reg].width;
    if (operand.slice && program.registers[reg].isScalar) {
      return fail(operand.location, "cannot slice a scalar qubit");
    }
    const auto makeReference = [&](ExpressionId index) {
      QubitReference result{.symbol = reg};
      const auto& expression = program.expressions[index];
      if (expression.kind == ExpressionKind::Constant) {
        result.index =
            static_cast<uint64_t>(std::get<int64_t>(expression.constant));
      } else {
        result.provenIndex = index;
      }
      return result;
    };
    if (operand.slice) {
      MQT_OQ3_TRY_ASSIGN(indices, resolveSliceIndices(*operand.slice, width,
                                                      operand.location));
      std::vector<QubitReference> selection;
      for (const auto index : indices) {
        selection.push_back(makeReference(index));
      }
      return selection;
    }
    if (!operand.index) {
      if (failed(checkRegisterExpansion(width, operand.location))) {
        return failure();
      }
      std::vector<QubitReference> selection;
      selection.reserve(width);
      for (uint64_t index = 0; index < width; ++index) {
        selection.push_back({
            .kind = QubitReferenceKind::Register,
            .symbol = reg,
            .index = index,
            .provenIndex = std::nullopt,
        });
      }
      return selection;
    }
    MQT_OQ3_TRY_ASSIGN(constant,
                       constantIndex(*operand.index, width, operand.location));
    if (constant) {
      if (*constant >= width) {
        return fail(operand.location,
                    "cannot prove that qubit index is in bounds");
      }
      return std::vector<QubitReference>{
          {
              .kind = QubitReferenceKind::Register,
              .symbol = reg,
              .index = *constant,
              .provenIndex = std::nullopt,
          },
      };
    }
    MQT_OQ3_TRY_ASSIGN(index, analyzeExpression(*operand.index));
    if (!isInteger(program.expressions[index].type)) {
      return fail(operand.location,
                  "qubit index must be an integer expression");
    }
    const auto normalized = normalizeProvenIndex(index, width);
    if (!normalized) {
      return fail(operand.location,
                  "cannot prove that qubit index is in bounds");
    }
    return std::vector<QubitReference>{makeReference(*normalized)};
  }

  [[nodiscard]] LogicalResult checkBitRegisterScope(RegisterId reg,
                                                    SMLoc location) const {
    if (!activeGate_.empty()) {
      return fail(location,
                  "gate definitions cannot capture outer bit register '" +
                      program.registers[reg].name + "'");
    }
    return success();
  }

  [[nodiscard]] FailureOr<std::vector<frontend::BitReference>>
  resolveBits(const BitReference& reference,
              bool collapseWholeRegisterSlice = false) {
    if (!reference.additionalIndices.empty()) {
      return fail(reference.location, "only arrays support multiple indices");
    }
    const auto* symbol = lookup(reference.identifier);
    if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
        program.registers[symbol->id].kind == RegisterKind::Qubit) {
      return fail(reference.location,
                  "unknown classical register '" + reference.identifier + "'");
    }
    const auto reg = static_cast<RegisterId>(symbol->id);
    if (failed(checkBitRegisterScope(reg, reference.location))) {
      return failure();
    }
    const auto width = program.registers[reg].width;
    if (reference.slice && program.registers[reg].isScalar) {
      return fail(reference.location, "cannot slice a scalar bit");
    }
    const auto makeReference = [&](ExpressionId index) {
      frontend::BitReference result{.reg = reg};
      const auto& expression = program.expressions[index];
      if (expression.kind == ExpressionKind::Constant) {
        result.index =
            static_cast<uint64_t>(std::get<int64_t>(expression.constant));
      } else {
        result.dynamicIndex = index;
        result.provenInBounds = true;
      }
      return result;
    };
    if (reference.slice) {
      MQT_OQ3_TRY_ASSIGN(indices,
                         resolveSliceIndices(*reference.slice, width,
                                             reference.location,
                                             collapseWholeRegisterSlice));
      std::vector<frontend::BitReference> result;
      for (const auto index : indices) {
        result.push_back(makeReference(index));
      }
      return result;
    }
    if (!reference.index) {
      std::vector<frontend::BitReference> result;
      result.reserve(width);
      for (uint64_t index = 0; index < width; ++index) {
        result.push_back({
            .reg = reg,
            .index = index,
            .dynamicIndex = std::nullopt,
        });
      }
      return result;
    }
    MQT_OQ3_TRY_ASSIGN(
        constant, constantIndex(*reference.index, width, reference.location));
    if (constant) {
      if (*constant >= width) {
        return fail(reference.location, "classical bit index is out of bounds");
      }
      return std::vector<frontend::BitReference>{
          {.reg = reg, .index = *constant, .dynamicIndex = std::nullopt},
      };
    }
    MQT_OQ3_TRY_ASSIGN(dynamic, analyzeExpression(*reference.index));
    if (!isInteger(program.expressions[dynamic].type)) {
      return fail(reference.location,
                  "classical bit index must be an integer expression");
    }
    if (const auto normalized = normalizeProvenIndex(dynamic, width)) {
      return std::vector<frontend::BitReference>{makeReference(*normalized)};
    }
    return std::vector<frontend::BitReference>{
        {.reg = reg, .dynamicIndex = dynamic},
    };
  }

  [[nodiscard]] bool
  ensureBitsInitialized(RegisterId reg,
                        std::optional<uint64_t> index = std::nullopt) {
    auto& declaration = program.registers[reg];
    const auto& written = *initializedBits[registerStateSlots_[reg]];
    if (declaration.zeroInitialize ||
        (index ? written[*index] : written.all())) {
      return true;
    }
    // Materialize the compatibility default only if an unwritten bit is read.
    declaration.zeroInitialize = gatePolicy == GatePolicy::MQTCompatibility;
    return declaration.zeroInitialize;
  }

  [[nodiscard]] LogicalResult
  ensureBitInitialized(const frontend::BitReference& bit, SMLoc location) {
    if (bit.dynamicIndex) {
      if (ensureBitsInitialized(bit.reg)) {
        return success();
      }
      return fail(location,
                  "dynamic classical index may read an uninitialized bit");
    }
    if (!ensureBitsInitialized(bit.reg, bit.index)) {
      return fail(location, "classical condition bit has not been initialized");
    }
    return success();
  }

  [[nodiscard]] LogicalResult finalizeOutputs() {
    program.outputs =
        explicitOutputs.empty() ? implicitOutputs : explicitOutputs;
    for (const auto output : program.outputs) {
      if (output.kind == OutputKind::Scalar) {
        if (!initializedScalars[scalarStateSlots_[output.symbol]]) {
          return fail(program.scalars[output.symbol].location,
                      "Output scalar '" + program.scalars[output.symbol].name +
                          "' is not initialized.");
        }
        continue;
      }
      const auto reg = static_cast<RegisterId>(output.symbol);
      if (!ensureBitsInitialized(reg)) {
        return fail(program.registers[reg].location,
                    "Output register '" + program.registers[reg].name +
                        "' is not fully initialized.");
      }
    }
    return success();
  }
};

#undef MQT_OQ3_TRY_ASSIGN

} // namespace

static SourceLocation sourcePosition(const llvm::SourceMgr& sources,
                                     llvm::SMLoc location) {
  if (!location.isValid()) {
    return {};
  }
  const auto bufferId = sources.FindBufferContainingLoc(location);
  if (bufferId == 0) {
    return {};
  }
  const auto [line, column] = sources.getLineAndColumn(location, bufferId);
  const auto* buffer = sources.getMemoryBuffer(bufferId);
  return {
      .filename = buffer->getBufferIdentifier().str(),
      .line = line,
      .column = column,
      .includeStack = {},
  };
}

SourceLocation sourceLocation(const llvm::SourceMgr& sources,
                              const llvm::SMLoc location) {
  if (!location.isValid()) {
    return {};
  }
  auto result = sourcePosition(sources, location);
  const auto bufferId = sources.FindBufferContainingLoc(location);
  if (bufferId == 0) {
    return result;
  }
  auto parent = sources.getParentIncludeLoc(bufferId);
  while (parent.isValid()) {
    const auto parentBufferId = sources.FindBufferContainingLoc(parent);
    if (parentBufferId == 0) {
      break;
    }
    const auto [parentLine, parentColumn] =
        sources.getLineAndColumn(parent, parentBufferId);
    result.includeStack.push_back({
        .filename = sources.getMemoryBuffer(parentBufferId)
                        ->getBufferIdentifier()
                        .str(),
        .line = parentLine,
        .column = parentColumn,
    });
    parent = sources.getParentIncludeLoc(parentBufferId);
  }
  return result;
}

AnalysisResult analyzeSyntaxProgram(const SyntaxProgram& syntax,
                                    const llvm::SourceMgr& sources,
                                    GatePolicy gatePolicy) {
  return SemanticAnalyzer(syntax, sources, gatePolicy).run();
}

} // namespace mlir::openqasm::frontend::detail
