/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "OpenQASMToQCEmitter.h"

#include "mqt/Compiler/NativeGates.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/DelayUnit.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Support/IntegerExpressions.h"
#include "mqt/Target/OpenQASM/Frontend.h"
#include "mqt/Target/OpenQASM/GateCatalog.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/SaveAndRestore.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::qc::detail {

/// Wrap `location` in call sites for the include stack of `source`.
static Location
withIncludeStack(Location location,
                 const openqasm::frontend::SourceLocation& source,
                 MLIRContext& context) {
  for (const auto& frame : source.includeStack) {
    location = CallSiteLoc::get(location,
                                FileLineColLoc::get(&context, frame.filename,
                                                    frame.line, frame.column));
  }
  return location;
}

namespace {

namespace frontend = openqasm::frontend;
using openqasm::frontend::GateCatalogEntry;

class OpenQASMToQCEmitter {
  class EmissionBudget final : public OpBuilder::Listener {
  public:
    explicit EmissionBudget(MLIRContext& mlirContext, size_t limit)
        : operationLimit(limit), location(UnknownLoc::get(&mlirContext)) {}

    void setLocation(const Location newLocation) { location = newLocation; }

    [[nodiscard]] bool canConstruct(const size_t amount) {
      if (exhausted || amount > operationLimit - operationCount) {
        report();
        return false;
      }
      return true;
    }

    [[nodiscard]] bool isExhausted() const { return exhausted; }

    void notifyOperationInserted(Operation* /*operation*/,
                                 OpBuilder::InsertPoint /*previous*/) override {
      if (exhausted) {
        return;
      }
      ++operationCount;
      if (operationCount > operationLimit) {
        report();
      }
    }

  private:
    size_t operationCount = 0;
    size_t operationLimit;
    Location location;
    bool exhausted = false;

    void report() {
      if (exhausted) {
        return;
      }
      exhausted = true;
      emitError(location)
          << "OpenQASM QC emission error: emitted operation count exceeds the "
             "safe emission limit";
    }
  };

public:
  OpenQASMToQCEmitter(const openqasm::frontend::TypedProgram& typedProgram,
                      MLIRContext& mlirContext, size_t operationLimit)
      : program(typedProgram), context(mlirContext),
        emissionBudget(context, operationLimit), builder(&context),
        qubitValues(program.registers.size()),
        classicalRegisters(program.registers.size()),
        scalarValues(program.scalars.size()),
        arrayValues_(program.arrays.size()),
        subroutineFunctions_(program.subroutines.size()) {
    context.loadDialect<
        qc::QCDialect, arith::ArithDialect, cf::ControlFlowDialect,
        func::FuncDialect, math::MathDialect, memref::MemRefDialect,
        scf::SCFDialect, ub::UBDialect, bufferization::BufferizationDialect>();
    builder.setListener(&emissionBudget);
    builder.initialize();
    mainEntry = builder.getInsertionBlock();
    const auto isMain = [](const auto& definition) {
      return definition.name == "main";
    };
    if (llvm::any_of(program.gates, isMain) ||
        llvm::any_of(program.subroutines, isMain)) {
      // A dot cannot occur in a source identifier.
      cast<func::FuncOp>(builder.getInsertionBlock()->getParentOp())
          .setName("mqt.entry");
    }
  }

  OwningOpRef<ModuleOp> emit() {
    if (emissionBudget.isExhausted() || !preflight()) {
      return nullptr;
    }
    auto entry = cast<func::FuncOp>(builder.getInsertionBlock()->getParentOp());
    SmallVector<DictionaryAttr> attrs;
    SmallVector<Location> locations;
    for (const auto id : program.inputs) {
      const auto& input = program.scalars[id];
      attrs.push_back(builder.getDictionaryAttr({
          builder.getNamedAttr(
              mqt::MQTDialect::InputNameAttrHelper::getNameStr(),
              builder.getStringAttr(input.name)),
      }));
      locations.push_back(getLocation(input.location));
    }
    if (failed(entry.insertArguments(
            SmallVector<unsigned>(attrs.size(), 0U),
            SmallVector<Type>(attrs.size(), builder.getF64Type()), attrs,
            locations))) {
      emitError(entry.getLoc(),
                "OpenQASM QC emission error: cannot create inputs");
      return nullptr;
    }
    for (auto [id, argument] :
         llvm::zip_equal(program.inputs, entry.getArguments())) {
      scalarValues[id] = argument;
    }
    // Semantic analysis requires gate definitions to precede their callers.
    for (const auto& gate : program.gates) {
      emitGateDefinition(gate);
      scalarUpdates_.clear();
      if (emissionFailed || emissionBudget.isExhausted()) {
        return nullptr;
      }
    }
    for (const auto [index, subroutine] :
         llvm::enumerate(program.subroutines)) {
      emitSubroutineDefinition(index, subroutine);
      if (emissionFailed || emissionBudget.isExhausted()) {
        return nullptr;
      }
    }
    for (const auto statement : program.body) {
      emitStatement(statement, {}, {});
      scalarUpdates_.clear();
      if (emissionFailed || emissionBudget.isExhausted()) {
        return nullptr;
      }
    }

    SmallVector<Value> results;
    for (const auto output : program.outputs) {
      if (output.kind == frontend::OutputKind::Scalar) {
        auto value = scalarValues.at(output.symbol);
        if (!value) {
          emitError(getLocation(program.scalars[output.symbol].location))
              << "OpenQASM QC emission error: output scalar '"
              << program.scalars[output.symbol].name << "' has no value";
          return nullptr;
        }
        results.push_back(value);
        continue;
      }
      const auto outputRegister =
          static_cast<frontend::RegisterId>(output.symbol);
      auto reg = classicalRegisters[outputRegister];
      if (!reg) {
        emitError(getLocation(program.registers[outputRegister].location))
            << "OpenQASM QC emission error: output register '"
            << program.registers[outputRegister].name
            << "' has no classical storage";
        return nullptr;
      }
      results.push_back(reg);
    }

    auto moduleOp = builder.finalize(results);
    if (!moduleOp || emissionBudget.isExhausted()) {
      return nullptr;
    }
    return moduleOp;
  }

private:
  // The engine cannot exist without the program and context that outlive it.
  const openqasm::frontend::TypedProgram& program;
  MLIRContext& context;
  StringAttr filename;
  Block* mainEntry = nullptr;
  DenseMap<uint64_t, Value> registerIndices;
  EmissionBudget emissionBudget;
  qc::QCProgramBuilder builder;
  std::vector<Value> qubitValues;
  std::vector<Value> classicalRegisters;
  std::vector<Value> scalarValues;
  std::vector<Value> arrayValues_;
  std::optional<std::pair<frontend::ExpressionId, Value>> assignmentLhs_;
  llvm::DenseMap<frontend::ArrayId, Value> arraySnapshots_;
  llvm::DenseMap<frontend::ScalarId, Value> provenInductionValues;
  struct EmittedGate {
    func::FuncOp function;
    bool hasStructuredControlFlow;
  };
  SmallVector<EmittedGate> customGates;
  SmallVector<func::FuncOp> subroutineFunctions_;
  bool emissionFailed = false;
  QCProgramBuilder::LoopBuilder* activeLoop = nullptr;
  SmallVector<frontend::ScalarId> breakSlots;
  SmallVector<Value> breakPrefix;
  bool flowReachable = true;

  using StateSlot = frontend::ScalarId;
  /// Undo only writes since a branch/loop checkpoint, including new locals.
  SmallVector<std::pair<StateSlot, Value>> scalarUpdates_;

  [[nodiscard]] Location getLocation(const frontend::SourceLocation& source) {
    // Statements of one file share its name; skip re-uniquing it per statement.
    if (!filename || filename.getValue() != source.filename) {
      filename = StringAttr::get(&context, source.filename);
    }
    Location location =
        FileLineColLoc::get(filename, source.line, source.column);
    return source.includeStack.empty()
               ? location
               : withIncludeStack(location, source, context);
  }

  [[nodiscard]] static bool
  isExactlyRepresentableAsDouble(const uint64_t magnitude) {
    if (magnitude == 0) {
      return true;
    }
    auto significand = magnitude;
    while ((significand & 1U) == 0) {
      significand >>= 1U;
    }
    return std::bit_width(significand) <= std::numeric_limits<double>::digits;
  }

  [[nodiscard]] static bool
  isExactlyRepresentableAsDouble(const frontend::ScalarExpression& expression) {
    if (expression.kind != frontend::ExpressionKind::Constant) {
      return true;
    }
    if (expression.type == frontend::ScalarType::Uint) {
      return isExactlyRepresentableAsDouble(
          std::get<uint64_t>(expression.constant));
    }
    if (expression.type != frontend::ScalarType::Int) {
      return true;
    }
    const auto value = std::get<int64_t>(expression.constant);
    const auto magnitude = value < 0 ? static_cast<uint64_t>(-(value + 1)) + 1U
                                     : static_cast<uint64_t>(value);
    return isExactlyRepresentableAsDouble(magnitude);
  }

  [[nodiscard]] bool statementsRequireStructuredControlFlow(
      const ArrayRef<openqasm::frontend::StatementId> statements) const {
    return llvm::any_of(statements, [&](const auto id) {
      const auto& data = program.statements.at(id).data;
      if (std::holds_alternative<openqasm::frontend::ForStatement>(data) ||
          std::holds_alternative<openqasm::frontend::WhileStatement>(data)) {
        return true;
      }
      const auto* application =
          std::get_if<openqasm::frontend::GateApplication>(&data);
      if (application != nullptr) {
        if (const auto* id =
                std::get_if<frontend::GateId>(&application->callee)) {
          return customGates[*id].hasStructuredControlFlow;
        }
      }
      return false;
    });
  }

  [[nodiscard]] bool
  statementsAreUnitary(ArrayRef<frontend::StatementId> statements) const {
    return llvm::all_of(statements, [&](const auto id) {
      const auto& data = program.statements.at(id).data;
      if (const auto* loop = std::get_if<frontend::ForStatement>(&data)) {
        return constantRangeTripCount(*loop).has_value() &&
               statementsAreUnitary(loop->body);
      }
      const auto* application = std::get_if<frontend::GateApplication>(&data);
      if (application == nullptr) {
        return false;
      }
      if (const auto* gate =
              std::get_if<frontend::GateId>(&application->callee)) {
        return mqt::isUnitaryFunction(customGates[*gate].function);
      }
      return true;
    });
  }

  Value emitProvenIndexExpression(OpBuilder& opBuilder,
                                  const frontend::ExpressionId id) {
    if (emissionBudget.isExhausted()) {
      return {};
    }
    const auto& expression = program.expressions.at(id);
    auto loc = opBuilder.getInsertionPoint() == opBuilder.getBlock()->end()
                   ? opBuilder.getUnknownLoc()
                   : opBuilder.getInsertionPoint()->getLoc();
    switch (expression.kind) {
    case frontend::ExpressionKind::Constant: {
      const auto value =
          expression.type == frontend::ScalarType::Uint
              ? static_cast<int64_t>(std::get<uint64_t>(expression.constant))
              : std::get<int64_t>(expression.constant);
      return arith::ConstantIndexOp::create(opBuilder, loc, value);
    }
    case frontend::ExpressionKind::Variable: {
      const auto induction = provenInductionValues.find(expression.variable);
      if (induction == provenInductionValues.end()) {
        llvm_unreachable("proven index refers to an inactive induction");
      }
      return induction->second;
    }
    case frontend::ExpressionKind::Cast:
      return emitProvenIndexExpression(opBuilder, expression.lhs);
    case frontend::ExpressionKind::Negate: {
      auto zero = arith::ConstantIndexOp::create(opBuilder, loc, 0);
      auto operand = emitProvenIndexExpression(opBuilder, expression.lhs);
      if (!operand) {
        return {};
      }
      return arith::SubIOp::create(opBuilder, loc, zero, operand);
    }
    case frontend::ExpressionKind::Add:
    case frontend::ExpressionKind::Subtract:
    case frontend::ExpressionKind::Multiply: {
      auto lhs = emitProvenIndexExpression(opBuilder, expression.lhs);
      if (!lhs) {
        return {};
      }
      auto rhs = emitProvenIndexExpression(opBuilder, expression.rhs);
      if (!rhs) {
        return {};
      }
      switch (expression.kind) {
      case frontend::ExpressionKind::Add:
        return arith::AddIOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::Subtract:
        return arith::SubIOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::Multiply:
        return arith::MulIOp::create(opBuilder, loc, lhs, rhs);
      default:
        llvm_unreachable("not a proven affine binary expression");
      }
    }
    default:
      llvm_unreachable("semantic analysis produced a non-affine expression");
    }
  }

  [[nodiscard]] bool preflight() {
    const bool hasDeclaredQubits =
        llvm::any_of(program.registers, [](const auto& declaration) {
          return declaration.kind == frontend::RegisterKind::Qubit;
        });
    if (hasDeclaredQubits) {
      for (const auto& condition : program.conditions) {
        if (condition.kind == frontend::ConditionKind::Measurement &&
            condition.measurement.kind ==
                frontend::QubitReferenceKind::Hardware) {
          emitError(getLocation(condition.location))
              << "OpenQASM QC emission error: mixing physical and declared "
                 "qubits is not supported by the QC translation";
          return false;
        }
      }
      for (const auto& statement : program.statements) {
        const auto containsHardwareQubit = std::visit(
            [](const auto& data) {
              using T = std::decay_t<decltype(data)>;
              if constexpr (std::is_same_v<T, frontend::GateApplication> ||
                            std::is_same_v<T, frontend::MeasurementStatement> ||
                            std::is_same_v<T, frontend::ResetStatement> ||
                            std::is_same_v<T, frontend::BarrierStatement>) {
                return llvm::any_of(data.qubits, [](const auto& qubit) {
                  return qubit.kind == frontend::QubitReferenceKind::Hardware;
                });
              }
              if constexpr (std::is_same_v<T, frontend::DelayStatement>) {
                return data.qubit.kind ==
                       frontend::QubitReferenceKind::Hardware;
              }
              return false;
            },
            statement.data);
        if (containsHardwareQubit) {
          emitError(getLocation(statement.location))
              << "OpenQASM QC emission error: mixing physical and declared "
                 "qubits is not supported by the QC translation";
          return false;
        }
      }
    }
    return true;
  }

  [[nodiscard]] static Value emitIntegerPower(OpBuilder& opBuilder,
                                              Location loc, Value base,
                                              Value exponent) {
    auto zero = arith::ConstantIntOp::create(opBuilder, loc, 0, 64);
    auto one = arith::ConstantIntOp::create(opBuilder, loc, 1, 64);
    auto power = scf::WhileOp::create(
        opBuilder, loc,
        TypeRange{base.getType(), base.getType(), exponent.getType()},
        ValueRange{one, base, exponent},
        [&](OpBuilder& nested, Location nestedLoc, ValueRange arguments) {
          auto active = arith::CmpIOp::create(
              nested, nestedLoc, arith::CmpIPredicate::ne, arguments[2], zero);
          scf::ConditionOp::create(nested, nestedLoc, active, arguments);
        },
        [&](OpBuilder& nested, Location nestedLoc, ValueRange arguments) {
          auto lowBit =
              arith::AndIOp::create(nested, nestedLoc, arguments[2], one);
          auto odd = arith::CmpIOp::create(
              nested, nestedLoc, arith::CmpIPredicate::ne, lowBit, zero);
          auto product = arith::MulIOp::create(nested, nestedLoc, arguments[0],
                                               arguments[1]);
          auto nextResult = arith::SelectOp::create(nested, nestedLoc, odd,
                                                    product, arguments[0]);
          auto nextExponent =
              arith::ShRUIOp::create(nested, nestedLoc, arguments[2], one);
          auto nextBase = arith::MulIOp::create(nested, nestedLoc, arguments[1],
                                                arguments[1]);
          scf::YieldOp::create(nested, nestedLoc,
                               ValueRange{nextResult, nextBase, nextExponent});
        });
    return power.getResult(0);
  }

  [[nodiscard]] Value
  emitBitVectorExpression(OpBuilder& opBuilder,
                          const frontend::BitVectorExpressionId id) {
    if (emissionBudget.isExhausted()) {
      return {};
    }
    const auto& expression = program.bitVectorExpressions.at(id);
    auto loc = UnknownLoc::get(opBuilder.getContext());
    const auto type =
        opBuilder.getIntegerType(static_cast<unsigned>(expression.width));
    switch (expression.kind) {
    case frontend::BitVectorExpressionKind::Call: {
      auto call = emitSubroutineCall(opBuilder, expression.call);
      return call ? call.getResult(0) : Value{};
    }
    case frontend::BitVectorExpressionKind::ScalarCast:
      return emitExpression(opBuilder, expression.scalar, {});
    case frontend::BitVectorExpressionKind::Constant:
      return arith::ConstantOp::create(
          opBuilder, loc, IntegerAttr::get(type, expression.constant));
    case frontend::BitVectorExpressionKind::Register: {
      auto reg = classicalRegisters.at(expression.reg);
      assert(reg && "semantic analysis must declare bit registers before use");
      if (expression.selection.empty()) {
        return cbit::ReadOp::create(opBuilder, loc, type, reg).getResult();
      }
      Value packed = arith::ConstantIntOp::create(opBuilder, loc, type, 0);
      for (const auto& [ordinal, reference] :
           llvm::enumerate(expression.selection)) {
        if (emissionBudget.isExhausted()) {
          return {};
        }
        auto bit = readBit(reference);
        if (!bit) {
          return {};
        }
        auto extended =
            emitScalarCast(opBuilder, loc, bit, frontend::ScalarType::Bool,
                           frontend::ScalarType::Uint, type.getWidth());
        auto shift = arith::ConstantIntOp::create(
            opBuilder, loc, type, static_cast<int64_t>(ordinal));
        auto shifted = arith::ShLIOp::create(opBuilder, loc, extended, shift);
        packed = arith::OrIOp::create(opBuilder, loc, packed, shifted);
      }
      return packed;
    }
    case frontend::BitVectorExpressionKind::Not: {
      auto operand = emitBitVectorExpression(opBuilder, expression.operand);
      if (!operand) {
        return {};
      }
      auto ones = arith::ConstantOp::create(
          opBuilder, loc,
          IntegerAttr::get(type, APInt::getAllOnes(expression.width)));
      return arith::XOrIOp::create(opBuilder, loc, operand, ones);
    }
    case frontend::BitVectorExpressionKind::And:
    case frontend::BitVectorExpressionKind::Or:
    case frontend::BitVectorExpressionKind::Xor: {
      auto lhs = emitBitVectorExpression(opBuilder, expression.operand);
      if (!lhs) {
        return {};
      }
      auto rhs = emitBitVectorExpression(opBuilder, expression.rhs);
      if (!rhs) {
        return {};
      }
      if (expression.kind == frontend::BitVectorExpressionKind::And) {
        return arith::AndIOp::create(opBuilder, loc, lhs, rhs);
      }
      if (expression.kind == frontend::BitVectorExpressionKind::Or) {
        return arith::OrIOp::create(opBuilder, loc, lhs, rhs);
      }
      return arith::XOrIOp::create(opBuilder, loc, lhs, rhs);
    }
    case frontend::BitVectorExpressionKind::ShiftLeft:
    case frontend::BitVectorExpressionKind::ShiftRight: {
      auto operand = emitBitVectorExpression(opBuilder, expression.operand);
      if (!operand) {
        return {};
      }
      auto distance = emitExpression(opBuilder, expression.distance, {});
      if (!distance) {
        return {};
      }
      return mqt::buildZeroFillingShift(
          opBuilder, loc, operand, distance,
          expression.kind == frontend::BitVectorExpressionKind::ShiftLeft);
    }
    case frontend::BitVectorExpressionKind::RotateLeft:
    case frontend::BitVectorExpressionKind::RotateRight:
      break;
    }

    auto operand = emitBitVectorExpression(opBuilder, expression.operand);
    if (!operand) {
      return {};
    }
    const auto emitRotation = [&](Value shift) -> Value {
      context.getOrLoadDialect<LLVM::LLVMDialect>();
      if (expression.kind == frontend::BitVectorExpressionKind::RotateLeft) {
        return LLVM::FshlOp::create(opBuilder, loc, operand, operand, shift);
      }
      return LLVM::FshrOp::create(opBuilder, loc, operand, operand, shift);
    };

    const auto& distanceExpression =
        program.expressions.at(expression.distance);
    if (distanceExpression.kind == frontend::ExpressionKind::Constant) {
      const auto distance = std::get<int64_t>(distanceExpression.constant);
      const auto width = static_cast<int64_t>(expression.width);
      auto normalized = distance % width;
      if (normalized < 0) {
        normalized += width;
      }
      if (normalized == 0) {
        return operand;
      }
      auto shift = arith::ConstantIntOp::create(
          opBuilder, loc, normalized, static_cast<unsigned>(expression.width));
      return emitRotation(shift);
    }

    auto distance = emitExpression(opBuilder, expression.distance, {});
    if (!distance) {
      return {};
    }
    distance =
        emitScalarCast(opBuilder, loc, distance, frontend::ScalarType::Int,
                       frontend::ScalarType::Int);
    auto widthConstant = arith::ConstantIntOp::create(
        opBuilder, loc, static_cast<int64_t>(expression.width), 64);
    auto remainder =
        arith::RemSIOp::create(opBuilder, loc, distance, widthConstant);
    // Funnel shifts reduce their unsigned count modulo the bit width.
    // Adding the width keeps the signed remainder nonnegative and still fits
    // in the packed integer, including at width one.
    auto biased =
        arith::AddIOp::create(opBuilder, loc, remainder, widthConstant);
    return emitRotation(
        emitScalarCast(opBuilder, loc, biased, frontend::ScalarType::Uint,
                       frontend::ScalarType::Uint, type.getWidth()));
  }

  [[nodiscard]] TypedAttr constantAttribute(frontend::ExpressionId id) {
    const auto& expression = program.expressions.at(id);
    auto type = scalarType(expression.type, expression.integerWidth);
    if (expression.kind == frontend::ExpressionKind::Cast) {
      auto source = constantAttribute(expression.lhs);
      if (!source) {
        return {};
      }
      if (source.getType() == type) {
        return source;
      }
      if (auto integer = dyn_cast<IntegerAttr>(source)) {
        const bool isSigned = program.expressions[expression.lhs].type ==
                              frontend::ScalarType::Int;
        if (auto target = dyn_cast<IntegerType>(type)) {
          return IntegerAttr::get(
              target, isSigned
                          ? integer.getValue().sextOrTrunc(target.getWidth())
                          : integer.getValue().zextOrTrunc(target.getWidth()));
        }
        if (type.isF64()) {
          APFloat value(0.0);
          value.convertFromAPInt(integer.getValue(), isSigned,
                                 APFloat::rmNearestTiesToEven);
          return FloatAttr::get(type, value);
        }
      }
      // Floating-to-integer casts retain the scalar lowering's poison behavior.
      return {};
    }
    if (expression.kind != frontend::ExpressionKind::Constant) {
      return {};
    }
    return std::visit(
        [&](auto value) -> TypedAttr {
          using T = decltype(value);
          if constexpr (std::is_same_v<T, double>) {
            return FloatAttr::get(type, value);
          } else {
            return IntegerAttr::get(
                type, APInt(cast<IntegerType>(type).getWidth(),
                            static_cast<uint64_t>(value), std::is_signed_v<T>));
          }
        },
        expression.constant);
  }

  Value emitExpression(OpBuilder& opBuilder, const frontend::ExpressionId id,
                       ValueRange gateParameters) {
    if (emissionBudget.isExhausted()) {
      return {};
    }
    if (assignmentLhs_ && assignmentLhs_->first == id) {
      return assignmentLhs_->second;
    }
    const auto& expression = program.expressions.at(id);
    auto loc = opBuilder.getInsertionPoint() == opBuilder.getBlock()->end()
                   ? opBuilder.getUnknownLoc()
                   : opBuilder.getInsertionPoint()->getLoc();
    switch (expression.kind) {
    case frontend::ExpressionKind::Call: {
      auto call = emitSubroutineCall(opBuilder, expression.call);
      return call ? call.getResult(0) : Value{};
    }
    case frontend::ExpressionKind::Constant:
      return arith::ConstantOp::create(opBuilder, loc, constantAttribute(id));
    case frontend::ExpressionKind::GateParameter:
      return gateParameters[expression.parameter];
    case frontend::ExpressionKind::Variable:
      return scalarValues.at(expression.variable);
    case frontend::ExpressionKind::ArrayLoad: {
      auto indices =
          emitArrayIndices(opBuilder, expression.array, expression.indices);
      if (failed(indices)) {
        return {};
      }
      return memref::LoadOp::create(
          opBuilder, loc, arrayValues_.at(expression.array), *indices);
    }
    case frontend::ExpressionKind::ArraySize: {
      const auto& query =
          program.arraySizeQueries.at(expression.arraySizeQuery);
      Value extent =
          query.extent < 0
              ? arrayExtent(opBuilder, query.array, query.dimension)
              : arith::ConstantIntOp::create(opBuilder, loc, query.extent, 64);
      auto range =
          emitArrayRange(opBuilder, query.range, extent, gateParameters);
      if (!range[1] || emissionBudget.isExhausted()) {
        return {};
      }
      return arith::IndexCastOp::create(opBuilder, loc, opBuilder.getI64Type(),
                                        range[1]);
    }
    case frontend::ExpressionKind::Cast: {
      auto operand = emitExpression(opBuilder, expression.lhs, gateParameters);
      if (!operand) {
        return {};
      }
      return emitScalarCast(opBuilder, loc, operand,
                            program.expressions.at(expression.lhs).type,
                            expression.type, expression.integerWidth);
    }
    case frontend::ExpressionKind::BitVectorCast: {
      return emitBitVectorExpression(opBuilder, expression.bitVector);
    }
    case frontend::ExpressionKind::Condition:
      return emitCondition(expression.condition, gateParameters, {});
    case frontend::ExpressionKind::BitNot: {
      auto operand = emitExpression(opBuilder, expression.lhs, gateParameters);
      if (!operand) {
        return {};
      }
      auto ones =
          arith::ConstantIntOp::create(opBuilder, loc, operand.getType(), -1);
      return arith::XOrIOp::create(opBuilder, loc, operand, ones);
    }
    case frontend::ExpressionKind::BitAnd:
    case frontend::ExpressionKind::BitOr:
    case frontend::ExpressionKind::BitXor:
    case frontend::ExpressionKind::ShiftLeft:
    case frontend::ExpressionKind::ShiftRight: {
      auto lhs = emitExpression(opBuilder, expression.lhs, gateParameters);
      if (!lhs) {
        return {};
      }
      auto rhs = emitExpression(opBuilder, expression.rhs, gateParameters);
      if (!rhs) {
        return {};
      }
      switch (expression.kind) {
      case frontend::ExpressionKind::BitAnd:
        return arith::AndIOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::BitOr:
        return arith::OrIOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::BitXor:
        return arith::XOrIOp::create(opBuilder, loc, lhs, rhs);
      default:
        return mqt::buildZeroFillingShift(
            opBuilder, loc, lhs, rhs,
            expression.kind == frontend::ExpressionKind::ShiftLeft);
      }
    }
    case frontend::ExpressionKind::Negate: {
      auto operand = emitExpression(opBuilder, expression.lhs, gateParameters);
      if (!operand) {
        return {};
      }
      if (isa<FloatType>(operand.getType())) {
        return arith::NegFOp::create(opBuilder, loc, operand);
      }
      auto zero =
          arith::ConstantIntOp::create(opBuilder, loc, operand.getType(), 0);
      return arith::SubIOp::create(opBuilder, loc, zero, operand);
    }
    case frontend::ExpressionKind::ArcCos:
    case frontend::ExpressionKind::ArcSin:
    case frontend::ExpressionKind::ArcTan:
    case frontend::ExpressionKind::Ceiling:
    case frontend::ExpressionKind::Sin:
    case frontend::ExpressionKind::Cos:
    case frontend::ExpressionKind::Floor:
    case frontend::ExpressionKind::Tan:
    case frontend::ExpressionKind::Exp:
    case frontend::ExpressionKind::Log:
    case frontend::ExpressionKind::Sqrt: {
      Value operand = emitExpression(opBuilder, expression.lhs, gateParameters);
      if (!operand) {
        return {};
      }
      assert(isa<FloatType>(operand.getType()) &&
             "semantic analysis must normalize math operands");
      switch (expression.kind) {
      case frontend::ExpressionKind::ArcCos:
        return math::AcosOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::ArcSin:
        return math::AsinOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::ArcTan:
        return math::AtanOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Ceiling:
        return math::CeilOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Sin:
        return math::SinOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Cos:
        return math::CosOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Floor:
        return math::FloorOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Tan:
        return math::TanOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Exp:
        return math::ExpOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Log:
        return math::LogOp::create(opBuilder, loc, operand);
      case frontend::ExpressionKind::Sqrt:
        return math::SqrtOp::create(opBuilder, loc, operand);
      default:
        llvm_unreachable("unknown scalar math function");
      }
    }
    case frontend::ExpressionKind::PopCount: {
      const auto& bitVector =
          program.bitVectorExpressions.at(expression.bitVector);
      auto packed = emitBitVectorExpression(opBuilder, expression.bitVector);
      if (!packed) {
        return {};
      }
      auto count = math::CtPopOp::create(opBuilder, loc, packed);
      if (bitVector.width < 64) {
        return arith::ExtUIOp::create(opBuilder, loc, opBuilder.getI64Type(),
                                      count);
      }
      if (bitVector.width > 64) {
        return arith::TruncIOp::create(opBuilder, loc, opBuilder.getI64Type(),
                                       count);
      }
      return count;
    }
    case frontend::ExpressionKind::Add:
    case frontend::ExpressionKind::Subtract:
    case frontend::ExpressionKind::Multiply:
    case frontend::ExpressionKind::Divide:
    case frontend::ExpressionKind::Modulo:
    case frontend::ExpressionKind::Power: {
      auto lhs = emitExpression(opBuilder, expression.lhs, gateParameters);
      if (!lhs) {
        return {};
      }
      auto rhs = emitExpression(opBuilder, expression.rhs, gateParameters);
      if (!rhs) {
        return {};
      }
      if (expression.type != frontend::ScalarType::Float &&
          expression.type != frontend::ScalarType::Angle) {
        const bool isUnsigned = expression.type == frontend::ScalarType::Uint;
        if (expression.kind == frontend::ExpressionKind::Divide ||
            expression.kind == frontend::ExpressionKind::Modulo) {
          if (expression.kind == frontend::ExpressionKind::Divide) {
            return isUnsigned ? arith::DivUIOp::create(opBuilder, loc, lhs, rhs)
                                    .getResult()
                              : arith::DivSIOp::create(opBuilder, loc, lhs, rhs)
                                    .getResult();
          }
          return isUnsigned ? arith::RemUIOp::create(opBuilder, loc, lhs, rhs)
                                  .getResult()
                            : arith::RemSIOp::create(opBuilder, loc, lhs, rhs)
                                  .getResult();
        }
        if (expression.kind == frontend::ExpressionKind::Power) {
          return emitIntegerPower(opBuilder, loc, lhs, rhs);
        }
        // Like explicit integer casts, runtime integer arithmetic wraps at its
        // width.
        switch (expression.kind) {
        case frontend::ExpressionKind::Add:
          return arith::AddIOp::create(opBuilder, loc, lhs, rhs);
        case frontend::ExpressionKind::Subtract:
          return arith::SubIOp::create(opBuilder, loc, lhs, rhs);
        case frontend::ExpressionKind::Multiply:
          return arith::MulIOp::create(opBuilder, loc, lhs, rhs);
        default:
          llvm_unreachable("not an integer binary expression");
        }
      }
      switch (expression.kind) {
      case frontend::ExpressionKind::Add:
        return arith::AddFOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::Subtract:
        return arith::SubFOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::Multiply:
        return arith::MulFOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::Divide:
        return arith::DivFOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::Modulo:
        return arith::RemFOp::create(opBuilder, loc, lhs, rhs);
      case frontend::ExpressionKind::Power:
        return math::PowFOp::create(opBuilder, loc, lhs, rhs);
      default:
        llvm_unreachable("not a floating-point binary expression");
      }
    }
    }
    llvm_unreachable("unknown scalar expression kind");
  }

  [[nodiscard]] Value
  emitClassicalIndex(OpBuilder& opBuilder,
                     const frontend::ExpressionId expression, Value width,
                     ValueRange gateParameters) {
    auto index = emitExpression(opBuilder, expression, gateParameters);
    if (!index) {
      return {};
    }
    const auto type = program.expressions.at(expression).type;
    auto loc = builder.getLoc();
    index = emitScalarCast(opBuilder, loc, index, type, type);
    if (type == frontend::ScalarType::Int) {
      auto zero = arith::ConstantIntOp::create(opBuilder, loc, 0, 64);
      auto negative = arith::CmpIOp::create(
          opBuilder, loc, arith::CmpIPredicate::slt, index, zero);
      auto wrapped = arith::AddIOp::create(opBuilder, loc, index, width);
      index = arith::SelectOp::create(opBuilder, loc, negative, wrapped, index);
    }
    return index;
  }

  [[nodiscard]] Value emitClassicalIndex(OpBuilder& opBuilder,
                                         frontend::ExpressionId expression,
                                         int64_t width,
                                         ValueRange gateParameters) {
    return emitClassicalIndex(
        opBuilder, expression,
        arith::ConstantIntOp::create(opBuilder, builder.getLoc(), width, 64),
        gateParameters);
  }

  [[nodiscard]] Value arrayExtent(OpBuilder& opBuilder, frontend::ArrayId array,
                                  size_t dimension) {
    auto size = opBuilder.createOrFold<memref::DimOp>(
        builder.getLoc(), arrayValues_.at(array), dimension);
    return opBuilder.createOrFold<arith::IndexCastOp>(
        builder.getLoc(), opBuilder.getI64Type(), size);
  }

  [[nodiscard]] Value emitArrayIndex(OpBuilder& opBuilder,
                                     frontend::ExpressionId expression,
                                     Value extent) {
    const auto& index = program.expressions.at(expression);
    if (const auto* constant = std::get_if<int64_t>(&index.constant);
        index.kind == frontend::ExpressionKind::Constant &&
        constant != nullptr && *constant >= 0) {
      return arith::ConstantIndexOp::create(opBuilder, builder.getLoc(),
                                            *constant);
    }
    auto indexValue = emitClassicalIndex(opBuilder, expression, extent, {});
    if (!indexValue) {
      return {};
    }
    return arith::IndexCastOp::create(opBuilder, builder.getLoc(),
                                      opBuilder.getIndexType(), indexValue);
  }

  [[nodiscard]] FailureOr<SmallVector<Value>>
  emitArrayIndices(OpBuilder& opBuilder, frontend::ArrayId array,
                   ArrayRef<frontend::ExpressionId> expressions) {
    SmallVector<Value> indices;
    for (const auto [dimension, expression] : llvm::enumerate(expressions)) {
      auto index = emitArrayIndex(opBuilder, expression,
                                  arrayExtent(opBuilder, array, dimension));
      if (!index) {
        return failure();
      }
      indices.push_back(index);
    }
    return indices;
  }

  /// Register accesses only occur in the main function, so one constant per
  /// literal index at its entry dominates every access.
  [[nodiscard]] Value registerIndex(const uint64_t index) {
    auto& constant = registerIndices[index];
    if (!constant) {
      const OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(mainEntry);
      constant =
          arith::ConstantIndexOp::create(builder, static_cast<int64_t>(index));
    }
    return constant;
  }

  Value resolveQubit(const frontend::QubitReference& reference,
                     ValueRange gateQubits, Value index = {}) {
    switch (reference.kind) {
    case frontend::QubitReferenceKind::Register: {
      const auto& declaration = program.registers.at(reference.symbol);
      if (declaration.isScalar) {
        return qubitValues.at(reference.symbol);
      }
      assert(index && "register qubit references require an index");
      return builder.loadQubit(qubitValues.at(reference.symbol), index);
    }
    case frontend::QubitReferenceKind::GateArgument:
      return gateQubits[reference.symbol];
    case frontend::QubitReferenceKind::Hardware:
      return builder.staticQubit(reference.index);
    }
    llvm_unreachable("unknown qubit reference kind");
  }

  [[nodiscard]] SmallVector<Value>
  emitQubitIndices(ArrayRef<frontend::QubitReference> references) {
    SmallVector<Value> indices(references.size());
    for (const auto [position, reference] : llvm::enumerate(references)) {
      if (emissionBudget.isExhausted()) {
        return {};
      }
      if (reference.kind != frontend::QubitReferenceKind::Register ||
          program.registers.at(reference.symbol).isScalar) {
        continue;
      }
      if (!reference.provenIndex) {
        indices[position] = registerIndex(reference.index);
        continue;
      }
      indices[position] =
          emitProvenIndexExpression(builder, *reference.provenIndex);
      if (!indices[position]) {
        return {};
      }
    }
    return indices;
  }

  [[nodiscard]] SmallVector<Value>
  resolveQubits(ArrayRef<frontend::QubitReference> references,
                ValueRange gateQubits, ValueRange indices) {
    SmallVector<Value> resolved;
    resolved.reserve(references.size());
    for (const auto [position, reference] : llvm::enumerate(references)) {
      if (emissionBudget.isExhausted()) {
        return {};
      }
      resolved.push_back(
          resolveQubit(reference, gateQubits, indices[position]));
    }
    return resolved;
  }

  [[nodiscard]] Value
  emitQubitOperation(const frontend::QubitReference& reference,
                     ValueRange gateQubits,
                     llvm::function_ref<Value(Value)> emitResolvedOperation) {
    const auto indices = emitQubitIndices({reference});
    if (indices.empty()) {
      return {};
    }
    return emitResolvedOperation(
        resolveQubit(reference, gateQubits, indices.front()));
  }

  static Value emitOpenQASM3Phase(OpBuilder& opBuilder, const Location loc,
                                  ValueRange uParameters) {
    assert(uParameters.size() == 3);
    auto half = arith::ConstantFloatOp::create(
        opBuilder, loc, opBuilder.getF64Type(), APFloat(0.5));
    return opBuilder.createOrFold<arith::MulFOp>(loc, uParameters[0], half);
  }

  static Value emitOpenQASM2UPhase(OpBuilder& opBuilder, const Location loc,
                                   ValueRange uParameters) {
    assert(uParameters.size() >= 2);
    const auto phiIndex = uParameters.size() == 2 ? 0U : 1U;
    const auto lambdaIndex = uParameters.size() == 2 ? 1U : 2U;
    auto sum = opBuilder.createOrFold<arith::AddFOp>(loc, uParameters[phiIndex],
                                                     uParameters[lambdaIndex]);
    auto negativeHalf = arith::ConstantFloatOp::create(
        opBuilder, loc, opBuilder.getF64Type(), APFloat(-0.5));
    return opBuilder.createOrFold<arith::MulFOp>(loc, sum, negativeHalf);
  }

  [[nodiscard]] Value
  emitSubroutineArgument(OpBuilder& opBuilder,
                         const frontend::SubroutineArgument& argument) {
    if (argument.array) {
      return emitArrayView(argument.array->array, argument.array->indices);
    }
    return argument.bitVector
               ? emitBitVectorExpression(opBuilder, argument.value)
               : emitExpression(opBuilder, argument.value, {});
  }

  [[nodiscard]] func::CallOp emitSubroutineCall(OpBuilder& opBuilder,
                                                frontend::SubroutineCallId id) {
    const auto& call = program.calls.at(id);
    auto function = subroutineFunctions_[call.callee];
    SmallVector<Value> operands;
    for (const auto [index, argument] : llvm::enumerate(call.arguments)) {
      auto value = emitSubroutineArgument(opBuilder, argument);
      if (!value) {
        emissionFailed = true;
        return {};
      }
      if (argument.array &&
          value.getType() != function.getArgumentTypes()[index]) {
        value =
            memref::CastOp::create(opBuilder, getLocation(call.location),
                                   function.getArgumentTypes()[index], value);
      }
      operands.push_back(value);
    }
    if (!function ||
        function.getArgumentTypes() != ValueRange(operands).getTypes()) {
      emitError(getLocation(call.location))
          << "OpenQASM QC emission error: subroutine call does not match its "
             "verified declaration";
      emissionFailed = true;
      return {};
    }
    return func::CallOp::create(opBuilder, getLocation(call.location), function,
                                operands);
  }

  void
  emitSubroutineDefinition(size_t index,
                           const frontend::SubroutineDefinition& subroutine) {
    SmallVector<Type> argumentTypes;
    for (const auto& parameter : subroutine.parameters) {
      if (parameter.type.array) {
        auto shape = llvm::to_vector(parameter.type.array->shape);
        for (auto& extent : shape) {
          if (extent < 0) {
            extent = ShapedType::kDynamic;
          }
        }
        argumentTypes.push_back(MemRefType::get(
            shape, scalarType(parameter.type.scalar, parameter.type.width),
            StridedLayoutAttr::get(
                &context, ShapedType::kDynamic,
                SmallVector<int64_t>(shape.size(), ShapedType::kDynamic))));
        continue;
      }
      argumentTypes.push_back(
          parameter.type.bitVector
              ? builder.getIntegerType(parameter.type.width)
              : scalarType(parameter.type.scalar, parameter.type.width));
    }
    const auto checkpoint = scalarUpdates_.size();
    builder.setLoc(getLocation(subroutine.location));
    subroutineFunctions_[index] = builder.createFunction(
        subroutine.name, argumentTypes, [&](ValueRange arguments) {
          for (auto [parameter, value] :
               llvm::zip_equal(subroutine.parameters, arguments)) {
            if (parameter.type.array) {
              arrayValues_.at(parameter.symbol) = value;
            } else if (parameter.type.bitVector) {
              emitDeclaration({.reg = parameter.symbol});
              if (emissionBudget.isExhausted()) {
                return SmallVector<Value>{};
              }
              cbit::WriteOp::create(builder, value,
                                    classicalRegisters.at(parameter.symbol));
            } else {
              setScalarValue(parameter.symbol, value);
            }
          }
          for (const auto statement : subroutine.body) {
            const auto& typed = program.statements.at(statement);
            if (const auto* result =
                    std::get_if<frontend::ReturnStatement>(&typed.data)) {
              if (!result->value) {
                return SmallVector<Value>{};
              }
              builder.setLoc(getLocation(typed.location));
              emissionBudget.setLocation(builder.getLoc());
              auto value = emitSubroutineArgument(builder, *result->value);
              if (!value) {
                emissionFailed = true;
                return SmallVector<Value>{};
              }
              return SmallVector<Value>{value};
            }
            emitStatement(statement, {}, {});
            if (emissionFailed || emissionBudget.isExhausted()) {
              return SmallVector<Value>{};
            }
          }
          return SmallVector<Value>{};
        });
    restoreScalars(checkpoint);
  }

  void emitGateDefinition(const frontend::GateDefinition& gate) {
    SmallVector<Type> argumentTypes(gate.parameterCount, builder.getF64Type());
    argumentTypes.append(gate.qubitCount, qc::QubitType::get(&context));
    const auto emitBody = [&](ValueRange arguments) {
      auto parameters = arguments.take_front(gate.parameterCount);
      auto qubits = arguments.drop_front(gate.parameterCount);
      for (const auto statement : gate.body) {
        emitStatement(statement, parameters, qubits);
        if (emissionFailed || emissionBudget.isExhausted()) {
          return;
        }
      }
    };

    builder.setLoc(getLocation(gate.location));
    func::FuncOp function;
    if (gate.opaque) {
      OpBuilder::InsertionGuard guard(builder);
      auto moduleOp = builder.getInsertionBlock()
                          ->getParentOp()
                          ->getParentOfType<ModuleOp>();
      builder.setInsertionPointToStart(moduleOp.getBody());
      function =
          func::FuncOp::create(builder, builder.getLoc(), gate.name,
                               builder.getFunctionType(argumentTypes, {}));
      function.setPrivate();
    } else if (!statementsAreUnitary(gate.body)) {
      function = builder.createFunction(gate.name, argumentTypes,
                                        [&](ValueRange arguments) {
                                          emitBody(arguments);
                                          return SmallVector<Value>{};
                                        });
    } else {
      function =
          builder.createUnitaryFunction(gate.name, argumentTypes, emitBody);
    }
    customGates.push_back(
        {function, statementsRequireStructuredControlFlow(gate.body)});
  }

  LogicalResult emitResolvedGate(OpBuilder& opBuilder,
                                 const frontend::GateApplication& application,
                                 const Location loc, ValueRange parameters,
                                 ValueRange qubits) {
    if (const auto* id = std::get_if<frontend::GateId>(&application.callee)) {
      auto function = customGates[*id].function;
      SmallVector<Value> operands(parameters);
      llvm::append_range(operands, qubits);
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(opBuilder.getInsertionBlock(),
                                opBuilder.getInsertionPoint());
      std::ignore = builder.call(function, operands);
      return success();
    }

    return emitCatalogGate(
        opBuilder, std::get<const GateCatalogEntry*>(application.callee), loc,
        parameters, qubits, program.openQASM2);
  }

public:
  [[nodiscard]] static LogicalResult
  emitCatalogGate(OpBuilder& opBuilder, const GateCatalogEntry* catalog,
                  Location loc, ValueRange parameters, ValueRange qubits,
                  bool openQASM2) {
    if (qubits.size() != catalog->qubitCount()) {
      return failure();
    }
    // emitStandardGate owns the controls intrinsic to the gate (e.g. CU).
    const auto controls =
        catalog->controlCount -
        qc::getStandardGateDescriptor(catalog->gate).controlCount;

    const auto emitBody = [&](ValueRange bodyQubits) {
      // Native aliases share the compiler's standard-gate definition.
      if (const auto alias = nativeGateAlias(catalog->name)) {
        const auto constant = [&](double value) -> Value {
          return arith::ConstantFloatOp::create(
              opBuilder, loc, opBuilder.getF64Type(), APFloat(value));
        };
        if (alias->globalPhase != 0.) {
          qc::GPhaseOp::create(opBuilder, loc, constant(alias->globalPhase));
        }
        SmallVector<Value> native(parameters);
        return qc::emitStandardGate(
            opBuilder, loc, catalog->gate,
            alias->expandParameters<Value>(native, constant), bodyQubits);
      }
      // `u` and the `qelib1.inc` CU3 decomposition apply the exact QC U.
      if (catalog->gate == qc::StandardGate::BuiltinU ||
          catalog->gate == qc::StandardGate::U2 ||
          (catalog->gate == qc::StandardGate::U && catalog->name != "u" &&
           catalog->name != "cu3")) {
        Value phase;
        if (catalog->gate == qc::StandardGate::BuiltinU && !openQASM2) {
          phase = emitOpenQASM3Phase(opBuilder, loc, parameters);
        } else {
          phase = emitOpenQASM2UPhase(opBuilder, loc, parameters);
        }
        qc::GPhaseOp::create(opBuilder, loc, phase);
        const auto primitive = catalog->gate == qc::StandardGate::U2
                                   ? qc::StandardGate::U2
                                   : qc::StandardGate::U;
        return qc::emitStandardGate(opBuilder, loc, primitive, parameters,
                                    bodyQubits);
      }
      return qc::emitStandardGate(opBuilder, loc, catalog->gate, parameters,
                                  bodyQubits);
    };
    LogicalResult result = failure();
    qc::emitGateWithModifiers(
        opBuilder, loc, qubits.take_front(controls),
        qubits.drop_front(controls),
        /*openControls=*/{}, catalog->inverse,
        [&](ValueRange aliases) { result = emitBody(aliases); });
    return result;
  }

private:
  LogicalResult
  emitModifiers(OpBuilder& opBuilder,
                const frontend::GateApplication& application,
                const Location loc, ValueRange parameters,
                ArrayRef<int64_t> controlCounts,
                ArrayRef<std::variant<double, Value>> modifierOperands,
                const size_t position, ValueRange qubits) {
    if (position == application.modifiers.size()) {
      return emitResolvedGate(opBuilder, application, loc, parameters, qubits);
    }
    const auto kind = application.modifiers[position].kind;
    if (kind == frontend::ModifierKind::Inv) {
      LogicalResult result = success();
      qc::InvOp::create(opBuilder, loc, qubits, [&](ValueRange aliases) {
        result = emitModifiers(opBuilder, application, loc, parameters,
                               controlCounts, modifierOperands, position + 1,
                               aliases);
      });
      return result;
    }
    if (kind == frontend::ModifierKind::Pow) {
      LogicalResult result = success();
      qc::PowOp::create(opBuilder, loc, modifierOperands[position], qubits,
                        [&](ValueRange aliases) {
                          result = emitModifiers(opBuilder, application, loc,
                                                 parameters, controlCounts,
                                                 modifierOperands, position + 1,
                                                 aliases);
                        });
      return result;
    }
    const auto count = static_cast<size_t>(controlCounts[position]);
    LogicalResult result = success();
    qc::CtrlOp::create(opBuilder, loc, qubits.take_front(count),
                       qubits.drop_front(count), [&](ValueRange aliases) {
                         result = emitModifiers(opBuilder, application, loc,
                                                parameters, controlCounts,
                                                modifierOperands, position + 1,
                                                aliases);
                       });
    return result;
  }

  void emitGateApplication(OpBuilder& opBuilder,
                           const frontend::GateApplication& application,
                           const Location loc, ValueRange gateParameters,
                           ValueRange gateQubits) {
    for (const auto& modifier : application.modifiers) {
      if (modifier.kind == frontend::ModifierKind::Pow &&
          !isExactlyRepresentableAsDouble(
              program.expressions.at(*modifier.operand))) {
        emissionFailed = true;
        emitError(loc) << "OpenQASM QC emission error: power modifier exponent "
                          "cannot be represented exactly as an f64";
        return;
      }
    }
    if (const auto* id = std::get_if<frontend::GateId>(&application.callee);
        id != nullptr && !application.modifiers.empty() &&
        customGates[*id].hasStructuredControlFlow) {
      emissionFailed = true;
      emitError(loc)
          << "OpenQASM QC emission error: modifiers on custom gates with "
             "structured control flow are not supported by the QC dialect";
      return;
    }
    SmallVector<Value> parameters;
    parameters.reserve(application.parameters.size());
    for (const auto expression : application.parameters) {
      Value parameter = emitExpression(opBuilder, expression, gateParameters);
      if (!parameter) {
        return;
      }
      assert(parameter.getType().isF64() &&
             "semantic analysis must normalize gate parameters");
      parameters.push_back(parameter);
    }
    const auto qubitIndices = emitQubitIndices(application.qubits);
    if (emissionBudget.isExhausted()) {
      return;
    }
    SmallVector<int64_t> controlCounts(application.modifiers.size(), 0);
    SmallVector<std::variant<double, Value>> modifierOperands(
        application.modifiers.size());
    for (const auto [position, modifier] :
         llvm::enumerate(application.modifiers)) {
      if (modifier.kind == frontend::ModifierKind::Pow) {
        const auto& expression = program.expressions.at(*modifier.operand);
        if (expression.kind == frontend::ExpressionKind::Constant) {
          switch (expression.type) {
          case frontend::ScalarType::Int:
            modifierOperands[position] =
                static_cast<double>(std::get<int64_t>(expression.constant));
            break;
          case frontend::ScalarType::Uint:
            modifierOperands[position] =
                static_cast<double>(std::get<uint64_t>(expression.constant));
            break;
          case frontend::ScalarType::Float:
            modifierOperands[position] = std::get<double>(expression.constant);
            break;
          case frontend::ScalarType::Angle:
          case frontend::ScalarType::Bool:
            llvm_unreachable(
                "boolean and angle power modifiers fail semantic analysis");
          }
          continue;
        }
        auto exponent =
            emitExpression(opBuilder, *modifier.operand, gateParameters);
        if (!exponent) {
          return;
        }
        if (isa<IntegerType>(exponent.getType())) {
          exponent = emitScalarCast(opBuilder, loc, exponent, expression.type,
                                    frontend::ScalarType::Float);
        }
        modifierOperands[position] = exponent;
        continue;
      }
      if (modifier.kind != frontend::ModifierKind::Ctrl &&
          modifier.kind != frontend::ModifierKind::NegCtrl) {
        continue;
      }
      int64_t count = 1;
      if (modifier.operand) {
        count = std::get<int64_t>(
            program.expressions.at(*modifier.operand).constant);
      }
      assert(count > 0 && "semantic analysis must normalize control counts");
      controlCounts[position] = count;
    }

    const auto qubits =
        resolveQubits(application.qubits, gateQubits, qubitIndices);
    if (emissionBudget.isExhausted()) {
      return;
    }
    size_t negativeOffset = 0;
    for (const auto [position, modifier] :
         llvm::enumerate(application.modifiers)) {
      if (modifier.kind == frontend::ModifierKind::Ctrl ||
          modifier.kind == frontend::ModifierKind::NegCtrl) {
        if (modifier.kind == frontend::ModifierKind::NegCtrl) {
          for (auto control : ValueRange(qubits).slice(
                   negativeOffset, controlCounts[position])) {
            if (!emissionBudget.canConstruct(1)) {
              return;
            }
            qc::XOp::create(opBuilder, loc, control);
          }
        }
        negativeOffset += static_cast<size_t>(controlCounts[position]);
      }
    }
    const auto result =
        emitModifiers(opBuilder, application, loc, parameters, controlCounts,
                      modifierOperands, 0, qubits);
    negativeOffset = 0;
    for (const auto [position, modifier] :
         llvm::enumerate(application.modifiers)) {
      if (modifier.kind == frontend::ModifierKind::Ctrl ||
          modifier.kind == frontend::ModifierKind::NegCtrl) {
        if (modifier.kind == frontend::ModifierKind::NegCtrl) {
          for (auto control : ValueRange(qubits).slice(
                   negativeOffset, controlCounts[position])) {
            if (!emissionBudget.canConstruct(1)) {
              return;
            }
            qc::XOp::create(opBuilder, loc, control);
          }
        }
        negativeOffset += static_cast<size_t>(controlCounts[position]);
      }
    }
    if (failed(result)) {
      emissionFailed = true;
      const auto* id = std::get_if<frontend::GateId>(&application.callee);
      const auto name =
          id != nullptr
              ? StringRef(program.gates[*id].name)
              : std::get<const GateCatalogEntry*>(application.callee)->name;
      emitError(loc) << "OpenQASM QC emission error: gate '" << name
                     << "' cannot be translated to the QC dialect";
    }
  }

  [[nodiscard]] static Value emitScalarCast(OpBuilder& opBuilder,
                                            const Location loc, Value value,
                                            const frontend::ScalarType source,
                                            const frontend::ScalarType target,
                                            const unsigned integerWidth = 0) {
    if (isa<IntegerType>(value.getType()) &&
        (target == frontend::ScalarType::Int ||
         target == frontend::ScalarType::Uint)) {
      auto resultType =
          opBuilder.getIntegerType(integerWidth != 0 ? integerWidth : 64);
      auto width = cast<IntegerType>(value.getType()).getWidth();
      if (width == resultType.getWidth()) {
        return value;
      }
      if (width > resultType.getWidth()) {
        return arith::TruncIOp::create(opBuilder, loc, resultType, value);
      }
      return source == frontend::ScalarType::Int
                 ? arith::ExtSIOp::create(opBuilder, loc, resultType, value)
                       .getResult()
                 : arith::ExtUIOp::create(opBuilder, loc, resultType, value)
                       .getResult();
    }
    if (source == target ||
        (source == frontend::ScalarType::Int &&
         target == frontend::ScalarType::Uint) ||
        (source == frontend::ScalarType::Uint &&
         target == frontend::ScalarType::Int) ||
        ((source == frontend::ScalarType::Float ||
          source == frontend::ScalarType::Angle) &&
         (target == frontend::ScalarType::Float ||
          target == frontend::ScalarType::Angle))) {
      return value;
    }
    if (target == frontend::ScalarType::Float ||
        target == frontend::ScalarType::Angle) {
      if (source == frontend::ScalarType::Bool ||
          source == frontend::ScalarType::Uint) {
        return opBuilder.createOrFold<arith::UIToFPOp>(
            loc, opBuilder.getF64Type(), value);
      }
      return opBuilder.createOrFold<arith::SIToFPOp>(
          loc, opBuilder.getF64Type(), value);
    }
    if (source == frontend::ScalarType::Bool) {
      return arith::ExtUIOp::create(opBuilder, loc, opBuilder.getI64Type(),
                                    value);
    }
    if ((source == frontend::ScalarType::Float ||
         source == frontend::ScalarType::Angle) &&
        target == frontend::ScalarType::Uint) {
      return arith::FPToUIOp::create(
          opBuilder, loc,
          opBuilder.getIntegerType(integerWidth != 0 ? integerWidth : 64),
          value);
    }
    if (source == frontend::ScalarType::Float ||
        source == frontend::ScalarType::Angle) {
      return arith::FPToSIOp::create(
          opBuilder, loc,
          opBuilder.getIntegerType(integerWidth != 0 ? integerWidth : 64),
          value);
    }
    llvm_unreachable("unsupported standard scalar conversion");
  }

  [[nodiscard]] Value emitBitIndex(const frontend::BitReference& reference) {
    if (!reference.dynamicIndex) {
      return arith::ConstantIndexOp::create(
          builder, static_cast<int64_t>(reference.index));
    }
    if (reference.provenInBounds) {
      return emitProvenIndexExpression(builder, *reference.dynamicIndex);
    }
    auto index = emitClassicalIndex(
        builder, *reference.dynamicIndex,
        static_cast<int64_t>(program.registers.at(reference.reg).width), {});
    return index ? arith::IndexCastOp::create(builder, builder.getIndexType(),
                                              index)
                       .getResult()
                 : Value{};
  }

  [[nodiscard]] Value readBit(const frontend::BitReference& reference) {
    auto reg = classicalRegisters.at(reference.reg);
    assert(reg && "semantic analysis must declare bit registers before use");
    auto index = emitBitIndex(reference);
    return index ? builder.loadClassicalBit(reg, index) : Value{};
  }

  [[nodiscard]] static arith::CmpIPredicate
  integerPredicate(const frontend::ComparisonKind comparison,
                   const bool isUnsigned) {
    switch (comparison) {
    case frontend::ComparisonKind::Equal:
      return arith::CmpIPredicate::eq;
    case frontend::ComparisonKind::NotEqual:
      return arith::CmpIPredicate::ne;
    case frontend::ComparisonKind::Less:
      return isUnsigned ? arith::CmpIPredicate::ult : arith::CmpIPredicate::slt;
    case frontend::ComparisonKind::LessEqual:
      return isUnsigned ? arith::CmpIPredicate::ule : arith::CmpIPredicate::sle;
    case frontend::ComparisonKind::Greater:
      return isUnsigned ? arith::CmpIPredicate::ugt : arith::CmpIPredicate::sgt;
    case frontend::ComparisonKind::GreaterEqual:
      return isUnsigned ? arith::CmpIPredicate::uge : arith::CmpIPredicate::sge;
    }
    llvm_unreachable("unknown integer comparison");
  }

  [[nodiscard]] Value
  emitComparison(const frontend::ConditionExpression& condition,
                 ValueRange gateParameters) {
    auto lhs = emitExpression(builder, condition.comparisonLhs, gateParameters);
    if (!lhs) {
      return {};
    }
    auto rhs = emitExpression(builder, condition.comparisonRhs, gateParameters);
    if (!rhs) {
      return {};
    }
    const auto lhsType = program.expressions.at(condition.comparisonLhs).type;
    assert(lhsType == program.expressions.at(condition.comparisonRhs).type &&
           "semantic analysis must normalize comparison operands");
    if (lhsType == frontend::ScalarType::Float ||
        lhsType == frontend::ScalarType::Angle) {
      const auto predicate = [&] {
        switch (condition.comparison) {
        case frontend::ComparisonKind::Equal:
          return arith::CmpFPredicate::OEQ;
        case frontend::ComparisonKind::NotEqual:
          return arith::CmpFPredicate::UNE;
        case frontend::ComparisonKind::Less:
          return arith::CmpFPredicate::OLT;
        case frontend::ComparisonKind::LessEqual:
          return arith::CmpFPredicate::OLE;
        case frontend::ComparisonKind::Greater:
          return arith::CmpFPredicate::OGT;
        case frontend::ComparisonKind::GreaterEqual:
          return arith::CmpFPredicate::OGE;
        }
        llvm_unreachable("unknown floating-point comparison");
      }();
      return arith::CmpFOp::create(builder, predicate, lhs, rhs);
    }

    const auto predicate = integerPredicate(
        condition.comparison, lhsType == frontend::ScalarType::Uint);
    return arith::CmpIOp::create(builder, predicate, lhs, rhs);
  }

  [[nodiscard]] Value emitCondition(const frontend::ConditionId id,
                                    ValueRange gateParameters,
                                    ValueRange gateQubits) {
    if (emissionBudget.isExhausted()) {
      return {};
    }
    const auto& condition = program.conditions.at(id);
    switch (condition.kind) {
    case frontend::ConditionKind::Literal:
      return builder.boolConstant(condition.literal);
    case frontend::ConditionKind::Scalar:
      return scalarValues.at(condition.scalar);
    case frontend::ConditionKind::Bit:
      return readBit(condition.bit);
    case frontend::ConditionKind::Measurement:
      return emitQubitOperation(
          condition.measurement, gateQubits,
          [&](Value qubit) { return builder.measure(qubit); });

    case frontend::ConditionKind::BitVectorComparison: {
      auto lhs =
          emitBitVectorExpression(builder, condition.bitVectorComparisonLhs);
      if (!lhs) {
        return {};
      }
      auto rhs =
          emitBitVectorExpression(builder, condition.bitVectorComparisonRhs);
      if (!rhs) {
        return {};
      }
      return arith::CmpIOp::create(
          builder, integerPredicate(condition.comparison, /*isUnsigned=*/true),
          lhs, rhs);
    }
    case frontend::ConditionKind::Not: {
      auto operand = emitCondition(condition.lhs, gateParameters, gateQubits);
      if (!operand) {
        return {};
      }
      return arith::XOrIOp::create(builder, operand,
                                   builder.boolConstant(true));
    }
    case frontend::ConditionKind::And: {
      auto lhs = emitCondition(condition.lhs, gateParameters, gateQubits);
      if (!lhs) {
        return {};
      }
      auto ifOp = scf::IfOp::create(builder, builder.getI1Type(), lhs, true);
      OpBuilder::InsertionGuard guard(builder);
      auto& thenBlock = ifOp.getThenRegion().front();
      if (!thenBlock.empty()) {
        thenBlock.back().erase();
      }
      builder.setInsertionPointToEnd(&thenBlock);
      auto rhs = emitCondition(condition.rhs, gateParameters, gateQubits);
      if (!rhs) {
        return {};
      }
      scf::YieldOp::create(builder, rhs);
      auto& elseBlock = ifOp.getElseRegion().front();
      if (!elseBlock.empty()) {
        elseBlock.back().erase();
      }
      builder.setInsertionPointToEnd(&elseBlock);
      scf::YieldOp::create(builder, builder.boolConstant(false));
      return ifOp.getResult(0);
    }
    case frontend::ConditionKind::Or: {
      auto lhs = emitCondition(condition.lhs, gateParameters, gateQubits);
      if (!lhs) {
        return {};
      }
      auto ifOp = scf::IfOp::create(builder, builder.getI1Type(), lhs, true);
      OpBuilder::InsertionGuard guard(builder);
      auto& thenBlock = ifOp.getThenRegion().front();
      if (!thenBlock.empty()) {
        thenBlock.back().erase();
      }
      builder.setInsertionPointToEnd(&thenBlock);
      scf::YieldOp::create(builder, builder.boolConstant(true));
      auto& elseBlock = ifOp.getElseRegion().front();
      if (!elseBlock.empty()) {
        elseBlock.back().erase();
      }
      builder.setInsertionPointToEnd(&elseBlock);
      auto rhs = emitCondition(condition.rhs, gateParameters, gateQubits);
      if (!rhs) {
        return {};
      }
      scf::YieldOp::create(builder, rhs);
      return ifOp.getResult(0);
    }
    case frontend::ConditionKind::Comparison:
      return emitComparison(condition, gateParameters);
    }
    llvm_unreachable("unknown condition kind");
  }

  void collectMutations(const frontend::StatementId id,
                        llvm::DenseSet<StateSlot>& mutationKeys,
                        SmallVectorImpl<StateSlot>& mutations) const {
    const auto& statement = program.statements.at(id);
    std::visit(
        [&](const auto& data) {
          using T = std::decay_t<decltype(data)>;
          if constexpr (std::is_same_v<T,
                                       frontend::ScalarDeclarationStatement> ||
                        std::is_same_v<T,
                                       frontend::ScalarAssignmentStatement>) {
            if (scalarValues.at(data.scalar) &&
                mutationKeys.insert(data.scalar).second) {
              mutations.push_back(data.scalar);
            }
          } else if constexpr (std::is_same_v<T, frontend::IfStatement>) {
            for (const auto nested : data.thenStatements) {
              collectMutations(nested, mutationKeys, mutations);
            }
            for (const auto nested : data.elseStatements) {
              collectMutations(nested, mutationKeys, mutations);
            }
          } else if constexpr (std::is_same_v<T, frontend::ForStatement> ||
                               std::is_same_v<T, frontend::WhileStatement>) {
            for (const auto nested : data.body) {
              collectMutations(nested, mutationKeys, mutations);
            }
          } else if constexpr (std::is_same_v<T, frontend::SwitchStatement>) {
            for (const auto& switchCase : data.cases) {
              for (const auto nested : switchCase.body) {
                collectMutations(nested, mutationKeys, mutations);
              }
            }
            for (const auto nested : data.defaultStatements) {
              collectMutations(nested, mutationKeys, mutations);
            }
          }
        },
        statement.data);
  }

  [[nodiscard]] SmallVector<StateSlot>
  mutatedState(ArrayRef<frontend::StatementId> statements) const {
    llvm::DenseSet<StateSlot> mutationKeys;
    SmallVector<StateSlot> mutations;
    for (const auto statement : statements) {
      collectMutations(statement, mutationKeys, mutations);
    }
    llvm::sort(mutations);
    return mutations;
  }

  [[nodiscard]] SmallVector<Value>
  stateValues(ArrayRef<StateSlot> slots) const {
    SmallVector<Value> values;
    values.reserve(slots.size());
    for (const auto& slot : slots) {
      values.push_back(scalarValues.at(slot));
    }
    return values;
  }

  void setScalarValue(StateSlot slot, Value value) {
    scalarUpdates_.emplace_back(slot,
                                std::exchange(scalarValues.at(slot), value));
  }

  void restoreScalars(size_t checkpoint) {
    while (scalarUpdates_.size() > checkpoint) {
      auto [slot, value] = scalarUpdates_.pop_back_val();
      scalarValues.at(slot) = value;
    }
  }

  void assignState(ArrayRef<StateSlot> slots, ValueRange values) {
    for (auto [slot, value] : llvm::zip_equal(slots, values)) {
      setScalarValue(slot, value);
    }
  }

  void emitStatement(const frontend::StatementId id, ValueRange gateParameters,
                     ValueRange gateQubits) {
    if (emissionFailed || emissionBudget.isExhausted() || !flowReachable) {
      return;
    }
    const auto& statement = program.statements.at(id);
    const auto loc = getLocation(statement.location);
    builder.setLoc(loc);
    emissionBudget.setLocation(loc);
    std::visit(
        [&](const auto& data) {
          using T = std::decay_t<decltype(data)>;
          if constexpr (std::is_same_v<T, frontend::DeclarationStatement>) {
            emitDeclaration(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ScalarDeclarationStatement>) {
            emitScalarDeclaration(data, gateQubits);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ScalarAssignmentStatement>) {
            emitScalarAssignment(data, gateQubits);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ArrayDeclarationStatement>) {
            emitArrayDeclaration(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ArrayAssignmentStatement>) {
            emitArrayAssignment(data);
          } else if constexpr (std::is_same_v<T,
                                              frontend::ArrayCopyStatement>) {
            emitArrayCopy(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::BitAssignmentStatement>) {
            emitBitAssignment(data, gateQubits);
          } else if constexpr (std::is_same_v<
                                   T, frontend::BitVectorAssignmentStatement>) {
            emitBitVectorAssignment(data);
          } else if constexpr (std::is_same_v<T, frontend::GateApplication>) {
            emitGateApplication(builder, data, loc, gateParameters, gateQubits);
          } else if constexpr (std::is_same_v<T,
                                              frontend::MeasurementStatement>) {
            emitMeasurement(data, gateQubits);
          } else if constexpr (std::is_same_v<T, frontend::ResetStatement>) {
            for (const auto& qubit : data.qubits) {
              const auto indices = emitQubitIndices({qubit});
              if (emissionBudget.isExhausted()) {
                return;
              }
              builder.reset(resolveQubit(qubit, gateQubits, indices.front()));
            }
          } else if constexpr (std::is_same_v<T, frontend::DelayStatement>) {
            const auto indices = emitQubitIndices({data.qubit});
            if (emissionBudget.isExhausted()) {
              return;
            }
            Attribute duration;
            if (const auto* ticks = std::get_if<uint64_t>(&data.duration)) {
              duration = builder.getIntegerAttr(
                  builder.getIntegerType(64, false), APInt(64, *ticks));
            } else {
              duration =
                  builder.getF64FloatAttr(std::get<double>(data.duration));
            }
            qc::DelayOp::create(
                builder, loc,
                resolveQubit(data.qubit, gateQubits, indices.front()), duration,
                *mqt::symbolizeDelayUnit(data.unit));
          } else if constexpr (std::is_same_v<T, frontend::BarrierStatement>) {
            const auto indices = emitQubitIndices(data.qubits);
            if (emissionBudget.isExhausted()) {
              return;
            }
            const auto qubits = resolveQubits(data.qubits, gateQubits, indices);
            if (emissionBudget.isExhausted()) {
              return;
            }
            builder.barrier(qubits);
          } else if constexpr (std::is_same_v<T, frontend::IfStatement>) {
            emitIf(data, gateParameters, gateQubits);
          } else if constexpr (std::is_same_v<T, frontend::ForStatement>) {
            emitFor(data, gateParameters, gateQubits);
          } else if constexpr (std::is_same_v<T, frontend::WhileStatement>) {
            emitWhile(data, gateParameters, gateQubits);
          } else if constexpr (std::is_same_v<T, frontend::BreakStatement> ||
                               std::is_same_v<T, frontend::ContinueStatement>) {
            auto state = breakPrefix;
            llvm::append_range(state, stateValues(breakSlots));
            activeLoop->branch(std::is_same_v<T, frontend::ContinueStatement>,
                               state);
            flowReachable = false;
          } else if constexpr (std::is_same_v<T, frontend::SwitchStatement>) {
            emitSwitch(data, gateParameters, gateQubits);
          } else if constexpr (std::is_same_v<
                                   T, frontend::SubroutineCallStatement>) {
            std::ignore = emitSubroutineCall(builder, data.call);
          }
        },
        statement.data);
  }

  [[nodiscard]] Type scalarType(const frontend::ScalarType type,
                                const unsigned integerWidth = 0) {
    switch (type) {
    case frontend::ScalarType::Bool:
      return builder.getI1Type();
    case frontend::ScalarType::Int:
    case frontend::ScalarType::Uint:
      return builder.getIntegerType(integerWidth != 0 ? integerWidth : 64);
    case frontend::ScalarType::Float:
    case frontend::ScalarType::Angle:
      return builder.getF64Type();
    }
    llvm_unreachable("unknown scalar type");
  }

  void
  emitScalarDeclaration(const frontend::ScalarDeclarationStatement& statement,
                        ValueRange gateQubits) {
    Value value;
    if (statement.initializer) {
      value = emitExpression(builder, *statement.initializer, {});
    } else if (statement.conditionInitializer) {
      value = emitCondition(*statement.conditionInitializer, {}, gateQubits);
    } else {
      // Definite initialization rejects reads until an assignment; a loop may
      // carry this unobservable placeholder before its first assignment.
      const auto& scalar = program.scalars.at(statement.scalar);
      auto type = scalarType(scalar.type, scalar.integerWidth);
      value =
          arith::ConstantOp::create(builder, type, builder.getZeroAttr(type));
    }
    if (value) {
      setScalarValue(statement.scalar, value);
    }
  }

  void
  emitArrayDeclaration(const frontend::ArrayDeclarationStatement& statement) {
    const auto& declaration = program.arrays.at(statement.array);
    auto type =
        MemRefType::get(declaration.shape,
                        scalarType(declaration.type, declaration.elementWidth));
    auto storage = memref::AllocaOp::create(builder, type);
    arrayValues_.at(statement.array) = storage;
    // Preserve upstream memref SROA for arrays of at most 16 elements.
    if (statement.initializer.size() > 16) {
      SmallVector<Attribute> values;
      values.reserve(statement.initializer.size());
      for (auto expression : statement.initializer) {
        auto value = constantAttribute(expression);
        if (!value) {
          break;
        }
        values.push_back(value);
      }
      if (values.size() == statement.initializer.size()) {
        auto data = DenseElementsAttr::get(
            RankedTensorType::get(type.getShape(), type.getElementType()),
            values);
        auto constant = arith::ConstantOp::create(builder, data);
        bufferization::MaterializeInDestinationOp::create(
            builder, TypeRange{}, constant, storage, /*restrict=*/false,
            /*writable=*/true);
        return;
      }
    }
    for (const auto [index, expression] :
         llvm::enumerate(statement.initializer)) {
      auto value = emitExpression(builder, expression, {});
      if (!value || emissionBudget.isExhausted()) {
        return;
      }
      auto offset = static_cast<int64_t>(index);
      SmallVector<Value> indices(declaration.shape.size());
      for (size_t dimension = declaration.shape.size(); dimension-- > 0;) {
        indices[dimension] = arith::ConstantIndexOp::create(
            builder, offset % declaration.shape[dimension]);
        offset /= declaration.shape[dimension];
      }
      memref::StoreOp::create(builder, value, storage, indices);
    }
  }

  /// Return offset, size, and stride under the runtime range preconditions.
  [[nodiscard]] std::array<Value, 3>
  emitArrayRange(OpBuilder& opBuilder, const frontend::ArrayRange& range,
                 Value extent, ValueRange gateParameters) {
    auto step = emitExpression(opBuilder, range.step, gateParameters);
    if (!step) {
      return {};
    }
    auto loc = builder.getLoc();
    const auto type = program.expressions.at(range.step).type;
    step = emitScalarCast(opBuilder, loc, step, type, type);
    auto zero = arith::ConstantIntOp::create(opBuilder, loc, 0, 64);
    auto one = arith::ConstantIntOp::create(opBuilder, loc, 1, 64);
    if (!range.start && !range.stop && getConstantIntValue(step) == 1) {
      return {
          arith::ConstantIndexOp::create(opBuilder, loc, 0),
          opBuilder.createOrFold<arith::IndexCastOp>(
              loc, opBuilder.getIndexType(), extent),
          arith::ConstantIndexOp::create(opBuilder, loc, 1),
      };
    }
    auto last = arith::SubIOp::create(opBuilder, loc, extent, one);
    auto positive = arith::CmpIOp::create(
        opBuilder, loc, arith::CmpIPredicate::sgt, step, zero);
    const auto bound = [&](std::optional<frontend::ExpressionId> expression,
                           Value fallback) -> Value {
      return expression ? emitClassicalIndex(opBuilder, *expression, extent,
                                             gateParameters)
                        : fallback;
    };
    auto start =
        bound(range.start,
              arith::SelectOp::create(opBuilder, loc, positive, zero, last));
    auto stop =
        bound(range.stop,
              arith::SelectOp::create(opBuilder, loc, positive, last, zero));
    if (!start || !stop || emissionBudget.isExhausted()) {
      return {};
    }
    // In-bounds endpoints bound the difference, even for an INT64_MIN step.
    auto distance = arith::SubIOp::create(opBuilder, loc, stop, start);
    auto quotient = arith::DivSIOp::create(opBuilder, loc, distance, step);
    Value size = arith::AddIOp::create(opBuilder, loc, quotient, one);
    if (!range.start && !range.stop) {
      auto empty = arith::CmpIOp::create(
          opBuilder, loc, arith::CmpIPredicate::eq, extent, zero);
      size = arith::SelectOp::create(opBuilder, loc, empty, zero, size);
      start = arith::SelectOp::create(opBuilder, loc, empty, zero, start);
    }
    auto single = arith::CmpIOp::create(opBuilder, loc,
                                        arith::CmpIPredicate::eq, size, one);
    step = arith::SelectOp::create(opBuilder, loc, single, one, step);
    return {
        arith::IndexCastOp::create(opBuilder, loc, opBuilder.getIndexType(),
                                   start),
        arith::IndexCastOp::create(opBuilder, loc, opBuilder.getIndexType(),
                                   size),
        arith::IndexCastOp::create(opBuilder, loc, opBuilder.getIndexType(),
                                   step),
    };
  }

  [[nodiscard]] Value
  emitArrayView(frontend::ArrayId array,
                ArrayRef<frontend::ArraySelection> selection) {
    auto storage = arrayValues_.at(array);
    const auto& shape = program.arrays.at(array).shape;
    if (llvm::all_of(llvm::zip(selection, shape), [&](const auto& pair) {
          const auto& index = std::get<0>(pair);
          if (index.runtime) {
            const auto& range = *index.runtime;
            const auto& step = program.expressions.at(range.step);
            const auto* value = std::get_if<int64_t>(&step.constant);
            return !range.start && !range.stop &&
                   step.kind == frontend::ExpressionKind::Constant && value &&
                   *value == 1;
          }
          return index.size == std::get<1>(pair) && index.stride == 1;
        })) {
      return storage;
    }
    SmallVector<OpFoldResult> offsets;
    SmallVector<OpFoldResult> sizes;
    SmallVector<OpFoldResult> strides;
    SmallVector<int64_t> resultShape;
    for (const auto [dimension, index] : llvm::enumerate(selection)) {
      if (index.runtime) {
        auto range = emitArrayRange(builder, *index.runtime,
                                    arrayExtent(builder, array, dimension), {});
        if (!range[0]) {
          return {};
        }
        offsets.push_back(getAsOpFoldResult(range[0]));
        sizes.push_back(getAsOpFoldResult(range[1]));
        strides.push_back(getAsOpFoldResult(range[2]));
        resultShape.push_back(ShapedType::kDynamic);
        continue;
      }
      auto offset = emitArrayIndex(builder, index.offset,
                                   arrayExtent(builder, array, dimension));
      if (!offset || emissionBudget.isExhausted()) {
        return {};
      }
      offsets.push_back(getAsOpFoldResult(offset));
      sizes.push_back(
          builder.getIndexAttr((index.isScalar() ? 1 : index.size)));
      strides.push_back(builder.getIndexAttr(index.stride));
      if (!index.isScalar()) {
        resultShape.push_back(index.size);
      }
    }
    if (llvm::is_contained(resultShape, int64_t{0})) {
      if (llvm::is_contained(resultShape, ShapedType::kDynamic)) {
        emitError(builder.getLoc())
            << "empty array views require statically known extents";
        emissionFailed = true;
        return {};
      }
      // Empty views have no addressable elements. Use a shape-only cast until
      // subviews accept zero extents.
      auto type = MemRefType::get(
          resultShape, cast<MemRefType>(storage.getType()).getElementType());
      auto [emptyStrides, emptyOffset] = type.getStridesAndOffset();
      return memref::ReinterpretCastOp::create(
                 builder, type, storage, emptyOffset, resultShape, emptyStrides)
          .getResult();
    }
    auto type = memref::SubViewOp::inferRankReducedResultType(
        resultShape, cast<MemRefType>(storage.getType()), offsets, sizes,
        strides);
    return memref::SubViewOp::create(builder, type, storage, offsets, sizes,
                                     strides)
        .getResult();
  }

  /// Reuse one scratch allocation per aliased array across loop iterations.
  Value emitArraySnapshot(frontend::ArrayId array, Value view) {
    auto& scratch = arraySnapshots_[array];
    if (!scratch) {
      OpBuilder::InsertionGuard guard(builder);
      auto storage = arrayValues_.at(array);
      if (auto argument = dyn_cast<BlockArgument>(storage)) {
        builder.setInsertionPointToStart(argument.getOwner());
      } else {
        builder.setInsertionPointAfter(storage.getDefiningOp());
      }
      auto sourceType = cast<MemRefType>(storage.getType());
      auto type =
          MemRefType::get(sourceType.getShape(), sourceType.getElementType());
      SmallVector<Value> dimensions;
      for (auto dimension : llvm::seq<int64_t>(0, type.getRank())) {
        if (type.isDynamicDim(dimension)) {
          dimensions.push_back(
              memref::DimOp::create(builder, storage, dimension));
        }
      }
      scratch = memref::AllocaOp::create(builder, type, dimensions);
    }
    if (auto subview = view.getDefiningOp<memref::SubViewOp>()) {
      // Scratch needs the selection's shape, not its physical layout.
      SmallVector<OpFoldResult> offsets(subview.getSourceType().getRank(),
                                        builder.getIndexAttr(0));
      SmallVector<OpFoldResult> strides(offsets.size(),
                                        builder.getIndexAttr(1));
      auto sizes = subview.getMixedSizes();
      auto type = memref::SubViewOp::inferRankReducedResultType(
          subview.getType().getShape(), cast<MemRefType>(scratch.getType()),
          offsets, sizes, strides);
      return memref::SubViewOp::create(builder, type, scratch, offsets, sizes,
                                       strides)
          .getResult();
    }
    return scratch;
  }

  [[nodiscard]] bool
  isEmptyArraySource(const frontend::ArrayCopySource& source) const {
    return llvm::is_contained(program.arrays.at(source.array).shape, 0);
  }

  void emitArrayConcatenation(const frontend::ArrayCopyStatement& statement) {
    SmallVector<Value> sources;
    for (const auto& source : statement.sources) {
      if (isEmptyArraySource(source)) {
        continue;
      }
      auto view = emitArrayView(source.array, source.indices);
      if (!view || emissionBudget.isExhausted()) {
        return;
      }
      sources.push_back(view);
    }
    if (sources.empty()) {
      return;
    }
    auto target = emitArrayView(statement.target, statement.targetIndices);
    if (!target || emissionBudget.isExhausted()) {
      return;
    }
    auto targetType = cast<MemRefType>(target.getType());
    auto zero = arith::ConstantIndexOp::create(builder, 0);
    const bool overlaps =
        llvm::any_of(statement.sources, [&](const auto& source) {
          return source.array == statement.target;
        });
    Value result = target;
    if (overlaps) {
      result = emitArraySnapshot(statement.target, target);
    }
    Value offset = zero;
    for (const auto [index, source] : llvm::enumerate(sources)) {
      if (emissionBudget.isExhausted()) {
        return;
      }
      SmallVector<OpFoldResult> offsets(targetType.getRank(),
                                        builder.getIndexAttr(0));
      offsets.front() = getAsOpFoldResult(offset);
      auto sizes = memref::getMixedSizes(builder, builder.getLoc(), source);
      if (index + 1 == sources.size()) {
        // Use the remaining destination extent. The last memref.copy carries
        // the matching-shape precondition for runtime-sized sources.
        sizes.front() = getAsOpFoldResult(builder.createOrFold<arith::SubIOp>(
            builder.createOrFold<memref::DimOp>(result, 0), offset));
      }
      SmallVector<OpFoldResult> strides(targetType.getRank(),
                                        builder.getIndexAttr(1));
      auto type = memref::SubViewOp::inferResultType(
          cast<MemRefType>(result.getType()), offsets, sizes, strides);
      auto view = memref::SubViewOp::create(builder, type, result, offsets,
                                            sizes, strides);
      memref::CopyOp::create(builder, source, view);
      offset = builder.createOrFold<arith::AddIOp>(
          offset, builder.createOrFold<memref::DimOp>(source, 0));
    }
    if (overlaps) {
      memref::CopyOp::create(builder, result, target);
    }
  }

  void emitArrayCopy(const frontend::ArrayCopyStatement& statement) {
    if (statement.sources.size() > 1) {
      emitArrayConcatenation(statement);
      return;
    }
    const auto& input = statement.sources.front();
    if (isEmptyArraySource(input)) {
      return;
    }
    auto source = emitArrayView(input.array, input.indices);
    auto target = emitArrayView(statement.target, statement.targetIndices);
    if (source && target && source != target && !emissionBudget.isExhausted()) {
      const auto isPrefix = [&](frontend::ArrayId array,
                                ArrayRef<frontend::ArraySelection> selection) {
        bool retained = false;
        for (const auto [index, extent] :
             llvm::zip(selection, program.arrays.at(array).shape)) {
          if (!index.isScalar()) {
            retained = true;
            if (index.runtime || index.size != extent || index.stride != 1) {
              return false;
            }
          } else if (retained) {
            return false;
          }
        }
        return true;
      };
      if (input.array == statement.target &&
          (!isPrefix(input.array, input.indices) ||
           !isPrefix(statement.target, statement.targetIndices))) {
        // Capture the RHS before an overlapping assignment changes it.
        auto snapshot = emitArraySnapshot(input.array, source);
        if (emissionBudget.isExhausted()) {
          return;
        }
        memref::CopyOp::create(builder, source, snapshot);
        memref::CopyOp::create(builder, snapshot, target);
        return;
      }
      memref::CopyOp::create(builder, source, target);
    }
  }

  void
  emitArrayAssignment(const frontend::ArrayAssignmentStatement& statement) {
    auto indices =
        emitArrayIndices(builder, statement.array, statement.indices);
    if (failed(indices) || emissionBudget.isExhausted()) {
      return;
    }
    llvm::SaveAndRestore lhsScope(assignmentLhs_);
    if (statement.compoundLhs) {
      auto previous = memref::LoadOp::create(
          builder, arrayValues_.at(statement.array), *indices);
      assignmentLhs_ = std::pair(*statement.compoundLhs, previous.getResult());
    }
    auto value = emitExpression(builder, statement.value, {});
    if (!value || emissionBudget.isExhausted()) {
      return;
    }
    memref::StoreOp::create(builder, value, arrayValues_.at(statement.array),
                            *indices);
  }

  void
  emitScalarAssignment(const frontend::ScalarAssignmentStatement& statement,
                       ValueRange gateQubits) {
    auto value = statement.value
                     ? emitExpression(builder, *statement.value, {})
                     : emitCondition(*statement.condition, {}, gateQubits);
    if (value) {
      setScalarValue(statement.scalar, value);
    }
  }

  void emitDeclaration(const frontend::DeclarationStatement& statement) {
    const auto& declaration = program.registers.at(statement.reg);
    if (declaration.kind == frontend::RegisterKind::Qubit) {
      if (declaration.isScalar) {
        if (!emissionBudget.canConstruct(1)) {
          return;
        }
        qubitValues[statement.reg] = builder.allocQubit();
        qubitValues[statement.reg].getDefiningOp()->setLoc(NameLoc::get(
            builder.getStringAttr(declaration.name), builder.getLoc()));
        return;
      }
      if (!emissionBudget.canConstruct(1)) {
        return;
      }
      qubitValues[statement.reg] = builder.allocQubitRegisterStorage(
          static_cast<int64_t>(declaration.width), declaration.name);
      return;
    }

    if (!emissionBudget.canConstruct(1)) {
      return;
    }
    classicalRegisters[statement.reg] = builder.allocClassicalBitRegister(
        static_cast<int64_t>(declaration.width),
        isa_and_nonnull<func::FuncOp>(
            builder.getInsertionBlock()->getParentOp())
            ? StringRef(declaration.name)
            : StringRef{},
        declaration.zeroInitialize ? cbit::Initialization::Zero
                                   : cbit::Initialization::Undefined);
    classicalRegisters[statement.reg].getDefiningOp()->setLoc(NameLoc::get(
        builder.getStringAttr(declaration.name), builder.getLoc()));
  }

  void assignBit(const frontend::BitReference& target, Value value) {
    auto reg = classicalRegisters[target.reg];
    assert(reg && "semantic analysis must declare bit registers before use");
    if (auto index = emitBitIndex(target)) {
      builder.storeClassicalBit(value, reg, index);
    }
  }

  void emitBitAssignment(const frontend::BitAssignmentStatement& assignment,
                         ValueRange gateQubits) {
    auto value = emitCondition(assignment.value, {}, gateQubits);
    if (!value) {
      return;
    }
    assignBit(assignment.target, value);
  }

  void emitBitVectorAssignment(
      const frontend::BitVectorAssignmentStatement& assignment) {
    auto value = emitBitVectorExpression(builder, assignment.value);
    if (!value) {
      return;
    }
    if (assignment.selection.empty()) {
      auto reg = classicalRegisters[assignment.target];
      assert(reg && "semantic analysis must declare bit registers before use");
      cbit::WriteOp::create(builder, builder.getUnknownLoc(), value, reg);
      return;
    }
    // Read the complete RHS before storing any bit, including overlapping
    // slices.
    auto type = cast<IntegerType>(value.getType());
    for (const auto& [ordinal, target] :
         llvm::enumerate(assignment.selection)) {
      if (emissionBudget.isExhausted()) {
        return;
      }
      auto shift = arith::ConstantIntOp::create(builder, type,
                                                static_cast<int64_t>(ordinal));
      auto shifted = arith::ShRUIOp::create(builder, value, shift);
      auto bit = emitScalarCast(builder, value.getLoc(), shifted,
                                frontend::ScalarType::Uint,
                                frontend::ScalarType::Uint, 1);
      assignBit(target, bit);
    }
  }

  void emitMeasurement(const frontend::MeasurementStatement& measurement,
                       ValueRange gateQubits) {
    if (measurement.targets.empty()) {
      for (const auto& qubit : measurement.qubits) {
        const auto indices = emitQubitIndices({qubit});
        if (emissionBudget.isExhausted()) {
          return;
        }
        std::ignore =
            builder.measure(resolveQubit(qubit, gateQubits, indices.front()));
      }
      return;
    }
    for (const auto [target, qubit] :
         llvm::zip_equal(measurement.targets, measurement.qubits)) {
      const auto emitMeasurement = [&](Value resolved) {
        return builder.measure(resolved);
      };
      auto measured = emitQubitOperation(qubit, gateQubits, emitMeasurement);
      if (!measured) {
        return;
      }
      assignBit(target, measured);
    }
  }

  [[nodiscard]] bool
  hasLoopJump(ArrayRef<frontend::StatementId> statements) const {
    return llvm::any_of(statements, [&](auto id) {
      return std::visit(
          [&](const auto& data) -> bool {
            using T = std::decay_t<decltype(data)>;
            if constexpr (std::is_same_v<T, frontend::BreakStatement> ||
                          std::is_same_v<T, frontend::ContinueStatement>) {
              return true;
            } else if constexpr (std::is_same_v<T, frontend::IfStatement>) {
              return hasLoopJump(data.thenStatements) ||
                     hasLoopJump(data.elseStatements);
            } else if constexpr (std::is_same_v<T, frontend::SwitchStatement>) {
              return hasLoopJump(data.defaultStatements) ||
                     llvm::any_of(data.cases, [&](const auto& branch) {
                       return hasLoopJump(branch.body);
                     });
            }
            return false;
          },
          program.statements.at(id).data);
    });
  }

  void emitCFGIf(Value condition, ArrayRef<StateSlot> slots,
                 function_ref<void()> thenBody, function_ref<void()> elseBody) {
    const auto scalarCheckpoint = scalarUpdates_.size();
    auto* entry = builder.getInsertionBlock();
    auto* region = entry->getParent();
    auto* thenBlock = builder.createBlock(region);
    auto* elseBlock = builder.createBlock(region);
    Block* join = nullptr;
    builder.setInsertionPointToEnd(entry);
    cf::CondBranchOp::create(builder, condition, thenBlock, elseBlock);
    const auto emitBranch = [&](Block* block, function_ref<void()> body) {
      restoreScalars(scalarCheckpoint);
      flowReachable = true;
      builder.setInsertionPointToEnd(block);
      body();
      if (flowReachable) {
        auto values = stateValues(slots);
        if (join == nullptr) {
          OpBuilder::InsertionGuard guard(builder);
          join = builder.createBlock(
              region, {}, ValueRange(values).getTypes(),
              SmallVector<Location>(values.size(), builder.getLoc()));
        }
        cf::BranchOp::create(builder, join, values);
      }
    };
    emitBranch(thenBlock, thenBody);
    emitBranch(elseBlock, elseBody);
    restoreScalars(scalarCheckpoint);
    flowReachable = join != nullptr;
    if (join == nullptr) {
      return;
    }
    assignState(slots, join->getArguments());
    builder.setInsertionPointToEnd(join);
  }

  void emitIf(const frontend::IfStatement& conditional,
              ValueRange gateParameters, ValueRange gateQubits) {
    const auto& typedCondition = program.conditions.at(conditional.condition);
    if (typedCondition.kind == frontend::ConditionKind::Literal) {
      const auto& selected = typedCondition.literal
                                 ? conditional.thenStatements
                                 : conditional.elseStatements;
      for (const auto statement : selected) {
        emitStatement(statement, gateParameters, gateQubits);
        if (emissionFailed || emissionBudget.isExhausted()) {
          return;
        }
      }
      return;
    }
    auto condition =
        emitCondition(conditional.condition, gateParameters, gateQubits);
    if (!condition) {
      return;
    }
    SmallVector<frontend::StatementId> nestedStatements(
        conditional.thenStatements.begin(), conditional.thenStatements.end());
    nestedStatements.append(conditional.elseStatements.begin(),
                            conditional.elseStatements.end());
    const auto slots = mutatedState(nestedStatements);
    if (activeLoop != nullptr && hasLoopJump(nestedStatements)) {
      emitCFGIf(
          condition, slots,
          [&] {
            for (auto statement : conditional.thenStatements) {
              emitStatement(statement, gateParameters, gateQubits);
              if (emissionFailed || emissionBudget.isExhausted()) {
                return;
              }
            }
          },
          [&] {
            for (auto statement : conditional.elseStatements) {
              emitStatement(statement, gateParameters, gateQubits);
              if (emissionFailed || emissionBudget.isExhausted()) {
                return;
              }
            }
          });
      return;
    }
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();
    const auto* thenStatements = &conditional.thenStatements;
    const auto* elseStatements = &conditional.elseStatements;
    if (slots.empty() && thenStatements->empty() && !elseStatements->empty()) {
      condition =
          arith::XOrIOp::create(builder, condition, builder.boolConstant(true));
      std::swap(thenStatements, elseStatements);
    }
    const bool withElseRegion = !elseStatements->empty() || !slots.empty();
    auto ifOp = scf::IfOp::create(builder, ValueRange(initialValues).getTypes(),
                                  condition, withElseRegion);
    OpBuilder::InsertionGuard guard(builder);
    const auto emitBranch = [&](Block& block,
                                ArrayRef<frontend::StatementId> statements) {
      restoreScalars(scalarCheckpoint);
      if (!block.empty()) {
        block.back().erase();
      }
      builder.setInsertionPointToEnd(&block);
      for (const auto statement : statements) {
        emitStatement(statement, gateParameters, gateQubits);
        if (emissionFailed || emissionBudget.isExhausted()) {
          return;
        }
      }
      scf::YieldOp::create(builder, stateValues(slots));
    };
    emitBranch(ifOp.getThenRegion().front(), *thenStatements);
    if (withElseRegion) {
      emitBranch(ifOp.getElseRegion().front(), *elseStatements);
    }
    restoreScalars(scalarCheckpoint);
    assignState(slots, ifOp.getResults());
  }

  [[nodiscard]] std::optional<int64_t>
  constantRangeTripCount(const frontend::ForStatement& loop) const {
    const auto& startExpression = program.expressions.at(loop.start);
    const auto& stepExpression = program.expressions.at(loop.step);
    const auto& stopExpression = program.expressions.at(loop.stop);
    if (startExpression.kind != frontend::ExpressionKind::Constant ||
        stepExpression.kind != frontend::ExpressionKind::Constant ||
        stopExpression.kind != frontend::ExpressionKind::Constant) {
      return std::nullopt;
    }
    const bool unsignedEndpoints =
        startExpression.type == frontend::ScalarType::Uint ||
        stopExpression.type == frontend::ScalarType::Uint;
    const auto constantBits = [](const frontend::ScalarExpression& expression) {
      const auto bits =
          expression.type == frontend::ScalarType::Uint
              ? std::get<uint64_t>(expression.constant)
              : static_cast<uint64_t>(std::get<int64_t>(expression.constant));
      return APInt(64, bits);
    };
    const auto start = constantBits(startExpression);
    const auto stop = constantBits(stopExpression);
    const bool unsignedStep = stepExpression.type == frontend::ScalarType::Uint;
    const auto step = constantBits(stepExpression);
    if (step.isZero()) {
      return std::nullopt;
    }
    const bool positive = unsignedStep || !step.isNegative();
    bool nonempty = false;
    if (positive) {
      nonempty = unsignedEndpoints ? start.ule(stop) : start.sle(stop);
    } else {
      nonempty = unsignedEndpoints ? start.uge(stop) : start.sge(stop);
    }
    if (!nonempty) {
      return 0;
    }
    const auto distance = positive ? stop - start : start - stop;
    const auto absoluteStep = positive ? step : -step;
    const auto quotient = distance.udiv(absoluteStep);
    if (quotient.uge(APInt::getSignedMaxValue(64))) {
      return std::nullopt;
    }
    return static_cast<int64_t>(quotient.getZExtValue()) + 1;
  }

  [[nodiscard]] std::array<Value, 3>
  emitRange(const frontend::ForStatement& loop) {
    auto start = emitExpression(builder, loop.start, {});
    auto step = emitExpression(builder, loop.step, {});
    auto stop = emitExpression(builder, loop.stop, {});
    return {start, step, stop};
  }

  [[nodiscard]] Value rangeIsAscending(const frontend::ForStatement& loop,
                                       Value step) {
    if (program.expressions.at(loop.step).type == frontend::ScalarType::Uint) {
      return builder.boolConstant(true);
    }
    return arith::CmpIOp::create(builder, arith::CmpIPredicate::sgt, step,
                                 builder.intConstant(0));
  }

  [[nodiscard]] Value rangeIsNonempty(const frontend::ForStatement& loop,
                                      Value start, Value stop,
                                      Value ascending) {
    const bool isUnsigned =
        program.expressions.at(loop.start).type == frontend::ScalarType::Uint ||
        program.expressions.at(loop.stop).type == frontend::ScalarType::Uint;
    auto forward = arith::CmpIOp::create(builder,
                                         isUnsigned ? arith::CmpIPredicate::ule
                                                    : arith::CmpIPredicate::sle,
                                         start, stop);
    auto backward = arith::CmpIOp::create(
        builder,
        isUnsigned ? arith::CmpIPredicate::uge : arith::CmpIPredicate::sge,
        start, stop);
    return arith::SelectOp::create(builder, ascending, forward, backward);
  }

  /// The unsigned distance fits in 64 bits even across zero.
  ///
  /// A wrapping final increment is unused when the remaining distance is
  /// smaller than the step.
  [[nodiscard]] std::array<Value, 2> advanceRange(Value current, Value step,
                                                  Value stop, Value ascending) {
    auto forward = arith::SubIOp::create(builder, stop, current);
    auto backward = arith::SubIOp::create(builder, current, stop);
    auto remaining =
        arith::SelectOp::create(builder, ascending, forward, backward);
    auto negativeStep =
        arith::SubIOp::create(builder, builder.intConstant(0), step);
    auto magnitude =
        arith::SelectOp::create(builder, ascending, step, negativeStep);
    return {
        arith::AddIOp::create(builder, current, step),
        arith::CmpIOp::create(builder, arith::CmpIPredicate::uge, remaining,
                              magnitude),
    };
  }

  void bindArrayElement(const frontend::ForStatement& loop, Value view,
                        Value index) {
    const auto& source = program.arrays.at(loop.iterable->array);
    const auto& target = program.scalars.at(loop.inductionVariable);
    auto value = memref::LoadOp::create(builder, view, ValueRange{index});
    setScalarValue(loop.inductionVariable,
                   emitScalarCast(builder, builder.getLoc(), value, source.type,
                                  target.type, target.integerWidth));
  }

  void emitFor(const frontend::ForStatement& loop, ValueRange gateParameters,
               ValueRange gateQubits) {
    if (loop.iterable && isEmptyArraySource(*loop.iterable)) {
      return;
    }
    if (hasLoopJump(loop.body)) {
      emitLoopWithJumps(loop, gateParameters, gateQubits);
      return;
    }
    const auto slots = mutatedState(loop.body);
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();

    if (loop.iterable || loop.provenPositiveRange) {
      Value view;
      if (loop.iterable) {
        view = emitArrayView(loop.iterable->array, loop.iterable->indices);
        if (!view) {
          return;
        }
      }
      auto start = view ? arith::ConstantIndexOp::create(builder, 0).getResult()
                        : emitProvenIndexExpression(builder, loop.start);
      if (!start) {
        return;
      }
      auto step = view ? arith::ConstantIndexOp::create(builder, 1).getResult()
                       : emitProvenIndexExpression(builder, loop.step);
      if (!step) {
        return;
      }
      Value exclusiveStop;
      if (view) {
        exclusiveStop = builder.createOrFold<memref::DimOp>(view, 0);
      } else {
        auto stop = emitProvenIndexExpression(builder, loop.stop);
        if (!stop) {
          return;
        }
        exclusiveStop = builder.createOrFold<arith::AddIOp>(
            stop, arith::ConstantIndexOp::create(builder, 1));
      }
      auto forOp = scf::ForOp::create(builder, start, exclusiveStop, step,
                                      initialValues);
      {
        OpBuilder::InsertionGuard guard(builder);
        auto* body = forOp.getBody();
        if (!body->empty()) {
          body->back().erase();
        }
        builder.setInsertionPointToEnd(body);
        restoreScalars(scalarCheckpoint);
        assignState(slots, forOp.getRegionIterArgs());
        if (view) {
          bindArrayElement(loop, view, forOp.getInductionVar());
        } else {
          provenInductionValues[loop.inductionVariable] =
              forOp.getInductionVar();
          setScalarValue(loop.inductionVariable,
                         arith::IndexCastOp::create(builder,
                                                    builder.getI64Type(),
                                                    forOp.getInductionVar()));
        }
        for (const auto statement : loop.body) {
          emitStatement(statement, gateParameters, gateQubits);
          if (emissionFailed || emissionBudget.isExhausted()) {
            return;
          }
        }
        scf::YieldOp::create(builder, stateValues(slots));
      }
      restoreScalars(scalarCheckpoint);
      provenInductionValues.erase(loop.inductionVariable);
      assignState(slots, forOp.getResults());
      return;
    }

    auto [startValue, stepValue, stopValue] = emitRange(loop);
    if (!startValue || !stepValue || !stopValue) {
      return;
    }
    if (const auto tripCount = constantRangeTripCount(loop)) {
      auto lowerBound = arith::ConstantIndexOp::create(builder, 0);
      auto upperBound = arith::ConstantIndexOp::create(builder, *tripCount);
      auto indexStep = arith::ConstantIndexOp::create(builder, 1);
      auto forOp = scf::ForOp::create(builder, lowerBound, upperBound,
                                      indexStep, initialValues);
      {
        OpBuilder::InsertionGuard guard(builder);
        auto* body = forOp.getBody();
        if (!body->empty()) {
          body->back().erase();
        }
        builder.setInsertionPointToEnd(body);
        restoreScalars(scalarCheckpoint);
        assignState(slots, forOp.getRegionIterArgs());
        auto counter = arith::IndexCastOp::create(builder, builder.getI64Type(),
                                                  forOp.getInductionVar());
        auto offset = arith::MulIOp::create(builder, counter, stepValue);
        setScalarValue(loop.inductionVariable,
                       arith::AddIOp::create(builder, startValue, offset));
        for (const auto statement : loop.body) {
          emitStatement(statement, gateParameters, gateQubits);
          if (emissionFailed || emissionBudget.isExhausted()) {
            return;
          }
        }
        scf::YieldOp::create(builder, stateValues(slots));
      }
      restoreScalars(scalarCheckpoint);
      assignState(slots, forOp.getResults());
      return;
    }

    auto ascending = rangeIsAscending(loop, stepValue);
    SmallVector<Value> operands{
        startValue,
        rangeIsNonempty(loop, startValue, stopValue, ascending),
    };
    llvm::append_range(operands, initialValues);
    auto whileOp = scf::WhileOp::create(
        builder, ValueRange(operands).getTypes(), operands,
        [&](OpBuilder& nested, Location loc, ValueRange arguments) {
          scf::ConditionOp::create(nested, loc, arguments[1], arguments);
        },
        [&](OpBuilder& nested, Location, ValueRange arguments) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(nested.getInsertionBlock(),
                                    nested.getInsertionPoint());
          restoreScalars(scalarCheckpoint);
          assignState(slots, arguments.drop_front(2));
          setScalarValue(loop.inductionVariable, arguments.front());
          for (const auto statement : loop.body) {
            emitStatement(statement, gateParameters, gateQubits);
            if (emissionFailed || emissionBudget.isExhausted()) {
              return;
            }
          }
          const auto next =
              advanceRange(arguments.front(), stepValue, stopValue, ascending);
          SmallVector<Value> yielded(next.begin(), next.end());
          llvm::append_range(yielded, stateValues(slots));
          scf::YieldOp::create(builder, yielded);
        });
    restoreScalars(scalarCheckpoint);
    assignState(slots, whileOp.getResults().drop_front(2));
  }

  template <typename Loop>
  void emitLoopWithJumps(const Loop& loop, ValueRange gateParameters,
                         ValueRange gateQubits) {
    const auto slots = mutatedState(loop.body);
    const auto scalarCheckpoint = scalarUpdates_.size();
    SmallVector<Value> initial;
    Value step, stop, ascending, view;
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      if (loop.iterable) {
        view = emitArrayView(loop.iterable->array, loop.iterable->indices);
        if (!view) {
          return;
        }
        auto start = builder.intConstant(0);
        step = builder.intConstant(1);
        auto size = builder.createOrFold<arith::IndexCastOp>(
            builder.getI64Type(), builder.createOrFold<memref::DimOp>(view, 0));
        stop = arith::SubIOp::create(builder, size, step);
        ascending = builder.boolConstant(true);
        initial.push_back(start);
        initial.push_back(arith::CmpIOp::create(
            builder, arith::CmpIPredicate::sgt, size, start));
      } else {
        auto range = emitRange(loop);
        auto start = range[0];
        step = range[1];
        stop = range[2];
        if (!start || !step || !stop) {
          return;
        }
        ascending = rangeIsAscending(loop, step);
        initial.push_back(start);
        initial.push_back(rangeIsNonempty(loop, start, stop, ascending));
      }
    }
    llvm::append_range(initial, stateValues(slots));
    QCProgramBuilder::LoopBuilder cfg(builder, initial);
    llvm::SaveAndRestore loopScope(activeLoop, &cfg);
    llvm::SaveAndRestore slotsScope(breakSlots, SmallVector<StateSlot>(slots));
    llvm::SaveAndRestore prefixScope(breakPrefix, SmallVector<Value>{});
    auto arguments = cfg.arguments();
    Value condition;
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      auto induction = arguments.front();
      assignState(slots, arguments.drop_front(2));
      if (loop.provenPositiveRange) {
        provenInductionValues[loop.inductionVariable] =
            arith::IndexCastOp::create(builder, builder.getIndexType(),
                                       induction);
      }
      if (!view) {
        setScalarValue(loop.inductionVariable, induction);
      }
      condition = arguments[1];
    } else {
      assignState(slots, arguments);
      condition = emitCondition(loop.condition, gateParameters, gateQubits);
    }
    if (!condition || emissionBudget.isExhausted()) {
      return;
    }
    cfg.enterBody(condition, arguments);
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      const auto next = advanceRange(arguments.front(), step, stop, ascending);
      breakPrefix.assign(next.begin(), next.end());
      if (view) {
        bindArrayElement(loop, view,
                         arith::IndexCastOp::create(builder,
                                                    builder.getIndexType(),
                                                    arguments.front()));
      }
    }
    for (auto statement : loop.body) {
      emitStatement(statement, gateParameters, gateQubits);
      if (emissionFailed || emissionBudget.isExhausted()) {
        return;
      }
    }
    if (flowReachable) {
      auto state = breakPrefix;
      llvm::append_range(state, stateValues(slots));
      cfg.branch(true, state);
    }
    if (emissionFailed || emissionBudget.isExhausted()) {
      return;
    }
    auto results = cfg.finish();
    flowReachable = true;
    restoreScalars(scalarCheckpoint);
    if (failed(results)) {
      emissionFailed = true;
      return;
    }
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      provenInductionValues.erase(loop.inductionVariable);
      assignState(slots, ValueRange(*results).drop_front(2));
    } else {
      assignState(slots, *results);
    }
  }

  void emitWhile(const frontend::WhileStatement& loop,
                 ValueRange gateParameters, ValueRange gateQubits) {
    if (hasLoopJump(loop.body)) {
      emitLoopWithJumps(loop, gateParameters, gateQubits);
      return;
    }
    const auto slots = mutatedState(loop.body);
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();
    auto whileOp = scf::WhileOp::create(
        builder, ValueRange(initialValues).getTypes(), initialValues,
        [&](OpBuilder& nested, Location, ValueRange arguments) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(nested.getInsertionBlock(),
                                    nested.getInsertionPoint());
          restoreScalars(scalarCheckpoint);
          assignState(slots, arguments);
          auto condition =
              emitCondition(loop.condition, gateParameters, gateQubits);
          if (!condition) {
            return;
          }
          scf::ConditionOp::create(builder, condition, stateValues(slots));
        },
        [&](OpBuilder& nested, Location, ValueRange arguments) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(nested.getInsertionBlock(),
                                    nested.getInsertionPoint());
          restoreScalars(scalarCheckpoint);
          assignState(slots, arguments);
          for (const auto statement : loop.body) {
            emitStatement(statement, gateParameters, gateQubits);
            if (emissionFailed || emissionBudget.isExhausted()) {
              return;
            }
          }
          scf::YieldOp::create(builder, stateValues(slots));
        });
    restoreScalars(scalarCheckpoint);
    assignState(slots, whileOp.getResults());
  }

  void emitSwitch(const frontend::SwitchStatement& switchStatement,
                  ValueRange gateParameters, ValueRange gateQubits) {
    SmallVector<frontend::StatementId> nestedStatements;
    for (const auto& switchCase : switchStatement.cases) {
      llvm::append_range(nestedStatements, switchCase.body);
    }
    llvm::append_range(nestedStatements, switchStatement.defaultStatements);
    const auto slots = mutatedState(nestedStatements);

    auto control = emitExpression(builder, switchStatement.control, {});
    if (!control) {
      return;
    }
    const auto type = program.expressions.at(switchStatement.control).type;
    control = emitScalarCast(builder, builder.getLoc(), control, type, type);
    if (activeLoop != nullptr && hasLoopJump(nestedStatements)) {
      // Cache each left-half match at its split to keep dispatch balanced.
      SmallVector<Value> leftMatches(switchStatement.cases.size());
      const auto matchCases = [&](auto&& self, size_t begin,
                                  size_t end) -> Value {
        if (emissionFailed || emissionBudget.isExhausted()) {
          return {};
        }
        if (end - begin > 1) {
          const auto middle = begin + (end - begin) / 2;
          auto left = self(self, begin, middle);
          auto right = self(self, middle, end);
          if (!left || !right) {
            return {};
          }
          leftMatches[middle] = left;
          return arith::OrIOp::create(builder, left, right);
        }
        Value match = builder.boolConstant(false);
        for (const auto label : switchStatement.cases[begin].labels) {
          if (emissionBudget.isExhausted()) {
            return {};
          }
          auto equal = arith::CmpIOp::create(
              builder, arith::CmpIPredicate::eq, control,
              arith::ConstantIntOp::create(builder, control.getType(), label));
          match = arith::OrIOp::create(builder, match, equal);
        }
        return match;
      };
      const auto emitCases = [&](auto&& self, size_t begin,
                                 size_t end) -> void {
        if (emissionFailed || emissionBudget.isExhausted()) {
          return;
        }
        if (end - begin > 1) {
          const auto middle = begin + (end - begin) / 2;
          emitCFGIf(
              leftMatches[middle], slots, [&] { self(self, begin, middle); },
              [&] { self(self, middle, end); });
          return;
        }
        const auto& statements = begin == end
                                     ? switchStatement.defaultStatements
                                     : switchStatement.cases[begin].body;
        for (auto statement : statements) {
          emitStatement(statement, gateParameters, gateQubits);
          if (emissionFailed || emissionBudget.isExhausted()) {
            return;
          }
        }
      };
      const auto count = switchStatement.cases.size();
      if (count == 0) {
        emitCases(emitCases, 0, 0);
      } else if (auto match = matchCases(matchCases, 0, count)) {
        emitCFGIf(
            match, slots, [&] { emitCases(emitCases, 0, count); },
            [&] { emitCases(emitCases, 0, 0); });
      }
      return;
    }
    SmallVector<int64_t> labels;
    for (const auto& switchCase : switchStatement.cases) {
      llvm::append_range(labels, switchCase.labels);
    }
    Value selector =
        arith::IndexCastUIOp::create(builder, builder.getIndexType(), control);
    if (labels.size() != switchStatement.cases.size()) {
      // Dispatch labels to a shared body instead of duplicating its operations.
      auto dispatch = scf::IndexSwitchOp::create(
          builder, builder.getI64Type(), selector, labels, labels.size());
      {
        OpBuilder::InsertionGuard guard(builder);
        size_t region = 0;
        for (auto [index, switchCase] :
             llvm::enumerate(switchStatement.cases)) {
          builder.setInsertionPoint(dispatch);
          auto caseIndex = builder.intConstant(static_cast<int64_t>(index));
          for ([[maybe_unused]] auto label : switchCase.labels) {
            if (emissionBudget.isExhausted()) {
              return;
            }
            builder.setInsertionPointToEnd(
                &dispatch.getCaseRegions()[region++].emplaceBlock());
            scf::YieldOp::create(builder, caseIndex);
          }
        }
        builder.setInsertionPointToEnd(
            &dispatch.getDefaultRegion().emplaceBlock());
        scf::YieldOp::create(builder, builder.intConstant(static_cast<int64_t>(
                                          switchStatement.cases.size())));
      }
      selector = arith::IndexCastUIOp::create(builder, builder.getIndexType(),
                                              dispatch.getResult(0));
      labels.clear();
      for (size_t index = 0; index < switchStatement.cases.size(); ++index) {
        labels.push_back(static_cast<int64_t>(index));
      }
    }
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();
    auto switchOp = scf::IndexSwitchOp::create(
        builder, ValueRange(initialValues).getTypes(), selector, labels,
        labels.size());
    OpBuilder::InsertionGuard guard(builder);
    const auto emitBranch =
        [&](Region& region, const ArrayRef<frontend::StatementId> statements) {
          auto& block = region.emplaceBlock();
          builder.setInsertionPointToEnd(&block);
          restoreScalars(scalarCheckpoint);
          for (const auto statement : statements) {
            emitStatement(statement, gateParameters, gateQubits);
            if (emissionFailed || emissionBudget.isExhausted()) {
              return;
            }
          }
          scf::YieldOp::create(builder, stateValues(slots));
        };
    for (auto [index, switchCase] : llvm::enumerate(switchStatement.cases)) {
      emitBranch(switchOp.getCaseRegions()[index], switchCase.body);
      if (emissionFailed || emissionBudget.isExhausted()) {
        return;
      }
    }
    emitBranch(switchOp.getDefaultRegion(), switchStatement.defaultStatements);
    restoreScalars(scalarCheckpoint);
    assignState(slots, switchOp.getResults());
  }
};

} // namespace

Location getOpenQASMLocation(const frontend::SourceLocation& source,
                             MLIRContext& context) {
  return withIncludeStack(FileLineColLoc::get(&context, source.filename,
                                              source.line, source.column),
                          source, context);
}

OwningOpRef<ModuleOp> emitOpenQASMToQC(const frontend::TypedProgram& program,
                                       MLIRContext& context,
                                       size_t operationLimit) {
  return OpenQASMToQCEmitter(program, context, operationLimit).emit();
}

LogicalResult defineNativeOpenQASM2OpaqueGates(
    ModuleOp moduleOp,
    llvm::function_ref<bool(StringRef, size_t, size_t)> supportsGate) {
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    if (!function.isExternal()) {
      continue;
    }
    const auto name = function.getName();
    // The importer emits opaque parameters as f64 followed by qubits.
    const auto parameterCount = static_cast<size_t>(llvm::count_if(
        function.getArgumentTypes(), [](Type type) { return type.isF64(); }));
    const auto qubitCount = function.getNumArguments() - parameterCount;
    if (!supportsGate(name, parameterCount, qubitCount)) {
      continue;
    }
    const auto* catalog = frontend::lookupGate(name);
    size_t extraControls = 0;
    if (catalog == nullptr) {
      const auto base = name.ltrim('c');
      extraControls = name.size() - base.size();
      catalog = frontend::lookupGate(canonicalOperationName(base));
    }
    if (catalog == nullptr || catalog->variadicControls) {
      continue;
    }
    auto signature = *catalog;
    signature.controlCount += extraControls;
    if (parameterCount != signature.parameterCount ||
        qubitCount != signature.qubitCount()) {
      continue;
    }
    auto* block = function.addEntryBlock();
    auto opBuilder = OpBuilder::atBlockBegin(block);
    ValueRange arguments(block->getArguments());
    auto parameters = arguments.take_front(parameterCount);
    auto qubits = arguments.drop_front(parameterCount);
    const auto loc = function.getLoc();
    if (failed(OpenQASMToQCEmitter::emitCatalogGate(opBuilder, &signature, loc,
                                                    parameters, qubits,
                                                    /*openQASM2=*/true))) {
      return function.emitError("failed to define native OpenQASM gate");
    }
    func::ReturnOp::create(opBuilder, loc);
  }
  return success();
}

} // namespace mlir::qc::detail
