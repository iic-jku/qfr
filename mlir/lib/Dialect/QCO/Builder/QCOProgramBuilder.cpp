/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

using namespace mlir::mqt;

namespace mlir::qco {
QCOProgramBuilder::QCOProgramBuilder(MLIRContext* context)
    : ImplicitLocOpBuilder(
          FileLineColLoc::get(context, "<qco-program-builder>", 1, 1), context),
      moduleOp_(ModuleOp::create(*this)) {
  getContext()
      ->loadDialect<cbit::CBitDialect, mqt::MQTDialect, QCODialect,
                    qtensor::QTensorDialect>();
}

void QCOProgramBuilder::initialize() {
  checkFinalized();
  // Set insertion point to the module body
  setInsertionPointToStart(moduleOp_->getBody());

  // Create main function as entry point
  auto funcType = getFunctionType({}, {});
  auto mainFunc = func::FuncOp::create(*this, "main", funcType);

  mqt::setEntryPoint(mainFunc);

  // Create entry block and set insertion point
  auto& entryBlock = mainFunc.getBody().emplaceBlock();
  setInsertionPointToStart(&entryBlock);
}

static bool isQubitTensor(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && isa<QubitType>(tensor.getElementType());
}

func::FuncOp QCOProgramBuilder::createFunction(
    const StringRef name, const TypeRange argumentTypes,
    const function_ref<SmallVector<Value>(ValueRange)> body) {
  checkFinalized();
  auto moduleOp = *moduleOp_;
  auto mainFunc = mqt::getEntryPoint(moduleOp);
  if (!mainFunc) {
    llvm::reportFatalUsageError(
        "QCOProgramBuilder must be initialized before creating a function");
  }
  if (SymbolTable::lookupSymbolIn(moduleOp, name) != nullptr) {
    llvm::reportFatalUsageError("Function name is already defined");
  }

  const InsertionGuard insertionGuard(*this);
  auto savedQubits = std::move(validQubits);
  auto savedTensors = std::move(validTensors);
  const auto savedTensorCounter = tensorCounter;
  auto stateGuard = llvm::scope_exit([&] {
    validQubits = std::move(savedQubits);
    validTensors = std::move(savedTensors);
    tensorCounter = savedTensorCounter;
  });
  validQubits.clear();
  validTensors.clear();

  setInsertionPoint(mainFunc);
  auto function = func::FuncOp::create(
      *this, name, getFunctionType(argumentTypes, TypeRange{}));
  function.setPrivate();
  auto* block = function.addEntryBlock();
  setInsertionPointToStart(block);
  for (auto argument : block->getArguments()) {
    if (isa<QubitType>(argument.getType())) {
      validQubits.insert(argument);
    } else if (isQubitTensor(argument.getType())) {
      validTensors.insert(Tensor{argument, tensorCounter++});
    }
  }

  SmallVector<Value> results = body(block->getArguments());
  if (block->mightHaveTerminator()) {
    llvm::reportFatalUsageError(
        "Function callback must not create a terminator");
  }
  function.setType(
      getFunctionType(argumentTypes, ValueRange(results).getTypes()));
  auto quantumArguments = getQuantumArgumentIndices(argumentTypes);
  if (results.size() < quantumArguments.size()) {
    llvm::reportFatalUsageError(
        "Function must return every quantum argument as a trailing result");
  }
  const auto firstQuantumResult = results.size() - quantumArguments.size();
  for (auto [offset, argument] : llvm::enumerate(quantumArguments)) {
    auto result = results[firstQuantumResult + offset];
    auto origin = traceQubitArgument(function, result);
    if (result.getType() != argumentTypes[argument] || failed(origin) ||
        *origin != argument) {
      llvm::reportFatalUsageError(
          "Function must return every quantum argument as a trailing result");
    }
  }
  for (Value result : results) {
    if (isa<QubitType>(result.getType())) {
      validateQubitValue(result);
      validQubits.erase(result);
    } else if (isQubitTensor(result.getType())) {
      validateTensorValue(result);
      validTensors.erase(result);
    }
  }
  disposeLinearValues();
  func::ReturnOp::create(*this, results);
  auto ordinaryResults =
      function.getResultTypes().take_front(firstQuantumResult);
  if (llvm::any_of(ordinaryResults, isLinearQubitType) &&
      failed(verifyScopedAllocations(function))) {
    llvm::reportFatalUsageError(
        "Function must release local quantum allocations");
  }
  TensorLifetimeAnalysis lifetimes;
  for (auto argument : quantumArguments) {
    auto value = block->getArgument(argument);
    if (isQubitTensor(value.getType()) && !lifetimes.isComplete(value)) {
      llvm::reportFatalUsageError(
          "Function must restore all extracted slots in borrowed registers");
    }
  }
  return function;
}

func::FuncOp QCOProgramBuilder::createUnitaryFunction(
    const StringRef name, const TypeRange argumentTypes,
    const function_ref<SmallVector<Value>(ValueRange)> body) {
  auto function = createFunction(name, argumentTypes, body);
  mqt::setUnitaryFunction(function);
  return function;
}

SmallVector<Value> QCOProgramBuilder::call(func::FuncOp callee,
                                           ValueRange operands) {
  checkFinalized();
  if (callee->getParentOp() != moduleOp_->getOperation() ||
      callee.getArgumentTypes() != operands.getTypes()) {
    llvm::reportFatalUsageError(
        "Call operands must match a function in the current module");
  }
  auto quantumArguments = getQuantumArgumentIndices(operands.getTypes());
  auto updatedOperands = prepareInitArgs(operands);

  SmallVector<Value> results;
  if (mqt::isUnitaryFunction(callee)) {
    auto call = CallOp::create(
        *this, FlatSymbolRefAttr::get(getContext(), callee.getName()),
        updatedOperands);
    llvm::append_range(results, call.getResults());
  } else {
    auto call = func::CallOp::create(*this, callee, updatedOperands);
    llvm::append_range(results, call.getResults());
  }

  if (results.size() < quantumArguments.size()) {
    llvm::reportFatalUsageError(
        "Callee does not return its quantum arguments positionally");
  }
  const auto firstQuantumResult = results.size() - quantumArguments.size();
  for (auto [index, result] : llvm::enumerate(results)) {
    if (index >= firstQuantumResult) {
      updateQubitValueTracking(
          updatedOperands[quantumArguments[index - firstQuantumResult]],
          result);
    } else if (isa<QubitType>(result.getType())) {
      validQubits.insert(result);
    } else if (isQubitTensor(result.getType())) {
      llvm::reportFatalUsageError(
          "Calls cannot transfer ownership of quantum registers");
    }
  }
  return results;
}

Value QCOProgramBuilder::intConstant(const int64_t value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getI64IntegerAttr(value)).getResult();
}

Value QCOProgramBuilder::floatConstant(const double value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getF64FloatAttr(value)).getResult();
}

Value QCOProgramBuilder::boolConstant(const bool value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getBoolAttr(value)).getResult();
}

Value& QCOProgramBuilder::QubitRegister::operator[](const size_t index) {
  if (index >= qubits.size()) {
    llvm::reportFatalUsageError("Qubit index out of bounds");
  }
  return qubits[index];
}

QCOProgramBuilder::Qubit QCOProgramBuilder::allocQubit() {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Dynamic);

  auto allocOp = AllocOp::create(*this);
  auto qubit = allocOp.getResult();

  // Track the allocated qubit as valid
  validQubits.insert(qubit);

  return qubit;
}

QCOProgramBuilder::Qubit QCOProgramBuilder::staticQubit(const uint64_t index) {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Static);

  auto staticOp = StaticOp::create(*this, index);
  auto qubit = staticOp.getQubit();

  // Track the static qubit as valid
  validQubits.insert(qubit);

  return qubit;
}

QCOProgramBuilder::QubitRegister
QCOProgramBuilder::allocQubitRegister(const int64_t size,
                                      const StringRef name) {
  checkFinalized();

  if (size <= 0) {
    llvm::reportFatalUsageError("Size must be positive");
  }
  auto qtensor = qtensorAlloc(size);
  if (!name.empty()) {
    getContext()
        ->getLoadedDialect<mqt::MQTDialect>()
        ->getRegisterNameAttrHelper()
        .setAttr(qtensor.getDefiningOp(), getStringAttr(name));
  }

  SmallVector<Value> qubits;
  qubits.reserve(size);
  for (int64_t i = 0; i < size; ++i) {
    auto [qtensorOut, qubit] = qtensorExtract(qtensor, i);
    qtensor = qtensorOut;
    qubits.emplace_back(qubit);
  }

  return {.value = qtensor, .qubits = std::move(qubits)};
}

Value QCOProgramBuilder::allocClassicalBitRegister(
    const int64_t size, const StringRef name,
    const cbit::Initialization initialization) {
  checkFinalized();

  if (size <= 0) {
    llvm::reportFatalUsageError("Size must be positive");
  }

  const auto type = cbit::RegisterType::get(getContext(), size);
  auto alloc = cbit::AllocOp::create(*this, type, initialization);
  if (!name.empty()) {
    getContext()
        ->getLoadedDialect<mqt::MQTDialect>()
        ->getRegisterNameAttrHelper()
        .setAttr(alloc, getStringAttr(name));
  }
  return alloc.getResult();
}

Value QCOProgramBuilder::loadClassicalBit(
    Value reg, const std::variant<int64_t, Value>& index) {
  checkFinalized();
  cbit::validateStaticRegisterIndex(reg, index);
  auto indexValue = variantToValue(*this, getLoc(), index);
  return cbit::LoadOp::create(*this, getI1Type(), reg, indexValue).getResult();
}

void QCOProgramBuilder::storeClassicalBit(
    Value value, Value reg, const std::variant<int64_t, Value>& index) {
  checkFinalized();
  cbit::validateStaticRegisterIndex(reg, index);
  auto indexValue = variantToValue(*this, getLoc(), index);
  cbit::StoreOp::create(*this, value, reg, indexValue);
}

//===----------------------------------------------------------------------===//
// Linear Ownership Tracking Helpers
//===----------------------------------------------------------------------===//

void QCOProgramBuilder::validateQubitValue(Value qubit, bool checkScope) const {
  if (!validQubits.contains(qubit)) {
    llvm::errs() << "Attempting to use an invalid qubit SSA value. "
                 << "The value may have been consumed by a previous operation "
                 << "or was never created through this builder.\n";
    llvm::reportFatalUsageError(
        "Invalid qubit value used (either consumed or not tracked)");
  }
  if (checkScope &&
      qubit.getParentRegion() != getInsertionBlock()->getParent()) {
    llvm::reportFatalUsageError(
        "Quantum values must be passed explicitly through region arguments");
  }
}

void QCOProgramBuilder::updateQubitTracking(Value inputQubit, Value outputQubit,
                                            bool checkScope) {
  // Validate the input qubit
  validateQubitValue(inputQubit, checkScope);

  auto it = validQubits.find(inputQubit);
  auto trackedQubit = *it;

  // Remove the input (consumed) value from tracking
  validQubits.erase(it);

  // Add the output (new) value to tracking
  validQubits.insert(
      Qubit{outputQubit, trackedQubit.regId, trackedQubit.regIndex});
}

void QCOProgramBuilder::validateTensorValue(Value tensor,
                                            bool checkScope) const {
  if (!validTensors.contains(tensor)) {
    llvm::errs() << "Attempting to use an invalid tensor SSA value. "
                 << "The value may have been consumed by a previous operation "
                 << "or was never created through this builder.\n";
    llvm::reportFatalUsageError(
        "Invalid tensor value used (either consumed or not tracked)");
  }
  if (checkScope &&
      tensor.getParentRegion() != getInsertionBlock()->getParent()) {
    llvm::reportFatalUsageError(
        "Quantum values must be passed explicitly through region arguments");
  }

  auto tensorType = dyn_cast<RankedTensorType>(tensor.getType());
  if (!tensorType || tensorType.getRank() != 1) {
    llvm::reportFatalUsageError("Tensor must be of 1-D RankedTensorType!");
  }
  if (!isa<QubitType>(tensorType.getElementType())) {
    llvm::reportFatalUsageError("Elements must be of QubitType!");
  }
}

void QCOProgramBuilder::updateTensorTracking(Value inputTensor,
                                             Value outputTensor,
                                             bool checkScope) {
  // Validate the input tensor
  validateTensorValue(inputTensor, checkScope);

  auto it = validTensors.find(inputTensor);
  auto trackedTensor = *it;

  // Remove the input (consumed) value from tracking
  validTensors.erase(it);

  // Add the output (new) value to tracking
  validTensors.insert(Tensor{outputTensor, trackedTensor.regId});
}

/// Live values dominate the insertion point, so their blocks are nested.
///
/// Order definitions within a block, including argument and result positions.
static bool isDefinedBefore(Value lhs, Value rhs) {
  if (lhs.getParentBlock() != rhs.getParentBlock()) {
    return lhs.getParentRegion()->isProperAncestor(rhs.getParentRegion());
  }
  if (auto argument = dyn_cast<BlockArgument>(lhs)) {
    auto otherArgument = dyn_cast<BlockArgument>(rhs);
    return !otherArgument ||
           argument.getArgNumber() < otherArgument.getArgNumber();
  }
  if (isa<BlockArgument>(rhs)) {
    return false;
  }
  auto result = cast<OpResult>(lhs);
  auto otherResult = cast<OpResult>(rhs);
  return result.getOwner() == otherResult.getOwner()
             ? result.getResultNumber() < otherResult.getResultNumber()
             : result.getOwner()->isBeforeInBlock(otherResult.getOwner());
}

Value QCOProgramBuilder::insertExtractedQubits(Value tensor,
                                               MutableArrayRef<Qubit> qubits) {
  validateTensorValue(tensor);
  auto inputTensor = tensor;
  llvm::sort(qubits, [](const Qubit& lhs, const Qubit& rhs) {
    return isDefinedBefore(lhs, rhs);
  });
  for (const auto& qubit : qubits) {
    validateQubitValue(qubit);
    tensor = qtensor::InsertOp::create(*this, qubit, tensor, qubit.regIndex)
                 .getResult();
    validQubits.erase(qubit);
  }
  if (tensor != inputTensor) {
    updateTensorTracking(inputTensor, tensor);
  }
  return tensor;
}

SmallVector<Value> QCOProgramBuilder::prepareInitArgs(ValueRange initArgs) {
  DenseMap<int64_t, SmallVector<Qubit>> qubitsByRegister;
  for (auto initArg : initArgs) {
    if (isa<QubitType>(initArg.getType())) {
      validateQubitValue(initArg);
    } else if (isQubitTensor(initArg.getType())) {
      validateTensorValue(initArg);
      if (!qubitsByRegister.try_emplace(validTensors.find(initArg)->regId)
               .second) {
        llvm::reportFatalUsageError(
            "Quantum operands must denote distinct registers");
      }
    }
  }
  if (!qubitsByRegister.empty()) {
    DenseSet<Value> initQubits;
    for (auto initArg : initArgs) {
      if (isa<QubitType>(initArg.getType())) {
        initQubits.insert(initArg);
      }
    }
    for (const auto& qubit : validQubits) {
      auto it = qubitsByRegister.find(qubit.regId);
      if (it != qubitsByRegister.end()) {
        if (initQubits.contains(qubit)) {
          llvm::reportFatalUsageError(
              "Quantum operands must borrow complete, distinct registers");
        }
        it->second.push_back(qubit);
      }
    }
  }

  SmallVector<Value> updatedArgs;
  updatedArgs.reserve(initArgs.size());
  for (auto initArg : initArgs) {
    if (!isQubitTensor(initArg.getType())) {
      updatedArgs.push_back(initArg);
      continue;
    }
    validateTensorValue(initArg);
    updatedArgs.push_back(insertExtractedQubits(
        initArg, qubitsByRegister[validTensors.find(initArg)->regId]));
  }
  return updatedArgs;
}

static void validateControlFlowResults(ValueRange inputs, ValueRange outputs) {
  for (auto [input, output] : llvm::zip_equal(inputs, outputs)) {
    if (input.getType() != output.getType()) {
      llvm::reportFatalUsageError("Result types must match input types");
    }
    if (!isLinearQubitType(input.getType())) {
      continue;
    }
    auto argument = cast<BlockArgument>(input);
    auto origin = traceQubitArgument(*argument.getOwner(), output);
    if (failed(origin) || *origin != argument.getArgNumber()) {
      llvm::reportFatalUsageError(
          "Structured body must preserve quantum inputs positionally");
    }
  }
}

void QCOProgramBuilder::updateQubitValueTracking(Value oldValue,
                                                 Value newValue) {
  if (oldValue.getType() != newValue.getType()) {
    llvm::reportFatalUsageError("Result types must match input types");
  }
  // Explicit region arguments and results transfer ownership across scopes.
  if (isa<QubitType>(oldValue.getType())) {
    updateQubitTracking(oldValue, newValue, false);
  } else if (isQubitTensor(oldValue.getType())) {
    updateTensorTracking(oldValue, newValue, false);
  }
}

void QCOProgramBuilder::updateQubitValueTracking(ValueRange oldValues,
                                                 ValueRange newValues) {
  for (auto [oldValue, newValue] : llvm::zip_equal(oldValues, newValues)) {
    updateQubitValueTracking(oldValue, newValue);
  }
}

void QCOProgramBuilder::checkQubitType(ValueRange values) {
  for (Type type : values.getTypes()) {
    auto isQubitType = TypeSwitch<Type, bool>(type)
                           .Case([](QubitType) { return true; })
                           .Case([](RankedTensorType t) {
                             return isa<QubitType>(t.getElementType());
                           })
                           .Default([](Type) { return false; });

    if (!isQubitType) {
      llvm::reportFatalUsageError("Elements must be qubit values");
    }
  }
}

//===----------------------------------------------------------------------===//
// QTensor Operations
//===----------------------------------------------------------------------===//

Value QCOProgramBuilder::qtensorAlloc(
    const std::variant<int64_t, Value>& size) {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Dynamic);

  auto sizeValue = variantToValue(*this, getLoc(), size);
  auto allocOp = qtensor::AllocOp::create(*this, sizeValue);

  auto result = allocOp.getResult();
  const auto regId = tensorCounter++;
  validTensors.insert(Tensor{result, regId});

  return result;
}

Value QCOProgramBuilder::qtensorFromElements(ValueRange elements) {
  checkFinalized();

  if (elements.empty()) {
    llvm::reportFatalUsageError("Elements must contain at least one qubit");
  }

  for (auto element : elements) {
    if (!isa<QubitType>(element.getType())) {
      llvm::reportFatalUsageError("Elements must be QubitType!");
    }
    validateQubitValue(element);
    validQubits.erase(element);
  }

  auto fromElementsOp = qtensor::FromElementsOp::create(*this, elements);
  auto result = fromElementsOp.getResult();
  const auto regId = tensorCounter++;
  validTensors.insert(Tensor{result, regId});
  return result;
}

std::pair<Value, Value>
QCOProgramBuilder::qtensorExtract(Value tensor,
                                  const std::variant<int64_t, Value>& index) {
  checkFinalized();

  auto indexValue = variantToValue(*this, getLoc(), index);
  auto extractOp = qtensor::ExtractOp::create(*this, tensor, indexValue);
  auto qubit = extractOp.getResult();
  auto outTensor = extractOp.getOutTensor();

  validateTensorValue(tensor);
  const auto regId = validTensors.find(tensor)->regId;

  validQubits.insert(Qubit{qubit, regId, indexValue});
  updateTensorTracking(tensor, outTensor);

  return {outTensor, qubit};
}

Value QCOProgramBuilder::qtensorInsert(
    Value scalar, Value tensor, const std::variant<int64_t, Value>& index) {
  checkFinalized();

  validateQubitValue(scalar);
  validateTensorValue(tensor);
  auto indexValue = variantToValue(*this, getLoc(), index);
  const auto& qubit = *validQubits.find(scalar);
  if (qubit.regId != validTensors.find(tensor)->regId || !qubit.regIndex) {
    llvm::reportFatalUsageError(
        "Inserted qubit must belong to the destination register");
  }
  auto originalIndex = getConstantIntValue(qubit.regIndex);
  auto indexConstant = getConstantIntValue(indexValue);
  if (originalIndex && indexConstant && originalIndex != indexConstant) {
    llvm::reportFatalUsageError(
        "Inserted qubit must return to its original slot");
  }
  auto insertOp = qtensor::InsertOp::create(*this, scalar, tensor, indexValue);
  auto outTensor = insertOp.getResult();
  validQubits.erase(scalar);
  updateTensorTracking(tensor, outTensor);

  return outTensor;
}

QCOProgramBuilder& QCOProgramBuilder::qtensorDealloc(Value tensor) {
  checkFinalized();

  validateTensorValue(tensor);
  validTensors.erase(tensor);

  qtensor::DeallocOp::create(*this, tensor);

  return *this;
}

//===----------------------------------------------------------------------===//
// Measurement and Reset
//===----------------------------------------------------------------------===//

std::pair<Value, Value> QCOProgramBuilder::measure(Value qubit) {
  checkFinalized();

  auto measureOp = MeasureOp::create(*this, qubit);
  auto qubitOut = measureOp.getQubitOut();
  auto result = measureOp.getResult();

  updateQubitTracking(qubit, qubitOut);

  return {qubitOut, result};
}

std::pair<Value, Value>
QCOProgramBuilder::measure(Value qubit, Value reg,
                           const std::variant<int64_t, Value>& index) {
  checkFinalized();

  auto measureOp = MeasureOp::create(*this, qubit);
  auto qubitOut = measureOp.getQubitOut();
  auto result = measureOp.getResult();

  updateQubitTracking(qubit, qubitOut);

  storeClassicalBit(result, reg, index);

  return {qubitOut, result};
}

Value QCOProgramBuilder::reset(Value qubit) {
  checkFinalized();

  auto resetOp = ResetOp::create(*this, qubit);
  auto qubitOut = resetOp.getQubitOut();

  updateQubitTracking(qubit, qubitOut);

  return qubitOut;
}

//===----------------------------------------------------------------------===//
// Unitary Operations
//===----------------------------------------------------------------------===//

// ZeroTargetOneParameter

#define DEFINE_ZERO_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)             \
  void QCOProgramBuilder::OP_NAME(const mqt::FloatParameter&(PARAM)) {         \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, PARAM);                                            \
  }                                                                            \
  Value QCOProgramBuilder::c##OP_NAME(const mqt::FloatParameter&(PARAM),       \
                                      Value control) {                         \
    checkFinalized();                                                          \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    auto controlsOut =                                                         \
        ctrl(control, {}, [&](ValueRange /*targets*/) -> SmallVector<Value> {  \
          OP_NAME(param);                                                      \
          return {};                                                           \
        }).first;                                                              \
    return controlsOut[0];                                                     \
  }                                                                            \
  ValueRange QCOProgramBuilder::mc##OP_NAME(const mqt::FloatParameter&(PARAM), \
                                            ValueRange controls) {             \
    checkFinalized();                                                          \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    auto controlsOut =                                                         \
        ctrl(controls, {}, [&](ValueRange /*targets*/) -> SmallVector<Value> { \
          OP_NAME(param);                                                      \
          return {};                                                           \
        }).first;                                                              \
    return controlsOut;                                                        \
  }

DEFINE_ZERO_TARGET_ONE_PARAMETER(GPhaseOp, gphase, theta)

#undef DEFINE_ZERO_TARGET_ONE_PARAMETER

// OneTargetZeroParameter

#define DEFINE_ONE_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                    \
  Value QCOProgramBuilder::OP_NAME(Value qubit) {                              \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit);                                  \
    auto qubitOut = op.getQubitOut();                                          \
    updateQubitTracking(qubit, qubitOut);                                      \
    return qubitOut;                                                           \
  }                                                                            \
  std::pair<Value, Value> QCOProgramBuilder::c##OP_NAME(Value control,         \
                                                        Value target) {        \
    checkFinalized();                                                          \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(control, target, [&](Value target) { return OP_NAME(target); });  \
    return {controlsOut, targetsOut};                                          \
  }                                                                            \
  std::pair<ValueRange, Value> QCOProgramBuilder::mc##OP_NAME(                 \
      ValueRange controls, Value target) {                                     \
    checkFinalized();                                                          \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, target, [&](Value target) { return OP_NAME(target); }); \
    return {controlsOut, targetsOut};                                          \
  }

DEFINE_ONE_TARGET_ZERO_PARAMETER(IdOp, id)
DEFINE_ONE_TARGET_ZERO_PARAMETER(XOp, x)
DEFINE_ONE_TARGET_ZERO_PARAMETER(YOp, y)
DEFINE_ONE_TARGET_ZERO_PARAMETER(ZOp, z)
DEFINE_ONE_TARGET_ZERO_PARAMETER(HOp, h)
DEFINE_ONE_TARGET_ZERO_PARAMETER(SOp, s)
DEFINE_ONE_TARGET_ZERO_PARAMETER(SdgOp, sdg)
DEFINE_ONE_TARGET_ZERO_PARAMETER(TOp, t)
DEFINE_ONE_TARGET_ZERO_PARAMETER(TdgOp, tdg)
DEFINE_ONE_TARGET_ZERO_PARAMETER(SXOp, sx)
DEFINE_ONE_TARGET_ZERO_PARAMETER(SXdgOp, sxdg)

#undef DEFINE_ONE_TARGET_ZERO_PARAMETER

// OneTargetOneParameter

#define DEFINE_ONE_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)              \
  Value QCOProgramBuilder::OP_NAME(const mqt::FloatParameter&(PARAM),          \
                                   Value qubit) {                              \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit, PARAM);                           \
    auto qubitOut = op.getQubitOut();                                          \
    updateQubitTracking(qubit, qubitOut);                                      \
    return qubitOut;                                                           \
  }                                                                            \
  std::pair<Value, Value> QCOProgramBuilder::c##OP_NAME(                       \
      const mqt::FloatParameter&(PARAM), Value control, Value target) {        \
    checkFinalized();                                                          \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    auto [controlsOut, targetsOut] = ctrl(control, target, [&](Value target) { \
      return OP_NAME(param, target);                                           \
    });                                                                        \
    return {controlsOut, targetsOut};                                          \
  }                                                                            \
  std::pair<ValueRange, Value> QCOProgramBuilder::mc##OP_NAME(                 \
      const mqt::FloatParameter&(PARAM), ValueRange controls, Value target) {  \
    checkFinalized();                                                          \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, target,                                                 \
             [&](Value target) { return OP_NAME(param, target); });            \
    return {controlsOut, targetsOut};                                          \
  }

DEFINE_ONE_TARGET_ONE_PARAMETER(RXOp, rx, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(RYOp, ry, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(RZOp, rz, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(POp, p, phi)

#undef DEFINE_ONE_TARGET_ONE_PARAMETER

// OneTargetTwoParameter

#define DEFINE_ONE_TARGET_TWO_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2)     \
  Value QCOProgramBuilder::OP_NAME(const mqt::FloatParameter&(PARAM1),         \
                                   const mqt::FloatParameter&(PARAM2),         \
                                   Value qubit) {                              \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit, PARAM1, PARAM2);                  \
    auto qubitOut = op.getQubitOut();                                          \
    updateQubitTracking(qubit, qubitOut);                                      \
    return qubitOut;                                                           \
  }                                                                            \
  std::pair<Value, Value> QCOProgramBuilder::c##OP_NAME(                       \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value control, Value target) {                                           \
    checkFinalized();                                                          \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    auto [controlsOut, targetsOut] = ctrl(control, target, [&](Value target) { \
      return OP_NAME(param1, param2, target);                                  \
    });                                                                        \
    return {controlsOut, targetsOut};                                          \
  }                                                                            \
  std::pair<ValueRange, Value> QCOProgramBuilder::mc##OP_NAME(                 \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      ValueRange controls, Value target) {                                     \
    checkFinalized();                                                          \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, target,                                                 \
             [&](Value target) { return OP_NAME(param1, param2, target); });   \
    return {controlsOut, targetsOut};                                          \
  }

DEFINE_ONE_TARGET_TWO_PARAMETER(ROp, r, theta, phi)
DEFINE_ONE_TARGET_TWO_PARAMETER(U2Op, u2, phi, lambda)

#undef DEFINE_ONE_TARGET_TWO_PARAMETER

// OneTargetThreeParameter

#define DEFINE_ONE_TARGET_THREE_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2,   \
                                          PARAM3)                              \
  Value QCOProgramBuilder::OP_NAME(                                            \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value qubit) {                       \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit, PARAM1, PARAM2, PARAM3);          \
    auto qubitOut = op.getQubitOut();                                          \
    updateQubitTracking(qubit, qubitOut);                                      \
    return qubitOut;                                                           \
  }                                                                            \
  std::pair<Value, Value> QCOProgramBuilder::c##OP_NAME(                       \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value control, Value target) {       \
    checkFinalized();                                                          \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    auto param3 = variantToValue(*this, getLoc(), PARAM3);                     \
    auto [controlsOut, targetsOut] = ctrl(control, target, [&](Value target) { \
      return OP_NAME(param1, param2, param3, target);                          \
    });                                                                        \
    return {controlsOut, targetsOut};                                          \
  }                                                                            \
  std::pair<ValueRange, Value> QCOProgramBuilder::mc##OP_NAME(                 \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), ValueRange controls, Value target) { \
    checkFinalized();                                                          \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    auto param3 = variantToValue(*this, getLoc(), PARAM3);                     \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, target, [&](Value target) {                             \
          return OP_NAME(param1, param2, param3, target);                      \
        });                                                                    \
    return {controlsOut, targetsOut};                                          \
  }

DEFINE_ONE_TARGET_THREE_PARAMETER(UOp, u, theta, phi, lambda)

#undef DEFINE_ONE_TARGET_THREE_PARAMETER

// TwoTargetZeroParameter

#define DEFINE_TWO_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                    \
  std::pair<Value, Value> QCOProgramBuilder::OP_NAME(Value qubit0,             \
                                                     Value qubit1) {           \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit0, qubit1);                         \
    auto qubit0Out = op.getQubit0Out();                                        \
    auto qubit1Out = op.getQubit1Out();                                        \
    updateQubitTracking(qubit0, qubit0Out);                                    \
    updateQubitTracking(qubit1, qubit1Out);                                    \
    return {qubit0Out, qubit1Out};                                             \
  }                                                                            \
  std::pair<Value, std::pair<Value, Value>> QCOProgramBuilder::c##OP_NAME(     \
      Value control, Value qubit0, Value qubit1) {                             \
    checkFinalized();                                                          \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(control, {qubit0, qubit1},                                        \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1] = OP_NAME(targets[0], targets[1]);                \
               return {q0, q1};                                                \
             });                                                               \
    return {controlsOut[0], {targetsOut[0], targetsOut[1]}};                   \
  }                                                                            \
  std::pair<ValueRange, std::pair<Value, Value>>                               \
      QCOProgramBuilder::mc##OP_NAME(ValueRange controls, Value qubit0,        \
                                     Value qubit1) {                           \
    checkFinalized();                                                          \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, {qubit0, qubit1},                                       \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1] = OP_NAME(targets[0], targets[1]);                \
               return {q0, q1};                                                \
             });                                                               \
    return {controlsOut, {targetsOut[0], targetsOut[1]}};                      \
  }

DEFINE_TWO_TARGET_ZERO_PARAMETER(SWAPOp, swap)
DEFINE_TWO_TARGET_ZERO_PARAMETER(iSWAPOp, iswap)
DEFINE_TWO_TARGET_ZERO_PARAMETER(DCXOp, dcx)
DEFINE_TWO_TARGET_ZERO_PARAMETER(ECROp, ecr)

#undef DEFINE_TWO_TARGET_ZERO_PARAMETER

// TwoTargetOneParameter

#define DEFINE_TWO_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)              \
  std::pair<Value, Value> QCOProgramBuilder::OP_NAME(                          \
      const mqt::FloatParameter&(PARAM), Value qubit0, Value qubit1) {         \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit0, qubit1, PARAM);                  \
    auto qubit0Out = op.getQubit0Out();                                        \
    auto qubit1Out = op.getQubit1Out();                                        \
    updateQubitTracking(qubit0, qubit0Out);                                    \
    updateQubitTracking(qubit1, qubit1Out);                                    \
    return {qubit0Out, qubit1Out};                                             \
  }                                                                            \
  std::pair<Value, std::pair<Value, Value>> QCOProgramBuilder::c##OP_NAME(     \
      const mqt::FloatParameter&(PARAM), Value control, Value qubit0,          \
      Value qubit1) {                                                          \
    checkFinalized();                                                          \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(control, {qubit0, qubit1},                                        \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1] = OP_NAME(param, targets[0], targets[1]);         \
               return {q0, q1};                                                \
             });                                                               \
    return {controlsOut[0], {targetsOut[0], targetsOut[1]}};                   \
  }                                                                            \
  std::pair<ValueRange, std::pair<Value, Value>>                               \
      QCOProgramBuilder::mc##OP_NAME(const mqt::FloatParameter&(PARAM),        \
                                     ValueRange controls, Value qubit0,        \
                                     Value qubit1) {                           \
    checkFinalized();                                                          \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, {qubit0, qubit1},                                       \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1] = OP_NAME(param, targets[0], targets[1]);         \
               return {q0, q1};                                                \
             });                                                               \
    return {controlsOut, {targetsOut[0], targetsOut[1]}};                      \
  }

DEFINE_TWO_TARGET_ONE_PARAMETER(RXXOp, rxx, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RYYOp, ryy, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RZXOp, rzx, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RZZOp, rzz, theta)

#undef DEFINE_TWO_TARGET_ONE_PARAMETER

// TwoTargetTwoParameter

#define DEFINE_TWO_TARGET_TWO_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2)     \
  std::pair<Value, Value> QCOProgramBuilder::OP_NAME(                          \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value qubit0, Value qubit1) {                                            \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit0, qubit1, PARAM1, PARAM2);         \
    auto qubit0Out = op.getQubit0Out();                                        \
    auto qubit1Out = op.getQubit1Out();                                        \
    updateQubitTracking(qubit0, qubit0Out);                                    \
    updateQubitTracking(qubit1, qubit1Out);                                    \
    return {qubit0Out, qubit1Out};                                             \
  }                                                                            \
  std::pair<Value, std::pair<Value, Value>> QCOProgramBuilder::c##OP_NAME(     \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value control, Value qubit0, Value qubit1) {                             \
    checkFinalized();                                                          \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(control, {qubit0, qubit1},                                        \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1] =                                                 \
                   OP_NAME(param1, param2, targets[0], targets[1]);            \
               return {q0, q1};                                                \
             });                                                               \
    return {controlsOut[0], {targetsOut[0], targetsOut[1]}};                   \
  }                                                                            \
  std::pair<ValueRange, std::pair<Value, Value>>                               \
      QCOProgramBuilder::mc##OP_NAME(const mqt::FloatParameter&(PARAM1),       \
                                     const mqt::FloatParameter&(PARAM2),       \
                                     ValueRange controls, Value qubit0,        \
                                     Value qubit1) {                           \
    checkFinalized();                                                          \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, {qubit0, qubit1},                                       \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1] =                                                 \
                   OP_NAME(param1, param2, targets[0], targets[1]);            \
               return {q0, q1};                                                \
             });                                                               \
    return {controlsOut, {targetsOut[0], targetsOut[1]}};                      \
  }

DEFINE_TWO_TARGET_TWO_PARAMETER(XXPlusYYOp, xx_plus_yy, theta, beta)
DEFINE_TWO_TARGET_TWO_PARAMETER(XXMinusYYOp, xx_minus_yy, theta, beta)

#undef DEFINE_TWO_TARGET_TWO_PARAMETER

// ThreeTargetZeroParameter

#define DEFINE_THREE_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                  \
  std::tuple<Value, Value, Value> QCOProgramBuilder::OP_NAME(                  \
      Value qubit0, Value qubit1, Value qubit2) {                              \
    checkFinalized();                                                          \
    auto op = OP_CLASS::create(*this, qubit0, qubit1, qubit2);                 \
    auto qubit0Out = op.getQubit0Out();                                        \
    auto qubit1Out = op.getQubit1Out();                                        \
    auto qubit2Out = op.getQubit2Out();                                        \
    updateQubitTracking(qubit0, qubit0Out);                                    \
    updateQubitTracking(qubit1, qubit1Out);                                    \
    updateQubitTracking(qubit2, qubit2Out);                                    \
    return {qubit0Out, qubit1Out, qubit2Out};                                  \
  }                                                                            \
  std::pair<Value, std::tuple<Value, Value, Value>>                            \
      QCOProgramBuilder::c##OP_NAME(Value control, Value qubit0, Value qubit1, \
                                    Value qubit2) {                            \
    checkFinalized();                                                          \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(control, {qubit0, qubit1, qubit2},                                \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1, q2] =                                             \
                   OP_NAME(targets[0], targets[1], targets[2]);                \
               return {q0, q1, q2};                                            \
             });                                                               \
    return {controlsOut[0], {targetsOut[0], targetsOut[1], targetsOut[2]}};    \
  }                                                                            \
  std::pair<ValueRange, std::tuple<Value, Value, Value>>                       \
      QCOProgramBuilder::mc##OP_NAME(ValueRange controls, Value qubit0,        \
                                     Value qubit1, Value qubit2) {             \
    checkFinalized();                                                          \
    auto [controlsOut, targetsOut] =                                           \
        ctrl(controls, {qubit0, qubit1, qubit2},                               \
             [&](ValueRange targets) -> SmallVector<Value> {                   \
               auto [q0, q1, q2] =                                             \
                   OP_NAME(targets[0], targets[1], targets[2]);                \
               return {q0, q1, q2};                                            \
             });                                                               \
    return {controlsOut, {targetsOut[0], targetsOut[1], targetsOut[2]}};       \
  }

DEFINE_THREE_TARGET_ZERO_PARAMETER(RCCXOp, rccx)

#undef DEFINE_THREE_TARGET_ZERO_PARAMETER

// BarrierOp

ValueRange QCOProgramBuilder::barrier(ValueRange qubits) {
  checkFinalized();

  auto op = BarrierOp::create(*this, qubits);
  auto qubitsOut = op.getQubitsOut();
  for (auto [inputQubit, outputQubit] : llvm::zip(qubits, qubitsOut)) {
    updateQubitTracking(inputQubit, outputQubit);
  }
  return qubitsOut;
}

ValueRange QCOProgramBuilder::unitary(ValueRange qubits,
                                      DenseElementsAttr matrix) {
  checkFinalized();

  auto op = UnitaryOp::create(*this, qubits, matrix);
  auto qubitsOut = op.getQubitsOut();
  for (auto [inputQubit, outputQubit] : llvm::zip_equal(qubits, qubitsOut)) {
    updateQubitTracking(inputQubit, outputQubit);
  }
  return qubitsOut;
}

//===----------------------------------------------------------------------===//
// Modifiers
//===----------------------------------------------------------------------===//

std::pair<ValueRange, ValueRange>
QCOProgramBuilder::ctrl(ValueRange controls, ValueRange targets,
                        function_ref<SmallVector<Value>(ValueRange)> body) {
  checkFinalized();

  for (Value qubit : controls) {
    validateQubitValue(qubit);
  }

  auto ctrlOp = CtrlOp::create(*this, controls, targets);
  auto& block = ctrlOp.getBodyRegion().emplaceBlock();
  auto qubitType = QubitType::get(getContext());
  for (auto target : targets) {
    auto arg = block.addArgument(qubitType, getLoc());
    updateQubitTracking(target, arg);
  }
  const InsertionGuard guard(*this);
  setInsertionPointToStart(&block);
  const auto innerTargetsOut = body(block.getArguments());
  YieldOp::create(*this, innerTargetsOut);

  if (innerTargetsOut.size() != targets.size()) {
    llvm::reportFatalUsageError(
        "Ctrl body must return exactly one output qubit per target");
  }

  auto controlsOut = ctrlOp.getControlsOut();
  for (auto [control, controlOut] : llvm::zip_equal(controls, controlsOut)) {
    updateQubitTracking(control, controlOut, false);
  }
  auto targetsOut = ctrlOp.getTargetsOut();
  for (auto [target, targetOut] :
       llvm::zip_equal(innerTargetsOut, targetsOut)) {
    updateQubitTracking(target, targetOut);
  }

  return {controlsOut, targetsOut};
}

ValueRange
QCOProgramBuilder::inv(ValueRange qubits,
                       function_ref<SmallVector<Value>(ValueRange)> body) {
  checkFinalized();

  auto invOp = InvOp::create(*this, qubits);

  // Add block arguments for all qubits
  auto& block = invOp.getBodyRegion().emplaceBlock();
  auto qubitType = QubitType::get(getContext());
  for (auto qubit : qubits) {
    auto arg = block.addArgument(qubitType, getLoc());
    updateQubitTracking(qubit, arg);
  }

  // Create the final yield operation
  const InsertionGuard guard(*this);
  setInsertionPointToStart(&block);
  const auto innerTargetsOut = body(block.getArguments());
  YieldOp::create(*this, innerTargetsOut);

  if (innerTargetsOut.size() != qubits.size()) {
    llvm::reportFatalUsageError(
        "Inv body must return exactly one output qubit per target");
  }

  auto targetsOut = invOp.getQubitsOut();
  for (auto [target, targetOut] :
       llvm::zip_equal(innerTargetsOut, targetsOut)) {
    updateQubitTracking(target, targetOut);
  }

  return targetsOut;
}

ValueRange
QCOProgramBuilder::pow(const mqt::FloatParameter& exponent, ValueRange qubits,
                       function_ref<SmallVector<Value>(ValueRange)> body) {
  checkFinalized();

  auto powOp = PowOp::create(*this, qubits, exponent);

  // Add block arguments for all qubits
  auto& block = powOp.getBodyRegion().emplaceBlock();
  auto qubitType = QubitType::get(getContext());
  for (auto qubit : qubits) {
    auto arg = block.addArgument(qubitType, getLoc());
    updateQubitTracking(qubit, arg);
  }

  // Create the final yield operation
  const InsertionGuard guard(*this);
  setInsertionPointToStart(&block);
  const auto innerTargetsOut = body(block.getArguments());
  YieldOp::create(*this, innerTargetsOut);

  if (innerTargetsOut.size() != qubits.size()) {
    llvm::reportFatalUsageError(
        "Pow body must return exactly one output qubit per target");
  }

  auto targetsOut = powOp.getQubitsOut();
  for (auto [target, targetOut] :
       llvm::zip_equal(innerTargetsOut, targetsOut)) {
    updateQubitTracking(target, targetOut);
  }

  return targetsOut;
}

Value QCOProgramBuilder::pow(const mqt::FloatParameter& exponent, Value qubit,
                             function_ref<Value(Value)> body) {
  return pow(exponent, ValueRange{qubit},
             [&](ValueRange args) {
               return SmallVector<Value>{body(args.front())};
             })
      .front();
}

std::pair<ValueRange, Value>
QCOProgramBuilder::ctrl(ValueRange controls, Value target,
                        function_ref<Value(Value)> body) {
  auto [controlsOut, targetsOut] =
      ctrl(controls, ValueRange{target}, [&](ValueRange args) {
        return SmallVector<Value>{body(args.front())};
      });
  return {controlsOut, targetsOut.front()};
}

std::pair<Value, Value>
QCOProgramBuilder::ctrl(Value control, Value target,
                        function_ref<Value(Value)> body) {
  auto [controlsOut, targetOut] = ctrl(ValueRange{control}, target, body);
  assert(controlsOut.size() == 1);
  return {controlsOut.front(), targetOut};
}

Value QCOProgramBuilder::inv(Value qubit, function_ref<Value(Value)> body) {
  return inv(ValueRange{qubit},
             [&](ValueRange args) {
               return SmallVector<Value>{body(args.front())};
             })
      .front();
}

//===----------------------------------------------------------------------===//
// Deallocation
//===----------------------------------------------------------------------===//

QCOProgramBuilder& QCOProgramBuilder::sink(Value qubit) {
  checkFinalized();

  validateQubitValue(qubit);
  validQubits.erase(qubit);

  SinkOp::create(*this, qubit);

  return *this;
}

//===----------------------------------------------------------------------===//
// SCF Operations
//===----------------------------------------------------------------------===//

ValueRange QCOProgramBuilder::scfFor(
    const std::variant<int64_t, Value>& lowerbound,
    const std::variant<int64_t, Value>& upperbound,
    const std::variant<int64_t, Value>& step, ValueRange initArgs,
    function_ref<SmallVector<Value>(Value, ValueRange)> body) {
  checkFinalized();

  auto loc = getLoc();
  auto lb = variantToValue(*this, loc, lowerbound);
  auto ub = variantToValue(*this, loc, upperbound);
  auto stepSize = variantToValue(*this, loc, step);
  // Get the updated arguments after inserting the extracted qubits
  auto updatedArgs = prepareInitArgs(initArgs);

  // Create the empty for operation
  auto forOp = scf::ForOp::create(*this, lb, ub, stepSize, updatedArgs);
  auto* forBody = forOp.getBody();
  auto iv = forBody->getArgument(0);
  auto iterArgs = forBody->getArguments().drop_front();

  const InsertionGuard guard(*this);
  setInsertionPointToStart(forBody);

  // Update the qubit values to the iter args
  updateQubitValueTracking(updatedArgs, iterArgs);

  // Build the body
  const auto bodyResults = body(iv, iterArgs);

  if (bodyResults.size() != initArgs.size()) {
    llvm::reportFatalUsageError(
        "scf.for body must return exactly one value per iter arg");
  }
  validateControlFlowResults(iterArgs, bodyResults);
  // Create the yield operation
  scf::YieldOp::create(*this, bodyResults);

  // Update the qubit tracking
  updateQubitValueTracking(bodyResults, forOp.getResults());

  return forOp->getResults();
}

ValueRange QCOProgramBuilder::scfWhile(
    ValueRange initArgs,
    function_ref<SmallVector<Value>(ValueRange)> beforeBody,
    function_ref<SmallVector<Value>(ValueRange)> afterBody) {
  checkFinalized();

  // Get the updated arguments after inserting the extracted qubits
  auto updatedArgs = prepareInitArgs(initArgs);
  // Create the empty while operation
  auto whileOp = scf::WhileOp::create(*this, initArgs.getTypes(), updatedArgs);

  const SmallVector locs(initArgs.size(), getLoc());
  const InsertionGuard guard(*this);

  // Helper for creating the body regions
  auto createBody =
      [&](Block* block, function_ref<SmallVector<Value>(ValueRange)> body,
          ValueRange innerInitArgs, bool createYield) -> SmallVector<Value> {
    auto blockArgs = block->getArguments();
    // Update the qubit values to the block args
    updateQubitValueTracking(innerInitArgs, blockArgs);
    // Construct the body
    const auto& results = body(blockArgs);

    if (results.size() != innerInitArgs.size()) {
      llvm::reportFatalUsageError(
          "scf.while body must return exactly one value per iter arg");
    }
    validateControlFlowResults(blockArgs, results);
    if (createYield) {
      scf::YieldOp::create(*this, results);
    } else {
      auto* terminator = block->getTerminator();
      if (!isa_and_nonnull<scf::ConditionOp>(terminator)) {
        llvm::reportFatalUsageError(
            "scf.while beforeBody must terminate with scf.condition");
      }
      auto conditionOp = cast<scf::ConditionOp>(terminator);
      if (conditionOp.getArgs() != results) {
        llvm::reportFatalUsageError(
            "scf.while beforeBody must return the args of scf.condition");
      }
    }
    return results;
  };

  // Construct the blocks
  auto* beforeBlock =
      createBlock(&whileOp.getBefore(), {}, initArgs.getTypes(), locs);
  auto beforeResults = createBody(beforeBlock, beforeBody, updatedArgs, false);

  auto* afterBlock =
      createBlock(&whileOp.getAfter(), {}, initArgs.getTypes(), locs);
  auto afterResults = createBody(afterBlock, afterBody, beforeResults, true);

  // Update the qubit tracking
  updateQubitValueTracking(afterResults, whileOp->getResults());

  return whileOp->getResults();
}

ValueRange QCOProgramBuilder::qcoIf(
    const std::variant<bool, Value>& condition, ValueRange initArgs,
    function_ref<SmallVector<Value>(ValueRange)> thenBody,
    function_ref<SmallVector<Value>(ValueRange)> elseBody) {
  checkFinalized();
  checkQubitType(initArgs);

  auto conditionValue = variantToValue(*this, getLoc(), condition);
  auto updatedArgs = prepareInitArgs(initArgs);
  // Create the empty if operation
  auto ifOp = IfOp::create(*this, conditionValue, updatedArgs);

  const SmallVector locs(initArgs.size(), getLoc());
  const InsertionGuard guard(*this);

  // Create the then block
  auto* thenBlock =
      createBlock(&ifOp.getThenRegion(), {}, initArgs.getTypes(), locs);
  auto thenArgs = thenBlock->getArguments();
  updateQubitValueTracking(updatedArgs, thenArgs);
  const auto thenResult = thenBody(thenArgs);
  const auto isLinear = [](Value value) {
    return isLinearQubitType(value.getType());
  };
  if (static_cast<size_t>(llvm::count_if(thenResult, isLinear)) !=
      updatedArgs.size()) {
    llvm::reportFatalUsageError(
        "Then body must return exactly one qubit or tensor per input value");
  }
  const auto numClassicalResults = thenResult.size() - updatedArgs.size();
  auto thenValues = ValueRange(thenResult);
  if (llvm::any_of(thenValues.take_front(numClassicalResults), isLinear)) {
    llvm::reportFatalUsageError(
        "Classical results must precede qubit and tensor results");
  }
  if (numClassicalResults != 0 && !elseBody) {
    llvm::reportFatalUsageError(
        "An else body is required when returning classical results");
  }
  auto thenLinearResults = thenValues.drop_front(numClassicalResults);
  validateControlFlowResults(thenArgs, thenLinearResults);
  YieldOp::create(*this, thenResult);

  // Result types are known only after building the then branch. Keep the
  // region attached to the program while its callback runs.
  if (numClassicalResults != 0) {
    setInsertionPoint(ifOp);
    auto replacement = IfOp::create(
        *this, thenValues.take_front(numClassicalResults).getTypes(),
        initArgs.getTypes(), conditionValue, updatedArgs);
    replacement.getThenRegion().takeBody(ifOp.getThenRegion());
    ifOp.erase();
    ifOp = replacement;
  }

  // Create the else block
  auto* elseBlock =
      createBlock(&ifOp.getElseRegion(), {}, initArgs.getTypes(), locs);
  auto elseArgs = elseBlock->getArguments();
  if (elseBody) {
    updateQubitValueTracking(thenLinearResults, elseArgs);
    auto elseResult = elseBody(elseArgs);
    if (!llvm::equal(ValueRange(elseResult).getTypes(),
                     thenValues.getTypes())) {
      llvm::reportFatalUsageError(
          "Then and else bodies must return the same types");
    }
    auto elseLinearResults =
        ValueRange(elseResult).drop_front(numClassicalResults);
    validateControlFlowResults(elseArgs, elseLinearResults);
    YieldOp::create(*this, elseResult);
    updateQubitValueTracking(elseLinearResults, ifOp.getLinearResults());
  } else {
    YieldOp::create(*this, elseArgs);
    updateQubitValueTracking(thenLinearResults, ifOp.getLinearResults());
  }

  return ifOp.getResults();
}

ValueRange QCOProgramBuilder::qcoIndexSwitch(
    const std::variant<int64_t, Value>& arg, ValueRange targets,
    ArrayRef<int64_t> cases,
    ArrayRef<function_ref<SmallVector<Value>(ValueRange)>> caseBodies,
    const function_ref<SmallVector<Value>(ValueRange)> defaultBody) {
  checkFinalized();
  checkQubitType(targets);

  if (cases.size() != caseBodies.size()) {
    const char* msg = "Each case must have a corresponding case body function";
    llvm::reportFatalUsageError(msg);
    llvm_unreachable(msg);
  }

  const auto ntargets = targets.size();
  const auto types = targets.getTypes();
  const auto updatedTargets = prepareInitArgs(targets);
  auto argValue = variantToValue(*this, getLoc(), arg);

  auto switchOp = IndexSwitchOp::create(*this, types, argValue, cases,
                                        updatedTargets, cases.size());

  const InsertionGuard guard(*this);
  const SmallVector locs(ntargets, getLoc());

  const auto buildRegion = [&](Region& region, SmallVectorImpl<Value>& prev,
                               function_ref<SmallVector<Value>(ValueRange)> f) {
    Block* const block = createBlock(&region, {}, types, locs);
    updateQubitValueTracking(prev, block->getArguments());

    const auto result = f(block->getArguments());
    if (result.size() != ntargets) {
      const char* msg =
          "Case body must return exactly one value per input value";
      llvm::reportFatalUsageError(msg);
      llvm_unreachable(msg);
    }
    validateControlFlowResults(block->getArguments(), result);

    YieldOp::create(*this, result);
    prev = result;
  };

  SmallVector<Value> prev(updatedTargets);
  for (const auto [region, f] :
       llvm::zip_equal(switchOp.getCaseRegions(), caseBodies)) {
    buildRegion(region, prev, f);
  }

  buildRegion(switchOp.getDefaultRegion(), prev, defaultBody);
  updateQubitValueTracking(prev, switchOp.getLinearResults());

  return switchOp.getLinearResults();
}

Value QCOProgramBuilder::qcoIndexSwitch(
    const std::variant<int64_t, Value>& arg, Value target,
    ArrayRef<int64_t> cases, ArrayRef<function_ref<Value(Value)>> caseBodies,
    function_ref<Value(Value)> defaultBody) {
  auto bodies =
      llvm::map_to_vector(caseBodies, [](function_ref<Value(Value)> body) {
        return [body](ValueRange args) {
          return SmallVector<Value>{body(args.front())};
        };
      });
  // Keep the adapted callbacks alive until the range overload returns.
  SmallVector<function_ref<SmallVector<Value>(ValueRange)>> callbacks(
      bodies.begin(), bodies.end());
  return qcoIndexSwitch(arg, ValueRange{target}, cases, callbacks,
                        [&](ValueRange args) {
                          return SmallVector<Value>{defaultBody(args.front())};
                        })
      .front();
}

Value QCOProgramBuilder::qcoIf(const std::variant<bool, Value>& condition,
                               Value initArg,
                               function_ref<Value(Value)> thenBody,
                               function_ref<Value(Value)> elseBody) {
  const auto then = [&](ValueRange args) {
    return SmallVector<Value>{thenBody(args.front())};
  };
  if (!elseBody) {
    return qcoIf(condition, ValueRange{initArg}, then).front();
  }
  return qcoIf(condition, ValueRange{initArg}, then,
               [&](ValueRange args) {
                 return SmallVector<Value>{elseBody(args.front())};
               })
      .front();
}

ValueRange QCOProgramBuilder::qcoIf(
    Value reg, const std::variant<int64_t, Value>& index, ValueRange initArgs,
    function_ref<SmallVector<Value>(ValueRange)> thenBody,
    function_ref<SmallVector<Value>(ValueRange)> elseBody) {
  checkFinalized();
  auto condition = loadClassicalBit(reg, index);
  return qcoIf(condition, initArgs, thenBody, elseBody);
}

QCOProgramBuilder& QCOProgramBuilder::scfCondition(Value condition,
                                                   ValueRange yieldedValues) {
  checkFinalized();

  // Validate the yieldedValues, the qubit values are updated in the scf.while
  // builder
  for (auto yieldedValue : yieldedValues) {
    if (isa<QubitType>(yieldedValue.getType())) {
      validateQubitValue(yieldedValue);
    } else if (isQubitTensor(yieldedValue.getType())) {
      validateTensorValue(yieldedValue);
    }
  }

  scf::ConditionOp::create(*this, condition, yieldedValues);
  return *this;
}

QCOProgramBuilder&
QCOProgramBuilder::scfCondition(Value reg,
                                const std::variant<int64_t, Value>& index,
                                ValueRange yieldedValues) {
  checkFinalized();
  auto condition = loadClassicalBit(reg, index);
  return scfCondition(condition, yieldedValues);
}

//===----------------------------------------------------------------------===//
// Finalization
//===----------------------------------------------------------------------===//

void QCOProgramBuilder::checkFinalized() const {
  if (!moduleOp_) {
    llvm::reportFatalUsageError(
        "QCOProgramBuilder instance has been finalized");
  }
}

void QCOProgramBuilder::ensureAllocationMode(
    const AllocationMode requestedMode) {
  if (requestedMode == AllocationMode::Dynamic) {
    auto* block = getInsertionBlock();
    auto function = dyn_cast_or_null<func::FuncOp>(
        block != nullptr ? block->getParentOp() : nullptr);
    if (!function || block != &function.getBody().front()) {
      llvm::reportFatalUsageError(
          "Dynamic qubit allocation requires the entry block of a function");
    }
  }
  if (allocationMode == AllocationMode::Unset) {
    allocationMode = requestedMode;
    return;
  }
  if (allocationMode == requestedMode) {
    return;
  }

  const char* const existingName =
      allocationMode == AllocationMode::Static ? "static" : "dynamic";
  const char* const requestedName =
      requestedMode == AllocationMode::Static ? "static" : "dynamic";

  const std::string message =
      llvm::formatv("Cannot mix {0} and {1} qubit allocation modes in "
                    "QCOProgramBuilder",
                    existingName, requestedName)
          .str();
  llvm::reportFatalUsageError(message.c_str());
}

void QCOProgramBuilder::disposeLinearValues() {
  auto tensors = llvm::to_vector(validTensors);
  llvm::sort(tensors, [](const Tensor& lhs, const Tensor& rhs) {
    return lhs.regId < rhs.regId;
  });
  DenseMap<int64_t, SmallVector<Qubit>> qubitsByRegister;
  for (const auto& tensor : tensors) {
    qubitsByRegister.try_emplace(tensor.regId);
  }

  SmallVector<Qubit> qubitsToSink;
  for (const auto& qubit : validQubits) {
    auto it = qubitsByRegister.find(qubit.regId);
    if (it == qubitsByRegister.end()) {
      qubitsToSink.push_back(qubit);
    } else {
      it->second.push_back(qubit);
    }
  }
  llvm::sort(qubitsToSink, [](const Qubit& lhs, const Qubit& rhs) {
    return isDefinedBefore(lhs, rhs);
  });
  for (const auto& qubit : qubitsToSink) {
    validateQubitValue(qubit);
    SinkOp::create(*this, qubit);
  }
  for (const auto& tensor : tensors) {
    auto currentTensor =
        insertExtractedQubits(tensor, qubitsByRegister[tensor.regId]);
    qtensor::DeallocOp::create(*this, currentTensor);
  }
  validQubits.clear();
  validTensors.clear();
}

OwningOpRef<ModuleOp> QCOProgramBuilder::finalize(ValueRange returnValues) {
  checkFinalized();

  // Ensure that the entry-point function exists and the insertion point is
  // valid.
  auto* insertionBlock = getInsertionBlock();
  auto mainFunc = mqt::getEntryPoint(*moduleOp_);
  if (mainFunc == nullptr) {
    llvm::reportFatalUsageError("Could not find entry-point function");
  }
  if ((insertionBlock == nullptr) ||
      insertionBlock != &mainFunc.getBody().front()) {
    llvm::reportFatalUsageError(
        "Insertion point is not in entry block of main function");
  }

  mainFunc.setType(
      getFunctionType(mainFunc.getArgumentTypes(), returnValues.getTypes()));
  if (failed(mqt::verifyEntryPointResults(mainFunc))) {
    llvm::reportFatalUsageError(
        "Entry-point function cannot return quantum values");
  }

  disposeLinearValues();

  // Add return statement with the given return values to the main function
  func::ReturnOp::create(*this, returnValues);

  return moduleOp_.release();
}

OwningOpRef<ModuleOp> QCOProgramBuilder::build(
    MLIRContext* context,
    const function_ref<SmallVector<Value>(QCOProgramBuilder&)>& buildFunc) {
  QCOProgramBuilder builder(context);
  builder.initialize();
  auto result = buildFunc(builder);
  return builder.finalize(result);
}

OwningOpRef<ModuleOp> QCOProgramBuilder::build(
    MLIRContext* context,
    const function_ref<Value(QCOProgramBuilder&)>& buildFunc) {
  QCOProgramBuilder builder(context);
  builder.initialize();
  auto result = buildFunc(builder);
  return builder.finalize(result);
}

} // namespace mlir::qco
