/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QIR/Builder/QIRProgramBuilder.h"

#include "mqt/Dialect/QIR/QIRDefinitions.h"
#include "mqt/Dialect/QIR/Transforms/Passes.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <variant>

namespace mlir::qir {

static Value registerStorage(const ClassicalRegister& reg) {
  if (reg.array || reg.results.empty()) {
    return reg.array;
  }
  return reg.results.front();
}

const ClassicalRegister& QIRProgramBuilder::resolveRegister(
    const ClassicalRegister& handle,
    const std::variant<int64_t, Value>& index) const {
  const auto* const it = cregs.find(registerStorage(handle));
  if (it == cregs.end()) {
    llvm::reportFatalUsageError("Register does not belong to this builder");
  }
  const auto& reg = it->second;
  const auto* constant = std::get_if<int64_t>(&index);
  if (constant == nullptr) {
    return reg;
  }
  if (*constant < 0) {
    llvm::reportFatalUsageError("Register index must be non-negative");
  }
  const auto* size = std::get_if<int64_t>(&reg.size);
  if (size != nullptr && *constant >= *size) {
    llvm::reportFatalUsageError("Register index is out of bounds");
  }
  return reg;
}

QIRProgramBuilder::QIRProgramBuilder(MLIRContext* context)
    : ImplicitLocOpBuilder(
          FileLineColLoc::get(context, "<qir-program-builder>", 1, 1), context),
      moduleOp_(ModuleOp::create(*this)) {
  context->loadDialect<LLVM::LLVMDialect>();
  ptrType = LLVM::LLVMPointerType::get(context);
  voidType = LLVM::LLVMVoidType::get(context);
}

void QIRProgramBuilder::initialize() { initialize(getI64Type()); }

void QIRProgramBuilder::initialize(Type returnType) {
  checkFinalized();
  // Set insertion point to the module body
  setInsertionPointToStart(moduleOp_->getBody());

  // Create main function: () -> i64
  auto funcType = LLVM::LLVMFunctionType::get(returnType, {});
  auto mainFuncOp = LLVM::LLVMFuncOp::create(*this, "main", funcType);
  mainFunc = mainFuncOp.getOperation();

  // Add entry_point attribute to identify the main function
  auto entryPointAttr = StringAttr::get(getContext(), ::qir::ENTRY_POINT_ATTR);
  mainFuncOp->setAttr("passthrough",
                      ArrayAttr::get(getContext(), {entryPointAttr}));

  // Create the base block structure for the QIR Profiles
  entryBlock = mainFuncOp.addEntryBlock(*this);
  bodyBlock = mainFuncOp.addBlock();
  outputBlock = mainFuncOp.addBlock();

  // Only create the measurement block if the Base Profile is used
  if (profile == Profile::Base) {
    measurementsBlock = createBlock(&mainFuncOp.getBody());
    mainFuncOp.getBlocks().splice(Region::iterator(outputBlock),
                                  mainFuncOp.getBlocks(), measurementsBlock);
    setInsertionPointToEnd(bodyBlock);
    LLVM::BrOp::create(*this, measurementsBlock);

    setInsertionPointToEnd(measurementsBlock);
    LLVM::BrOp::create(*this, outputBlock);
  } else {
    setInsertionPointToEnd(bodyBlock);
    LLVM::BrOp::create(*this, outputBlock);
  }

  // Create exit code constant in entry block
  setInsertionPointToStart(entryBlock);

  // Add initialize call
  auto initSig = LLVM::LLVMFunctionType::get(voidType, ptrType);
  auto initDec = getOrCreateFunctionDeclaration(*this, *moduleOp_,
                                                QIR_INITIALIZE, initSig);
  auto zero = LLVM::ZeroOp::create(*this, ptrType);
  LLVM::CallOp::create(*this, initDec, zero.getResult());

  setInsertionPointToEnd(entryBlock);
  LLVM::BrOp::create(*this, bodyBlock);

  // Set insertion point to body block for user operations
  setInsertionPointToStart(bodyBlock);
}

Value QIRProgramBuilder::intConstant(const int64_t value) {
  checkFinalized();
  return LLVM::ConstantOp::create(*this, getI64IntegerAttr(value)).getResult();
}

Value QIRProgramBuilder::doubleConstant(double value) {
  checkFinalized();
  return LLVM::ConstantOp::create(*this, getF64FloatAttr(value)).getResult();
}

Value QIRProgramBuilder::allocQubit() {
  checkFinalized();

  Value qubit;
  if (profile == Profile::Adaptive) {
    ensureAllocationMode(AllocationMode::Dynamic);

    auto fnSig = LLVM::LLVMFunctionType::get(ptrType, {ptrType});
    auto fnDec = getOrCreateFunctionDeclaration(*this, *moduleOp_,
                                                QIR_QUBIT_ALLOC, fnSig);

    auto zero = LLVM::ZeroOp::create(*this, ptrType);
    qubit = LLVM::CallOp::create(*this, fnDec, zero.getResult()).getResult();
    qubitPtrs.push_back(qubit);
  } else {
    qubit = staticQubit(static_cast<int64_t>(numQubits));
  }

  return qubit;
}

Value QIRProgramBuilder::staticQubit(const int64_t index) {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Static);

  InsertionGuard guard(*this);

  // Insert allocations and constants in entry block
  setInsertionPoint(entryBlock->getTerminator());

  if (index < 0) {
    llvm::reportFatalUsageError("Index must be non-negative");
  }

  Value qubit;
  if (const auto it = staticQubits.find(index); it != staticQubits.end()) {
    qubit = it->second;
  } else {
    qubit = createPointerFromIndex(*this, getLoc(), index);
    // Cache for reuse
    staticQubits[index] = qubit;
  }

  // Update qubit count
  if (std::cmp_greater_equal(index, numQubits)) {
    numQubits = static_cast<size_t>(index) + 1;
  }

  return qubit;
}

Value QIRProgramBuilder::staticResult(int64_t index, bool record) {
  return getResult(index, record, AllocationMode::Static);
}

Value QIRProgramBuilder::getResult(int64_t index, bool record,
                                   AllocationMode mode) {
  checkFinalized();
  ensureResultAllocationMode(mode);

  InsertionGuard guard(*this);

  // Insert allocations and constants in entry block
  setInsertionPoint(entryBlock->getTerminator());

  if (index < 0) {
    llvm::reportFatalUsageError("Index must be non-negative");
  }

  Value result;
  if (const auto it = scalarResults.find(index); it != scalarResults.end()) {
    result = it->second.pointer;
    if (record) {
      it->second.record = true;
    }
  } else {
    if (mode == AllocationMode::Dynamic) {
      auto signature = LLVM::LLVMFunctionType::get(ptrType, {ptrType});
      auto declaration = getOrCreateFunctionDeclaration(
          *this, *moduleOp_, QIR_RESULT_ALLOC, signature);
      auto zero = LLVM::ZeroOp::create(*this, ptrType);
      result = LLVM::CallOp::create(*this, declaration, zero.getResult())
                   .getResult();
      dynamicResultIndices.push_back(index);
    } else {
      result = createPointerFromIndex(*this, getLoc(), index);
    }
    scalarResults.try_emplace(
        index, qir::StaticResult{.pointer = result, .record = record});
  }

  // Update result count
  if (std::cmp_greater_equal(index, numResults)) {
    numResults = static_cast<uint64_t>(index) + 1;
  }

  return result;
}

Value QIRProgramBuilder::QubitRegister::operator[](const size_t index) const {
  if (index >= qubits.size()) {
    llvm::reportFatalUsageError("Qubit index out of bounds");
  }
  return qubits[index];
}

QIRProgramBuilder::QubitRegister
QIRProgramBuilder::allocQubitRegister(const int64_t size) {
  checkFinalized();

  if (size <= 0) {
    llvm::reportFatalUsageError("Size must be positive");
  }

  Value array;
  SmallVector<Value> qubits;
  qubits.reserve(size);

  if (profile == Profile::Adaptive) {
    // Adaptive Profile: Create a dynamic qubit array
    ensureAllocationMode(AllocationMode::Dynamic);

    auto allocFnSignature =
        LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(getContext()),
                                    {getI64Type(), ptrType, ptrType});
    auto allocFnDecl = getOrCreateFunctionDeclaration(
        *this, *moduleOp_, QIR_QUBIT_ARRAY_ALLOC, allocFnSignature);

    auto sizeValue = intConstant(size);
    array =
        LLVM::AllocaOp::create(*this, ptrType, ptrType, sizeValue).getResult();
    auto zero = LLVM::ZeroOp::create(*this, ptrType).getResult();
    LLVM::CallOp::create(*this, allocFnDecl,
                         ValueRange{sizeValue, array, zero});

    qubitArrays.push_back(array);

    for (int64_t i = 0; i < size; ++i) {
      auto index = intConstant(i);
      auto elementptr =
          LLVM::GEPOp::create(*this, ptrType, ptrType, array, ValueRange{index})
              .getResult();
      auto qubit = LLVM::LoadOp::create(*this, ptrType, elementptr).getResult();
      qubits.push_back(qubit);
    }
  } else {
    // Base Profile: Create static qubits
    for (int64_t i = 0; i < size; ++i) {
      auto qubit = staticQubit(static_cast<int64_t>(numQubits));
      qubits.push_back(qubit);
    }
  }

  return {.value = array, .qubits = std::move(qubits)};
}

Value QIRProgramBuilder::loadQubit(Value reg, Value index) {
  checkFinalized();
  if (profile == Profile::Base) {
    llvm::reportFatalUsageError("Arrays cannot be used in the Base Profile");
  }

  auto elementptr =
      LLVM::GEPOp::create(*this, ptrType, ptrType, reg, index).getResult();
  return LLVM::LoadOp::create(*this, ptrType, elementptr).getResult();
}

ClassicalRegister
QIRProgramBuilder::allocClassicalBitRegister(const int64_t size,
                                             const bool record) {
  checkFinalized();

  if (size <= 0) {
    llvm::reportFatalUsageError("Size must be positive");
  }

  if (std::cmp_greater(numResults,
                       std::numeric_limits<int64_t>::max() - (size - 1))) {
    llvm::reportFatalUsageError(
        "Classical register exceeds the result slot range");
  }
  ClassicalRegister reg;
  reg.label = "c" + std::to_string(cregs.size());
  reg.size = size;
  reg.record = record;

  InsertionGuard guard(*this);

  // Insert allocations and constants in entry block
  setInsertionPoint(entryBlock->getTerminator());

  if (profile == Profile::Base) {
    reg.results.reserve(static_cast<size_t>(size));
    for (int64_t i = 0; i < size; ++i) {
      reg.results.push_back(
          staticResult(static_cast<int64_t>(numResults), false));
    }
  } else {
    reg.resultOffset = static_cast<int64_t>(numResults);
    numResults += static_cast<uint64_t>(size);
    auto sizeValue = intConstant(size);
    reg.array = LLVM::AllocaOp::create(*this, ptrType, ptrType, sizeValue);
    if (staticResults) {
      ensureResultAllocationMode(AllocationMode::Static);
      for (int64_t i = 0; i < size; ++i) {
        auto result =
            createPointerFromIndex(*this, getLoc(), reg.resultOffset + i);
        auto element = LLVM::GEPOp::create(*this, ptrType, ptrType, reg.array,
                                           intConstant(i));
        auto store = LLVM::StoreOp::create(*this, result, element);
        store->setAttr(QIR_RESULT_STORE_ATTR, getUnitAttr());
      }
    } else {
      ensureResultAllocationMode(AllocationMode::Dynamic);
      auto signature = LLVM::LLVMFunctionType::get(
          voidType, {getI64Type(), ptrType, ptrType});
      auto allocate = getOrCreateFunctionDeclaration(
          *this, *moduleOp_, QIR_RESULT_ARRAY_ALLOC, signature);
      auto zero = LLVM::ZeroOp::create(*this, ptrType);
      LLVM::CallOp::create(*this, allocate,
                           ValueRange{sizeValue, reg.array, zero});
    }
  }
  auto storage = registerStorage(reg);
  return cregs.try_emplace(storage, std::move(reg)).first->second;
}

Value QIRProgramBuilder::loadClassicalBit(
    const ClassicalRegister& reg, const std::variant<int64_t, Value>& index) {
  checkFinalized();
  if (profile == Profile::Base) {
    llvm::reportFatalUsageError("Arrays cannot be used in the Base Profile");
  }

  const auto& live = resolveRegister(reg, index);
  auto indexValue = resolveIntVariant(*this, getLoc(), index);
  auto elementptr =
      LLVM::GEPOp::create(*this, ptrType, ptrType, live.array, indexValue)
          .getResult();
  return LLVM::LoadOp::create(*this, ptrType, elementptr).getResult();
}

Value QIRProgramBuilder::measure(Value qubit, const int64_t index,
                                 bool record) {
  checkFinalized();

  if (profile == Profile::Adaptive && std::cmp_less(index, numResults)) {
    // Registers reserve increasing, disjoint ranges in allocation order.
    const auto* const next =
        llvm::upper_bound(cregs, index, [](int64_t slot, const auto& entry) {
          return slot < entry.second.resultOffset;
        });
    if (next != cregs.begin()) {
      const auto& reg = std::prev(next)->second;
      if (index - reg.resultOffset < std::get<int64_t>(reg.size)) {
        llvm::reportFatalUsageError("Scalar result slot belongs to a classical "
                                    "register; use measure(qubit, reg, index)");
      }
    }
  }
  auto result = getResult(index, record,
                          profile == Profile::Adaptive && !staticResults
                              ? AllocationMode::Dynamic
                              : AllocationMode::Static);

  // Create measure call
  const auto mzSig = LLVM::LLVMFunctionType::get(voidType, {ptrType, ptrType});
  auto mzDec =
      getOrCreateFunctionDeclaration(*this, *moduleOp_, QIR_MEASURE, mzSig);
  LLVM::CallOp::create(*this, mzDec, ValueRange{qubit, result});

  return result;
}

Value QIRProgramBuilder::measure(Value qubit, const ClassicalRegister& reg,
                                 const std::variant<int64_t, Value>& index) {
  checkFinalized();

  const auto& live = resolveRegister(reg, index);

  Value result;
  if (profile == Profile::Adaptive) {
    auto indexValue = resolveIntVariant(*this, getLoc(), index);
    auto elementptr =
        LLVM::GEPOp::create(*this, ptrType, ptrType, live.array, indexValue)
            .getResult();
    result = LLVM::LoadOp::create(*this, ptrType, elementptr).getResult();
  } else {
    const auto* indexValue = std::get_if<int64_t>(&index);
    if (indexValue == nullptr) {
      llvm::reportFatalUsageError(
          "Dynamic indices cannot be used in the Base Profile");
    }
    result = live.results[*indexValue];
  }

  // Create measure call
  const auto fnSig = LLVM::LLVMFunctionType::get(voidType, {ptrType, ptrType});
  auto fnDec =
      getOrCreateFunctionDeclaration(*this, *moduleOp_, QIR_MEASURE, fnSig);
  LLVM::CallOp::create(*this, fnDec, ValueRange{qubit, result});

  return result;
}

QIRProgramBuilder& QIRProgramBuilder::reset(Value qubit) {
  checkFinalized();
  if (profile == Profile::Base) {
    llvm::reportFatalUsageError("Reset operation can only be used if the "
                                "Adaptive Profile is selected.");
  }

  // Create reset call
  const auto qirSignature = LLVM::LLVMFunctionType::get(voidType, ptrType);
  auto fnDecl = getOrCreateFunctionDeclaration(*this, *moduleOp_, QIR_RESET,
                                               qirSignature);
  LLVM::CallOp::create(*this, fnDecl, ValueRange{qubit});

  return *this;
}

//===----------------------------------------------------------------------===//
// Unitary Operations
//===----------------------------------------------------------------------===//

void QIRProgramBuilder::createCallOp(ArrayRef<mqt::FloatParameter> parameters,
                                     ValueRange controls, ValueRange targets,
                                     StringRef fnName) {
  checkFinalized();

  InsertionGuard guard(*this);
  auto insertionPoint = saveInsertionPoint();

  // Insert constants in entry block
  setInsertionPoint(entryBlock->getTerminator());

  SmallVector<Value> parameterOperands;
  parameterOperands.reserve(parameters.size());
  for (const auto& parameter : parameters) {
    parameterOperands.push_back(mqt::variantToValue(
        parameter, [this](double value) { return doubleConstant(value); }));
  }
  // Restore insertion point
  restoreInsertionPoint(insertionPoint);

  emitQISCall(*this, *moduleOp_, getLoc(), parameterOperands, controls, targets,
              fnName);
}

// GPhaseOp

QIRProgramBuilder& QIRProgramBuilder::gphase(const mqt::FloatParameter& theta) {
  createCallOp({theta}, {}, {}, QIR_GPHASE);
  return *this;
}

// OneTargetZeroParameter

#define DEFINE_ONE_TARGET_ZERO_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL)           \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(Value qubit) {           \
    createCallOp({}, {}, {qubit}, getFnName##OP_NAME_BIG(0));                  \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(Value control,        \
                                                         Value target) {       \
    createCallOp({}, {control}, {target}, getFnName##OP_NAME_BIG(1));          \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(ValueRange controls, \
                                                          Value target) {      \
    createCallOp({}, controls, {target},                                       \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

DEFINE_ONE_TARGET_ZERO_PARAMETER(I, id)
DEFINE_ONE_TARGET_ZERO_PARAMETER(X, x)
DEFINE_ONE_TARGET_ZERO_PARAMETER(Y, y)
DEFINE_ONE_TARGET_ZERO_PARAMETER(Z, z)
DEFINE_ONE_TARGET_ZERO_PARAMETER(H, h)
DEFINE_ONE_TARGET_ZERO_PARAMETER(S, s)
DEFINE_ONE_TARGET_ZERO_PARAMETER(SDG, sdg)
DEFINE_ONE_TARGET_ZERO_PARAMETER(T, t)
DEFINE_ONE_TARGET_ZERO_PARAMETER(TDG, tdg)
DEFINE_ONE_TARGET_ZERO_PARAMETER(SX, sx)
DEFINE_ONE_TARGET_ZERO_PARAMETER(SXDG, sxdg)

#undef DEFINE_ONE_TARGET_ZERO_PARAMETER

// OneTargetOneParameter

#define DEFINE_ONE_TARGET_ONE_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL, PARAM)     \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(                         \
      const mqt::FloatParameter&(PARAM), Value qubit) {                        \
    createCallOp({PARAM}, {}, {qubit}, getFnName##OP_NAME_BIG(0));             \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(                      \
      const mqt::FloatParameter&(PARAM), Value control, Value target) {        \
    createCallOp({PARAM}, {control}, {target}, getFnName##OP_NAME_BIG(1));     \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(                     \
      const mqt::FloatParameter&(PARAM), ValueRange controls, Value target) {  \
    createCallOp({PARAM}, controls, {target},                                  \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

DEFINE_ONE_TARGET_ONE_PARAMETER(RX, rx, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(RY, ry, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(RZ, rz, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(P, p, theta)

#undef DEFINE_ONE_TARGET_ONE_PARAMETER

// OneTargetTwoParameter

#define DEFINE_ONE_TARGET_TWO_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL, PARAM1,    \
                                        PARAM2)                                \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(                         \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value qubit) {                                                           \
    createCallOp({PARAM1, PARAM2}, {}, {qubit}, getFnName##OP_NAME_BIG(0));    \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(                      \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value control, Value target) {                                           \
    createCallOp({PARAM1, PARAM2}, {control}, {target},                        \
                 getFnName##OP_NAME_BIG(1));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(                     \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      ValueRange controls, Value target) {                                     \
    createCallOp({PARAM1, PARAM2}, controls, {target},                         \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

DEFINE_ONE_TARGET_TWO_PARAMETER(R, r, theta, phi)
DEFINE_ONE_TARGET_TWO_PARAMETER(U2, u2, phi, lambda)

#undef DEFINE_ONE_TARGET_TWO_PARAMETER

// OneTargetThreeParameter

#define DEFINE_ONE_TARGET_THREE_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL, PARAM1,  \
                                          PARAM2, PARAM3)                      \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(                         \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value qubit) {                       \
    createCallOp({PARAM1, PARAM2, PARAM3}, {}, {qubit},                        \
                 getFnName##OP_NAME_BIG(0));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(                      \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value control, Value target) {       \
    createCallOp({PARAM1, PARAM2, PARAM3}, {control}, {target},                \
                 getFnName##OP_NAME_BIG(1));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(                     \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), ValueRange controls, Value target) { \
    createCallOp({PARAM1, PARAM2, PARAM3}, controls, {target},                 \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

DEFINE_ONE_TARGET_THREE_PARAMETER(U, u, theta, phi, lambda)

#undef DEFINE_ONE_TARGET_THREE_PARAMETER

// TwoTargetZeroParameter

#define DEFINE_TWO_TARGET_ZERO_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL)           \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(Value target0,           \
                                                      Value target1) {         \
    createCallOp({}, {}, {target0, target1}, getFnName##OP_NAME_BIG(0));       \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(                      \
      Value control, Value target0, Value target1) {                           \
    createCallOp({}, {control}, {target0, target1},                            \
                 getFnName##OP_NAME_BIG(1));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(                     \
      ValueRange controls, Value target0, Value target1) {                     \
    createCallOp({}, controls, {target0, target1},                             \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

// NOLINTNEXTLINE(bugprone-exception-escape)
DEFINE_TWO_TARGET_ZERO_PARAMETER(SWAP, swap)
DEFINE_TWO_TARGET_ZERO_PARAMETER(ISWAP, iswap)
DEFINE_TWO_TARGET_ZERO_PARAMETER(DCX, dcx)
DEFINE_TWO_TARGET_ZERO_PARAMETER(ECR, ecr)

#undef DEFINE_TWO_TARGET_ZERO_PARAMETER

// TwoTargetOneParameter

#define DEFINE_TWO_TARGET_ONE_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL, PARAM)     \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(                         \
      const mqt::FloatParameter&(PARAM), Value target0, Value target1) {       \
    createCallOp({PARAM}, {}, {target0, target1}, getFnName##OP_NAME_BIG(0));  \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(                      \
      const mqt::FloatParameter&(PARAM), Value control, Value target0,         \
      Value target1) {                                                         \
    createCallOp({PARAM}, {control}, {target0, target1},                       \
                 getFnName##OP_NAME_BIG(1));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(                     \
      const mqt::FloatParameter&(PARAM), ValueRange controls, Value target0,   \
      Value target1) {                                                         \
    createCallOp({PARAM}, controls, {target0, target1},                        \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

DEFINE_TWO_TARGET_ONE_PARAMETER(RXX, rxx, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RYY, ryy, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RZX, rzx, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RZZ, rzz, theta)

#undef DEFINE_TWO_TARGET_ONE_PARAMETER

// TwoTargetTwoParameter

#define DEFINE_TWO_TARGET_TWO_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL, PARAM1,    \
                                        PARAM2)                                \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(                         \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value target0, Value target1) {                                          \
    createCallOp({PARAM1, PARAM2}, {}, {target0, target1},                     \
                 getFnName##OP_NAME_BIG(0));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(                      \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value control, Value target0, Value target1) {                           \
    createCallOp({PARAM1, PARAM2}, {control}, {target0, target1},              \
                 getFnName##OP_NAME_BIG(1));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(                     \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      ValueRange controls, Value target0, Value target1) {                     \
    createCallOp({PARAM1, PARAM2}, controls, {target0, target1},               \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

DEFINE_TWO_TARGET_TWO_PARAMETER(XXPLUSYY, xx_plus_yy, theta, beta)
DEFINE_TWO_TARGET_TWO_PARAMETER(XXMINUSYY, xx_minus_yy, theta, beta)

#undef DEFINE_TWO_TARGET_TWO_PARAMETER

// ThreeTargetZeroParameter

#define DEFINE_THREE_TARGET_ZERO_PARAMETER(OP_NAME_BIG, OP_NAME_SMALL)         \
  QIRProgramBuilder& QIRProgramBuilder::OP_NAME_SMALL(                         \
      Value target0, Value target1, Value target2) {                           \
    createCallOp({}, {}, {target0, target1, target2},                          \
                 getFnName##OP_NAME_BIG(0));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::c##OP_NAME_SMALL(                      \
      Value control, Value target0, Value target1, Value target2) {            \
    createCallOp({}, {control}, {target0, target1, target2},                   \
                 getFnName##OP_NAME_BIG(1));                                   \
    return *this;                                                              \
  }                                                                            \
  QIRProgramBuilder& QIRProgramBuilder::mc##OP_NAME_SMALL(                     \
      ValueRange controls, Value target0, Value target1, Value target2) {      \
    createCallOp({}, controls, {target0, target1, target2},                    \
                 getFnName##OP_NAME_BIG(controls.size()));                     \
    return *this;                                                              \
  }

DEFINE_THREE_TARGET_ZERO_PARAMETER(RCCX, rccx)

#undef DEFINE_THREE_TARGET_ZERO_PARAMETER

//===----------------------------------------------------------------------===//
// SCF Operations
//===----------------------------------------------------------------------===//

QIRProgramBuilder&
QIRProgramBuilder::scfFor(const std::variant<int64_t, Value>& lowerbound,
                          const std::variant<int64_t, Value>& upperbound,
                          const std::variant<int64_t, Value>& step,
                          const function_ref<void(Value)>& body) {
  checkFinalized();
  if (profile == Profile::Base) {
    llvm::reportFatalUsageError("For operation can only be used if the "
                                "Adaptive Profile is selected.");
  }

  auto loc = getLoc();
  auto lb = resolveIntVariant(*this, loc, lowerbound);
  auto ub = resolveIntVariant(*this, loc, upperbound);
  auto stepSize = resolveIntVariant(*this, loc, step);
  auto i64Type = getI64Type();
  auto* currentBlock = getInsertionBlock();

  // Create the blocks
  auto* conditionBlock =
      createBlock(currentBlock->getParent(),
                  std::next(Region::iterator(currentBlock)), {i64Type}, {loc});
  auto* loopBlock = createBlock(conditionBlock->getParent(),
                                std::next(Region::iterator(conditionBlock)));
  auto* nextBlock = createBlock(loopBlock->getParent(),
                                std::next(Region::iterator(loopBlock)));

  // Move the current terminator to the next block if it exists
  if (currentBlock->mightHaveTerminator()) {
    auto* currentTerminator = currentBlock->getTerminator();
    currentTerminator->moveBefore(nextBlock, nextBlock->end());
  }

  // Add jump to condition block
  setInsertionPointToEnd(currentBlock);
  LLVM::BrOp::create(*this, lb, conditionBlock);

  // Add conditional jump to loop block or next block
  setInsertionPointToEnd(conditionBlock);
  auto cmp = LLVM::ICmpOp::create(*this, LLVM::ICmpPredicate::slt,
                                  conditionBlock->getArgument(0), ub);
  LLVM::CondBrOp::create(*this, cmp.getResult(), loopBlock, nextBlock);

  // Build loop body
  setInsertionPointToStart(loopBlock);
  body(conditionBlock->getArgument(0));

  // Update loop condition and jump back to the condition block
  auto addOp = LLVM::AddOp::create(*this, i64Type,
                                   conditionBlock->getArgument(0), stepSize);
  LLVM::BrOp::create(*this, addOp.getResult(), conditionBlock);

  // Set insertionpoint to next block
  setInsertionPointToStart(nextBlock);
  return *this;
}

QIRProgramBuilder&
QIRProgramBuilder::scfIf(const std::variant<bool, Value>& cond,
                         const function_ref<void()>& thenBody,
                         const function_ref<void()>& elseBody) {
  checkFinalized();
  if (profile == Profile::Base) {
    llvm::reportFatalUsageError("If operation can only be used if the "
                                "Adaptive Profile is selected.");
  }

  auto* currentBlock = getInsertionBlock();

  // Create the blocks
  auto* thenBlock = createBlock(currentBlock->getParent(),
                                std::next(Region::iterator(currentBlock)));
  auto* nextBlock = createBlock(thenBlock->getParent(),
                                std::next(Region::iterator(thenBlock)));

  // Move the current terminator to the next block if it exists
  if (currentBlock->mightHaveTerminator()) {
    auto* currentTerminator = currentBlock->getTerminator();
    currentTerminator->moveBefore(nextBlock, nextBlock->end());
  }
  // Build the then body
  setInsertionPointToStart(thenBlock);
  thenBody();
  LLVM::BrOp::create(*this, nextBlock);

  // Optionally build the else body
  Block* elseBlock = nullptr;
  if (elseBody) {
    elseBlock = createBlock(thenBlock->getParent(),
                            std::next(Region::iterator(thenBlock)));
    setInsertionPointToStart(elseBlock);
    elseBody();
    LLVM::BrOp::create(*this, nextBlock);
  }

  // Add read result operation to the current block and add conditional jump
  setInsertionPointToEnd(currentBlock);

  Value branchCondition;
  if (std::holds_alternative<bool>(cond)) {
    branchCondition = LLVM::ConstantOp::create(*this, getI1Type(),
                                               std::get<bool>(cond) ? 1 : 0)
                          .getResult();
  } else {
    if (auto conditionValue = std::get<Value>(cond);
        conditionValue.getType() != ptrType) {
      llvm::reportFatalUsageError("Condition value must be llvm.ptr type");
    }

    const auto fnSig = LLVM::LLVMFunctionType::get(getI1Type(), {ptrType});
    auto fnDec = getOrCreateFunctionDeclaration(*this, *moduleOp_,
                                                QIR_READ_RESULT, fnSig);
    auto readOp = LLVM::CallOp::create(*this, fnDec, std::get<Value>(cond));
    branchCondition = readOp.getResult();
  }

  LLVM::CondBrOp::create(*this, branchCondition, thenBlock,
                         elseBody ? elseBlock : nextBlock);

  // Set insertionpoint to next block
  setInsertionPointToStart(nextBlock);

  return *this;
}
QIRProgramBuilder&
QIRProgramBuilder::scfWhile(const function_ref<Value()>& beforeBody,
                            const function_ref<void()>& afterBody) {
  checkFinalized();
  if (profile == Profile::Base) {
    llvm::reportFatalUsageError("While operation can only be used if the "
                                "Adaptive Profile is selected.");
  }

  auto* currentBlock = getInsertionBlock();
  // Build the blocks
  auto* beforeBlock = createBlock(currentBlock->getParent(),
                                  std::next(Region::iterator(currentBlock)));
  // Only create afterBlock if afterBody is provided
  Block* afterBlock =
      afterBody ? createBlock(beforeBlock->getParent(),
                              std::next(Region::iterator(beforeBlock)))
                : nullptr;
  auto* nextBlock = (afterBlock != nullptr)
                        ? createBlock(afterBlock->getParent(),
                                      std::next(Region::iterator(afterBlock)))
                        : createBlock(beforeBlock->getParent(),
                                      std::next(Region::iterator(beforeBlock)));
  // Move the current terminator to the next block if it exists
  if (currentBlock->mightHaveTerminator()) {
    auto* currentTerminator = currentBlock->getTerminator();
    currentTerminator->moveBefore(nextBlock, nextBlock->end());
  }

  setInsertionPointToEnd(currentBlock);
  LLVM::BrOp::create(*this, beforeBlock);

  // Build the before body and the conditional jump
  setInsertionPointToStart(beforeBlock);
  auto condition = beforeBody();

  if (condition.getType() != ptrType) {
    llvm::reportFatalUsageError("Before region must return a llvm.ptr type");
  }
  const auto fnSig = LLVM::LLVMFunctionType::get(getI1Type(), {ptrType});
  auto fnDec =
      getOrCreateFunctionDeclaration(*this, *moduleOp_, QIR_READ_RESULT, fnSig);
  auto readOp = LLVM::CallOp::create(*this, fnDec, condition);

  // Build the after body if it exists
  if (afterBody) {
    LLVM::CondBrOp::create(*this, readOp.getResult(), afterBlock, nextBlock);
    setInsertionPointToStart(afterBlock);
    afterBody();
    LLVM::BrOp::create(*this, beforeBlock);
  } else {
    LLVM::CondBrOp::create(*this, readOp.getResult(), beforeBlock, nextBlock);
  }

  // Set the insertion point to the next block
  setInsertionPointToStart(nextBlock);
  return *this;
}

//===----------------------------------------------------------------------===//
// Finalization
//===----------------------------------------------------------------------===//

void QIRProgramBuilder::checkFinalized() const {
  if (!moduleOp_) {
    llvm::reportFatalUsageError(
        "QIRProgramBuilder instance has been finalized or moved from");
  }
}

void QIRProgramBuilder::ensureAllocationMode(
    const AllocationMode requestedMode) {
  if (requestedMode == AllocationMode::Dynamic &&
      getInsertionBlock() != entryBlock && getInsertionBlock() != bodyBlock) {
    llvm::reportFatalUsageError(
        "Allocate dynamic qubits before building control flow");
  }
  if (allocationMode != AllocationMode::Unset &&
      allocationMode != requestedMode) {
    llvm::reportFatalUsageError(
        "Cannot mix static and dynamic qubit allocation modes");
  }
  allocationMode = requestedMode;
}

void QIRProgramBuilder::ensureResultAllocationMode(
    AllocationMode requestedMode) {
  if (resultAllocationMode != AllocationMode::Unset &&
      resultAllocationMode != requestedMode) {
    llvm::reportFatalUsageError("Cannot mix static and dynamic result "
                                "allocation modes in QIRProgramBuilder");
  }
  resultAllocationMode = requestedMode;
}

void QIRProgramBuilder::generateOutputRecording() {
  InsertionGuard guard(*this);
  setInsertionPoint(outputBlock->getTerminator());
  SmallVector<OutputRecord> outputs;
  for (const auto& [storage, reg] : cregs) {
    if (reg.record) {
      outputs.push_back({.label = reg.label, .value = &reg});
    }
  }
  SmallVector<int64_t> indices;
  for (const auto& [index, result] : scalarResults) {
    if (result.record) {
      indices.push_back(index);
    }
  }
  llvm::sort(indices);
  for (auto index : indices) {
    outputs.push_back({
        .label = "__unnamed__" + std::to_string(index),
        .value = scalarResults.at(index).pointer,
    });
  }
  emitOutputRecording(*this, *moduleOp_, outputs);
}

OwningOpRef<ModuleOp> QIRProgramBuilder::finalize() {
  checkFinalized();

  auto exitCode = intConstant(0);
  return finalize(exitCode);
}

OwningOpRef<ModuleOp> QIRProgramBuilder::finalize(Value returnValue) {
  checkFinalized();
  if (!returnValue || !returnValue.getType().isSignlessInteger(64)) {
    moduleOp_->emitError("QIR entry points must return an i64 exit code");
    clearInsertionPoint();
    moduleOp_ = {};
    return {};
  }
  const bool isAdaptive = (profile == Profile::Adaptive);

  // Release owned qubits at the finalization point, before leaving the body.
  if (isAdaptive) {
    if (!qubitPtrs.empty()) {
      auto sig = LLVM::LLVMFunctionType::get(voidType, {ptrType});
      auto dec = getOrCreateFunctionDeclaration(*this, *moduleOp_,
                                                QIR_QUBIT_RELEASE, sig);
      for (auto qubit : qubitPtrs) {
        LLVM::CallOp::create(*this, dec, ValueRange{qubit});
      }
    }

    if (!qubitArrays.empty()) {
      auto sig = LLVM::LLVMFunctionType::get(voidType, {getI64Type(), ptrType});
      auto dec = getOrCreateFunctionDeclaration(*this, *moduleOp_,
                                                QIR_QUBIT_ARRAY_RELEASE, sig);
      for (auto array : qubitArrays) {
        auto size = array.getDefiningOp<LLVM::AllocaOp>().getArraySize();
        LLVM::CallOp::create(*this, dec, ValueRange{size, array});
      }
    }
  }

  auto beforeOutput = saveInsertionPoint();
  setInsertionPointToEnd(outputBlock);
  LLVM::ReturnOp::create(*this, returnValue);
  setInsertionPoint(outputBlock->getTerminator());

  // Generate output recording in output block
  generateOutputRecording();

  if (resultAllocationMode == AllocationMode::Dynamic) {
    // Output calls read their handles. All other results can be released
    // before entering the output block.
    const auto setReleasePoint = [&](bool recorded) {
      if (recorded) {
        setInsertionPoint(outputBlock->getTerminator());
      } else {
        restoreInsertionPoint(beforeOutput);
      }
    };
    if (!dynamicResultIndices.empty()) {
      auto sig = LLVM::LLVMFunctionType::get(voidType, {ptrType});
      auto dec = getOrCreateFunctionDeclaration(*this, *moduleOp_,
                                                QIR_RESULT_RELEASE, sig);
      for (auto index : dynamicResultIndices) {
        const auto& result = scalarResults.at(index);
        setReleasePoint(result.record);
        LLVM::CallOp::create(*this, dec, result.pointer);
      }
    }

    if (!cregs.empty()) {
      auto sig = LLVM::LLVMFunctionType::get(voidType, {getI64Type(), ptrType});
      auto dec = getOrCreateFunctionDeclaration(*this, *moduleOp_,
                                                QIR_RESULT_ARRAY_RELEASE, sig);
      for (const auto& [storage, reg] : cregs) {
        auto size = reg.array.getDefiningOp<LLVM::AllocaOp>().getArraySize();
        setReleasePoint(reg.record);
        LLVM::CallOp::create(*this, dec, ValueRange{size, reg.array});
      }
    }
  }

  // Attach attributes
  auto moduleOp = std::move(moduleOp_);
  clearInsertionPoint();
  if (!isAdaptive &&
      failed(moveTerminalMeasurements(*bodyBlock, *measurementsBlock))) {
    return {};
  }
  if (failed(runWithPassManager(
          *moduleOp,
          [&](OpPassManager& pm) {
            pm.addPass(qir::createQIRSetAttributesAndMetadata({profile}));
          },
          "Failed to attach attributes"))) {
    return {};
  }
  return moduleOp;
}

OwningOpRef<ModuleOp> QIRProgramBuilder::build(
    MLIRContext* context,
    const function_ref<Value(QIRProgramBuilder&)>& buildFunc, Profile profile,
    bool staticResults) {
  QIRProgramBuilder builder(context);
  builder.profile = profile;
  builder.staticResults = staticResults;
  builder.initialize();
  auto result = buildFunc(builder);
  return builder.finalize(result);
}

} // namespace mlir::qir
