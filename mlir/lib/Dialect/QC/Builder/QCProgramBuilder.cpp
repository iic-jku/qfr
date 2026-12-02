/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/CFGToSCF.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

using namespace mlir::mqt;

namespace mlir::qc {

QCProgramBuilder::LoopBuilder::LoopBuilder(QCProgramBuilder& builder,
                                           ValueRange initialState, Value step)
    : builder_(builder), location_(builder.getLoc()), step_(step) {
  regionOp_ = scf::ExecuteRegionOp::create(builder_, location_,
                                           initialState.getTypes());
  auto& region = regionOp_.getRegion();
  auto* entry = builder_.createBlock(&region);
  SmallVector<Location> locations(initialState.size(), location_);
  header_ =
      builder_.createBlock(&region, {}, initialState.getTypes(), locations);
  SmallVector<Type> decisionTypes{builder_.getI1Type()};
  llvm::append_range(decisionTypes, initialState.getTypes());
  decision_ = builder_.createBlock(
      &region, {}, decisionTypes,
      SmallVector<Location>(decisionTypes.size(), location_));
  exit_ = builder_.createBlock(&region, {}, initialState.getTypes(), locations);
  builder_.setInsertionPointToEnd(entry);
  cf::BranchOp::create(builder_, location_, header_, initialState);
  builder_.setInsertionPointToEnd(header_);
}

ValueRange QCProgramBuilder::LoopBuilder::arguments() {
  return header_->getArguments();
}

void QCProgramBuilder::LoopBuilder::enterBody(Value condition,
                                              ValueRange state) {
  auto* current = builder_.getInsertionBlock();
  auto* body = builder_.createBlock(&regionOp_.getRegion());
  builder_.setInsertionPointToEnd(current);
  if (matchPattern(condition, m_One())) {
    cf::BranchOp::create(builder_, location_, body);
  } else {
    SmallVector<Value> exitValues{
        arith::ConstantIntOp::create(builder_, location_, 0, 1),
    };
    llvm::append_range(exitValues, state);
    cf::CondBranchOp::create(builder_, location_, condition, body, ValueRange{},
                             decision_, exitValues);
  }
  builder_.setInsertionPointToEnd(body);
}

void QCProgramBuilder::LoopBuilder::branch(bool continuing, ValueRange state) {
  SmallVector<Value> values{
      arith::ConstantIntOp::create(builder_, location_, continuing ? 1 : 0, 1),
  };
  llvm::append_range(values, state);
  cf::BranchOp::create(builder_, location_, decision_, values);
}

FailureOr<SmallVector<Value>> QCProgramBuilder::LoopBuilder::finish() {
  builder_.setInsertionPointToEnd(decision_);
  auto continuing = decision_->getArgument(0);
  SmallVector<Value> state(decision_->getArguments().drop_front());
  if (step_) {
    auto next =
        arith::AddIOp::create(builder_, location_, state.front(), step_);
    state.front() = arith::SelectOp::create(builder_, location_, continuing,
                                            next, state.front());
  }
  cf::CondBranchOp::create(builder_, location_, continuing, header_, state,
                           exit_, state);
  builder_.setInsertionPointToEnd(exit_);
  scf::YieldOp::create(builder_, location_, exit_->getArguments());
  IRRewriter rewriter(builder_.getContext());
  std::ignore = eraseUnreachableBlocks(rewriter, regionOp_->getRegions());
  DominanceInfo dominance;
  ControlFlowToSCFTransformation transformation;
  if (failed(transformCFGToSCF(regionOp_.getRegion(), transformation,
                               dominance))) {
    return regionOp_.emitError("cannot structure loop control flow");
  }
  RewritePatternSet patterns(builder_.getContext());
  scf::WhileOp::getCanonicalizationPatterns(patterns, builder_.getContext());
  scf::IfOp::getCanonicalizationPatterns(patterns, builder_.getContext());
  arith::SelectOp::getCanonicalizationPatterns(patterns, builder_.getContext());
  arith::TruncIOp::getCanonicalizationPatterns(patterns, builder_.getContext());
  SmallVector<Operation*> operations;
  // The greedy worklist is LIFO: simplify children before their parents.
  regionOp_.getRegion().walk<WalkOrder::PreOrder>(
      [&](Operation* op) { operations.push_back(op); });
  if (failed(applyOpPatternsGreedily(operations, std::move(patterns)))) {
    return regionOp_.emitError("cannot canonicalize loop control flow");
  }
  std::ignore = runRegionDCE(rewriter, regionOp_->getRegions());
  auto& block = regionOp_.getRegion().front();
  auto terminator = cast<scf::YieldOp>(block.getTerminator());
  SmallVector<Value> results(terminator.getResults());
  rewriter.inlineBlockBefore(&block, regionOp_);
  rewriter.eraseOp(terminator);
  builder_.setInsertionPointAfter(regionOp_);
  rewriter.eraseOp(regionOp_);
  return results;
}

QCProgramBuilder::QCProgramBuilder(MLIRContext* context)
    : ImplicitLocOpBuilder(
          FileLineColLoc::get(context, "<qc-program-builder>", 1, 1), context),
      moduleOp_(ModuleOp::create(*this)) {
  getContext()->loadDialect<cbit::CBitDialect, mqt::MQTDialect, QCDialect>();
}

void QCProgramBuilder::initialize() {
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

func::FuncOp QCProgramBuilder::createFunction(
    const StringRef name, const TypeRange argumentTypes,
    const function_ref<SmallVector<Value>(ValueRange)> body) {
  checkFinalized();
  auto moduleOp = *moduleOp_;
  auto mainFunc = mqt::getEntryPoint(moduleOp);
  if (!mainFunc) {
    llvm::reportFatalUsageError(
        "QCProgramBuilder must be initialized before creating a function");
  }
  if (SymbolTable::lookupSymbolIn(moduleOp, name) != nullptr) {
    llvm::reportFatalUsageError("Function name is already defined");
  }

  const InsertionGuard insertionGuard(*this);
  auto savedAllocatedQubits = std::move(allocatedQubits);
  auto savedAllocatedQregs = std::move(allocatedQregs);
  auto savedStaticQubits = std::move(staticQubits);
  auto stateGuard = llvm::scope_exit([&] {
    allocatedQubits = std::move(savedAllocatedQubits);
    allocatedQregs = std::move(savedAllocatedQregs);
    staticQubits = std::move(savedStaticQubits);
  });
  allocatedQubits = {};
  allocatedQregs.clear();
  staticQubits.clear();

  setInsertionPoint(mainFunc);
  auto function = func::FuncOp::create(
      *this, name, getFunctionType(argumentTypes, TypeRange{}));
  function.setPrivate();
  auto* block = function.addEntryBlock();
  setInsertionPointToStart(block);

  SmallVector<Value> results = body(block->getArguments());
  if (block->mightHaveTerminator()) {
    llvm::reportFatalUsageError(
        "Function callback must not create a terminator");
  }

  const auto isQuantum = [](Value result) {
    return isa<QubitType>(getElementTypeOrSelf(result.getType()));
  };
  if (llvm::any_of(results, [&](Value result) {
        return isa<BlockArgument>(result) && isQuantum(result);
      })) {
    llvm::reportFatalUsageError("QC functions must not return borrowed qubits");
  }
  deallocateRemainingQubits();
  for (Value qreg : allocatedQregs) {
    memref::DeallocOp::create(*this, qreg);
  }

  function.setType(
      getFunctionType(argumentTypes, ValueRange(results).getTypes()));
  func::ReturnOp::create(*this, results);
  if (llvm::any_of(results, isQuantum) &&
      failed(verifyQuantumReleaseOrder(function))) {
    llvm::reportFatalUsageError("QC functions must not return released qubits");
  }
  return function;
}

func::FuncOp QCProgramBuilder::createUnitaryFunction(
    const StringRef name, const TypeRange argumentTypes,
    const function_ref<void(ValueRange)> body) {
  auto function =
      createFunction(name, argumentTypes, [&](ValueRange arguments) {
        body(arguments);
        return SmallVector<Value>{};
      });
  mqt::setUnitaryFunction(function);
  return function;
}

SmallVector<Value> QCProgramBuilder::call(func::FuncOp callee,
                                          ValueRange operands) {
  checkFinalized();
  if (callee->getParentOp() != moduleOp_->getOperation() ||
      callee.getArgumentTypes() != operands.getTypes()) {
    llvm::reportFatalUsageError(
        "Call operands must match a function in the current module");
  }
  if (mqt::isUnitaryFunction(callee)) {
    CallOp::create(*this,
                   FlatSymbolRefAttr::get(getContext(), callee.getName()),
                   operands);
    return {};
  }
  auto callOp = func::CallOp::create(*this, callee, operands);
  return SmallVector<Value>(callOp.getResults());
}

Value QCProgramBuilder::boolConstant(const bool value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getBoolAttr(value)).getResult();
}

Value QCProgramBuilder::intConstant(const int64_t value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getI64IntegerAttr(value)).getResult();
}

Value QCProgramBuilder::floatConstant(const double value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getF64FloatAttr(value)).getResult();
}

Value QCProgramBuilder::indexConstant(const int64_t value) {
  checkFinalized();
  return arith::ConstantIndexOp::create(*this, value).getResult();
}

Value QCProgramBuilder::QubitRegister::operator[](const size_t index) const {
  if (index >= qubits.size()) {
    llvm::reportFatalUsageError("Qubit index out of bounds");
  }
  return qubits[index];
}

Value QCProgramBuilder::allocQubit() {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Dynamic);

  // Create the AllocOp without register metadata
  auto allocOp = AllocOp::create(*this);
  auto qubit = allocOp.getResult();

  // Track the allocated qubit for automatic deallocation
  allocatedQubits.order.push_back(qubit);
  allocatedQubits.live.insert(qubit);

  return qubit;
}

Value QCProgramBuilder::staticQubit(const uint64_t index) {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Static);

  if (const auto it = staticQubits.find(index); it != staticQubits.end()) {
    return it->second;
  }

  OpBuilder::InsertionGuard guard(*this);
  Operation* parent = getInsertionBlock()->getParentOp();
  auto function = dyn_cast<func::FuncOp>(parent);
  if (!function) {
    function = parent->getParentOfType<func::FuncOp>();
  }
  if (!function) {
    llvm::reportFatalInternalError("Static qubit has no enclosing function");
  }
  setInsertionPointToStart(&function.getBody().front());
  auto qubit = StaticOp::create(*this, index).getQubit();
  staticQubits.try_emplace(index, qubit);
  return qubit;
}

QCProgramBuilder::QubitRegister
QCProgramBuilder::allocQubitRegister(const int64_t size, const StringRef name) {
  auto memref = allocQubitRegisterStorage(size, name);

  SmallVector<Value> qubits;
  qubits.reserve(size);
  for (int64_t i = 0; i < size; ++i) {
    auto index = arith::ConstantIndexOp::create(*this, i);
    qubits.emplace_back(loadQubit(memref, index));
  }

  return {.value = memref, .qubits = std::move(qubits)};
}

Value QCProgramBuilder::allocQubitRegisterStorage(const int64_t size,
                                                  const StringRef name) {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Dynamic);

  if (size <= 0) {
    llvm::reportFatalUsageError("Size must be positive");
  }
  auto memrefType = MemRefType::get({size}, QubitType::get(getContext()));
  auto alloc = memref::AllocOp::create(*this, memrefType);
  if (!name.empty()) {
    getContext()
        ->getLoadedDialect<mqt::MQTDialect>()
        ->getRegisterNameAttrHelper()
        .setAttr(alloc, getStringAttr(name));
  }
  auto memref = alloc.getResult();
  allocatedQregs.insert(memref);
  return memref;
}

Value QCProgramBuilder::loadQubit(Value memref, Value index) {
  checkFinalized();
  return memref::LoadOp::create(*this, memref, index).getResult();
}

Value QCProgramBuilder::allocClassicalBitRegister(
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

Value QCProgramBuilder::loadClassicalBit(
    Value reg, const std::variant<int64_t, Value>& index) {
  checkFinalized();
  cbit::validateStaticRegisterIndex(reg, index);
  auto indexValue = variantToValue(*this, getLoc(), index);
  return cbit::LoadOp::create(*this, getI1Type(), reg, indexValue).getResult();
}

void QCProgramBuilder::storeClassicalBit(
    Value value, Value reg, const std::variant<int64_t, Value>& index) {
  checkFinalized();
  cbit::validateStaticRegisterIndex(reg, index);
  auto indexValue = variantToValue(*this, getLoc(), index);
  cbit::StoreOp::create(*this, value, reg, indexValue);
}

//===----------------------------------------------------------------------===//
// Measurement and Reset
//===----------------------------------------------------------------------===//

Value QCProgramBuilder::measure(Value qubit) {
  checkFinalized();
  auto measureOp = MeasureOp::create(*this, qubit);
  return measureOp.getResult();
}

Value QCProgramBuilder::measure(Value qubit, Value reg,
                                const std::variant<int64_t, Value>& index) {
  checkFinalized();
  auto measureOp = MeasureOp::create(*this, qubit);
  auto result = measureOp.getResult();
  storeClassicalBit(result, reg, index);
  return result;
}

QCProgramBuilder& QCProgramBuilder::measureQubitRegister(Value qubits,
                                                         Value bits,
                                                         const int64_t size) {
  return scfFor(0, size, 1, [&](Value index) {
    measure(loadQubit(qubits, index), bits, index);
  });
}

QCProgramBuilder& QCProgramBuilder::reset(Value qubit) {
  checkFinalized();
  ResetOp::create(*this, qubit);
  return *this;
}

//===----------------------------------------------------------------------===//
// Unitary Operations
//===----------------------------------------------------------------------===//

// ZeroTargetOneParameter

#define DEFINE_ZERO_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)             \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(                                 \
      const mqt::FloatParameter&(PARAM)) {                                     \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, PARAM);                                            \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(                              \
      const mqt::FloatParameter&(PARAM), Value control) {                      \
    return mc##OP_NAME(PARAM, {control});                                      \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      const mqt::FloatParameter&(PARAM), ValueRange controls) {                \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    ctrl(controls, ValueRange{},                                               \
         [&](ValueRange /*targets*/) { OP_CLASS::create(*this, param); });     \
    return *this;                                                              \
  }

DEFINE_ZERO_TARGET_ONE_PARAMETER(GPhaseOp, gphase, theta)

#undef DEFINE_ZERO_TARGET_ONE_PARAMETER

// OneTargetZeroParameter

#define DEFINE_ONE_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                    \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(Value qubit) {                   \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit);                                            \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(Value control,                \
                                                 Value target) {               \
    return mc##OP_NAME({control}, target);                                     \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(ValueRange controls,         \
                                                  Value target) {              \
    ctrl(controls, target,                                                     \
         [&](Value targetArg) { OP_CLASS::create(*this, targetArg); });        \
    return *this;                                                              \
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
  QCProgramBuilder& QCProgramBuilder::OP_NAME(                                 \
      const mqt::FloatParameter&(PARAM), Value qubit) {                        \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit, PARAM);                                     \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(                              \
      const mqt::FloatParameter&(PARAM), Value control, Value target) {        \
    return mc##OP_NAME(PARAM, {control}, target);                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      const mqt::FloatParameter&(PARAM), ValueRange controls, Value target) {  \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    ctrl(controls, target,                                                     \
         [&](Value targetArg) { OP_CLASS::create(*this, targetArg, param); }); \
    return *this;                                                              \
  }

DEFINE_ONE_TARGET_ONE_PARAMETER(RXOp, rx, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(RYOp, ry, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(RZOp, rz, theta)
DEFINE_ONE_TARGET_ONE_PARAMETER(POp, p, theta)

#undef DEFINE_ONE_TARGET_ONE_PARAMETER

// OneTargetTwoParameter

#define DEFINE_ONE_TARGET_TWO_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2)     \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(                                 \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value qubit) {                                                           \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit, PARAM1, PARAM2);                            \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(                              \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value control, Value target) {                                           \
    return mc##OP_NAME(PARAM1, PARAM2, {control}, target);                     \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      ValueRange controls, Value target) {                                     \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    ctrl(controls, target, [&](Value targetArg) {                              \
      OP_CLASS::create(*this, targetArg, param1, param2);                      \
    });                                                                        \
    return *this;                                                              \
  }

DEFINE_ONE_TARGET_TWO_PARAMETER(ROp, r, theta, phi)
DEFINE_ONE_TARGET_TWO_PARAMETER(U2Op, u2, phi, lambda)

#undef DEFINE_ONE_TARGET_TWO_PARAMETER

// OneTargetThreeParameter

#define DEFINE_ONE_TARGET_THREE_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2,   \
                                          PARAM3)                              \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(                                 \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value qubit) {                       \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit, PARAM1, PARAM2, PARAM3);                    \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(                              \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), Value control, Value target) {       \
    return mc##OP_NAME(PARAM1, PARAM2, PARAM3, {control}, target);             \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      const mqt::FloatParameter&(PARAM3), ValueRange controls, Value target) { \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    auto param3 = variantToValue(*this, getLoc(), PARAM3);                     \
    ctrl(controls, target, [&](Value targetArg) {                              \
      OP_CLASS::create(*this, targetArg, param1, param2, param3);              \
    });                                                                        \
    return *this;                                                              \
  }

DEFINE_ONE_TARGET_THREE_PARAMETER(UOp, u, theta, phi, lambda)

#undef DEFINE_ONE_TARGET_THREE_PARAMETER

// TwoTargetZeroParameter

#define DEFINE_TWO_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                    \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(Value qubit0, Value qubit1) {    \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit0, qubit1);                                   \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(Value control, Value qubit0,  \
                                                 Value qubit1) {               \
    return mc##OP_NAME({control}, qubit0, qubit1);                             \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      ValueRange controls, Value qubit0, Value qubit1) {                       \
    ctrl(controls, ValueRange{qubit0, qubit1}, [&](ValueRange targets) {       \
      OP_CLASS::create(*this, targets[0], targets[1]);                         \
    });                                                                        \
    return *this;                                                              \
  }

DEFINE_TWO_TARGET_ZERO_PARAMETER(SWAPOp, swap)
DEFINE_TWO_TARGET_ZERO_PARAMETER(iSWAPOp, iswap)
DEFINE_TWO_TARGET_ZERO_PARAMETER(DCXOp, dcx)
DEFINE_TWO_TARGET_ZERO_PARAMETER(ECROp, ecr)

#undef DEFINE_TWO_TARGET_ZERO_PARAMETER

// TwoTargetOneParameter

#define DEFINE_TWO_TARGET_ONE_PARAMETER(OP_CLASS, OP_NAME, PARAM)              \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(                                 \
      const mqt::FloatParameter&(PARAM), Value qubit0, Value qubit1) {         \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit0, qubit1, PARAM);                            \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(                              \
      const mqt::FloatParameter&(PARAM), Value control, Value qubit0,          \
      Value qubit1) {                                                          \
    return mc##OP_NAME(PARAM, {control}, qubit0, qubit1);                      \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      const mqt::FloatParameter&(PARAM), ValueRange controls, Value qubit0,    \
      Value qubit1) {                                                          \
    auto param = variantToValue(*this, getLoc(), PARAM);                       \
    ctrl(controls, ValueRange{qubit0, qubit1}, [&](ValueRange targets) {       \
      OP_CLASS::create(*this, targets[0], targets[1], param);                  \
    });                                                                        \
    return *this;                                                              \
  }

DEFINE_TWO_TARGET_ONE_PARAMETER(RXXOp, rxx, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RYYOp, ryy, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RZXOp, rzx, theta)
DEFINE_TWO_TARGET_ONE_PARAMETER(RZZOp, rzz, theta)

#undef DEFINE_TWO_TARGET_ONE_PARAMETER

// TwoTargetTwoParameter

#define DEFINE_TWO_TARGET_TWO_PARAMETER(OP_CLASS, OP_NAME, PARAM1, PARAM2)     \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(                                 \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value qubit0, Value qubit1) {                                            \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit0, qubit1, PARAM1, PARAM2);                   \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(                              \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      Value control, Value qubit0, Value qubit1) {                             \
    return mc##OP_NAME(PARAM1, PARAM2, {control}, qubit0, qubit1);             \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      const mqt::FloatParameter&(PARAM1), const mqt::FloatParameter&(PARAM2),  \
      ValueRange controls, Value qubit0, Value qubit1) {                       \
    auto param1 = variantToValue(*this, getLoc(), PARAM1);                     \
    auto param2 = variantToValue(*this, getLoc(), PARAM2);                     \
    ctrl(controls, ValueRange{qubit0, qubit1}, [&](ValueRange targets) {       \
      OP_CLASS::create(*this, targets[0], targets[1], param1, param2);         \
    });                                                                        \
    return *this;                                                              \
  }

DEFINE_TWO_TARGET_TWO_PARAMETER(XXPlusYYOp, xx_plus_yy, theta, beta)
DEFINE_TWO_TARGET_TWO_PARAMETER(XXMinusYYOp, xx_minus_yy, theta, beta)

#undef DEFINE_TWO_TARGET_TWO_PARAMETER

// ThreeTargetZeroParameter

#define DEFINE_THREE_TARGET_ZERO_PARAMETER(OP_CLASS, OP_NAME)                  \
  QCProgramBuilder& QCProgramBuilder::OP_NAME(Value qubit0, Value qubit1,      \
                                              Value qubit2) {                  \
    checkFinalized();                                                          \
    OP_CLASS::create(*this, qubit0, qubit1, qubit2);                           \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##OP_NAME(Value control, Value qubit0,  \
                                                 Value qubit1, Value qubit2) { \
    return mc##OP_NAME({control}, qubit0, qubit1, qubit2);                     \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##OP_NAME(                             \
      ValueRange controls, Value qubit0, Value qubit1, Value qubit2) {         \
    ctrl(controls, ValueRange{qubit0, qubit1, qubit2},                         \
         [&](ValueRange targets) {                                             \
           OP_CLASS::create(*this, targets[0], targets[1], targets[2]);        \
         });                                                                   \
    return *this;                                                              \
  }

DEFINE_THREE_TARGET_ZERO_PARAMETER(RCCXOp, rccx)

#undef DEFINE_THREE_TARGET_ZERO_PARAMETER

// BarrierOp

QCProgramBuilder& QCProgramBuilder::barrier(ValueRange qubits) {
  checkFinalized();
  BarrierOp::create(*this, qubits);
  return *this;
}

QCProgramBuilder& QCProgramBuilder::unitary(ValueRange qubits,
                                            DenseElementsAttr matrix) {
  checkFinalized();
  UnitaryOp::create(*this, matrix, qubits);
  return *this;
}

//===----------------------------------------------------------------------===//
// Modifiers
//===----------------------------------------------------------------------===//

void emitGateWithModifiers(OpBuilder& builder, Location loc,
                           ValueRange controls, ValueRange targets,
                           ValueRange openControls, bool adjoint,
                           function_ref<void(ValueRange)> body) {
  const auto emit = [&](ValueRange qubits) {
    if (adjoint) {
      InvOp::create(builder, loc, qubits, body);
    } else {
      body(qubits);
    }
  };
  for (auto qubit : openControls) {
    XOp::create(builder, loc, qubit);
  }
  if (controls.empty()) {
    emit(targets);
  } else {
    CtrlOp::create(builder, loc, controls, targets, emit);
  }
  for (auto qubit : openControls) {
    XOp::create(builder, loc, qubit);
  }
}

void QCProgramBuilder::withGateModifiers(ValueRange controls,
                                         ValueRange targets,
                                         ValueRange openControls, bool adjoint,
                                         function_ref<void(ValueRange)> body) {
  checkFinalized();
  emitGateWithModifiers(*this, getLoc(), controls, targets, openControls,
                        adjoint, body);
}

QCProgramBuilder&
QCProgramBuilder::ctrl(ValueRange controls, ValueRange targets,
                       const function_ref<void(ValueRange)>& body) {
  checkFinalized();
  CtrlOp::create(*this, controls, targets, body);
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::ctrl(ValueRange controls, Value target,
                       const function_ref<void(Value)>& body) {
  checkFinalized();
  CtrlOp::create(*this, controls, target, body);
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::ctrl(Value control, Value target,
                       const function_ref<void(Value)>& body) {
  checkFinalized();
  CtrlOp::create(*this, control, target, body);
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::inv(ValueRange qubits,
                      const function_ref<void(ValueRange)>& body) {
  checkFinalized();
  InvOp::create(*this, qubits, body);
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::pow(const mqt::FloatParameter& exponent, ValueRange qubits,
                      const function_ref<void(ValueRange)>& body) {
  checkFinalized();
  PowOp::create(*this, exponent, qubits, body);
  return *this;
}

QCProgramBuilder& QCProgramBuilder::pow(const mqt::FloatParameter& exponent,
                                        Value qubit,
                                        const function_ref<void(Value)>& body) {
  checkFinalized();
  PowOp::create(*this, exponent, qubit, body);
  return *this;
}

QCProgramBuilder& QCProgramBuilder::inv(Value qubit,
                                        const function_ref<void(Value)>& body) {
  checkFinalized();
  InvOp::create(*this, qubit, body);
  return *this;
}

//===----------------------------------------------------------------------===//
// SCF operations
//===----------------------------------------------------------------------===//

QCProgramBuilder&
QCProgramBuilder::scfFor(const std::variant<int64_t, Value>& lowerbound,
                         const std::variant<int64_t, Value>& upperbound,
                         const std::variant<int64_t, Value>& step,
                         const function_ref<void(Value)>& body) {
  checkFinalized();

  auto loc = getLoc();
  auto lb = variantToValue(*this, loc, lowerbound);
  auto ub = variantToValue(*this, loc, upperbound);
  auto stepSize = variantToValue(*this, loc, step);

  scf::ForOp::create(*this, lb, ub, stepSize, ValueRange{},
                     [&](OpBuilder& b, Location l, Value iv, ValueRange) {
                       body(iv);
                       scf::YieldOp::create(b, l);
                     });
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::scfWhile(const function_ref<void()>& beforeBody,
                           const function_ref<void()>& afterBody) {
  checkFinalized();

  scf::WhileOp::create(
      *this, TypeRange{}, ValueRange{},
      [&](OpBuilder& b, Location, ValueRange) {
        auto* insertionBlock = b.getInsertionBlock();
        beforeBody();
        if (!isa_and_nonnull<scf::ConditionOp>(
                insertionBlock->getTerminator())) {
          llvm::reportFatalUsageError(
              "scf.while beforeBody must terminate with scf.condition");
        }
      },
      [&](OpBuilder& b, Location loc, ValueRange) {
        afterBody();
        scf::YieldOp::create(b, loc);
      });

  return *this;
}

QCProgramBuilder&
QCProgramBuilder::scfIf(const std::variant<bool, Value>& cond,
                        const function_ref<void()>& thenBody,
                        const function_ref<void()>& elseBody) {
  checkFinalized();

  auto condition = variantToValue(*this, getLoc(), cond);

  auto buildRegion = [&](const function_ref<void()>& body) {
    return [&, body](OpBuilder& b, Location loc) {
      body();
      scf::YieldOp::create(b, loc);
    };
  };

  if (!elseBody) {
    scf::IfOp::create(*this, condition, buildRegion(thenBody));
  } else {
    scf::IfOp::create(*this, condition, buildRegion(thenBody),
                      buildRegion(elseBody));
  }
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::scfIf(Value reg, const std::variant<int64_t, Value>& index,
                        const function_ref<void()>& thenBody,
                        const function_ref<void()>& elseBody) {
  checkFinalized();
  auto condition = loadClassicalBit(reg, index);
  return scfIf(condition, thenBody, elseBody);
}

QCProgramBuilder&
QCProgramBuilder::scfIndexSwitch(const std::variant<int64_t, Value>& arg,
                                 ArrayRef<int64_t> cases,
                                 ArrayRef<function_ref<void()>> caseBodies,
                                 const function_ref<void()>& defaultBody) {
  checkFinalized();

  if (cases.size() != caseBodies.size()) {
    const char* msg = "Each case must have a corresponding case body function";
    llvm::reportFatalUsageError(msg);
    llvm_unreachable(msg);
  }

  auto argValue = variantToValue(*this, getLoc(), arg);
  auto switchOp =
      scf::IndexSwitchOp::create(*this, {}, argValue, cases, cases.size());

  const InsertionGuard guard(*this);
  const auto buildRegion = [&](Region& region, const function_ref<void()>& f) {
    createBlock(&region); // Implicitly sets the insertion point.
    f();
    scf::YieldOp::create(*this, getLoc());
  };

  for (auto [region, f] :
       llvm::zip_equal(switchOp.getCaseRegions(), caseBodies)) {
    buildRegion(region, f);
  }

  buildRegion(switchOp.getDefaultRegion(), defaultBody);

  return *this;
}

QCProgramBuilder& QCProgramBuilder::scfCondition(Value condition) {
  checkFinalized();
  scf::ConditionOp::create(*this, condition, ValueRange{});
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::scfCondition(Value reg,
                               const std::variant<int64_t, Value>& index) {
  checkFinalized();
  auto condition = loadClassicalBit(reg, index);
  return scfCondition(condition);
}

//===----------------------------------------------------------------------===//
// Deallocation
//===----------------------------------------------------------------------===//

QCProgramBuilder& QCProgramBuilder::dealloc(Value qubit) {
  checkFinalized();

  if (isa_and_nonnull<memref::LoadOp>(qubit.getDefiningOp())) {
    llvm::reportFatalUsageError(
        "Register-backed qubits cannot be deallocated manually");
  }

  // Check if the qubit is in the tracking set
  if (!allocatedQubits.live.erase(qubit)) {
    llvm::reportFatalUsageError("Invalid qubit deallocation");
  }

  // Create the DeallocOp
  DeallocOp::create(*this, qubit);

  return *this;
}

void QCProgramBuilder::deallocateRemainingQubits() {
  if (!allocatedQubits.live.empty()) {
    const bool allLive =
        allocatedQubits.live.size() == allocatedQubits.order.size();
    for (Value qubit : allocatedQubits.order) {
      if (allLive || allocatedQubits.live.contains(qubit)) {
        DeallocOp::create(*this, qubit);
      }
    }
  }
  allocatedQubits = {};
}

//===----------------------------------------------------------------------===//
// Finalization
//===----------------------------------------------------------------------===//

void QCProgramBuilder::checkFinalized() const {
  if (!moduleOp_) {
    llvm::reportFatalUsageError("QCProgramBuilder instance has been finalized");
  }
}

void QCProgramBuilder::ensureAllocationMode(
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
                    "QCProgramBuilder",
                    existingName, requestedName)
          .str();
  llvm::reportFatalUsageError(message.c_str());
}

OwningOpRef<ModuleOp> QCProgramBuilder::finalize(ValueRange returnValues) {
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

  deallocateRemainingQubits();

  for (auto memref : allocatedQregs) {
    memref::DeallocOp::create(*this, memref);
  }
  allocatedQregs.clear();

  // Add return statement with the given return values to the main function
  func::ReturnOp::create(*this, returnValues);

  // Transfer ownership to the caller
  return moduleOp_.release();
}

OwningOpRef<ModuleOp> QCProgramBuilder::build(
    MLIRContext* context,
    const function_ref<SmallVector<Value>(QCProgramBuilder&)>& buildFunc) {
  QCProgramBuilder builder(context);
  builder.initialize();
  auto result = buildFunc(builder);
  return builder.finalize(result);
}

OwningOpRef<ModuleOp> QCProgramBuilder::build(
    MLIRContext* context,
    const function_ref<Value(QCProgramBuilder&)>& buildFunc) {
  QCProgramBuilder builder(context);
  builder.initialize();
  auto result = buildFunc(builder);
  return builder.finalize(result);
}

} // namespace mlir::qc
