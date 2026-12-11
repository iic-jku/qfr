/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToQC/QCOToQC.h"

#include "mqt/Conversion/ConversionUtils.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

namespace mlir {

using namespace qco;
using namespace qc;

namespace {

/// Qubit allocation mode
enum class AllocationMode : std::uint8_t {
  Unset,   ///< No allocation mode has been established yet.
  Static,  ///< The module uses static qubit allocation.
  Dynamic, ///< The module uses dynamic qubit allocation.
  Program, ///< Gate-set synthesis keeps individually owned program qubits.
};

/// Track function argument positions and the module's allocation mode.
///
/// Dynamic qubits require deallocation at sinks; static qubits do not. Mixed
/// allocation modes are rejected before conversion.
struct LoweringState {
  /// Function symbols remain in place while their signatures are converted.
  SymbolTableCollection symbolTables;
  /// Original qubit argument positions, retained while signatures are
  /// rewritten.
  DenseMap<Operation*, SmallVector<unsigned>> qubitArguments;
  /// Module-wide mode determined before rewriting any function.
  const AllocationMode allocationMode;

  explicit LoweringState(AllocationMode mode) : allocationMode(mode) {}
};

/// Share register and allocation state across conversion patterns.
template <typename OpType>
class StatefulOpConversionPattern : public OpConversionPattern<OpType> {

public:
  StatefulOpConversionPattern(TypeConverter& typeConverter,
                              MLIRContext* context, LoweringState* state)
      : OpConversionPattern<OpType>(typeConverter, context), state_(state) {}

  [[nodiscard]] LoweringState& getState() const { return *state_; }

private:
  LoweringState* state_;
};
} // namespace

/// Determine whether the module's qubit references own their allocations.
[[nodiscard]] static FailureOr<AllocationMode>
getAllocationMode(ModuleOp moduleOp) {
  auto mode = AllocationMode::Unset;
  auto result = moduleOp.walk([&](Operation* op) {
    const auto requested = isa<qco::StaticOp>(op) ? AllocationMode::Static
                           : isa<qco::AllocOp, qtensor::AllocOp>(op)
                               ? AllocationMode::Dynamic
                               : AllocationMode::Unset;
    if (requested == AllocationMode::Unset) {
      return WalkResult::advance();
    }
    if (mode != AllocationMode::Unset && mode != requested) {
      op->emitOpError("cannot mix static and dynamic qubit allocation modes "
                      "in QCO program");
      return WalkResult::interrupt();
    }
    mode = requested;
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  if (mode != AllocationMode::Static && mqt::preservesProgramQubits(moduleOp)) {
    return AllocationMode::Program;
  }
  return mode;
}

/// Move a region, replace its block arguments with @p replacementValues,
/// and erase the unused arguments.
static void inlineRegion(Region& sourceRegion, Region& targetRegion,
                         ValueRange replacementValues,
                         ConversionPatternRewriter& rewriter) {
  rewriter.inlineRegionBefore(sourceRegion, targetRegion, targetRegion.end());
  auto& block = targetRegion.front();
  assert(block.getNumArguments() == replacementValues.size() &&
         "Number of replacement values must match number of block arguments");
  TypeConverter::SignatureConversion signature(block.getNumArguments());
  for (auto [arg, replacementVal] :
       llvm::zip_equal(block.getArguments(), replacementValues)) {
    signature.remapInput(arg.getArgNumber(), replacementVal);
  }
  rewriter.applySignatureConversion(&block, signature);
}

[[nodiscard]] static bool isQuantumStateType(const Type type) {
  if (isa<qco::QubitType, qc::QubitType>(type)) {
    return true;
  }
  if (const auto tensor = dyn_cast<RankedTensorType>(type)) {
    return isa<qco::QubitType>(tensor.getElementType());
  }
  const auto memref = dyn_cast<MemRefType>(type);
  return memref && isa<qc::QubitType>(memref.getElementType());
}

[[nodiscard]] static SmallVector<Value>
selectConvertedState(ValueRange originalValues, ValueRange convertedValues,
                     const bool selectQuantum) {
  assert(originalValues.size() == convertedValues.size());
  SmallVector<Value> selected;
  for (auto [original, converted] :
       llvm::zip_equal(originalValues, convertedValues)) {
    if (isQuantumStateType(original.getType()) == selectQuantum) {
      selected.push_back(converted);
    }
  }
  return selected;
}

static void inlineSCFRegion(Region& sourceRegion, Region& targetRegion,
                            const unsigned int offset, ValueRange originalState,
                            ValueRange quantumReplacements,
                            ConversionPatternRewriter& rewriter) {
  rewriter.inlineRegionBefore(sourceRegion, targetRegion, targetRegion.end());
  auto& block = targetRegion.front();
  assert(block.getNumArguments() == offset + originalState.size() &&
         "region arguments must match the original loop state");

  TypeConverter::SignatureConversion signature(block.getNumArguments());
  for (auto arg : block.getArguments().take_front(offset)) {
    signature.addInputs(arg.getArgNumber(), arg.getType());
  }
  size_t quantumIndex = 0;
  for (const auto [index, original] : llvm::enumerate(originalState)) {
    if (!isQuantumStateType(original.getType())) {
      signature.addInputs(offset + index, original.getType());
      continue;
    }
    assert(quantumIndex < quantumReplacements.size() &&
           "missing replacement for quantum loop state");
    signature.remapInput(offset + index, quantumReplacements[quantumIndex++]);
  }
  assert(quantumIndex == quantumReplacements.size() &&
         "unused replacement for quantum loop state");
  rewriter.applySignatureConversion(&block, signature);
}

[[nodiscard]] static SmallVector<Value>
combineConvertedResults(TypeRange originalTypes, ValueRange classicalResults,
                        ValueRange quantumReplacements) {
  SmallVector<Value> replacements;
  replacements.reserve(originalTypes.size());
  size_t classicalIndex = 0;
  size_t quantumIndex = 0;
  for (const auto type : originalTypes) {
    if (isQuantumStateType(type)) {
      assert(quantumIndex < quantumReplacements.size());
      replacements.push_back(quantumReplacements[quantumIndex++]);
    } else {
      assert(classicalIndex < classicalResults.size());
      replacements.push_back(classicalResults[classicalIndex++]);
    }
  }
  assert(classicalIndex == classicalResults.size());
  assert(quantumIndex == quantumReplacements.size());
  return replacements;
}

#define GEN_PASS_DEF_QCOTOQC
#include "mqt/Conversion/QCOToQC/QCOToQC.h.inc"

namespace {

/// Type converter for QCO-to-QC conversion
///
/// Handles type conversion between the QCO and QC dialects.
/// The primary conversion is from !qco.qubit to !qc.qubit, which
/// represents the semantic shift from value types to reference types.
///
/// Qubit tensor types preserve their shape during conversion: a statically
/// shaped `tensor<Nx!qco.qubit>` becomes `memref<Nx!qc.qubit>`, while a
/// dynamically shaped `tensor<?x!qco.qubit>` becomes `memref<?x!qc.qubit>`.
///
/// Other types (integers, booleans, etc.) pass through unchanged via
/// the identity conversion.
class QCOToQCTypeConverter final : public TypeConverter {
public:
  explicit QCOToQCTypeConverter(MLIRContext* ctx) {
    // Identity conversion for all types by default
    addConversion([](Type type) { return type; });

    // Convert QCO qubit values to QC qubit references
    addConversion([ctx](qco::QubitType /*type*/) -> Type {
      return qc::QubitType::get(ctx);
    });

    addConversion([ctx](RankedTensorType type) -> Type {
      if (isa<qco::QubitType>(type.getElementType())) {
        return MemRefType::get(type.getShape(), qc::QubitType::get(ctx));
      }
      return type;
    });
  }
};

} // namespace

/// Prove slot identity before lowering tensors to references.
[[nodiscard]] static LogicalResult
verifyTensorSlot(qtensor::InsertOp insert,
                 const DenseMap<Value, Value>& origins) {
  const auto origin = [&](Value value) {
    auto known = origins.lookup(value);
    return known ? known : value;
  };
  auto extract = origin(insert.getScalar()).getDefiningOp<qtensor::ExtractOp>();
  if (!extract || origin(extract.getTensor()) != origin(insert.getDest())) {
    return insert.emitOpError(
        "must restore the extracted qubit to its original register slot");
  }
  auto source = extract.getIndex();
  auto dest = insert.getIndex();
  if (!isEqualConstantIntOrValue(source, dest) &&
      !ValueBoundsConstraintSet::compare(source, ValueBoundsConstraintSet::EQ,
                                         dest)) {
    return insert.emitOpError(
        "cannot prove restoration to the original register slot; reuse the "
        "extraction index or an equivalent affine expression");
  }
  return success();
}

[[nodiscard]] static LogicalResult
collectFunctionQubitArguments(ModuleOp moduleOp, LoweringState& state,
                              TensorLifetimeAnalysis& lifetimes) {
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    auto& qubitArguments = state.qubitArguments[function];
    qubitArguments =
        qco::getQuantumArgumentIndices(function.getArgumentTypes());
    for (auto argument : qubitArguments) {
      const auto type = function.getArgumentTypes()[argument];
      if (auto tensor = dyn_cast<RankedTensorType>(type)) {
        if (!function.isPrivate() || tensor.getRank() != 1 ||
            !tensor.hasStaticShape() || tensor.getEncoding()) {
          return function.emitOpError(
              "borrowed registers require private functions and fixed-size "
              "rank-one tensors without encoding");
        }
        if (!function.isDeclaration() &&
            !lifetimes.isComplete(function.getArgument(argument))) {
          return function.emitOpError(
              "borrowed registers must restore all extracted slots");
        }
      }
    }
    if (llvm::any_of(function.getResultTypes().drop_back(qubitArguments.size()),
                     [](Type type) {
                       return isa<RankedTensorType>(type) &&
                              isQuantumStateType(type);
                     })) {
      return function.emitOpError(
          "cannot transfer ownership of quantum registers");
    }
    if (qubitArguments.empty()) {
      continue;
    }
    const auto firstQubitResult =
        function.getNumResults() - qubitArguments.size();
    for (unsigned index = firstQubitResult; index < function.getNumResults();
         ++index) {
      if (auto attrs = function.getResultAttrDict(index);
          attrs && !attrs.empty()) {
        return function.emitOpError(
            "cannot preserve attributes on pass-through qubit results in QC");
      }
    }
  }
  auto calls = moduleOp.walk([&](func::CallOp call) {
    auto attrs = call.getResAttrsAttr();
    if (!attrs) {
      return WalkResult::advance();
    }
    const auto count =
        qco::getQuantumArgumentIndices(call.getOperandTypes()).size();
    if (llvm::any_of(attrs.getValue().take_back(count), [](Attribute attr) {
          return !cast<DictionaryAttr>(attr).empty();
        })) {
      call.emitOpError(
          "cannot preserve attributes on pass-through qubit results in QC");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!calls.wasInterrupted());
}

[[nodiscard]] static LogicalResult verifyConversionInput(ModuleOp moduleOp,
                                                         LoweringState& state) {
  DenseMap<Value, Value> origins;
  TensorLifetimeAnalysis lifetimes;
  if (failed(verifyLinearity(moduleOp, origins)) ||
      failed(collectFunctionQubitArguments(moduleOp, state, lifetimes))) {
    return failure();
  }
  auto result = moduleOp.walk([&](Operation* op) {
    if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      return failed(verifyTensorSlot(insert, origins)) ? WalkResult::interrupt()
                                                       : WalkResult::advance();
    }
    if (isa<qtensor::FromElementsOp>(op)) {
      if (state.allocationMode == AllocationMode::Static) {
        return WalkResult::advance();
      }
      if (state.allocationMode != AllocationMode::Program) {
        op->emitOpError("QCO-to-QC requires placed qubits or owned program "
                        "qubits in tensors of existing qubits");
        return WalkResult::interrupt();
      }
    } else if (!isa<qtensor::AllocOp>(op)) {
      return WalkResult::advance();
    }
    if (!lifetimes.isComplete(op->getResult(0))) {
      op->emitOpError("QCO-to-QC requires all dynamic tensor slots to be "
                      "restored before region exit or deallocation");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}

namespace {

struct ConvertFuncOp final : StatefulOpConversionPattern<func::FuncOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    TypeConverter::SignatureConversion signature(op.getNumArguments());
    if (failed(getTypeConverter()->convertSignatureArgs(op.getArgumentTypes(),
                                                        signature))) {
      return failure();
    }
    SmallVector<Type> inputs;
    if (failed(
            getTypeConverter()->convertTypes(op.getArgumentTypes(), inputs))) {
      return failure();
    }

    const auto& qubitArguments = getState().qubitArguments[op];
    const auto firstQubitResult = op.getNumResults() - qubitArguments.size();
    SmallVector<Type> results;
    if (failed(getTypeConverter()->convertTypes(
            op.getResultTypes().take_front(firstQubitResult), results))) {
      return failure();
    }
    SmallVector<DictionaryAttr> resultAttrs;
    for (unsigned index = 0; index < firstQubitResult; ++index) {
      resultAttrs.emplace_back(op.getResultAttrDict(index));
    }

    rewriter.modifyOpInPlace(op, [&] {
      op.setType(rewriter.getFunctionType(inputs, results));
      function_interface_impl::setAllResultAttrDicts(op, resultAttrs);
    });
    if (!op.isExternal() &&
        failed(rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter(),
                                           &signature))) {
      return failure();
    }
    return success();
  }
};

struct ConvertFuncReturnOp final : StatefulOpConversionPattern<func::ReturnOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    const auto numQubitArguments = getState().qubitArguments[function].size();
    rewriter.replaceOpWithNewOp<func::ReturnOp>(
        op, adaptor.getOperands().drop_back(numQubitArguments));
    return success();
  }
};

struct ConvertFuncCallOp final : StatefulOpConversionPattern<func::CallOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto callee = getState().symbolTables.lookupNearestSymbolFrom<func::FuncOp>(
        op, op.getCalleeAttr());
    if (!callee) {
      return rewriter.notifyMatchFailure(op, "callee is not defined");
    }
    const auto& qubitArguments = getState().qubitArguments[callee];
    const auto firstQubitResult = op.getNumResults() - qubitArguments.size();
    auto resultAttrs = op.getResAttrsAttr();
    SmallVector<Type> keptResultTypes(op.getResultTypes());
    keptResultTypes.resize(firstQubitResult);
    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(keptResultTypes, resultTypes))) {
      return failure();
    }
    auto call = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                     resultTypes, adaptor.getOperands());
    call->setAttrs(op->getAttrs());
    if (resultAttrs) {
      call.setResAttrsAttr(rewriter.getArrayAttr(
          resultAttrs.getValue().take_front(firstQubitResult)));
    }

    SmallVector<Value> replacements;
    llvm::append_range(replacements, call.getResults());
    for (const auto argument : qubitArguments) {
      auto value = adaptor.getOperands()[argument];
      replacements.emplace_back(value);
    }
    rewriter.replaceOp(op, replacements);
    return success();
  }
};

struct ConvertQCOCallOp final : OpConversionPattern<qco::CallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (auto attrs = op.getResAttrsAttr();
        attrs && llvm::any_of(attrs, [](Attribute attr) {
          return !cast<DictionaryAttr>(attr).empty();
        })) {
      return op.emitOpError(
          "cannot preserve unitary call result attributes in QC");
    }
    auto call = qc::CallOp::create(rewriter, op.getLoc(), op.getCalleeAttr(),
                                   adaptor.getOperands());
    call->setAttrs(op->getAttrs());
    call.removeResAttrsAttr();
    rewriter.replaceOp(op, adaptor.getOperands().take_back(op.getNumResults()));
    return success();
  }
};

/// Gate-set synthesis retains entry-point qubits as separate QC allocations.
struct ConvertQTensorAllocOp final
    : StatefulOpConversionPattern<qtensor::AllocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    auto qubitType = qc::QubitType::get(op.getContext());
    auto tensorType = op.getResult().getType();
    auto memrefType = MemRefType::get(tensorType.getShape(), qubitType);

    // Scratch registers must keep a direct same-block allocation and release.
    if (getState().allocationMode == AllocationMode::Program &&
        mqt::isEntryPoint(op->getParentOp()) &&
        op->getBlock()->isEntryBlock()) {
      const auto width = getConstantIntValue(op.getSize());
      if (!width || *width <= 0) {
        return op.emitError("program qubit storage requires a fixed extent");
      }
      SmallVector<Value> qubits;
      for (int64_t index = 0; index < *width; ++index) {
        qubits.push_back(qc::AllocOp::create(rewriter, op.getLoc()));
      }
      auto storage = memref::AllocaOp::create(
          rewriter, op.getLoc(), MemRefType::get({*width}, qubitType));
      storage->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      for (auto [index, qubit] : llvm::enumerate(qubits)) {
        auto offset = arith::ConstantIndexOp::create(
            rewriter, op.getLoc(), static_cast<int64_t>(index));
        memref::StoreOp::create(rewriter, op.getLoc(), qubit, storage,
                                ValueRange{offset});
      }
      Value result = storage;
      if (storage.getType() != memrefType) {
        result =
            memref::CastOp::create(rewriter, op.getLoc(), memrefType, storage);
      }
      rewriter.replaceOp(op, result);
      return success();
    }
    memref::AllocOp alloc;
    if (tensorType.hasStaticShape()) {
      // Static size: no dynamic size operand needed
      alloc = memref::AllocOp::create(rewriter, op.getLoc(), memrefType);
    } else {
      // Dynamic size: forward the runtime size operand
      alloc = memref::AllocOp::create(rewriter, op.getLoc(), memrefType,
                                      op.getSize());
    }
    alloc->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, alloc.getResult());
    return success();
  }
};

struct ConvertQTensorExtractOp final : OpConversionPattern<qtensor::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto load = memref::LoadOp::create(rewriter, op.getLoc(),
                                       adaptor.getTensor(), adaptor.getIndex());
    rewriter.replaceOp(op, {adaptor.getTensor(), load.getResult()});
    return success();
  }
};

/// Store references to existing qubits in a fixed-size local buffer.
struct ConvertQTensorFromElementsOp final
    : StatefulOpConversionPattern<qtensor::FromElementsOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::FromElementsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = MemRefType::get(
        cast<RankedTensorType>(op.getResult().getType()).getShape(),
        qc::QubitType::get(op.getContext()));
    memref::AllocaOp storage;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      auto function = op->getParentOfType<func::FuncOp>();
      if (!function) {
        return op.emitOpError("requires an enclosing function for a qubit "
                              "reference buffer");
      }
      if (getState().allocationMode != AllocationMode::Program) {
        rewriter.setInsertionPointToStart(&function.getBody().front());
      }
      storage = memref::AllocaOp::create(rewriter, op.getLoc(), type);
    }
    storage->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    for (auto [index, qubit] : llvm::enumerate(adaptor.getElements())) {
      auto offset = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                   static_cast<int64_t>(index));
      memref::StoreOp::create(rewriter, op.getLoc(), qubit, storage,
                              ValueRange{offset});
    }
    rewriter.replaceOp(op, storage.getResult());
    return success();
  }
};

/// QC gates update the same qubit in place; reinsertion preserves slot
/// identity.
struct ConvertQTensorInsertOp final : OpConversionPattern<qtensor::InsertOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::InsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOp(op, adaptor.getDest());
    return success();
  }
};

struct ConvertQTensorDeallocOp final
    : StatefulOpConversionPattern<qtensor::DeallocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (getState().allocationMode == AllocationMode::Dynamic ||
        adaptor.getTensor().getDefiningOp<memref::AllocOp>()) {
      rewriter.replaceOpWithNewOp<memref::DeallocOp>(op, adaptor.getTensor());
      return success();
    }
    if (getState().allocationMode == AllocationMode::Program) {
      Value storage = adaptor.getTensor();
      while (auto cast = storage.getDefiningOp<memref::CastOp>()) {
        storage = cast.getSource();
      }
      const auto type = cast<MemRefType>(storage.getType());
      if (!type.hasStaticShape()) {
        return op.emitError("program qubit storage requires a fixed extent");
      }
      for (int64_t index = 0; index < type.getDimSize(0); ++index) {
        auto offset =
            arith::ConstantIndexOp::create(rewriter, op.getLoc(), index);
        auto qubit = memref::LoadOp::create(rewriter, op.getLoc(), storage,
                                            ValueRange{offset});
        qc::DeallocOp::create(rewriter, op.getLoc(), qubit);
      }
    }
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename QCOOpType, typename QCOpType, std::size_t NumTargets,
          std::size_t NumParams>
struct ConvertQCOGateToQC final : OpConversionPattern<QCOOpType> {
  using OpConversionPattern<QCOOpType>::OpConversionPattern;

  /// Forward the adapted operands in QCO's declared order: NumTargets qubits,
  /// then NumParams parameters.
  ///
  /// Dialect conversion preserves this order.
  template <std::size_t... TargetIndices, std::size_t... ParamIndices>
  static void createGate(ConversionPatternRewriter& rewriter, Location loc,
                         ValueRange qcOperands,
                         std::index_sequence<TargetIndices...> /*tgt*/,
                         std::index_sequence<ParamIndices...> /*par*/) {
    QCOpType::create(rewriter, loc, qcOperands[TargetIndices]...,
                     qcOperands[NumTargets + ParamIndices]...);
  }

  LogicalResult
  matchAndRewrite(QCOOpType op, QCOOpType::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto qcOperands = adaptor.getOperands();
    assert(qcOperands.size() == (NumTargets + NumParams) &&
           "Unexpected number of operands for QCO->QC gate conversion");
    auto qcTargets = qcOperands.take_front(NumTargets);

    createGate(rewriter, op.getLoc(), qcOperands,
               std::make_index_sequence<NumTargets>{},
               std::make_index_sequence<NumParams>{});
    rewriter.replaceOp(op, qcTargets);
    return success();
  }
};

/// Converts a variadic dense qco.unitary to its reference-semantics form.
struct ConvertQCOUnitaryOp final : OpConversionPattern<qco::UnitaryOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::UnitaryOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto qcQubits = adaptor.getQubitsIn();
    qc::UnitaryOp::create(rewriter, op.getLoc(), op.getMatrix(), qcQubits);
    rewriter.replaceOp(op, qcQubits);
    return success();
  }
};

} // namespace

namespace {

struct ConvertQCOAllocOp final : OpConversionPattern<qco::AllocOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {

    // Create qc.alloc
    rewriter.replaceOpWithNewOp<qc::AllocOp>(op);

    return success();
  }
};

/// Only dynamically allocated qubits need an explicit release in QC.
struct ConvertQCOSinkOp final : StatefulOpConversionPattern<SinkOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(SinkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto allocationMode = getState().allocationMode;
    if (allocationMode == AllocationMode::Unset) {
      return op.emitOpError(
          "cannot exist without an established qubit allocation mode");
    }

    if (allocationMode == AllocationMode::Static) {
      rewriter.eraseOp(op);
      return success();
    }
    rewriter.replaceOpWithNewOp<DeallocOp>(op, adaptor.getQubit());
    return success();
  }
};

struct ConvertQCOStaticOp final : OpConversionPattern<qco::StaticOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::StaticOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {

    // Create qc.static with the same index
    rewriter.replaceOpWithNewOp<qc::StaticOp>(op, op.getIndex());
    return success();
  }
};

struct ConvertQCOMeasureOp final : OpConversionPattern<qco::MeasureOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::MeasureOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    // OpAdaptor provides the already type-converted input qubit
    auto qcQubit = adaptor.getQubitIn();

    // Create qc.measure (in-place operation, returns only bit)
    auto qcOp = qc::MeasureOp::create(rewriter, op.getLoc(), qcQubit);

    auto measureBit = qcOp.getResult();

    // Replace both results: qubit output → same qc reference, bit → new bit
    rewriter.replaceOp(op, {qcQubit, measureBit});

    return success();
  }
};

struct ConvertQCODelayOp final : OpConversionPattern<qco::DelayOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::DelayOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto qubit = adaptor.getQubitIn();
    qc::DelayOp::create(rewriter, op.getLoc(), qubit, op.getDuration(),
                        op.getUnitAttr());
    rewriter.replaceOp(op, qubit);
    return success();
  }
};

struct ConvertQCOResetOp final : OpConversionPattern<qco::ResetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::ResetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    // OpAdaptor provides the already type-converted input qubit
    auto qcQubit = adaptor.getQubitIn();

    // Create qc.reset (in-place operation, no result)
    qc::ResetOp::create(rewriter, op.getLoc(), qcQubit);

    // Replace the output qubit with the same qc reference
    rewriter.replaceOp(op, qcQubit);

    return success();
  }
};

struct ConvertQCOBarrierOp final : OpConversionPattern<qco::BarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::BarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    // OpAdaptor provides the already type-converted qubits
    auto qcQubits = adaptor.getQubitsIn();

    // Create qc.barrier operation
    qc::BarrierOp::create(rewriter, op.getLoc(), qcQubits, op.getLabelAttr());

    // Replace the output qubits with the same qc references
    rewriter.replaceOp(op, qcQubits);

    return success();
  }
};

struct ConvertQCOCtrlOp final : OpConversionPattern<qco::CtrlOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::CtrlOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto qcOp = qc::CtrlOp::create(
        rewriter, op.getLoc(), adaptor.getControlsIn(), adaptor.getTargetsIn());

    if (failed(moveRegion(op.getRegion(), qcOp.getRegion(), rewriter,
                          getTypeConverter()))) {
      return failure();
    }

    // Replace the output qubits with the same QC references
    rewriter.replaceOp(op, adaptor.getOperands());

    return success();
  }
};

struct ConvertQCOInvOp final : OpConversionPattern<qco::InvOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::InvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto qcOp = qc::InvOp::create(rewriter, op.getLoc(), adaptor.getQubitsIn());

    if (failed(moveRegion(op.getRegion(), qcOp.getRegion(), rewriter,
                          getTypeConverter()))) {
      return failure();
    }

    // Replace the output qubits with the same QC references
    rewriter.replaceOp(op, adaptor.getOperands());

    return success();
  }
};

struct ConvertQCOPowOp final : OpConversionPattern<qco::PowOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::PowOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto qcOp = qc::PowOp::create(rewriter, op.getLoc(), adaptor.getExponent(),
                                  adaptor.getQubitsIn());

    if (failed(moveRegion(op.getRegion(), qcOp.getRegion(), rewriter,
                          getTypeConverter()))) {
      return failure();
    }

    // Replace the output qubits with the same QC references
    rewriter.replaceOp(op, adaptor.getQubitsIn());

    return success();
  }
};

/// Modifier regions use qc.yield. Classical branch results use scf.yield.
struct ConvertQCOYieldOp final : OpConversionPattern<qco::YieldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (auto ifOp = dyn_cast<scf::IfOp>(op->getParentOp())) {
      rewriter.replaceOpWithNewOp<scf::YieldOp>(
          op, adaptor.getTargets().take_front(ifOp.getNumResults()));
    } else if (auto switchOp =
                   dyn_cast<scf::IndexSwitchOp>(op->getParentOp())) {
      rewriter.replaceOpWithNewOp<scf::YieldOp>(
          op, adaptor.getTargets().take_front(switchOp.getNumResults()));
    } else {
      rewriter.replaceOpWithNewOp<qc::YieldOp>(op);
    }

    return success();
  }
};

/// QC references carry quantum state in place. Keep the classical iter_args.
struct ConvertQCOSCFForOp final : OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto classicalInits =
        selectConvertedState(op.getInitArgs(), adaptor.getInitArgs(), false);
    const auto quantumInits =
        selectConvertedState(op.getInitArgs(), adaptor.getInitArgs(), true);
    auto newFor = scf::ForOp::create(
        rewriter, op.getLoc(), adaptor.getLowerBound(), adaptor.getUpperBound(),
        adaptor.getStep(), classicalInits, nullptr, op.getUnsignedCmp());
    newFor->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    // Erase default block
    rewriter.eraseBlock(&newFor.getRegion().front());

    // Inline the region, retaining classical state as block arguments and
    // replacing quantum state with the reference-semantic QC values.
    inlineSCFRegion(op.getRegion(), newFor.getRegion(), 1, op.getInitArgs(),
                    quantumInits, rewriter);

    rewriter.replaceOp(op, combineConvertedResults(op.getResultTypes(),
                                                   newFor.getResults(),
                                                   quantumInits));

    return success();
  }
};

struct ConvertQCOSCFWhileOp final : OpConversionPattern<scf::WhileOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto classicalInits =
        selectConvertedState(op.getInits(), adaptor.getInits(), false);
    const auto quantumInits =
        selectConvertedState(op.getInits(), adaptor.getInits(), true);
    SmallVector<Type> classicalResultTypes;
    for (const auto type : op.getResultTypes()) {
      if (!isQuantumStateType(type)) {
        classicalResultTypes.push_back(type);
      }
    }
    auto newWhileOp = scf::WhileOp::create(
        rewriter, op->getLoc(), classicalResultTypes, classicalInits);

    // The before region receives initial-state types, while the after region
    // receives result-state types. Quantum state in both regions maps back to
    // the same reference-semantic QC values.
    inlineSCFRegion(op.getBefore(), newWhileOp.getBefore(), 0, op.getInits(),
                    quantumInits, rewriter);
    inlineSCFRegion(op.getAfter(), newWhileOp.getAfter(), 0, op.getResults(),
                    quantumInits, rewriter);

    rewriter.replaceOp(op, combineConvertedResults(op.getResultTypes(),
                                                   newWhileOp.getResults(),
                                                   quantumInits));

    return success();
  }
};

struct ConvertQCOIfOp final : OpConversionPattern<IfOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Type> classicalResultTypes;
    if (failed(getTypeConverter()->convertTypes(
            op.getClassicalResults().getTypes(), classicalResultTypes))) {
      return failure();
    }
    const bool keepElseRegion =
        !classicalResultTypes.empty() ||
        op.getElseRegion().front().getOperations().size() > 1;

    auto newIf = scf::IfOp::create(rewriter, op.getLoc(), classicalResultTypes,
                                   adaptor.getCondition(), keepElseRegion);
    auto& newThenRegion = newIf.getThenRegion();
    auto& oldElseRegion = op.getElseRegion();
    // Erase the default empty then block
    rewriter.eraseBlock(&newThenRegion.front());

    // Inline the region and replace the block arguments
    inlineRegion(op.getThenRegion(), newThenRegion, adaptor.getQubits(),
                 rewriter);

    // Inline the else block when it has observable operations or must produce
    // classical results.
    if (keepElseRegion) {
      rewriter.eraseBlock(&newIf.getElseRegion().front());
      inlineRegion(oldElseRegion, newIf.getElseRegion(), adaptor.getQubits(),
                   rewriter);
    }

    SmallVector<Value> replacements(newIf.getResults());
    llvm::append_range(replacements, adaptor.getQubits());
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

struct ConvertQCOIndexSwitchOp final : OpConversionPattern<IndexSwitchOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(IndexSwitchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Type> classicalResultTypes;
    if (failed(getTypeConverter()->convertTypes(
            op.getClassicalResults().getTypes(), classicalResultTypes))) {
      return failure();
    }
    auto newOp = scf::IndexSwitchOp::create(
        rewriter, op.getLoc(), classicalResultTypes, adaptor.getArg(),
        adaptor.getCases(), op.getNumCases());

    const auto oldRegions = op.getCaseRegions();
    const auto newCaseRegions = newOp.getCaseRegions();
    for (size_t i = 0; i < op.getNumCases(); ++i) {
      inlineRegion(oldRegions[i], newCaseRegions[i], adaptor.getTargets(),
                   rewriter);
    }

    inlineRegion(op.getDefaultRegion(), newOp.getDefaultRegion(),
                 adaptor.getTargets(), rewriter);

    SmallVector<Value> replacements(newOp.getResults());
    llvm::append_range(replacements, adaptor.getTargets());
    rewriter.replaceOp(op, replacements);

    return success();
  }
};

struct ConvertQCOSCFYieldOp final : OpConversionPattern<scf::YieldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<scf::YieldOp>(
        op, selectConvertedState(op.getResults(), adaptor.getResults(), false));
    return success();
  }
};

struct ConvertQCOSCFConditionOp final : OpConversionPattern<scf::ConditionOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ConditionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<scf::ConditionOp>(
        op, adaptor.getCondition(),
        selectConvertedState(op.getArgs(), adaptor.getArgs(), false));

    return success();
  }
};

/// Convert QCO's linear SSA chains to QC qubit references.
///
/// Check allocation mode, wire correspondence, and tensor lifetimes before
/// rewriting. Adapted operands carry the converted references into gate and
/// control-flow patterns.
struct QCOToQC final : impl::QCOToQCBase<QCOToQC> {
  using QCOToQCBase::QCOToQCBase;

  void getDependentDialects(DialectRegistry& registry) const override {
    QCOToQCBase::getDependentDialects(registry);
    arith::registerValueBoundsOpInterfaceExternalModels(registry);
  }

protected:
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto moduleOp = getOperation();

    const auto mode = getAllocationMode(moduleOp);
    if (failed(mode)) {
      signalPassFailure();
      return;
    }
    LoweringState state(*mode);
    if (failed(verifyConversionInput(moduleOp, state))) {
      signalPassFailure();
      return;
    }

    SmallVector<func::FuncOp> unitaryFunctions;
    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (mqt::isUnitaryFunction(function)) {
        unitaryFunctions.emplace_back(function);
        function->removeAttr(mqt::MQTDialect::UnitaryAttrHelper::getNameStr());
      }
    }
    llvm::scope_exit unitaryGuard([&] {
      for (auto function : unitaryFunctions) {
        mqt::setUnitaryFunction(function);
      }
    });

    ConversionTarget target(*context);
    RewritePatternSet patterns(context);
    QCOToQCTypeConverter typeConverter(context);

    target.markUnknownOpDynamicallyLegal(
        [&](Operation* op) { return typeConverter.isLegal(op); });
    target.addIllegalDialect<QCODialect, qtensor::QTensorDialect>();
    target.addLegalDialect<cbit::CBitDialect, QCDialect, memref::MemRefDialect,
                           arith::ArithDialect>();

    target.addDynamicallyLegalDialect<scf::SCFDialect>([](Operation* op) {
      return !llvm::any_of(op->getOperandTypes(), isQuantumStateType) &&
             !llvm::any_of(op->getResultTypes(), isQuantumStateType);
    });

    // Register operation conversion patterns that do not need state tracking
    patterns.add<ConvertQCOMeasureOp, ConvertQCOResetOp, ConvertQCODelayOp,
                 ConvertQCOUnitaryOp, ConvertQTensorExtractOp,
                 ConvertQTensorInsertOp, ConvertQCOAllocOp, ConvertQCOStaticOp,
                 ConvertQCOGateToQC<qco::GPhaseOp, qc::GPhaseOp, 0, 1>>(
        typeConverter, context);

#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  patterns.add<                                                                \
      ConvertQCOGateToQC<qco::KEY##Op, qc::KEY##Op, (TARGETS), (PARAMS)>>(     \
      typeConverter, context);
#include "mqt/Conversion/GateTable.def"

    patterns.add<ConvertQCOBarrierOp, ConvertQCOCtrlOp, ConvertQCOInvOp,
                 ConvertQCOPowOp, ConvertQCOYieldOp, ConvertQCOIfOp,
                 ConvertQCOIndexSwitchOp, ConvertQCOSCFWhileOp,
                 ConvertQCOSCFConditionOp, ConvertQCOSCFYieldOp,
                 ConvertQCOSCFForOp>(typeConverter, context);

    // Register operation conversion patterns that need state tracking
    patterns.add<ConvertQTensorAllocOp, ConvertQTensorFromElementsOp,
                 ConvertQTensorDeallocOp, ConvertQCOSinkOp>(typeConverter,
                                                            context, &state);

    // QCO qubit arguments are returned positionally and become in-place QC
    // references again.
    patterns.add<ConvertFuncOp>(typeConverter, context, &state);
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });

    patterns.add<ConvertFuncReturnOp>(typeConverter, context, &state);
    target.addDynamicallyLegalOp<func::ReturnOp>(
        [&](func::ReturnOp op) { return typeConverter.isLegal(op); });

    patterns.add<ConvertFuncCallOp>(typeConverter, context, &state);
    target.addDynamicallyLegalOp<func::CallOp>(
        [&](func::CallOp op) { return typeConverter.isLegal(op); });

    patterns.add<ConvertQCOCallOp>(typeConverter, context);

    // Avoid retaining replaced operations and SSA uses until conversion ends.
    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns),
                                      config))) {
      signalPassFailure();
      return;
    }
    if (state.allocationMode == AllocationMode::Program) {
      // Keep fixed reference buffers directly visible to later conversions.
      moduleOp.walk([](memref::LoadOp load) {
        std::ignore = memref::foldMemRefCast(load);
      });
      moduleOp.walk([](memref::CastOp cast) {
        if (cast->use_empty() &&
            isa<qc::QubitType>(cast.getType().getElementType())) {
          cast.erase();
        }
      });
    }
  }
};

} // namespace

} // namespace mlir
