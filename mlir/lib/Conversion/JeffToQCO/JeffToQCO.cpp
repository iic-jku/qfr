/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/JeffToQCO/JeffToQCO.h"

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "jeff/Conversion/JeffToNative/JeffToNative.h"
#include "jeff/IR/JeffDialect.h"
#include "jeff/IR/JeffOps.h"
#include "jeff/Translation/Metadata.hpp"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir {

using namespace qco;

#define GEN_PASS_DEF_JEFFTOQCO
#include "mqt/Conversion/JeffToQCO/JeffToQCO.h.inc"

/// Layout indices are exact nonnegative i64 integers in both representations.
static std::optional<int64_t> layoutIndex(const llvm::json::Value& value) {
  auto index = value.getAsUINT64();
  if (!index || !std::in_range<int64_t>(*index)) {
    return std::nullopt;
  }
  return static_cast<int64_t>(*index);
}

static FailureOr<DictionaryAttr> decodeLayout(ModuleOp moduleOp,
                                              StringRef text) {
  auto parsed = llvm::json::parse(text);
  if (!parsed) {
    return moduleOp.emitError()
           << "invalid mqt.layout JSON: " << llvm::toString(parsed.takeError());
  }
  const auto* object = parsed->getAsObject();
  if (object == nullptr) {
    return moduleOp.emitError("mqt.layout requires a JSON object");
  }
  Builder builder(moduleOp.getContext());
  NamedAttrList fields;
  for (const auto& [key, value] : *object) {
    if (key == "input_count") {
      auto count = layoutIndex(value);
      if (!count) {
        return moduleOp.emitError(
            "mqt.layout input_count requires a nonnegative i64");
      }
      fields.set(key, builder.getI64IntegerAttr(*count));
      continue;
    }
    const auto* array = value.getAsArray();
    if (array == nullptr ||
        (key != "initial" && key != "routing" && key != "sites")) {
      return moduleOp.emitError()
             << "invalid mqt.layout field: " << StringRef(key);
    }
    SmallVector<int64_t> indices;
    for (const auto& element : *array) {
      auto index = layoutIndex(element);
      if (!index) {
        return moduleOp.emitError() << "mqt.layout " << StringRef(key)
                                    << " requires nonnegative i64 entries";
      }
      indices.push_back(*index);
    }
    fields.set(key, builder.getDenseI64ArrayAttr(indices));
  }
  auto attr = fields.getDictionary(moduleOp.getContext());
  if (failed(mqt::QubitLayout::fromAttr(
          attr, [&] { return moduleOp.emitError(); }))) {
    return failure();
  }
  return attr;
}

/// Consume layout metadata so a later exchange cannot restore an obsolete
/// layout.
static LogicalResult deserializeLayout(ModuleOp moduleOp, bool discardLayout) {
  auto metadata = jeff::getMetadata(moduleOp.getOperation());
  if (failed(metadata)) {
    return failure();
  }
  if (!*metadata) {
    return success();
  }
  DictionaryAttr layout;
  SmallVector<Attribute> other;
  for (auto entry : *metadata) {
    auto fields = cast<DictionaryAttr>(entry);
    if (fields.getAs<StringAttr>("name").getValue() != mqt::kLayoutAttr) {
      other.push_back(entry);
      continue;
    }
    if (layout) {
      return moduleOp.emitError("duplicate mqt.layout metadata");
    }
    auto text = jeff::deserializeTextMetadata(
        moduleOp.getLoc(), fields.getAs<DenseI8ArrayAttr>("value"));
    if (failed(text)) {
      return failure();
    }
    auto decoded = decodeLayout(moduleOp, text->getValue());
    if (failed(decoded)) {
      return failure();
    }
    layout = *decoded;
  }
  if (layout) {
    if (!discardLayout) {
      moduleOp->setAttr(mqt::kLayoutAttr, layout);
    }
    return jeff::setMetadata(moduleOp.getOperation(),
                             ArrayAttr::get(moduleOp.getContext(), other));
  }
  return success();
}

/// Restore input names from jeff text metadata.
static LogicalResult deserializeInputNames(func::FuncOp function) {
  const auto key = mqt::MQTDialect::InputNameAttrHelper::getNameStr();
  for (auto argument : function.getArguments()) {
    auto metadata = jeff::getMetadata(argument);
    if (failed(metadata)) {
      return failure();
    }
    if (!*metadata) {
      continue;
    }
    for (auto entry : *metadata) {
      auto fields = cast<DictionaryAttr>(entry);
      if (fields.getAs<StringAttr>("name").getValue() != key) {
        continue;
      }
      auto name = jeff::deserializeTextMetadata(
          argument.getLoc(), fields.getAs<DenseI8ArrayAttr>("value"));
      if (failed(name)) {
        return failure();
      }
      function.setArgAttr(argument.getArgNumber(), key, *name);
    }
  }
  return success();
}

/// Record the site claimed by a tagged allocation before converting any uses.
static LogicalResult
readStaticSite(jeff::QubitAllocOp op, Block& entryBlock,
               DenseSet<int64_t>& claimedSites,
               DenseMap<Operation*, int64_t>& staticSites) {
  auto metadata = jeff::getMetadata(op.getOperation());
  if (failed(metadata)) {
    return failure();
  }
  if (!*metadata) {
    return success();
  }
  for (auto entry : *metadata) {
    auto fields = cast<DictionaryAttr>(entry);
    if (fields.getAs<StringAttr>("name").getValue() != "mqt.static_site") {
      continue;
    }
    if (op->getBlock() != &entryBlock) {
      return op.emitError(
          "static sites require an allocation in the program entry block");
    }
    auto text = jeff::deserializeTextMetadata(
        op.getLoc(), fields.getAs<DenseI8ArrayAttr>("value"));
    if (failed(text)) {
      return failure();
    }
    int64_t id = 0;
    if (text->getValue().getAsInteger(10, id) || id < 0) {
      return op.emitError("mqt.static_site requires a nonnegative decimal i64");
    }
    if (!staticSites.try_emplace(op, id).second) {
      return op.emitError("multiple mqt.static_site entries on one allocation");
    }
    if (!claimedSites.insert(id).second) {
      return op.emitError() << "duplicate static site " << id;
    }
  }
  return success();
}

/// Returns whether @p op carries a jeff gate modifier
template <typename JeffOpType>
[[nodiscard]] static bool isModified(JeffOpType& op) {
  return op.getNumCtrls() != 0 || op.getIsAdjoint() || op.getPower() != 1;
}

/// Nest jeff modifiers in QCO's canonical `ctrl { pow { inv { ... } } }` order.
///
/// @param lambda Build the inner operation from its targets and return its
/// results.
template <typename JeffOpType>
static void
createModified(JeffOpType& op, ConversionPatternRewriter& rewriter,
               ValueRange controls, ValueRange targets,
               function_ref<SmallVector<Value>(ValueRange)> lambda) {
  auto loc = op.getLoc();

  auto inverted = [&](ValueRange invTargets) -> SmallVector<Value> {
    if (!op.getIsAdjoint()) {
      return lambda(invTargets);
    }
    auto invOp = InvOp::create(rewriter, loc, invTargets, lambda);
    return invOp.getQubitsOut();
  };

  auto raised = [&](ValueRange powTargets) -> SmallVector<Value> {
    if (op.getPower() == 1) {
      return inverted(powTargets);
    }
    auto powOp = PowOp::create(rewriter, loc, powTargets,
                               static_cast<double>(op.getPower()), inverted);
    return powOp.getQubitsOut();
  };

  if (op.getNumCtrls() == 0) {
    rewriter.replaceOp(op, raised(targets));
    return;
  }

  auto ctrlOp = CtrlOp::create(rewriter, loc, controls, targets, raised);
  SmallVector<Value> results;
  llvm::append_range(results, ctrlOp.getTargetsOut());
  llvm::append_range(results, ctrlOp.getControlsOut());
  rewriter.replaceOp(op, results);
}

/// Create a QCO gate with type-converted targets and any jeff modifiers.
template <typename QCOOpType, typename JeffOpType, std::size_t... TargetIndices,
          std::size_t... ParamIndices>
static LogicalResult
createGateFromJeff(JeffOpType& op, ConversionPatternRewriter& rewriter,
                   ValueRange controls, ValueRange targets,
                   ValueRange parameters,
                   std::index_sequence<TargetIndices...> /*targetIndices*/,
                   std::index_sequence<ParamIndices...> /*paramIndices*/) {
  if (!isModified(op)) {
    rewriter.replaceOpWithNewOp<QCOOpType>(op, targets[TargetIndices]...,
                                           parameters[ParamIndices]...);
    return success();
  }

  auto lambda = [&](ValueRange innerTargets) -> SmallVector<Value> {
    auto qcoOp =
        QCOOpType::create(rewriter, op.getLoc(), innerTargets[TargetIndices]...,
                          parameters[ParamIndices]...);
    return qcoOp.getOutputQubits();
  };
  createModified(op, rewriter, controls, targets, lambda);
  return success();
}

template <typename QCOOpType, typename JeffOpType, std::size_t NumTargets,
          std::size_t NumParams>
static LogicalResult
createGateFromJeffArity(JeffOpType& op, ConversionPatternRewriter& rewriter,
                        ValueRange controls, ValueRange targets,
                        ValueRange parameters = {}) {
  if (targets.size() != NumTargets) {
    return rewriter.notifyMatchFailure(
        op, "Unexpected number of target qubits for jeff-to-QCO conversion");
  }
  if (parameters.size() != NumParams) {
    return rewriter.notifyMatchFailure(
        op, "Unexpected number of parameters for jeff-to-QCO conversion");
  }

  return createGateFromJeff<QCOOpType, JeffOpType>(
      op, rewriter, controls, targets, parameters,
      std::make_index_sequence<NumTargets>{},
      std::make_index_sequence<NumParams>{});
}

/// Convert a jeff index operand to the MLIR index type.
///
/// QCO-to-jeff conversion narrows SCF induction variables to i32. When the
/// converted jeff loop is converted back to QCO, the new SCF induction
/// variable has index type again. Reuse that value directly because its bounds
/// came from i32 values, so the intermediate narrowing is lossless.
static Value toIndex(Location loc, Value value,
                     ConversionPatternRewriter& rewriter) {
  if (auto castOp = value.getDefiningOp<arith::IndexCastOp>()) {
    const auto input = castOp.getIn();
    const auto blockArgument = dyn_cast<BlockArgument>(input);
    if (isa<IndexType>(input.getType()) && value.getType().isInteger(32) &&
        blockArgument && blockArgument.getArgNumber() == 0 &&
        isa<scf::ForOp>(blockArgument.getOwner()->getParentOp())) {
      return input;
    }
  }
  return rewriter.createOrFold<arith::IndexCastOp>(loc, rewriter.getIndexType(),
                                                   value);
}

/// Convert the jeff custom gate named "barrier" to qco.barrier.
static void createBarrierOp(jeff::CustomOp& op, jeff::CustomOpAdaptor& adaptor,
                            ConversionPatternRewriter& rewriter) {
  auto targets = adaptor.getInTargetQubits();
  if (!isModified(op)) {
    rewriter.replaceOpWithNewOp<BarrierOp>(op, targets);
  } else {
    auto lambda = [&](ValueRange innerTargets) -> SmallVector<Value> {
      auto qcoOp = BarrierOp::create(rewriter, op.getLoc(), innerTargets);
      return qcoOp.getQubitsOut();
    };
    createModified(op, rewriter, adaptor.getInCtrlQubits(), targets, lambda);
  }
}

/// Resolve the entry point by its index in the function table.
static FailureOr<func::FuncOp> getEntryPoint(ModuleOp moduleOp) {
  auto entryPointAttr = moduleOp->getAttrOfType<IntegerAttr>("jeff.entrypoint");
  if (!entryPointAttr || !entryPointAttr.getType().isUnsignedInteger()) {
    return moduleOp.emitError(
        "requires an unsigned integer 'jeff.entrypoint' attribute");
  }
  auto entryPoint = entryPointAttr.getUInt();

  for (auto [index, function] :
       llvm::enumerate(moduleOp.getOps<func::FuncOp>())) {
    if (index == entryPoint) {
      return function;
    }
  }
  return moduleOp.emitError(
      "'jeff.entrypoint' function index is out of bounds");
}

/// Checks if a type is a linear type
static bool isLinearType(Type t) {
  return isa<jeff::QubitType, jeff::QuregType>(t);
}

/// Returns the CBit type represented by a static one-dimensional i1 tensor.
static cbit::RegisterType getCBitType(Type type) {
  const auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || tensorType.getRank() != 1 || tensorType.isDynamicDim(0) ||
      tensorType.getShape()[0] <= 0 ||
      !tensorType.getElementType().isInteger(1)) {
    return {};
  }
  return cbit::RegisterType::get(type.getContext(), tensorType.getShape()[0]);
}

/// Classical arrays use reference storage internally, not implicit outputs.
static Type getClassicalStorageType(Type type) {
  if (auto reg = getCBitType(type)) {
    return reg;
  }
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (tensor && tensor.getRank() == 1 && tensor.hasStaticShape() &&
      (isa<IntegerType>(tensor.getElementType()) ||
       tensor.getElementType().isF32() || tensor.getElementType().isF64())) {
    return MemRefType::get(tensor.getShape(), tensor.getElementType());
  }
  return {};
}

/// Value-based function interfaces retain tensors throughout the conversion.
static Type getClassicalStorageType(Type type, const TypeConverter* converter) {
  auto converted = converter->convertType(type);
  return isa_and_nonnull<cbit::RegisterType, MemRefType>(converted) ? converted
                                                                    : Type{};
}

/// Earlier element reads and static length queries need no snapshot.
///
/// Other users may keep old array contents live after the update.
static bool needsArrayCopy(Value value, Operation* update) {
  bool seenUpdate = false;
  return llvm::any_of(value.getUsers(), [&](Operation* user) {
    if (user == update) {
      return std::exchange(seenUpdate, true);
    }
    if (isa<jeff::IntArrayLengthOp, jeff::FloatArrayLengthOp>(user)) {
      return false;
    }
    auto* ancestor = update->getBlock()->findAncestorOpInBlock(*user);
    return !isa<jeff::IntArrayGetIndexOp, jeff::FloatArrayGetIndexOp>(user) ||
           ancestor == nullptr || !ancestor->isBeforeInBlock(update);
  });
}

/// Recreate an immutable initializer instead of copying its mutable storage.
static bool rematerializeArrayLiteral(OpOperand& operand) {
  auto* literal = operand.get().getDefiningOp();
  if (!isa_and_nonnull<jeff::IntArrayZeroOp, jeff::FloatArrayZeroOp,
                       jeff::IntArrayConst8Op, jeff::IntArrayConst16Op,
                       jeff::IntArrayConst32Op, jeff::IntArrayConst64Op,
                       jeff::FloatArrayConst32Op, jeff::FloatArrayConst64Op>(
          literal)) {
    return false;
  }
  OpBuilder builder(literal);
  operand.set(builder.clone(*literal)->getResult(0));
  return true;
}

/// Moves a region from a jeff operation to a QCO/SCF operation
template <typename YieldOpType>
static void moveRegion(Region& source, Region& dest,
                       ConversionPatternRewriter& rewriter,
                       const TypeConverter* typeConverter, ValueRange inValues,
                       ArrayRef<unsigned> yieldIndices,
                       ArrayRef<bool> capturedArguments = {}) {
  auto* oldBlock = &source.back();
  auto* newBlock = &dest.emplaceBlock();
  rewriter.setInsertionPointToEnd(newBlock);

  IRMapping mapping;
  for (auto [oldArg, adapted] :
       llvm::zip_equal(oldBlock->getArguments(), inValues)) {
    if (isLinearType(oldArg.getType()) ||
        (!capturedArguments.empty() &&
         !getClassicalStorageType(oldArg.getType(), typeConverter) &&
         !capturedArguments[oldArg.getArgNumber()])) {
      auto newArg = newBlock->addArgument(
          typeConverter->convertType(oldArg.getType()), oldArg.getLoc());
      mapping.map(oldArg, newArg);
    } else {
      mapping.map(oldArg, adapted);
    }
  }

  for (auto& op : oldBlock->without_terminator()) {
    rewriter.clone(op, mapping);
  }

  auto* oldTerminator = oldBlock->getTerminator();
  SmallVector<Value> yields;
  for (auto index : yieldIndices) {
    auto value = oldTerminator->getOperand(index);
    yields.push_back(rewriter.getRemappedValue(mapping.lookup(value)));
  }

  if constexpr (std::is_same_v<YieldOpType, scf::ConditionOp>) {
    auto condition =
        rewriter.getRemappedValue(mapping.lookup(oldTerminator->getOperand(0)));
    rewriter.replaceOpWithNewOp<YieldOpType>(oldTerminator, condition, yields);
  } else {
    rewriter.replaceOpWithNewOp<YieldOpType>(oldTerminator, yields);
  }
}

/// Resolve the reference represented by a forwarded or updated classical array.
static Value forwardedRegister(Value value, Block& block, ValueRange inputs,
                               ConversionPatternRewriter& rewriter) {
  while (auto* update = value.getDefiningOp()) {
    // For conversion requires stack-array results to retain their input
    // storage.
    if (auto loop = dyn_cast<jeff::ForOp>(update);
        loop && isa<MemRefType>(getClassicalStorageType(value.getType()))) {
      value = loop.getInValues()[cast<OpResult>(value).getResultNumber()];
      continue;
    }
    if (!isa<jeff::IntArraySetIndexOp, jeff::FloatArraySetIndexOp>(update)) {
      break;
    }
    value = update->getOperand(0);
  }
  if (auto argument = dyn_cast<BlockArgument>(value);
      argument && argument.getOwner() == &block) {
    return inputs[argument.getArgNumber()];
  }
  if (auto selection = value.getDefiningOp<jeff::SwitchOp>()) {
    if (!selection.getSelection().getType().isInteger(1) ||
        selection.getBranches().size() != 2) {
      return {};
    }
    // Boolean cases are exhaustive. Resolve their common input before
    // following it into the enclosing region.
    Value input;
    const auto resultIndex = cast<OpResult>(value).getResultNumber();
    for (auto& region : selection.getBranches()) {
      auto reference = forwardedRegister(
          region.front().getTerminator()->getOperand(resultIndex),
          region.front(), selection.getInValues(), rewriter);
      if (!reference || (input && input != reference)) {
        return {};
      }
      input = reference;
    }
    return forwardedRegister(input, block, inputs, rewriter);
  }
  auto mapped = rewriter.getRemappedValue(value);
  return mapped && isa<cbit::RegisterType, MemRefType>(mapped.getType())
             ? mapped
             : Value{};
}

namespace {

/// Converts jeff.int_array_const1 to cbit.alloc + cbit.store
struct ConvertJeffIntArrayConst1OpToCBit final
    : OpConversionPattern<jeff::IntArrayConst1Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::IntArrayConst1Op op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    const auto registerType = getCBitType(op.getType());
    if (!registerType) {
      return failure();
    }
    auto reg = cbit::AllocOp::create(rewriter, op.getLoc(), registerType,
                                     cbit::Initialization::Zero);
    Value trueValue;
    for (const auto [i, bit] : llvm::enumerate(op.getInArray())) {
      if (!bit) {
        continue;
      }
      if (!trueValue) {
        trueValue = arith::ConstantIntOp::create(rewriter, op.getLoc(), 1, 1);
      }
      auto index = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                  static_cast<int64_t>(i));
      cbit::StoreOp::create(rewriter, op.getLoc(), trueValue, reg, index);
    }
    rewriter.replaceOp(op, reg);
    return success();
  }
};

/// Materialize numeric literals in local storage.
template <typename ConstOp>
struct ConvertJeffArrayConst final : OpConversionPattern<ConstOp> {
  using OpConversionPattern<ConstOp>::OpConversionPattern;
  using typename OpConversionPattern<ConstOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ConstOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto storageType =
        getClassicalStorageType(op.getType(), this->getTypeConverter());
    if (!storageType || op.getType().getDimSize(0) !=
                            static_cast<int64_t>(op.getInArray().size())) {
      return failure();
    }
    auto elements =
        DenseElementsAttr::get(op.getType(), op.getInArrayAttr().asArrayRef());
    if (auto type = dyn_cast<MemRefType>(storageType);
        type && elements.getNumElements() > 16) {
      auto array = memref::AllocaOp::create(rewriter, op.getLoc(), type);
      auto constant =
          arith::ConstantOp::create(rewriter, op.getLoc(), elements);
      bufferization::MaterializeInDestinationOp::create(
          rewriter, op.getLoc(), Type{}, constant, array,
          /*restrict=*/false, /*writable=*/true);
      rewriter.replaceOp(op, array);
      return success();
    }
    SmallVector<Value> values;
    for (auto element : elements.template getValues<Attribute>()) {
      values.push_back(arith::ConstantOp::create(rewriter, op.getLoc(),
                                                 cast<TypedAttr>(element)));
    }
    if (isa<FloatType>(op.getType().getElementType())) {
      rewriter.replaceOpWithNewOp<jeff::FloatArrayCreateOp>(op, op.getType(),
                                                            values);
    } else {
      rewriter.replaceOpWithNewOp<jeff::IntArrayCreateOp>(op, op.getType(),
                                                          values);
    }
    return success();
  }
};

template <typename CreateOp>
struct ConvertJeffArrayCreate final : OpConversionPattern<CreateOp> {
  using OpConversionPattern<CreateOp>::OpConversionPattern;
  using typename OpConversionPattern<CreateOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(CreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = getClassicalStorageType(op.getType(), this->getTypeConverter());
    if (!type || op.getType().getDimSize(0) !=
                     static_cast<int64_t>(adaptor.getInArray().size())) {
      return failure();
    }
    Value array;
    if (auto reg = dyn_cast<cbit::RegisterType>(type)) {
      array = cbit::AllocOp::create(rewriter, op.getLoc(), reg,
                                    cbit::Initialization::Zero);
    } else {
      array = memref::AllocaOp::create(rewriter, op.getLoc(),
                                       cast<MemRefType>(type));
    }
    for (auto [index, value] : llvm::enumerate(adaptor.getInArray())) {
      if (isa<cbit::RegisterType>(type) && getConstantIntValue(value) == 0) {
        continue;
      }
      auto offset =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), index);
      if (isa<cbit::RegisterType>(type)) {
        cbit::StoreOp::create(rewriter, op.getLoc(), value, array, offset);
      } else {
        memref::StoreOp::create(rewriter, op.getLoc(), value, array,
                                offset.getResult());
      }
    }
    rewriter.replaceOp(op, array);
    return success();
  }
};

template <typename LengthOp>
struct ConvertJeffArrayLength final : OpConversionPattern<LengthOp> {
  using OpConversionPattern<LengthOp>::OpConversionPattern;
  using typename OpConversionPattern<LengthOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(LengthOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = cast<RankedTensorType>(op.getInArray().getType());
    if (!type.hasStaticShape()) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(op, type.getDimSize(0),
                                                      32);
    return success();
  }
};

/// Convert zero-initialized arrays to classical storage.
template <typename ZeroOp>
struct ConvertJeffArrayZero final : OpConversionPattern<ZeroOp> {
  using OpConversionPattern<ZeroOp>::OpConversionPattern;
  using typename OpConversionPattern<ZeroOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ZeroOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto storageType =
        getClassicalStorageType(op.getType(), this->getTypeConverter());
    if (!storageType && !op.getType().hasStaticShape()) {
      return failure();
    }
    const auto length = getConstantIntValue(adaptor.getLength());
    if (!length || *length != op.getType().getDimSize(0)) {
      return rewriter.notifyMatchFailure(
          op, "array length must match its static result width");
    }
    if (!storageType) {
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(
          op, DenseElementsAttr::get(
                  op.getType(),
                  rewriter.getZeroAttr(op.getType().getElementType())));
      return success();
    }
    if (auto reg = dyn_cast<cbit::RegisterType>(storageType)) {
      rewriter.replaceOpWithNewOp<cbit::AllocOp>(op, reg,
                                                 cbit::Initialization::Zero);
      return success();
    }
    auto type = cast<MemRefType>(storageType);
    auto array = memref::AllocaOp::create(rewriter, op.getLoc(), type);
    auto zero = arith::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getZeroAttr(type.getElementType()));
    auto start = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 0);
    auto stop = arith::ConstantIndexOp::create(rewriter, op.getLoc(), *length);
    auto step = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 1);
    scf::ForOp::create(
        rewriter, op.getLoc(), start, stop, step, ValueRange{},
        [&](OpBuilder& builder, Location loc, Value index, ValueRange) {
          memref::StoreOp::create(builder, loc, zero, array, index);
          scf::YieldOp::create(builder, loc);
        });
    rewriter.replaceOp(op, array);
    return success();
  }
};

/// Convert array updates in place unless the old SSA value remains live.
template <typename SetOp>
struct ConvertJeffArraySet final : OpConversionPattern<SetOp> {
  using typename OpConversionPattern<SetOp>::OpAdaptor;
  ConvertJeffArraySet(TypeConverter& converter, MLIRContext* context,
                      const DenseSet<Operation*>& shared)
      : OpConversionPattern<SetOp>(converter, context, PatternBenefit(2)),
        shared(shared) {}
  const DenseSet<Operation*>& shared;

  LogicalResult
  matchAndRewrite(SetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto reg = adaptor.getInArray();
    if (!isa<cbit::RegisterType, MemRefType>(reg.getType())) {
      return failure();
    }
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    if (auto type = dyn_cast<MemRefType>(reg.getType())) {
      if (shared.contains(op)) {
        auto snapshot = memref::AllocaOp::create(rewriter, op.getLoc(), type);
        memref::CopyOp::create(rewriter, op.getLoc(), reg, snapshot);
        reg = snapshot;
      }
      memref::StoreOp::create(rewriter, op.getLoc(), adaptor.getValue(), reg,
                              index);
      rewriter.replaceOp(op, reg);
      return success();
    }
    if (shared.contains(op)) {
      auto type = cast<cbit::RegisterType>(reg.getType());
      auto snapshot = cbit::ReadOp::create(
          rewriter, op.getLoc(),
          rewriter.getIntegerType(static_cast<unsigned>(type.getWidth())), reg);
      reg = cbit::AllocOp::create(rewriter, op.getLoc(), type,
                                  cbit::Initialization::Zero);
      cbit::WriteOp::create(rewriter, op.getLoc(), snapshot, reg);
    }
    cbit::StoreOp::create(rewriter, op.getLoc(), adaptor.getValue(), reg,
                          index);
    rewriter.replaceOp(op, reg);
    return success();
  }
};

/// The schema's right shift is logical, independently of operand signedness.
struct ConvertJeffLogicalShift final : OpConversionPattern<jeff::IntBinaryOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(jeff::IntBinaryOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (op.getOp() != jeff::IntBinaryOperation::_shr) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<arith::ShRUIOp>(op, adaptor.getA(),
                                                adaptor.getB());
    return success();
  }
};

/// Convert array accesses to classical loads.
template <typename GetOp>
struct ConvertJeffArrayGet final : OpConversionPattern<GetOp> {
  using OpConversionPattern<GetOp>::OpConversionPattern;
  using typename OpConversionPattern<GetOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(GetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto reg = adaptor.getInArray();
    if (!isa<cbit::RegisterType, MemRefType>(reg.getType())) {
      return failure();
    }
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    if (isa<MemRefType>(reg.getType())) {
      rewriter.replaceOpWithNewOp<memref::LoadOp>(op, reg, index);
    } else {
      rewriter.replaceOpWithNewOp<cbit::LoadOp>(op, op.getType(), reg, index);
    }
    return success();
  }
};

/// Converts jeff.qureg_alloc to qtensor.alloc
struct ConvertJeffQuregAllocOpToQCO final
    : OpConversionPattern<jeff::QuregAllocOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QuregAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto sizeValue = getConstantIntValue(adaptor.getNumQubits());
    auto tensorType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    Value size;
    if (sizeValue.has_value()) {
      size = arith::ConstantOp::create(rewriter, op.getLoc(),
                                       rewriter.getIndexAttr(*sizeValue))
                 .getResult();
    } else {
      size = toIndex(op.getLoc(), adaptor.getNumQubits(), rewriter);
    }
    rewriter.replaceOpWithNewOp<qtensor::AllocOp>(op, tensorType, size);
    return success();
  }
};

/// Converts jeff.qureg_extract_index to qtensor.extract
struct ConvertJeffQuregExtractIndexOpToQCO final
    : OpConversionPattern<jeff::QuregExtractIndexOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QuregExtractIndexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    rewriter.replaceOpWithNewOp<qtensor::ExtractOp>(op, adaptor.getInQreg(),
                                                    index);
    return success();
  }
};

/// Converts jeff.qureg_insert_index to qtensor.insert
struct ConvertJeffQuregInsertIndexOpToQCO final
    : OpConversionPattern<jeff::QuregInsertIndexOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QuregInsertIndexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    rewriter.replaceOpWithNewOp<qtensor::InsertOp>(op, adaptor.getInQubit(),
                                                   adaptor.getInQreg(), index);
    return success();
  }
};

/// Converts jeff.qureg_free_zero to qtensor.dealloc
struct ConvertJeffQuregFreeZeroOpToQCO final
    : OpConversionPattern<jeff::QuregFreeZeroOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QuregFreeZeroOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<qtensor::DeallocOp>(op, adaptor.getQreg());
    return success();
  }
};

/// Restore tagged physical sites and lower ordinary qubit allocations.
struct ConvertJeffQubitAllocOpToQCO final
    : OpConversionPattern<jeff::QubitAllocOp> {
  ConvertJeffQubitAllocOpToQCO(TypeConverter& converter, MLIRContext* ctx,
                               const DenseMap<Operation*, int64_t>& sites)
      : OpConversionPattern(converter, ctx), sites_(sites) {}
  const DenseMap<Operation*, int64_t>& sites_;

  LogicalResult
  matchAndRewrite(jeff::QubitAllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    if (auto site = sites_.find(op); site != sites_.end()) {
      rewriter.replaceOpWithNewOp<StaticOp>(op, site->second);
      return success();
    }
    rewriter.replaceOpWithNewOp<AllocOp>(op);
    return success();
  }
};

/// Converts jeff.qubit_free to qco.reset + qco.sink
struct ConvertJeffQubitFreeOpToQCO final
    : OpConversionPattern<jeff::QubitFreeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QubitFreeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto resetOp = ResetOp::create(rewriter, op.getLoc(), adaptor.getInQubit());
    rewriter.replaceOpWithNewOp<SinkOp>(op, resetOp.getQubitOut());
    return success();
  }
};

/// Converts jeff.qubit_free_zero to qco.sink
struct ConvertJeffQubitFreeZeroOpToQCO final
    : OpConversionPattern<jeff::QubitFreeZeroOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QubitFreeZeroOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<SinkOp>(op, adaptor.getInQubit());
    return success();
  }
};

/// Converts jeff.qubit_measure to qco.measure + qco.sink
struct ConvertJeffQubitMeasureOpToQCO final
    : OpConversionPattern<jeff::QubitMeasureOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QubitMeasureOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto loc = op.getLoc();
    auto measureOp = MeasureOp::create(rewriter, loc, adaptor.getInQubit());
    SinkOp::create(rewriter, loc, measureOp.getQubitOut());
    rewriter.replaceOp(op, measureOp.getResult());
    return success();
  }
};

/// Converts jeff.qubit_measure_nd to qco.measure
struct ConvertJeffQubitMeasureNDOpToQCO final
    : OpConversionPattern<jeff::QubitMeasureNDOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QubitMeasureNDOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<MeasureOp>(op, adaptor.getInQubit());
    return success();
  }
};

/// Converts jeff.qubit_reset to qco.reset
struct ConvertJeffQubitResetOpToQCO final
    : OpConversionPattern<jeff::QubitResetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QubitResetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<ResetOp>(op, adaptor.getInQubit());
    return success();
  }
};

/// Converts jeff.gphase to qco.gphase
struct ConvertJeffGPhaseOpToQCO final : OpConversionPattern<jeff::GPhaseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::GPhaseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (!isModified(op)) {
      rewriter.replaceOpWithNewOp<GPhaseOp>(op, op.getRotation());
    } else {
      auto lambda = [&](ValueRange /*targets*/) -> SmallVector<Value> {
        GPhaseOp::create(rewriter, op.getLoc(), op.getRotation());
        return {};
      };
      createModified(op, rewriter, adaptor.getInCtrlQubits(), {}, lambda);
    }

    return success();
  }
};

/// Converts one-target, zero-parameter jeff gate to QCO
template <typename JeffOpType, typename QCOOpType>
struct ConvertJeffOneTargetZeroParameterToQCO final
    : OpConversionPattern<JeffOpType> {
  using OpConversionPattern<JeffOpType>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(JeffOpType op, JeffOpType::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    return createGateFromJeffArity<QCOOpType, JeffOpType, 1, 0>(
        op, rewriter, adaptor.getInCtrlQubits(), adaptor.getInQubit());
  }
};

/// Converts one-target, one-parameter jeff gate to QCO
template <typename JeffOpType, typename QCOOpType>
struct ConvertJeffOneTargetOneParameterToQCO final
    : OpConversionPattern<JeffOpType> {
  using OpConversionPattern<JeffOpType>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(JeffOpType op, JeffOpType::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    return createGateFromJeffArity<QCOOpType, JeffOpType, 1, 1>(
        op, rewriter, adaptor.getInCtrlQubits(), adaptor.getInQubit(),
        op.getRotation());
  }
};

/// Converts jeff.u to qco.u
struct ConvertJeffUOpToQCO final : OpConversionPattern<jeff::UOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::UOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    return createGateFromJeffArity<UOp, jeff::UOp, 1, 3>(
        op, rewriter, adaptor.getInCtrlQubits(), adaptor.getInQubit(),
        {op.getTheta(), op.getPhi(), op.getLambda()});
  }
};

/// Converts jeff.swap to qco.swap
struct ConvertJeffSwapOpToQCO final : OpConversionPattern<jeff::SwapOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::SwapOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    return createGateFromJeffArity<SWAPOp, jeff::SwapOp, 2, 0>(
        op, rewriter, adaptor.getInCtrlQubits(),
        {adaptor.getInQubitOne(), adaptor.getInQubitTwo()});
  }
};

/// Converts jeff.custom to the corresponding QCO operation
///
/// @par Example:
/// ```mlir
/// %q_out:2 = jeff.custom "iswap"() {is_adjoint = false, num_ctrls = 0 : i8,
/// power = 1 : i8} %q0_in, %q1_in : !jeff.qubit, !jeff.qubit
/// ```
/// is converted to
/// ```mlir
/// %q0_out, %q1_out = qco.iswap %q0_in, %q1_in : !qco.qubit, !qco.qubit ->
/// !qco.qubit, !qco.qubit
/// ```
struct ConvertJeffCustomOpToQCO final : OpConversionPattern<jeff::CustomOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::CustomOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto controls = adaptor.getInCtrlQubits();
    auto targets = adaptor.getInTargetQubits();
    auto params = op.getParams();
    auto name = op.getName();

    if (name == "barrier") {
      if (!params.empty()) {
        return rewriter.notifyMatchFailure(
            op, "Custom barrier operations must not have parameters");
      }
      createBarrierOp(op, adaptor, rewriter);
      return success();
    }
    // jeff spells the standard gates it lacks as custom operations.
    using Converter =
        LogicalResult (*)(jeff::CustomOp&, ConversionPatternRewriter&,
                          ValueRange, ValueRange, ValueRange);
    const auto convert =
        llvm::StringSwitch<Converter>(name)
            .Case("sx", createGateFromJeffArity<SXOp, jeff::CustomOp, 1, 0>)
            .Case("r", createGateFromJeffArity<ROp, jeff::CustomOp, 1, 2>)
            .Case("iswap",
                  createGateFromJeffArity<iSWAPOp, jeff::CustomOp, 2, 0>)
            .Case("dcx", createGateFromJeffArity<DCXOp, jeff::CustomOp, 2, 0>)
            .Case("ecr", createGateFromJeffArity<ECROp, jeff::CustomOp, 2, 0>)
            .Case("xx_plus_yy",
                  createGateFromJeffArity<XXPlusYYOp, jeff::CustomOp, 2, 2>)
            .Case("xx_minus_yy",
                  createGateFromJeffArity<XXMinusYYOp, jeff::CustomOp, 2, 2>)
            .Case("rccx", createGateFromJeffArity<RCCXOp, jeff::CustomOp, 3, 0>)
            .Default(nullptr);
    if (convert != nullptr) {
      return convert(op, rewriter, controls, targets, params);
    }
    return rewriter.notifyMatchFailure(op,
                                       "Unsupported custom operation: " + name);
  }
};

/// Converts jeff.ppr to the corresponding QCO operation
///
/// @par Example:
/// ```mlir
/// %q_out:2 = jeff.ppr(%theta, [1, 1]) {is_adjoint = false, num_ctrls = 0 : i8,
/// power = 1 : i8} %q0_in, %q1_in : !jeff.qubit, !jeff.qubit
/// ```
/// is converted to
/// ```mlir
/// %q0_out, %q1_out = qco.rxx(%theta) %q0_in, %q1_in : !qco.qubit, !qco.qubit
/// ```
struct ConvertJeffPPROpToQCO final : OpConversionPattern<jeff::PPROp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::PPROp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto pauliGates = op.getPauliGates();
    auto targets = adaptor.getInQubits();
    auto controls = adaptor.getInCtrlQubits();
    if (pauliGates.size() != 2 || targets.size() != 2) {
      return rewriter.notifyMatchFailure(
          op, "Only PPR operations with exactly 2 Pauli gates are supported");
    }

    if (pauliGates[0] == 1 && pauliGates[1] == 1) {
      return createGateFromJeffArity<RXXOp, jeff::PPROp, 2, 1>(
          op, rewriter, controls, targets, op.getRotation());
    }
    if (pauliGates[0] == 2 && pauliGates[1] == 2) {
      return createGateFromJeffArity<RYYOp, jeff::PPROp, 2, 1>(
          op, rewriter, controls, targets, op.getRotation());
    }
    if (pauliGates[0] == 3 && pauliGates[1] == 1) {
      return createGateFromJeffArity<RZXOp, jeff::PPROp, 2, 1>(
          op, rewriter, controls, targets, op.getRotation());
    }
    if (pauliGates[0] == 3 && pauliGates[1] == 3) {
      return createGateFromJeffArity<RZZOp, jeff::PPROp, 2, 1>(
          op, rewriter, controls, targets, op.getRotation());
    }

    return rewriter.notifyMatchFailure(op, "Unsupported PPR operation");
  }
};

/// Converts jeff.switch to qco.if
///
/// @par Example:
/// ```mlir
/// %q_out = jeff.switch(%condition) : i1 -> (!jeff.qubit)
/// case 0 args(%a = %q_in) {
///   %jeff.yield %a : !jeff.qubit
/// }
/// case 1 args(%a = %q_in) {
///   %q_res = jeff.x {is_adjoint = false, num_ctrls = 0 : i8, power = 1 : i8}
///   %a
/// : !jeff.qubit
///   jeff.yield %q_res : !jeff.qubit
/// }
/// default args(%a = %q_in) {
///   jeff.yield %a : !jeff.qubit
/// }
/// ```
/// is converted to
/// ```mlir
/// %q_out = qco.if %condition args(%a = %q_in) -> (!qco.qubit) {
///   %q_res = qco.x %a : !qco.qubit
///   qco.yield %q_res : !qco.qubit
/// } else args(%a = %q_in) {
///   qco.yield %a : !qco.qubit
/// }
/// ```
struct ConvertJeffSwitchOpToQCO final : OpConversionPattern<jeff::SwitchOp> {
  using OpConversionPattern::OpConversionPattern;

  /// Cloning a region exposes nested operations of the same kind.
  void initialize() { setHasBoundedRewriteRecursion(); }

  LogicalResult
  matchAndRewrite(jeff::SwitchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (!adaptor.getSelection().getType().isInteger(1)) {
      return rewriter.notifyMatchFailure(op, "qco.if requires an i1 selector");
    }
    if (op.getDefault().empty()) {
      return rewriter.notifyMatchFailure(op,
                                         "qco.if requires a default branch");
    }
    if (op.getBranches().size() != 2) {
      return rewriter.notifyMatchFailure(
          op, "qco.if requires exactly two branches");
    }

    auto inValues = adaptor.getInValues();

    SmallVector<Value> qubits;
    for (auto [argument, adapted] : llvm::zip_equal(
             op.getBranches()[0].front().getArguments(), inValues)) {
      if (isLinearType(argument.getType())) {
        qubits.push_back(adapted);
      }
    }
    SmallVector<Type> classicalTypes, linearTypes;
    SmallVector<unsigned> classicalIndices, linearIndices;
    SmallVector<Value> results(op.getNumResults());
    for (auto [index, type] : llvm::enumerate(op.getResultTypes())) {
      if (isLinearType(type)) {
        linearTypes.push_back(typeConverter->convertType(type));
        linearIndices.push_back(index);
      } else if (getClassicalStorageType(type, typeConverter)) {
        for (auto& region : op.getBranches()) {
          auto reference = forwardedRegister(
              region.front().getTerminator()->getOperand(index), region.front(),
              inValues, rewriter);
          if (!reference || (results[index] && results[index] != reference)) {
            return rewriter.notifyMatchFailure(
                op,
                "conditional array results must refer to the same enclosing "
                "storage");
          }
          results[index] = reference;
        }
      } else {
        classicalTypes.push_back(typeConverter->convertType(type));
        classicalIndices.push_back(index);
      }
    }
    if (linearTypes.size() != qubits.size()) {
      return rewriter.notifyMatchFailure(op,
                                         "conditional quantum allocations and "
                                         "deallocations are not supported");
    }
    auto qcoIf = IfOp::create(rewriter, op.getLoc(), classicalTypes,
                              linearTypes, adaptor.getSelection(), qubits);
    SmallVector<unsigned> yielded = classicalIndices;
    llvm::append_range(yielded, linearIndices);
    moveRegion<YieldOp>(op.getBranches()[0], qcoIf.getElseRegion(), rewriter,
                        typeConverter, inValues, yielded);
    moveRegion<YieldOp>(op.getBranches()[1], qcoIf.getThenRegion(), rewriter,
                        typeConverter, inValues, yielded);
    for (auto [index, result] : llvm::zip_equal(yielded, qcoIf.getResults())) {
      results[index] = result;
    }
    rewriter.replaceOp(op, results);

    return success();
  }
};

/// Converts jeff.for to scf.for
///
/// @par Example:
/// ```mlir
/// %reg_out = jeff.for %iv = %start to %stop step %step args(%a = %reg_in) ->
/// (!jeff.qureg<2>) : i32 {
///   %reg0, %q0 = jeff.qureg_extract_index(%iv) %a : (!jeff.qureg<2>, i32) ->
/// (!jeff.qureg<2>, !jeff.qubit)
///   %q1 = jeff.h {is_adjoint = false, num_ctrls = 0 : i8, power = 1 : i8} %q0
///   :
/// !jeff.qubit
///   %reg1 = jeff.qureg_insert_index(%iv) %reg0 %q1 : (!jeff.qureg<2>, i32,
/// !jeff.qubit) -> !jeff.qureg<2>
///   jeff.yield %reg1 : !jeff.qureg<2>
/// }
/// ```
/// is converted to
/// ```mlir
/// %reg_out = scf.for %iv = %start to %stop step %step iter_args(%a = %reg_in)
/// -> (tensor<2x!qco.qubit>) {
///   %reg0, %q0 = qtensor.extract %a[%iv] : tensor<2x!qco.qubit>
///   %q1 = qco.h %q0 : !qco.qubit
///   %reg1 = qtensor.insert %q1 into %reg0[%iv] : tensor<2x!qco.qubit>
///   scf.yield %reg1 : tensor<2x!qco.qubit>
/// }
/// ```
struct ConvertJeffForOpToQCO final : OpConversionPattern<jeff::ForOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& body = op.getBody().front();
    // Account for the induction variable when mapping body arguments.
    SmallVector<Value> inputs(1);
    llvm::append_range(inputs, adaptor.getInValues());
    for (auto [index, input] : llvm::enumerate(adaptor.getInValues())) {
      if (isa<MemRefType>(input.getType()) &&
          forwardedRegister(body.getTerminator()->getOperand(index), body,
                            inputs, rewriter) != input) {
        return rewriter.notifyMatchFailure(
            op, "for array results must update the same enclosing storage");
      }
    }
    auto loc = op.getLoc();

    auto start = toIndex(loc, adaptor.getStart(), rewriter);
    auto stop = toIndex(loc, adaptor.getStop(), rewriter);
    auto step = toIndex(loc, adaptor.getStep(), rewriter);

    auto scfFor = scf::ForOp::create(rewriter, loc, start, stop, step,
                                     adaptor.getInValues());

    auto* jeffBody = &op.getBody().front();
    auto* scfBody = scfFor.getBody();

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(scfBody);

    auto iv = arith::IndexCastOp::create(rewriter, loc,
                                         jeffBody->getArgument(0).getType(),
                                         scfFor.getInductionVar());
    SmallVector<Value> args = {iv.getResult()};
    for (auto arg : scfFor.getRegionIterArgs()) {
      args.push_back(arg);
    }

    rewriter.mergeBlocks(jeffBody, scfBody, args);

    rewriter.replaceOp(op, scfFor.getResults());
    return success();
  }
};

/// Converts jeff.while to scf.while
///
/// @par Example:
/// ```mlir
/// %targets_out = jeff.while : (!jeff.qubit) -> (!jeff.qubit) args(%arg0 = %q)
/// {
///   %q1, %cond = jeff.qubit_measure_nd %arg0 : !jeff.qubit, i1
///   jeff.yield %cond, %q1 : i1, !jeff.qubit
/// } args(%arg0) {
///   %q2 = jeff.h {is_adjoint = false, num_ctrls = 0 : i8, power = 1 : i8}
///   %arg0
///  : !jeff.qubit
///   jeff.yield %q2 : !jeff.qubit
///   }
/// ```
/// is converted to
/// ```mlir
/// %targets_out = scf.while (%arg0 = %q0) : (!qco.qubit) -> !qco.qubit {
///   %q1 = qco.measure %arg0 : !qco.qubit
///   scf.condition(%cond) %q1 : !qco.qubit
/// } do {
/// ^bb0(%arg0: !qco.qubit):
///   %q2 = qco.h %arg0 : !qco.qubit
///   scf.yield %q2 : !qco.qubit
/// }
/// ```
struct ConvertJeffWhileOpToQCO final : OpConversionPattern<jeff::WhileOp> {
  using OpConversionPattern::OpConversionPattern;

  /// Cloning a region exposes nested operations of the same kind.
  void initialize() { setHasBoundedRewriteRecursion(); }

  LogicalResult
  matchAndRewrite(jeff::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto inValues = adaptor.getInValues();

    SmallVector<Value> inits;
    SmallVector<unsigned> yieldIndices, conditionIndices;
    auto& before = op.getBefore().front();
    auto& after = op.getAfter().front();
    SmallVector<bool> capturedInputs(inValues.size(), false);
    SmallVector<bool> capturedOutputs(op.getNumResults(), false);
    SmallVector<Value> results(op.getNumResults());
    for (auto [index, input] : llvm::enumerate(before.getArguments())) {
      if (isLinearType(input.getType()) ||
          getClassicalStorageType(input.getType(), typeConverter)) {
        continue;
      }
      auto afterArgument =
          dyn_cast<BlockArgument>(after.getTerminator()->getOperand(index));
      if (!afterArgument || afterArgument.getOwner() != &after) {
        continue;
      }
      const auto output = afterArgument.getArgNumber();
      if (before.getTerminator()->getOperand(output + 1) == input) {
        capturedInputs[index] = true;
        capturedOutputs[output] = true;
        results[output] = inValues[index];
      }
    }
    for (auto [index, pair] :
         llvm::enumerate(llvm::zip_equal(before.getArguments(), inValues))) {
      auto [argument, adapted] = pair;
      if (!getClassicalStorageType(argument.getType(), typeConverter) &&
          !capturedInputs[index]) {
        inits.push_back(adapted);
        yieldIndices.push_back(index);
      }
    }
    SmallVector<Type> outTypes;
    for (auto [index, type] : llvm::enumerate(op.getResultTypes())) {
      if (getClassicalStorageType(type, typeConverter)) {
        results[index] =
            forwardedRegister(before.getTerminator()->getOperand(index + 1),
                              before, inValues, rewriter);
        if (!results[index]) {
          return rewriter.notifyMatchFailure(
              op, "while array exit value must refer to enclosing storage");
        }
      } else if (!capturedOutputs[index]) {
        outTypes.push_back(typeConverter->convertType(type));
        conditionIndices.push_back(index + 1);
      }
    }
    for (auto [index, input] : llvm::enumerate(before.getArguments())) {
      if (getClassicalStorageType(input.getType(), typeConverter) &&
          forwardedRegister(after.getTerminator()->getOperand(index), after,
                            results, rewriter) != inValues[index]) {
        return rewriter.notifyMatchFailure(
            op, "while array backedge must update the same enclosing storage");
      }
    }
    auto scfWhile =
        scf::WhileOp::create(rewriter, op.getLoc(), outTypes, inits);
    for (auto [index, result] :
         llvm::zip_equal(conditionIndices, scfWhile.getResults())) {
      results[index - 1] = result;
    }
    // Each region has its own argument tuple; storage references remain
    // captures.
    moveRegion<scf::ConditionOp>(op.getBefore(), scfWhile.getBefore(), rewriter,
                                 typeConverter, inValues, conditionIndices,
                                 capturedInputs);
    moveRegion<scf::YieldOp>(op.getAfter(), scfWhile.getAfter(), rewriter,
                             typeConverter, results, yieldIndices,
                             capturedOutputs);
    rewriter.replaceOp(op, results);

    return success();
  }
};

/// Converts jeff.yield to QCO
struct ConvertJeffYieldOpToQCO final : OpConversionPattern<jeff::YieldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
    return success();
  }
};

/// Type converter for jeff-to-QCO conversion
///
/// Converts `!jeff.qubit` to `!qco.qubit` and `!jeff.qureg` to
/// `!tensor<?x!qco.qubit>`.
class JeffToQCOTypeConverter final : public TypeConverter {
public:
  explicit JeffToQCOTypeConverter(MLIRContext* ctx, bool preserveArrayValues) {
    // Identity conversion for all types by default
    addConversion([](Type type) { return type; });

    addConversion([ctx](jeff::QubitType /*type*/) -> Type {
      return QubitType::get(ctx);
    });

    addConversion([ctx](jeff::QuregType type) -> Type {
      return RankedTensorType::get({type.getLength()}, QubitType::get(ctx));
    });

    addConversion([preserveArrayValues](RankedTensorType type) -> Type {
      if (preserveArrayValues && !getCBitType(type)) {
        return type;
      }
      if (const auto registerType = getClassicalStorageType(type)) {
        return registerType;
      }
      return type;
    });
  }
};

/// Pass for converting jeff operations to QCO operations
struct JeffToQCO final : impl::JeffToQCOBase<JeffToQCO> {
  using JeffToQCOBase::JeffToQCOBase;

protected:
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto moduleOp = getOperation();
    auto entryPoint = getEntryPoint(moduleOp);
    if (failed(entryPoint)) {
      signalPassFailure();
      return;
    }

    if (!llvm::hasSingleElement(entryPoint->getBody()) ||
        !isa<func::ReturnOp>(entryPoint->getBody().front().getTerminator())) {
      entryPoint->emitError("jeff-to-QCO conversion requires a single-block "
                            "entry function ending in func.return");
      signalPassFailure();
      return;
    }

    // Arrays crossing function boundaries must not expose stack storage.
    const bool preserveArrayValues = llvm::any_of(
        moduleOp.getOps<func::FuncOp>(), [](func::FuncOp function) {
          const auto isArrayValue = [](Type type) {
            return isa<RankedTensorType>(type) && !getCBitType(type);
          };
          return llvm::any_of(function.getArgumentTypes(), isArrayValue) ||
                 llvm::any_of(function.getResultTypes(), isArrayValue);
        });
    JeffToQCOTypeConverter typeConverter(context, preserveArrayValues);
    DenseSet<Operation*> sharedArrayUpdates;
    DenseSet<int64_t> claimedSites;
    DenseMap<Operation*, int64_t> staticSites;
    size_t quantumAllocations = 0;
    const auto unsupportedInputs = moduleOp.walk([&](Operation* operation) {
      if (auto alloc = dyn_cast<jeff::QubitAllocOp>(operation)) {
        if (failed(readStaticSite(alloc, entryPoint->getBody().front(),
                                  claimedSites, staticSites))) {
          return WalkResult::interrupt();
        }
        ++quantumAllocations;
      } else if (isa<jeff::QuregAllocOp>(operation)) {
        ++quantumAllocations;
      }
      if (auto constant = dyn_cast<jeff::IntArrayConst1Op>(operation);
          constant && getCBitType(constant.getType()) &&
          std::cmp_not_equal(constant.getInArray().size(),
                             constant.getType().getDimSize(0))) {
        constant.emitError("CBit array element count must match its static "
                           "result width");
        return WalkResult::interrupt();
      }
      if (auto create = dyn_cast<jeff::IntArrayCreateOp>(operation);
          create && getCBitType(create.getType())) {
        if (llvm::any_of(create.getInArray().getTypes(),
                         [](Type type) { return !type.isInteger(1); })) {
          create.emitError("CBit arrays require i1 elements");
          return WalkResult::interrupt();
        }
        if (std::cmp_not_equal(create.getInArray().size(),
                               create.getType().getDimSize(0))) {
          create.emitError("CBit array element count must match its static "
                           "result width");
          return WalkResult::interrupt();
        }
      }
      if (isa<jeff::IntArraySetIndexOp, jeff::FloatArraySetIndexOp>(
              operation) &&
          getClassicalStorageType(operation->getOperand(0).getType(),
                                  &typeConverter) &&
          needsArrayCopy(operation->getOperand(0), operation)) {
        if (rematerializeArrayLiteral(operation->getOpOperand(0))) {
          return WalkResult::advance();
        }
        if (operation->getParentOfType<jeff::SwitchOp>() ||
            operation->getParentOfType<jeff::WhileOp>() ||
            (operation->getParentOfType<jeff::ForOp>() &&
             isa<MemRefType>(typeConverter.convertType(
                 operation->getOperand(0).getType())))) {
          operation->emitError(
              "live old array values inside this jeff control-flow "
              "region are not supported");
          return WalkResult::interrupt();
        }
        sharedArrayUpdates.insert(operation);
      }
      // shortcut: computed arrays cannot remain live across mutating regions
      // until region arguments track distinct array values.
      if (isa<jeff::SwitchOp, jeff::ForOp, jeff::WhileOp>(operation) &&
          llvm::any_of(operation->getOperands(), [&](Value value) {
            return getClassicalStorageType(value.getType(), &typeConverter) &&
                   needsArrayCopy(value, operation);
          })) {
        bool updatesArray = false;
        operation->walk([&](Operation* update) {
          updatesArray |=
              isa<jeff::IntArraySetIndexOp, jeff::FloatArraySetIndexOp>(
                  update) &&
              static_cast<bool>(getClassicalStorageType(
                  update->getOperand(0).getType(), &typeConverter));
        });
        if (updatesArray) {
          for (auto& operand : operation->getOpOperands()) {
            if (needsArrayCopy(operand.get(), operation)) {
              static_cast<void>(rematerializeArrayLiteral(operand));
            }
          }
          if (llvm::any_of(operation->getOperands(), [&](Value value) {
                return getClassicalStorageType(value.getType(),
                                               &typeConverter) &&
                       needsArrayCopy(value, operation);
              })) {
            operation->emitError("live old array values across jeff control "
                                 "flow are not supported");
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::advance();
    });
    if (unsupportedInputs.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (!staticSites.empty() && staticSites.size() != quantumAllocations) {
      moduleOp.emitError("cannot mix static and dynamic qubit allocations");
      signalPassFailure();
      return;
    }
    ConversionTarget target(*context);
    RewritePatternSet patterns(context);

    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (failed(deserializeInputNames(function))) {
        signalPassFailure();
        return;
      }
      if (function == *entryPoint) {
        function.setPublic();
        mqt::setEntryPoint(function);
        continue;
      }
      if (llvm::any_of(function.getArgumentTypes(), [&](Type type) {
            return isa<cbit::RegisterType, MemRefType>(
                typeConverter.convertType(type));
          })) {
        function.emitError("classical register arguments in helper functions "
                           "are not supported");
        signalPassFailure();
        return;
      }
      // A jeff module is a complete program with one external entry point.
      function.setPrivate();
    }

    // Configure conversion target
    target.addIllegalDialect<jeff::JeffDialect>();
    target.addLegalDialect<cbit::CBitDialect, QCODialect,
                           qtensor::QTensorDialect, arith::ArithDialect,
                           bufferization::BufferizationDialect,
                           math::MathDialect, tensor::TensorDialect,
                           scf::SCFDialect, memref::MemRefDialect>();

    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(
        [&](Operation* op) { return typeConverter.isLegal(op); });

    // Register operation conversion patterns
    jeff::populateJeffToNativeConversionPatterns(patterns);
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);
    patterns.add<ConvertJeffArraySet<jeff::IntArraySetIndexOp>,
                 ConvertJeffArraySet<jeff::FloatArraySetIndexOp>>(
        typeConverter, context, sharedArrayUpdates);
    patterns.add<ConvertJeffIntArrayConst1OpToCBit>(typeConverter, context,
                                                    PatternBenefit(3));
    patterns.add<ConvertJeffArrayZero<jeff::IntArrayZeroOp>,
                 ConvertJeffArrayZero<jeff::FloatArrayZeroOp>,
                 ConvertJeffLogicalShift,
                 ConvertJeffArrayGet<jeff::IntArrayGetIndexOp>,
                 ConvertJeffArrayGet<jeff::FloatArrayGetIndexOp>,
                 ConvertJeffArrayConst<jeff::IntArrayConst1Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst8Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst16Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst32Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst64Op>,
                 ConvertJeffArrayConst<jeff::FloatArrayConst32Op>,
                 ConvertJeffArrayConst<jeff::FloatArrayConst64Op>,
                 ConvertJeffArrayCreate<jeff::IntArrayCreateOp>,
                 ConvertJeffArrayCreate<jeff::FloatArrayCreateOp>,
                 ConvertJeffArrayLength<jeff::IntArrayLengthOp>,
                 ConvertJeffArrayLength<jeff::FloatArrayLengthOp>>(
        typeConverter, context, PatternBenefit(2));
    patterns.add<ConvertJeffQubitAllocOpToQCO>(typeConverter, context,
                                               staticSites);
    patterns.add<
        ConvertJeffQuregAllocOpToQCO, ConvertJeffQuregExtractIndexOpToQCO,
        ConvertJeffQuregInsertIndexOpToQCO, ConvertJeffQuregFreeZeroOpToQCO,
        ConvertJeffQubitFreeOpToQCO, ConvertJeffQubitFreeZeroOpToQCO,
        ConvertJeffQubitMeasureOpToQCO, ConvertJeffQubitMeasureNDOpToQCO,
        ConvertJeffQubitResetOpToQCO, ConvertJeffGPhaseOpToQCO,
        ConvertJeffOneTargetZeroParameterToQCO<jeff::IOp, IdOp>,
        ConvertJeffOneTargetZeroParameterToQCO<jeff::XOp, XOp>,
        ConvertJeffOneTargetZeroParameterToQCO<jeff::YOp, YOp>,
        ConvertJeffOneTargetZeroParameterToQCO<jeff::ZOp, ZOp>,
        ConvertJeffOneTargetZeroParameterToQCO<jeff::HOp, HOp>,
        ConvertJeffOneTargetZeroParameterToQCO<jeff::SOp, SOp>,
        ConvertJeffOneTargetZeroParameterToQCO<jeff::TOp, TOp>,
        ConvertJeffOneTargetOneParameterToQCO<jeff::RxOp, RXOp>,
        ConvertJeffOneTargetOneParameterToQCO<jeff::RyOp, RYOp>,
        ConvertJeffOneTargetOneParameterToQCO<jeff::RzOp, RZOp>,
        ConvertJeffOneTargetOneParameterToQCO<jeff::R1Op, POp>,
        ConvertJeffUOpToQCO, ConvertJeffSwapOpToQCO, ConvertJeffCustomOpToQCO,
        ConvertJeffPPROpToQCO, ConvertJeffSwitchOpToQCO, ConvertJeffForOpToQCO,
        ConvertJeffWhileOpToQCO, ConvertJeffYieldOpToQCO>(typeConverter,
                                                          context);

    // Apply the conversion
    if (applyPartialConversion(moduleOp, target, std::move(patterns))
            .failed()) {
      signalPassFailure();
      return;
    }

    if (failed(deserializeLayout(moduleOp, discardLayout))) {
      signalPassFailure();
      return;
    }
    moduleOp->removeAttr("jeff.entrypoint");
    moduleOp->removeAttr("jeff.strings");
    moduleOp->removeAttr("jeff.tool");
    moduleOp->removeAttr("jeff.toolVersion");
    moduleOp->removeAttr("jeff.version");
    moduleOp->removeAttr("jeff.versionMinor");
    moduleOp->removeAttr("jeff.versionPatch");
  }
};

} // namespace

} // namespace mlir
