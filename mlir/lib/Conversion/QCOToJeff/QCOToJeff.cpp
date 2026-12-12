/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToJeff/QCOToJeff.h"

#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/IntegerExpressions.h"

#include "jeff/Conversion/NativeToJeff/NativeToJeff.h"
#include "jeff/IR/JeffDialect.h"
#include "jeff/IR/JeffOps.h"
#include "jeff/Translation/Metadata.hpp"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/ComposeSubView.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace mlir {

using namespace qco;

#define GEN_PASS_DEF_QCOTOJEFF
#include "mqt/Conversion/QCOToJeff/QCOToJeff.h.inc"

constexpr size_t MAX_JEFF_CONTROLS = std::numeric_limits<uint8_t>::max();

/// Fixed contiguous storage can be flattened into jeff's one-dimensional
/// arrays.
static std::optional<int64_t> arraySize(MemRefType type) {
  if (!type.hasStaticShape() || !type.getLayout().isIdentity() ||
      type.getMemorySpace() ||
      !(isa<IntegerType>(type.getElementType()) ||
        type.getElementType().isF32() || type.getElementType().isF64())) {
    return std::nullopt;
  }
  int64_t size = llvm::is_contained(type.getShape(), 0) ? 0 : 1;
  for (auto dimension : type.getShape()) {
    if (dimension > std::numeric_limits<int32_t>::max() ||
        (dimension != 0 &&
         size > std::numeric_limits<int32_t>::max() / dimension)) {
      return std::nullopt;
    }
    size *= dimension;
  }
  return size;
}

/// Create a named `jeff` text metadata entry.
static FailureOr<DictionaryAttr>
createTextMetadata(Location loc, StringRef name, StringRef text) {
  auto payload = jeff::serializeTextMetadata(loc, text);
  if (failed(payload)) {
    return failure();
  }
  Builder builder(loc.getContext());
  return builder.getDictionaryAttr({
      builder.getNamedAttr("name", builder.getStringAttr(name)),
      builder.getNamedAttr("value", *payload),
  });
}

/// Preserve unrelated metadata when replacing a named text entry.
template <typename Owner>
static LogicalResult setTextMetadata(Owner owner, Location loc, StringRef key,
                                     StringRef text) {
  auto existing = jeff::getMetadata(owner);
  if (failed(existing)) {
    return failure();
  }
  auto replacement = createTextMetadata(loc, key, text);
  if (failed(replacement)) {
    return failure();
  }
  SmallVector<Attribute> entries;
  if (*existing) {
    llvm::copy_if(*existing, std::back_inserter(entries), [&](Attribute entry) {
      return cast<DictionaryAttr>(entry).getAs<StringAttr>("name").getValue() !=
             key;
    });
  }
  entries.push_back(*replacement);
  return jeff::setMetadata(owner, ArrayAttr::get(loc.getContext(), entries));
}

/// Store the module layout as JSON in a Cap'n Proto Text payload.
static LogicalResult serializeLayout(ModuleOp moduleOp) {
  auto attr = moduleOp->getAttr(mqt::kLayoutAttr);
  if (!attr) {
    return success();
  }
  auto layout =
      mqt::QubitLayout::fromAttr(attr, [&] { return moduleOp.emitError(); });
  if (failed(layout)) {
    return failure();
  }
  llvm::json::Object object{
      {"initial", layout->initial},
      {"input_count", layout->inputCount},
  };
  if (layout->routing) {
    object["routing"] = *layout->routing;
  }
  if (layout->sites) {
    object["sites"] = *layout->sites;
  }
  std::string text;
  llvm::raw_string_ostream(text) << llvm::json::Value(std::move(object));
  if (failed(setTextMetadata(moduleOp.getOperation(), moduleOp.getLoc(),
                             mqt::kLayoutAttr, text))) {
    return failure();
  }
  moduleOp->removeAttr(mqt::kLayoutAttr);
  return success();
}

/// Encode input names as jeff text metadata.
static LogicalResult serializeInputNames(func::FuncOp function) {
  const auto key = mqt::MQTDialect::InputNameAttrHelper::getNameStr();
  for (auto argument : function.getArguments()) {
    auto name =
        function.getArgAttrOfType<StringAttr>(argument.getArgNumber(), key);
    if (!name) {
      continue;
    }
    if (failed(setTextMetadata(argument, argument.getLoc(), key,
                               name.getValue()))) {
      return failure();
    }
  }
  return success();
}

namespace {

/// Qubit allocation mode
enum class AllocationMode : std::uint8_t {
  Unset,   //!< No allocation mode has been established yet.
  Static,  //!< The module uses static qubit allocation.
  Dynamic, //!< The module uses dynamic qubit allocation.
};

/// Tracks the current jeff array value for each mutable classical allocation.
class ClassicalRegisterSSAState {
public:
  /// Returns the source register represented by @p value, if any.
  [[nodiscard]] Value findRegister(Value value) const {
    value = resolveAlias(value);
    return isa<cbit::RegisterType, MemRefType>(value.getType()) ? value
                                                                : Value{};
  }

  /// Returns the register used by @p operation before operand conversion.
  [[nodiscard]] Value resolveRegisterUse(Operation* operation,
                                         Value regOrAlias) const {
    if (const auto it = operationRegisters.find(operation);
        it != operationRegisters.end()) {
      return it->second;
    }
    return resolveAlias(regOrAlias);
  }

  /// Returns the current array value of @p reg at @p anchor.
  [[nodiscard]] Value getCurrentValue(Value reg, Operation* anchor) const {
    for (auto* region = anchor->getParentRegion(); region != nullptr;
         region = region->getParentRegion()) {
      const auto regionIt = registerValues.find(region);
      if (regionIt == registerValues.end()) {
        continue;
      }
      if (const auto valueIt = regionIt->second.find(reg);
          valueIt != regionIt->second.end()) {
        return valueIt->second;
      }
    }
    return {};
  }

  /// Records @p value as the current value of @p reg at @p anchor.
  void setCurrentValue(Value reg, Value value, Operation* anchor) {
    registerValues[anchor->getParentRegion()][reg] = value;
  }

  /// Records @p value as the current value of @p reg in @p region.
  void setCurrentValue(Value reg, Value value, Region* region) {
    registerValues[region][reg] = value;
  }

  /// Records @p value as an SSA alias for @p reg.
  void addAlias(Value value, Value reg) { registerAliases[value] = reg; }

  /// Returns the register represented by @p value, if any.
  [[nodiscard]] Value getRegisterForAlias(Value value) const {
    const auto it = registerAliases.find(value);
    return it != registerAliases.end() ? it->second : Value{};
  }

  /// Returns the current register values recorded for @p region.
  [[nodiscard]] DenseMap<Value, Value>* getRegionValues(Region* region) {
    const auto it = registerValues.find(region);
    return it != registerValues.end() ? &it->second : nullptr;
  }

  /// Records source register operands before dialect conversion remaps them.
  void recordRegisterUses(Operation* root) {
    root->walk([&](Operation* operation) {
      if (isa<cbit::LoadOp, cbit::ReadOp, memref::LoadOp,
              bufferization::ToTensorOp>(operation)) {
        operationRegisters[operation] = operation->getOperand(0);
      } else if (isa<cbit::StoreOp, cbit::WriteOp, memref::StoreOp,
                     bufferization::MaterializeInDestinationOp>(operation)) {
        operationRegisters[operation] = operation->getOperand(1);
      }
    });
  }

private:
  /// Resolves an SSA alias to its source classical storage.
  [[nodiscard]] Value resolveAlias(Value value) const {
    const auto it = registerAliases.find(value);
    return it != registerAliases.end() ? it->second : value;
  }

  DenseMap<Region*, DenseMap<Value, Value>> registerValues;
  DenseMap<Value, Value> registerAliases;
  DenseMap<Operation*, Value> operationRegisters;
};

/// State object for tracking modifier information
struct LoweringState {
  // Module information
  SmallVector<std::string> strings;
  std::string entryPointName;

  // Modifier information
  bool inCtrlOp = false;
  bool inInvOp = false;
  bool inPowOp = false;
  CtrlOp ctrlOp;
  InvOp invOp;
  PowOp powOp;
  SmallVector<Value> controlsIn;
  SmallVector<Value> controlsOut;
  SmallVector<Value> targetsIn;
  SmallVector<Value> targetsOut;
  uint8_t power = 1;

  [[nodiscard]] bool inModifier() const {
    return inCtrlOp || inInvOp || inPowOp;
  }

  /// CBit register-to-jeff-array conversion state.
  ClassicalRegisterSSAState cbitState;

  /// The qubit allocation mode used in the module
  AllocationMode allocationMode = AllocationMode::Unset;

  /// Sets or validates the allocation mode, or emits an error if it conflicts.
  [[nodiscard]] LogicalResult ensureAllocationMode(AllocationMode requestedMode,
                                                   Operation* op) {
    if (allocationMode == AllocationMode::Unset) {
      allocationMode = requestedMode;
      return success();
    }
    if (allocationMode == requestedMode) {
      return success();
    }
    return op->emitOpError(
        "cannot mix static and dynamic qubit allocation modes in QCO program");
  }
};

/// Base class for conversion patterns that need access to the
/// LoweringState
///
/// @tparam OpType The QCO operation type to convert
template <typename OpType>
class StatefulOpConversionPattern : public OpConversionPattern<OpType> {

public:
  StatefulOpConversionPattern(TypeConverter& typeConverter,
                              MLIRContext* context, LoweringState* state)
      : OpConversionPattern<OpType>(typeConverter, context), state_(state) {}

  /// Returns the shared lowering state object
  [[nodiscard]] LoweringState& getState() const { return *state_; }

private:
  LoweringState* state_;
};

/// Base class for patterns that move a region into a jeff operation
///
/// `moveRegion` clones the operations of the source region, so a nested control
/// flow operation reaches the driver as a new operation of the same kind as the
/// one just matched. Without bounded rewrite recursion, the driver rejects it
/// with "pattern was already applied" and the outer operation fails to
/// legalize. The recursion terminates because each application moves one
/// nesting level of the original program into its jeff counterpart.
template <typename OpType>
class RegionMovingConversionPattern
    : public StatefulOpConversionPattern<OpType> {
public:
  RegionMovingConversionPattern(TypeConverter& typeConverter,
                                MLIRContext* context, LoweringState* state)
      : StatefulOpConversionPattern<OpType>(typeConverter, context, state) {
    this->setHasBoundedRewriteRecursion();
  }
};

} // namespace

/// Handles the results of a gate conversion
///
/// The original QCO operation is replaced or erased, and the state is updated.
///
/// @param op The original QCO operation
/// @param rewriter The pattern rewriter
/// @param state The lowering state
/// @param targetsOut The target qubits produced by the new operation
/// @param controlsOut The control qubits produced by the new operation
static void handleResult(Operation* op, ConversionPatternRewriter& rewriter,
                         LoweringState& state, ValueRange targetsOut,
                         ValueRange controlsOut) {
  if (!state.inModifier()) {
    rewriter.replaceOp(op, targetsOut);
  } else {
    rewriter.eraseOp(op);
    state.targetsOut = llvm::to_vector(targetsOut);
  }
  if (state.inCtrlOp) {
    state.controlsOut = llvm::to_vector(controlsOut);
  }
}

/// Use the full target list guaranteed by the modifier preflight.
template <size_t NumParams, typename OpAdaptorType>
[[nodiscard]] static ValueRange
getEffectiveTargetOperands(OpAdaptorType adaptor, LoweringState& state) {
  if (state.inModifier()) {
    return state.targetsIn;
  }
  return adaptor.getOperands().drop_back(NumParams);
}

/// Nested modifiers retain the enclosing modifier's full target list.
static void updateTargetsIn(ValueRange qubitsIn, LoweringState& state) {
  if (state.targetsIn.empty()) {
    state.targetsIn = llvm::to_vector(qubitsIn);
  }
}

/// Lowers QCO gates to matching jeff ops.
///
/// Uses `getEffectiveTargetOperands` and forwards target and parameter
/// indices into `JeffOpType::create`.
///
/// @tparam QCOOpType The QCO gate op type
/// @tparam JeffOpType The jeff op type
/// @tparam ExtraAdjoint Whether to XOR the adjoint flag
/// @tparam TargetIndices QCO target indices to forward
/// @tparam ParamIndices QCO parameter indices to forward
template <typename QCOOpType, typename JeffOpType, bool ExtraAdjoint = false,
          std::size_t... TargetIndices, std::size_t... ParamIndices>
static void
convertJeffGate(QCOOpType op, typename QCOOpType::Adaptor adaptor,
                ConversionPatternRewriter& rewriter, LoweringState& state,
                std::index_sequence<TargetIndices...> /*targetIndices*/,
                std::index_sequence<ParamIndices...> /*paramIndices*/) {
  constexpr std::size_t numParams = sizeof...(ParamIndices);
  auto targets = getEffectiveTargetOperands<numParams>(adaptor, state);
  assert(targets.size() >= sizeof...(TargetIndices) &&
         "Not enough operands available for conversion");
  auto params = op.getParameters();

  auto jeffOp = JeffOpType::create(
      rewriter, op.getLoc(), targets[TargetIndices]..., params[ParamIndices]...,
      /*in_ctrl_qubits=*/state.controlsIn,
      /*num_ctrls=*/state.controlsIn.size(),
      /*is_adjoint=*/state.inInvOp ^ ExtraAdjoint,
      /*power=*/state.power);

  // jeff well-known gates: leading results are transformed targets, then ctrl
  // outs (same ordering as `getOutQubit` / `getOutCtrlQubits` accessors).
  constexpr std::size_t numTargets = sizeof...(TargetIndices);
  auto results = jeffOp->getResults();
  handleResult(op, rewriter, state, results.take_front(numTargets),
               results.drop_front(numTargets));
}

/// Converts an arbitrary QCO operation to a jeff.custom operation
///
/// @tparam QCOOpType The operation type of the QCO operation
/// @param op The QCO operation instance to convert
/// @param rewriter The pattern rewriter
/// @param state The lowering state
/// @param targets The target qubits of the operation
/// @param params The parameters of the operation
/// @param isAdjoint Whether the operation is an adjoint operation
/// @param name The name of the custom operation
template <typename QCOOpType>
static void createCustomOp(QCOOpType& op, ConversionPatternRewriter& rewriter,
                           LoweringState& state, ValueRange targets,
                           ValueRange params, const bool isAdjoint,
                           StringRef name) {
  auto* const it = llvm::find(state.strings, name);
  if (it == state.strings.end()) {
    state.strings.emplace_back(name);
  }

  auto jeffOp = jeff::CustomOp::create(
      rewriter, op.getLoc(), targets,
      /*in_ctrl_qubits=*/state.controlsIn, /*params=*/params,
      /*num_ctrls=*/state.controlsIn.size(),
      /*is_adjoint=*/state.inInvOp ^ isAdjoint,
      /*power=*/state.power, /*name=*/name, /*num_targets=*/targets.size(),
      /*num_params=*/params.size());

  handleResult(op, rewriter, state, jeffOp.getOutTargetQubits(),
               jeffOp.getOutCtrlQubits());
}

/// Converts a compatible QCO operation to a jeff.ppr operation
///
/// @tparam QCOOpType The operation type of the QCO operation
/// @param op The QCO operation instance to convert
/// @param rewriter The pattern rewriter
/// @param state The lowering state
/// @param targets The target qubits of the operation
/// @param pauliGates The Pauli gates defining the operation
template <typename QCOOpType>
static void createPPROp(QCOOpType& op, ConversionPatternRewriter& rewriter,
                        LoweringState& state, ValueRange targets,
                        ArrayRef<int32_t> pauliGates) {
  auto pauliGatesAttr =
      DenseI32ArrayAttr::get(rewriter.getContext(), pauliGates);

  auto jeffOp = jeff::PPROp::create(rewriter, op.getLoc(), targets,
                                    /*in_ctrl_qubits=*/state.controlsIn,
                                    /*rotation=*/op.getParameter(0),
                                    /*num_ctrls=*/state.controlsIn.size(),
                                    /*is_adjoint=*/state.inInvOp,
                                    /*power=*/state.power,
                                    /*pauli_gates=*/pauliGatesAttr);

  handleResult(op, rewriter, state, jeffOp.getOutQubits(),
               jeffOp.getOutCtrlQubits());
}

/// Updates all `jeff.yield` operations in @p moduleOp to use the latest
/// classical-bit-register array values.
static void patchCregYields(ModuleOp moduleOp, LoweringState& state) {
  moduleOp->walk([&](jeff::YieldOp yieldOp) {
    auto* values = state.cbitState.getRegionValues(yieldOp->getParentRegion());
    if (values == nullptr) {
      return;
    }
    for (auto& operand : yieldOp->getOpOperands()) {
      auto reg = state.cbitState.getRegisterForAlias(operand.get());
      if (!reg) {
        continue;
      }
      if (const auto valueIt = values->find(reg); valueIt != values->end()) {
        operand.set(valueIt->second);
      }
    }
  });
}

/// Cleans up the module after conversion
///
/// @param moduleOp The module operation to clean up
/// @param state The lowering state
/// @return LogicalResult Success or failure of the cleanup
static LogicalResult cleanUp(ModuleOp moduleOp, LoweringState& state) {
  if (state.entryPointName.empty()) {
    return failure();
  }

  std::optional<uint16_t> entryPoint;
  for (auto [index, function] :
       llvm::enumerate(moduleOp.getOps<func::FuncOp>())) {
    if (index > std::numeric_limits<uint16_t>::max()) {
      return moduleOp.emitError(
          "too many functions for the jeff function table");
    }
    state.strings.emplace_back(function.getSymName());
    if (function.getSymName() == state.entryPointName) {
      entryPoint = static_cast<uint16_t>(index);
    }
  }
  if (!entryPoint) {
    return failure();
  }
  if (state.strings.size() > size_t{std::numeric_limits<uint16_t>::max()} + 1) {
    return moduleOp.emitError("too many strings for the jeff string table");
  }

  OpBuilder builder(moduleOp.getContext());
  auto uint16Type = builder.getIntegerType(16, false);

  moduleOp->setAttr("jeff.entrypoint",
                    builder.getIntegerAttr(uint16Type, *entryPoint));

  SmallVector<StringRef> stringRefs;
  stringRefs.reserve(state.strings.size());
  for (const auto& str : state.strings) {
    stringRefs.emplace_back(str);
  }
  moduleOp->setAttr("jeff.strings", builder.getStrArrayAttr(stringRefs));

  moduleOp->setAttr("jeff.tool", builder.getStringAttr("mqt-core"));
  moduleOp->setAttr("jeff.toolVersion",
                    builder.getStringAttr(MQT_CORE_VERSION));

  moduleOp->setAttr("jeff.version", builder.getIntegerAttr(uint16Type, 0));
  moduleOp->setAttr("jeff.versionMinor", builder.getIntegerAttr(uint16Type, 3));
  moduleOp->setAttr("jeff.versionPatch", builder.getIntegerAttr(uint16Type, 0));

  return success();
}

/// Moves a region from a QCO/SCF operation to a jeff operation
static void moveRegion(Region& source, Region& dest,
                       ConversionPatternRewriter& rewriter,
                       const TypeConverter* typeConverter,
                       const SetVector<Value>& aboveValues,
                       LoweringState& state) {
  if (source.empty()) {
    auto* block = &dest.emplaceBlock();
    for (auto value : aboveValues) {
      block->addArgument(typeConverter->convertType(value.getType()),
                         value.getLoc());
    }
    rewriter.setInsertionPointToEnd(block);
    jeff::YieldOp::create(rewriter, dest.getLoc(), block->getArguments());
    return;
  }
  auto* oldBlock = &source.back();
  auto* newBlock = &dest.emplaceBlock();
  rewriter.setInsertionPointToEnd(newBlock);

  IRMapping mapping;
  for (auto oldArg : oldBlock->getArguments()) {
    auto newArg = newBlock->addArgument(
        typeConverter->convertType(oldArg.getType()), oldArg.getLoc());
    mapping.map(oldArg, newArg);
  }
  for (auto value : aboveValues) {
    auto newArg = newBlock->addArgument(
        typeConverter->convertType(value.getType()), value.getLoc());
    mapping.map(value, newArg);
    if (auto reg = state.cbitState.findRegister(value)) {
      state.cbitState.setCurrentValue(reg, newArg, &dest);
      state.cbitState.addAlias(newArg, reg);
    }
  }

  for (auto& op : oldBlock->without_terminator()) {
    rewriter.clone(op, mapping);
  }

  auto* oldTerminator = oldBlock->getTerminator();
  SmallVector<Value> yields;
  for (auto value : oldTerminator->getOperands()) {
    yields.push_back(rewriter.getRemappedValue(mapping.lookup(value)));
  }
  llvm::append_range(yields,
                     newBlock->getArguments().take_back(aboveValues.size()));
  rewriter.replaceOpWithNewOp<jeff::YieldOp>(oldTerminator, yields);
}

/// Collects values used in the region and defined outside of it.
///
/// Includes block arguments from blocks detached during type conversion.
static void getAboveValues(Region& region, SetVector<Value>& values) {
  getUsedValuesDefinedAbove(region, values);
  region.walk([&](Operation* nested) {
    for (Value operand : nested->getOperands()) {
      if (isa<BlockArgument>(operand)) {
        auto* definingRegion = operand.getParentRegion();
        if (!definingRegion || !region.isAncestor(definingRegion)) {
          values.insert(operand);
        }
      }
    }
  });
}

namespace {

/// Replace whole-array initialization with the corresponding immutable value.
struct ConvertArrayInitialization final
    : StatefulOpConversionPattern<bufferization::MaterializeInDestinationOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(bufferization::MaterializeInDestinationOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState().cbitState;
    auto reg = state.resolveRegisterUse(op, op.getDest());
    auto type = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(reg.getType()));
    if (!type || adaptor.getSource().getType() != type) {
      return rewriter.notifyMatchFailure(op, "unsupported array initializer");
    }
    state.setCurrentValue(reg, adaptor.getSource(), op);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Read the immutable jeff value at the point where the tensor is formed.
struct ConvertArrayView final
    : StatefulOpConversionPattern<bufferization::ToTensorOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(bufferization::ToTensorOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState().cbitState;
    auto reg = state.resolveRegisterUse(op, op.getBuffer());
    auto array = state.getCurrentValue(reg, op);
    auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
    // jeff flattens local arrays and interprets i1 arrays as bit registers.
    if (!array || !type || type != array.getType() ||
        type.getElementType().isInteger(1)) {
      return op.emitError(
          "jeff array outputs require a one-dimensional array of native-width "
          "integers or floats, excluding bit registers");
    }
    rewriter.replaceOp(op, rewriter.getRemappedValue(array));
    return success();
  }
};

/// jeff array updates produce new values, so a tensor copy needs no storage.
struct ConvertTensorCopy final
    : OpConversionPattern<bufferization::AllocTensorOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(bufferization::AllocTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (!adaptor.getCopy()) {
      return failure();
    }
    rewriter.replaceOp(op, adaptor.getCopy());
    return success();
  }
};

/// Convert classical storage to an array; uninitialized contents may be zero.
template <typename AllocOp>
struct ConvertClassicalAllocToJeff final
    : StatefulOpConversionPattern<AllocOp> {
  using StatefulOpConversionPattern<AllocOp>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<AllocOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    auto arrayType = dyn_cast_or_null<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getType()));
    if (!arrayType) {
      return rewriter.notifyMatchFailure(op, "unsupported classical storage");
    }
    const auto sizeValue = arrayType.getDimSize(0);
    if (!std::in_range<int32_t>(sizeValue)) {
      return op.emitError("classical array size exceeds the jeff i32 limit");
    }
    auto size = jeff::IntConst32Op::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(static_cast<int32_t>(sizeValue)));
    Value array;
    if (isa<FloatType>(arrayType.getElementType())) {
      array = jeff::FloatArrayZeroOp::create(rewriter, op.getLoc(), arrayType,
                                             size);
    } else {
      array =
          jeff::IntArrayZeroOp::create(rewriter, op.getLoc(), arrayType, size);
    }
    auto& state = this->getState().cbitState;
    state.setCurrentValue(op.getResult(), array, op);
    state.addAlias(array, op.getResult());
    rewriter.replaceOp(op, array);
    return success();
  }
};

} // namespace

/// Flatten an access to the original contiguous allocation in row-major order.
static Value arrayIndex(Value reg, ValueRange indices, Location loc,
                        ConversionPatternRewriter& rewriter) {
  if (isa<cbit::RegisterType>(reg.getType())) {
    return indices.front();
  }
  auto type = cast<MemRefType>(reg.getType());
  if (indices.empty()) {
    return {jeff::IntConst32Op::create(rewriter, loc,
                                       rewriter.getI32IntegerAttr(0))};
  }
  Value index = indices.front();
  for (auto [dimension, component] : llvm::enumerate(indices.drop_front())) {
    auto stride = jeff::IntConst32Op::create(
        rewriter, loc,
        rewriter.getI32IntegerAttr(
            static_cast<int32_t>(type.getDimSize(dimension + 1))));
    index = jeff::IntBinaryOp::create(rewriter, loc, index, stride,
                                      jeff::IntBinaryOperation::_mul);
    index = jeff::IntBinaryOp::create(rewriter, loc, index, component,
                                      jeff::IntBinaryOperation::_add);
  }
  return index;
}

namespace {

/// Convert classical stores to jeff array updates.
template <typename StoreOp>
struct ConvertClassicalStoreToJeff final
    : StatefulOpConversionPattern<StoreOp> {
  using StatefulOpConversionPattern<StoreOp>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<StoreOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState().cbitState;
    auto reg = state.resolveRegisterUse(op, op->getOperand(1));
    auto array = state.getCurrentValue(reg, op);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    auto index = arrayIndex(reg, adaptor.getOperands().drop_front(2),
                            op.getLoc(), rewriter);
    Value updated;
    if (isa<FloatType>(adaptor.getValue().getType())) {
      updated = jeff::FloatArraySetIndexOp::create(rewriter, op.getLoc(),
                                                   array.getType(), array,
                                                   index, adaptor.getValue());
    } else {
      updated = jeff::IntArraySetIndexOp::create(rewriter, op.getLoc(),
                                                 array.getType(), array, index,
                                                 adaptor.getValue());
    }
    state.setCurrentValue(reg, updated, op);
    state.addAlias(updated, reg);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Convert classical loads to jeff array accesses.
template <typename LoadOp>
struct ConvertClassicalLoadToJeff final : StatefulOpConversionPattern<LoadOp> {
  using StatefulOpConversionPattern<LoadOp>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<LoadOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState().cbitState;
    auto reg = state.resolveRegisterUse(op, op->getOperand(0));
    auto array = state.getCurrentValue(reg, op);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    auto index = arrayIndex(reg, adaptor.getOperands().drop_front(),
                            op.getLoc(), rewriter);
    auto type = this->getTypeConverter()->convertType(op.getType());
    if (isa<FloatType>(type)) {
      rewriter.replaceOpWithNewOp<jeff::FloatArrayGetIndexOp>(op, type, array,
                                                              index);
    } else {
      rewriter.replaceOpWithNewOp<jeff::IntArrayGetIndexOp>(op, type, array,
                                                            index);
    }
    return success();
  }
};

/// jeff represents ordered greater-than comparisons with swapped operands.
struct ConvertFloatGreaterComparison final
    : OpConversionPattern<arith::CmpFOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arith::CmpFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (op.getPredicate() != arith::CmpFPredicate::OGT &&
        op.getPredicate() != arith::CmpFPredicate::OGE) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<jeff::FloatComparisonOp>(
        op, adaptor.getRhs(), adaptor.getLhs(),
        op.getPredicate() == arith::CmpFPredicate::OGT
            ? jeff::FloatComparisonOperation::_lt
            : jeff::FloatComparisonOperation::_lte);
    return success();
  }
};

} // namespace

/// Integer representation limits belong to this backend, not QC/QCO.
static unsigned nativeIntegerWidth(unsigned width) {
  for (const unsigned candidate : {1U, 8U, 16U, 32U, 64U}) {
    if (width <= candidate) {
      return candidate;
    }
  }
  return 0;
}

static Value integerConstant(OpBuilder& builder, Location loc, IntegerType type,
                             const APInt& value) {
  auto attribute =
      builder.getIntegerAttr(type, value.zextOrTrunc(type.getWidth()));
  switch (type.getWidth()) {
  case 1:
    return jeff::IntConst1Op::create(builder, loc, attribute).getResult();
  case 8:
    return jeff::IntConst8Op::create(builder, loc, attribute).getResult();
  case 16:
    return jeff::IntConst16Op::create(builder, loc, attribute).getResult();
  case 32:
    return jeff::IntConst32Op::create(builder, loc, attribute).getResult();
  case 64:
    return jeff::IntConst64Op::create(builder, loc, attribute).getResult();
  default:
    llvm_unreachable("unsupported jeff integer width");
  }
}

static Value maskInteger(OpBuilder& builder, Location loc, Value value,
                         unsigned width) {
  auto type = cast<IntegerType>(value.getType());
  if (width == type.getWidth()) {
    return value;
  }
  auto mask = integerConstant(builder, loc, type,
                              APInt::getLowBitsSet(type.getWidth(), width));
  return jeff::IntBinaryOp::create(builder, loc, value, mask,
                                   jeff::IntBinaryOperation::_and);
}

/// Extend the sign bit in a promoted representation using (x xor sign) - sign.
static Value signedInteger(OpBuilder& builder, Location loc, Value value,
                           unsigned width) {
  auto type = cast<IntegerType>(value.getType());
  if (width == type.getWidth()) {
    return value;
  }
  auto sign = integerConstant(builder, loc, type,
                              APInt::getOneBitSet(type.getWidth(), width - 1));
  auto biased = jeff::IntBinaryOp::create(builder, loc, value, sign,
                                          jeff::IntBinaryOperation::_xor);
  return jeff::IntBinaryOp::create(builder, loc, biased, sign,
                                   jeff::IntBinaryOperation::_sub);
}

/// Keep reconstructed integers shallow enough for expression-based exporters.
static Value joinBits(OpBuilder& builder, Location loc,
                      SmallVector<Value> bits) {
  while (bits.size() > 1) {
    size_t output = 0;
    for (size_t input = 0; input < bits.size(); input += 2) {
      bits[output++] = input + 1 == bits.size()
                           ? bits[input]
                           : jeff::IntBinaryOp::create(
                                 builder, loc, bits[input], bits[input + 1],
                                 jeff::IntBinaryOperation::_or)
                                 .getResult();
    }
    bits.resize(output);
  }
  return bits.front();
}

/// Cast between native widths and preserve the original integer's sign and
/// mask.
static Value castInteger(OpBuilder& builder, Location loc, Value value,
                         unsigned sourceWidth, IntegerType targetType,
                         unsigned targetWidth, bool signExtend) {
  auto sourceType = cast<IntegerType>(value.getType());
  Value result = value;
  if (signExtend && targetWidth > sourceWidth) {
    result = signedInteger(builder, loc, result, sourceWidth);
  }
  if (sourceType.getWidth() < targetType.getWidth()) {
    if (signExtend) {
      result = jeff::IntExtSOp::create(builder, loc, targetType, result);
    } else {
      result = jeff::IntExtUOp::create(builder, loc, targetType, result);
    }
  } else if (sourceType.getWidth() > targetType.getWidth()) {
    result = jeff::IntTruncOp::create(builder, loc, targetType, result);
  }
  return maskInteger(builder, loc, result, targetWidth);
}

namespace {

struct ConvertCBitReadOpToJeff final
    : StatefulOpConversionPattern<cbit::ReadOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;
  LogicalResult
  matchAndRewrite(cbit::ReadOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto width = op.getType().getWidth();
    if (width > 64) {
      return op.emitError(
          "jeff supports general integer expressions only up to 64 bits");
    }
    auto& state = getState().cbitState;
    auto reg = state.resolveRegisterUse(op, op->getOperand(0));
    auto array = state.getCurrentValue(reg, op);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    auto type =
        cast<IntegerType>(getTypeConverter()->convertType(op.getType()));
    auto zero =
        integerConstant(rewriter, op.getLoc(), type, APInt(type.getWidth(), 0));
    SmallVector<Value> bits;
    for (unsigned bit = 0; bit < width; ++bit) {
      auto index = integerConstant(rewriter, op.getLoc(), rewriter.getI32Type(),
                                   APInt(32, bit));
      auto value = jeff::IntArrayGetIndexOp::create(
          rewriter, op.getLoc(), rewriter.getI1Type(), array, index);
      Value selected = value;
      if (width != 1) {
        auto mask = integerConstant(rewriter, op.getLoc(), type,
                                    APInt::getOneBitSet(type.getWidth(), bit));
        selected = jeff::IntSelectOp::create(rewriter, op.getLoc(), type, value,
                                             mask, zero);
      }
      bits.push_back(selected);
    }
    rewriter.replaceOp(op, joinBits(rewriter, op.getLoc(), std::move(bits)));
    return success();
  }
};

struct ConvertCBitWriteOpToJeff final
    : StatefulOpConversionPattern<cbit::WriteOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;
  LogicalResult
  matchAndRewrite(cbit::WriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState().cbitState;
    auto reg = state.resolveRegisterUse(op, op->getOperand(1));
    auto array = state.getCurrentValue(reg, op);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    // Captured scalar operands may already have their promoted jeff width.
    const auto width = static_cast<uint64_t>(
        cast<RankedTensorType>(array.getType()).getDimSize(0));
    if (width > 64) {
      return op.emitError(
          "jeff supports general integer expressions only up to 64 bits");
    }
    auto value = adaptor.getValue();
    auto type = cast<IntegerType>(value.getType());
    auto zero =
        integerConstant(rewriter, op.getLoc(), type, APInt(type.getWidth(), 0));
    for (unsigned bit = 0; bit < width; ++bit) {
      auto mask = integerConstant(rewriter, op.getLoc(), type,
                                  APInt::getOneBitSet(type.getWidth(), bit));
      auto masked = jeff::IntBinaryOp::create(
          rewriter, op.getLoc(), value, mask, jeff::IntBinaryOperation::_and);
      auto isZero =
          jeff::IntComparisonOp::create(rewriter, op.getLoc(), masked, zero,
                                        jeff::IntComparisonOperation::_eq);
      auto one = integerConstant(rewriter, op.getLoc(), rewriter.getI1Type(),
                                 APInt(1, 1));
      auto selected = jeff::IntBinaryOp::create(
          rewriter, op.getLoc(), isZero, one, jeff::IntBinaryOperation::_xor);
      auto index = integerConstant(rewriter, op.getLoc(), rewriter.getI32Type(),
                                   APInt(32, bit));
      array = jeff::IntArraySetIndexOp::create(
          rewriter, op.getLoc(), array.getType(), array, index, selected);
    }
    state.setCurrentValue(reg, array, op);
    state.addAlias(array, reg);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertNegFOp final : OpConversionPattern<arith::NegFOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arith::NegFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto type = op.getType();
    Value minusOne;
    if (type.isF32()) {
      minusOne = jeff::FloatConst32Op::create(rewriter, op.getLoc(),
                                              rewriter.getF32FloatAttr(-1.0));
    } else if (type.isF64()) {
      minusOne = jeff::FloatConst64Op::create(rewriter, op.getLoc(),
                                              rewriter.getF64FloatAttr(-1.0));
    } else {
      return rewriter.notifyMatchFailure(op, "expected scalar f32 or f64");
    }
    // Multiplication flips both signed zeros; subtraction from +0 does not.
    rewriter.replaceOpWithNewOp<jeff::FloatBinaryOp>(
        op, adaptor.getOperand(), minusOne, jeff::FloatBinaryOperation::_mul);
    return success();
  }
};

/// Preserve promoted integer widths and cover gaps in native conversions.
struct ConvertIntegerExpression final : ConversionPattern {
  ConvertIntegerExpression(TypeConverter& converter, MLIRContext* context)
      : ConversionPattern(converter, MatchAnyOpTypeTag(), 10, context) {}
  LogicalResult
  matchAndRewrite(Operation* op, ArrayRef<Value> operands,
                  ConversionPatternRewriter& rewriter) const override {
    if (op->getName().getDialectNamespace() != "arith") {
      return failure();
    }
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
      auto source = op->getOperand(0).getType();
      auto target = op->getResult(0).getType();
      if (!isa<IntegerType, IndexType>(source) ||
          !isa<IntegerType, IndexType>(target)) {
        return rewriter.notifyMatchFailure(op, "expected scalar index cast");
      }
      auto sourceInteger = dyn_cast<IntegerType>(source);
      auto targetInteger = dyn_cast<IntegerType>(target);
      const auto sourceWidth = sourceInteger ? sourceInteger.getWidth() : 32U;
      const auto targetWidth = targetInteger ? targetInteger.getWidth() : 32U;
      auto targetType =
          cast<IntegerType>(getTypeConverter()->convertType(target));
      // jeff indices are i32; preserve casts to other integer widths.
      rewriter.replaceOp(op, castInteger(rewriter, op->getLoc(), operands[0],
                                         sourceWidth, targetType, targetWidth,
                                         isa<arith::IndexCastOp>(op)));
      return success();
    }
    if (getTypeConverter()->isLegal(op) &&
        !isa<arith::CmpIOp, arith::ShRUIOp, arith::ShRSIOp>(op)) {
      return failure();
    }
    if (isa<arith::SIToFPOp>(op)) {
      auto sourceType = dyn_cast<IntegerType>(op->getOperand(0).getType());
      if (!sourceType) {
        return failure();
      }
      const auto width = sourceType.getWidth();
      if (width > 64) {
        return op->emitError(
            "jeff supports general integer expressions only up to 64 bits");
      }
      auto value = signedInteger(rewriter, op->getLoc(), operands[0], width);
      rewriter.replaceOpWithNewOp<jeff::IntToFloatSOp>(
          op, op->getResult(0).getType(), value);
      return success();
    }
    if (op->getNumResults() != 1 ||
        !isa<IntegerType>(op->getResult(0).getType())) {
      return failure();
    }
    auto originalType = cast<IntegerType>(op->getResult(0).getType());
    auto width = originalType.getWidth();
    if (width > 64) {
      return op->emitError(
          "jeff supports general integer expressions only up to 64 bits");
    }
    auto type =
        cast<IntegerType>(getTypeConverter()->convertType(originalType));
    auto loc = op->getLoc();
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      rewriter.replaceOp(
          op,
          integerConstant(rewriter, loc, type,
                          cast<IntegerAttr>(constant.getValue()).getValue()));
      return success();
    }
    if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp>(op)) {
      const auto sourceWidth =
          cast<IntegerType>(op->getOperand(0).getType()).getWidth();
      rewriter.replaceOp(op,
                         castInteger(rewriter, loc, operands[0], sourceWidth,
                                     type, width, isa<arith::ExtSIOp>(op)));
      return success();
    }
    if (isa<arith::FPToSIOp, arith::FPToUIOp>(op)) {
      Value result =
          isa<arith::FPToSIOp>(op)
              ? jeff::FloatToSIntOp::create(rewriter, loc, type, operands[0])
                    .getResult()
              : jeff::FloatToUIntOp::create(rewriter, loc, type, operands[0])
                    .getResult();
      rewriter.replaceOp(op, maskInteger(rewriter, loc, result, width));
      return success();
    }
    if (isa<arith::SelectOp>(op)) {
      rewriter.replaceOpWithNewOp<jeff::IntSelectOp>(op, type, operands[0],
                                                     operands[1], operands[2]);
      return success();
    }
    if (auto comparison = dyn_cast<arith::CmpIOp>(op)) {
      auto lhs = operands[0];
      auto rhs = operands[1];
      auto predicate = comparison.getPredicate();
      // Zero-extension preserves equality and unsigned ordering. Signed
      // comparisons need adjustment only when the operands were promoted.
      auto sourceType = dyn_cast<IntegerType>(comparison.getLhs().getType());
      if (predicate == arith::CmpIPredicate::eq ||
          predicate == arith::CmpIPredicate::ult ||
          predicate == arith::CmpIPredicate::ule ||
          ((predicate == arith::CmpIPredicate::slt ||
            predicate == arith::CmpIPredicate::sle) &&
           (!sourceType || nativeIntegerWidth(sourceType.getWidth()) ==
                               sourceType.getWidth()))) {
        return failure();
      }
      const auto unsignedPredicate = mqt::unsignedPredicate(predicate);
      if (unsignedPredicate != predicate) {
        auto operandType = cast<IntegerType>(lhs.getType());
        auto sourceWidth =
            sourceType ? sourceType.getWidth() : operandType.getWidth();
        auto sign = integerConstant(
            rewriter, loc, operandType,
            APInt::getOneBitSet(operandType.getWidth(), sourceWidth - 1));
        lhs = jeff::IntBinaryOp::create(rewriter, loc, lhs, sign,
                                        jeff::IntBinaryOperation::_xor);
        rhs = jeff::IntBinaryOp::create(rewriter, loc, rhs, sign,
                                        jeff::IntBinaryOperation::_xor);
      }
      predicate = unsignedPredicate;
      if (predicate == arith::CmpIPredicate::ugt ||
          predicate == arith::CmpIPredicate::uge) {
        std::swap(lhs, rhs);
      }
      auto operation = predicate == arith::CmpIPredicate::eq ||
                               predicate == arith::CmpIPredicate::ne
                           ? jeff::IntComparisonOperation::_eq
                       : predicate == arith::CmpIPredicate::ult ||
                               predicate == arith::CmpIPredicate::ugt
                           ? jeff::IntComparisonOperation::_ltU
                           : jeff::IntComparisonOperation::_lteU;
      Value result =
          jeff::IntComparisonOp::create(rewriter, loc, lhs, rhs, operation);
      if (predicate == arith::CmpIPredicate::ne) {
        result = jeff::IntBinaryOp::create(
            rewriter, loc, result,
            integerConstant(rewriter, loc, type, APInt(1, 1)),
            jeff::IntBinaryOperation::_xor);
      }
      rewriter.replaceOp(op, result);
      return success();
    }
    auto operation =
        llvm::StringSwitch<std::optional<jeff::IntBinaryOperation>>(
            op->getName().getStringRef())
            .Case("arith.addi", jeff::IntBinaryOperation::_add)
            .Case("arith.subi", jeff::IntBinaryOperation::_sub)
            .Case("arith.muli", jeff::IntBinaryOperation::_mul)
            .Case("arith.divsi", jeff::IntBinaryOperation::_divS)
            .Case("arith.remsi", jeff::IntBinaryOperation::_remS)
            .Case("arith.minsi", jeff::IntBinaryOperation::_minS)
            .Case("arith.maxsi", jeff::IntBinaryOperation::_maxS)
            .Case("arith.shli", jeff::IntBinaryOperation::_shl)
            .Cases({"arith.shrui", "arith.shrsi"},
                   jeff::IntBinaryOperation::_shr)
            .Default(std::nullopt);
    if (!operation) {
      return failure();
    }
    auto lhs = operands[0];
    auto rhs = operands[1];
    if (isa<arith::DivSIOp, arith::RemSIOp, arith::MinSIOp, arith::MaxSIOp>(
            op)) {
      lhs = signedInteger(rewriter, loc, lhs, width);
      rhs = signedInteger(rewriter, loc, rhs, width);
    }
    Value result =
        jeff::IntBinaryOp::create(rewriter, loc, lhs, rhs, *operation);
    if (isa<arith::ShRSIOp>(op)) {
      auto sign = integerConstant(
          rewriter, loc, type, APInt::getOneBitSet(type.getWidth(), width - 1));
      auto signBit = jeff::IntBinaryOp::create(rewriter, loc, lhs, sign,
                                               jeff::IntBinaryOperation::_and);
      auto zero =
          integerConstant(rewriter, loc, type, APInt(type.getWidth(), 0));
      auto nonnegative = jeff::IntComparisonOp::create(
          rewriter, loc, signBit, zero, jeff::IntComparisonOperation::_eq);
      auto ones = integerConstant(rewriter, loc, type,
                                  APInt::getLowBitsSet(type.getWidth(), width));
      auto shiftedMask = jeff::IntBinaryOp::create(
          rewriter, loc, ones, rhs, jeff::IntBinaryOperation::_shr);
      auto fill = jeff::IntBinaryOp::create(rewriter, loc, ones, shiftedMask,
                                            jeff::IntBinaryOperation::_xor);
      auto selected = jeff::IntSelectOp::create(rewriter, loc, type,
                                                nonnegative, zero, fill);
      result = jeff::IntBinaryOp::create(rewriter, loc, result, selected,
                                         jeff::IntBinaryOperation::_or);
    }
    rewriter.replaceOp(op, maskInteger(rewriter, loc, result, width));
    return success();
  }
};

/// Converts qtensor.alloc to jeff.qureg_alloc
struct ConvertQTensorAllocOp final
    : StatefulOpConversionPattern<qtensor::AllocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (failed(getState().ensureAllocationMode(AllocationMode::Dynamic,
                                               op.getOperation()))) {
      return failure();
    }
    auto qregType =
        jeff::QuregType::get(rewriter.getContext(), op.getType().getShape()[0]);
    rewriter.replaceOpWithNewOp<jeff::QuregAllocOp>(op, qregType,
                                                    adaptor.getSize());
    return success();
  }
};

/// Converts qtensor.extract to jeff.qureg_extract_index
struct ConvertQTensorExtractOp final
    : StatefulOpConversionPattern<qtensor::ExtractOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<jeff::QuregExtractIndexOp>(
        op, adaptor.getTensor(), adaptor.getIndex());
    return success();
  }
};

/// Converts qtensor.insert to jeff.qureg_insert_index
struct ConvertQTensorInsertOp final
    : StatefulOpConversionPattern<qtensor::InsertOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::InsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<jeff::QuregInsertIndexOp>(
        op, adaptor.getDest(), adaptor.getIndex(), adaptor.getScalar());
    return success();
  }
};

/// Converts qtensor.dealloc to jeff.qureg_free_zero
struct ConvertQTensorDeallocOp final
    : StatefulOpConversionPattern<qtensor::DeallocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<jeff::QuregFreeZeroOp>(op, adaptor.getTensor());
    return success();
  }
};

/// Converts qco.alloc to jeff.qubit_alloc
struct ConvertQCOAllocOpToJeff final : StatefulOpConversionPattern<AllocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    if (failed(getState().ensureAllocationMode(AllocationMode::Dynamic,
                                               op.getOperation()))) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<jeff::QubitAllocOp>(op);
    return success();
  }
};

/// Preserve the physical site on the scalar jeff allocation.
struct ConvertQCOStaticOpToJeff final : StatefulOpConversionPattern<StaticOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(StaticOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    if (failed(getState().ensureAllocationMode(AllocationMode::Static,
                                               op.getOperation()))) {
      return failure();
    }
    auto marker = createTextMetadata(op.getLoc(), "mqt.static_site",
                                     std::to_string(op.getIndex()));
    if (failed(marker)) {
      return failure();
    }
    auto alloc = jeff::QubitAllocOp::create(rewriter, op.getLoc());
    if (failed(jeff::setMetadata(alloc.getOperation(),
                                 rewriter.getArrayAttr({*marker})))) {
      return failure();
    }
    rewriter.replaceOp(op, alloc.getOutQubit());
    return success();
  }
};

/// Converts qco.sink to jeff.qubit_free_zero
struct ConvertQCOSinkOpToJeff final : StatefulOpConversionPattern<SinkOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(SinkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<jeff::QubitFreeZeroOp>(op, adaptor.getQubit());
    return success();
  }
};

/// Converts qco.measure to jeff.qubit_measure_nd
struct ConvertQCOMeasureOpToJeff final
    : StatefulOpConversionPattern<MeasureOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(MeasureOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<jeff::QubitMeasureNDOp>(op,
                                                        adaptor.getQubitIn());
    return success();
  }
};

/// Converts qco.reset to jeff.qubit_reset
struct ConvertQCOResetOpToJeff final : StatefulOpConversionPattern<ResetOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(ResetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<jeff::QubitResetOp>(op, adaptor.getQubitIn());
    return success();
  }
};

/// Converts qco.gphase to jeff.gphase
struct ConvertQCOGPhaseOpToJeff final : StatefulOpConversionPattern<GPhaseOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(GPhaseOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();

    auto jeffOp =
        jeff::GPhaseOp::create(rewriter, op.getLoc(), op.getParameter(0),
                               /*in_ctrl_qubits=*/state.controlsIn,
                               /*num_ctrls=*/state.controlsIn.size(),
                               /*is_adjoint=*/state.inInvOp,
                               /*power=*/state.power);

    rewriter.eraseOp(op);
    if (state.inCtrlOp) {
      state.controlsOut = jeffOp.getOutCtrlQubits();
    }

    return success();
  }
};

/// Convert a QCO gate to a standard jeff gate, preserving active modifiers.
///
/// @tparam JeffBaseAdjoint XOR with the inverse modifier, e.g. S† maps to an
/// adjoint jeff.s operation.
template <typename QCOOpType, typename JeffOpType, std::size_t NumTargets,
          std::size_t NumParams, bool JeffBaseAdjoint>
struct ConvertQCOWellKnownGateToJeff final
    : StatefulOpConversionPattern<QCOOpType> {
  using StatefulOpConversionPattern<QCOOpType>::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(QCOOpType op, QCOOpType::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState();

    convertJeffGate<QCOOpType, JeffOpType, JeffBaseAdjoint>(
        op, adaptor, rewriter, state, std::make_index_sequence<NumTargets>{},
        std::make_index_sequence<NumParams>{});
    return success();
  }
};

/// Conversion pattern that lowers a QCO gate to `jeff.custom`.
///
/// @tparam QCOOpType QCO operation type to match.
/// @tparam NumTargets Number of target qubit operands (compile-time).
/// @tparam NumParams Number of real parameters taken from the QCO op
/// (compile-time).
///
/// Validates operand count when not inside a modifier, collects targets
/// and parameters, then dispatches to `createCustomOp` with the configured
/// custom gate name and base adjoint flag.
template <typename QCOOpType, std::size_t NumTargets, std::size_t NumParams>
struct ConvertQCOCustomGateToJeff final
    : StatefulOpConversionPattern<QCOOpType> {
  ConvertQCOCustomGateToJeff(TypeConverter& typeConverter, MLIRContext* context,
                             LoweringState* state, StringRef name,
                             const bool baseIsAdjoint)
      : StatefulOpConversionPattern<QCOOpType>(typeConverter, context, state),
        name_(name), baseIsAdjoint_(baseIsAdjoint) {}

  LogicalResult
  matchAndRewrite(QCOOpType op, QCOOpType::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState();

    if (!state.inModifier()) {
      const auto expected = NumTargets + NumParams;
      if (adaptor.getOperands().size() != expected) {
        return op.emitOpError()
               << "expected " << expected
               << " operands (targets + parameters) for QCO→jeff custom gate "
                  "conversion, got "
               << adaptor.getOperands().size();
      }
    }

    auto targets = getEffectiveTargetOperands<NumParams>(adaptor, state);
    assert(targets.size() >= NumTargets &&
           "Not enough operands available for conversion");

    createCustomOp(op, rewriter, state, targets, op.getParameters(),
                   baseIsAdjoint_, name_);
    return success();
  }

private:
  StringRef name_;
  bool baseIsAdjoint_;
};

/// Conversion pattern that lowers a QCO gate to `jeff.ppr`.
///
/// @tparam QCOOpType QCO operation type (expected: two targets, one rotation
/// param).
///
/// Selects two target operands (respecting modifier state) and builds
/// the Pauli tuple from the constructor-supplied encodings `p0_` and `p1_`.
template <typename QCOOpType>
struct ConvertQCOPPRGateToJeff final : StatefulOpConversionPattern<QCOOpType> {
  ConvertQCOPPRGateToJeff(TypeConverter& typeConverter, MLIRContext* context,
                          LoweringState* state, const int32_t p0,
                          const int32_t p1)
      : StatefulOpConversionPattern<QCOOpType>(typeConverter, context, state),
        p0_(p0), p1_(p1) {}

  LogicalResult
  matchAndRewrite(QCOOpType op, QCOOpType::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState();

    auto targets = getEffectiveTargetOperands<1>(adaptor, state);
    assert(targets.size() >= 2 &&
           "Not enough operands available for conversion");
    createPPROp(op, rewriter, state, targets, {p0_, p1_});
    return success();
  }

private:
  int32_t p0_;
  int32_t p1_;
};

/// Converts qco.u2 to jeff.u
///
/// @par Example:
/// ```mlir
/// %q_out = qco.u2(%phi, %lambda) %q_in : !qco.qubit
/// ```
/// is converted to
/// ```mlir
/// %theta = jeff.float_const64(1.57079632679) : f64
/// %q_out = jeff.u(%theta, %phi, %lambda) {is_adjoint = false, num_ctrls = 0 :
/// i8, power = 1 : i8} %q_in : !jeff.qubit
/// ```
struct ConvertQCOU2OpToJeff final : StatefulOpConversionPattern<U2Op> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(U2Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();

    auto targets = getEffectiveTargetOperands<2>(adaptor, state);
    assert(!targets.empty() && "Not enough operands available for conversion");
    auto target = targets.front();

    auto loc = op.getLoc();
    auto theta = jeff::FloatConst64Op::create(
        rewriter, loc, rewriter.getF64FloatAttr(std::numbers::pi / 2));
    auto jeffOp = jeff::UOp::create(rewriter, loc, target, theta.getResult(),
                                    op.getParameter(0), op.getParameter(1),
                                    /*in_ctrl_qubits=*/state.controlsIn,
                                    /*num_ctrls=*/state.controlsIn.size(),
                                    /*is_adjoint=*/state.inInvOp,
                                    /*power=*/state.power);

    handleResult(op, rewriter, state, jeffOp.getOutQubit(),
                 jeffOp.getOutCtrlQubits());

    return success();
  }
};

/// Converts qco.barrier to jeff.custom
///
/// @par Example:
/// ```mlir
/// %q_out:2 = qco.barrier %q0_in, %q1_in : !qco.qubit, !qco.qubit ->
/// !qco.qubit, !qco.qubit
/// ```
/// is converted to
/// ```mlir
/// %q_out:2 = jeff.custom "barrier"() {is_adjoint = false, num_ctrls = 0 : i8,
/// power = 1 : i8} %q0_in, %q1_in : !jeff.qubit, !jeff.qubit
/// ```
struct ConvertQCOBarrierOpToJeff final
    : StatefulOpConversionPattern<BarrierOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(BarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    auto targets = getEffectiveTargetOperands<0>(adaptor, state);
    createCustomOp(op, rewriter, state, targets, {}, false, "barrier");
    return success();
  }
};

/// Converts qco.ctrl to jeff by inlining the region
///
/// @par Example:
/// ```mlir
/// %controls_out, %targets_out = qco.ctrl(%q0_in) targets(%a_in = %q1_in) {
///   %a_res = qco.x %a_in : !qco.qubit
///   qco.yield %a_res : !qco.qubit
/// } : ({!qco.qubit}, {!qco.qubit})
/// ```
/// is converted to
/// ```mlir
/// %target_out, %control_out = jeff.x {is_adjoint = false, num_ctrls = 1 : i8,
/// power = 1 : i8} %target_in ctrls(%control_in) : !jeff.qubit ctrls
/// !jeff.qubit
/// ```
struct ConvertQCOCtrlOpToJeff final : StatefulOpConversionPattern<CtrlOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(CtrlOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (op.getNumControls() > MAX_JEFF_CONTROLS) {
      return op.emitOpError()
             << "control count exceeds the binary jeff gate limit of "
             << MAX_JEFF_CONTROLS;
    }
    if (!llvm::hasSingleElement(op.getBody()->getOps<UnitaryOpInterface>())) {
      return rewriter.notifyMatchFailure(
          op, "Control modifiers require exactly one body unitary.");
    }

    auto& state = getState();

    if (state.inCtrlOp) {
      return rewriter.notifyMatchFailure(
          op, "Nested control modifiers are not supported. Run the "
              "canonicalization pass before the conversion");
    }

    if (state.inInvOp || state.inPowOp) {
      return rewriter.notifyMatchFailure(
          op, "Control modifiers inside inversion or power modifiers are not "
              "supported. Run the canonicalization pass before the conversion");
    }

    state.inCtrlOp = true;
    state.ctrlOp = op;
    state.controlsIn = llvm::to_vector(adaptor.getControlsIn());
    state.targetsIn = llvm::to_vector(adaptor.getTargetsIn());

    rewriter.inlineBlockBefore(&op.getRegion().front(), op->getBlock(),
                               op->getIterator(), state.targetsIn);

    return success();
  }
};

/// Converts qco.inv to jeff by inlining the region
///
/// @par Example:
/// ```mlir
/// %q_out = qco.inv (%a_in = %q_in) {
///   %a_res = qco.s %a_in : !qco.qubit
///   qco.yield %a_res : !qco.qubit
/// } : {!qco.qubit} -> {!qco.qubit}
/// ```
/// is converted to
/// ```mlir
/// %q_out = jeff.s {is_adjoint = true, num_ctrls = 0 : i8, power = 1 : i8}
/// %q_in : !jeff.qubit
/// ```
struct ConvertQCOInvOpToJeff final : StatefulOpConversionPattern<InvOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(InvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (!llvm::hasSingleElement(op.getBody()->getOps<UnitaryOpInterface>())) {
      return rewriter.notifyMatchFailure(
          op, "Inversion modifiers require exactly one body unitary.");
    }

    auto& state = getState();

    if (state.inInvOp) {
      return rewriter.notifyMatchFailure(
          op, "Nested inversion modifiers are not supported. Run the "
              "canonicalization pass before the conversion");
    }

    state.inInvOp = true;
    state.invOp = op;
    updateTargetsIn(adaptor.getQubitsIn(), state);

    rewriter.inlineBlockBefore(&op.getRegion().front(), op->getBlock(),
                               op->getIterator(), state.targetsIn);

    return success();
  }
};

/// Converts qco.pow to jeff by inlining the region
///
/// @par Example:
/// ```mlir
/// %q_out = qco.pow(%exponent) (%a_in = %q_in) {
///   %a_res = qco.u(%theta, %phi, %lambda) %a_in : !qco.qubit
///   qco.yield %a_res : !qco.qubit
/// } : {!qco.qubit} -> {!qco.qubit}
/// ```
/// is converted to
/// ```mlir
/// %q_out = jeff.u(%theta, %phi, %lambda) {is_adjoint = false, num_ctrls = 0 :
/// i8, power = 2 : i8} %q_in : !jeff.qubit
/// ```
struct ConvertQCOPowOpToJeff final : StatefulOpConversionPattern<PowOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(PowOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (!llvm::hasSingleElement(op.getBody()->getOps<UnitaryOpInterface>())) {
      return rewriter.notifyMatchFailure(
          op, "Power modifiers require exactly one body unitary.");
    }

    auto& state = getState();

    if (state.inPowOp) {
      return rewriter.notifyMatchFailure(
          op, "Nested power modifiers are not supported. Run the "
              "canonicalization pass before the conversion");
    }

    if (state.inInvOp) {
      return rewriter.notifyMatchFailure(
          op, "Power modifiers inside inversion modifiers are not supported. "
              "Run the canonicalization pass before the conversion");
    }

    // jeff only supports compile-time integer exponents between 0 and 255
    const auto exponent = op.getExponentValue();
    if (!exponent || !mqt::isIntegerExponent(*exponent) || *exponent < 0.0 ||
        *exponent > std::numeric_limits<uint8_t>::max()) {
      return rewriter.notifyMatchFailure(
          op, "Only compile-time integer exponents between 0 and 255 are "
              "supported");
    }

    state.inPowOp = true;
    state.powOp = op;
    state.power = static_cast<uint8_t>(*exponent);
    updateTargetsIn(adaptor.getQubitsIn(), state);

    rewriter.inlineBlockBefore(&op.getRegion().front(), op->getBlock(),
                               op->getIterator(), state.targetsIn);

    return success();
  }
};

/// Converts qco.yield to jeff
struct ConvertQCOYieldOpToJeff final : StatefulOpConversionPattern<YieldOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(YieldOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();

    if (state.inInvOp) {
      rewriter.replaceOp(state.invOp, state.targetsOut);

      state.inInvOp = false;
      state.invOp = nullptr;

      if (!state.inCtrlOp && !state.inPowOp) {
        state.targetsIn.clear();
        state.targetsOut.clear();
      }
    } else if (state.inPowOp) {
      rewriter.replaceOp(state.powOp, state.targetsOut);

      state.inPowOp = false;
      state.powOp = nullptr;
      state.power = 1;

      if (!state.inCtrlOp) {
        state.targetsIn.clear();
        state.targetsOut.clear();
      }
    } else if (state.inCtrlOp) {
      state.controlsOut.append(state.targetsOut);
      rewriter.replaceOp(state.ctrlOp, state.controlsOut);

      state.inCtrlOp = false;
      state.ctrlOp = nullptr;

      state.controlsIn.clear();
      state.controlsOut.clear();
      state.targetsIn.clear();
      state.targetsOut.clear();
    }

    rewriter.eraseOp(op);

    return success();
  }
};

/// Converts qco.if to jeff.switch
///
/// @par Example:
/// ```mlir
/// %q_out = qco.if %condition args(%a = %q_in) -> (!qco.qubit) {
///   %q_res = qco.x %a : !qco.qubit
///   qco.yield %q_res : !qco.qubit
/// } else args(%a = %q_in) {
///   qco.yield %a : !qco.qubit
/// }
/// ```
/// is converted to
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
template <typename IfOpType>
struct ConvertIfOpToJeff final : RegionMovingConversionPattern<IfOpType> {
  using RegionMovingConversionPattern<IfOpType>::RegionMovingConversionPattern;
  using typename RegionMovingConversionPattern<IfOpType>::OpAdaptor;
  using RegionMovingConversionPattern<IfOpType>::getTypeConverter;
  using RegionMovingConversionPattern<IfOpType>::getState;

  LogicalResult
  matchAndRewrite(IfOpType op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto loc = op.getLoc();

    SetVector<Value> aboveValues;
    getAboveValues(op.getElseRegion(), aboveValues);
    getAboveValues(op.getThenRegion(), aboveValues);

    SmallVector<Value> initArgs;
    ValueRange qubits;
    TypeRange classicalTypes = op.getResultTypes();
    if constexpr (std::is_same_v<IfOpType, IfOp>) {
      qubits = adaptor.getQubits();
      classicalTypes = op.getClassicalResults().getTypes();
    }
    llvm::append_range(initArgs, qubits);

    SmallVector<Type> outTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), outTypes))) {
      return failure();
    }

    auto& state = getState();
    for (auto value : aboveValues) {
      Value remappedValue;
      if (auto creg = state.cbitState.findRegister(value)) {
        remappedValue = state.cbitState.getCurrentValue(creg, op);
        if (!remappedValue) {
          return rewriter.notifyMatchFailure(op, "unknown classical register");
        }
      } else {
        remappedValue = rewriter.getRemappedValue(value);
      }
      initArgs.push_back(remappedValue);
      outTypes.push_back(remappedValue.getType());
    }

    auto jeffSwitch = jeff::SwitchOp::create(
        rewriter, loc, outTypes, adaptor.getCondition(), initArgs, 2);

    moveRegion(op.getElseRegion(), jeffSwitch.getBranches()[0], rewriter,
               getTypeConverter(), aboveValues, state);
    moveRegion(op.getThenRegion(), jeffSwitch.getBranches()[1], rewriter,
               getTypeConverter(), aboveValues, state);

    // Add trivial default case
    {
      auto* block = &jeffSwitch.getDefault().emplaceBlock();
      for (auto value : qubits) {
        block->addArgument(value.getType(), loc);
      }
      for (auto value : aboveValues) {
        block->addArgument(getTypeConverter()->convertType(value.getType()),
                           loc);
      }
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(block);
      // Both Boolean cases are explicit, so the default cannot execute.
      SmallVector<Value> values;
      for (auto type : classicalTypes) {
        auto converted = getTypeConverter()->convertType(type);
        auto zero = rewriter.getZeroAttr(converted);
        if (!zero) {
          return rewriter.notifyMatchFailure(
              op, "unsupported classical conditional result type");
        }
        values.push_back(
            arith::ConstantOp::create(rewriter, loc, converted, zero));
      }
      llvm::append_range(values, block->getArguments());
      jeff::YieldOp::create(rewriter, loc, values);
    }

    // Update tensor values
    const auto numResults = op.getNumResults();
    for (auto [i, value] : llvm::enumerate(aboveValues)) {
      if (auto creg = state.cbitState.findRegister(value)) {
        state.cbitState.setCurrentValue(
            creg, jeffSwitch.getResult(numResults + i), op);
      }
    }

    rewriter.replaceOp(op, jeffSwitch.getResults().take_front(numResults));

    return success();
  }
};

/// Converts scf.for to jeff.for
///
/// @par Example:
/// ```mlir
/// %reg_out = scf.for %iv = %start to %stop step %step iter_args(%a = %reg_in)
/// -> (tensor<2x!qco.qubit>) {
///   %reg0, %q0 = qtensor.extract %a[%iv] : tensor<2x!qco.qubit>
///   %q1 = qco.h %q0 : !qco.qubit
///   %reg1 = qtensor.insert %q1 into %reg0[%iv] : tensor<2x!qco.qubit>
///   scf.yield %reg1 : tensor<2x!qco.qubit>
/// }
/// ```
/// is converted to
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
struct ConvertSCFForOpToJeff final : RegionMovingConversionPattern<scf::ForOp> {
  using RegionMovingConversionPattern::RegionMovingConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SetVector<Value> aboveValues;
    getAboveValues(op.getRegion(), aboveValues);

    SmallVector<Value> initArgs;
    llvm::append_range(initArgs, adaptor.getInitArgs());

    SmallVector<Type> outTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), outTypes))) {
      return failure();
    }

    auto& state = getState();
    for (auto value : aboveValues) {
      Value remappedValue;
      if (auto creg = state.cbitState.findRegister(value)) {
        remappedValue = state.cbitState.getCurrentValue(creg, op);
        if (!remappedValue) {
          return rewriter.notifyMatchFailure(op, "unknown classical register");
        }
      } else {
        remappedValue = rewriter.getRemappedValue(value);
      }
      initArgs.push_back(remappedValue);
      outTypes.push_back(remappedValue.getType());
    }

    auto jeffFor = jeff::ForOp::create(
        rewriter, op.getLoc(), outTypes, adaptor.getLowerBound(),
        adaptor.getUpperBound(), adaptor.getStep(), initArgs);

    moveRegion(op.getRegion(), jeffFor.getRegion(), rewriter,
               getTypeConverter(), aboveValues, state);

    // Update tensor values
    const auto numResults = op.getNumResults();
    for (auto [i, value] : llvm::enumerate(aboveValues)) {
      if (auto creg = state.cbitState.findRegister(value)) {
        state.cbitState.setCurrentValue(creg, jeffFor.getResult(numResults + i),
                                        op);
      }
    }

    rewriter.replaceOp(op, jeffFor.getResults().take_front(numResults));

    return success();
  }
};

/// Converts scf.while to jeff.while
///
/// @par Example:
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
/// is converted to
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
struct ConvertSCFWhileOpToJeff final
    : RegionMovingConversionPattern<scf::WhileOp> {
  using RegionMovingConversionPattern::RegionMovingConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SetVector<Value> aboveValues;
    getAboveValues(op.getBefore(), aboveValues);
    getAboveValues(op.getAfter(), aboveValues);

    SmallVector<Value> inits;
    llvm::append_range(inits, adaptor.getInits());

    SmallVector<Type> outTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), outTypes))) {
      return failure();
    }

    auto& state = getState();
    for (auto value : aboveValues) {
      Value remappedValue;
      if (auto creg = state.cbitState.findRegister(value)) {
        remappedValue = state.cbitState.getCurrentValue(creg, op);
        if (!remappedValue) {
          return rewriter.notifyMatchFailure(op, "unknown classical register");
        }
      } else {
        remappedValue = rewriter.getRemappedValue(value);
      }
      inits.push_back(remappedValue);
      outTypes.push_back(remappedValue.getType());
    }

    auto jeffWhile =
        jeff::WhileOp::create(rewriter, op.getLoc(), outTypes, inits);

    moveRegion(op.getBefore(), jeffWhile.getBefore(), rewriter,
               getTypeConverter(), aboveValues, state);
    moveRegion(op.getAfter(), jeffWhile.getAfter(), rewriter,
               getTypeConverter(), aboveValues, state);

    // Update tensor values
    const auto numResults = op.getNumResults();
    for (auto [i, value] : llvm::enumerate(aboveValues)) {
      if (auto creg = state.cbitState.findRegister(value)) {
        state.cbitState.setCurrentValue(
            creg, jeffWhile.getResult(numResults + i), op);
      }
    }

    rewriter.replaceOp(op, jeffWhile.getResults().take_front(numResults));

    return success();
  }
};

/// Preserve a unitary call as a native jeff function call.
struct ConvertQCOCallToJeff final : StatefulOpConversionPattern<qco::CallOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (getState().inModifier()) {
      return rewriter.notifyMatchFailure(
          op, "modified calls must be expanded first");
    }
    SmallVector<Type> results;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), results))) {
      return failure();
    }
    auto argAttrs = op.getArgAttrsAttr();
    auto resAttrs = op.getResAttrsAttr();
    auto call = rewriter.replaceOpWithNewOp<func::CallOp>(
        op, op.getCallee(), results, adaptor.getOperands());
    call.setArgAttrsAttr(argAttrs);
    call.setResAttrsAttr(resAttrs);
    return success();
  }
};

/// Replaces returned CBit registers with their latest jeff array values.
struct ConvertFuncReturnOpToJeff final
    : StatefulOpConversionPattern<func::ReturnOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState().cbitState;
    SmallVector<Value> returnValues;
    returnValues.reserve(op.getNumOperands());
    for (auto [operand, adapted] :
         llvm::zip_equal(op.getOperands(), adaptor.getOperands())) {
      auto reg = state.findRegister(operand);
      auto current = reg ? state.getCurrentValue(reg, op) : Value{};
      returnValues.push_back(current ? rewriter.getRemappedValue(current)
                                     : adapted);
    }
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, returnValues);
    return success();
  }
};

/// Type converter for QCO-to-jeff conversion
class QCOToJeffTypeConverter final : public TypeConverter {
public:
  explicit QCOToJeffTypeConverter(MLIRContext* ctx) {
    // Identity conversion for all types by default
    addConversion([](Type type) { return type; });

    addConversion([ctx](IntegerType type) -> Type {
      const auto width = nativeIntegerWidth(type.getWidth());
      return width != 0 ? IntegerType::get(ctx, width) : Type{};
    });

    addConversion([ctx](IndexType /*type*/) -> Type {
      return IntegerType::get(ctx, 32);
    });

    addConversion([ctx](QubitType /*type*/) -> Type {
      return jeff::QubitType::get(ctx);
    });

    addConversion([ctx](RankedTensorType type) -> Type {
      if (isa<QubitType>(type.getElementType())) {
        return jeff::QuregType::get(ctx, type.getShape()[0]);
      }
      return type;
    });
    addConversion([](cbit::RegisterType type) -> Type {
      return RankedTensorType::get({type.getWidth()},
                                   IntegerType::get(type.getContext(), 1));
    });
    addConversion([this](MemRefType type) -> Type {
      const auto size = arraySize(type);
      auto element = convertType(type.getElementType());
      return size && element ? RankedTensorType::get({*size}, element) : Type{};
    });
  }
};

/// Helper for `static_assert` fallbacks in constexpr dispatch (always
/// false).
///
/// The non-type template parameter pack exists only so failed branches
/// can use a dependent `false` value inside `static_assert`.
template <auto...> struct AlwaysFalse : std::false_type {};

/// QCO → jeff gate lowering category.
enum class JeffKind : std::uint8_t {
  /// Lower to a jeff gate from the standard `WellKnownGate` set (jeff spec:
  /// `QubitGate.gate.wellKnown`).
  WellKnown,
  Custom,       //!< Lower to jeff.custom with a name string.
  PPR,          //!< Lower to jeff.ppr with Pauli-gate encoding.
  SpecialU2ToU, //!< Lower qco.u2 via jeff.u with injected θ=π/2.
};

/// Pauli encoding for PPR lowering (1=X, 2=Y, 3=Z).
struct PPRPaulis {
  std::int32_t p0;
  std::int32_t p1;
};

} // namespace

/// Register a gate pattern selected by its jeff representation and arity.
///
/// @param state Lowering state borrowed by every registered pattern.
/// @param customName Name used only for JeffKind::Custom.
/// @param ppr Pauli indices used only for JeffKind::PPR.
template <JeffKind Kind, std::size_t Targets, std::size_t Params,
          typename QCOOpType, typename JeffOpType, bool JeffBaseAdjoint>
static void addQCOToJeffGatePattern(RewritePatternSet& patterns,
                                    TypeConverter& typeConverter,
                                    MLIRContext* context, LoweringState& state,
                                    StringRef customName = {},
                                    const PPRPaulis& ppr = {}) {
  if constexpr (Kind == JeffKind::WellKnown) {
    if constexpr ((Targets == 1 && Params == 0) ||
                  (Targets == 1 && Params == 1) ||
                  (Targets == 1 && Params == 3) ||
                  (Targets == 2 && Params == 0)) {
      patterns.add<ConvertQCOWellKnownGateToJeff<QCOOpType, JeffOpType, Targets,
                                                 Params, JeffBaseAdjoint>>(
          typeConverter, context, &state);
    } else {
      static_assert(AlwaysFalse<Kind, Targets, Params>::value,
                    "addQCOToJeffGatePattern: unhandled JeffKind::WellKnown "
                    "arity/params");
    }
  } else if constexpr (Kind == JeffKind::Custom) {
    patterns.add<ConvertQCOCustomGateToJeff<QCOOpType, Targets, Params>>(
        typeConverter, context, &state, customName, JeffBaseAdjoint);
  } else if constexpr (Kind == JeffKind::PPR) {
    static_assert(Targets == 2 && Params == 1,
                  "QCOToJeff PPR lowering expects exactly 2 targets and 1 "
                  "parameter");
    patterns.add<ConvertQCOPPRGateToJeff<QCOOpType>>(typeConverter, context,
                                                     &state, ppr.p0, ppr.p1);
  } else if constexpr (Kind == JeffKind::SpecialU2ToU) {
    static_assert(std::is_same_v<QCOOpType, U2Op> && Targets == 1 &&
                      Params == 2,
                  "QCOToJeff SpecialU2ToU is only implemented for qco.u2");
    patterns.add<ConvertQCOU2OpToJeff>(typeConverter, context, &state);
  } else {
    static_assert(AlwaysFalse<Kind, Targets, Params>::value,
                  "addQCOToJeffGatePattern: unhandled JeffKind");
  }
}

/// Nested controls combine into one binary gate during lowering.
static bool needsControlDecomposition(CtrlOp op) {
  if (op.getNumQubits() <= MAX_JEFF_CONTROLS) {
    return false;
  }
  auto controls = op.getNumControls();
  auto unitary = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
  while (unitary && isa<CtrlOp, InvOp, PowOp>(unitary.getOperation())) {
    controls += unitary.getNumControls();
    unitary = mqt::getSoleBodyUnitary<UnitaryOpInterface>(
        unitary->getRegion(0).front());
  }
  return controls > MAX_JEFF_CONTROLS;
}

namespace {

/// Pass for converting QCO operations to jeff operations
struct QCOToJeff final : impl::QCOToJeffBase<QCOToJeff> {
  using QCOToJeffBase::QCOToJeffBase;

protected:
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto moduleOp = getOperation();
    if (failed(serializeLayout(moduleOp))) {
      signalPassFailure();
      return;
    }
    bool mayNeedControlDecomposition = false;
    const auto modifiers = moduleOp.walk([&](Operation* op) {
      if (!isa<CtrlOp, InvOp, PowOp>(op)) {
        return WalkResult::advance();
      }
      auto& body = op->getRegion(0).front();
      auto unitary = mqt::getSoleBodyUnitary<UnitaryOpInterface>(body);
      if (!unitary ||
          !llvm::equal(unitary.getInputQubits(), body.getArguments())) {
        op->emitError(
            "jeff conversion requires a single body unitary using every "
            "modifier argument in order; canonicalize or unroll modifiers "
            "before conversion");
        return WalkResult::interrupt();
      }
      if (auto ctrl = dyn_cast<CtrlOp>(op)) {
        mayNeedControlDecomposition |= needsControlDecomposition(ctrl);
      }
      return WalkResult::advance();
    });
    if (modifiers.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (failed(mqt::normalizeGlobalPhases(moduleOp))) {
      signalPassFailure();
      return;
    }
    if (mayNeedControlDecomposition) {
      OpPassManager decomposition(ModuleOp::getOperationName());
      qco::DecomposeMultiControlledOptions options;
      options.minControls = MAX_JEFF_CONTROLS + 1;
      decomposition.addPass(qco::createDecomposeMultiControlled(options));
      if (moduleOp->hasAttr(mqt::TargetEnvAttr::name)) {
        decomposition.addPass(qco::createVerifyTargetConformance());
      }
      if (failed(runPipeline(decomposition, moduleOp))) {
        signalPassFailure();
        return;
      }
    }

    if (moduleOp
            .walk([](bufferization::MaterializeInDestinationOp op) {
              auto constant = op.getSource().getDefiningOp<arith::ConstantOp>();
              auto allocation = op.getDest().getDefiningOp<memref::AllocaOp>();
              if (!constant || !isa<DenseElementsAttr>(constant.getValue()) ||
                  !allocation || !arraySize(allocation.getType())) {
                op.emitError("jeff array initialization requires a constant "
                             "tensor and contiguous local storage");
                return WalkResult::interrupt();
              }
              return WalkResult::advance();
            })
            .wasInterrupted()) {
      signalPassFailure();
      return;
    }

    bool hasArrays = false;
    moduleOp.walk([&](memref::AllocaOp) { hasArrays = true; });
    if (hasArrays) {
      if (moduleOp
              .walk([](memref::CopyOp copy) {
                if (!isa<MemRefType>(copy.getSource().getType()) ||
                    !isa<MemRefType>(copy.getTarget().getType())) {
                  copy.emitError("array copies require ranked storage");
                  return WalkResult::interrupt();
                }
                IRRewriter rewriter(copy.getContext());
                rewriter.setInsertionPoint(copy);
                auto structuredCopy =
                    linalg::CopyOp::create(rewriter, copy.getLoc(),
                                           copy.getSource(), copy.getTarget());
                if (failed(linalg::linalgOpToLoops(rewriter, structuredCopy))) {
                  copy.emitError("could not lower array copy to loops");
                  return WalkResult::interrupt();
                }
                rewriter.eraseOp(structuredCopy);
                rewriter.eraseOp(copy);
                return WalkResult::advance();
              })
              .wasInterrupted()) {
        signalPassFailure();
        return;
      }
      RewritePatternSet arrays(context);
      memref::populateComposeSubViewPatterns(arrays, context);
      memref::populateFoldMemRefAliasOpPatterns(arrays);
      if (failed(applyPatternsGreedily(moduleOp, std::move(arrays)))) {
        signalPassFailure();
        return;
      }
      OpPassManager normalization(ModuleOp::getOperationName());
      normalization.addPass(createLowerAffinePass());
      normalization.addPass(createCanonicalizerPass());
      if (failed(runPipeline(normalization, moduleOp))) {
        signalPassFailure();
        return;
      }
    }
    if (moduleOp
            .walk([](cf::AssertOp op) {
              op.emitError("jeff cannot preserve runtime safety assertions");
              return WalkResult::interrupt();
            })
            .wasInterrupted()) {
      signalPassFailure();
      return;
    }

    RewritePatternSet comparisons(context);
    cbit::populateRegisterComparisonPatterns(comparisons);
    mqt::populateIntegerExpansionPatterns(comparisons);
    if (failed(applyPatternsGreedily(moduleOp, std::move(comparisons)))) {
      signalPassFailure();
      return;
    }
    const auto unsupportedExpressions = moduleOp.walk([](Operation* op) {
      if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
        for (auto type :
             {op->getOperand(0).getType(), op->getResult(0).getType()}) {
          auto integer = dyn_cast<IntegerType>(type);
          if (integer && integer.getWidth() > 64) {
            op->emitError(
                "jeff supports general integer expressions only up to 64 bits");
            return WalkResult::interrupt();
          }
        }
      }
      if (isa<math::AbsIOp, math::IPowIOp>(op)) {
        auto type = dyn_cast<IntegerType>(op->getResult(0).getType());
        if (type && nativeIntegerWidth(type.getWidth()) != type.getWidth()) {
          op->emitError(
              "jeff requires a native integer width for this operation");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (unsupportedExpressions.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    ConversionTarget target(*context);
    RewritePatternSet patterns(context);
    QCOToJeffTypeConverter typeConverter(context);
    TypeConverter initializationTypeConverter(typeConverter);
    initializationTypeConverter.addConversion(
        [&](Value value) -> std::optional<Type> {
          auto type = dyn_cast<RankedTensorType>(value.getType());
          if (!type) {
            return std::nullopt;
          }
          // Flatten and widen only whole-array initializers, not tensor
          // expressions.
          if (value.use_empty() ||
              !llvm::all_of(value.getUsers(), [](Operation* user) {
                return isa<bufferization::MaterializeInDestinationOp>(user);
              })) {
            return type;
          }
          return typeConverter.convertType(
              MemRefType::get(type.getShape(), type.getElementType()));
        });

    LoweringState state;
    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (function.isExternal() || !function.getBody().hasOneBlock() ||
          !isa<func::ReturnOp>(function.getBody().front().getTerminator())) {
        function.emitError("jeff export requires single-block definitions "
                           "ending in func.return");
        signalPassFailure();
        return;
      }
      if (mqt::isEntryPoint(function)) {
        state.entryPointName = function.getSymName();
        mqt::removeEntryPoint(function);
      } else if (llvm::any_of(function.getArgumentTypes(),
                              llvm::IsaPred<cbit::RegisterType, MemRefType>)) {
        function.emitError("classical register arguments in helper functions "
                           "are not supported");
        signalPassFailure();
        return;
      }
      function->removeAttr(mqt::MQTDialect::UnitaryAttrHelper::getNameStr());
      // Input identities and parameter groups still need the MQT name.
      if (failed(serializeInputNames(function))) {
        signalPassFailure();
        return;
      }
    }
    state.cbitState.recordRegisterUses(moduleOp);

    // Configure conversion target
    target.addIllegalDialect<cbit::CBitDialect, QCODialect,
                             qtensor::QTensorDialect, arith::ArithDialect,
                             math::MathDialect, tensor::TensorDialect,
                             bufferization::BufferizationDialect,
                             scf::SCFDialect, memref::MemRefDialect>();
    target.addLegalDialect<jeff::JeffDialect>();
    target.addIllegalOp<LLVM::FshlOp, LLVM::FshrOp>();

    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(
        [&](Operation* op) { return typeConverter.isLegal(op); });
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);

    // Register operation conversion patterns
    jeff::populateNativeToJeffConversionPatterns(patterns,
                                                 &initializationTypeConverter);
    patterns.add<ConvertIntegerExpression, ConvertNegFOp>(typeConverter,
                                                          context);
    patterns.add<ConvertFloatGreaterComparison>(typeConverter, context);
    patterns.add<ConvertArrayInitialization>(initializationTypeConverter,
                                             context, &state);
    patterns.add<ConvertTensorCopy>(typeConverter, context);
    patterns.add<ConvertArrayView, ConvertClassicalAllocToJeff<cbit::AllocOp>,
                 ConvertClassicalAllocToJeff<memref::AllocaOp>,
                 ConvertClassicalStoreToJeff<cbit::StoreOp>,
                 ConvertClassicalStoreToJeff<memref::StoreOp>,
                 ConvertClassicalLoadToJeff<cbit::LoadOp>,
                 ConvertClassicalLoadToJeff<memref::LoadOp>,
                 ConvertCBitReadOpToJeff, ConvertCBitWriteOpToJeff,
                 ConvertQTensorAllocOp, ConvertQTensorExtractOp,
                 ConvertQTensorInsertOp, ConvertQTensorDeallocOp,
                 ConvertQCOAllocOpToJeff, ConvertQCOStaticOpToJeff,
                 ConvertQCOSinkOpToJeff, ConvertQCOMeasureOpToJeff,
                 ConvertQCOResetOpToJeff, ConvertQCOGPhaseOpToJeff>(
        typeConverter, context, &state);

    using JK = JeffKind;
    using PP = PPRPaulis;

    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, IdOp, jeff::IOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, XOp, jeff::XOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, YOp, jeff::YOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, ZOp, jeff::ZOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, HOp, jeff::HOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, SOp, jeff::SOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, SdgOp, jeff::SOp, true>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, TOp, jeff::TOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 0, TdgOp, jeff::TOp, true>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::Custom, 1, 0, SXOp, void, false>(
        patterns, typeConverter, context, state, "sx");
    addQCOToJeffGatePattern<JK::Custom, 1, 0, SXdgOp, void, true>(
        patterns, typeConverter, context, state, "sx");
    addQCOToJeffGatePattern<JK::WellKnown, 1, 1, RXOp, jeff::RxOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 1, RYOp, jeff::RyOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 1, RZOp, jeff::RzOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 1, POp, jeff::R1Op, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::Custom, 1, 2, ROp, void, false>(
        patterns, typeConverter, context, state, "r");
    addQCOToJeffGatePattern<JK::SpecialU2ToU, 1, 2, U2Op, jeff::UOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 1, 3, UOp, jeff::UOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::WellKnown, 2, 0, SWAPOp, jeff::SwapOp, false>(
        patterns, typeConverter, context, state);
    addQCOToJeffGatePattern<JK::Custom, 2, 0, iSWAPOp, void, false>(
        patterns, typeConverter, context, state, "iswap");
    addQCOToJeffGatePattern<JK::Custom, 2, 0, DCXOp, void, false>(
        patterns, typeConverter, context, state, "dcx");
    addQCOToJeffGatePattern<JK::Custom, 2, 0, ECROp, void, false>(
        patterns, typeConverter, context, state, "ecr");
    addQCOToJeffGatePattern<JK::PPR, 2, 1, RXXOp, void, false>(
        patterns, typeConverter, context, state, "_", PP{.p0 = 1, .p1 = 1});
    addQCOToJeffGatePattern<JK::PPR, 2, 1, RYYOp, void, false>(
        patterns, typeConverter, context, state, "_", PP{.p0 = 2, .p1 = 2});
    addQCOToJeffGatePattern<JK::PPR, 2, 1, RZXOp, void, false>(
        patterns, typeConverter, context, state, "_", PP{.p0 = 3, .p1 = 1});
    addQCOToJeffGatePattern<JK::PPR, 2, 1, RZZOp, void, false>(
        patterns, typeConverter, context, state, "_", PP{.p0 = 3, .p1 = 3});
    addQCOToJeffGatePattern<JK::Custom, 2, 2, XXPlusYYOp, void, false>(
        patterns, typeConverter, context, state, "xx_plus_yy");
    addQCOToJeffGatePattern<JK::Custom, 2, 2, XXMinusYYOp, void, false>(
        patterns, typeConverter, context, state, "xx_minus_yy");
    addQCOToJeffGatePattern<JK::Custom, 3, 0, RCCXOp, void, false>(
        patterns, typeConverter, context, state, "rccx");

    patterns.add<ConvertQCOBarrierOpToJeff, ConvertQCOCtrlOpToJeff,
                 ConvertQCOInvOpToJeff, ConvertQCOPowOpToJeff,
                 ConvertQCOYieldOpToJeff, ConvertIfOpToJeff<IfOp>,
                 ConvertIfOpToJeff<scf::IfOp>, ConvertSCFForOpToJeff,
                 ConvertSCFWhileOpToJeff, ConvertQCOCallToJeff,
                 ConvertFuncReturnOpToJeff>(typeConverter, context, &state);

    // Cloned region arguments already have target types. Convert their users
    // before source folds inspect typed quantum operands.
    ConversionConfig config;
    config.foldingMode = DialectConversionFoldingMode::AfterPatterns;
    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns),
                                      config))) {
      signalPassFailure();
      return;
    }

    patchCregYields(moduleOp, state);

    IRRewriter rewriter(context);
    static_cast<void>(runRegionDCE(rewriter, moduleOp->getRegions()));

    if (cleanUp(moduleOp, state).failed()) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir
