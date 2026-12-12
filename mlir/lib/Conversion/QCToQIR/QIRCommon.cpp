/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCToQIR/QIRCommon.h"

#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"
#include "mqt/Target/QIR/Capabilities.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/VersionTuple.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace mlir {
using namespace qc;
using namespace qir;

namespace {

class ContiguousCopyOpLowering final
    : public ConvertOpToLLVMPattern<memref::CopyOp> {
public:
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::CopyOp copy, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto sourceType = dyn_cast<MemRefType>(copy.getSource().getType());
    auto targetType = dyn_cast<MemRefType>(copy.getTarget().getType());
    if (!sourceType || !targetType ||
        !memref::isStaticShapeAndContiguousRowMajor(sourceType) ||
        !memref::isStaticShapeAndContiguousRowMajor(targetType)) {
      return failure();
    }
    auto elementType =
        getTypeConverter()->convertType(sourceType.getElementType());
    if (!elementType) {
      return failure();
    }
    auto loc = copy.getLoc();
    auto source =
        MemRefDescriptor(adaptor.getSource())
            .bufferPtr(rewriter, loc, *getTypeConverter(), sourceType);
    auto target =
        MemRefDescriptor(adaptor.getTarget())
            .bufferPtr(rewriter, loc, *getTypeConverter(), targetType);
    auto arrayType =
        LLVM::LLVMArrayType::get(elementType, sourceType.getNumElements());
    auto value = LLVM::LoadOp::create(rewriter, loc, arrayType, source,
                                      /*alignment=*/1);
    LLVM::StoreOp::create(rewriter, loc, value, target, /*alignment=*/1);
    rewriter.eraseOp(copy);
    return success();
  }
};

} // namespace

void registerQIRClassicalTensorDialects(DialectRegistry& registry) {
  registry.insert<affine::AffineDialect, bufferization::BufferizationDialect,
                  memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect,
                  linalg::LinalgDialect>();
  arith::registerBufferizableOpInterfaceExternalModels(registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);
}

/// Bufferize classical tensors and expose strided-copy loops before lowering.
///
/// Load the dialects registered by `registerQIRClassicalTensorDialects` first.
static LogicalResult prepareQIRClassicalMemory(ModuleOp moduleOp);

FailureOr<std::optional<PayloadSpecification>>
prepareQIRTarget(ModuleOp moduleOp, QIRProfile profile, LoweringState& state,
                 function_ref<LogicalResult(OpPassManager&)> runPipeline,
                 const TargetEnvironment* environment) {
  if (environment == nullptr) {
    return std::optional<PayloadSpecification>{};
  }
  const auto& target = environment->target();
  if (target.nativeOperationsKind() ==
      CompilerTarget::NativeOperations::Kind::Explicit) {
    state.nativeTarget = target;
  }
  const auto& attachedPayload = environment->payloadSpecification();
  const bool adaptive = profile == QIRProfile::Adaptive;
  if (attachedPayload.compilerOutput() !=
      (adaptive ? ProgramFormat::QIRAdaptive : ProgramFormat::QIRBase)) {
    return std::optional<PayloadSpecification>{};
  }
  const auto permits = [&](StringRef id) {
    return llvm::any_of(attachedPayload.capabilities(),
                        [&](const auto& capability) {
                          return capability.id == id && capability.value == 0 &&
                                 capability.constraints.empty();
                        });
  };
  // Returned result registers use the QIR 2.1 array output function.
  state.useWritableResults =
      adaptive && attachedPayload.optionalCapabilitiesKnown() &&
      attachedPayload.versionRange()->contains(llvm::VersionTuple(2, 1)) &&
      permits("qir.writable-results") && permits("qir.arrays");
  auto payload = attachedPayload;
  if (adaptive &&
      llvm::any_of(payload.capabilities(), [](const auto& capability) {
        return (capability.id == ProgramCapability::COUNTED_ITERATION ||
                capability.id == ProgramCapability::MULTIWAY_BRANCHING) &&
               !capability.constraints.empty();
      })) {
    if (failed(prepareQIRClassicalMemory(moduleOp))) {
      return failure();
    }
    OpPassManager preparation(ModuleOp::getOperationName());
    preparation.addPass(mqt::createPromoteClassicalMemory());
    preparation.addPass(mqt::createLegalizeControlFlow());
    if (failed(runPipeline(preparation))) {
      return failure();
    }
    // QIR can classify a while loop as counted after dependence analysis.
    if (!moduleOp.walk([](scf::WhileOp) { return WalkResult::interrupt(); })
             .wasInterrupted()) {
      std::vector<ProgramCapability> capabilities(
          payload.capabilities().begin(), payload.capabilities().end());
      for (auto& capability : capabilities) {
        if (capability.id == ProgramCapability::COUNTED_ITERATION) {
          capability.constraints.clear();
        }
      }
      payload = llvm::cantFail(PayloadSpecification::create(
          payload.format(), std::move(capabilities),
          payload.optionalCapabilitiesKnown()));
    }
  }
  return std::optional{std::move(payload)};
}

LogicalResult
finalizeQIRMetadata(ModuleOp moduleOp, QIRProfile profile,
                    const std::optional<PayloadSpecification>& payload,
                    function_ref<LogicalResult(OpPassManager&)> runPipeline) {
  OpPassManager metadata(ModuleOp::getOperationName());
  populateQIRCleanupPipeline(metadata, profile);
  if (failed(runPipeline(metadata))) {
    return failure();
  }
  return payload ? qir::validateCapabilities(moduleOp, *payload) : success();
}

static LogicalResult prepareQIRClassicalMemory(ModuleOp moduleOp) {
  // Read-only tensors and explicit destinations need no alias analysis.
  bufferization::BufferizationOptions options;
  options.allowUnknownOps = true;
  options.opFilter.allowOperation<arith::ConstantOp, tensor::ExtractOp,
                                  bufferization::MaterializeInDestinationOp>();
  bufferization::BufferizationState state;
  if (failed(bufferization::bufferizeOp(moduleOp, options, state))) {
    return failure();
  }

  if (moduleOp
          .walk([](Operation* op) {
            // The profile converter owns quantum-register storage.
            if (llvm::any_of(llvm::concat<Type>(op->getOperandTypes(),
                                                op->getResultTypes()),
                             [](Type type) {
                               auto memref = dyn_cast<MemRefType>(type);
                               return memref &&
                                      isa<QubitType>(memref.getElementType());
                             })) {
              return WalkResult::advance();
            }
            if (isa<memref::AllocOp, memref::DeallocOp, memref::ReallocOp>(
                    op)) {
              op->emitError("QIR classical storage requires stack allocation");
              return WalkResult::interrupt();
            }
            if (auto alloca = dyn_cast<memref::AllocaOp>(op);
                alloca && !alloca.getType().hasStaticShape()) {
              op->emitError(
                  "QIR classical stack storage requires a static shape");
              return WalkResult::interrupt();
            }
            return WalkResult::advance();
          })
          .wasInterrupted()) {
    return failure();
  }

  // QIR arrays provide loads/stores, not memcpy or the MLIR memrefCopy runtime.
  if (moduleOp
          .walk([](memref::CopyOp copy) {
            auto sourceType = dyn_cast<MemRefType>(copy.getSource().getType());
            auto targetType = dyn_cast<MemRefType>(copy.getTarget().getType());
            if (!sourceType || !targetType) {
              copy.emitError("QIR classical copies require ranked memrefs");
              return WalkResult::interrupt();
            }
            if (isa<QubitType>(sourceType.getElementType())) {
              return WalkResult::advance();
            }
            if (sourceType.hasStaticShape() &&
                sourceType.getNumElements() == 0) {
              copy.erase();
              return WalkResult::advance();
            }
            if (memref::isStaticShapeAndContiguousRowMajor(sourceType) &&
                memref::isStaticShapeAndContiguousRowMajor(targetType)) {
              return WalkResult::advance();
            }
            IRRewriter rewriter(copy.getContext());
            rewriter.setInsertionPoint(copy);
            auto structuredCopy = linalg::CopyOp::create(
                rewriter, copy.getLoc(), copy.getSource(), copy.getTarget());
            if (failed(linalg::linalgOpToLoops(rewriter, structuredCopy))) {
              copy.emitError("could not lower strided copy to loops");
              return WalkResult::interrupt();
            }
            rewriter.eraseOp(structuredCopy);
            rewriter.eraseOp(copy);
            return WalkResult::advance();
          })
          .wasInterrupted()) {
    return failure();
  }

  return success();
}

LogicalResult finalizeQIRConversion(ModuleOp moduleOp, ConversionTarget& target,
                                    LLVMTypeConverter& typeConverter) {
  if (failed(prepareQIRClassicalMemory(moduleOp))) {
    return failure();
  }
  auto* ctx = moduleOp.getContext();
  RewritePatternSet patterns(ctx);
  target.addIllegalDialect<affine::AffineDialect, arith::ArithDialect,
                           cf::ControlFlowDialect, math::MathDialect,
                           memref::MemRefDialect, scf::SCFDialect,
                           linalg::LinalgDialect, tensor::TensorDialect,
                           bufferization::BufferizationDialect>();
  LLVMTypeConverter memoryTypeConverter(ctx);
  populateSCFToControlFlowConversionPatterns(patterns);
  memref::populateExpandStridedMetadataPatterns(patterns);
  populateAffineToStdConversionPatterns(patterns);
  patterns.add<ContiguousCopyOpLowering>(memoryTypeConverter,
                                         PatternBenefit(2));
  populateFinalizeMemRefToLLVMConversionPatterns(memoryTypeConverter, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
  arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  populateMathToLLVMConversionPatterns(typeConverter, patterns);
  if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
    return failure();
  }
  // The array overload would copy the casts into this set anyway.
  DenseSet<UnrealizedConversionCastOp> casts;
  moduleOp.walk([&](UnrealizedConversionCastOp cast) { casts.insert(cast); });
  SmallVector<UnrealizedConversionCastOp> remaining;
  reconcileUnrealizedCasts(casts, &remaining);
  if (!remaining.empty()) {
    return remaining.front().emitError(
        "failed to legalize operation 'builtin.unrealized_conversion_cast'");
  }
  return success();
}

QCToQIRTypeConverter::QCToQIRTypeConverter(MLIRContext* ctx)
    : LLVMTypeConverter(ctx) {
  addConversion([ctx](QubitType) { return LLVM::LLVMPointerType::get(ctx); });
  addConversion(
      [ctx](cbit::RegisterType) { return LLVM::LLVMPointerType::get(ctx); });
  addConversion([ctx](MemRefType type) -> Type {
    if (isa<QubitType>(type.getElementType())) {
      return LLVM::LLVMPointerType::get(ctx);
    }
    return type;
  });
};

CompilerTarget::OperationMatch
LoweringState::nativeOperation(StringRef name, ValueRange qubits,
                               ValueRange parameters,
                               size_t numControls) const {
  SmallVector<CompilerTarget::SiteId> sites;
  for (auto qubit : qubits) {
    auto pointer = qubit.getDefiningOp<LLVM::IntToPtrOp>();
    auto index = pointer ? getConstantIntValue(pointer.getArg()) : std::nullopt;
    if (!index) {
      sites.clear();
      break;
    }
    sites.push_back(*index);
  }
  SmallVector<std::optional<double>> values;
  for (auto parameter : parameters) {
    values.push_back(mqt::valueToDouble(parameter));
  }
  return nativeTarget->findOperation(
      name, qubits.size(), values,
      sites.size() == qubits.size()
          ? std::optional<ArrayRef<CompilerTarget::SiteId>>(sites)
          : std::nullopt,
      numControls);
}

LogicalResult LoweringState::nameNativeCall(LLVM::CallOp call, StringRef name,
                                            ValueRange qubits) const {
  if (!nativeTarget) {
    return success();
  }
  const auto* capability = nativeOperation(name, qubits, {}).capability;
  if (capability == nullptr) {
    return call.emitError("target does not support emitted QIR operation");
  }
  call->setAttr(
      qir::QIR_NATIVE_NAME_ATTR,
      StringAttr::get(
          call.getContext(),
          (Twine("__quantum__qis__") + capability->name() + "__body").str()));
  return success();
}

/// Emit a global phase if the target keeps global phases.
static void emitNativePhase(ConversionPatternRewriter& rewriter,
                            Operation* anchor, double phase,
                            const LoweringState& state) {
  const std::optional<double> parameter = phase;
  const auto* capability =
      state.nativeTarget
          ->findOperation("gphase", 0, parameter,
                          ArrayRef<CompilerTarget::SiteId>{})
          .capability;
  if (capability == nullptr) {
    return;
  }
  Value value = LLVM::ConstantOp::create(rewriter, anchor->getLoc(),
                                         rewriter.getF64FloatAttr(phase));
  auto call = qir::emitQISCall(rewriter, anchor, anchor->getLoc(), value, {},
                               {}, QIR_GPHASE);
  call->setAttr(
      qir::QIR_NATIVE_NAME_ATTR,
      rewriter.getStringAttr(
          (Twine("__quantum__qis__") + capability->name() + "__body").str()));
}

/// Helper to convert a QC operation to a LLVM CallOp
///
/// @tparam QCOpType The operation type of the QC operation
/// @tparam QCOpAdaptorType The OpAdaptor type of the QC operation
/// @param op The QC operation instance to convert
/// @param adaptor The OpAdaptor of the QC operation
/// @param rewriter The pattern rewriter
/// @param controls Converted controls for this gate
/// @param fnName The name of the QIR function to call
/// @param numTargets The number of targets
/// @param numParams The number of parameters
/// @return LogicalResult Success or failure of the conversion
template <typename QCOpType, typename QCOpAdaptorType>
static LogicalResult convertUnitaryToCallOp(
    QCOpType& op, QCOpAdaptorType& adaptor, ConversionPatternRewriter& rewriter,
    ValueRange controls, StringRef fnName, const size_t numTargets,
    const size_t numParams, LoweringState& state, StringRef genericName = {}) {
  auto convertedOperands = adaptor.getOperands();
  auto targets = convertedOperands.take_front(numTargets);
  auto parameters = convertedOperands.drop_front(numTargets);
  assert(parameters.size() == numParams && "unexpected gate parameter count");

  std::string nativeName;
  SmallVector<Value> callParameters(parameters);
  bool nativeDeclaration = false;
  if (state.nativeTarget) {
    auto unitary = cast<UnitaryOpInterface>(op.getOperation());
    SmallVector<Value> qubits(controls);
    llvm::append_range(qubits, targets);
    const auto symbol = unitary.getBaseSymbol();
    const auto [capability, genericControls] =
        state.nativeOperation(symbol, qubits, parameters, controls.size());
    if (capability == nullptr) {
      return op.emitError("target does not support emitted QIR operation");
    }
    if (genericControls) {
      fnName = genericName;
    }
    nativeName = (Twine("__quantum__qis__") + capability->name() +
                  (genericControls ? "__ctl" : "__body"))
                     .str();
    // A native alias call takes only the open parameters, like opaque calls.
    if (const auto alias = capability->nativeAlias()) {
      callParameters.clear();
      for (const auto [fixed, parameter] :
           llvm::zip_equal(alias->parameters, parameters)) {
        if (!fixed) {
          callParameters.push_back(parameter);
        }
      }
      nativeDeclaration = true;
      if (alias->globalPhase != 0.) {
        emitNativePhase(rewriter, op, -alias->globalPhase, state);
      }
    }
    if (!genericControls && !controls.empty() && fnName == genericName) {
      nativeDeclaration = true;
    }
    if (nativeDeclaration) {
      fnName = nativeName;
    }
  }
  auto call = qir::emitQISCall(rewriter, op, op.getLoc(), callParameters,
                               controls, targets, fnName);
  if (!nativeName.empty()) {
    call->setAttr(qir::QIR_NATIVE_NAME_ATTR,
                  rewriter.getStringAttr(nativeName));
  }
  if (nativeDeclaration) {
    auto declaration = SymbolTable::lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(
        call, call.getCalleeAttr());
    for (auto index = callParameters.size();
         index < declaration.getNumArguments(); ++index) {
      declaration.setArgAttr(index, qir::QIR_QUBIT_ARG_ATTR,
                             rewriter.getUnitAttr());
    }
  }
  rewriter.eraseOp(op);
  return success();
}

namespace {

/// Lower a unitary gate to a QIR call selected by its active control count.
///
/// For example, qc.rx(θ) becomes
/// `__quantum__qis__rx__body(θ, qubit)` without controls. The shared
/// qir::emitQISCall helper owns argument packing for controlled calls.
///
/// @tparam GetFnName Map the number of controls to the QIR callee name.
template <typename OpType, std::size_t NumTargets, std::size_t NumParams,
          auto GetFnName>
struct ConvertQCUnitaryOpQIR : StatefulOpConversionPattern<OpType> {
  using StatefulOpConversionPattern<OpType>::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(OpType op, OpType::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState();
    const auto it = state.controlledGates.find(op);
    ValueRange controls = it != state.controlledGates.end()
                              ? ValueRange(it->second)
                              : ValueRange{};
    const auto fnName = GetFnName(controls.size());
    auto result =
        convertUnitaryToCallOp(op, adaptor, rewriter, controls, fnName,
                               NumTargets, NumParams, state, GetFnName(3));
    if (it != state.controlledGates.end()) {
      state.controlledGates.erase(it);
    }
    return result;
  }
};

/// Converts qc.static to llvm.inttoptr
///
/// Converts a static qubit reference to an LLVM pointer by creating a constant
/// with the qubit index and converting it to a pointer. The pointer is cached
/// in the lowering state for reuse.
///
/// @par Example:
/// ```mlir
/// %q0 = qc.static 0 : !qc.qubit
/// ```
/// is converted to
/// ```mlir
/// %c0 = llvm.mlir.constant(0 : i64) : i64
/// %q0 = llvm.inttoptr %c0 : i64 to !llvm.ptr
/// ```
struct ConvertQCStaticOp final : StatefulOpConversionPattern<StaticOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(StaticOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    const auto index = static_cast<int64_t>(op.getIndex());
    auto& state = getState();

    const OpBuilder::InsertionGuard guard(rewriter);

    rewriter.setInsertionPoint(state.entryBlock->getTerminator());

    Value qubit;
    if (const auto it = state.staticQubits.find(index);
        it != state.staticQubits.end()) {
      qubit = it->second;
    } else {
      qubit = createPointerFromIndex(rewriter, op.getLoc(), index);
      state.staticQubits.try_emplace(index, qubit);
    }
    rewriter.replaceOp(op, qubit);

    return success();
  }
};

/// Converts qc.gphase to QIR gphase
///
/// @par Example:
/// ```mlir
/// qc.gphase(%theta)
/// ```
/// is converted to
/// ```mlir
/// llvm.call @__quantum__qis__gphase__body(%theta) : (f64) -> ()
/// ```
struct ConvertQCGPhaseOp final : StatefulOpConversionPattern<GPhaseOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(GPhaseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    if (state.controlledGates.contains(op)) {
      return op.emitError("Controlled GPhaseOps cannot be converted to QIR");
    }
    return convertUnitaryToCallOp(op, adaptor, rewriter, ValueRange{},
                                  QIR_GPHASE, 0, 1, state);
  }
};

// BarrierOp

/// Erases qc.barrier operation, as it is a no-op in QIR
struct ConvertQCBarrierOp final : StatefulOpConversionPattern<BarrierOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(BarrierOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

/// Inlines qc.ctrl region removes the operation
struct ConvertQCCtrlOp final : StatefulOpConversionPattern<CtrlOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(CtrlOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();

    if (state.controlledGates.contains(op)) {
      return rewriter.notifyMatchFailure(op,
                                         "Nested CtrlOps are not supported");
    }

    auto unitaries = op.getBody()->getOps<UnitaryOpInterface>();
    auto it = unitaries.begin();
    UnitaryOpInterface bodyUnitary;
    if (it != unitaries.end()) {
      bodyUnitary = *it;
      if (++it != unitaries.end()) {
        return rewriter.notifyMatchFailure(
            op,
            "CtrlOps with multiple body unitaries are not supported. Run the "
            "unroll-modifiers pass before the conversion");
      }
    }

    if (bodyUnitary && !isa<BarrierOp, IdOp>(bodyUnitary.getOperation())) {
      state.controlledGates.try_emplace(bodyUnitary.getOperation(),
                                        llvm::to_vector(adaptor.getControls()));
    }

    // Inline block and remove operation
    rewriter.inlineBlockBefore(&op.getRegion().front(), op,
                               adaptor.getTargets());
    rewriter.eraseOp(op);
    return success();
  }
};

/// Erases qc.yield operation
struct ConvertQCYieldOp final : StatefulOpConversionPattern<YieldOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(YieldOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void addInitialize(LLVM::LLVMFuncOp& main, MLIRContext* ctx,
                   LoweringState& state) {
  OpBuilder builder(ctx);
  auto ptrType = LLVM::LLVMPointerType::get(ctx);
  auto voidType = LLVM::LLVMVoidType::get(ctx);

  builder.setInsertionPointToStart(state.entryBlock);

  auto initSig = LLVM::LLVMFunctionType::get(voidType, ptrType);
  auto initDec =
      getOrCreateFunctionDeclaration(builder, main, QIR_INITIALIZE, initSig);
  auto zero = LLVM::ZeroOp::create(builder, main->getLoc(), ptrType);
  LLVM::CallOp::create(builder, main->getLoc(), initDec, zero.getResult());
}

void addOutputRecording(LLVM::LLVMFuncOp& main, MLIRContext* ctx,
                        LoweringState& state) {
  OpBuilder builder(ctx);
  auto returnOp = cast<LLVM::ReturnOp>(&main.getBlocks().back().back());
  builder.setInsertionPoint(returnOp);
  auto returned = returnOp.getOperand(0);
  SmallVector<qir::OutputRecord> outputs;
  outputs.reserve(state.returnedOutputs.size());
  for (const auto& output : state.returnedOutputs) {
    if (const auto* index = std::get_if<int64_t>(&output)) {
      auto value = builder.createOrFold<LLVM::ExtractValueOp>(
          returnOp.getLoc(), returned, ArrayRef<int64_t>{*index});
      outputs.push_back({
          .label = "__unnamed__" + std::to_string(outputs.size()),
          .value = value,
      });
      continue;
    }
    if (const auto* array = std::get_if<qir::ArrayOutput>(&output)) {
      outputs.push_back({
          .label = "__unnamed__" + std::to_string(outputs.size()),
          .value = array,
      });
      continue;
    }
    auto* operation = std::get<Operation*>(output);
    if (auto* const it = state.cregs.find(operation); it != state.cregs.end()) {
      const auto& reg = it->second;
      outputs.push_back({.label = reg.label, .value = &reg});
    } else {
      outputs.push_back(state.measuredResults.at(operation));
    }
  }
  if (isa<LLVM::LLVMStructType>(returned.getType())) {
    auto status = builder.createOrFold<LLVM::ExtractValueOp>(
        returnOp.getLoc(), returned, ArrayRef<int64_t>{0});
    returnOp->setOperands(status);
    main.setFunctionType(
        LLVM::LLVMFunctionType::get(status.getType(), main.getArgumentTypes()));
  }
  emitOutputRecording(builder, main, outputs);
}

void populateQCToQIRPatterns(RewritePatternSet& patterns,
                             QCToQIRTypeConverter& typeConverter,
                             MLIRContext* ctx, LoweringState& state) {
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  patterns.add<ConvertQCUnitaryOpQIR<qc::KEY##Op, (TARGETS), (PARAMS),         \
                                     &getFnName##GETTER>>(typeConverter, ctx,  \
                                                          &state);
#include "mqt/Conversion/GateTable.def"

  patterns.add<ConvertQCBarrierOp, ConvertQCCtrlOp, ConvertQCYieldOp,
               ConvertQCStaticOp, ConvertQCGPhaseOp>(typeConverter, ctx,
                                                     &state);
}

Value getResultPtr(LoweringState& state, Operation* op,
                   ConversionPatternRewriter& rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(state.entryBlock->getTerminator());
  const auto index = state.staticRegisterResults +
                     static_cast<int64_t>(state.numScalarResults++);
  if (auto it = state.measuredResults.find(op);
      it != state.measuredResults.end()) {
    it->second.label = "__unnamed__" + std::to_string(index);
  }
  return createPointerFromIndex(rewriter, op->getLoc(), index);
}

/// Summarize the interference before each store in one block traversal.
///
/// Only stores to distinct constant-index locations in direct allocations can
/// be crossed.
static DenseSet<Operation*> findStoreFusionCandidates(Block* block) {
  DenseSet<Operation*> candidates;
  DenseMap<Operation*, size_t> measurements;
  DenseMap<std::pair<Value, int64_t>, size_t> lastStoreAtIndex;
  size_t lastStore = 0;
  size_t lastBarrier = 0;
  size_t position = 0;
  for (auto& operation : *block) {
    ++position;
    if (isa<MeasureOp>(operation)) {
      measurements[&operation] = position;
    }
    if (auto store = dyn_cast<cbit::StoreOp>(operation)) {
      const auto index = getConstantIntValue(store.getIndex());
      const bool knownLocation =
          index && store.getReg().getDefiningOp<cbit::AllocOp>();
      auto conflict = std::max(lastBarrier, lastStore);
      if (knownLocation) {
        conflict = std::max(lastBarrier,
                            lastStoreAtIndex.lookup({store.getReg(), *index}));
      }
      auto measure = store.getValue().getDefiningOp<MeasureOp>();
      if (measure && measurements.lookup(measure.getOperation()) > conflict) {
        candidates.insert(store.getOperation());
      }
      if (knownLocation) {
        lastStore = position;
        lastStoreAtIndex[{store.getReg(), *index}] = position;
      } else {
        lastBarrier = position;
      }
      continue;
    }
    // Fresh allocations and quantum effects cannot access existing CBit
    // storage.
    if (isa<cbit::AllocOp, qc::AllocOp, qc::DeallocOp, qc::GPhaseOp>(
            operation)) {
      continue;
    }
    const auto effects = getEffectsRecursively(&operation);
    if (!effects || !llvm::all_of(*effects, [](const auto& effect) {
          auto value = effect.getValue();
          if (!value) {
            return false;
          }
          if (isa<QubitType>(value.getType())) {
            return true;
          }
          auto memref = dyn_cast<MemRefType>(value.getType());
          return memref && isa<QubitType>(memref.getElementType());
        })) {
      lastBarrier = position;
    }
  }
  return candidates;
}

/// Give opaque quantum functions QIS symbols without expanding their bodies.
static LogicalResult
nameOpaqueQIRGates(ModuleOp moduleOp,
                   const std::optional<CompilerTarget>& target) {
  auto* ctx = moduleOp.getContext();
  SmallVector<func::FuncOp> opaque;
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    if (function.isExternal() &&
        llvm::any_of(function.getArgumentTypes(),
                     [](Type type) { return isa<qc::QubitType>(type); })) {
      opaque.push_back(function);
    }
  }
  if (opaque.empty()) {
    return success();
  }
  struct GateName {
    StringAttr source;
    StringAttr symbol;
  };
  DenseSet<Operation*> named;
  DenseMap<StringAttr, GateName> renames;
  for (auto function : opaque) {
    auto source = function->getAttrOfType<StringAttr>(
        mqt::MQTDialect::SourceNameAttrHelper::getNameStr());
    StringRef name = source ? source.getValue() : function.getSymName();
    auto baseName = name;
    size_t controls = 0;
    // Resolve standard scalar aliases; other names remain opaque.
    while (controls < 2 && baseName.consume_front("c")) {
      ++controls;
    }
    std::string symbol = (Twine("__quantum__qis__") + name + "__body").str();
    auto types = function.getArgumentTypes();
    const auto parameters = static_cast<size_t>(
        llvm::count_if(types, [](Type type) { return type.isF64(); }));
    const auto qubits = types.size() - parameters;
    bool validSignature = name != "mz" && name != "reset" && name != "gphase";
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  if ((baseName == qc::KEY##Op::getBaseSymbol() &&                             \
       !(baseName == "u" && controls != 0)) ||                                 \
      (baseName == #NAME && StringRef(#SUFFIX) == "body")) {                   \
    symbol = qir::getFnName##GETTER(controls);                                 \
    validSignature = parameters == (PARAMS) && qubits == (TARGETS) + controls; \
  }
#include "mqt/Conversion/GateTable.def"
    if (!validSignature || function.getNumResults() != 0 ||
        !llvm::all_of(types.take_front(parameters),
                      [](Type type) { return type.isF64(); }) ||
        !llvm::all_of(types.drop_front(parameters),
                      [](Type type) { return isa<qc::QubitType>(type); })) {
      return function.emitError("unsupported opaque QIR gate signature: ")
             << name;
    }
    auto* existing = moduleOp.lookupSymbol(symbol);
    if (existing != nullptr && existing != function) {
      auto declaration = dyn_cast<func::FuncOp>(existing);
      if (!named.contains(existing) || !declaration ||
          !declaration.isExternal() ||
          declaration.getFunctionType() != function.getFunctionType()) {
        return function.emitError("conflicting opaque QIR gate declaration: ")
               << symbol;
      }
    }
    const auto symbolAttr = StringAttr::get(ctx, symbol);
    renames[function.getSymNameAttr()] = {
        source ? source : function.getSymNameAttr(),
        symbolAttr,
    };
    if (existing != nullptr && existing != function) {
      function.erase();
      continue;
    }
    function.setSymName(symbolAttr);
    for (size_t index = parameters; index < types.size(); ++index) {
      function.setArgAttr(index, qir::QIR_QUBIT_ARG_ATTR, UnitAttr::get(ctx));
    }
    named.insert(function);
  }
  const auto nameNativeCall = [&](func::CallOp call,
                                  StringRef name) -> LogicalResult {
    SmallVector<CompilerTarget::SiteId> sites;
    SmallVector<std::optional<double>> values;
    for (auto operand : call.getOperands()) {
      if (operand.getType().isF64()) {
        values.push_back(mqt::valueToDouble(operand));
      } else if (auto site = operand.getDefiningOp<qc::StaticOp>()) {
        sites.push_back(static_cast<CompilerTarget::SiteId>(site.getIndex()));
      } else {
        return call.emitError("native QIR gates require static target sites");
      }
    }
    const auto* capability =
        target->findNativeCall(name, sites.size(), values, sites);
    if (capability == nullptr) {
      return call.emitError("external gate is not native for the target: ")
             << name;
    }
    call->setAttr(
        qir::QIR_NATIVE_NAME_ATTR,
        StringAttr::get(
            ctx,
            (Twine("__quantum__qis__") + capability->name() + "__body").str()));

    return success();
  };

  // Validate calls by their source name before rewriting all symbol uses.
  AttrTypeReplacer replacer;
  replacer.addReplacement(
      [&](FlatSymbolRefAttr reference) -> std::optional<Attribute> {
        if (auto renamed = renames.lookup(reference.getAttr()).symbol) {
          return FlatSymbolRefAttr::get(renamed);
        }
        return std::nullopt;
      });
  auto walk = moduleOp.walk([&](Operation* op) {
    if (auto call = dyn_cast<func::CallOp>(op); target && call) {
      if (auto source = renames.lookup(call.getCalleeAttr().getAttr()).source;
          source && failed(nameNativeCall(call, source.getValue()))) {
        return WalkResult::interrupt();
      }
    }
    replacer.replaceElementsIn(op);
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

SmallVector<cbit::StoreOp> getFusedStores(qc::MeasureOp measure) {
  SmallVector<cbit::StoreOp> stores;
  for (auto* user : measure->getUsers()) {
    if (auto store = dyn_cast<cbit::StoreOp>(user);
        store && store->hasAttr(QIR_FUSED_STORE_ATTR)) {
      stores.push_back(store);
    }
  }
  return stores;
}

/// Initialize observable bits of a zero-initialized, result-backed register.
/// Static QIR result IDs have no specified initial value.
static void initializeWritableRegister(cbit::AllocOp alloc,
                                       OpBuilder& builder) {
  llvm::SmallDenseSet<int64_t> assigned;
  if (!cbit::mayObserveInitialZero(alloc, &assigned)) {
    return;
  }
  builder.setInsertionPointAfter(alloc);
  Value zero;
  for (int64_t i = 0; i < alloc.getType().getWidth(); ++i) {
    if (!assigned.contains(i)) {
      if (!zero) {
        zero = arith::ConstantIntOp::create(builder, alloc.getLoc(), 0, 1);
      }
      auto index = arith::ConstantIndexOp::create(builder, alloc.getLoc(), i);
      cbit::StoreOp::create(builder, alloc.getLoc(), zero, alloc, index);
    }
  }
}

void visitForwardedCBitRegisters(Operation* op,
                                 function_ref<void(Value, Value)> visit) {
  if (auto select = dyn_cast<arith::SelectOp>(op)) {
    if (isa<cbit::RegisterType>(select.getType())) {
      visit(select.getTrueValue(), select.getResult());
      visit(select.getFalseValue(), select.getResult());
    }
  } else if (auto branch = dyn_cast<BranchOpInterface>(op)) {
    for (auto [i, successor] : llvm::enumerate(op->getSuccessors())) {
      auto operands = branch.getSuccessorOperands(i);
      auto args = successor->getArguments().drop_front(
          operands.getProducedOperandCount());
      for (auto [source, dest] :
           llvm::zip_equal(operands.getForwardedOperands(), args)) {
        if (isa<cbit::RegisterType>(dest.getType())) {
          visit(source, dest);
        }
      }
    }
  } else if (auto regions = dyn_cast<RegionBranchOpInterface>(op)) {
    RegionBranchSuccessorMapping mapping;
    regions.getSuccessorOperandInputMapping(mapping);
    for (const auto& [operand, inputs] : mapping) {
      if (isa<cbit::RegisterType>(operand->get().getType())) {
        for (Value input : inputs) {
          visit(operand->get(), input);
        }
      }
    }
  }
}

/// Capture the array at its original read, before any subsequent writes.
///
/// The QIR epilogue records the elements after all computation has finished.
static FailureOr<qir::ArrayOutput>
captureArrayOutput(bufferization::AllocTensorOp copy) {
  auto view = copy.getCopy()
                  ? copy.getCopy().getDefiningOp<bufferization::ToTensorOp>()
                  : nullptr;
  auto type = cast<RankedTensorType>(copy.getResult().getType());
  auto element = type.getElementType();
  if (!view || !view->hasOneUse() || !copy->hasOneUse() ||
      !isa<MemRefType>(view.getBuffer().getType()) || !type.hasStaticShape() ||
      type.getRank() < 1 || type.getRank() > 7 ||
      !(element.isInteger(1) || element.isSignlessInteger(64) ||
        element.isF64())) {
    return copy.emitError(
        "Adaptive QIR requires an array snapshot with one to seven static "
        "dimensions and i1, i64 or f64 elements");
  }
  // Recording emits one call per element. Empty headers would omit the
  // element type and any remaining dimensions.
  const auto count = ShapedType::tryGetNumElements(type.getShape());
  if (!count || *count == 0 || *count > 100'000) {
    return copy.emitError(
        "Adaptive QIR array outputs require 1 to 100000 elements");
  }
  OpBuilder builder(view);
  auto loc = view.getLoc();
  qir::ArrayOutput result{.shape = type.getShape(), .elements = {}};
  result.elements.reserve(static_cast<size_t>(*count));
  SmallVector<Value> indices(result.shape.size());
  for (int64_t index = 0; index < *count; ++index) {
    auto offset = index;
    for (size_t dim = indices.size(); dim-- > 0;) {
      indices[dim] = arith::ConstantIndexOp::create(builder, loc,
                                                    offset % result.shape[dim]);
      offset /= result.shape[dim];
    }
    result.elements.push_back(
        memref::LoadOp::create(builder, loc, view.getBuffer(), indices));
  }
  return result;
}

LogicalResult prepareClassicalResults(Operation* moduleOp, LoweringState& state,
                                      bool allowComputedOutputs) {
  auto funcOp = mqt::getEntryPoint(cast<ModuleOp>(moduleOp));
  bool hasInvalidMemory = false;
  const auto isQubitRegister = [](Type type) {
    auto memref = dyn_cast<MemRefType>(type);
    return memref && isa<QubitType>(memref.getElementType());
  };
  moduleOp->walk([&](Operation* operation) {
    if (operation->getDiscardableAttr(qir::QIR_NATIVE_NAME_ATTR)) {
      operation->removeDiscardableAttr(qir::QIR_NATIVE_NAME_ATTR);
    }
    if (operation->getDiscardableAttr(QIR_FUSED_STORE_ATTR)) {
      operation->removeDiscardableAttr(QIR_FUSED_STORE_ATTR);
    }
    if (isa<cbit::AllocOp, MeasureOp>(operation) &&
        operation->getParentOfType<func::FuncOp>() != funcOp) {
      operation->emitError("QIR conversion requires measurements and CBit "
                           "allocations in the entry function");
      hasInvalidMemory = true;
    }

    if (auto alloc = dyn_cast<memref::AllocOp>(operation);
        alloc && isa<QubitType>(alloc.getType().getElementType()) &&
        alloc.getType().getRank() != 1 &&
        alloc->getParentOfType<func::FuncOp>() == funcOp) {
      alloc.emitError(
          "QIR conversion only supports one-dimensional qc.qubit registers");
      hasInvalidMemory = true;
    }
    if (auto alloc = dyn_cast<cbit::AllocOp>(operation)) {
      auto& reg = state.cregs[operation];
      reg.record = false;
      reg.size = alloc.getType().getWidth();
      if (auto name = alloc->getAttrOfType<StringAttr>(
              mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())) {
        reg.label = name.str();
      }
    }

    // Quantum registers lower to pointers. Passing one to an operation
    // lowered separately can request an incompatible memref descriptor.
    if (auto function = dyn_cast<func::FuncOp>(operation);
        function && !function.isExternal() &&
        llvm::any_of(function.getArguments(), [&](Value argument) {
          return !argument.use_empty() && isQubitRegister(argument.getType());
        })) {
      function.emitError("QIR conversion requires quantum-register calls to "
                         "be inlined; compile the program before export");
      hasInvalidMemory = true;
    }
    const bool isCall = isa<func::CallOp, func::CallIndirectOp>(operation);
    const bool transfersValue =
        isCall ||
        isa<BranchOpInterface, RegionBranchOpInterface,
            RegionBranchTerminatorOpInterface, arith::SelectOp, func::ReturnOp>(
            operation);
    if (transfersValue &&
        (llvm::any_of(operation->getOperandTypes(), isQubitRegister) ||
         llvm::any_of(operation->getResultTypes(), isQubitRegister))) {
      operation->emitError(
          isCall ? "QIR conversion requires quantum-register calls to be "
                   "inlined; compile the program before export"
                 : "QIR conversion does not support selecting or forwarding "
                   "quantum register handles");
      hasInvalidMemory = true;
    }
    if (!isCall) {
      return;
    }
    const auto isRegister = [](Type type) {
      return isa<cbit::RegisterType>(type);
    };
    if (llvm::any_of(operation->getOperandTypes(), isRegister) ||
        llvm::any_of(operation->getResultTypes(), isRegister)) {
      operation->emitError(
          "QIR conversion does not support CBit registers in calls; "
          "read or write scalar values before the call");
      hasInvalidMemory = true;
    }
  });
  if (hasInvalidMemory) {
    return failure();
  }
  if (failed(
          nameOpaqueQIRGates(cast<ModuleOp>(moduleOp), state.nativeTarget))) {
    return failure();
  }
  // `func.return` only terminates top-level blocks of its function.
  func::ReturnOp returnOp;
  for (auto& block : funcOp.getBody()) {
    if (auto terminator = dyn_cast_or_null<func::ReturnOp>(
            block.empty() ? nullptr : &block.back())) {
      if (returnOp) {
        returnOp = {};
        break;
      }
      returnOp = terminator;
    }
  }
  if (!returnOp) {
    return funcOp.emitError(
        "QIR output requires a single return in the entry function");
  }
  SmallVector<cbit::StoreOp> consumedStores;
  DominanceInfo dominance(funcOp);
  IRRewriter rewriter(moduleOp->getContext());

  size_t registerCount = 0;
  SmallVector<Value> scalarOutputs;
  SmallVector<bufferization::AllocTensorOp> snapshots;
  for (auto operand : returnOp.getOperands()) {
    if (isa<RankedTensorType>(operand.getType())) {
      auto copy = operand.getDefiningOp<bufferization::AllocTensorOp>();
      if (!allowComputedOutputs || !copy) {
        return returnOp.emitError("QIR array outputs require an owned tensor "
                                  "snapshot and the Adaptive Profile");
      }
      auto array = captureArrayOutput(copy);
      if (failed(array)) {
        return failure();
      }
      state.returnedOutputs.emplace_back(std::move(*array));
      snapshots.push_back(copy);
      continue;
    }
    auto* definition = operand.getDefiningOp();
    if (isa_and_nonnull<MeasureOp>(definition)) {
      state.measuredResults.try_emplace(
          definition, qir::OutputRecord{
                          .label = "__unnamed__" +
                                   std::to_string(state.returnedOutputs.size()),
                          .value = Value{},
                      });
      state.returnedOutputs.push_back(definition);
    } else if (auto* const it = state.cregs.find(definition);
               it != state.cregs.end()) {
      auto& reg = it->second;
      if (!reg.record) {
        if (reg.label.empty()) {
          reg.label = "c" + std::to_string(registerCount);
        }
        ++registerCount;
        reg.record = true;
      }
      state.returnedOutputs.push_back(definition);
    } else if (allowComputedOutputs && operand.getType().isInteger(1)) {
      scalarOutputs.push_back(operand);
      state.returnedOutputs.emplace_back(
          static_cast<int64_t>(scalarOutputs.size()));
    } else {
      return returnOp.emitError(
          "QIR entry return supports only direct measurements and CBit "
          "allocations, plus Boolean scalars in Adaptive Profile; other "
          "scalar program outputs are not supported");
    }
  }

  std::optional<llvm::EquivalenceClasses<Value>> aliases;
  const auto useBooleanStorage = [&](Value reg) {
    auto& output = state.lookupRegister(reg.getDefiningOp());
    if (output.booleanStorage) {
      return;
    }
    output.booleanStorage = true;
    if (llvm::all_of(reg.getUsers(), [](Operation* user) {
          return isa<cbit::StoreOp, cbit::LoadOp, func::ReturnOp>(user);
        })) {
      return;
    }
    if (!aliases) {
      aliases.emplace();
      funcOp.walk([&](Operation* op) {
        visitForwardedCBitRegisters(op, [&](Value source, Value dest) {
          aliases->unionSets(source, dest);
        });
      });
    }
    for (Value alias : aliases->members(reg)) {
      if (auto* const it = state.cregs.find(alias.getDefiningOp());
          it != state.cregs.end() && it->second.record) {
        it->second.booleanStorage = true;
      }
    }
  };

  if (allowComputedOutputs && !state.useWritableResults) {
    for (const auto& [alloc, reg] : state.cregs) {
      if (!reg.record || reg.booleanStorage) {
        continue;
      }
      const bool hasComputedStore =
          llvm::any_of(alloc->getUsers(), [](Operation* user) {
            auto store = dyn_cast<cbit::StoreOp>(user);
            return store && !store.getValue().getDefiningOp<MeasureOp>();
          });
      if (hasComputedStore ||
          cbit::mayObserveInitialZero(cast<cbit::AllocOp>(alloc))) {
        useBooleanStorage(alloc->getResult(0));
      }
    }
  }

  const auto preserveStore = [&](Value reg) {
    if (!allowComputedOutputs) {
      return false;
    }
    if (!state.useWritableResults) {
      useBooleanStorage(reg);
    }
    return true;
  };

  // Destination register and index of each fused measurement.
  DenseMap<Operation*, std::pair<Value, Value>> destinations;
  DenseMap<Block*, DenseSet<Operation*>> fusionCandidates;
  funcOp.walk([&](cbit::StoreOp storeOp) {
    auto allocOp = storeOp.getReg().getDefiningOp<cbit::AllocOp>();
    if (!allocOp && allowComputedOutputs) {
      // Adaptive conversion checks forwarded registers after lowering SCF.
      return;
    }
    if (!allocOp) {
      storeOp.emitError(
          "QIR conversion requires direct CBit register allocations");
      hasInvalidMemory = true;
      return;
    }
    const auto& reg = state.lookupRegister(allocOp);
    if (!reg.record || reg.booleanStorage) {
      return;
    }
    auto measureOp = storeOp.getValue().getDefiningOp<MeasureOp>();
    if (!measureOp) {
      if (state.useWritableResults) {
        return;
      }
      storeOp.emitError(
          "QIR conversion does not support non-measurement stores to "
          "returned CBit registers");
      hasInvalidMemory = true;
      return;
    }
    // Writable registers can overwrite a separately returned measurement.
    if (state.useWritableResults && state.measuredResults.contains(measureOp)) {
      return;
    }
    bool canFuse = measureOp->getBlock() == storeOp->getBlock();
    if (canFuse && measureOp->getNextNode() != storeOp.getOperation()) {
      const auto [candidates, newBlock] =
          fusionCandidates.try_emplace(storeOp->getBlock());
      if (newBlock) {
        candidates->second = findStoreFusionCandidates(storeOp->getBlock());
      }
      canFuse = candidates->second.contains(storeOp.getOperation());
    }
    if (canFuse && !dominance.dominates(storeOp.getIndex(), measureOp)) {
      canFuse = succeeded(moveValueDefinitions(rewriter, storeOp.getIndex(),
                                               measureOp, dominance));
    }
    if (!canFuse) {
      if (preserveStore(storeOp.getReg())) {
        return;
      }
      storeOp.emitError("QIR output cannot fuse this measurement/store pair: "
                        "require the same block, an index available or safely "
                        "computable before measurement, and no intervening "
                        "classical memory effects");
      hasInvalidMemory = true;
      return;
    }
    const auto destination =
        std::pair<Value, Value>{storeOp.getReg(), storeOp.getIndex()};
    const auto [it, inserted] =
        destinations.try_emplace(measureOp.getOperation(), destination);
    if (!inserted && it->second != destination) {
      if (preserveStore(storeOp.getReg())) {
        return;
      }
      storeOp.emitError("a measurement result cannot be stored in multiple "
                        "classical register locations during QIR conversion");
      hasInvalidMemory = true;
    }
    consumedStores.push_back(storeOp);
  });
  if (hasInvalidMemory) {
    return failure();
  }
  DenseSet<Value> sharedRegisters;
  for (auto* measurement : llvm::make_first_range(state.measuredResults)) {
    if (auto it = destinations.find(measurement); it != destinations.end()) {
      sharedRegisters.insert(it->second.first);
    }
  }
  if (!sharedRegisters.empty()) {
    DenseMap<std::pair<Value, int64_t>, Operation*> storedMeasurements;
    DenseSet<Value> dynamicStores;
    for (auto store : consumedStores) {
      auto reg = store.getReg();
      if (!sharedRegisters.contains(reg)) {
        continue;
      }
      if (const auto index = getConstantIntValue(store.getIndex())) {
        auto* value = store.getValue().getDefiningOp();
        const auto [it, inserted] =
            storedMeasurements.try_emplace({reg, *index}, value);
        if (!inserted && it->second != value) {
          it->second = nullptr;
        }
      } else {
        dynamicStores.insert(reg);
      }
    }
    for (auto* measurement : llvm::make_first_range(state.measuredResults)) {
      auto it = destinations.find(measurement);
      if (it == destinations.end()) {
        continue;
      }
      const auto& destination = it->second;
      const auto index = getConstantIntValue(destination.second);
      if (!index || dynamicStores.contains(destination.first) ||
          storedMeasurements.lookup({destination.first, *index}) !=
              measurement) {
        if (preserveStore(destination.first)) {
          continue;
        }
        measurement->emitError(
            "returned scalar measurement cannot share overwritten register "
            "storage; require distinct constant store indices");
        hasInvalidMemory = true;
      }
    }
    if (hasInvalidMemory) {
      return failure();
    }
  }

  llvm::erase_if(consumedStores, [&](cbit::StoreOp store) {
    return state.lookupRegister(store.getReg().getDefiningOp()).booleanStorage;
  });

  OpBuilder builder(returnOp);
  auto zero = arith::ConstantIntOp::create(builder, returnOp.getLoc(), 0, 64);
  scalarOutputs.insert(scalarOutputs.begin(), zero);
  returnOp.getOperandsMutable().assign(scalarOutputs);
  for (auto copy : snapshots) {
    auto* view = copy.getCopy().getDefiningOp();
    rewriter.eraseOp(copy);
    rewriter.eraseOp(view);
  }
  funcOp.setFunctionType(FunctionType::get(funcOp.getContext(),
                                           funcOp.getFunctionType().getInputs(),
                                           returnOp.getOperandTypes()));
  for (auto storeOp : consumedStores) {
    auto measureOp = storeOp.getValue().getDefiningOp<MeasureOp>();
    auto allocOp = storeOp.getReg().getDefiningOp<cbit::AllocOp>();
    if (allocOp->getBlock() == measureOp->getBlock() &&
        measureOp->isBeforeInBlock(allocOp)) {
      rewriter.moveOpBefore(allocOp, measureOp);
    }
    storeOp->setAttr(QIR_FUSED_STORE_ATTR, rewriter.getUnitAttr());
  }
  if (state.useWritableResults) {
    for (const auto& [operation, reg] : state.cregs) {
      auto alloc = cast<cbit::AllocOp>(operation);
      if (reg.record &&
          alloc.getInitialization() == cbit::Initialization::Zero) {
        initializeWritableRegister(alloc, builder);
      }
    }
  }
  return success();
}

} // namespace mlir
