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
#include "llvm/ADT/MapVector.h"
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
    auto* operation = std::get<Operation*>(output);
    if (const auto it = state.cregIndices.find(operation);
        it != state.cregIndices.end()) {
      const auto& reg = state.cregs[it->second];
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
  // One walk serves the native-name checks of every opaque function.
  DenseMap<StringAttr, SmallVector<func::CallOp>> calls;
  if (target) {
    moduleOp.walk([&](func::CallOp call) {
      calls[call.getCalleeAttr().getAttr()].push_back(call);
    });
  }
  DenseSet<Operation*> named;
  DenseMap<StringAttr, StringAttr> renames;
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
    for (auto call : calls.lookup(function.getSymNameAttr())) {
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
      call->setAttr(qir::QIR_NATIVE_NAME_ATTR,
                    StringAttr::get(ctx, (Twine("__quantum__qis__") +
                                          capability->name() + "__body")
                                             .str()));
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
    renames[function.getSymNameAttr()] = symbolAttr;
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
  // Rename all uses in one walk instead of one module walk per function.
  AttrTypeReplacer replacer;
  replacer.addReplacement(
      [&](FlatSymbolRefAttr reference) -> std::optional<Attribute> {
        if (auto renamed = renames.lookup(reference.getAttr())) {
          return FlatSymbolRefAttr::get(renamed);
        }
        return std::nullopt;
      });
  replacer.recursivelyReplaceElementsIn(moduleOp, /*replaceAttrs=*/true,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/false);
  return success();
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

using RegisterForwarding = DenseMap<Value, SmallVector<Value>>;

static RegisterForwarding collectRegisterForwarding(func::FuncOp function) {
  RegisterForwarding forwarding;
  const auto connect = [&](Value source, Value dest) {
    if (isa<cbit::RegisterType>(source.getType())) {
      forwarding[source].push_back(dest);
    }
  };
  function.walk([&](Operation* op) {
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      connect(select.getTrueValue(), select.getResult());
      connect(select.getFalseValue(), select.getResult());
    } else if (auto branch = dyn_cast<BranchOpInterface>(op)) {
      for (auto [i, successor] : llvm::enumerate(op->getSuccessors())) {
        auto operands = branch.getSuccessorOperands(i);
        for (auto [source, dest] :
             llvm::zip_equal(operands.getForwardedOperands(),
                             successor->getArguments().drop_front(
                                 operands.getProducedOperandCount()))) {
          connect(source, dest);
        }
      }
    } else if (auto branch = dyn_cast<RegionBranchOpInterface>(op)) {
      RegionBranchSuccessorMapping mapping;
      branch.getSuccessorOperandInputMapping(mapping);
      for (const auto& [operand, inputs] : mapping) {
        for (auto input : inputs) {
          connect(operand->get(), input);
        }
      }
    }
  });
  return forwarding;
}

// Follow each physical representation to the accesses that can receive it.
static LogicalResult
classifyRegisterAccesses(func::FuncOp function,
                         const RegisterForwarding& forwarding,
                         LoweringState& state) {
  constexpr unsigned booleanStorage = 1U;
  constexpr unsigned resultStorage = 2U;
  DenseMap<Value, unsigned> representations;
  SmallVector<Value> worklist;
  for (const auto& [alloc, index] : state.cregIndices) {
    auto reg = alloc->getResult(0);
    representations[reg] =
        state.cregs[index].booleanStorage ? booleanStorage : resultStorage;
    worklist.push_back(reg);
  }
  while (!worklist.empty()) {
    auto source = worklist.pop_back_val();
    auto edges = forwarding.find(source);
    if (edges == forwarding.end()) {
      continue;
    }
    const auto incoming = representations.lookup(source);
    for (auto dest : edges->second) {
      auto& storage = representations[dest];
      if ((storage | incoming) != storage) {
        storage |= incoming;
        worklist.push_back(dest);
      }
    }
  }
  bool invalid = false;
  const auto classify = [&](Operation* access, Value reg) {
    const auto storage = representations.lookup(reg);
    if (storage == (resultStorage | booleanStorage)) {
      access->emitOpError("adaptive QIR conversion cannot merge returned and "
                          "local CBit registers");
      invalid = true;
    } else if (storage == resultStorage) {
      if (isa<cbit::StoreOp>(access) && !state.useWritableResults) {
        access->emitOpError(
            "adaptive QIR conversion does not support non-measurement writes "
            "to returned CBit registers");
        invalid = true;
      } else {
        state.resultBackedAccesses.insert(access);
      }
    }
  };
  function.walk([&](cbit::LoadOp load) { classify(load, load.getReg()); });
  function.walk([&](cbit::StoreOp store) {
    if (!store->hasAttr(QIR_FUSED_STORE_ATTR)) {
      classify(store, store.getReg());
    }
  });
  return failure(invalid);
}

// A separately returned measurement must survive later writes to its slot.
static bool preservesScalarOutputs(ArrayRef<cbit::StoreOp> stores,
                                   const LoweringState& state) {
  if (state.measuredResults.empty() ||
      llvm::none_of(stores, [&](cbit::StoreOp store) {
        return state.measuredResults.contains(store.getValue().getDefiningOp());
      })) {
    return true;
  }
  DenseSet<Value> dynamicallyWritten;
  DenseMap<std::pair<Value, int64_t>, Value> contents;
  for (auto store : stores) {
    if (auto index = getConstantIntValue(store.getIndex())) {
      auto [it, inserted] =
          contents.try_emplace({store.getReg(), *index}, store.getValue());
      if (!inserted && it->second != store.getValue()) {
        it->second = {};
      }
    } else {
      dynamicallyWritten.insert(store.getReg());
    }
  }
  return llvm::all_of(stores, [&](cbit::StoreOp store) {
    if (!state.measuredResults.contains(store.getValue().getDefiningOp())) {
      return true;
    }
    auto index = getConstantIntValue(store.getIndex());
    return index && !dynamicallyWritten.contains(store.getReg()) &&
           contents.lookup({store.getReg(), *index}) == store.getValue();
  });
}

static LogicalResult planRegisterStorage(func::FuncOp function,
                                         LoweringState& state, bool adaptive,
                                         IRRewriter& rewriter) {
  if (adaptive && state.cregs.empty()) {
    return success();
  }
  RegisterForwarding forwarding;
  if (adaptive && llvm::any_of(state.cregIndices, [](const auto& item) {
        return llvm::any_of(item.first->getUsers(), [](Operation* user) {
          return !isa<cbit::LoadOp, cbit::StoreOp, func::ReturnOp>(user);
        });
      })) {
    forwarding = collectRegisterForwarding(function);
  }
  llvm::EquivalenceClasses<Value> aliases;
  for (const auto& [source, destinations] : forwarding) {
    for (auto dest : destinations) {
      aliases.unionSets(source, dest);
    }
  }
  const auto groupOf = [&](Value reg) {
    return aliases.contains(reg) ? aliases.getLeaderValue(reg) : reg;
  };

  const bool needsBooleanFallback = adaptive && !state.useWritableResults;
  DenseSet<Value> booleanGroups;
  if (needsBooleanFallback) {
    for (const auto& [alloc, index] : state.cregIndices) {
      if (state.cregs[index].record &&
          cbit::mayObserveInitialZero(cast<cbit::AllocOp>(alloc))) {
        booleanGroups.insert(groupOf(alloc->getResult(0)));
      }
    }
  }

  llvm::MapVector<Value, SmallVector<cbit::StoreOp>> groups;
  auto walked = function.walk([&](cbit::StoreOp store) {
    auto alloc = store.getReg().getDefiningOp<cbit::AllocOp>();
    if (!alloc && !adaptive) {
      store.emitError(
          "QIR conversion requires direct CBit register allocations");
      return WalkResult::interrupt();
    }
    if (alloc && state.cregs[state.cregIndices.at(alloc)].record) {
      groups[groupOf(store.getReg())].push_back(store);
    }
    return WalkResult::advance();
  });
  if (walked.wasInterrupted()) {
    return failure();
  }

  DominanceInfo dominance(function);
  DenseMap<Block*, DenseSet<Operation*>> candidates;
  const auto fusionFailure = [&](cbit::StoreOp store,
                                 MeasureOp measure) -> StringRef {
    if (!measure) {
      return "QIR conversion does not support non-measurement stores to "
             "returned CBit registers";
    }
    if (measure->getBlock() == store->getBlock()) {
      bool unobstructed = measure->getNextNode() == store.getOperation();
      if (!unobstructed) {
        auto [it, inserted] = candidates.try_emplace(store->getBlock());
        if (inserted) {
          it->second = findStoreFusionCandidates(store->getBlock());
        }
        unobstructed = it->second.contains(store);
      }
      if (unobstructed &&
          (dominance.dominates(store.getIndex(), measure) ||
           succeeded(moveValueDefinitions(rewriter, store.getIndex(), measure,
                                          dominance)))) {
        return {};
      }
    }
    return "QIR output cannot fuse this measurement/store pair: require the "
           "same block, an index available or safely computable before "
           "measurement, and no intervening classical memory effects";
  };
  DenseSet<Value> claimedMeasurements;
  for (const auto& [group, stores] : groups) {
    if (booleanGroups.contains(group)) {
      continue;
    }
    if (!state.useWritableResults && !preservesScalarOutputs(stores, state)) {
      if (needsBooleanFallback) {
        booleanGroups.insert(group);
        continue;
      }
      return stores.front()->emitError(
          "returned scalar measurement cannot share overwritten register "
          "storage; require distinct constant store indices");
    }

    // Commit a group's fusions together. A Boolean group claims no measurement.
    DenseMap<Value, std::pair<Value, Value>> destinations;
    SmallVector<cbit::StoreOp> fused;
    for (auto store : stores) {
      auto measure = store.getValue().getDefiningOp<MeasureOp>();
      if (state.useWritableResults &&
          (!measure || state.measuredResults.contains(measure))) {
        continue;
      }
      auto reason = fusionFailure(store, measure);
      if (reason.empty()) {
        const std::pair<Value, Value> slot{store.getReg(), store.getIndex()};
        if (!claimedMeasurements.contains(measure) &&
            destinations.try_emplace(measure, slot).first->second == slot) {
          fused.push_back(store);
          continue;
        }
        reason = "a measurement result cannot be stored in multiple classical "
                 "register locations during QIR conversion";
      }
      if (!adaptive) {
        return store.emitError(reason);
      }
      if (needsBooleanFallback) {
        booleanGroups.insert(group);
        break;
      }
    }
    if (booleanGroups.contains(group)) {
      continue;
    }
    for (auto store : fused) {
      auto measure = store.getValue().getDefiningOp<MeasureOp>();
      auto* alloc = store.getReg().getDefiningOp();
      if (alloc->getBlock() == measure->getBlock() &&
          measure->isBeforeInBlock(alloc)) {
        rewriter.moveOpBefore(alloc, measure);
      }
      store->setAttr(QIR_FUSED_STORE_ATTR, rewriter.getUnitAttr());
      claimedMeasurements.insert(measure);
    }
  }
  if (!adaptive) {
    return success();
  }
  for (const auto& [alloc, index] : state.cregIndices) {
    auto& reg = state.cregs[index];
    reg.booleanStorage =
        !reg.record || booleanGroups.contains(groupOf(alloc->getResult(0)));
    if (!reg.booleanStorage && state.useWritableResults) {
      initializeWritableRegister(cast<cbit::AllocOp>(alloc), rewriter);
    }
  }
  return classifyRegisterAccesses(function, forwarding, state);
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
    operation->removeAttr(qir::QIR_NATIVE_NAME_ATTR);
    if (isa<cbit::AllocOp, MeasureOp>(operation) &&
        operation->getParentOfType<func::FuncOp>() != funcOp) {
      operation->emitError("QIR conversion requires measurements and CBit "
                           "allocations in the entry function");
      hasInvalidMemory = true;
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
  IRRewriter rewriter(moduleOp->getContext());

  funcOp.walk([&](memref::AllocOp allocOp) {
    const auto type = allocOp.getType();
    if (isa<QubitType>(type.getElementType()) && type.getRank() != 1) {
      allocOp.emitError(
          "QIR conversion only supports one-dimensional qc.qubit registers");
      hasInvalidMemory = true;
    }
  });

  funcOp.walk([&](cbit::AllocOp allocOp) {
    state.cregIndices[allocOp.getOperation()] = state.cregs.size();
    auto& reg = state.cregs.emplace_back();
    reg.record = false;
    if (const auto name = allocOp->getAttrOfType<StringAttr>(
            mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())) {
      reg.label = name.str();
    }
    const auto size = allocOp.getResult().getType().getWidth();
    reg.size = size;
  });

  if (hasInvalidMemory) {
    return failure();
  }
  size_t registerCount = 0;
  SmallVector<Value> scalarOutputs;
  for (auto operand : returnOp.getOperands()) {
    auto* definition = operand.getDefiningOp();
    if (isa_and_nonnull<MeasureOp>(definition)) {
      state.measuredResults.try_emplace(
          definition, qir::OutputRecord{
                          .label = "__unnamed__" +
                                   std::to_string(state.returnedOutputs.size()),
                          .value = Value{},
                      });
      state.returnedOutputs.push_back(definition);
    } else if (const auto it = state.cregIndices.find(definition);
               it != state.cregIndices.end()) {
      auto& reg = state.cregs[it->second];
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

  if (failed(
          planRegisterStorage(funcOp, state, allowComputedOutputs, rewriter))) {
    return failure();
  }

  OpBuilder builder(returnOp);
  auto zero = arith::ConstantIntOp::create(builder, returnOp.getLoc(), 0, 64);
  scalarOutputs.insert(scalarOutputs.begin(), zero);
  returnOp.getOperandsMutable().assign(scalarOutputs);
  funcOp.setFunctionType(FunctionType::get(funcOp.getContext(),
                                           funcOp.getFunctionType().getInputs(),
                                           returnOp.getOperandTypes()));
  return success();
}

} // namespace mlir
