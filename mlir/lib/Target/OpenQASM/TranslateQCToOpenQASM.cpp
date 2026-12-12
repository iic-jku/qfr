/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/OpenQASM/TranslateQCToOpenQASM.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/Transforms/LegalizePayloadControlFlow.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/DelayUnit.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/MeasurementStores.h"
#include "mqt/Dialect/QC/Translation/QubitReferences.h"
#include "mqt/Support/IntegerExpressions.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSemantics.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"
#include "mqt/Target/OpenQASM/Frontend.h"
#include "mqt/Target/OpenQASM/GateCatalog.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/IntegerRangeAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/MemRefMemorySlot.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/ComposeSubView.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/IndentedOstream.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mlir::qc {

#define GEN_PASS_DEF_PREPAREOPENQASMEXPORT
#include "mqt/Target/OpenQASM/Passes.h.inc"

namespace {

enum class ResourceKind : uint8_t {
  Qubit,
  Bit,
  Array,
};

struct Resource {
  ResourceKind kind;
  std::string name;
  int64_t width = 1;
  bool scalar = false;
  bool output = false;
  cbit::Initialization initialization = cbit::Initialization::Undefined;
};

struct ProgramOutput {
  Value value;
  std::string name;
  std::string kind;
};

struct ArrayAssignment {
  Value target;
  SmallVector<memref::CopyOp> copies;
};

struct GateCall {
  std::string globalPhase;
  std::string modifiers;
  std::string symbol;
  SmallVector<std::string> parameters;
  SmallVector<std::string> qubits;
};

} // namespace

[[nodiscard]] static bool hasVersion2IdentifierSpelling(StringRef name) {
  return !name.empty() && llvm::isLower(name.front()) &&
         llvm::all_of(name.drop_front(),
                      [](char c) { return llvm::isAlnum(c) || c == '_'; });
}

[[nodiscard]] static bool isValidDeclarationName(const StringRef value) {
  return openqasm::frontend::isValidIdentifier(value) &&
         !value.starts_with("_mqt_") &&
         openqasm::frontend::lookupGate(value) == nullptr;
}

[[nodiscard]] static std::optional<int64_t> getConstantInteger(Value value) {
  return getConstantIntValue(value);
}

[[nodiscard]] static LogicalResult fail(Operation* operation,
                                        const Twine& message) {
  operation->emitError() << "OpenQASM emission error: " << message
                         << " (operation " << operation->getName() << ")";
  return failure();
}

namespace {

struct ExportFunctions {
  // Callees precede callers, as required for emitting gate definitions.
  llvm::SetVector<func::FuncOp> definitions;
  bool needsInlining = false;
  bool hasArrayParameters = false;

  [[nodiscard]] func::FuncOp retainedFunction(CallGraphNode* node) const {
    if (node->isExternal()) {
      return {};
    }
    auto callee =
        dyn_cast<func::FuncOp>(node->getCallableRegion()->getParentOp());
    return definitions.contains(callee) ? callee : nullptr;
  }
};

class OpenQASMEmitter {
public:
  explicit OpenQASMEmitter(ModuleOp moduleOp, bool version2 = false)
      : version2_(version2), moduleOp(moduleOp) {}

  [[nodiscard]] static bool hasGateSignature(func::FuncOp function) {
    if (function.getNumResults() != 0) {
      return false;
    }
    bool sawQubit = false;
    for (Type type : function.getArgumentTypes()) {
      if (!sawQubit && type.isF64()) {
        continue;
      }
      if (!isa<QubitType>(type)) {
        return false;
      }
      sawQubit = true;
    }
    return sawQubit;
  }

  [[nodiscard]] static bool hasGateBody(func::FuncOp function) {
    for (auto argument : function.getArguments()) {
      if (argument.getType().isF64() &&
          llvm::any_of(argument.getUsers(), [](Operation* user) {
            return isa<PowOp>(user) ||
                   !isa<UnitaryOpInterface, func::CallOp>(user);
          })) {
        return false;
      }
    }
    return !function
                .walk([](Operation* operation) {
                  return canEmitGateOperation(*operation)
                             ? WalkResult::advance()
                             : WalkResult::interrupt();
                })
                .wasInterrupted();
  }

  [[nodiscard]] static std::string subroutineType(Type type) {
    if (type.isInteger(1)) {
      return "bool";
    }
    if (auto integer = dyn_cast<IntegerType>(type);
        integer && integer.getWidth() <= MAX_CLASSICAL_BITS) {
      return (Twine(integer.getWidth() <= 64 ? "uint[" : "bit[") +
              Twine(integer.getWidth()) + "]")
          .str();
    }
    return type.isF64() ? "float[64]" : "";
  }

  [[nodiscard]] static bool hasSubroutineSignature(func::FuncOp function) {
    return function.getNumResults() <= 1 &&
           llvm::all_of(function.getArgumentTypes(),
                        [](Type type) {
                          if (auto array = dyn_cast<MemRefType>(type)) {
                            return array.getRank() >= 1 &&
                                   array.getRank() <= 7 &&
                                   (array.hasStaticShape() ||
                                    std::cmp_equal(array.getNumDynamicDims(),
                                                   array.getRank())) &&
                                   !array.getMemorySpace() &&
                                   !scalarKind(array.getElementType()).empty();
                          }
                          return !subroutineType(type).empty();
                        }) &&
           llvm::all_of(function.getResultTypes(), [](Type type) {
             return !subroutineType(type).empty();
           });
  }

  [[nodiscard]] bool hasClassicalBody(func::FuncOp helper) {
    if (helper
            .walk([](Operation* operation) {
              return operation->getName().getDialectNamespace() == "qc" ||
                             isa<memref::AllocOp>(operation)
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted()) {
      return false;
    }
    llvm::SaveAndRestore functionGuard(function, helper);
    llvm::SaveAndRestore assignmentsGuard(
        arrayAssignments_, DenseMap<Operation*, ArrayAssignment>{});
    llvm::SaveAndRestore elidedGuard(elidedArrayOps_, DenseSet<Operation*>{});
    collectArrayAssignments();
    return !helper
                .walk([&](memref::AllocaOp allocation) {
                  return elidedArrayOps_.contains(allocation)
                             ? WalkResult::advance()
                             : WalkResult::interrupt();
                })
                .wasInterrupted();
  }

  [[nodiscard]] FailureOr<ExportFunctions>
  findExportFunctions(const CallGraph& callGraph, func::FuncOp entry) {
    ExportFunctions result;
    DenseSet<CallGraphNode*> gates;
    DenseSet<CallGraphNode*> subroutines;
    for (auto component =
             llvm::scc_iterator<CallGraphNode*,
                                llvm::GraphTraits<const CallGraphNode*>>::
                 begin(callGraph.lookupNode(&entry.getBody()));
         !component.isAtEnd(); ++component) {
      auto* node = component->front();
      if (node->isExternal()) {
        continue;
      }
      auto* current = node->getCallableRegion()->getParentOp();
      if (component.hasCycle()) {
        return fail(current, "recursive function calls are not supported");
      }
      if (current == entry) {
        continue;
      }
      auto gate = dyn_cast<func::FuncOp>(current);
      if (!gate) {
        return fail(current, "gate calls must target func.func definitions");
      }
      const auto allCalleesIn =
          [&](const DenseSet<CallGraphNode*>& candidates) {
            return llvm::all_of(*node, [&](const CallGraphNode::Edge& edge) {
              return candidates.contains(edge.getTarget());
            });
          };
      if (!version2_ && !gate.isExternal() && gate.getBody().hasOneBlock() &&
          hasGateSignature(gate) && hasGateBody(gate) && allCalleesIn(gates)) {
        gates.insert(node);
        result.definitions.insert(gate);
      } else if (!version2_ && !gate.isExternal() &&
                 gate.getBody().hasOneBlock() && hasSubroutineSignature(gate) &&
                 hasClassicalBody(gate) && allCalleesIn(subroutines)) {
        for (Value argument : gate.getArguments()) {
          if (isa<MemRefType>(argument.getType())) {
            result.hasArrayParameters = true;
            if (isReadonlyArray(argument)) {
              readonlyArguments_.insert(argument);
            }
          }
        }
        subroutines.insert(node);
        result.definitions.insert(gate);
      } else {
        result.needsInlining = true;
      }
    }
    if (result.hasArrayParameters) {
      collectArrayWrites(entry);
    }
    return result;
  }

  /// Keep an array call only when the importer can accept its borrows.
  [[nodiscard]] bool canBorrowArrays(func::CallOp call, func::FuncOp callee) {
    SmallVector<std::pair<Value, bool>> arrays;
    for (auto [argument, parameter] :
         llvm::zip_equal(call.getOperands(), callee.getArguments())) {
      if (!isa<MemRefType>(argument.getType())) {
        continue;
      }
      while (auto castOp = argument.getDefiningOp<memref::CastOp>()) {
        argument = castOp.getSource();
      }
      if (!isInitialized(arrayStorage(argument), call)) {
        return false;
      }
      const bool readonly = readonlyArguments_.contains(parameter);
      for (auto [other, otherReadonly] : arrays) {
        if ((!readonly || !otherReadonly) && !disjointArrays(argument, other)) {
          return false;
        }
      }
      arrays.emplace_back(argument, readonly);
    }
    return true;
  }

  [[nodiscard]] LogicalResult emit(llvm::raw_ostream& sourceStream) {
    assert(succeeded(verify(moduleOp)) && "OpenQASM export requires valid IR");
    if (failed(preflight())) {
      return failure();
    }
    if (failed(collectProgramShape())) {
      return failure();
    }
    measurementStores = findMeasurementStores(function, version2_);
    if (version2_ && failed(prepareVersion2())) {
      return failure();
    }
    for (auto helper : helperFunctions_) {
      llvm::SaveAndRestore globalsGuard(hasNonOutputGlobals_);
      if (failed(subroutineNames_.contains(helper)
                     ? emitSubroutineDefinition(helper)
                     : emitGateDefinition(helper))) {
        return failure();
      }
    }

    std::string body;
    llvm::raw_string_ostream bodyStream(body);
    raw_indented_ostream bodyOutput(bodyStream);
    output = &bodyOutput;

    if (failed(emitDeclarations()) ||
        failed(emitBlock(function.getBody().front()))) {
      return failure();
    }
    bodyOutput.flush();
    if (acceptedVersions_) {
      const auto selected = acceptedVersions_->select(
          version2_
              ? ArrayRef{llvm::VersionTuple(2, 0)}
              : ArrayRef{llvm::VersionTuple(3, 0), llvm::VersionTuple(3, 1)},
          llvm::VersionTuple(version2_ ? 2 : 3, requiredMinorVersion));
      if (!selected) {
        return fail(function, "no known OpenQASM version satisfies the program "
                              "and target payload");
      }
      requiredMinorVersion = selected->getMinor().value_or(0);
    }

    sourceStream << (version2_ ? "OPENQASM 2.0" : "OPENQASM 3");
    if (requiredMinorVersion != 0) {
      sourceStream << '.' << requiredMinorVersion;
    }
    sourceStream << ";\n";
    sourceStream << (version2_ ? "include \"qelib1.inc\";\n"
                               : "include \"stdgates.inc\";\n");
    sourceStream << '\n';
    if (version2_) {
      emitOpaqueDeclarations(sourceStream);
    }
    emitFixedHelpers(sourceStream);
    for (const auto& definition : gateDefinitions_) {
      sourceStream << definition << "\n";
    }
    if (!version2_) {
      for (const auto& result : outputs) {
        if (hasNonOutputGlobals_) {
          sourceStream << "output ";
        }
        sourceStream << result.kind << ' ' << result.name << ";\n";
      }
    }
    sourceStream << body;
    return success();
  }

private:
  [[nodiscard]] LogicalResult checkBranch(Operation* operation) {
    if (controlSupport_) {
      if (auto branch = dyn_cast<scf::IfOp>(operation);
          branch && !controlSupport_->coversBranch(
                        operation, branch.getCondition(), controlDepth_ + 1)) {
        return fail(operation,
                    "branch exceeds payload condition or body limits");
      }
    }
    if (controlSupport_ &&
        !controlSupport_->coversDepth(
            mqt::PayloadControlFeature::ForwardBranching, controlDepth_ + 1)) {
      return fail(operation, "control flow is not supported by the payload");
    }
    return success();
  }

  [[nodiscard]] LogicalResult
  checkLoop(Operation* operation, mqt::PayloadControlFeature feature,
            const std::optional<llvm::APInt>& count) {
    if (controlSupport_ &&
        !controlSupport_->coversIteration(feature, controlDepth_ + 1, count)) {
      return fail(operation, "loop is not supported by the payload");
    }
    return success();
  }

  [[nodiscard]] LogicalResult checkSwitch(Operation* operation,
                                          uint64_t cases) {
    if (controlSupport_ &&
        !controlSupport_->coversMultiwayBranching(controlDepth_ + 1, cases)) {
      return fail(operation,
                  "control flow is not supported by the payload (switch)");
    }
    return success();
  }

  std::optional<mqt::PayloadControlSupport> controlSupport_;
  uint64_t controlDepth_ = 0;
  bool version2_ = false;
  /// Drop the entry-point global phase and omit native alias corrections there.
  bool dropGlobalPhases_ = false;

  bool hasNonOutputGlobals_ = false;
  std::string deviceRegister_;
  uint64_t deviceWidth_ = 0;
  DenseMap<Operation*, cbit::StoreOp> measurementStores;
  ModuleOp moduleOp;
  func::FuncOp function;
  raw_indented_ostream* output = nullptr;
  DenseMap<Value, Resource> resources;
  DenseSet<Value> qubitReferenceStorage_;
  SmallVector<Value> resourceOrder;
  DenseMap<Value, std::string> valueNames;
  DenseSet<Value> returnedRegisters;
  SmallVector<ProgramOutput> outputs;
  llvm::SetVector<func::FuncOp> helperFunctions_;
  DenseMap<Operation*, std::string> gateNames_;
  DenseMap<Operation*, std::string> subroutineNames_;
  SymbolTableCollection symbolTables_;
  llvm::StringSet<> usedNames;
  llvm::StringSet<> externalGateNames_;
  llvm::StringMap<std::pair<size_t, size_t>> opaqueSignatures_;
  llvm::StringSet<> declaredRegisterNames;
  llvm::StringSet<> fixedHelpers;
  std::string uHelperName_;
  SmallVector<std::string> gateDefinitions_;
  std::optional<DataFlowSolver> ranges;
  std::optional<CompilerTarget> nativeTarget_;
  DenseMap<Value, Attribute> constantValues_;
  Operation* expressionConsumer = nullptr;
  size_t nextQubit = 0;
  size_t nextBit = 0;
  size_t nextScalar = 0;
  size_t nextLoop = 0;
  size_t nextHelper = 0;
  size_t expressionNesting = 0;
  size_t expressionWork = 0;
  size_t numClassicalBits = 0;
  bool supportsDispatch = true;
  std::optional<mqt::PayloadVersionRange> acceptedVersions_;
  unsigned requiredMinorVersion = 0;
  int64_t numArrayElements_ = 0;
  DenseMap<Operation*, ArrayAssignment> arrayAssignments_;
  DenseSet<Operation*> elidedArrayOps_;
  DenseSet<Value> readonlyArguments_;
  DenseMap<Value, DenseElementsAttr> arrayInitializers_;

  static Value arrayStorage(Value value) {
    while (auto view = value.getDefiningOp<ViewLikeOpInterface>()) {
      value = view.getViewSource();
    }
    return value;
  }

  // Only unconditional writes in the entry block can establish that the
  // whole allocation is initialized. Record the first such point once, even
  // when many calls borrow the same storage.
  DenseMap<Value, Operation*> initializedAt_;

  void collectArrayWrites(func::FuncOp entry) {
    DenseMap<Value, DenseSet<SmallVector<int64_t>>> written;
    for (Operation& op : entry.getBody().front()) {
      if (auto init = dyn_cast<bufferization::MaterializeInDestinationOp>(op)) {
        initializedAt_.try_emplace(init.getDest(), &op);
      } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
        initializedAt_.try_emplace(copy.getTarget(), &op);
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        auto array = store.getMemRef();
        ShapedType type = store.getMemRefType();
        if (!type.hasStaticShape() || initializedAt_.contains(array)) {
          continue;
        }
        if (auto indices =
                getConstantIntValues(getAsOpFoldResult(store.getIndices()))) {
          auto& elements = written[array];
          elements.insert(std::move(*indices));
          if (const auto count = type.tryGetNumElements();
              count && std::cmp_equal(elements.size(), *count)) {
            initializedAt_.try_emplace(array, &op);
            written.erase(array);
          }
        }
      }
    }
  }

  bool isInitialized(Value storage, func::CallOp call) {
    // The caller establishes initialization for forwarded parameters.
    auto type = dyn_cast<MemRefType>(storage.getType());
    if (isa<BlockArgument>(storage) ||
        (type && llvm::is_contained(type.getShape(), 0))) {
      return true;
    }
    auto* write = initializedAt_.lookup(storage);
    if (write == nullptr) {
      return false;
    }
    auto* use = write->getBlock()->findAncestorOpInBlock(*call);
    return use != nullptr && write->isBeforeInBlock(use);
  }

  static bool disjointArrays(Value lhs, Value rhs) {
    if (arrayStorage(lhs) != arrayStorage(rhs)) {
      return true;
    }
    auto left = lhs.getDefiningOp<memref::SubViewOp>();
    auto right = rhs.getDefiningOp<memref::SubViewOp>();
    if (!left || !right || left.getSource() != right.getSource()) {
      return false;
    }
    // Import and export must agree for reversed and interleaved slices.
    const auto slice = [](memref::SubViewOp view, size_t dim) {
      return openqasm::frontend::detail::StaticArraySlice{
          .offset = view.getStaticOffsets()[dim],
          .size = view.getStaticSizes()[dim],
          .stride = view.getStaticStrides()[dim],
      };
    };
    for (size_t dim = 0; dim < left.getStaticSizes().size(); ++dim) {
      if (!left.getSourceType().isDynamicDim(dim) &&
          areDisjoint(slice(left, dim), slice(right, dim))) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool isReadonlyArray(Value argument) {
    SmallVector<Value> worklist{argument};
    DenseSet<Value> visited;
    while (!worklist.empty()) {
      auto value = worklist.pop_back_val();
      if (!visited.insert(value).second) {
        continue;
      }
      for (OpOperand& use : value.getUses()) {
        auto* user = use.getOwner();
        if (isa<memref::LoadOp, memref::DimOp, memref::RankOp>(user)) {
          continue;
        }
        if (auto copy = dyn_cast<memref::CopyOp>(user);
            copy && use.getOperandNumber() == 0) {
          continue;
        }
        if (isa<memref::SubViewOp, memref::ReinterpretCastOp, memref::CastOp>(
                user)) {
          worklist.push_back(user->getResult(0));
          continue;
        }
        if (auto call = dyn_cast<func::CallOp>(user)) {
          auto callee = resolveCallee(call);
          if (callee && readonlyArguments_.contains(
                            callee.getArgument(use.getOperandNumber()))) {
            continue;
          }
        }
        return false;
      }
    }
    return true;
  }

  static constexpr size_t MAX_EXPRESSION_NESTING = 256;
  static constexpr size_t MAX_EXPRESSION_WORK = 4096;
  static constexpr size_t MAX_CLASSICAL_BITS = 1U << 20U;

  [[nodiscard]] LogicalResult prepareVersion2() {
    if (function.getNumArguments() != 0 ||
        llvm::any_of(outputs, [](const ProgramOutput& result) {
          return !isa<cbit::RegisterType>(result.value.getType());
        })) {
      return fail(function,
                  "OpenQASM 2 requires bound inputs and register outputs");
    }
    size_t outputIndex = 0;
    for (auto value : resourceOrder) {
      auto& resource = resources.at(value);
      if (resource.kind == ResourceKind::Array ||
          (resource.kind == ResourceKind::Bit && !resource.output)) {
        return fail(
            function,
            "OpenQASM 2 requires all classical storage to be output registers");
      }
      if (resource.kind == ResourceKind::Bit &&
          outputs[outputIndex++].value != value) {
        return fail(function,
                    "OpenQASM 2 outputs must follow register allocation order");
      }
      if (!hasVersion2IdentifierSpelling(resource.name)) {
        return fail(
            function,
            "OpenQASM 2 register names must start with a lowercase letter and "
            "contain only ASCII letters, digits, or underscores");
      }
      if (resource.kind == ResourceKind::Qubit && resource.scalar) {
        valueNames[value] = resource.name + "[0]";
      }
    }
    const auto invalidDeviceIndex = function.walk([&](StaticOp qubit) {
      if (qubit.getIndex() == std::numeric_limits<int64_t>::max()) {
        std::ignore = fail(
            qubit,
            "device qubit index exceeds the OpenQASM register width limit");
        return WalkResult::interrupt();
      }
      deviceWidth_ = std::max(deviceWidth_, qubit.getIndex() + 1);
      return WalkResult::advance();
    });
    if (invalidDeviceIndex.wasInterrupted()) {
      return failure();
    }
    if (deviceWidth_ != 0) {
      deviceRegister_ = qubitRegisterName("q");
    }
    return success();
  }

  [[nodiscard]] bool isValidIdentifier(StringRef name) const {
    return (!version2_ || hasVersion2IdentifierSpelling(name)) &&
           openqasm::frontend::isValidIdentifier(name);
  }

  [[nodiscard]] bool
  isIncludedGate(const openqasm::frontend::GateCatalogEntry& gate) const {
    using openqasm::frontend::GateAvailability;
    return gate.availability == GateAvailability::Language ||
           gate.availability == GateAvailability::StandardLibraryAndQELib1 ||
           gate.availability == (version2_ ? GateAvailability::QELib1
                                           : GateAvailability::StandardLibrary);
  }

  // These spellings have phase conventions that differ from QC.
  [[nodiscard]] static bool hasSpecialUPhase(StringRef name) {
    return name == "U" || name == "u2" || name == "u3";
  }

  [[nodiscard]] bool hasCompatibleNativeMeaning(
      const CompilerTarget::OperationCapability& operation) const {
    const auto* declared = openqasm::frontend::lookupGate(operation.name());
    if (declared == nullptr || !isIncludedGate(*declared)) {
      return true;
    }
    const auto* canonical =
        openqasm::frontend::lookupGate(operation.canonicalName());
    return canonical != nullptr && declared->gate == canonical->gate &&
           declared->controlCount == canonical->controlCount &&
           declared->inverse == canonical->inverse;
  }

  [[nodiscard]] LogicalResult recordOpaqueGate(StringRef name,
                                               size_t parameters, size_t qubits,
                                               Operation* operation) {
    if (!isValidIdentifier(name)) {
      return fail(
          operation,
          "OpenQASM 2 gate names must start with a lowercase letter and "
          "contain only ASCII letters, digits, or underscores");
    }
    if (const auto* gate = openqasm::frontend::lookupGate(name);
        gate != nullptr && isIncludedGate(*gate)) {
      if (parameters != gate->parameterCount || qubits != gate->qubitCount()) {
        return fail(operation,
                    "external gate conflicts with its OpenQASM signature");
      }
      return success();
    }
    const auto signature = std::pair{parameters, qubits};
    const auto [entry, inserted] =
        opaqueSignatures_.try_emplace(name, signature);
    if (!inserted && entry->second != signature) {
      return fail(operation, "OpenQASM 2 gate names must have one signature");
    }
    return success();
  }

  static void emitGateOperands(llvm::raw_ostream& stream,
                               ArrayRef<std::string> parameters,
                               ArrayRef<std::string> qubits) {
    if (!parameters.empty()) {
      stream << '(';
      llvm::interleaveComma(parameters, stream);
      stream << ')';
    }
    if (!qubits.empty()) {
      stream << ' ';
      llvm::interleaveComma(qubits, stream);
    }
  }

  void emitOpaqueDeclarations(llvm::raw_ostream& stream) {
    SmallVector<StringRef> names;
    for (const auto& entry : opaqueSignatures_) {
      names.push_back(entry.getKey());
    }
    llvm::sort(names);
    for (auto name : names) {
      const auto [parameterCount, qubitCount] = opaqueSignatures_.at(name);
      SmallVector<std::string> parameters;
      SmallVector<std::string> qubits;
      for (size_t index = 0; index < parameterCount; ++index) {
        parameters.push_back((Twine("p") + Twine(index)).str());
      }
      for (size_t index = 0; index < qubitCount; ++index) {
        qubits.push_back((Twine("q") + Twine(index)).str());
      }
      stream << "opaque " << name;
      emitGateOperands(stream, parameters, qubits);
      stream << ";\n";
    }
  }

  /// OpenQASM assignments already snapshot their RHS, including concatenations.
  /// Recover adjacent copy sequences without changing the IR's non-overlap
  /// contract. Keep temporary storage when a sequence cannot be proven
  /// complete.
  void collectArrayAssignments() {
    auto allocations = function.getBody().front().getOps<memref::AllocaOp>();
    if (allocations.empty()) {
      return;
    }
    const auto slice = [](Value value) {
      if (auto view = value.getDefiningOp<memref::SubViewOp>()) {
        return HyperrectangularSlice(view);
      }
      Builder builder(value.getContext());
      auto type = cast<MemRefType>(value.getType());
      SmallVector<OpFoldResult> offsets(type.getRank(),
                                        builder.getIndexAttr(0));
      if (auto allocation = value.getDefiningOp<memref::AllocaOp>()) {
        return HyperrectangularSlice(offsets, allocation.getMixedSizes());
      }
      SmallVector<OpFoldResult> sizes;
      for (const auto extent : type.getShape()) {
        sizes.push_back(builder.getIndexAttr(extent));
      }
      return HyperrectangularSlice(offsets, sizes);
    };
    const auto root = [](Value value) {
      while (auto view = value.getDefiningOp<memref::SubViewOp>()) {
        value = view.getSource();
      }
      return value;
    };
    const auto collectCopies =
        [&](Value target,
            Operation* last) -> FailureOr<SmallVector<memref::CopyOp>> {
      SmallVector<memref::CopyOp> copies;
      auto type = cast<MemRefType>(target.getType());
      if (type.getRank() == 0) {
        return failure();
      }
      auto storage = root(target);
      auto selection = slice(target);
      auto readView = target.getDefiningOp<memref::SubViewOp>();
      // shortcut: recover packed scratch; extend if another producer needs it.
      if (readView &&
          (!readView.hasZeroOffset() || !readView.hasUnitStride())) {
        return failure();
      }
      const auto dropped = readView ? readView.getDroppedDims()
                                    : llvm::SmallBitVector(type.getRank());
      const auto dimension = dropped.find_first_unset();
      auto remaining = selection.getMixedSizes()[dimension];
      auto* context = function.getContext();
      auto delta = AffineMap::get(3, 0,
                                  getAffineDimExpr(0, context) +
                                      getAffineDimExpr(1, context) -
                                      getAffineDimExpr(2, context));
      const auto endsAt = [&](OpFoldResult offset, OpFoldResult size,
                              OpFoldResult limit) {
        using Variable = ValueBoundsConstraintSet::Variable;
        // Keep the accumulated offset opaque to avoid re-solving its prefix.
        auto difference = ValueBoundsConstraintSet::computeConstantBound(
            presburger::BoundType::EQ,
            Variable(delta,
                     {Variable(offset), Variable(size), Variable(limit)}),
            [&](Value value, std::optional<int64_t>,
                ValueBoundsConstraintSet&) {
              return value == dyn_cast<Value>(offset);
            });
        return succeeded(difference) && *difference == 0;
      };
      bool complete = false;
      for (auto* previous = last; previous != nullptr && !complete;
           previous = previous->getPrevNode()) {
        if (isMemoryEffectFree(previous)) {
          continue;
        }
        auto write = dyn_cast<memref::CopyOp>(previous);
        if (!write || root(write.getTarget()) != storage ||
            root(write.getSource()) == storage ||
            elidedArrayOps_.contains(write) ||
            arrayAssignments_.contains(write) ||
            elidedArrayOps_.contains(root(write.getSource()).getDefiningOp())) {
          break;
        }
        if (copies.empty() && write.getTarget() == target) {
          complete = true;
        } else {
          auto part = slice(write.getTarget());
          auto writeView = write.getTarget().getDefiningOp<memref::SubViewOp>();
          const auto partDropped = writeView
                                       ? writeView.getDroppedDims()
                                       : llvm::SmallBitVector(type.getRank());
          if (partDropped != dropped ||
              (writeView && !writeView.hasUnitStride()) ||
              llvm::any_of(
                  llvm::seq<size_t>(0, selection.getMixedSizes().size()),
                  [&](size_t index) {
                    return std::cmp_not_equal(index, dimension) &&
                           (!isEqualConstantIntOrValue(
                                part.getMixedSizes()[index],
                                selection.getMixedSizes()[index]) ||
                            !isConstantIntValue(part.getMixedOffsets()[index],
                                                0));
                  }) ||
              !endsAt(part.getMixedOffsets()[dimension],
                      part.getMixedSizes()[dimension], remaining)) {
            break;
          }
          remaining = part.getMixedOffsets()[dimension];
          complete = isConstantIntValue(remaining, 0);
        }
        copies.push_back(write);
      }
      if (!complete || copies.empty()) {
        return failure();
      }
      std::ranges::reverse(copies);
      return copies;
    };
    DenseSet<Value> neededSources;
    for (auto alloc : allocations) {
      if (neededSources.contains(alloc)) {
        continue;
      }
      SmallVector<Value> views{alloc};
      size_t numWrites = 0;
      SmallVector<std::pair<memref::CopyOp, SmallVector<memref::CopyOp>>> reads;
      bool supported = true;
      for (size_t index = 0; index < views.size() && supported; ++index) {
        for (auto* user : views[index].getUsers()) {
          if (auto view = dyn_cast<memref::SubViewOp>(user)) {
            views.push_back(view);
          } else if (isa<memref::DimOp>(user)) {
            continue;
          } else if (auto copy = dyn_cast<memref::CopyOp>(user)) {
            if (root(copy.getSource()) == alloc &&
                root(copy.getTarget()) == alloc) {
              supported = false;
              break;
            }
            if (copy.getSource() == views[index]) {
              reads.emplace_back(copy, SmallVector<memref::CopyOp>{});
            } else {
              ++numWrites;
            }
          } else {
            supported = false;
            break;
          }
        }
      }
      if (!supported || reads.empty()) {
        continue;
      }
      size_t plannedWrites = 0;
      for (auto& [read, copies] : reads) {
        auto inputs = collectCopies(read.getSource(), read->getPrevNode());
        if (failed(inputs)) {
          supported = false;
          break;
        }
        copies = std::move(*inputs);
        plannedWrites += copies.size();
      }
      // Reads delimit disjoint write runs; every write must belong to one.
      if (!supported || plannedWrites != numWrites) {
        continue;
      }
      elidedArrayOps_.insert(alloc);
      for (auto& [read, copies] : reads) {
        for (auto copy : copies) {
          neededSources.insert(root(copy.getSource()));
          elidedArrayOps_.insert(copy);
        }
        arrayAssignments_.try_emplace(read, ArrayAssignment{
                                                .target = read.getTarget(),
                                                .copies = std::move(copies),
                                            });
      }
    }
    // A concatenation initializer must remain one assignment on reimport.
    function.walk([&](memref::CopyOp copy) {
      if (!copy.getTarget().getDefiningOp<memref::SubViewOp>() ||
          elidedArrayOps_.contains(copy) || arrayAssignments_.contains(copy)) {
        return;
      }
      auto target = root(copy.getTarget());
      if (!target.getDefiningOp<memref::AllocaOp>()) {
        return;
      }
      auto copies = collectCopies(target, copy);
      if (failed(copies) || copies->size() < 2) {
        return;
      }
      elidedArrayOps_.insert(copies->begin(), copies->end() - 1);
      arrayAssignments_.try_emplace(
          copy,
          ArrayAssignment{.target = target, .copies = std::move(*copies)});
    });
  }

  [[nodiscard]] static FailureOr<std::string>
  failExpression(Value value, const Twine& message) {
    emitError(value.getLoc()) << "OpenQASM emission error: " << message
                              << " (value type " << value.getType() << ")";
    return failure();
  }

  [[nodiscard]] std::string uniqueName(const StringRef prefix,
                                       size_t& counter) {
    while (true) {
      auto candidate =
          (Twine(version2_ ? "mqt_" : "_mqt_") + prefix + Twine(counter++))
              .str();
      if (!declaredRegisterNames.contains(candidate) &&
          usedNames.insert(candidate).second) {
        return candidate;
      }
    }
  }

  [[nodiscard]] std::string outputName(const StringRef requested) {
    if (isValidDeclarationName(requested) &&
        usedNames.insert(requested).second) {
      return requested.str();
    }
    return uniqueName("out", nextScalar);
  }

  [[nodiscard]] std::string qubitRegisterName(const StringRef requested) {
    if (isValidDeclarationName(requested) &&
        usedNames.insert(requested).second) {
      return requested.str();
    }
    return uniqueName("q", nextQubit);
  }

  [[nodiscard]] std::string classicalRegisterName(const StringRef requested) {
    if (isValidDeclarationName(requested) &&
        usedNames.insert(requested).second) {
      return requested.str();
    }
    return uniqueName("c", nextBit);
  }

  [[nodiscard]] func::FuncOp resolveCallee(Operation* operation) {
    return dyn_cast_or_null<func::FuncOp>(
        cast<CallOpInterface>(operation).resolveCallableInTable(
            &symbolTables_));
  }

  [[nodiscard]] func::FuncOp resolveSubroutineCallee(func::CallOp call) {
    auto target = resolveCallee(call);
    return subroutineNames_.contains(target) ? target : nullptr;
  }

  [[nodiscard]] LogicalResult preflight() {
    if (moduleOp->hasAttr(mqt::TargetEnvAttr::name)) {
      const TargetEnvironmentAnalysis environment(moduleOp);
      if (!environment) {
        return fail(moduleOp, environment.error());
      }
      const auto& target = environment.environment().target();
      const auto& payload = environment.environment().payloadSpecification();
      dropGlobalPhases_ = environment.environment().dropsGlobalPhases();
      if (target.nativeOperationsKind() ==
          CompilerTarget::NativeOperations::Kind::Explicit) {
        nativeTarget_ = target;
        for (const auto& operation : target.operations()) {
          usedNames.insert(operation.name());
        }
      }
      if (payload.format().id == mqt::OPENQASM_FORMAT_ID) {
        acceptedVersions_ = payload.versionRange();
        controlSupport_ = mqt::PayloadControlSupport::forPayload(payload);
      } else {
        supportsDispatch = payload.supportsUnrestrictedMultiwayBranching();
      }
    }
    function = mqt::getEntryPoint(moduleOp);
    assert(function && "OpenQASM export requires a QC program entry point");
    // External QC gate signatures denote operations supplied by the receiver.
    for (auto declaration : moduleOp.getOps<func::FuncOp>()) {
      if (!declaration.isExternal()) {
        continue;
      }
      if (!hasGateSignature(declaration)) {
        return fail(declaration,
                    "external OpenQASM gates require a gate signature");
      }
      const auto sourceName = declaration->getAttrOfType<StringAttr>(
          mqt::MQTDialect::SourceNameAttrHelper::getNameStr());
      const auto name =
          sourceName ? sourceName.getValue() : declaration.getName();
      if (!isValidIdentifier(name)) {
        return fail(declaration,
                    "external gate name must be an OpenQASM identifier");
      }
      if (!externalGateNames_.insert(name).second) {
        return fail(declaration, "external gate names must be unique");
      }
      if (const auto* gate = openqasm::frontend::lookupGate(name);
          gate != nullptr && isIncludedGate(*gate)) {
        const auto parameterCount =
            llvm::count_if(declaration.getArgumentTypes(),
                           [](Type type) { return type.isF64(); });
        if (!std::cmp_equal(parameterCount, gate->parameterCount) ||
            declaration.getNumArguments() !=
                gate->parameterCount + gate->qubitCount()) {
          return fail(declaration,
                      "external gate conflicts with its OpenQASM signature");
        }
      }
      gateNames_.try_emplace(declaration, name.str());
      usedNames.insert(name);
    }
    auto helpers = findExportFunctions(CallGraph(moduleOp), function);
    if (failed(helpers)) {
      return failure();
    }
    helperFunctions_ = std::move(helpers->definitions);
    for (const auto [index, argument] :
         llvm::enumerate(function.getArguments())) {
      const auto name = function.getArgAttrOfType<StringAttr>(
          index, mqt::MQTDialect::InputNameAttrHelper::getNameStr());
      if (!argument.getType().isF64() || !name) {
        return fail(function, "entry-point inputs must be named f64 values");
      }
      if (!isValidDeclarationName(name.getValue()) ||
          !usedNames.insert(name.getValue()).second) {
        return fail(function, "input name is not a unique OpenQASM identifier");
      }
      valueNames.try_emplace(argument, name.str());
    }
    for (auto current : helperFunctions_) {
      const auto requested = current.getName();
      const bool isSubroutine = hasSubroutineSignature(current);
      const bool preserveName =
          isValidIdentifier(requested) &&
          openqasm::frontend::lookupGate(requested) == nullptr &&
          (!isSubroutine ||
           !openqasm::frontend::detail::getMathFunctionKind(requested)) &&
          usedNames.insert(requested).second;
      auto& names = isSubroutine ? subroutineNames_ : gateNames_;
      names.try_emplace(
          current, preserveName
                       ? requested.str()
                       : uniqueName(isSubroutine ? "def" : "gate", nextHelper));
    }
    const auto hasUnsupportedBody = [&](func::FuncOp current) {
      return current
          .walk([&](Operation* operation) {
            for (Region& region : operation->getRegions()) {
              if (!region.empty() && !region.hasOneBlock()) {
                std::ignore =
                    fail(operation, "multi-block regions are not supported");
                return WalkResult::interrupt();
              }
            }
            if (isa<func::CallOp, qc::CallOp>(operation)) {
              auto callee = resolveCallee(operation);
              if (auto call = dyn_cast<func::CallOp>(operation);
                  call && subroutineNames_.contains(callee) &&
                  !canBorrowArrays(call, callee)) {
                std::ignore = fail(
                    call, "inline this call because array initialization "
                          "or disjointness of mutable borrows is unproven");
                return WalkResult::interrupt();
              }
              if (!gateNames_.contains(callee) &&
                  !subroutineNames_.contains(callee)) {
                std::ignore =
                    fail(operation, "call does not target an exportable "
                                    "function; inline it before emission");
                return WalkResult::interrupt();
              }
            }
            return WalkResult::advance();
          })
          .wasInterrupted();
    };
    if (hasUnsupportedBody(function) ||
        llvm::any_of(helperFunctions_, hasUnsupportedBody)) {
      return failure();
    }
    for (Operation& operation : moduleOp.getBody()->getOperations()) {
      if (!isa<func::FuncOp>(operation)) {
        return fail(&operation, "only functions may appear at module scope");
      }
    }
    return success();
  }

  [[nodiscard]] StringRef registerNameHint(Location loc) const {
    const auto location = dyn_cast<NameLoc>(loc);
    if (!location) {
      return {};
    }
    const auto hint = location.getName().getValue();
    if (declaredRegisterNames.contains(hint) ||
        (version2_ && !hasVersion2IdentifierSpelling(hint))) {
      return {};
    }
    return hint;
  }

  [[nodiscard]] LogicalResult collectClassicalResource(cbit::AllocOp alloc) {
    const auto type = alloc.getResult().getType();
    const auto width = type.getWidth();
    if (width <= 0 ||
        std::cmp_greater(width, MAX_CLASSICAL_BITS - numClassicalBits)) {
      return fail(alloc, "total classical register width exceeds the "
                         "supported limit of " +
                             Twine(MAX_CLASSICAL_BITS) + " bits");
    }
    numClassicalBits += static_cast<size_t>(width);
    const bool isOutput = returnedRegisters.contains(alloc.getResult());
    const auto name = alloc->getAttrOfType<StringAttr>(
        mqt::MQTDialect::RegisterNameAttrHelper::getNameStr());
    const auto requested =
        name ? name.getValue() : registerNameHint(alloc.getLoc());
    Resource resource{
        .kind = ResourceKind::Bit,
        .name =
            isOutput ? outputName(requested) : classicalRegisterName(requested),
        .width = width,
        .output = isOutput,
        .initialization = cbit::mayObserveInitialZero(alloc)
                              ? cbit::Initialization::Zero
                              : cbit::Initialization::Undefined,
    };
    resources.try_emplace(alloc.getResult(), std::move(resource));
    return success();
  }

  [[nodiscard]] LogicalResult collectProgramShape(bool entryPoint = true) {
    // Debug names must yield to declared registers, regardless of operation
    // order.
    function.walk([&](Operation* operation) {
      if (const auto name = operation->getAttrOfType<StringAttr>(
              mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())) {
        declaredRegisterNames.insert(name.getValue());
      }
    });
    auto returnOp =
        dyn_cast<func::ReturnOp>(function.getBody().front().getTerminator());
    if (!returnOp) {
      return fail(function, "entry block must end in func.return");
    }
    if (entryPoint) {
      for (auto value : returnOp.getOperands()) {
        if (isa<cbit::RegisterType>(value.getType()) &&
            !returnedRegisters.insert(value).second) {
          return fail(returnOp, "repeated register results are not supported");
        }
      }
    }

    collectArrayAssignments();
    for (Operation& operation : function.getBody().front().getOperations()) {
      if (auto alloc = dyn_cast<qc::AllocOp>(&operation)) {
        const auto name = qubitRegisterName(registerNameHint(alloc.getLoc()));
        Resource resource{
            .kind = ResourceKind::Qubit,
            .name = name,
            .width = 1,
            .scalar = true,
        };
        resources.try_emplace(alloc.getResult(), resource);
        resourceOrder.push_back(alloc.getResult());
        valueNames.try_emplace(alloc.getResult(), name);
        continue;
      }
      if (auto alloc = dyn_cast<cbit::AllocOp>(&operation)) {
        if (failed(collectClassicalResource(alloc))) {
          return failure();
        }
        resourceOrder.push_back(alloc.getResult());
        continue;
      }
      if (auto alloc = dyn_cast<memref::AllocaOp>(&operation)) {
        if (elidedArrayOps_.contains(alloc)) {
          continue;
        }
        auto type = alloc.getType();
        if (isa<qc::QubitType>(type.getElementType())) {
          auto elements = collectQubitReferences(alloc);
          if (failed(elements)) {
            return failure();
          }
          if (elements->empty()) {
            return fail(alloc, "qubit reference storage must not be empty");
          }
          auto* begin = llvm::find(resourceOrder, elements->front());
          if (begin == resourceOrder.end() ||
              static_cast<size_t>(resourceOrder.end() - begin) <
                  elements->size() ||
              !llvm::equal(*elements,
                           ArrayRef<Value>(begin, elements->size())) ||
              llvm::any_of(*elements, [&](Value qubit) {
                return !qubit.getDefiningOp<qc::AllocOp>() ||
                       !resources.at(qubit).scalar;
              })) {
            return fail(
                alloc,
                "qubit reference storage requires consecutive program qubits");
          }
          const auto attr = alloc->getAttrOfType<StringAttr>(
              mqt::MQTDialect::RegisterNameAttrHelper::getNameStr());
          const auto name =
              qubitRegisterName(attr ? attr.getValue() : StringRef{});
          resources.try_emplace(alloc, Resource{
                                           .kind = ResourceKind::Qubit,
                                           .name = name,
                                           .width = type.getDimSize(0),
                                       });
          for (auto [index, qubit] : llvm::enumerate(*elements)) {
            valueNames[qubit] = (Twine(name) + "[" + Twine(index) + "]").str();
          }
          auto* position = resourceOrder.erase(begin, begin + elements->size());
          resourceOrder.insert(position, alloc);
          qubitReferenceStorage_.insert(alloc);
          continue;
        }
        if (!type.hasStaticShape() || type.getRank() < 1 ||
            type.getRank() > 7 || !type.getLayout().isIdentity() ||
            type.getMemorySpace() ||
            scalarKind(type.getElementType()).empty()) {
          return fail(alloc,
                      "array storage requires a static shape with one to seven "
                      "dimensions and bool, integer, or f64 elements");
        }
        int64_t elements = llvm::is_contained(type.getShape(), 0) ? 0 : 1;
        for (auto extent : type.getShape()) {
          if (extent > 100000 || (extent != 0 && elements > 100000 / extent)) {
            return fail(alloc,
                        "array storage exceeds the 100000-element limit");
          }
          elements *= extent;
        }
        numArrayElements_ += elements;
        if (numArrayElements_ > 100000) {
          return fail(alloc, "array storage exceeds the 100000-element limit");
        }
        resources.try_emplace(alloc.getResult(),
                              Resource{
                                  .kind = ResourceKind::Array,
                                  .name = uniqueName("a", nextScalar),
                              });
        resourceOrder.push_back(alloc.getResult());
        continue;
      }
      auto alloc = dyn_cast<memref::AllocOp>(&operation);
      if (!alloc) {
        continue;
      }
      const auto type = alloc.getType();
      if (!type || !type.hasStaticShape() || type.getRank() != 1 ||
          type.getDimSize(0) <= 0) {
        return fail(alloc, "only non-empty static rank-one memrefs are "
                           "supported");
      }
      if (!isa<qc::QubitType>(type.getElementType())) {
        return fail(alloc, "only qubit memrefs are supported");
      }
      StringRef requested;
      if (const auto attr = alloc->getAttrOfType<StringAttr>(
              mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())) {
        requested = attr.getValue();
      }
      Resource resource{
          .kind = ResourceKind::Qubit,
          .name = qubitRegisterName(requested),
          .width = type.getDimSize(0),
      };
      resources.try_emplace(alloc.getResult(), resource);
      resourceOrder.push_back(alloc.getResult());
    }

    DominanceInfo dominance(function);
    if (function
            .walk([&](bufferization::MaterializeInDestinationOp init)
                      -> WalkResult {
              auto constant =
                  init.getSource().getDefiningOp<arith::ConstantOp>();
              auto data = constant
                              ? dyn_cast<DenseElementsAttr>(constant.getValue())
                              : DenseElementsAttr{};
              if (!data || !resources.contains(init.getDest()) ||
                  resources.at(init.getDest()).kind != ResourceKind::Array ||
                  init->getBlock() != &function.getBody().front() ||
                  llvm::any_of(init.getDest().getUsers(), [&](Operation* user) {
                    return user != init &&
                           !dominance.properlyDominates(init, user);
                  })) {
                return fail(init,
                            "constant array initialization must precede every "
                            "use of an entry-block allocation");
              }
              arrayInitializers_.try_emplace(init.getDest(), data);
              return WalkResult::advance();
            })
            .wasInterrupted()) {
      return failure();
    }

    const auto localBits = function.walk([&](cbit::AllocOp alloc) {
      if (alloc->getBlock() != &function.getBody().front() &&
          failed(collectClassicalResource(alloc))) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (localBits.wasInterrupted()) {
      return failure();
    }

    if (!entryPoint) {
      return success();
    }
    for (const auto [index, value] : llvm::enumerate(returnOp.getOperands())) {
      if (isa<cbit::RegisterType>(value.getType())) {
        const auto found = resources.find(value);
        if (found == resources.end()) {
          return fail(
              returnOp,
              "returned CBit registers must be entry-block allocations");
        }
        outputs.push_back({
            .value = value,
            .name = found->second.name,
            .kind = (Twine("bit[") + Twine(found->second.width) + "]").str(),
        });
      } else {
        auto kind = inferScalarKind(value);
        if (kind.empty()) {
          return fail(returnOp,
                      "unsupported scalar output type for function result " +
                          Twine(index));
        }
        outputs.push_back(
            {.value = value, .name = outputName({}), .kind = std::move(kind)});
      }
    }
    return success();
  }

  [[nodiscard]] static std::string scalarKind(Type type) {
    if (type.isInteger(1)) {
      return "bool";
    }
    if (type.isInteger(64) || type.isIndex()) {
      return "int";
    }
    if (auto integer = dyn_cast<IntegerType>(type);
        integer && integer.getWidth() <= 64) {
      return (Twine("uint[") + Twine(integer.getWidth()) + "]").str();
    }
    if (type.isF64()) {
      return "float";
    }
    return {};
  }

  [[nodiscard]] static std::string inferScalarKind(Value value) {
    return value.getDefiningOp<qc::MeasureOp>() ? "bit"
                                                : scalarKind(value.getType());
  }

  [[nodiscard]] LogicalResult emitArrayInitializer(DenseElementsAttr data,
                                                   Location location) {
    auto values = data.getValues<Attribute>();
    auto current = values.begin();
    auto shape = data.getType().getShape();
    const auto emitDimension = [&](auto&& self,
                                   size_t dimension) -> LogicalResult {
      *output << '{';
      for (int64_t i = 0; i < shape[dimension]; ++i) {
        if (i != 0) {
          *output << ", ";
        }
        if (dimension + 1 < shape.size()) {
          if (failed(self(self, dimension + 1))) {
            return failure();
          }
        } else {
          auto value = emitConstant(*current++, location);
          if (failed(value)) {
            return failure();
          }
          *output << scalarKind(data.getElementType()) << '(' << *value << ')';
        }
      }
      *output << '}';
      return success();
    };
    return emitDimension(emitDimension, 0);
  }

  [[nodiscard]] LogicalResult emitDeclarations(bool entryPoint = true) {
    if (version2_) {
      for (auto value : resourceOrder) {
        const auto& resource = resources.at(value);
        *output << (resource.kind == ResourceKind::Qubit ? "qreg " : "creg ")
                << resource.name << '[' << resource.width << "];\n";
      }
      if (deviceWidth_ != 0) {
        *output << "qreg " << deviceRegister_ << '[' << deviceWidth_ << "];\n";
      }
      return success();
    }
    if (entryPoint) {
      for (auto argument : function.getArguments()) {
        *output << "input float[64] " << valueNames.at(argument) << ";\n";
      }
    }
    for (auto value : resourceOrder) {
      const auto& resource = resources.at(value);
      if (resource.kind == ResourceKind::Array) {
        hasNonOutputGlobals_ = true;
        auto type = cast<MemRefType>(value.getType());
        *output << "array[" << scalarKind(type.getElementType());
        for (auto extent : type.getShape()) {
          *output << ", " << extent;
        }
        *output << "] " << resource.name;
        if (auto init = arrayInitializers_.find(value);
            init != arrayInitializers_.end()) {
          *output << " = ";
          if (failed(emitArrayInitializer(init->second, value.getLoc()))) {
            return failure();
          }
        }
        *output << ";\n";
        continue;
      }
      if (resource.kind != ResourceKind::Qubit) {
        continue;
      }
      *output << "qubit";
      if (!resource.scalar) {
        *output << '[' << resource.width << ']';
      }
      *output << ' ' << resource.name << ";\n";
    }
    for (auto value : resourceOrder) {
      const auto& resource = resources.at(value);
      if (resource.kind != ResourceKind::Bit) {
        continue;
      }
      if (!resource.output) {
        hasNonOutputGlobals_ = true;
        *output << "bit[" << resource.width << "] " << resource.name << ";\n";
      }
      if (resource.initialization == cbit::Initialization::Zero) {
        *output << resource.name << " = \"" << std::string(resource.width, '0')
                << "\";\n";
      }
    }
    *output << '\n';
    return success();
  }

  [[nodiscard]] LogicalResult emitGateDefinition(func::FuncOp gate) {
    std::string definition;
    llvm::raw_string_ostream definitionStream(definition);
    raw_indented_ostream definitionOutput(definitionStream);
    definitionOutput << "gate " << gateNames_.at(gate);

    SmallVector<std::string> parameters;
    SmallVector<std::string> qubits;
    for (Value argument : gate.getArguments()) {
      std::string name;
      if (argument.getType().isF64()) {
        name = (Twine("p") + Twine(parameters.size())).str();
        parameters.push_back(name);
      } else {
        name = (Twine("q") + Twine(qubits.size())).str();
        qubits.push_back(name);
      }
      valueNames[argument] = std::move(name);
    }
    auto argumentGuard = llvm::scope_exit([&] {
      for (Value argument : gate.getArguments()) {
        valueNames.erase(argument);
      }
    });

    emitGateOperands(definitionOutput, parameters, qubits);
    definitionOutput << " {\n";
    definitionOutput.indent();

    llvm::SaveAndRestore outputGuard(output, &definitionOutput);
    llvm::SaveAndRestore functionGuard(function, gate);
    llvm::SaveAndRestore phaseGuard(dropGlobalPhases_, false);
    if (failed(emitBlock(gate.getBody().front()))) {
      return failure();
    }
    definitionOutput.unindent();
    definitionOutput << "}\n";
    definitionOutput.flush();

    gateDefinitions_.push_back(std::move(definition));
    return success();
  }

  [[nodiscard]] LogicalResult emitSubroutineDefinition(func::FuncOp helper) {
    std::string definition;
    llvm::raw_string_ostream definitionStream(definition);
    raw_indented_ostream definitionOutput(definitionStream);
    definitionOutput << "def " << subroutineNames_.at(helper) << '(';
    llvm::SaveAndRestore resourcesGuard(resources, DenseMap<Value, Resource>{});
    llvm::SaveAndRestore orderGuard(resourceOrder, SmallVector<Value>{});
    SmallVector<std::string> parameters;
    for (Value argument : helper.getArguments()) {
      auto name = uniqueName("arg", nextScalar);
      if (auto array = dyn_cast<MemRefType>(argument.getType())) {
        std::string type =
            readonlyArguments_.contains(argument) ? "readonly " : "mutable ";
        type += "array[" + scalarKind(array.getElementType());
        if (array.hasStaticShape()) {
          for (auto extent : array.getShape()) {
            type += ", " + std::to_string(extent);
          }
        } else {
          type += ", #dim = " + std::to_string(array.getRank());
        }
        type += "] ";
        type += name;
        parameters.push_back(std::move(type));
        resources.try_emplace(argument, Resource{
                                            .kind = ResourceKind::Array,
                                            .name = std::move(name),
                                        });
        continue;
      }
      parameters.push_back(subroutineType(argument.getType()) + " " + name);
      valueNames[argument] = std::move(name);
    }
    definitionOutput << llvm::join(parameters, ", ") << ')';
    if (helper.getNumResults() != 0) {
      definitionOutput << " -> " << subroutineType(helper.getResultTypes()[0]);
    }
    definitionOutput << " {\n";
    definitionOutput.indent();
    llvm::SaveAndRestore outputGuard(output, &definitionOutput);
    llvm::SaveAndRestore functionGuard(function, helper);
    if (failed(collectProgramShape(false))) {
      return failure();
    }
    if (failed(emitDeclarations(false)) ||
        failed(emitBlock(helper.getBody().front()))) {
      return failure();
    }
    definitionOutput.unindent();
    definitionOutput << "}\n";
    definitionOutput.flush();
    gateDefinitions_.push_back(std::move(definition));
    return success();
  }

  [[nodiscard]] LogicalResult emitBlock(Block& block) {
    for (Operation& operation : block.getOperations()) {
      if (isa<scf::YieldOp, scf::ConditionOp>(&operation)) {
        return success();
      }
      if (failed(emitOperation(operation))) {
        return failure();
      }
    }
    return success();
  }

  [[nodiscard]] static bool canEmitGateOperation(Operation& operation) {
    if (operation.getName().getDialectNamespace() ==
            cbit::CBitDialect::getDialectNamespace() ||
        isa<memref::LoadOp, memref::AllocOp, memref::AllocaOp, memref::StoreOp,
            memref::CopyOp, bufferization::MaterializeInDestinationOp,
            tensor::ExtractOp, memref::DeallocOp, qc::AllocOp, qc::DeallocOp,
            qc::StaticOp, qc::MeasureOp, qc::ResetOp, qc::DelayOp,
            qc::BarrierOp, scf::IfOp, scf::IndexSwitchOp, ub::PoisonOp,
            arith::SelectOp>(&operation)) {
      return false;
    }
    if (auto loop = dyn_cast<scf::ForOp>(&operation)) {
      if (loop.getNumResults() != 0 ||
          !getConstantInteger(loop.getLowerBound()) ||
          !getConstantInteger(loop.getUpperBound())) {
        return false;
      }
    }
    if (auto loop = dyn_cast<scf::WhileOp>(&operation)) {
      if (!loop.getInits().empty() || loop.getNumResults() != 0 ||
          !llvm::all_of(loop.getBefore().front().without_terminator(),
                        [](Operation& nested) {
                          return isInlineExpressionOperation(nested) &&
                                 isMemoryEffectFree(&nested);
                        })) {
        return false;
      }
    }
    if (auto cast = dyn_cast<arith::SIToFPOp>(&operation);
        cast && cast.getIn().getType().isInteger(1)) {
      return false;
    }
    return true;
  }

  // A single-use expression may move into its adjacent statement. Following
  // the entire chain prevents an inline read from crossing a later write, and
  // excluding loop consumers preserves bounds and conditions evaluated again.
  // Keep snapshots for statement/type-conversion handling and expansions that
  // duplicate operands.
  [[nodiscard]] static Operation* inlineConsumer(Operation& operation) {
    auto* current = &operation;
    for (size_t depth = 0; depth + 1 < MAX_EXPRESSION_NESTING; ++depth) {
      if (current->getNumResults() != 1 || !current->getResult(0).hasOneUse() ||
          isa<arith::FPToSIOp, arith::FPToUIOp, arith::SelectOp,
              arith::ShRSIOp>(current)) {
        return nullptr;
      }
      auto* user = *current->getResult(0).getUsers().begin();
      auto* next = current->getNextNode();
      while (next != nullptr && isa<arith::ConstantOp>(next)) {
        next = next->getNextNode();
      }
      if (next != user || user->getBlock() != operation.getBlock()) {
        return nullptr;
      }
      if (isa<scf::IfOp, cbit::StoreOp, qc::UnitaryOpInterface, func::CallOp>(
              user)) {
        return user;
      }
      if (!isInlineExpressionOperation(*user) || !isMemoryEffectFree(user)) {
        return nullptr;
      }
      current = user;
    }
    return nullptr;
  }

  [[nodiscard]] LogicalResult emitOperation(Operation& operation) {
    llvm::SaveAndRestore consumerGuard(expressionConsumer, &operation);
    if (auto store = dyn_cast<memref::StoreOp>(&operation);
        store && qubitReferenceStorage_.contains(store.getMemRef())) {
      return success();
    }
    if (auto storage = dyn_cast<memref::AllocaOp>(&operation);
        storage && qubitReferenceStorage_.contains(storage)) {
      return success();
    }
    if (version2_ && isa<scf::ForOp, scf::WhileOp, scf::IndexSwitchOp,
                         cbit::WriteOp, memref::StoreOp, memref::CopyOp,
                         memref::AllocaOp, tensor::ExtractOp>(&operation)) {
      return fail(&operation,
                  "operation requires lowering before OpenQASM 2 export");
    }
    const auto resultType =
        operation.getNumResults() == 1
            ? dyn_cast<IntegerType>(operation.getResult(0).getType())
            : IntegerType{};
    const bool wideBridge =
        resultType && resultType.getWidth() > 64 &&
        (isa<arith::ExtUIOp>(&operation) ||
         operation.getName().getStringRef() == "math.ctpop");
    if (!version2_ && !gateNames_.contains(function) &&
        isInlineExpressionOperation(operation) &&
        !isa<arith::ConstantOp>(&operation) && operation.getNumResults() == 1 &&
        !wideBridge && !operation.getResult(0).use_empty() &&
        inlineConsumer(operation) == nullptr) {
      return materialize(operation.getResult(0));
    }
    if (auto alloc = dyn_cast<cbit::AllocOp>(&operation);
        alloc && operation.getBlock() != &function.getBody().front()) {
      const auto& resource = resources.at(alloc.getResult());
      *output << "bit[" << resource.width << "] " << resource.name;
      if (resource.initialization == cbit::Initialization::Zero) {
        *output << " = \"" << std::string(resource.width, '0') << '\"';
      }
      *output << ";\n";
      return success();
    }
    if (isa<qc::AllocOp, memref::AllocOp, memref::AllocaOp>(&operation) &&
        operation.getBlock() != &function.getBody().front()) {
      return fail(&operation, "resource allocation inside control flow is not "
                              "supported; allocate resources before the loop");
    }
    if (auto extract = dyn_cast<tensor::ExtractOp>(&operation)) {
      return emitTableLookup(extract);
    }
    if (isa<arith::ConstantOp, bufferization::MaterializeInDestinationOp,
            cbit::LoadOp, cbit::ReadOp, cbit::AllocOp, memref::LoadOp,
            memref::AllocaOp, memref::SubViewOp, memref::CastOp,
            memref::ReinterpretCastOp, memref::AllocOp, memref::DeallocOp,
            qc::AllocOp, qc::DeallocOp, qc::StaticOp>(&operation)) {
      return success();
    }
    if (isInlineExpressionOperation(operation)) {
      return success();
    }
    if (isa<ub::PoisonOp>(&operation) &&
        llvm::any_of(operation.getResults(),
                     [](Value result) { return !result.use_empty(); })) {
      return fail(&operation, "runtime safety machinery is not supported");
    }
    if (isa<ub::PoisonOp>(&operation)) {
      return success();
    }
    if (auto store = dyn_cast<cbit::StoreOp>(&operation)) {
      return emitStore(store);
    }
    if (auto store = dyn_cast<memref::StoreOp>(&operation)) {
      auto target = emitArrayElement(store.getMemRef(), store.getIndices());
      auto value = emitExpression(store.getValue());
      if (failed(target) || failed(value)) {
        return failure();
      }
      *output << *target << " = " << scalarKind(store.getValue().getType())
              << '(' << *value << ");\n";
      return success();
    }
    if (auto copy = dyn_cast<memref::CopyOp>(&operation)) {
      if (elidedArrayOps_.contains(copy)) {
        return success();
      }
      auto type = cast<MemRefType>(copy.getSource().getType());
      if (llvm::is_contained(type.getShape(), int64_t{0})) {
        return success();
      }
      const auto planned = arrayAssignments_.find(copy);
      auto target = emitArraySelection(planned == arrayAssignments_.end()
                                           ? copy.getTarget()
                                           : planned->second.target);
      if (failed(target)) {
        return failure();
      }
      SmallVector<std::string> sources;
      auto inputs = planned == arrayAssignments_.end()
                        ? ArrayRef<memref::CopyOp>(copy)
                        : ArrayRef<memref::CopyOp>(planned->second.copies);
      for (auto input : inputs) {
        auto source = emitArraySelection(input.getSource());
        if (failed(source)) {
          return failure();
        }
        sources.push_back(std::move(*source));
      }
      *output << *target << " = " << llvm::join(sources, " ++ ") << ";\n";
      return success();
    }
    if (auto write = dyn_cast<cbit::WriteOp>(&operation)) {
      const auto resource = resources.find(write.getReg());
      if (resource == resources.end() ||
          resource->second.kind != ResourceKind::Bit) {
        return fail(write, "register write refers to unsupported storage");
      }
      auto value =
          emitExpression(write.getValue(), ExpressionContext::BitVector);
      if (succeeded(value) && resource->second.width <= 64) {
        value = (Twine("bit[") + Twine(resource->second.width) + "](uint[" +
                 Twine(resource->second.width) + "](" + *value + "))")
                    .str();
      }
      if (failed(value)) {
        return failure();
      }
      *output << resource->second.name;
      *output << " = " << *value << ";\n";
      return success();
    }
    if (auto measurement = dyn_cast<qc::MeasureOp>(&operation)) {
      return emitMeasurement(measurement);
    }
    if (auto delay = dyn_cast<qc::DelayOp>(&operation)) {
      if (version2_) {
        return fail(delay, "delay requires OpenQASM 3");
      }
      const auto ticks = dyn_cast<IntegerAttr>(delay.getDuration());
      if (failed(checkNativeNonUnitary(delay, "delay", delay.getQubit(),
                                       {std::nullopt}))) {
        return failure();
      }
      auto qubit = emitQubit(delay.getQubit());
      if (failed(qubit)) {
        return failure();
      }
      *output << "delay[";
      if (ticks) {
        *output << ticks.getValue().getZExtValue() << "dt";
      } else {
        // OpenQASM's smallest SI duration literal is a nanosecond.
        auto unit = delay.getUnit();
        auto literal = cast<FloatAttr>(delay.getDuration());
        const auto amount = std::abs(literal.getValueAsDouble());
        if (unit == mqt::DelayUnit::ps) {
          const double ns = amount / 1000;
          if (ns == 0 && amount != 0) {
            return fail(delay,
                        "delay is too small for an OpenQASM duration literal");
          }
          literal = FloatAttr::get(literal.getType(), ns);
          unit = mqt::DelayUnit::ns;
        } else if (literal.getValue().isNegZero()) {
          literal = FloatAttr::get(literal.getType(), 0.0);
        }
        auto text = emitConstant(literal, delay.getLoc());
        if (failed(text)) {
          return failure();
        }
        *output << *text << mqt::stringifyDelayUnit(unit);
      }
      *output << "] " << *qubit << ";\n";
      return success();
    }
    if (auto reset = dyn_cast<qc::ResetOp>(&operation)) {
      if (failed(checkNativeNonUnitary(reset, "reset", reset.getQubit()))) {
        return failure();
      }
      auto qubit = emitQubit(reset.getQubit());
      if (failed(qubit)) {
        return failure();
      }
      *output << "reset " << *qubit << ";\n";
      return success();
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(&operation)) {
      return emitIf(ifOp);
    }
    if (auto forOp = dyn_cast<scf::ForOp>(&operation)) {
      return emitFor(forOp);
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(&operation)) {
      return emitWhile(whileOp);
    }
    if (auto switchOp = dyn_cast<scf::IndexSwitchOp>(&operation)) {
      return emitIndexSwitch(switchOp);
    }
    if (auto returnOp = dyn_cast<func::ReturnOp>(&operation)) {
      return emitReturn(returnOp);
    }
    if (auto call = dyn_cast<func::CallOp>(&operation)) {
      if (auto callee = resolveSubroutineCallee(call)) {
        SmallVector<std::string> arguments;
        for (Value argument : call.getOperands()) {
          auto expression = isa<MemRefType>(argument.getType())
                                ? emitArraySelection(argument)
                                : emitSubroutineValue(argument);
          if (failed(expression)) {
            return failure();
          }
          arguments.push_back(std::move(*expression));
        }
        auto expression = subroutineNames_.at(callee) + '(' +
                          llvm::join(arguments, ", ") + ')';
        if (call.getNumResults() != 0 && !call.getResult(0).use_empty()) {
          return materialize(call.getResult(0), std::move(expression));
        }
        *output << expression << ";\n";
        return success();
      }
      auto emitted = emitFunctionCall(call, call.getOperands());
      if (failed(emitted)) {
        return failure();
      }
      return emitGateStatement(*emitted, call, *output);
    }
    if (auto unitary = dyn_cast<UnitaryOpInterface>(&operation)) {
      if (auto barrier = dyn_cast<BarrierOp>(&operation)) {
        llvm::StringSet<> seen;
        *output << "barrier ";
        for (auto value : barrier.getTargets()) {
          auto qubit = emitQubit(value);
          if (failed(qubit)) {
            return failure();
          }
          if (!seen.insert(*qubit).second) {
            continue;
          }
          if (seen.size() > 1) {
            *output << ", ";
          }
          *output << *qubit;
        }
        *output << ";\n";
        return success();
      }
      auto call = emitGateCall(unitary);
      if (failed(call)) {
        return failure();
      }
      return emitGateStatement(*call, &operation, *output);
    }
    return fail(&operation, "unsupported operation '" +
                                operation.getName().getStringRef() + "'");
  }

  [[nodiscard]] LogicalResult emitTableLookup(tensor::ExtractOp extract) {
    auto constant = extract.getTensor().getDefiningOp<arith::ConstantOp>();
    auto type = extract.getTensor().getType();
    auto table = constant ? dyn_cast<DenseElementsAttr>(constant.getValue())
                          : DenseElementsAttr{};
    if (!table || type.getRank() != 1 ||
        (!type.getElementType().isF64() &&
         !isa<IntegerType>(type.getElementType())) ||
        table.empty()) {
      return fail(extract, "table lookup requires a non-empty constant "
                           "rank-one integer or f64 tensor");
    }
    const auto index = getConstantInteger(extract.getIndices().front());
    if (index && (*index < 0 || *index >= type.getDimSize(0))) {
      return fail(extract, "constant table index is out of bounds");
    }
    if (failed(declareLocals(extract->getResults()))) {
      return failure();
    }
    const auto& name = valueNames.at(extract.getResult());
    if (index || table.isSplat()) {
      auto value = emitConstant(table.getValues<Attribute>()[index.value_or(0)],
                                extract.getLoc());
      if (failed(value)) {
        return failure();
      }
      *output << name << " = " << *value << ";\n";
      return success();
    }

    if (!supportsDispatch) {
      return fail(extract,
                  "indexed export requires unrestricted multiway branching");
    }
    llvm::MapVector<Attribute, SmallVector<int64_t>> cases;
    for (auto [slot, value] : llvm::enumerate(table.getValues<Attribute>())) {
      cases[value].push_back(static_cast<int64_t>(slot));
    }
    const auto* mostCommon =
        llvm::max_element(cases, [](const auto& left, const auto& right) {
          return left.second.size() < right.second.size();
        });
    auto argument = emitExpression(extract.getIndices().front());
    if (failed(argument)) {
      return failure();
    }
    requiredMinorVersion = std::max(requiredMinorVersion, 1U);
    const auto labels = static_cast<uint64_t>(table.getNumElements()) -
                        mostCommon->second.size();
    if (failed(checkSwitch(extract, labels))) {
      return failure();
    }
    *output << "switch (" << *argument << ") {\n";
    output->indent();
    for (const auto& [attribute, slots] : cases) {
      if (attribute == mostCommon->first) {
        continue;
      }
      auto value = emitConstant(attribute, extract.getLoc());
      if (failed(value)) {
        return failure();
      }
      *output << "case ";
      llvm::interleaveComma(slots, *output);
      *output << " { " << name << " = " << *value << "; }\n";
    }
    auto defaultValue = emitConstant(mostCommon->first, extract.getLoc());
    if (failed(defaultValue)) {
      return failure();
    }
    // tensor.extract requires an in-bounds index; remaining valid slots share
    // this value.
    *output << "default { " << name << " = " << *defaultValue << "; }\n";
    output->unindent();
    *output << "}\n";
    return success();
  }

  [[nodiscard]] static bool isInlineExpressionOperation(Operation& operation) {
    const auto name = operation.getName().getStringRef();
    return (isa<memref::LoadOp>(&operation) &&
            !isa<qc::QubitType>(operation.getResult(0).getType())) ||
           isa<memref::DimOp, arith::ConstantOp, arith::CmpIOp, arith::CmpFOp,
               cbit::LoadOp, cbit::ReadOp, arith::SelectOp, arith::ExtSIOp,
               arith::ExtUIOp, arith::TruncIOp, arith::ShRSIOp>(&operation) ||
           !binaryOperator(name).empty() || name == "arith.negf" ||
           name == "math.absf" || name == "arith.remf" ||
           name == "llvm.intr.fshl" || name == "llvm.intr.fshr" ||
           isScalarCast(name) || !mathFunction(name).empty();
  }

  [[nodiscard]] FailureOr<std::string> emitQubit(Value value) {
    if (const auto found = valueNames.find(value); found != valueNames.end()) {
      return found->second;
    }
    if (auto staticOp = value.getDefiningOp<qc::StaticOp>()) {
      return version2_ ? (Twine(deviceRegister_) + "[" +
                          Twine(staticOp.getIndex()) + "]")
                             .str()
                       : (Twine('$') + Twine(staticOp.getIndex())).str();
    }
    auto load = value.getDefiningOp<memref::LoadOp>();
    if (!load || load.getIndices().size() != 1) {
      return failExpression(value, "expected a logical or physical qubit "
                                   "reference");
    }
    auto index = getConstantInteger(load.getIndices().front());
    const auto resource = resources.find(load.getMemRef());
    if (resource == resources.end() ||
        resource->second.kind != ResourceKind::Qubit) {
      return failExpression(value, "qubit load refers to unsupported storage");
    }
    if (index && (*index < 0 || *index >= resource->second.width)) {
      return failExpression(value, "constant qubit index is out of bounds");
    }
    if (version2_ && !index) {
      return failExpression(value, "OpenQASM 2 requires static qubit indices");
    }
    auto emittedIndex = emitExpression(load.getIndices().front());
    if (failed(emittedIndex)) {
      return failure();
    }
    return (Twine(resource->second.name) + "[" + *emittedIndex + "]").str();
  }

  [[nodiscard]] FailureOr<std::string> emitBitReference(Value reg,
                                                        Value indexValue) {
    const auto resource = resources.find(reg);
    if (resource == resources.end() ||
        resource->second.kind != ResourceKind::Bit) {
      return failExpression(reg, "bit access refers to unsupported storage");
    }
    const auto index = getConstantInteger(indexValue);
    if (index && (*index < 0 || *index >= resource->second.width)) {
      return failExpression(indexValue, "constant bit index is out of bounds");
    }
    if (index) {
      return (Twine(resource->second.name) + "[" + Twine(*index) + "]").str();
    }
    if (version2_) {
      return failExpression(indexValue,
                            "OpenQASM 2 requires static bit indices");
    }
    auto dynamicIndex = emitExpression(indexValue);
    if (failed(dynamicIndex)) {
      return failure();
    }
    return (Twine(resource->second.name) + "[" + *dynamicIndex + "]").str();
  }

  [[nodiscard]] FailureOr<bool> canEmitSignedArithmetic(Operation* operation) {
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(operation)) {
      return false;
    }
    const auto type = operation->getResult(0).getType();
    if (!type.isIndex() && !type.isInteger(64)) {
      return false;
    }
    if (!ranges) {
      ranges.emplace();
      ranges->load<dataflow::DeadCodeAnalysis>();
      ranges->load<dataflow::SparseConstantPropagation>();
      ranges->load<dataflow::IntegerRangeAnalysis>();
      if (failed(ranges->initializeAndRun(moduleOp))) {
        return failure();
      }
    }
    SmallVector<ConstantIntRanges, 2> operands;
    for (auto operand : operation->getOperands()) {
      const auto* lattice =
          ranges->lookupState<dataflow::IntegerValueRangeLattice>(operand);
      if (lattice == nullptr || lattice->getValue().isUninitialized()) {
        return false;
      }
      operands.push_back(lattice->getValue().getValue());
    }
    for (const auto& lhs : {operands[0].smin(), operands[0].smax()}) {
      for (const auto& rhs : {operands[1].smin(), operands[1].smax()}) {
        bool overflow = false;
        if (isa<arith::AddIOp>(operation)) {
          std::ignore = lhs.sadd_ov(rhs, overflow);
        } else if (isa<arith::SubIOp>(operation)) {
          std::ignore = lhs.ssub_ov(rhs, overflow);
        } else {
          std::ignore = lhs.smul_ov(rhs, overflow);
        }
        if (overflow) {
          return false;
        }
      }
    }
    return true;
  }

  enum class ExpressionContext : uint8_t { Scalar, BitVector };

  [[nodiscard]] FailureOr<std::string> emitArrayElement(Value array,
                                                        ValueRange indices) {
    const auto resource = resources.find(array);
    if (resource == resources.end() ||
        resource->second.kind != ResourceKind::Array) {
      return failExpression(array,
                            "array access refers to unsupported storage");
    }
    auto type = cast<MemRefType>(array.getType());
    SmallVector<std::string> subscripts;
    for (auto [dimension, index] : llvm::enumerate(indices)) {
      if (auto constant = getConstantInteger(index);
          constant &&
          (*constant < 0 || (!type.isDynamicDim(dimension) &&
                             *constant >= type.getDimSize(dimension)))) {
        return failExpression(index, "constant array index is out of bounds");
      }
      auto text = emitExpression(index);
      if (failed(text)) {
        return failure();
      }
      subscripts.push_back(std::move(*text));
    }
    return resource->second.name + "[" + llvm::join(subscripts, ", ") + "]";
  }

  [[nodiscard]] FailureOr<std::string> emitArraySelection(Value array) {
    while (auto castOp = array.getDefiningOp<memref::CastOp>()) {
      array = castOp.getSource();
    }
    if (const auto resource = resources.find(array);
        resource != resources.end() &&
        resource->second.kind == ResourceKind::Array) {
      return resource->second.name;
    }
    if (auto empty = array.getDefiningOp<memref::ReinterpretCastOp>()) {
      auto type = empty.getType();
      auto sourceType = cast<MemRefType>(empty.getSource().getType());
      const auto resource = resources.find(empty.getSource());
      if (!type.hasStaticShape() || !sourceType.hasStaticShape() ||
          !llvm::is_contained(type.getShape(), int64_t{0}) ||
          resource == resources.end() ||
          resource->second.kind != ResourceKind::Array) {
        return failExpression(array, "unsupported empty array view");
      }
      SmallVector<std::string> subscripts;
      int64_t retained = 0;
      for (auto extent : sourceType.getShape()) {
        if (retained < type.getRank() && type.getDimSize(retained) <= extent &&
            (type.getDimSize(retained) == 0) == (extent == 0)) {
          const auto size = type.getDimSize(retained++);
          subscripts.push_back(
              size == extent ? ":" : "0:" + std::to_string(size - 1));
        } else if (extent != 0) {
          subscripts.emplace_back("0");
        } else {
          return failExpression(array, "cannot represent empty array view");
        }
      }
      if (retained != type.getRank()) {
        return failExpression(array, "cannot represent empty array view");
      }
      return resource->second.name + "[" + llvm::join(subscripts, ", ") + "]";
    }
    auto view = array.getDefiningOp<memref::SubViewOp>();
    if (!view) {
      return failExpression(array, "unsupported array view");
    }
    const auto resource = resources.find(view.getSource());
    if (resource == resources.end() ||
        resource->second.kind != ResourceKind::Array) {
      return failExpression(
          array,
          "array view must refer to an allocation or borrowed parameter");
    }
    const auto text = [&](OpFoldResult value) -> FailureOr<std::string> {
      if (auto constant = getConstantIntValue(value)) {
        return std::to_string(*constant);
      }
      return emitExpression(cast<Value>(value));
    };
    auto dropped = view.getDroppedDims();
    SmallVector<std::string> subscripts;
    for (const auto [dimension, offset, size, stride] :
         llvm::enumerate(view.getMixedOffsets(), view.getMixedSizes(),
                         view.getMixedStrides())) {
      auto first = text(offset);
      if (failed(first)) {
        return failure();
      }
      if (dropped.test(dimension)) {
        subscripts.push_back(std::move(*first));
        continue;
      }
      if (view.getSourceType().getDimSize(dimension) == 0 &&
          isConstantIntValue(offset, 0) && isConstantIntValue(size, 0)) {
        subscripts.emplace_back(":");
        continue;
      }
      auto count = text(size);
      auto step = text(stride);
      if (failed(count) || failed(step)) {
        return failure();
      }
      subscripts.push_back(*first + ":" + *step + ":(" + *first + " + " +
                           *step + " * (" + *count + " - 1))");
    }
    return resource->second.name + "[" + llvm::join(subscripts, ", ") + "]";
  }

  [[nodiscard]] FailureOr<std::string>
  emitExpression(Value value,
                 const ExpressionContext context = ExpressionContext::Scalar) {
    if (expressionNesting == 0) {
      expressionWork = 0;
    }
    llvm::SaveAndRestore depthGuard(expressionNesting, expressionNesting + 1);
    ++expressionWork;
    if (expressionNesting > MAX_EXPRESSION_NESTING) {
      return failExpression(value, "expression nesting exceeds the supported "
                                   "maximum of " +
                                       Twine(MAX_EXPRESSION_NESTING));
    }
    if (expressionWork > MAX_EXPRESSION_WORK) {
      return failExpression(value, "expression expansion exceeds the supported "
                                   "maximum of " +
                                       Twine(MAX_EXPRESSION_WORK) + " values");
    }
    const auto type = value.getType();
    if (const auto found = valueNames.find(value); found != valueNames.end()) {
      return found->second;
    }
    if (auto dimension = value.getDefiningOp<memref::DimOp>()) {
      auto array = emitArraySelection(dimension.getSource());
      auto index = getConstantInteger(dimension.getIndex());
      if (failed(array) || !index) {
        return failExpression(value, "array dimension must be a constant");
      }
      return "sizeof(" + *array + ", " + std::to_string(*index) + ")";
    }
    if (auto load = value.getDefiningOp<memref::LoadOp>()) {
      if (load.getOperation() != expressionConsumer &&
          inlineConsumer(*load.getOperation()) != expressionConsumer) {
        return failExpression(
            value, "array load requires a snapshot at its definition");
      }
      return emitArrayElement(load.getMemRef(), load.getIndices());
    }
    if (auto load = value.getDefiningOp<cbit::LoadOp>()) {
      if (load.getOperation() != expressionConsumer &&
          inlineConsumer(*load.getOperation()) != expressionConsumer) {
        return failExpression(value,
                              "bit load requires a snapshot at its definition");
      }
      return emitBitReference(load.getReg(), load.getIndex());
    }
    if (auto read = value.getDefiningOp<cbit::ReadOp>()) {
      if (read.getOperation() != expressionConsumer &&
          inlineConsumer(*read.getOperation()) != expressionConsumer) {
        return failExpression(
            value, "register read requires a snapshot at its definition");
      }
      const auto resource = resources.find(read.getReg());
      if (resource == resources.end() ||
          resource->second.kind != ResourceKind::Bit) {
        return failExpression(value,
                              "register read refers to unsupported storage");
      }
      return context == ExpressionContext::Scalar && type.isInteger(1)
                 ? resource->second.name + "[0]"
                 : resource->second.name;
    }
    auto* operation = value.getDefiningOp();
    if (operation == nullptr) {
      return failExpression(value, "unmapped block argument");
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
      return emitConstant(constant.getValue(), constant.getLoc(),
                          context != ExpressionContext::Scalar);
    }
    if (isa<ub::PoisonOp>(operation)) {
      return failExpression(value, "poison values are not supported");
    }
    const auto integer = [&](Value operand,
                             bool isSigned = false) -> FailureOr<std::string> {
      auto text = emitExpression(operand, ExpressionContext::BitVector);
      if (failed(text)) {
        return failure();
      }
      const auto operandType = dyn_cast<IntegerType>(operand.getType());
      if (!operandType && !operand.getType().isIndex()) {
        return text;
      }
      const auto width = operandType ? operandType.getWidth() : 64U;
      if (width > 64) {
        return isSigned
                   ? failExpression(operand,
                                    "signed integers support at most 64 bits")
                   : text;
      }
      auto loop = scf::getForInductionVarOwner(operand);
      if (width > 1 && valueNames.contains(operand) &&
          isSigned == (operand.getType().isIndex() ||
                       (loop && loop.getInductionVar() == operand))) {
        return text;
      }
      if (auto constant = operand.getDefiningOp<arith::ConstantOp>();
          constant && isSigned && width == 64) {
        return emitConstant(constant.getValue(), constant.getLoc());
      }
      return (Twine(isSigned ? "int[" : "uint[") + Twine(width) + "](" + *text +
              ")")
          .str();
    };
    if (auto cmp = dyn_cast<arith::CmpIOp>(operation)) {
      if (cmp.getPredicate() == arith::CmpIPredicate::eq) {
        auto lhs = cmp.getLhs();
        auto rhs = cmp.getRhs();
        if (rhs.getDefiningOp<cbit::ReadOp>()) {
          std::swap(lhs, rhs);
        }
        auto read = lhs.getDefiningOp<cbit::ReadOp>();
        auto constant = rhs.getDefiningOp<arith::ConstantOp>();
        if (read && constant && !valueNames.contains(lhs) &&
            inlineConsumer(*read.getOperation()) == expressionConsumer) {
          auto reg = emitExpression(lhs, ExpressionContext::BitVector);
          auto value =
              emitConstant(constant.getValue(), constant.getLoc(), true);
          if (failed(reg) || failed(value)) {
            return failure();
          }
          return "(" + *reg + " == " + *value + ")";
        }
      }
      const bool isSigned =
          mqt::unsignedPredicate(cmp.getPredicate()) != cmp.getPredicate();
      auto lhs = integer(cmp.getLhs(), isSigned);
      auto rhs = integer(cmp.getRhs(), isSigned);
      if (failed(lhs) || failed(rhs)) {
        return failure();
      }
      return (Twine("(") + *lhs + " " + integerPredicate(cmp.getPredicate()) +
              " " + *rhs + ")")
          .str();
    }
    if (auto selection = dyn_cast<arith::SelectOp>(operation)) {
      auto condition = emitExpression(selection.getCondition());
      auto lhs = integer(selection.getTrueValue());
      auto rhs = integer(selection.getFalseValue());
      if (failed(condition) || failed(lhs) || failed(rhs)) {
        return failure();
      }
      const auto integerType = dyn_cast<IntegerType>(type);
      if (!integerType || integerType.getWidth() > 64) {
        return failExpression(
            value, "selection requires an integer of at most 64 bits");
      }
      const auto width = Twine(integerType.getWidth()).str();
      const auto mask =
          "uint[" + width + "](0 - uint[" + width + "](" + *condition + "))";
      const auto selected =
          "(" + *rhs + " ^ ((" + *lhs + " ^ " + *rhs + ") & " + mask + "))";
      return type.isInteger(1) ? "bool(" + selected + ")" : selected;
    }
    if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp, arith::IndexCastOp,
            arith::IndexCastUIOp>(operation)) {
      auto input = operation->getOperand(0);
      const auto inputType = dyn_cast<IntegerType>(input.getType());
      const auto outputType = dyn_cast<IntegerType>(type);
      const auto inputWidth = inputType ? inputType.getWidth() : 64U;
      const auto width = outputType ? outputType.getWidth() : 64U;
      if (width > 64 ||
          (inputWidth > 64 &&
           (input.getDefiningOp() == nullptr ||
            input.getDefiningOp()->getName().getStringRef() != "math.ctpop"))) {
        return failExpression(value, "integer casts support at most 64 bits");
      }
      auto operand =
          integer(input, isa<arith::ExtSIOp, arith::IndexCastOp>(operation));
      if (failed(operand)) {
        return failure();
      }
      if (width == 1) {
        return "bool(" + *operand + " % 2)";
      }
      if (width == inputWidth) {
        return operand;
      }
      return (Twine(type.isIndex() ? "int[" : "uint[") + Twine(width) + "](" +
              *operand + ")")
          .str();
    }
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivUIOp,
            arith::DivSIOp, arith::RemUIOp, arith::RemSIOp, arith::AndIOp,
            arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
            arith::ShRSIOp>(operation) &&
        (isa<IntegerType>(type) || type.isIndex())) {
      const auto width =
          type.isIndex() ? 64U : cast<IntegerType>(type).getWidth();
      if (width > 64 &&
          !isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(operation)) {
        return failExpression(value,
                              "integer arithmetic supports at most 64 bits");
      }
      const auto bounded = canEmitSignedArithmetic(operation);
      if (failed(bounded)) {
        return failure();
      }
      const bool boundedArithmetic = *bounded;
      const bool isSigned =
          boundedArithmetic ||
          isa<arith::DivSIOp, arith::RemSIOp, arith::ShRSIOp>(operation);
      auto lhs = integer(operation->getOperand(0), isSigned);
      auto rhs = integer(operation->getOperand(1),
                         isSigned && !isa<arith::ShRSIOp>(operation));
      if (failed(lhs) || failed(rhs)) {
        return failure();
      }
      if (width < 64 && !boundedArithmetic &&
          isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(operation)) {
        // Unsigned machine arithmetic preserves every narrower modular result.
        *lhs = "uint[64](" + *lhs + ")";
        *rhs = "uint[64](" + *rhs + ")";
      }
      if (isa<arith::ShRSIOp>(operation)) {
        // OpenQASM only has a zero-filling shift. Bias the sign bit around it.
        auto source = integer(operation->getOperand(0));
        if (failed(source)) {
          return failExpression(value,
                                "signed right shifts support at most 64 bits");
        }
        const auto sign = (Twine("uint[") + Twine(width) + "](" +
                           Twine(uint64_t{1} << (width - 1)) + ")")
                              .str();
        return (Twine("uint[") + Twine(width) + "](uint[64](((" + *source +
                " ^ " + sign + ") >> " + *rhs + ")) - uint[64](" + sign +
                " >> " + *rhs + "))")
            .str();
      }
      const auto name = operation->getName().getStringRef();
      const auto op = isa<arith::AndIOp>(operation)   ? StringRef("&")
                      : isa<arith::OrIOp>(operation)  ? StringRef("|")
                      : isa<arith::XOrIOp>(operation) ? StringRef("^")
                                                      : binaryOperator(name);
      const auto expression =
          (Twine("(") + *lhs + " " + op + " " + *rhs + ")").str();
      if (width == 1) {
        return (Twine("(uint[1](") + expression + ") != 0)").str();
      }
      return width >= 64 || boundedArithmetic
                 ? expression
                 : (Twine("uint[") + Twine(width) + "](" + expression + ")")
                       .str();
    }
    if (auto cmp = dyn_cast<arith::CmpFOp>(operation)) {
      auto predicate = floatPredicate(cmp.getPredicate());
      if (predicate.empty()) {
        return failExpression(value, "unsupported floating-point comparison");
      }
      return emitBinary(cmp.getLhs(), predicate, cmp.getRhs());
    }
    const auto name = operation->getName().getStringRef();
    if (name == "llvm.intr.fshl" || name == "llvm.intr.fshr") {
      if (operation->getNumOperands() != 3 ||
          operation->getOperand(0) != operation->getOperand(1)) {
        return failExpression(
            value, "only rotations with identical data operands are supported");
      }
      auto operand = emitExpression(operation->getOperand(0),
                                    ExpressionContext::BitVector);
      const auto width = cast<IntegerType>(type).getWidth();
      auto count = operation->getOperand(2);
      if (auto extension = count.getDefiningOp<arith::ExtUIOp>()) {
        count = extension.getIn();
      }
      FailureOr<std::string> distance = failure();
      if (auto constant = count.getDefiningOp<arith::ConstantOp>()) {
        const auto bits = cast<IntegerAttr>(constant.getValue()).getValue();
        distance = std::to_string(bits.urem(width));
      } else if (cast<IntegerType>(count.getType()).getWidth() <= 64) {
        distance = integer(count);
        if (succeeded(distance)) {
          // OpenQASM rotations take signed counts; reduce before interpreting.
          *distance = (Twine("int[64](uint[64](") + *distance +
                       ") % uint[64](" + Twine(width) + "))")
                          .str();
        }
      }
      if (failed(operand) || failed(distance)) {
        return failExpression(value, "rotation counts support at most 64 bits");
      }
      if (width <= 64) {
        *operand = (Twine("bit[") + Twine(width) + "](uint[" + Twine(width) +
                    "](" + *operand + "))")
                       .str();
      }
      auto rotation = (Twine(name == "llvm.intr.fshl" ? "rotl(" : "rotr(") +
                       *operand + ", " + *distance + ")")
                          .str();
      return width > 64
                 ? rotation
                 : (Twine("uint[") + Twine(width) + "](" + rotation + ")")
                       .str();
    }
    if (name == "arith.remf") {
      auto lhs = emitExpression(operation->getOperand(0));
      if (failed(lhs)) {
        return failure();
      }
      auto rhs = emitExpression(operation->getOperand(1));
      if (failed(rhs)) {
        return failure();
      }
      return (Twine("mod(") + *lhs + ", " + *rhs + ")").str();
    }
    if (const auto binary = binaryOperator(name); !binary.empty()) {
      if (operation->getNumOperands() != 2) {
        return failExpression(value, "malformed binary expression");
      }
      return emitBinary(operation->getOperand(0), binary,
                        operation->getOperand(1));
    }
    if (name == "arith.negf") {
      auto operand = emitExpression(operation->getOperand(0));
      if (failed(operand)) {
        return failure();
      }
      return (Twine("(-") + *operand + ")").str();
    }
    if (name == "math.absf") {
      auto operand = emitExpression(operation->getOperand(0));
      if (failed(operand)) {
        return failure();
      }
      auto compared = emitExpression(operation->getOperand(0));
      if (failed(compared)) {
        return failure();
      }
      // OpenQASM has no abs function; avoid squaring finite extremes.
      return (Twine("(0.0 + ") + *operand + " * (1.0 - 2.0 * float(" +
              *compared + " < 0.0)))")
          .str();
    }
    if (isScalarCast(name)) {
      auto input = operation->getOperand(0);
      auto operand = isa<IntegerType>(input.getType())
                         ? integer(input, name != "arith.uitofp")
                         : emitExpression(input);
      if (failed(operand)) {
        return failure();
      }
      if (gateNames_.contains(function) && name == "arith.sitofp") {
        return (Twine("(1.0 * ") + *operand + ")").str();
      }
      auto type = castTarget(name, value.getType());
      if (type.empty()) {
        return failExpression(value, "unsupported scalar conversion");
      }
      const auto expression = (Twine(type) + "(" + *operand + ")").str();
      return value.getType().isInteger(1) ? "bool(" + expression + ")"
                                          : expression;
    }
    if (name == "math.ctpop") {
      auto operand = integer(operation->getOperand(0));
      if (failed(operand)) {
        return failure();
      }
      const auto width = cast<IntegerType>(type).getWidth();
      if (width > 64) {
        return (Twine("popcount(") + *operand + ")").str();
      }
      return (Twine("uint[") + Twine(width) + "](popcount(bit[" + Twine(width) +
              "](" + *operand + ")))")
          .str();
    }
    if (const auto functionName = mathFunction(name); !functionName.empty()) {
      SmallVector<std::string> arguments;
      for (auto operand : operation->getOperands()) {
        auto argument = emitExpression(operand);
        if (failed(argument)) {
          return failure();
        }
        arguments.push_back(std::move(*argument));
      }
      return (Twine(functionName) + "(" + llvm::join(arguments, ", ") + ")")
          .str();
    }
    return failExpression(value,
                          "unsupported expression operation '" + name + "'");
  }

  [[nodiscard]] static FailureOr<std::string>
  emitConstant(Attribute attribute, Location location,
               const bool bitVectorContext = false) {
    if (auto integer = dyn_cast<IntegerAttr>(attribute)) {
      if (integer.getType().isInteger(1) && !bitVectorContext) {
        return integer.getValue().isZero() ? std::string("false")
                                           : std::string("true");
      }
      llvm::SmallString<32> text;
      const bool hexadecimal =
          bitVectorContext && integer.getValue().getActiveBits() > 64;
      integer.getValue().toString(text, hexadecimal ? 16 : 10,
                                  !bitVectorContext, hexadecimal);
      return text.str().str();
    }
    if (auto floating = dyn_cast<FloatAttr>(attribute)) {
      const auto& value = floating.getValue();
      if (!value.isFinite()) {
        emitError(location)
            << "OpenQASM emission error: non-finite floating-point "
               "constants are not supported";
        return failure();
      }
      llvm::SmallString<32> text;
      value.toString(text);
      const StringRef textRef(text);
      if (!textRef.contains('.') && !textRef.contains('e') &&
          !textRef.contains('E')) {
        text.append(".0");
      }
      return text.str().str();
    }
    emitError(location)
        << "OpenQASM emission error: unsupported constant attribute";
    return failure();
  }

  [[nodiscard]] FailureOr<std::string>
  emitBinary(Value lhsValue, const StringRef operation, Value rhsValue) {
    auto lhs = emitExpression(lhsValue);
    if (failed(lhs)) {
      return failure();
    }
    auto rhs = emitExpression(rhsValue);
    if (failed(rhs)) {
      return failure();
    }
    return (Twine("(") + *lhs + " " + operation + " " + *rhs + ")").str();
  }

  [[nodiscard]] static StringRef binaryOperator(const StringRef name) {
    return llvm::StringSwitch<StringRef>(name)
        .Cases({"arith.addi", "arith.addf"}, "+")
        .Cases({"arith.subi", "arith.subf"}, "-")
        .Cases({"arith.muli", "arith.mulf"}, "*")
        .Cases({"arith.divsi", "arith.divui", "arith.divf"}, "/")
        .Cases({"arith.remsi", "arith.remui"}, "%")
        .Case("arith.andi", "&&")
        .Case("arith.ori", "||")
        .Case("arith.xori", "!=")
        .Case("arith.shli", "<<")
        .Case("arith.shrui", ">>")
        .Default({});
  }

  [[nodiscard]] static StringRef
  integerPredicate(const arith::CmpIPredicate predicate) {
    switch (predicate) {
    case arith::CmpIPredicate::eq:
      return "==";
    case arith::CmpIPredicate::ne:
      return "!=";
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::ult:
      return "<";
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ule:
      return "<=";
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::ugt:
      return ">";
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::uge:
      return ">=";
    }
    return {};
  }

  [[nodiscard]] static StringRef
  floatPredicate(const arith::CmpFPredicate predicate) {
    switch (predicate) {
    case arith::CmpFPredicate::OEQ:
      return "==";
    case arith::CmpFPredicate::UNE:
      return "!=";
    case arith::CmpFPredicate::OLT:
      return "<";
    case arith::CmpFPredicate::OLE:
      return "<=";
    case arith::CmpFPredicate::OGT:
      return ">";
    case arith::CmpFPredicate::OGE:
      return ">=";
    default:
      return {};
    }
  }

  [[nodiscard]] static bool isScalarCast(const StringRef name) {
    return llvm::StringSwitch<bool>(name)
        .Cases({"arith.index_cast", "arith.index_castui"}, true)
        .Cases({"arith.sitofp", "arith.uitofp"}, true)
        .Cases({"arith.fptosi", "arith.fptoui"}, true)
        .Default(false);
  }

  [[nodiscard]] static std::string castTarget(const StringRef name,
                                              const Type resultType) {
    if (resultType.isF64()) {
      return "float";
    }
    if (resultType.isIndex()) {
      return "int";
    }
    if (auto type = dyn_cast<IntegerType>(resultType);
        type && type.getWidth() <= 64) {
      return (Twine(name == "arith.fptoui" ? "uint[" : "int[") +
              Twine(type.getWidth()) + "]")
          .str();
    }
    return {};
  }

  [[nodiscard]] static StringRef mathFunction(const StringRef name) {
    return llvm::StringSwitch<StringRef>(name)
        .Case("math.acos", "arccos")
        .Case("math.asin", "arcsin")
        .Case("math.atan", "arctan")
        .Case("math.ceil", "ceiling")
        .Case("math.cos", "cos")
        .Case("math.exp", "exp")
        .Case("math.floor", "floor")
        .Case("math.log", "log")
        .Case("math.powf", "pow")
        .Case("math.ctpop", "popcount")
        .Case("math.sin", "sin")
        .Case("math.sqrt", "sqrt")
        .Case("math.tan", "tan")
        .Default({});
  }

  [[nodiscard]] LogicalResult emitStore(cbit::StoreOp store) {
    auto target = emitBitReference(store.getReg(), store.getIndex());
    if (failed(target)) {
      return failure();
    }
    if (auto measurement = store.getValue().getDefiningOp<qc::MeasureOp>();
        measurement && measurementStores.lookup(measurement) == store) {
      return success();
    }
    if (version2_) {
      return fail(store, "OpenQASM 2 only supports measurement stores");
    }
    auto value = emitExpression(store.getValue());
    if (failed(value)) {
      return failure();
    }
    *output << *target << " = " << *value << ";\n";
    return success();
  }

  [[nodiscard]] LogicalResult emitMeasurement(qc::MeasureOp measurement) {
    if (failed(checkNativeNonUnitary(measurement, "measure",
                                     measurement.getQubit()))) {
      return failure();
    }
    auto qubit = emitQubit(measurement.getQubit());
    if (failed(qubit)) {
      return failure();
    }
    if (const auto destination = measurementStores.find(measurement);
        destination != measurementStores.end()) {
      auto store = destination->second;
      auto target = emitBitReference(store.getReg(), store.getIndex());
      if (failed(target)) {
        return failure();
      }
      valueNames.try_emplace(measurement.getResult(), *target);
      if (version2_) {
        *output << "measure " << *qubit << " -> " << *target << ";\n";
      } else {
        *output << *target << " = measure " << *qubit << ";\n";
      }
      return success();
    }
    if (version2_) {
      return fail(measurement,
                  "OpenQASM 2 measurements require a register destination");
    }
    if (measurement.getResult().use_empty()) {
      *output << "measure " << *qubit << ";\n";
      return success();
    }
    if (!valueNames.contains(measurement.getResult())) {
      const auto name = uniqueName("b", nextBit);
      valueNames.try_emplace(measurement.getResult(), name);
      hasNonOutputGlobals_ |= controlDepth_ == 0;
      *output << "bit " << name << ";\n";
    }
    *output << valueNames.at(measurement.getResult()) << " = measure " << *qubit
            << ";\n";
    return success();
  }

  [[nodiscard]] FailureOr<std::string> localType(Value value) {
    auto kind = value.getType().isInteger(64) ? "uint[64]"
                : value.getType().isIndex()   ? "int[64]"
                                              : inferScalarKind(value);
    if (kind == "bit") {
      kind = "bool";
    }
    if (kind.empty()) {
      auto* operation = value.getDefiningOp();
      if (auto argument = dyn_cast<BlockArgument>(value)) {
        operation = argument.getOwner()->getParentOp();
      }
      std::string type;
      llvm::raw_string_ostream stream(type);
      stream << value.getType();
      static_cast<void>(
          fail(operation, "unsupported carried scalar type " + type +
                              "; OpenQASM locals support bool, integers of "
                              "width 1-64, index, and f64"));
      return failure();
    }
    return kind;
  }

  [[nodiscard]] LogicalResult declareLocals(ValueRange values) {
    for (auto value : values) {
      auto type = localType(value);
      if (failed(type)) {
        return failure();
      }
      auto name = uniqueName("v", nextScalar);
      valueNames[value] = name;
      hasNonOutputGlobals_ |= controlDepth_ == 0;
      *output << *type << ' ' << name << ";\n";
    }
    return success();
  }

  [[nodiscard]] LogicalResult
  materialize(Value value,
              std::optional<std::string> expression = std::nullopt) {
    if (auto select = value.getDefiningOp<arith::SelectOp>();
        select && value.getType().isF64()) {
      auto condition = emitExpression(select.getCondition());
      auto lhs = emitExpression(select.getTrueValue());
      auto rhs = emitExpression(select.getFalseValue());
      if (failed(condition) || failed(lhs) || failed(rhs) ||
          failed(declareLocals(ValueRange{value}))) {
        return failure();
      }
      const auto& name = valueNames.at(value);
      if (failed(checkBranch(select))) {
        return failure();
      }
      *output << "if (" << *condition << ") { " << name << " = " << *lhs
              << "; } else { " << name << " = " << *rhs << "; }\n";
      return success();
    }
    const auto integer = dyn_cast<IntegerType>(value.getType());
    const bool wide = integer && integer.getWidth() > 64;
    if (wide) {
      if (integer.getWidth() > MAX_CLASSICAL_BITS - numClassicalBits) {
        return fail(value.getDefiningOp(),
                    "classical snapshots exceed the supported bit limit");
      }
      numClassicalBits += integer.getWidth();
    }
    auto type =
        wide ? FailureOr<std::string>(
                   (Twine("bit[") + Twine(integer.getWidth()) + "]").str())
             : localType(value);
    if (failed(type)) {
      return failure();
    }
    if (!expression) {
      auto emitted = emitExpression(value, wide ? ExpressionContext::BitVector
                                                : ExpressionContext::Scalar);
      if (failed(emitted)) {
        return failure();
      }
      expression = std::move(*emitted);
    }
    if (value.getDefiningOp<cbit::ReadOp>() && integer.getWidth() > 1 &&
        !wide) {
      *expression = *type + "(" + *expression + ")";
    }
    auto name = uniqueName("v", nextScalar);
    hasNonOutputGlobals_ |= controlDepth_ == 0;
    *output << *type << ' ' << name << " = " << *expression << ";\n";
    valueNames[value] = std::move(name);
    return success();
  }

  [[nodiscard]] LogicalResult assignEdge(ValueRange destinations,
                                         ValueRange values,
                                         Operation* terminator) {
    llvm::SaveAndRestore guard(expressionConsumer, terminator);
    SmallVector<std::string> temporaries;
    for (auto value : values) {
      auto type = localType(value);
      auto expression = emitExpression(value);
      if (failed(type) || failed(expression)) {
        return failure();
      }
      auto name = uniqueName("tmp", nextScalar);
      hasNonOutputGlobals_ |= controlDepth_ == 0;
      *output << *type << ' ' << name << " = " << *expression << ";\n";
      temporaries.push_back(std::move(name));
    }
    for (auto [destination, temporary] :
         llvm::zip_equal(destinations, temporaries)) {
      *output << valueNames.at(destination) << " = " << temporary << ";\n";
    }
    return success();
  }

  [[nodiscard]] LogicalResult emitResultBlock(Block& block,
                                              ValueRange results) {
    if (failed(emitBlock(block))) {
      return failure();
    }
    return assignEdge(results, block.getTerminator()->getOperands(),
                      block.getTerminator());
  }

  [[nodiscard]] FailureOr<bool>
  emitVersion2RegisterMeasurement(ArrayRef<Operation*> operations,
                                  StringRef condition) {
    auto first = cast<qc::MeasureOp>(operations.front());
    auto reg = measurementStores.at(first).getReg();
    const auto& destination = resources.at(reg);
    if (std::cmp_not_equal(operations.size(), destination.width)) {
      return false;
    }
    auto load = first.getQubit().getDefiningOp<memref::LoadOp>();
    auto device = first.getQubit().getDefiningOp<qc::StaticOp>();
    if ((!load || resources.at(load.getMemRef()).width != destination.width) &&
        (!device || std::cmp_not_equal(deviceWidth_, destination.width))) {
      return false;
    }
    for (auto [index, operation] : llvm::enumerate(operations)) {
      auto measurement = dyn_cast<qc::MeasureOp>(operation);
      if (!measurement || !measurementStores.contains(measurement)) {
        return false;
      }
      auto store = measurementStores.at(measurement);
      if (store.getReg() != reg ||
          getConstantInteger(store.getIndex()) != index) {
        return false;
      }
      if (load) {
        auto element = measurement.getQubit().getDefiningOp<memref::LoadOp>();
        if (!element || element.getMemRef() != load.getMemRef() ||
            element.getIndices().size() != 1 ||
            getConstantInteger(element.getIndices().front()) != index) {
          return false;
        }
      } else {
        auto element = measurement.getQubit().getDefiningOp<qc::StaticOp>();
        if (!element || element.getIndex() != index) {
          return false;
        }
      }
      if (failed(checkNativeNonUnitary(measurement, "measure",
                                       measurement.getQubit()))) {
        return failure();
      }
    }
    *output << condition << "measure "
            << (load ? resources.at(load.getMemRef()).name : deviceRegister_)
            << " -> " << destination.name << ";\n";
    return true;
  }

  [[nodiscard]] LogicalResult emitVersion2If(scf::IfOp ifOp) {
    if (failed(checkBranch(ifOp))) {
      return failure();
    }
    if (ifOp.getNumResults() != 0 ||
        (!ifOp.getElseRegion().empty() &&
         !ifOp.getElseRegion().front().without_terminator().empty())) {
      return fail(ifOp, "OpenQASM 2 if requires no results or else branch");
    }
    Value selector = ifOp.getCondition();
    APInt expected(1, 1);
    if (auto compare = selector.getDefiningOp<arith::CmpIOp>();
        compare && compare.getPredicate() == arith::CmpIPredicate::eq) {
      selector = compare.getLhs();
      auto constant = dyn_cast_or_null<IntegerAttr>(
          mqt::valueToConstantAttr(compare.getRhs(), constantValues_));
      if (!constant) {
        selector = compare.getRhs();
        constant = dyn_cast_or_null<IntegerAttr>(
            mqt::valueToConstantAttr(compare.getLhs(), constantValues_));
      }
      if (!constant) {
        return fail(ifOp,
                    "OpenQASM 2 if requires register equality with an integer");
      }
      expected = constant.getValue();
    } else if (auto invert = selector.getDefiningOp<arith::XOrIOp>();
               invert && selector.getType().isInteger(1) &&
               getConstantInteger(invert.getRhs()).value_or(0) != 0) {
      selector = invert.getLhs();
      expected = APInt(1, 0);
    }
    Value reg;
    auto* read = selector.getDefiningOp();
    if (auto measurement = selector.getDefiningOp<qc::MeasureOp>();
        measurement && measurementStores.contains(measurement)) {
      auto store = measurementStores.at(measurement);
      if (store.getReg().getType().getWidth() == 1 &&
          getConstantInteger(store.getIndex()) == 0) {
        reg = store.getReg();
        read = store;
      }
    } else if (auto read = selector.getDefiningOp<cbit::ReadOp>()) {
      reg = read.getReg();
    } else if (auto load = selector.getDefiningOp<cbit::LoadOp>();
               load && load.getReg().getType().getWidth() == 1 &&
               getConstantInteger(load.getIndex()) == 0) {
      reg = load.getReg();
    }
    if (!reg || read->getBlock() != ifOp->getBlock() ||
        !read->isBeforeInBlock(ifOp)) {
      return fail(ifOp, "OpenQASM 2 if requires a whole-register equality");
    }
    for (auto* operation = read->getNextNode(); operation != ifOp;
         operation = operation->getNextNode()) {
      auto effects = getEffectsRecursively(operation);
      if (!effects || llvm::any_of(*effects, [&](const auto& effect) {
            return isa<MemoryEffects::Write>(effect.getEffect()) &&
                   (!effect.getValue() || effect.getValue() == reg);
          })) {
        return fail(ifOp, "OpenQASM 2 if cannot use a stale register value");
      }
    }
    SmallString<32> value;
    expected.toString(value, 10, false);
    const auto condition =
        (Twine("if (") + resources.at(reg).name + " == " + value + ") ").str();
    SmallVector<Operation*> statements;
    for (auto& operation : ifOp.getThenRegion().front().without_terminator()) {
      if (isa<UnitaryOpInterface, func::CallOp, qc::MeasureOp, qc::ResetOp>(
              operation)) {
        statements.push_back(&operation);
        continue;
      }
      if (isa<arith::ConstantOp, memref::LoadOp, qc::StaticOp>(operation) ||
          (isInlineExpressionOperation(operation) &&
           isMemoryEffectFree(&operation))) {
        continue;
      }
      auto store = dyn_cast<cbit::StoreOp>(operation);
      if (!store ||
          measurementStores.lookup(store.getValue().getDefiningOp()) != store) {
        return fail(&operation,
                    "operation is not permitted in an OpenQASM 2 if");
      }
    }
    for (auto [index, operation] : llvm::enumerate(statements)) {
      if (auto measurement = dyn_cast<qc::MeasureOp>(operation);
          measurement && measurementStores.contains(measurement) &&
          measurementStores.at(measurement).getReg() == reg &&
          index + 1 != statements.size()) {
        // A register measurement must remain one statement: its first store
        // can change the condition for the remaining measured bits.
        auto grouped = emitVersion2RegisterMeasurement(
            ArrayRef(statements).drop_front(index), condition);
        if (failed(grouped)) {
          return failure();
        }
        if (*grouped) {
          return success();
        }
        return fail(ifOp,
                    "OpenQASM 2 if cannot re-evaluate a modified condition");
      }
      if (!isa<qc::BarrierOp>(operation)) {
        *output << condition;
      }
      if (failed(emitOperation(*operation))) {
        return failure();
      }
    }
    return success();
  }

  [[nodiscard]] LogicalResult emitIf(scf::IfOp ifOp) {
    if (version2_) {
      return emitVersion2If(ifOp);
    }
    if (failed(declareLocals(ifOp.getResults()))) {
      return failure();
    }
    auto condition = emitExpression(ifOp.getCondition());
    if (failed(condition)) {
      return failure();
    }
    if (failed(checkBranch(ifOp))) {
      return failure();
    }
    llvm::SaveAndRestore depthGuard(controlDepth_, controlDepth_ + 1);
    *output << "if (" << *condition << ") {\n";
    output->indent();
    if (failed(
            emitResultBlock(ifOp.getThenRegion().front(), ifOp.getResults()))) {
      return failure();
    }
    output->unindent();
    if (!ifOp.getElseRegion().empty()) {
      *output << "} else {\n";
      output->indent();
      if (failed(emitResultBlock(ifOp.getElseRegion().front(),
                                 ifOp.getResults()))) {
        return failure();
      }
      output->unindent();
    }
    *output << "}\n";
    return success();
  }

  [[nodiscard]] LogicalResult emitFor(scf::ForOp forOp) {
    llvm::SaveAndRestore depthGuard(controlDepth_);
    const auto boundType =
        castTarget("arith.index_cast", forOp.getLowerBound().getType());
    if (boundType.empty()) {
      return fail(forOp, "scf.for bounds support index and integers of at "
                         "most 64 bits");
    }
    if (failed(declareLocals(forOp.getResults())) ||
        failed(assignEdge(forOp.getResults(), forOp.getInitArgs(), forOp))) {
      return failure();
    }
    for (auto [argument, result] :
         llvm::zip_equal(forOp.getRegionIterArgs(), forOp.getResults())) {
      // Copy before inserting a key can invalidate the stored name.
      valueNames[argument] = std::string(valueNames.at(result));
    }
    const auto lower = getConstantInteger(forOp.getLowerBound());
    const auto upper = getConstantInteger(forOp.getUpperBound());
    const auto step = getConstantInteger(forOp.getStep());
    if (!step || *step <= 0 || forOp.getUnsignedCmp()) {
      return fail(forOp, "scf.for requires signed comparisons and a positive "
                         "constant step");
    }
    if (lower && upper && *lower >= *upper) {
      return success();
    }
    const bool dynamicBounds = !lower || !upper;
    std::string first;
    std::string last;
    if (dynamicBounds) {
      auto lowerExpression = emitExpression(forOp.getLowerBound());
      auto upperExpression = emitExpression(forOp.getUpperBound());
      if (failed(lowerExpression) || failed(upperExpression)) {
        return failure();
      }
      first = uniqueName("lower", nextScalar);
      const auto end = uniqueName("upper", nextScalar);
      // Snapshot bounds before the body can change their source storage.
      hasNonOutputGlobals_ |= controlDepth_ == 0;
      *output << "int[64] " << first << " = " << boundType << '('
              << *lowerExpression << ");\n";
      *output << "int[64] " << end << " = " << boundType << '('
              << *upperExpression << ");\n";
      // A nonempty signed range has an upper bound greater than INT64_MIN.
      if (failed(checkBranch(forOp))) {
        return failure();
      }
      ++controlDepth_;
      *output << "if (" << first << " < " << end << ") {\n";
      output->indent();
      last = "(" + end + " - 1)";
    } else {
      const APInt lowerWide(65, static_cast<uint64_t>(*lower), true);
      const APInt upperWide(65, static_cast<uint64_t>(*upper), true);
      const APInt stepWide(65, static_cast<uint64_t>(*step), true);
      const auto lastWide =
          lowerWide + ((upperWide - 1 - lowerWide).sdiv(stepWide) * stepWide);
      first = std::to_string(*lower);
      last = std::to_string(lastWide.getSExtValue());
    }

    const auto induction = uniqueName("i", nextLoop);
    valueNames.try_emplace(forOp.getInductionVar(), induction);

    if (failed(checkLoop(forOp, mqt::PayloadControlFeature::CountedIteration,
                         mqt::getExactConstantTripCount(forOp)))) {
      return failure();
    }
    ++controlDepth_;
    *output << "for int " << induction << " in [" << first;
    if (*step != 1) {
      *output << ':' << *step;
    }
    *output << ':' << last << "] {\n";
    output->indent();
    if (failed(emitResultBlock(*forOp.getBody(), forOp.getResults()))) {
      return failure();
    }
    output->unindent();
    *output << "}\n";
    if (dynamicBounds) {
      output->unindent();
      *output << "}\n";
    }
    return success();
  }

  [[nodiscard]] LogicalResult emitWhile(scf::WhileOp whileOp) {
    llvm::SaveAndRestore depthGuard(controlDepth_);
    auto& before = whileOp.getBefore().front();
    auto& after = whileOp.getAfter().front();
    auto conditionOp = cast<scf::ConditionOp>(before.getTerminator());
    auto yieldOp = cast<scf::YieldOp>(after.getTerminator());
    if (gateNames_.contains(function)) {
      auto condition = emitExpression(conditionOp.getCondition());
      if (failed(condition)) {
        return failure();
      }
      if (failed(checkLoop(whileOp, mqt::PayloadControlFeature::ConditionalLoop,
                           whileOp.getStaticTripCount()))) {
        return failure();
      }
      ++controlDepth_;
      *output << "while (" << *condition << ") {\n";
      output->indent();
      if (failed(emitBlock(after))) {
        return failure();
      }
      output->unindent();
      *output << "}\n";
      return success();
    }
    if (failed(declareLocals(before.getArguments())) ||
        failed(declareLocals(whileOp.getResults())) ||
        failed(
            assignEdge(before.getArguments(), whileOp.getInits(), whileOp))) {
      return failure();
    }
    for (auto [argument, result] :
         llvm::zip_equal(after.getArguments(), whileOp.getResults())) {
      // Copy before inserting a key can invalidate the stored name.
      valueNames[argument] = std::string(valueNames.at(result));
    }
    if (failed(checkLoop(whileOp, mqt::PayloadControlFeature::ConditionalLoop,
                         whileOp.getStaticTripCount()))) {
      return failure();
    }
    ++controlDepth_;
    *output << "while (true) {\n";
    output->indent();
    if (failed(emitBlock(before))) {
      return failure();
    }
    llvm::SaveAndRestore consumerGuard(expressionConsumer,
                                       conditionOp.getOperation());
    auto condition = emitExpression(conditionOp.getCondition());
    if (failed(condition)) {
      return failure();
    }
    const auto conditionName = uniqueName("cond", nextScalar);
    *output << "bool " << conditionName << " = " << *condition << ";\n";
    if (failed(assignEdge(whileOp.getResults(), conditionOp.getArgs(),
                          conditionOp))) {
      return failure();
    }
    if (failed(checkBranch(whileOp))) {
      return failure();
    }
    *output << "if (!" << conditionName << ") {\n";
    output->indent();
    *output << "break;\n";
    output->unindent();
    *output << "}\n";
    if (failed(emitBlock(after)) ||
        failed(
            assignEdge(before.getArguments(), yieldOp.getResults(), yieldOp))) {
      return failure();
    }
    output->unindent();
    *output << "}\n";
    return success();
  }

  [[nodiscard]] LogicalResult emitIndexSwitch(scf::IndexSwitchOp switchOp) {
    if (failed(declareLocals(switchOp.getResults()))) {
      return failure();
    }
    auto argument = emitExpression(switchOp.getArg());
    if (failed(argument)) {
      return failure();
    }

    const auto cases = switchOp.getCases();
    if (cases.empty()) {
      return emitResultBlock(switchOp.getDefaultBlock(), switchOp.getResults());
    }
    if (failed(checkSwitch(switchOp, cases.size()))) {
      return failure();
    }
    llvm::SaveAndRestore depthGuard(controlDepth_, controlDepth_ + 1);
    requiredMinorVersion = std::max(requiredMinorVersion, 1U);
    *output << "switch (" << *argument << ") {\n";
    output->indent();
    for (const auto [index, caseValue] : llvm::enumerate(cases)) {
      *output << "case " << caseValue << " {\n";
      output->indent();
      if (failed(emitResultBlock(
              switchOp.getCaseBlock(static_cast<unsigned>(index)),
              switchOp.getResults()))) {
        return failure();
      }
      output->unindent();
      *output << "}\n";
    }
    *output << "default {\n";
    output->indent();
    if (failed(emitResultBlock(switchOp.getDefaultBlock(),
                               switchOp.getResults()))) {
      return failure();
    }
    output->unindent();
    *output << "}\n";
    output->unindent();
    *output << "}\n";
    return success();
  }

  [[nodiscard]] LogicalResult emitReturn(func::ReturnOp returnOp) {
    if (subroutineNames_.contains(function)) {
      if (returnOp->getParentOp() != function) {
        return fail(returnOp, "nested subroutine returns are not supported");
      }
      *output << "return";
      if (returnOp.getNumOperands() != 0) {
        auto expression = emitSubroutineValue(returnOp.getOperand(0));
        if (failed(expression)) {
          return failure();
        }
        *output << ' ' << *expression;
      }
      *output << ";\n";
      return success();
    }
    for (const auto [index, value] : llvm::enumerate(returnOp.getOperands())) {
      if (isa<cbit::RegisterType>(value.getType())) {
        continue;
      }
      auto expression = emitExpression(value);
      if (failed(expression)) {
        return failure();
      }
      if (auto integer = dyn_cast<IntegerType>(value.getType());
          integer && integer.getWidth() > 1) {
        *expression = outputs[index].kind + "(" + *expression + ")";
      }
      *output << outputs[index].name << " = " << *expression << ";\n";
    }
    return success();
  }

  [[nodiscard]] FailureOr<std::string> emitSubroutineValue(Value value) {
    const auto integer = dyn_cast<IntegerType>(value.getType());
    const bool wide = integer && integer.getWidth() > 64;
    auto expression = emitExpression(value, wide ? ExpressionContext::BitVector
                                                 : ExpressionContext::Scalar);
    if (failed(expression)) {
      return failure();
    }
    return wide ? *expression
                : subroutineType(value.getType()) + "(" + *expression + ")";
  }

  [[nodiscard]] std::optional<double> constantGateParameter(Value value) {
    return mqt::attributeToDouble(
        mqt::valueToConstantAttr(value, constantValues_));
  }

  [[nodiscard]] FailureOr<std::string> emitGateParameter(Value value) {
    if (version2_ && !gateNames_.contains(function)) {
      if (auto constant = mqt::valueToConstantAttr(value, constantValues_)) {
        return emitConstant(constant, value.getLoc());
      }
      return failExpression(
          value, "OpenQASM 2 requires bound constant gate parameters");
    }
    return emitExpression(value);
  }

  [[nodiscard]] FailureOr<GateCall> emitFunctionCall(Operation* operation,
                                                     ValueRange operands) {
    auto callee = resolveCallee(operation);
    if (!gateNames_.contains(callee)) {
      return fail(operation, "call does not match an exportable gate function");
    }

    GateCall call;
    call.symbol = gateNames_.at(callee);
    if (nativeTarget_ && callee.isExternal()) {
      SmallVector<CompilerTarget::SiteId> sites;
      SmallVector<std::optional<double>> values;
      size_t arity = 0;
      for (auto operand : operands) {
        if (operand.getType().isF64()) {
          values.push_back(constantGateParameter(operand));
        } else if (auto site = operand.getDefiningOp<StaticOp>()) {
          sites.push_back(static_cast<CompilerTarget::SiteId>(site.getIndex()));
          ++arity;
        } else {
          ++arity;
        }
      }
      const auto* selected = nativeTarget_->findNativeCall(
          call.symbol, arity, values,
          sites.size() == arity
              ? std::optional<ArrayRef<CompilerTarget::SiteId>>(sites)
              : std::nullopt,
          [this, &call](const auto& capability) {
            const auto name = capability.name();
            return (name == call.symbol || (!hasSpecialUPhase(name) &&
                                            !hasSpecialUPhase(call.symbol))) &&
                   isValidIdentifier(name) &&
                   hasCompatibleNativeMeaning(capability);
          });
      if (selected == nullptr) {
        return fail(operation, "external gate is not native for the target: " +
                                   call.symbol);
      }
      call.symbol = selected->name().str();
    }
    for (const auto [operand, type] :
         llvm::zip_equal(operands, callee.getArgumentTypes())) {
      if (type.isF64()) {
        auto parameter = emitGateParameter(operand);
        if (failed(parameter)) {
          return failure();
        }
        call.parameters.push_back(std::move(*parameter));
      } else {
        auto qubit = emitQubit(operand);
        if (failed(qubit)) {
          return failure();
        }
        call.qubits.push_back(std::move(*qubit));
      }
    }
    return call;
  }

  [[nodiscard]] LogicalResult
  checkNativeNonUnitary(Operation* operation, StringRef name, Value qubit,
                        ArrayRef<std::optional<double>> parameters = {}) {
    if (!nativeTarget_) {
      return success();
    }
    SmallVector<CompilerTarget::SiteId, 1> sites;
    if (auto physical = qubit.getDefiningOp<StaticOp>()) {
      sites.push_back(static_cast<CompilerTarget::SiteId>(physical.getIndex()));
    }
    const auto match = nativeTarget_->findOperation(
        name, 1, parameters,
        sites.empty() ? std::nullopt
                      : std::optional<ArrayRef<CompilerTarget::SiteId>>(sites),
        0,
        [name](const auto& capability) { return capability.name() == name; });
    if (match.capability != nullptr) {
      return success();
    }
    return fail(operation,
                "target operation cannot be emitted as native OpenQASM");
  }

  [[nodiscard]] FailureOr<GateCall> emitNativeGate(UnitaryOpInterface unitary) {
    if (isa<InvOp, PowOp, qc::CallOp>(unitary.getOperation())) {
      return fail(unitary,
                  "target modifier cannot be emitted as native OpenQASM");
    }
    auto body = unitary;
    size_t controlCount = 0;
    SmallVector<Value> qubits;
    if (auto controlled = dyn_cast<CtrlOp>(unitary.getOperation())) {
      body = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*controlled.getBody());
      if (!body) {
        return fail(unitary,
                    "native controlled gates require one body operation");
      }
      controlCount = controlled.getNumControls();
      llvm::append_range(qubits, controlled.getControls());
      llvm::append_range(qubits, controlled.getTargets());
    } else {
      llvm::append_range(qubits, unitary.getTargets());
    }
    SmallVector<CompilerTarget::SiteId> sites;
    for (auto qubit : qubits) {
      auto physical = qubit.getDefiningOp<StaticOp>();
      if (physical) {
        sites.push_back(
            static_cast<CompilerTarget::SiteId>(physical.getIndex()));
      }
    }
    const auto knownSites =
        sites.size() == qubits.size()
            ? std::optional<ArrayRef<CompilerTarget::SiteId>>(sites)
            : std::nullopt;
    auto parameters = body.getParameters();
    const auto parameterAt = [&](size_t i) {
      return constantGateParameter(parameters[i]);
    };
    const auto symbol = body.getBaseSymbol();
    const auto compatibleSpelling = [this, symbol,
                                     controlCount](const auto& operation) {
      if (controlCount != 0) {
        // A controlled alias turns its phase correction into a relative phase.
        const auto alias = operation.nativeAlias();
        if (alias && alias->globalPhase != 0.) {
          return false;
        }
      }
      return !hasSpecialUPhase(operation.name()) &&
             hasCompatibleNativeMeaning(operation) &&
             (isValidIdentifier(operation.name()) ||
              (symbol == "gphase" && operation.name() == "gphase"));
    };
    auto selected = nativeTarget_->findOperation(
        symbol, qubits.size(), parameters.size(), parameterAt, knownSites,
        controlCount, compatibleSpelling);
    const bool promoteU2 = selected.capability == nullptr && symbol == "u2";
    if (promoteU2) {
      selected = nativeTarget_->findOperation(
          "u", qubits.size(), 3,
          [&](size_t i) {
            return i == 0 ? std::numbers::pi / 2. : parameterAt(i - 1);
          },
          knownSites, controlCount, compatibleSpelling);
    }
    const auto [capability, genericControls] = selected;
    if (capability == nullptr) {
      return fail(unitary,
                  "target operation cannot be emitted as native OpenQASM");
    }
    GateCall call;
    call.symbol = capability->name().str();
    if (genericControls) {
      call.modifiers = (Twine("ctrl(") + Twine(controlCount) + ") @ ").str();
    }
    if (promoteU2) {
      call.parameters.emplace_back("pi / 2");
    }
    for (auto parameter : parameters) {
      auto expression = emitGateParameter(parameter);
      if (failed(expression)) {
        return failure();
      }
      call.parameters.push_back(std::move(*expression));
    }
    if (const auto alias = capability->nativeAlias()) {
      // The native gate takes only the parameters its alias leaves open.
      for (size_t index = alias->parameters.size(); index-- > 0;) {
        const auto fixed = alias->parameters[index];
        if (!fixed) {
          continue;
        }
        const auto value = parameterAt(index);
        if (!value ||
            std::abs(*value - *fixed) > mqt::PARAMETER_COMPARISON_TOLERANCE) {
          return fail(unitary, "native gate '" + call.symbol +
                                   "' requires its fixed parameters");
        }
        call.parameters.erase(call.parameters.begin() + index);
      }
      // OpenQASM 2 has no global phase.
      if (alias->globalPhase != 0. && !dropGlobalPhases_ && !version2_) {
        auto phase =
            emitConstant(FloatAttr::get(Float64Type::get(unitary.getContext()),
                                        -alias->globalPhase),
                         unitary.getLoc());
        if (failed(phase)) {
          return failure();
        }
        call.globalPhase = std::move(*phase);
      }
    }
    for (auto qubit : qubits) {
      auto expression = emitQubit(qubit);
      if (failed(expression)) {
        return failure();
      }
      call.qubits.push_back(std::move(*expression));
    }
    return call;
  }

  [[nodiscard]] FailureOr<GateCall> emitGateCall(UnitaryOpInterface unitary) {
    if (nativeTarget_) {
      return emitNativeGate(unitary);
    }
    if (isa<qc::CallOp>(unitary.getOperation())) {
      return emitFunctionCall(unitary.getOperation(), unitary->getOperands());
    }
    if (auto ctrl = dyn_cast<CtrlOp>(unitary.getOperation())) {
      return emitModifier(ctrl);
    }
    if (auto inverse = dyn_cast<InvOp>(unitary.getOperation())) {
      return emitModifier(inverse);
    }
    if (auto power = dyn_cast<PowOp>(unitary.getOperation())) {
      return emitModifier(power);
    }

    GateCall call;
    const auto baseSymbol = unitary.getBaseSymbol();
    auto symbol = portableGateSymbol(baseSymbol);
    if (failed(symbol)) {
      return failure();
    }
    call.symbol = std::move(*symbol);
    if (baseSymbol == "sxdg" && !version2_) {
      call.modifiers = "inv @ ";
    }
    for (auto parameter : unitary.getParameters()) {
      auto expression = emitGateParameter(parameter);
      if (failed(expression)) {
        return failure();
      }
      call.parameters.push_back(std::move(*expression));
    }
    if (baseSymbol == "u2") {
      call.parameters.insert(call.parameters.begin(), "pi / 2");
    }
    for (auto qubitValue : unitary.getTargets()) {
      auto qubit = emitQubit(qubitValue);
      if (failed(qubit)) {
        return failure();
      }
      call.qubits.push_back(std::move(*qubit));
    }
    return call;
  }

  template <typename ModifierOp>
  [[nodiscard]] FailureOr<GateCall> emitModifier(ModifierOp modifier) {
    auto& body = modifier.getRegion().front();
    SmallVector<Operation*> unitaries;
    for (Operation& operation : body.without_terminator()) {
      if (!isa<UnitaryOpInterface>(&operation) &&
          !isInlineExpressionOperation(operation)) {
        return fail(&operation,
                    "modifier bodies may only contain unitary operations "
                    "and scalar expressions");
      }
      if (isa<UnitaryOpInterface>(&operation)) {
        unitaries.push_back(&operation);
      }
    }
    if (unitaries.empty()) {
      return fail(modifier, "modifier body contains no unitary operation");
    }

    SmallVector<std::string> targets;
    for (auto target : modifier.getTargets()) {
      auto qubit = emitQubit(target);
      if (failed(qubit)) {
        return failure();
      }
      targets.push_back(std::move(*qubit));
    }
    for (const auto [argument, target] :
         llvm::zip_equal(body.getArguments(), targets)) {
      valueNames[argument] = target;
    }
    const auto argumentGuard = llvm::scope_exit([&] {
      for (Value argument : body.getArguments()) {
        valueNames.erase(argument);
      }
    });

    GateCall call;
    if (unitaries.size() == 1) {
      auto nested = emitGateCall(cast<UnitaryOpInterface>(unitaries.front()));
      if (failed(nested)) {
        return failure();
      }
      call = std::move(*nested);
    } else {
      auto helper = createCompositeHelper(modifier, unitaries);
      if (failed(helper)) {
        return failure();
      }
      call = std::move(*helper);
      call.qubits = targets;
    }

    if constexpr (std::is_same_v<ModifierOp, CtrlOp>) {
      SmallVector<std::string> controls;
      for (auto control : modifier.getControls()) {
        auto qubit = emitQubit(control);
        if (failed(qubit)) {
          return failure();
        }
        controls.push_back(std::move(*qubit));
      }
      call.qubits.insert(call.qubits.begin(), controls.begin(), controls.end());
      if ((controls.size() == 1 || controls.size() == 2) &&
          call.modifiers.empty()) {
        const auto alias = qc::controlledGateName(call.symbol, controls.size());
        const auto* gate = openqasm::frontend::lookupGate(alias);
        const auto* baseGate = openqasm::frontend::lookupGate(call.symbol);
        if (gate && baseGate && gate->controlCount == controls.size() &&
            gate->targetCount + controls.size() == call.qubits.size() &&
            !gate->inverse && !gate->variadicControls &&
            isIncludedGate(*gate) && gate->gate == baseGate->gate) {
          call.symbol = alias;
          return call;
        }
      }
      call.modifiers =
          (Twine("ctrl") +
           (controls.size() == 1 ? Twine{}
                                 : Twine("(") + Twine(controls.size()) + ")") +
           " @ " + call.modifiers)
              .str();
    } else if constexpr (std::is_same_v<ModifierOp, InvOp>) {
      call.modifiers = (Twine("inv @ ") + call.modifiers).str();
    } else {
      auto exponent = emitExpression(modifier.getExponent());
      if (failed(exponent)) {
        return failure();
      }
      call.modifiers =
          (Twine("pow(") + *exponent + ") @ " + call.modifiers).str();
    }
    return call;
  }

  template <typename ModifierOp>
  [[nodiscard]] FailureOr<GateCall>
  createCompositeHelper(ModifierOp modifier,
                        const ArrayRef<Operation*> unitaries) {
    auto& body = modifier.getRegion().front();
    if (body.getNumArguments() == 0) {
      return fail(modifier, "multi-operation modifiers require a target qubit");
    }
    const auto helperName = uniqueName("gate", nextHelper);

    SmallVector<Value> captures;
    DenseSet<Value> captured;
    SmallVector<std::pair<Value, Attribute>> exponents;
    const auto walk = modifier.getRegion().walk([&](Operation* operation) {
      if (auto power = dyn_cast<PowOp>(operation)) {
        auto exponent =
            mqt::valueToConstantAttr(power.getExponent(), constantValues_);
        if (!exponent) {
          std::ignore = fail(power, "powers nested in composite gates require "
                                    "constant exponents");
          return WalkResult::interrupt();
        }
        exponents.emplace_back(power.getExponent(), exponent);
      } else if (auto unitary = dyn_cast<UnitaryOpInterface>(operation)) {
        // Gate parameters are angles; evaluate their scalar dependencies before
        // crossing the generated gate boundary.
        for (auto parameter : unitary.getParameters()) {
          if (captured.insert(parameter).second) {
            captures.push_back(parameter);
          }
        }
      }
      return WalkResult::advance();
    });
    if (walk.wasInterrupted()) {
      return failure();
    }

    GateCall helperCall;
    helperCall.symbol = helperName;
    for (auto capture : captures) {
      auto expression = emitExpression(capture);
      if (failed(expression)) {
        return failure();
      }
      helperCall.parameters.push_back(std::move(*expression));
    }

    DenseMap<Value, std::optional<std::string>> savedNames;
    auto saveAndMap = [&](Value value, std::string name) {
      const auto found = valueNames.find(value);
      savedNames.try_emplace(value, found == valueNames.end()
                                        ? std::nullopt
                                        : std::optional(found->second));
      valueNames[value] = std::move(name);
    };
    const auto namesGuard = llvm::scope_exit([&] {
      for (const auto& [value, name] : savedNames) {
        if (name) {
          valueNames[value] = *name;
        } else {
          valueNames.erase(value);
        }
      }
    });

    SmallVector<std::string> parameterNames;
    for (const auto [index, value] : llvm::enumerate(captures)) {
      auto name = (Twine("p") + Twine(index)).str();
      parameterNames.push_back(name);
      saveAndMap(value, std::move(name));
    }
    for (const auto& [value, attribute] : exponents) {
      auto literal = emitConstant(attribute, value.getLoc());
      if (failed(literal)) {
        return failure();
      }
      saveAndMap(value, std::move(*literal));
    }
    SmallVector<std::string> qubitNames;
    for (const auto [index, argument] : llvm::enumerate(body.getArguments())) {
      auto name = (Twine("q") + Twine(index)).str();
      qubitNames.push_back(name);
      saveAndMap(argument, std::move(name));
    }

    std::string definition;
    llvm::raw_string_ostream definitionStream(definition);
    raw_indented_ostream definitionOutput(definitionStream);
    definitionOutput << "gate " << helperName;
    emitGateOperands(definitionOutput, parameterNames, qubitNames);
    definitionOutput << " {\n";
    definitionOutput.indent();
    llvm::SaveAndRestore outputGuard(output, &definitionOutput);
    for (auto* operation : unitaries) {
      auto call = emitGateCall(cast<UnitaryOpInterface>(operation));
      if (failed(call)) {
        return failure();
      }
      if (failed(emitGateStatement(*call, operation, definitionOutput))) {
        return failure();
      }
    }
    definitionOutput.unindent();
    definitionOutput << "}\n";
    definitionOutput.flush();
    gateDefinitions_.push_back(std::move(definition));

    return helperCall;
  }

  [[nodiscard]] LogicalResult emitGateStatement(const GateCall& call,
                                                Operation* operation,
                                                raw_indented_ostream& stream) {
    llvm::SmallDenseSet<StringRef, 4> qubits;
    for (const auto& qubit : call.qubits) {
      if (!qubits.insert(qubit).second) {
        return fail(operation,
                    "cannot prove that gate operands reference distinct "
                    "qubits");
      }
    }
    if (version2_ && !call.modifiers.empty()) {
      return fail(operation,
                  "OpenQASM 2 requires modifiers to be lowered before export");
    }
    if (nativeTarget_ && !version2_) {
      if (const auto* gate = openqasm::frontend::lookupGate(call.symbol);
          gate != nullptr && isIncludedGate(*gate)) {
        const auto controls = call.modifiers.empty()
                                  ? 0
                                  : cast<CtrlOp>(operation).getNumControls();
        if (call.parameters.size() != gate->parameterCount ||
            call.qubits.size() - controls != gate->qubitCount()) {
          return fail(operation,
                      "native gate conflicts with its OpenQASM signature");
        }
      }
    }
    if (version2_ &&
        (nativeTarget_ || isa<func::CallOp, qc::CallOp>(operation)) &&
        failed(recordOpaqueGate(call.symbol, call.parameters.size(),
                                call.qubits.size(), operation))) {
      return failure();
    }
    if (!call.globalPhase.empty()) {
      stream << "gphase(" << call.globalPhase << ");\n";
    }
    stream << call.modifiers << call.symbol;
    emitGateOperands(stream, call.parameters, call.qubits);
    stream << ";\n";
    return success();
  }

  [[nodiscard]] FailureOr<std::string>
  portableGateSymbol(const StringRef symbol) {
    if (version2_) {
      if (symbol == "p") {
        return std::string("u1");
      }
      if (symbol == "u" || symbol == "u2") {
        if (uHelperName_.empty()) {
          uHelperName_ = uniqueName("u", nextHelper);
        }
        return uHelperName_;
      }
      using openqasm::frontend::GateAvailability;
      const auto* gate = openqasm::frontend::lookupGate(symbol);
      if (gate != nullptr &&
          (gate->availability == GateAvailability::QELib1 ||
           gate->availability == GateAvailability::StandardLibraryAndQELib1)) {
        return symbol.str();
      }
      if (symbol == "sx" || symbol == "sxdg" || symbol == "swap" ||
          symbol == "r" || symbol == "iswap" || symbol == "dcx" ||
          symbol == "rxx" || symbol == "ryy" || symbol == "rzz" ||
          symbol == "rzx" || symbol == "rccx") {
        if (externalGateNames_.contains(symbol)) {
          emitError(function.getLoc())
              << "external gate conflicts with generated definition";
          return failure();
        }
        fixedHelpers.insert(symbol);
        return symbol.str();
      }
      emitError(function.getLoc()) << "OpenQASM 2 requires gate '" << symbol
                                   << "' to be lowered before export";
      return failure();
    }
    if (symbol == "sxdg") {
      return std::string("sx");
    }
    if (symbol == "u" || symbol == "u2") {
      if (uHelperName_.empty()) {
        uHelperName_ = usedNames.insert("_mqt_u").second
                           ? "_mqt_u"
                           : uniqueName("u", nextHelper);
      }
      return uHelperName_;
    }
    const auto* gate = openqasm::frontend::lookupGate(symbol);
    if (gate == nullptr ||
        gate->availability == openqasm::frontend::GateAvailability::QELib1) {
      emitError(function.getLoc())
          << "OpenQASM emission error: unsupported quantum gate '" << symbol
          << "'";
      return failure();
    }
    if (gate->availability ==
        openqasm::frontend::GateAvailability::Compatibility) {
      if (externalGateNames_.contains(symbol)) {
        emitError(function.getLoc())
            << "OpenQASM emission error: external gate '" << symbol
            << "' conflicts with a generated gate definition";
        return failure();
      }
      fixedHelpers.insert(symbol);
    }
    return symbol.str();
  }

  void emitFixedHelpers(llvm::raw_ostream& stream) const {
    if (version2_) {
      if (fixedHelpers.contains("sx")) {
        stream << "gate sx q { h q; s q; h q; }\n";
      }
      if (fixedHelpers.contains("sxdg")) {
        stream << "gate sxdg q { h q; sdg q; h q; }\n";
      }
      if (fixedHelpers.contains("swap")) {
        stream << "gate swap a, b { cx a,b; cx b,a; cx a,b; }\n";
      }
    }
    if (version2_ && !uHelperName_.empty()) {
      stream << "gate " << uHelperName_
             << "(p0, p1, p2) q {\n"
                "  u1(p2) q;\n  ry(p0) q;\n  u1(p1) q;\n}\n";
    } else if (!uHelperName_.empty()) {
      stream << "gate " << uHelperName_
             << "(p0, p1, p2) q {\n"
                "  gphase(-p0 / 2);\n"
                "  U(p0, p1, p2) q;\n"
                "}\n";
    }
    using HelperDefinition = std::pair<StringLiteral, StringLiteral>;
    constexpr std::array helpers{
        HelperDefinition{"r", "gate r(p0, p1) q {\n"
                              "  rz(-p1) q;\n"
                              "  rx(p0) q;\n"
                              "  rz(p1) q;\n"
                              "}\n"},
        HelperDefinition{"iswap", "gate iswap q0, q1 {\n"
                                  "  s q0;\n"
                                  "  s q1;\n"
                                  "  h q0;\n"
                                  "  cx q0, q1;\n"
                                  "  cx q1, q0;\n"
                                  "  h q1;\n"
                                  "}\n"},
        HelperDefinition{"dcx", "gate dcx q0, q1 {\n"
                                "  cx q0, q1;\n"
                                "  cx q1, q0;\n"
                                "}\n"},
        HelperDefinition{"rxx", "gate rxx(p0) q0, q1 {\n"
                                "  h q0;\n"
                                "  h q1;\n"
                                "  cx q0, q1;\n"
                                "  rz(p0) q1;\n"
                                "  cx q0, q1;\n"
                                "  h q0;\n"
                                "  h q1;\n"
                                "}\n"},
        HelperDefinition{"ryy", "gate ryy(p0) q0, q1 {\n"
                                "  rx(pi / 2) q0;\n"
                                "  rx(pi / 2) q1;\n"
                                "  cx q0, q1;\n"
                                "  rz(p0) q1;\n"
                                "  cx q0, q1;\n"
                                "  rx(-pi / 2) q0;\n"
                                "  rx(-pi / 2) q1;\n"
                                "}\n"},
        HelperDefinition{"rzz", "gate rzz(p0) q0, q1 {\n"
                                "  cx q0, q1;\n"
                                "  rz(p0) q1;\n"
                                "  cx q0, q1;\n"
                                "}\n"},
        HelperDefinition{"rzx", "gate rzx(p0) q0, q1 {\n"
                                "  h q1;\n"
                                "  cx q0, q1;\n"
                                "  rz(p0) q1;\n"
                                "  cx q0, q1;\n"
                                "  h q1;\n"
                                "}\n"},
        HelperDefinition{"ecr", "gate ecr q0, q1 {\n"
                                "  gphase(-pi / 4);\n"
                                "  s q0;\n"
                                "  sx q1;\n"
                                "  cx q0, q1;\n"
                                "  x q0;\n"
                                "}\n"},
        HelperDefinition{"rccx", "gate rccx q0, q1, q2 {\n"
                                 "  h q2;\n"
                                 "  t q2;\n"
                                 "  cx q1, q2;\n"
                                 "  tdg q2;\n"
                                 "  cx q0, q2;\n"
                                 "  t q2;\n"
                                 "  cx q1, q2;\n"
                                 "  tdg q2;\n"
                                 "  h q2;\n"
                                 "}\n"},
        HelperDefinition{"xx_plus_yy", "gate xx_plus_yy(p0, p1) q0, q1 {\n"
                                       "  rz(p1) q0;\n"
                                       "  sdg q1;\n"
                                       "  s q0;\n"
                                       "  sx q1;\n"
                                       "  s q1;\n"
                                       "  cx q1, q0;\n"
                                       "  ry(-p0 / 2) q0;\n"
                                       "  ry(-p0 / 2) q1;\n"
                                       "  cx q1, q0;\n"
                                       "  sdg q0;\n"
                                       "  sdg q1;\n"
                                       "  rz(-p1) q0;\n"
                                       "  inv @ sx q1;\n"
                                       "  s q1;\n"
                                       "}\n"},
        HelperDefinition{"xx_minus_yy", "gate xx_minus_yy(p0, p1) q0, q1 {\n"
                                        "  sdg q0;\n"
                                        "  rz(-p1) q1;\n"
                                        "  sx q0;\n"
                                        "  s q1;\n"
                                        "  s q0;\n"
                                        "  cx q0, q1;\n"
                                        "  ry(p0 / 2) q0;\n"
                                        "  ry(-p0 / 2) q1;\n"
                                        "  cx q0, q1;\n"
                                        "  sdg q0;\n"
                                        "  sdg q1;\n"
                                        "  inv @ sx q0;\n"
                                        "  rz(p1) q1;\n"
                                        "  s q0;\n"
                                        "}\n"},
    };
    for (const auto& helper : helpers) {
      if (fixedHelpers.contains(helper.first)) {
        stream << helper.second << '\n';
      }
    }
  }
};

struct PrepareOpenQASMExport final
    : impl::PrepareOpenQASMExportBase<PrepareOpenQASMExport> {
  using PrepareOpenQASMExportBase::PrepareOpenQASMExportBase;

  void getDependentDialects(DialectRegistry& registry) const override {
    PrepareOpenQASMExportBase::getDependentDialects(registry);
    arith::registerValueBoundsOpInterfaceExternalModels(registry);
    memref::registerValueBoundsOpInterfaceExternalModels(registry);
    func::registerInlinerExtension(registry);
    LLVM::registerInlinerInterface(registry);
    // Promotion after inlining splits and promotes memory slots.
    memref::registerMemorySlotExternalModels(registry);
  }

protected:
  void runOnOperation() override {
    if (getOperation()
            .walk([](memref::CastOp cast) {
              if (!memref::CastOp::canFoldIntoConsumerOp(cast)) {
                std::ignore = fail(cast, "array casts that assert shape or "
                                         "layout are not supported");
                return WalkResult::interrupt();
              }
              return WalkResult::advance();
            })
            .wasInterrupted()) {
      signalPassFailure();
      return;
    }
    const auto attemptedInlining = inlineHelpers();
    if (failed(attemptedInlining) || failed(foldArrayViews())) {
      signalPassFailure();
      return;
    }
    if (!openqasm2 && *attemptedInlining) {
      // Inlined bodies can expose promotable classical storage.
      OpPassManager pipeline(ModuleOp::getOperationName());
      pipeline.addPass(mqt::createPromoteClassicalMemory());
      if (failed(runPipeline(pipeline, getOperation()))) {
        signalPassFailure();
      }
    }
  }

private:
  /// Inline called functions that cannot become an OpenQASM definition.
  /// Return whether the inliner ran.
  [[nodiscard]] FailureOr<bool> inlineHelpers() {
    auto moduleOp = getOperation();
    auto entry = mqt::getEntryPoint(moduleOp);
    if (!entry) {
      return false;
    }
    auto& callGraph = getAnalysis<CallGraph>();
    OpenQASMEmitter emitter(moduleOp, openqasm2);
    auto found = emitter.findExportFunctions(callGraph, entry);
    if (failed(found)) {
      return failure();
    }
    if (!found->needsInlining && !found->hasArrayParameters) {
      return false;
    }
    bool attempted = false;
    const InlinerConfig config;
    Inliner inliner(
        moduleOp, callGraph, *this, getAnalysisManager(),
        [](Pass& pass, OpPassManager& pipeline, Operation* operation) {
          return cast<PrepareOpenQASMExport>(pass).runPipeline(pipeline,
                                                               operation);
        },
        config,
        [&](const Inliner::ResolvedCall& call) {
          if (auto callee = found->retainedFunction(call.targetNode)) {
            Operation* site = call.call;
            auto direct = dyn_cast<func::CallOp>(site);
            if (!direct || emitter.canBorrowArrays(direct, callee)) {
              return false;
            }
          }
          attempted = true;
          return true;
        });
    if (failed(inliner.doInlining())) {
      return failure();
    }
    return attempted;
  }

  /// Rewrite array accesses through views to the underlying allocations.
  [[nodiscard]] LogicalResult foldArrayViews() {
    auto moduleOp = getOperation();
    const bool hasViews =
        moduleOp
            .walk([](Operation* op) {
              return isa<ViewLikeOpInterface, memref::DimOp, memref::RankOp>(op)
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted();
    if (!hasViews) {
      return success();
    }
    RewritePatternSet patterns(&getContext());
    memref::populateComposeSubViewPatterns(patterns, &getContext());
    memref::populateFoldMemRefAliasOpPatterns(patterns);
    if (failed(applyPatternsGreedily(moduleOp, std::move(patterns)))) {
      return moduleOp.emitError("array view folding did not converge");
    }
    // Lower the introduced affine index arithmetic like lower-affine, whose
    // vector patterns cannot apply here and whose dependencies load vector.
    RewritePatternSet lowering(&getContext());
    populateAffineToStdConversionPatterns(lowering);
    affine::populateAffineExpandIndexOpsPatterns(lowering);
    ConversionTarget target(getContext());
    target.addLegalDialect<arith::ArithDialect, memref::MemRefDialect,
                           scf::SCFDialect>();
    return applyPartialConversion(moduleOp, target, std::move(lowering));
  }
};

} // namespace

LogicalResult emitOpenQASM(ModuleOp moduleOp, ProgramFormat format,
                           llvm::raw_ostream& output) {
  if (format != ProgramFormat::OpenQASM2 &&
      format != ProgramFormat::OpenQASM3) {
    return moduleOp.emitError("expected an OpenQASM output format");
  }
  return OpenQASMEmitter(moduleOp, format == ProgramFormat::OpenQASM2)
      .emit(output);
}

FailureOr<std::string> emitOpenQASM(ModuleOp moduleOp, ProgramFormat format) {
  std::string source;
  llvm::raw_string_ostream stream(source);
  if (failed(emitOpenQASM(moduleOp, format, stream))) {
    return failure();
  }
  return source;
}

} // namespace mlir::qc
