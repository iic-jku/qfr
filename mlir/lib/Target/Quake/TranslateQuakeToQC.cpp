/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/Quake/TranslateQuakeToQC.h"

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace mlir {

static StringRef quakeType(Type type) {
  auto opaque = dyn_cast<OpaqueType>(type);
  return opaque && opaque.getDialectNamespace().getValue() == "quake"
             ? opaque.getTypeData()
             : StringRef{};
}

static std::optional<size_t> width(Type type) {
  StringRef name = quakeType(type);
  if (name == "ref") {
    return 1;
  }
  size_t size = 0;
  if (name.consume_front("veq<") && name.consume_back(">") &&
      !name.getAsInteger(10, size) && size != 0 &&
      size <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return size;
  }
  return std::nullopt;
}

static std::optional<size_t> referenceIndex(Operation& op) {
  auto rawIndex = op.getAttrOfType<IntegerAttr>("rawIndex");
  if (!rawIndex || !rawIndex.getType().isInteger(64)) {
    return std::nullopt;
  }
  if (op.getNumOperands() == 2 && rawIndex.getValue().isAllOnes()) {
    auto index = op.getOperand(1).getDefiningOp<arith::ConstantOp>();
    rawIndex = index ? dyn_cast<IntegerAttr>(index.getValue()) : IntegerAttr{};
  } else if (op.getNumOperands() != 1) {
    return std::nullopt;
  }
  if (!rawIndex || rawIndex.getValue().isNegative() ||
      rawIndex.getValue().getActiveBits() >
          std::numeric_limits<size_t>::digits) {
    return std::nullopt;
  }
  return rawIndex.getValue().getZExtValue();
}

static const qc::StandardGateDescriptor* lookupQuakeGate(StringRef name) {
  using Gate = qc::StandardGate;
  const auto gate = llvm::StringSwitch<std::optional<Gate>>(name)
                        .Case("h", Gate::H)
                        .Case("phase", Gate::GPhase)
                        .Case("phased_rx", Gate::R)
                        .Case("r1", Gate::P)
                        .Case("rx", Gate::RX)
                        .Case("ry", Gate::RY)
                        .Case("rz", Gate::RZ)
                        .Case("s", Gate::S)
                        .Case("swap", Gate::SWAP)
                        .Case("t", Gate::T)
                        .Case("u2", Gate::U2)
                        .Case("u3", Gate::U)
                        .Case("x", Gate::X)
                        .Case("y", Gate::Y)
                        .Case("z", Gate::Z)
                        .Default(std::nullopt);
  return gate ? &qc::getStandardGateDescriptor(*gate) : nullptr;
}

namespace {
class QuakeImporter {
public:
  explicit QuakeImporter(MLIRContext* context) : builder_(context) {
    context->loadDialect<arith::ArithDialect, func::FuncDialect>();
    builder_.initialize();
  }

  FailureOr<OwningOpRef<ModuleOp>> run(func::FuncOp entry) {
    for (auto& op : entry.front()) {
      if (failed(translate(op))) {
        return failure();
      }
    }
    if (measurementCount_ == 0) {
      return entry.emitOpError("requires at least one terminal measurement");
    }
    if (auto names = entry->getAttr("output_names")) {
      if (failed(selectCombinedOutputs(entry, dyn_cast<StringAttr>(names)))) {
        return failure();
      }
    }
    auto result =
        builder_.allocClassicalBitRegister(measurementCount_, "result");
    // Defer measurements past operations on disjoint qubits so the exported
    // circuit has terminal readout. CUDA-Q orders the results by allocation.
    int64_t column = 0;
    for (const auto& site : sites_) {
      if (site.measured) {
        builder_.storeClassicalBit(builder_.measure(site.qubit), result,
                                   column++);
      }
    }
    for (const auto& site : sites_) {
      if (site.qubit) {
        qc::DeallocOp::create(builder_, site.qubit);
      }
    }
    return builder_.finalize({result});
  }

private:
  // Index references by allocation order so aliases share liveness and readout.
  using Indices = SmallVector<size_t>;

  struct Site {
    Value qubit;
    bool measured = false;
    bool released = false;
  };

  // combine-measurements widens mz to the whole register and records the
  // original [result, [qubit, name]] pairs in a single JSON output map.
  LogicalResult selectCombinedOutputs(func::FuncOp entry, StringAttr names) {
    auto json = llvm::json::parse(names ? names.getValue() : StringRef{});
    if (!json) {
      return entry.emitOpError("invalid output_names: ")
             << llvm::toString(json.takeError());
    }
    const auto* maps = json->getAsArray();
    const auto* outputs = maps != nullptr && maps->size() == 1
                              ? maps->front().getAsArray()
                              : nullptr;
    if (outputs == nullptr || outputs->empty()) {
      return entry.emitOpError("expected one nonempty output_names map");
    }
    llvm::SmallDenseSet<size_t> selected;
    for (auto [ordinal, item] : llvm::enumerate(*outputs)) {
      const auto* pair = item.getAsArray();
      const auto* info = pair != nullptr && pair->size() == 2
                             ? (*pair)[1].getAsArray()
                             : nullptr;
      auto index = info != nullptr && info->size() == 2
                       ? info->front().getAsUINT64()
                       : std::nullopt;
      if (!index || *index >= sites_.size() || !sites_[*index].measured ||
          !selected.insert(*index).second ||
          pair->front().getAsUINT64() != ordinal || !(*info)[1].getAsString()) {
        return entry.emitOpError(
            "invalid combined measurement in output_names");
      }
    }
    for (auto [i, site] : llvm::enumerate(sites_)) {
      if (!selected.contains(i)) {
        site.measured = false;
      }
    }
    measurementCount_ = static_cast<int64_t>(outputs->size());
    return success();
  }

  FailureOr<ArrayRef<size_t>> sites(Operation& op, ValueRange values,
                                    Indices& combined) {
    for (auto value : values) {
      auto it = references_.find(value);
      if (it == references_.end() ||
          (hasDeallocated_ && llvm::any_of(it->second, [&](size_t i) {
             return sites_[i].released;
           }))) {
        return op.emitOpError(
            "requires live, statically known qubit references");
      }
      if (values.size() == 1) {
        return it->second;
      }
      llvm::append_range(combined, it->second);
    }
    return ArrayRef<size_t>(combined);
  }

  LogicalResult translate(Operation& op) {
    const auto name = op.getName().getStringRef();
    if (isa<arith::ConstantOp, func::ReturnOp>(op)) {
      return success();
    }
    if (name == "cc.if" || name == "cc.loop" || name == "cc.scope") {
      return op.emitOpError("retained CUDA-Q control flow is unsupported");
    }
    if (op.getNumRegions() != 0 || !name.starts_with("quake.")) {
      return op.emitOpError(
          "unsupported operation in specialized Quake kernel");
    }
    if (name == "quake.alloca" && op.getNumOperands() == 0 &&
        op.getNumResults() == 1) {
      if (auto count = width(op.getResult(0).getType())) {
        MutableArrayRef refs(referenceStorage_.Allocate<size_t>(*count),
                             *count);
        sites_.reserve(sites_.size() + *count);
        for (auto& index : refs) {
          index = sites_.size();
          sites_.push_back({qc::AllocOp::create(builder_).getResult()});
        }
        references_.try_emplace(op.getResult(0), refs);
        return success();
      }
    } else if (name == "quake.extract_ref" && op.getNumOperands() >= 1 &&
               op.getNumResults() == 1 &&
               quakeType(op.getResult(0).getType()) == "ref") {
      auto refs = references_.find(op.getOperand(0));
      auto index = referenceIndex(op);
      if (refs != references_.end() && index && *index < refs->second.size()) {
        const auto site = refs->second[*index];
        if (!sites_[site].released) {
          references_.try_emplace(op.getResult(0),
                                  refs->second.slice(*index, 1));
          return success();
        }
      }
    } else if ((name == "quake.relax_size" || name == "quake.concat") &&
               op.getNumResults() == 1) {
      Indices combined;
      auto refs = sites(op, op.getOperands(), combined);
      if (failed(refs)) {
        return failure();
      }
      auto resultWidth = width(op.getResult(0).getType());
      if (!refs->empty() &&
          ((name == "quake.relax_size" && op.getNumOperands() == 1 &&
            quakeType(op.getResult(0).getType()) == "veq<?>") ||
           (name == "quake.concat" && resultWidth &&
            *resultWidth == refs->size()))) {
        if (op.getNumOperands() > 1) {
          *refs = refs->copy(referenceStorage_);
        }
        references_.try_emplace(op.getResult(0), *refs);
        return success();
      }
    } else if (name == "quake.dealloc" || name == "quake.evince" ||
               name == "quake.mz" || name == "quake.mx" || name == "quake.my" ||
               name == "quake.reset") {
      return translateEffect(op, name);
    } else {
      return translateGate(op, name.drop_front(6));
    }
    return op.emitOpError("malformed specialized Quake operation");
  }

  LogicalResult translateEffect(Operation& op, StringRef name) {
    Indices combined;
    auto refs = sites(op, op.getOperands(), combined);
    if (failed(refs)) {
      return failure();
    }
    if (refs->empty()) {
      return op.emitOpError("requires at least one qubit reference");
    }
    if (name == "quake.evince") {
      if (op.getNumResults() == 0 && measurementCount_ != 0 &&
          op.getAttrOfType<UnitAttr>("compilerGenerated")) {
        return success();
      }
    } else if (name == "quake.dealloc" && op.getNumResults() == 0 &&
               op.getNumOperands() == 1) {
      for (auto index : *refs) {
        auto& site = sites_[index];
        if (std::exchange(site.released, true)) {
          return op.emitOpError("deallocates a qubit more than once");
        }
        // Keep measured qubits live until deferred readout at the end.
        if (!site.measured) {
          qc::DeallocOp::create(builder_, std::exchange(site.qubit, Value{}));
        }
      }
      hasDeallocated_ = true;
      return success();
    } else if (name == "quake.reset" && op.getNumResults() == 0) {
      for (auto index : *refs) {
        if (sites_[index].measured) {
          return op.emitOpError("resets a measured qubit");
        }
        builder_.reset(sites_[index].qubit);
      }
      return success();
    } else if ((name == "quake.mz" || name == "quake.mx" ||
                name == "quake.my") &&
               op.getNumResults() == 1 && op.getResult(0).use_empty()) {
      for (auto index : *refs) {
        auto& site = sites_[index];
        if (site.measured) {
          return op.emitOpError("repeated qubit measurements are unsupported");
        }
        if (name == "quake.my") {
          builder_.sdg(site.qubit);
        }
        if (name != "quake.mz") {
          builder_.h(site.qubit);
        }
        site.measured = true;
        ++measurementCount_;
      }
      return success();
    }
    return op.emitOpError("requires terminal, reference-form Quake effects");
  }

  LogicalResult translateGate(Operation& op, StringRef name) {
    auto segments = op.getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    if (!segments || segments.size() != 3 || op.getNumResults() != 0) {
      return op.emitOpError("requires a reference-form Quake gate");
    }
    const auto sizes = segments.asArrayRef();
    if (llvm::any_of(sizes, [](int32_t n) { return n < 0; }) ||
        std::accumulate(sizes.begin(), sizes.end(), int64_t{0}) !=
            op.getNumOperands()) {
      return op.emitOpError("invalid gate operand segments");
    }
    const auto* gate = lookupQuakeGate(name);
    if (gate == nullptr || std::cmp_not_equal(gate->parameterCount, sizes[0])) {
      return op.emitOpError("unsupported Quake gate");
    }
    const bool phase = gate->gate == qc::StandardGate::GPhase;
    SmallVector<Value> parameters;
    for (auto value : op.getOperands().take_front(sizes[0])) {
      auto type = value.getType();
      auto constant = mqt::valueToDouble(value);
      if ((!type.isF64() && !type.isF32()) || !constant ||
          !std::isfinite(*constant)) {
        return op.emitOpError("requires finite constant gate parameters");
      }
      parameters.push_back(builder_.floatConstant(*constant));
    }
    Indices combinedControls, combinedTargets;
    auto controls =
        sites(op, op.getOperands().slice(sizes[0], sizes[1]), combinedControls);
    auto targets =
        sites(op, op.getOperands().take_back(sizes[2]), combinedTargets);
    if (failed(controls) || failed(targets)) {
      return failure();
    }
    llvm::SmallDenseSet<size_t> distinct;
    for (auto index : llvm::concat<const size_t>(*controls, *targets)) {
      if (!distinct.insert(index).second) {
        return op.emitOpError("aliases a gate control or target");
      }
      if (sites_[index].measured) {
        return op.emitOpError("acts on a measured qubit");
      }
    }
    const auto targetCount = phase ? 1 : gate->targetCount;
    const bool broadcast = !phase && targetCount == 1;
    if (targets->size() != targetCount && (!broadcast || targets->empty())) {
      return op.emitOpError("wrong number of gate targets");
    }
    auto adjoint = op.getAttr("is_adj");
    auto mask = op.getAttr("negated_qubit_controls");
    auto negative = dyn_cast_or_null<DenseBoolArrayAttr>(mask);
    if ((adjoint && !isa<UnitAttr>(adjoint)) ||
        (mask && (!negative || negative.size() != sizes[1] ||
                  static_cast<size_t>(sizes[1]) != controls->size()))) {
      return op.emitOpError("invalid Quake gate modifier");
    }
    SmallVector<Value> openControls, controlValues;
    for (auto [i, index] : llvm::enumerate(*controls)) {
      auto qubit = sites_[index].qubit;
      controlValues.push_back(qubit);
      if (negative && negative[i]) {
        openControls.push_back(qubit);
      }
    }
    // Quake phase is exp(iθ) times the identity on its target. QC gphase
    // represents that scalar directly, including inside a control region.
    SmallVector<Value> targetValues;
    if (!phase) {
      targetValues = llvm::map_to_vector(
          *targets, [&](size_t index) { return sites_[index].qubit; });
    }
    builder_.withGateModifiers(
        controlValues, targetValues, openControls, static_cast<bool>(adjoint),
        [&](ValueRange qubits) {
          const auto emit = [&](ValueRange operands) {
            std::ignore = qc::emitStandardGate(
                builder_, builder_.getLoc(), gate->gate, parameters, operands);
          };
          if (broadcast) {
            llvm::for_each(qubits, [&](Value qubit) { emit(qubit); });
          } else {
            emit(qubits);
          }
        });
    return success();
  }

  qc::QCProgramBuilder builder_;
  llvm::BumpPtrAllocator referenceStorage_;
  DenseMap<Value, ArrayRef<size_t>> references_;
  SmallVector<Site> sites_;
  bool hasDeallocated_ = false;
  int64_t measurementCount_ = 0;
};

} // namespace

static OwningOpRef<ModuleOp> translateModule(ModuleOp sourceModule,
                                             MLIRContext* targetContext) {
  func::FuncOp entry;
  for (auto function : sourceModule.getOps<func::FuncOp>()) {
    if (!function->hasAttr("cudaq-entrypoint")) {
      continue;
    }
    if (entry) {
      function.emitOpError("expected exactly one CUDA-Q entry point");
      return {};
    }
    entry = function;
  }
  if (!entry || !entry.getBody().hasOneBlock() ||
      llvm::any_of(entry.getArguments(),
                   [](Value argument) { return !argument.use_empty(); }) ||
      !entry.getResultTypes().empty() ||
      entry->hasAttr("mapping_reorder_idx")) {
    sourceModule.emitError(
        "expected one specialized, unmapped, void CUDA-Q entry point");
    return {};
  }
  auto converted = QuakeImporter(targetContext).run(entry);
  return succeeded(converted) ? std::move(*converted) : OwningOpRef<ModuleOp>{};
}

OwningOpRef<ModuleOp> qc::translateQuakeToQC(llvm::SourceMgr& sourceMgr,
                                             MLIRContext* context) {
  MLIRContext sourceContext(MLIRContext::Threading::DISABLED);
  sourceContext.loadDialect<arith::ArithDialect, func::FuncDialect>();
  sourceContext.allowUnregisteredDialects();
  std::string message;
  llvm::raw_string_ostream stream(message);
  const SourceMgrDiagnosticHandler diagnostics(sourceMgr, &sourceContext,
                                               stream);
  auto sourceModule =
      parseSourceFile<ModuleOp>(sourceMgr, ParserConfig(&sourceContext));
  if (sourceModule) {
    if (auto result = translateModule(*sourceModule, context)) {
      return result;
    }
  }
  emitError(UnknownLoc::get(context)) << message;
  return {};
}

} // namespace mlir
