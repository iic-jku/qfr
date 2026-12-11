/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <iterator>

using namespace mlir;
using namespace mlir::qco;

ArrayRef<Value> TensorLifetimeAnalysis::getContinuations(OpOperand& use) {
  auto* op = use.getOwner();
  const size_t stride = 1 + op->getNumRegions();
  auto [it, inserted] = continuations_.try_emplace(op);
  auto& next = it->second;
  if (inserted) {
    next.resize(stride * op->getNumOperands());
    const auto isTensor = [](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      return type && isa<qco::QubitType>(type.getElementType());
    };
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto arguments = getQuantumArgumentIndices(call.getOperandTypes());
      if (call.getNumResults() >= arguments.size() &&
          SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr())) {
        for (auto [index, result] : llvm::zip_equal(
                 arguments, call.getResults().take_back(arguments.size()))) {
          if (call.getOperand(index).getType() == result.getType()) {
            next[index] = result;
          }
        }
      }
    } else {
      const auto record = [&](size_t column, ValueRange values) {
        auto inputs =
            llvm::make_filter_range(op->getOpOperands(), [&](OpOperand& input) {
              return isTensor(input.get());
            });
        for (auto [input, value] :
             llvm::zip(inputs, llvm::make_filter_range(values, isTensor))) {
          next[input.getOperandNumber() * stride + column] = value;
        }
      };
      record(0, op->getResults());
      for (auto [index, region] : llvm::enumerate(op->getRegions())) {
        record(index + 1, region.getArguments());
      }
    }
  }
  // The row stays valid when the map grows: each operation owns its storage.
  return ArrayRef(next).slice(use.getOperandNumber() * stride, stride);
}

bool TensorLifetimeAnalysis::isComplete(Value tensor, unsigned depth) {
  // Bound recursive stack use at nesting depth 64.
  if (depth >= 64) {
    return false;
  }
  unsigned extracted = 0;
  while (tensor.hasOneUse()) {
    auto& use = *tensor.use_begin();
    auto* user = use.getOwner();
    if (auto extract = dyn_cast<qtensor::ExtractOp>(user)) {
      ++extracted;
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(user)) {
      if (extracted == 0) {
        return false;
      }
      --extracted;
      tensor = insert.getResult();
    } else if (isa<scf::ForOp, scf::WhileOp, qco::IfOp, qco::IndexSwitchOp,
                   func::CallOp>(user)) {
      if (extracted != 0) {
        return false;
      }
      const auto next = getContinuations(use);
      if (!next.front() ||
          !llvm::all_of(next.drop_front(), [&](Value argument) {
            return argument && isComplete(argument, depth + 1);
          })) {
        return false;
      }
      tensor = next.front();
    } else {
      return isa<qtensor::DeallocOp, qco::YieldOp, scf::YieldOp,
                 scf::ConditionOp, func::ReturnOp>(user) &&
             extracted == 0;
    }
  }
  return false;
}

[[nodiscard]] static LogicalResult
analyzeWires(Operation* root, DenseMap<Value, Value>& origins,
             DenseMap<Value, Value>* successors = nullptr) {
  struct ExtractedSlots {
    llvm::SmallDenseSet<int64_t, 4> constants;
    llvm::SmallDenseSet<Value, 4> dynamicValues;
  };
  DenseMap<Value, ExtractedSlots> extractedSlots;
  const auto origin = [&](Value value) {
    auto known = origins.lookup(value);
    return known ? known : value;
  };
  const auto record = [&](Value input, Value output, bool continues = true) {
    origins[output] = origin(input);
    if (successors != nullptr && continues) {
      (*successors)[input] = output;
    }
  };
  const auto quantum = [](ValueRange values) {
    SmallVector<Value> result;
    llvm::copy_if(values, std::back_inserter(result), [](Value value) {
      return isLinearQubitType(value.getType());
    });
    return result;
  };
  const auto corresponds = [&](ValueRange inputs, ValueRange outputs) {
    auto quantumInputs = quantum(inputs);
    auto quantumOutputs = quantum(outputs);
    if (quantumInputs.size() != quantumOutputs.size()) {
      return false;
    }
    return llvm::all_of(llvm::zip_equal(quantumInputs, quantumOutputs),
                        [&](auto pair) {
                          auto [input, output] = pair;
                          return input.getType() == output.getType() &&
                                 origin(input) == origin(output);
                        });
  };
  const auto tie = [&](ValueRange inputs, ValueRange outputs) {
    auto quantumInputs = quantum(inputs);
    auto quantumOutputs = quantum(outputs);
    if (quantumInputs.size() != quantumOutputs.size()) {
      return;
    }
    for (auto [input, output] :
         llvm::zip_equal(quantumInputs, quantumOutputs)) {
      record(input, output);
    }
  };
  const auto tieWires = [&](WireOpInterface wires) {
    for (auto [input, output] :
         llvm::zip_equal(wires.getInputQubits(), wires.getOutputQubits())) {
      record(input, output);
    }
  };
  auto result = root->walk([&](Operation* op, const WalkStage& stage) {
    // A register crosses a call or structured region boundary as a whole.
    // Check before visiting the regions, while the caller's slot state is live.
    if (stage.isBeforeAllRegions() && !extractedSlots.empty() &&
        isa<func::CallOp, func::ReturnOp, qco::IfOp, qco::IndexSwitchOp,
            qco::YieldOp, scf::ForOp, scf::WhileOp, scf::YieldOp,
            scf::ConditionOp>(op)) {
      for (Value operand : op->getOperands()) {
        if (!isa<RankedTensorType>(operand.getType())) {
          continue;
        }
        if (extractedSlots.contains(origin(operand))) {
          op->emitOpError("must restore all extracted slots before passing "
                          "a register across a function or region boundary");
          return WalkResult::interrupt();
        }
      }
    }
    if (auto wires = dyn_cast<WireOpInterface>(op);
        wires && (op->getNumRegions() == 0 || isa<UnitaryOpInterface>(op))) {
      tieWires(wires);
      return WalkResult::skip();
    }
    if (!stage.isAfterAllRegions()) {
      return WalkResult::advance();
    }
    bool positional = true;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      positional = corresponds(loop.getRegionIterArgs(),
                               loop.getBody()->getTerminator()->getOperands());
      tie(loop.getInitArgs(), loop.getResults());
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      positional =
          corresponds(loop.getBeforeArguments(),
                      loop.getConditionOp().getArgs()) &&
          corresponds(loop.getAfterArguments(), loop.getYieldOp().getResults());
      tie(loop.getInits(), loop.getResults());
    } else if (isa<qco::IfOp, qco::IndexSwitchOp>(op)) {
      for (auto& region : op->getRegions()) {
        positional &=
            region.hasOneBlock() &&
            corresponds(region.front().getArguments(),
                        region.front().getTerminator()->getOperands());
      }
      tieWires(cast<WireOpInterface>(op));
    } else if (auto function = dyn_cast<func::FuncOp>(op)) {
      auto arguments = getQuantumArgumentIndices(function.getArgumentTypes());
      if (arguments.empty()) {
        return WalkResult::advance();
      }
      if (function.getNumResults() < arguments.size() ||
          !llvm::all_of(
              llvm::zip_equal(arguments, function.getResultTypes().take_back(
                                             arguments.size())),
              [&](auto pair) {
                auto [argument, type] = pair;
                return function.getArgumentTypes()[argument] == type;
              })) {
        function.emitOpError(
            "must return one trailing quantum value for each quantum argument");
        return WalkResult::interrupt();
      }
      if (function.isDeclaration()) {
        return WalkResult::advance();
      }
      if (!function.getBody().hasOneBlock()) {
        function.emitOpError(
            "with quantum arguments must have one outer block");
        return WalkResult::interrupt();
      }
      auto returned =
          dyn_cast<func::ReturnOp>(function.getBody().front().back());
      if (!returned ||
          !corresponds(function.getArguments(),
                       returned.getOperands().take_back(arguments.size()))) {
        function.emitOpError("must return its quantum arguments positionally");
        return WalkResult::interrupt();
      }
    } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      auto tensor = origin(extract.getTensor());
      // Graph regions need not place definitions before uses.
      if (mayHaveSSADominance(*extract->getParentRegion())) {
        auto& slots = extractedSlots[tensor];
        const auto index = getConstantIntValue(extract.getIndex());
        const bool inserted =
            index ? slots.constants.insert(*index).second
                  : slots.dynamicValues.insert(extract.getIndex()).second;
        if (!inserted) {
          extract.emitOpError("cannot extract a register slot that is already "
                              "extracted");
          return WalkResult::interrupt();
        }
      }
      record(extract.getTensor(), extract.getOutTensor());
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      auto extract =
          origin(insert.getScalar()).getDefiningOp<qtensor::ExtractOp>();
      auto tensor = origin(insert.getDest());
      if (extract && mayHaveSSADominance(*insert->getParentRegion()) &&
          origin(extract.getTensor()) == tensor) {
        const auto source = getConstantIntValue(extract.getIndex());
        const auto dest = getConstantIntValue(insert.getIndex());
        auto it = extractedSlots.find(tensor);
        // Unknown index equality is a program precondition.
        if (it != extractedSlots.end() &&
            (!source || !dest || *source == *dest)) {
          auto& slots = it->second;
          if (source) {
            slots.constants.erase(*source);
          } else {
            slots.dynamicValues.erase(extract.getIndex());
          }
          if (slots.constants.empty() && slots.dynamicValues.empty()) {
            extractedSlots.erase(it);
          }
        }
      }
      record(insert.getDest(), insert.getResult());
    } else if (auto dealloc = dyn_cast<qtensor::DeallocOp>(op)) {
      // The tensor can end before the qubits extracted from it.
      extractedSlots.erase(origin(dealloc.getTensor()));
    } else if (auto call = dyn_cast<func::CallOp>(op)) {
      auto arguments = getQuantumArgumentIndices(call.getOperandTypes());
      const bool complete =
          successors == nullptr ||
          getQuantumArgumentIndices(call.getResultTypes()).size() ==
              arguments.size();
      if (call.getNumResults() >= arguments.size()) {
        for (auto [argument, result] : llvm::zip_equal(
                 arguments, call.getResults().take_back(arguments.size()))) {
          auto input = call.getOperand(argument);
          if (result.getType() == input.getType()) {
            record(input, result, complete);
          }
        }
      }
    }
    if (!positional) {
      op->emitOpError("requires positional quantum state "
                      "correspondence through region terminators");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}

LogicalResult mlir::qco::collectWireOrigins(Operation* root,
                                            DenseMap<Value, Value>& origins) {
  return analyzeWires(root, origins);
}

namespace {
struct AllocationWires {
  DenseMap<Value, Value> origins;
  DenseMap<Value, Value> successors;
};
} // namespace

/// Find the end of a linear allocation's same-block lifetime.
[[nodiscard]] static Operation* findReleaseInBlock(Value created,
                                                   const AllocationWires& wires,
                                                   Value owningTensor = {}) {
  auto value = created;
  while (value && value.hasOneUse()) {
    auto* user = *value.user_begin();
    if (user->getBlock() != created.getParentBlock()) {
      return nullptr;
    }
    if (isa<qco::SinkOp, qtensor::DeallocOp>(user)) {
      return user;
    }
    if (auto insert = dyn_cast<qtensor::InsertOp>(user);
        insert && value == insert.getScalar()) {
      auto tensor = wires.origins.lookup(insert.getDest());
      return owningTensor &&
                     (tensor ? tensor : insert.getDest()) == owningTensor
                 ? user
                 : nullptr;
    }
    // Extraction splits ownership. Its scalar must be released separately or
    // restored to this tensor. Scalar paths cannot extract again.
    if (auto extract = dyn_cast<qtensor::ExtractOp>(user);
        extract &&
        findReleaseInBlock(extract.getResult(), wires, created) == nullptr) {
      return nullptr;
    }
    value = wires.successors.lookup(value);
  }
  return nullptr;
}

LogicalResult mlir::qco::verifyScopedAllocations(func::FuncOp function,
                                                 Block* programEntry) {
  SmallVector<Operation*> allocations;
  function.walk<WalkOrder::PreOrder>([&](Operation* operation) {
    if (isa<ModuleOp>(operation)) {
      return WalkResult::skip();
    }
    if (isa<AllocOp, qtensor::AllocOp>(operation) &&
        operation->getBlock() != programEntry) {
      allocations.push_back(operation);
    }
    return WalkResult::advance();
  });
  if (allocations.empty()) {
    return success();
  }

  const auto emitLifetimeError = [](Operation* allocation) {
    return allocation->emitOpError(
        "dynamic quantum allocations outside the entry block of the "
        "'mqt.entry_point' function must be released in the block that "
        "allocates them");
  };
  AllocationWires wires;
  // Entry-point attributes are verified before sibling bodies. Verify
  // operation structure before using the positional wire analysis.
  for (auto& block : function.getBody()) {
    for (auto& operation : block) {
      if (failed(verify(&operation)) ||
          failed(analyzeWires(&operation, wires.origins, &wires.successors))) {
        return failure();
      }
    }
  }

  for (auto* allocation : allocations) {
    if (findReleaseInBlock(allocation->getResult(0), wires) == nullptr) {
      return emitLifetimeError(allocation);
    }
  }
  return success();
}

LogicalResult mlir::qco::collectScopedQubitReleases(
    func::FuncOp function,
    SmallVectorImpl<std::pair<AllocOp, SinkOp>>& scopes) {
  if (function.isDeclaration()) {
    return success();
  }
  AllocationWires wires;
  if (failed(analyzeWires(function, wires.origins, &wires.successors))) {
    return failure();
  }
  for (auto alloc : function.getBody().front().getOps<AllocOp>()) {
    if (auto sink = dyn_cast_or_null<SinkOp>(
            findReleaseInBlock(alloc.getResult(), wires))) {
      scopes.emplace_back(alloc, sink);
    }
  }
  return success();
}

[[nodiscard]] static LogicalResult verifyLinearValue(Value value) {
  if (!isLinearQubitType(value.getType()) || value.hasOneUse()) {
    return success();
  }
  return emitError(value.getLoc())
         << "expected linear QCO value to have exactly one use, but found "
         << value.getNumUses();
}

LogicalResult mlir::qco::verifyLinearity(Operation* root) {
  DenseMap<Value, Value> origins;
  return verifyLinearity(root, origins);
}

LogicalResult mlir::qco::verifyLinearity(Operation* root,
                                         DenseMap<Value, Value>& origins) {
  origins.clear();
  const bool verifyPlacement = isa<ModuleOp>(root);
  llvm::SmallDenseMap<Block*, DenseSet<uint64_t>, 1> staticIndices;
  bool needsWireChecks = false;
  const auto walkResult = root->walk([&](Operation* op) {
    if (!needsWireChecks) {
      if (auto function = dyn_cast<func::FuncOp>(op)) {
        needsWireChecks =
            !getQuantumArgumentIndices(function.getArgumentTypes()).empty();
      } else {
        needsWireChecks = isa<qtensor::ExtractOp, qtensor::InsertOp>(op) ||
                          (op->getNumRegions() != 0 &&
                           !isa<ModuleOp, UnitaryOpInterface>(op));
      }
    }
    if (auto staticOp = dyn_cast<StaticOp>(op)) {
      // Each nested program has its own entry block and physical sites.
      auto* block = verifyPlacement ? staticOp->getBlock() : nullptr;
      auto& indices = staticIndices[block];
      if (block && indices.empty() &&
          (!block->isEntryBlock() ||
           !mqt::isEntryPoint(block->getParentOp()))) {
        staticOp.emitOpError("expected static qubits in the entry block of the "
                             "'mqt.entry_point' function");
        return WalkResult::interrupt();
      }
      if (!indices.insert(staticOp.getIndex()).second) {
        staticOp.emitError()
            << "expected each static qubit index to identify one linear "
               "value, but found duplicate index "
            << staticOp.getIndex();
        return WalkResult::interrupt();
      }
    }
    for (auto result : op->getResults()) {
      if (failed(verifyLinearValue(result))) {
        return WalkResult::interrupt();
      }
    }
    for (Region& region : op->getRegions()) {
      for (Block& block : region) {
        for (auto argument : block.getArguments()) {
          if (failed(verifyLinearValue(argument))) {
            return WalkResult::interrupt();
          }
        }
      }
    }
    return WalkResult::advance();
  });
  if (walkResult.wasInterrupted()) {
    return failure();
  }
  // Flat owned circuits without register accesses have no wire checks.
  if (!needsWireChecks) {
    return success();
  }
  return collectWireOrigins(root, origins);
}
