/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QIR/Execution/JIT/IRRewriter.h"

#include "mqt/Dialect/QIR/QIRDefinitions.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Transforms/Utils/Local.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <system_error>
#include <unordered_map>
#include <vector>

using llvm::createStringError;
using llvm::Error;

namespace qir {

static constexpr llvm::StringLiteral TERMINAL_REGION_ERROR =
    "QIR state extraction requires irreversible operations to form a terminal "
    "region";

static bool isIrreversible(const llvm::CallBase& call) {
  const auto* callee = llvm::dyn_cast<llvm::Function>(
      call.getCalledOperand()->stripPointerCasts());
  return callee != nullptr && callee->hasFnAttribute(IRREVERSIBLE_ATTR);
}

/// Find the exit code on the unconditional path discarded by Base extraction.
static llvm::Expected<llvm::Value*>
terminalExitCode(llvm::CallInst& boundary,
                 const llvm::DominatorTree& dominators) {
  llvm::SmallPtrSet<llvm::BasicBlock*, 8> visited;
  auto* block = boundary.getParent();
  auto begin = boundary.getIterator();
  while (visited.insert(block).second) {
    for (auto it = begin; it != block->end(); ++it) {
      const auto* call = llvm::dyn_cast<llvm::CallBase>(&*it);
      const auto* callee =
          call == nullptr ? nullptr
                          : llvm::dyn_cast<llvm::Function>(
                                call->getCalledOperand()->stripPointerCasts());
      if (callee != nullptr &&
          callee->getName().starts_with("__quantum__qis__") &&
          !isIrreversible(*call)) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            TERMINAL_REGION_ERROR);
      }
    }
    auto* terminator = block->getTerminator();
    if (auto* ret = llvm::dyn_cast<llvm::ReturnInst>(terminator)) {
      auto* code = ret->getReturnValue();
      if (!dominators.dominates(code, &boundary)) {
        return createStringError(
            std::errc::invalid_argument,
            "QIR exit code depends on discarded instructions");
      }
      return code;
    }
    const auto* branch = llvm::dyn_cast<llvm::UncondBrInst>(terminator);
    if (branch == nullptr) {
      break;
    }
    block = branch->getSuccessor();
    begin = block->begin();
  }
  return createStringError(std::make_error_code(std::errc::invalid_argument),
                           TERMINAL_REGION_ERROR);
}

static Error validateAdaptiveStateExtraction(llvm::Function& entryPoint) {
  llvm::SmallPtrSet<llvm::Function*, 8> visited;
  llvm::SmallVector<llvm::Function*> pending{&entryPoint};
  while (!pending.empty()) {
    auto* function = pending.pop_back_val();
    if (!visited.insert(function).second) {
      continue;
    }
    for (auto& block : *function) {
      for (auto& instruction : block) {
        const auto* call = llvm::dyn_cast<llvm::CallBase>(&instruction);
        if (call == nullptr) {
          continue;
        }
        auto* callee = llvm::dyn_cast<llvm::Function>(
            call->getCalledOperand()->stripPointerCasts());
        if (!llvm::isa<llvm::CallInst>(call) || callee == nullptr ||
            callee == &entryPoint) {
          return createStringError(
              std::make_error_code(std::errc::invalid_argument),
              "Adaptive QIR state extraction requires direct calls without "
              "entry-point recursion");
        }
        if (!callee->isDeclaration()) {
          pending.push_back(callee);
          continue;
        }
        const auto name = callee->getName();
        const bool readsForComputation =
            name == "__quantum__rt__read_result" &&
            !std::ranges::all_of(call->users(), [](const auto* user) {
              const auto* output = llvm::dyn_cast<llvm::CallInst>(user);
              return output != nullptr &&
                     output->getCalledFunction() != nullptr &&
                     output->getCalledFunction()->isDeclaration() &&
                     output->getCalledFunction()->getName() ==
                         "__quantum__rt__bool_record_output";
            });
        if (readsForComputation || name == "__quantum__qis__reset__body" ||
            (isIrreversible(*call) && name != "__quantum__qis__mz__body")) {
          return createStringError(
              std::make_error_code(std::errc::invalid_argument),
              "Adaptive QIR state extraction does not support "
              "measurement-dependent computation or resets");
        }
        if (!callee->isIntrinsic() && !name.starts_with("__quantum__")) {
          return createStringError(
              std::make_error_code(std::errc::invalid_argument),
              "Adaptive QIR state extraction cannot "
              "prove external call effects");
        }
        if (name == "__quantum__rt__initialize" &&
            &instruction != &entryPoint.getEntryBlock().front()) {
          return createStringError(
              std::make_error_code(std::errc::invalid_argument),
              "Adaptive QIR state extraction requires initialization at entry");
        }
      }
    }
  }
  return Error::success();
}

llvm::Expected<bool> prepareForStateExtraction(llvm::Function& entryPoint) {
  if (!entryPoint.getReturnType()->isIntegerTy(64) || !entryPoint.arg_empty()) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "QIR state extraction requires an i64() entry point");
  }

  const auto profile = entryPoint.getFnAttribute(QIR_PROFILES_ATTR);
  if (profile.isStringAttribute() &&
      profile.getValueAsString().compare(ADAPTIVE_PROFILE) == 0) {
    if (auto error = validateAdaptiveStateExtraction(entryPoint)) {
      return error;
    }
    return false;
  }
  if (!profile.isStringAttribute() ||
      profile.getValueAsString().compare(BASE_PROFILE) != 0) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "QIR state extraction requires a Base or Adaptive Profile entry point");
  }

  llvm::SmallVector<llvm::CallInst*> irreversibleCalls;
  for (auto& block : entryPoint) {
    for (auto& instruction : block) {
      auto* call = llvm::dyn_cast<llvm::CallBase>(&instruction);
      if (call == nullptr) {
        continue;
      }
      const auto* callee = llvm::dyn_cast<llvm::Function>(
          call->getCalledOperand()->stripPointerCasts());
      if (!llvm::isa<llvm::CallInst>(call) || callee == nullptr ||
          !callee->isDeclaration()) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "QIR state extraction requires direct calls to declared functions");
      }
      if (isIrreversible(*call)) {
        irreversibleCalls.emplace_back(llvm::cast<llvm::CallInst>(call));
      }
    }
  }
  if (irreversibleCalls.empty()) {
    return false;
  }

  const llvm::DominatorTree dominators(entryPoint);
  auto* boundary = irreversibleCalls.front();
  // An all-dominating call replaces any candidate that cannot dominate it.
  for (auto* call : irreversibleCalls) {
    if (boundary != call && !dominators.dominates(boundary, call)) {
      boundary = call;
    }
  }
  for (auto* call : irreversibleCalls) {
    if (boundary != call && !dominators.dominates(boundary, call)) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          TERMINAL_REGION_ERROR.str());
    }
  }

  auto code = terminalExitCode(*boundary, dominators);
  if (!code) {
    return code.takeError();
  }
  auto* prefix = boundary->getParent();
  prefix->splitBasicBlock(boundary, "state-extraction.discarded");
  auto* oldTerminator = prefix->getTerminator();
  llvm::IRBuilder<> builder(oldTerminator);
  builder.CreateRet(*code);
  oldTerminator->eraseFromParent();
  llvm::removeUnreachableBlocks(entryPoint);
  return true;
}

static std::optional<uintptr_t> staticResourceId(const llvm::Value* value) {
  if (llvm::isa<llvm::ConstantPointerNull>(value)) {
    return 0;
  }
  const auto* cast = llvm::dyn_cast<llvm::ConstantExpr>(value);
  if (cast == nullptr || cast->getOpcode() != llvm::Instruction::IntToPtr) {
    return std::nullopt;
  }
  const auto* id = llvm::dyn_cast<llvm::ConstantInt>(cast->getOperand(0));
  if (id == nullptr ||
      id->getValue().getActiveBits() > std::numeric_limits<uintptr_t>::digits) {
    return std::nullopt;
  }
  return static_cast<uintptr_t>(id->getZExtValue());
}

static bool isQISGateName(llvm::StringRef name) {
  return llvm::StringSwitch<bool>(name)
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  .Case("__quantum__qis__" #NAME "__" #SUFFIX, true)                           \
      .Case("__quantum__qis__c" #NAME "__" #SUFFIX, true)                      \
      .Case("__quantum__qis__cc" #NAME "__" #SUFFIX, true)
#include "mqt/Conversion/GateTable.def"
      .Case("__quantum__qis__gphase__body", true)
      .Case("__quantum__qis__cnot__body", true)
      .Default(false);
}

static bool isStaticGate(const llvm::CallInst& call, llvm::StringRef name) {
  return isQISGateName(name) &&
         std::ranges::all_of(call.args(), [](const llvm::Value* arg) {
           if (const auto* fp = llvm::dyn_cast<llvm::ConstantFP>(arg)) {
             return fp->getValueAPF().isFinite();
           }
           return staticResourceId(arg).has_value();
         });
}

std::optional<std::vector<uintptr_t>>
getStaticSamplingOutputs(const llvm::Function& entryPoint) {
  const auto profile = entryPoint.getFnAttribute(QIR_PROFILES_ATTR);
  if (entryPoint.isDeclaration() || !profile.isStringAttribute() ||
      (profile.getValueAsString().compare(BASE_PROFILE) != 0 &&
       profile.getValueAsString().compare(ADAPTIVE_PROFILE) != 0)) {
    return std::nullopt;
  }
  std::unordered_map<uintptr_t, uintptr_t> results;
  std::vector<uintptr_t> outputs;
  llvm::SmallPtrSet<const llvm::BasicBlock*, 4> visited;
  const auto* block = &entryPoint.getEntryBlock();
  bool terminal = false;
  bool started = false;
  while (visited.insert(block).second) {
    for (const auto& instruction : *block) {
      if (const auto* ret = llvm::dyn_cast<llvm::ReturnInst>(&instruction)) {
        const auto* code =
            llvm::dyn_cast_or_null<llvm::ConstantInt>(ret->getReturnValue());
        if (code != nullptr && code->isZero()) {
          return outputs;
        }
        return std::nullopt;
      }
      if (llvm::isa<llvm::UncondBrInst>(instruction)) {
        break;
      }
      const auto* call = llvm::dyn_cast<llvm::CallInst>(&instruction);
      const auto* callee =
          call == nullptr ? nullptr : call->getCalledFunction();
      if (callee == nullptr || !callee->isDeclaration()) {
        return std::nullopt;
      }
      const auto name = callee->getName();
      if (name == "__quantum__rt__initialize" && !started &&
          call->arg_size() == 1 &&
          llvm::isa<llvm::ConstantPointerNull>(call->getArgOperand(0))) {
        started = true;
        continue;
      }
      started = true;
      if (!terminal && isStaticGate(*call, name)) {
        continue;
      }
      if (name == "__quantum__qis__mz__body" && call->arg_size() == 2) {
        const auto qubit = staticResourceId(call->getArgOperand(0));
        const auto result = staticResourceId(call->getArgOperand(1));
        if (!qubit || !result) {
          return std::nullopt;
        }
        terminal = true;
        results[*result] = *qubit;
        continue;
      }
      if (name == "__quantum__rt__result_record_output" &&
          call->arg_size() == 2) {
        const auto result = staticResourceId(call->getArgOperand(0));
        if (!result) {
          return std::nullopt;
        }
        const auto it = results.find(*result);
        if (it == results.end()) {
          return std::nullopt;
        }
        terminal = true;
        outputs.emplace_back(it->second);
        continue;
      }
      if ((name == "__quantum__rt__tuple_record_output" ||
           name == "__quantum__rt__array_record_output" ||
           name == "__quantum__rt__int_record_output" ||
           name == "__quantum__rt__double_record_output") &&
          call->arg_size() == 2 &&
          (llvm::isa<llvm::ConstantInt>(call->getArgOperand(0)) ||
           llvm::isa<llvm::ConstantFP>(call->getArgOperand(0)))) {
        terminal = true;
        continue;
      }
      return std::nullopt;
    }
    const auto* branch =
        llvm::dyn_cast<llvm::UncondBrInst>(block->getTerminator());
    if (branch == nullptr) {
      return std::nullopt;
    }
    block = branch->getSuccessor();
  }
  return std::nullopt;
}

static bool isReplayMemory(const llvm::Value* pointer, bool writable = false) {
  const auto* object = llvm::getUnderlyingObject(pointer);
  if (llvm::isa<llvm::AllocaInst>(object)) {
    return true;
  }
  const auto* global = llvm::dyn_cast<llvm::GlobalVariable>(object);
  return !writable && global != nullptr && global->isConstant() &&
         !global->isDeclaration();
}

static bool isReplayCall(const llvm::CallInst& call) {
  const auto* callee = call.getCalledFunction();
  if (callee == nullptr || !callee->isDeclaration()) {
    return false;
  }
  if (const auto* memory = llvm::dyn_cast<llvm::MemIntrinsic>(&call)) {
    if (memory->isVolatile() || !isReplayMemory(memory->getDest(), true)) {
      return false;
    }
    const auto* transfer = llvm::dyn_cast<llvm::MemTransferInst>(memory);
    return transfer == nullptr || isReplayMemory(transfer->getSource());
  }
  if (callee->isIntrinsic()) {
    const auto id = callee->getIntrinsicID();
    if (id == llvm::Intrinsic::lifetime_start ||
        id == llvm::Intrinsic::lifetime_end) {
      return true;
    }
    return !llvm::Intrinsic::isTargetIntrinsic(id) &&
           !call.getType()->isPtrOrPtrVectorTy() &&
           std::ranges::none_of(call.args(),
                                [](const llvm::Value* arg) {
                                  return arg->getType()->isPtrOrPtrVectorTy();
                                }) &&
           call.doesNotAccessMemory() &&
           llvm::isSafeToSpeculativelyExecute(&call);
  }
  const auto name = callee->getName();
  if (isQISGateName(name)) {
    return true;
  }
  if (name == "__quantum__rt__initialize") {
    return &call == &call.getFunction()->getEntryBlock().front();
  }
  const auto localOrNull = [](const llvm::Value* pointer) {
    return llvm::isa<llvm::ConstantPointerNull>(pointer) ||
           isReplayMemory(pointer, true);
  };
  if (name == "__quantum__rt__qubit_allocate" ||
      name == "__quantum__rt__result_allocate") {
    return localOrNull(call.getArgOperand(0));
  }
  if (name == "__quantum__rt__qubit_array_allocate" ||
      name == "__quantum__rt__result_array_allocate") {
    return isReplayMemory(call.getArgOperand(1), true) &&
           localOrNull(call.getArgOperand(2));
  }
  if (name == "__quantum__rt__qubit_array_release" ||
      name == "__quantum__rt__result_array_release" ||
      name == "__quantum__rt__result_array_record_output") {
    return isReplayMemory(call.getArgOperand(1));
  }
  return llvm::StringSwitch<bool>(name)
      .Cases(
          {
              "__quantum__qis__mz__body",
              "__quantum__qis__reset__body",
              "__quantum__rt__qubit_release",
              "__quantum__rt__result_release",
              "__quantum__rt__read_result",
              "__quantum__rt__write_result",
              "__quantum__rt__result_record_output",
              "__quantum__rt__bool_record_output",
              "__quantum__rt__int_record_output",
              "__quantum__rt__double_record_output",
              "__quantum__rt__tuple_record_output",
              "__quantum__rt__array_record_output",
          },
          true)
      .Default(false);
}

using ReplayInstructions = llvm::SmallPtrSetImpl<const llvm::Instruction*>;

static llvm::StringRef nativeCallName(const llvm::Value& value) {
  const auto* call = llvm::dyn_cast<llvm::CallInst>(&value);
  const auto* callee = call == nullptr ? nullptr : call->getCalledFunction();
  return callee != nullptr && callee->isDeclaration() &&
                 !call->hasOperandBundles()
             ? callee->getName()
             : llvm::StringRef{};
}

static std::optional<unsigned> controlledParameters(llvm::StringRef name,
                                                    bool tuple) {
  return llvm::StringSwitch<std::optional<unsigned>>(name)
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  .Case("__quantum__qis__" #NAME "__" #CTL_SUFFIX,                             \
        tuple == ((TARGETS) != 1 || (PARAMS) != 0)                             \
            ? std::optional<unsigned>(PARAMS)                                  \
            : std::nullopt)
#include "mqt/Conversion/GateTable.def"
      .Default(std::nullopt);
}

// Offsets of the two address forms accepted by the control-buffer proof.
static std::optional<uint64_t> controlField(const llvm::Instruction& address,
                                            const llvm::CallInst& buffer,
                                            bool array) {
  using namespace llvm::PatternMatch;
  if (array) {
    uint64_t index = 0;
    if (nativeCallName(address) == "__quantum__rt__array_get_element_ptr_1d" &&
        match(llvm::cast<llvm::CallInst>(address).getArgOperand(1),
              m_ConstantInt(index))) {
      return index;
    }
    return std::nullopt;
  }
  int64_t offset = 0;
  if ((&address == &buffer || llvm::isa<llvm::GetElementPtrInst>(address)) &&
      llvm::GetPointerBaseWithConstantOffset(
          &address, offset, buffer.getModule()->getDataLayout()) == &buffer &&
      offset >= 0 && static_cast<uint64_t>(offset) % sizeof(void*) == 0) {
    return static_cast<uint64_t>(offset) / sizeof(void*);
  }
  return std::nullopt;
}

// Both layouts consist of native pointer-sized fields on the replay path:
// an array of qubits, or a tuple of doubles followed by qubits. The only
// reader is the gate. Every other use is a bounded write or the final release.
static bool recordControlBuffer(const llvm::CallInst& buffer,
                                const llvm::CallInst& gate, bool array,
                                unsigned parameters,
                                ReplayInstructions& local) {
  using namespace llvm::PatternMatch;
  uint64_t count = 0;
  if (buffer.getParent() != gate.getParent() ||
      !match(buffer.getArgOperand(array ? 1 : 0), m_ConstantInt(count)) ||
      (array &&
       !match(buffer.getArgOperand(0), m_SpecificInt(sizeof(void*))))) {
    return false;
  }
  if (!array && count % sizeof(void*) != 0) {
    return false;
  }
  const auto extent = array ? count : count / sizeof(void*);
  const auto* pointer = llvm::PointerType::get(gate.getContext(), 0);
  const llvm::CallInst* release = nullptr;
  unsigned writes = 0;
  for (const auto& use : buffer.uses()) {
    if (&use == &gate.getArgOperandUse(array ? 0 : 1)) {
      continue;
    }
    const auto* instruction = llvm::dyn_cast<llvm::Instruction>(use.getUser());
    if (instruction == nullptr ||
        instruction->getParent() != gate.getParent()) {
      return false;
    }
    if (const auto name = nativeCallName(*instruction);
        name == (array ? "__quantum__rt__array_update_reference_count"
                       : "__quantum__rt__tuple_update_reference_count")) {
      const auto* call = llvm::cast<llvm::CallInst>(instruction);
      if (release != nullptr || !gate.comesBefore(call) ||
          !match(call->getArgOperand(1), m_AllOnes())) {
        return false;
      }
      release = call;
      continue;
    }
    const auto* store = llvm::dyn_cast<llvm::StoreInst>(instruction);
    const auto* address = store != nullptr ? &buffer : instruction;
    if (store == nullptr && address->hasOneUse()) {
      store = llvm::dyn_cast<llvm::StoreInst>(*address->user_begin());
    }
    // Exclude even a store to itself. It writes the buffer's address into
    // an ABI field that the controlled gate can subsequently read.
    if (store == nullptr || !store->isSimple() ||
        store->getPointerOperand() != address ||
        store->getValueOperand() == address ||
        store->getParent() != gate.getParent() || !store->comesBefore(&gate)) {
      return false;
    }
    const auto field = controlField(*address, buffer, array);
    const auto* type = store->getValueOperand()->getType();
    if (!field || *field >= extent ||
        (*field < parameters ? !type->isDoubleTy() : type != pointer)) {
      return false;
    }
    ++writes;
    local.insert(instruction);
    local.insert(store);
  }
  if (release == nullptr || extent > writes) {
    return false;
  }
  local.insert(&buffer);
  local.insert(release);
  return true;
}

static bool recordLocalControl(const llvm::CallInst& allocation,
                               ReplayInstructions& local) {
  const auto name = nativeCallName(allocation);
  const bool array = name == "__quantum__rt__array_create_1d";
  const auto& module = *allocation.getModule();
  if ((!array && name != "__quantum__rt__tuple_create") ||
      !module.getModuleInlineAsm().empty() || sizeof(void*) != sizeof(double) ||
      module.getDataLayout().getPointerSize() != sizeof(void*)) {
    return false;
  }
  for (const auto* user : allocation.users()) {
    const auto* gate = llvm::dyn_cast<llvm::CallInst>(user);
    if (gate == nullptr || gate->arg_size() != 2) {
      continue;
    }
    const auto* controls = gate->getArgOperand(0);
    const auto* target = gate->getArgOperand(1);
    const bool tuple = nativeCallName(*target) == "__quantum__rt__tuple_create";
    const auto parameters = controlledParameters(nativeCallName(*gate), tuple);
    if (!parameters || (array ? controls : target) != &allocation ||
        nativeCallName(*controls) != "__quantum__rt__array_create_1d") {
      continue;
    }
    if (!recordControlBuffer(llvm::cast<llvm::CallInst>(*controls), *gate, true,
                             0, local) ||
        (tuple && !recordControlBuffer(llvm::cast<llvm::CallInst>(*target),
                                       *gate, false, *parameters, local))) {
      return false;
    }
    local.insert(gate);
    return true;
  }
  return false;
}

// Deferring a release or measurement across later gates can grow a DD
// exponentially. Require terminal readout on every possible execution path.
static bool hasTerminalReadout(const llvm::Function& entryPoint) {
  llvm::SmallPtrSet<const llvm::BasicBlock*, 8> quantumBlocks;
  llvm::SmallSetVector<const llvm::BasicBlock*, 8> afterReadout;
  for (const auto& block : entryPoint) {
    bool beganReadout = false;
    for (const auto& instruction : block) {
      const auto* call = llvm::dyn_cast<llvm::CallInst>(&instruction);
      if (call == nullptr) {
        continue;
      }
      const auto name = nativeCallName(*call);
      // A recoverable allocation failure releases the qubits allocated so far.
      if (name.empty() ||
          (name == "__quantum__rt__qubit_array_allocate" &&
           !llvm::isa<llvm::ConstantPointerNull>(call->getArgOperand(2)))) {
        return false;
      }
      if (name == "__quantum__qis__mz__body" ||
          name == "__quantum__rt__qubit_release" ||
          name == "__quantum__rt__qubit_array_release") {
        beganReadout = true;
      } else if (name.starts_with("__quantum__qis__") ||
                 name == "__quantum__rt__qubit_allocate" ||
                 name == "__quantum__rt__qubit_array_allocate") {
        if (beganReadout) {
          return false;
        }
        quantumBlocks.insert(&block);
      }
    }
    if (beganReadout) {
      afterReadout.insert_range(llvm::successors(&block));
    }
  }
  for (size_t i = 0; i < afterReadout.size(); ++i) {
    const auto* block = afterReadout[i];
    if (quantumBlocks.contains(block)) {
      return false;
    }
    afterReadout.insert_range(llvm::successors(block));
  }
  return true;
}

BranchSampling classifyBranchSampling(const llvm::Function& entryPoint) {
  const auto& module = *entryPoint.getParent();
  if (entryPoint.isDeclaration() || !entryPoint.arg_empty() ||
      module.getNamedGlobal("llvm.global_ctors") != nullptr ||
      module.getNamedGlobal("llvm.global_dtors") != nullptr ||
      !module.aliases().empty() || !module.ifuncs().empty() ||
      !std::ranges::all_of(module.globals(), [](const auto& global) {
        return global.isConstant() && !global.isDeclaration();
      })) {
    return BranchSampling::PerShot;
  }
  llvm::SmallPtrSet<const llvm::Instruction*, 16> local;
  bool collapsesDuringExecution = false;
  for (const auto& block : entryPoint) {
    for (const auto& instruction : block) {
      if (local.contains(&instruction)) {
        continue;
      }
      if (const auto* call = llvm::dyn_cast<llvm::CallInst>(&instruction)) {
        if (isReplayCall(*call)) {
          const auto name = call->getCalledFunction()->getName();
          collapsesDuringExecution |= name == "__quantum__rt__read_result" ||
                                      name == "__quantum__qis__reset__body";
        } else if (!recordLocalControl(*call, local)) {
          return BranchSampling::PerShot;
        }
      } else if (const auto* load =
                     llvm::dyn_cast<llvm::LoadInst>(&instruction)) {
        if (!load->isSimple() || !isReplayMemory(load->getPointerOperand())) {
          return BranchSampling::PerShot;
        }
      } else if (const auto* store =
                     llvm::dyn_cast<llvm::StoreInst>(&instruction)) {
        if (!store->isSimple() ||
            !isReplayMemory(store->getPointerOperand(), true)) {
          return BranchSampling::PerShot;
        }
      } else if (llvm::isa<llvm::CallBase, llvm::PtrToIntInst,
                           llvm::IntToPtrInst, llvm::FreezeInst>(instruction) ||
                 (llvm::isa<llvm::CmpInst>(instruction) &&
                  instruction.getOperand(0)->getType()->isPtrOrPtrVectorTy()) ||
                 (instruction.isTerminator() &&
                  !llvm::isa<llvm::UncondBrInst, llvm::CondBrInst,
                             llvm::SwitchInst, llvm::ReturnInst>(
                      instruction)) ||
                 (!llvm::isa<llvm::AllocaInst, llvm::ReturnInst>(instruction) &&
                  (instruction.mayReadOrWriteMemory() ||
                   instruction.mayHaveSideEffects()))) {
        return BranchSampling::PerShot;
      }
    }
  }
  if (collapsesDuringExecution) {
    return local.empty() ? BranchSampling::Grouped
                         : BranchSampling::GroupedWithControls;
  }
  return local.empty() || hasTerminalReadout(entryPoint)
             ? BranchSampling::TerminalTrial
             : BranchSampling::PerShot;
}

} // namespace qir
