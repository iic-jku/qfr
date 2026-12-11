/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QIR/Execution/JIT/Session.h"

#include "mqt/Compiler/NativeGates.h"
#include "mqt/Dialect/QIR/Execution/JIT/IRRewriter.h"
#include "mqt/Dialect/QIR/Execution/Runtime/QIR.h"
#include "mqt/Dialect/QIR/Execution/Runtime/Runtime.h"
#include "mqt/Dialect/QIR/QIRDefinitions.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/ExecutionEngine/JITEventListener.h"
#include "llvm/ExecutionEngine/JITSymbol.h"
#include "llvm/ExecutionEngine/Orc/AbsoluteSymbols.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/CoreContainers.h"
#include "llvm/ExecutionEngine/Orc/Debugging/DebuggerSupport.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Scalar/MemCpyOptimizer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

#define DEBUG_TYPE "mqt-core-qir-jit"

namespace qir {

static auto isEntryPoint(const llvm::Function& function) -> bool {
  return function.hasFnAttribute(ENTRY_POINT_ATTR);
}

static Error validateNativeABI(llvm::CallingConv::ID convention,
                               llvm::AttributeList attributes,
                               const llvm::Twine& description) {
  if (convention != llvm::CallingConv::C) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        (description + " must use the C calling convention").str());
  }
  for (const auto index : attributes.indexes()) {
    if (index == llvm::AttributeList::FunctionIndex) {
      continue;
    }
    const auto attributeSet = attributes.getAttributes(index);
    for (const auto kind : {
             llvm::Attribute::StructRet,
             llvm::Attribute::ByVal,
             llvm::Attribute::InAlloca,
             llvm::Attribute::InReg,
             llvm::Attribute::StackAlignment,
             llvm::Attribute::SwiftSelf,
             llvm::Attribute::SwiftAsync,
             llvm::Attribute::SwiftError,
             llvm::Attribute::Preallocated,
             llvm::Attribute::ByRef,
             llvm::Attribute::Nest,
         }) {
      if (attributeSet.hasAttribute(kind)) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            (description + " has unsupported ABI attribute " +
             attributeSet.getAttribute(kind).getAsString())
                .str());
      }
    }
  }
  return Error::success();
}

static auto selectEntryPoint(llvm::Module& module)
    -> Expected<llvm::Function*> {
  llvm::Function* selected = nullptr;
  for (auto& function : module) {
    if (!function.isDeclaration() && isEntryPoint(function)) {
      if (selected != nullptr) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "Multiple QIR entry points were found");
      }
      selected = &function;
    }
  }
  if (selected == nullptr) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "No QIR entry point was found");
  }
  auto& entryPoint = *selected;
  if (auto error = validateNativeABI(
          entryPoint.getCallingConv(), entryPoint.getAttributes(),
          "QIR entry point '" + entryPoint.getName() + "'")) {
    return error;
  }
  const auto* type = entryPoint.getFunctionType();
  if (type->isVarArg() || type->getNumParams() != 0 ||
      !type->getReturnType()->isIntegerTy(64)) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        llvm::formatv(
            "QIR entry point '{0}' must have type i64 (), but has type {1}",
            entryPoint.getName(), *type)
            .str());
  }
  return &entryPoint;
}

static auto readOutputSchema(const llvm::Function& entryPoint)
    -> Runtime::OutputSchema {
  if (const auto attr = entryPoint.getFnAttribute(OUTPUT_LABELING_SCHEMA_ATTR);
      attr.isValid() && attr.getValueAsString().compare(ORDERED_SCHEMA) == 0) {
    return Runtime::OutputSchema::Ordered;
  }
  return Runtime::OutputSchema::Labeled;
}

static int mingwNoopMain() {
  // Cygwin and MinGW insert calls from the main function to the runtime
  // function __main. The __main function is responsible for setting up main's
  // environment (e.g. running static constructors), however this is not needed
  // when running under lli: the executor process will have run non-JIT ctors,
  // and ORC will take care of running JIT'd ctors. To avoid a missing symbol
  // error we just implement __main as a no-op.
  return 0;
}

// Try to enable debugger support for the given instance.
// This always returns success, but prints a warning if it's not able to enable
// debugger support.
static Error tryEnableDebugSupport(llvm::orc::LLJIT& jit) {
  if (auto err = enableDebuggerSupport(jit)) {
    [[maybe_unused]] const std::string errMsg = toString(std::move(err));
    LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE ": " << errMsg << "\n");
  }
  return Error::success();
}

namespace {

enum class AbiType : uint8_t { Void, Pointer, I1, I32, I64, F64 };

struct RuntimeSymbol {
  AbiType result{};
  std::vector<AbiType> parameters;
  void* address{};
};

using RuntimeRegistry = std::unordered_map<std::string, RuntimeSymbol>;

} // namespace

static auto abiTypeName(const AbiType type) -> std::string_view {
  switch (type) {
  case AbiType::Void:
    return "void";
  case AbiType::Pointer:
    return "ptr";
  case AbiType::I1:
    return "i1";
  case AbiType::I32:
    return "i32";
  case AbiType::I64:
    return "i64";
  case AbiType::F64:
    return "double";
  }
  llvm_unreachable("unknown QIR ABI type");
}

static auto matches(const llvm::Type* actual, const AbiType expected) -> bool {
  switch (expected) {
  case AbiType::Void:
    return actual->isVoidTy();
  case AbiType::Pointer:
    return actual->isPointerTy();
  case AbiType::I1:
    return actual->isIntegerTy(1);
  case AbiType::I32:
    return actual->isIntegerTy(32);
  case AbiType::I64:
    return actual->isIntegerTy(64);
  case AbiType::F64:
    return actual->isDoubleTy();
  }
  llvm_unreachable("unknown QIR ABI type");
}

static auto matches(const llvm::FunctionType& actual,
                    const RuntimeSymbol& expected) -> bool {
  if (actual.isVarArg() || !matches(actual.getReturnType(), expected.result) ||
      actual.getNumParams() != expected.parameters.size()) {
    return false;
  }
  return std::ranges::equal(actual.params(), expected.parameters,
                            [](const llvm::Type* type, const AbiType abiType) {
                              return matches(type, abiType);
                            });
}

static auto describe(const RuntimeSymbol& symbol) -> std::string {
  std::string descriptionStorage;
  llvm::raw_string_ostream description(descriptionStorage);
  description << abiTypeName(symbol.result) << " (";
  for (std::size_t i = 0; i < symbol.parameters.size(); ++i) {
    if (i != 0) {
      description << ", ";
    }
    description << abiTypeName(symbol.parameters[i]);
  }
  description << ")";
  return descriptionStorage;
}

template <typename Function>
static auto addSymbol(RuntimeRegistry& registry, const std::string_view name,
                      const AbiType result,
                      std::initializer_list<AbiType> parameters,
                      Function* function) -> void {
  registry.insert_or_assign(std::string(name),
                            RuntimeSymbol{
                                .result = result,
                                .parameters = parameters,
                                .address = reinterpret_cast<void*>(function),
                            });
}

template <typename Function>
static auto addGate(RuntimeRegistry& registry, const std::string_view name,
                    const std::size_t targetCount,
                    const std::size_t parameterCount,
                    const std::size_t controlCount, Function* function)
    -> void {
  std::vector<AbiType> parameters(parameterCount, AbiType::F64);
  parameters.insert(parameters.end(), controlCount + targetCount,
                    AbiType::Pointer);
  registry.insert_or_assign(std::string(name),
                            RuntimeSymbol{
                                .result = AbiType::Void,
                                .parameters = std::move(parameters),
                                .address = reinterpret_cast<void*>(function),
                            });
}

static auto createRuntimeRegistry() -> RuntimeRegistry {
  RuntimeRegistry registry;

#define MQT_QIR_ADD_GATE(NAME, SUFFIX, CTL_SUFFIX, TARGETS, PARAMS)            \
  addGate(registry, "__quantum__qis__" #NAME "__" #SUFFIX, TARGETS, PARAMS, 0, \
          &__quantum__qis__##NAME##__##SUFFIX);                                \
  addGate(registry, "__quantum__qis__c" #NAME "__" #SUFFIX, TARGETS, PARAMS,   \
          1, &__quantum__qis__c##NAME##__##SUFFIX);                            \
  addGate(registry, "__quantum__qis__cc" #NAME "__" #SUFFIX, TARGETS, PARAMS,  \
          2, &__quantum__qis__cc##NAME##__##SUFFIX);                           \
  addSymbol(registry, "__quantum__qis__" #NAME "__" #CTL_SUFFIX,               \
            AbiType::Void, {AbiType::Pointer, AbiType::Pointer},               \
            &__quantum__qis__##NAME##__##CTL_SUFFIX);
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  MQT_QIR_ADD_GATE(NAME, SUFFIX, CTL_SUFFIX, TARGETS, PARAMS)
#include "mqt/Conversion/GateTable.def"
#undef MQT_QIR_ADD_GATE

  addSymbol(registry, "__quantum__qis__gphase__body", AbiType::Void,
            {AbiType::F64}, &__quantum__qis__gphase__body);
  addSymbol(registry, "__quantum__qis__cnot__body", AbiType::Void,
            {AbiType::Pointer, AbiType::Pointer}, &__quantum__qis__cnot__body);
  addSymbol(registry, "__quantum__qis__mz__body", AbiType::Void,
            {AbiType::Pointer, AbiType::Pointer}, &__quantum__qis__mz__body);
  addSymbol(registry, "__quantum__qis__reset__body", AbiType::Void,
            {AbiType::Pointer}, &__quantum__qis__reset__body);
  addSymbol(registry, "__quantum__rt__array_create_1d", AbiType::Pointer,
            {AbiType::I32, AbiType::I64}, &__quantum__rt__array_create_1d);
  addSymbol(registry, "__quantum__rt__array_get_size_1d", AbiType::I64,
            {AbiType::Pointer}, &__quantum__rt__array_get_size_1d);
  addSymbol(registry, "__quantum__rt__array_get_element_ptr_1d",
            AbiType::Pointer, {AbiType::Pointer, AbiType::I64},
            &__quantum__rt__array_get_element_ptr_1d);
  addSymbol(registry, "__quantum__rt__array_update_reference_count",
            AbiType::Void, {AbiType::Pointer, AbiType::I32},
            &__quantum__rt__array_update_reference_count);
  addSymbol(registry, "__quantum__rt__tuple_create", AbiType::Pointer,
            {AbiType::I64}, &__quantum__rt__tuple_create);
  addSymbol(registry, "__quantum__rt__tuple_update_reference_count",
            AbiType::Void, {AbiType::Pointer, AbiType::I32},
            &__quantum__rt__tuple_update_reference_count);
  addSymbol(registry, "__quantum__rt__qubit_allocate", AbiType::Pointer,
            {AbiType::Pointer}, &__quantum__rt__qubit_allocate);
  addSymbol(registry, "__quantum__rt__qubit_release", AbiType::Void,
            {AbiType::Pointer}, &__quantum__rt__qubit_release);
  addSymbol(registry, "__quantum__rt__qubit_array_allocate", AbiType::Void,
            {AbiType::I64, AbiType::Pointer, AbiType::Pointer},
            &__quantum__rt__qubit_array_allocate);
  addSymbol(registry, "__quantum__rt__qubit_array_release", AbiType::Void,
            {AbiType::I64, AbiType::Pointer},
            &__quantum__rt__qubit_array_release);
  addSymbol(registry, "__quantum__rt__result_allocate", AbiType::Pointer,
            {AbiType::Pointer}, &__quantum__rt__result_allocate);
  addSymbol(registry, "__quantum__rt__result_release", AbiType::Void,
            {AbiType::Pointer}, &__quantum__rt__result_release);
  addSymbol(registry, "__quantum__rt__result_array_allocate", AbiType::Void,
            {AbiType::I64, AbiType::Pointer, AbiType::Pointer},
            &__quantum__rt__result_array_allocate);
  addSymbol(registry, "__quantum__rt__result_array_release", AbiType::Void,
            {AbiType::I64, AbiType::Pointer},
            &__quantum__rt__result_array_release);

  addSymbol(registry, "__quantum__rt__initialize", AbiType::Void,
            {AbiType::Pointer}, &__quantum__rt__initialize);
  addSymbol(registry, "__quantum__rt__read_result", AbiType::I1,
            {AbiType::Pointer}, &__quantum__rt__read_result);
  // QIR i1 arguments can leave the other bits of the argument byte undefined.
  // Decode the low bit before passing a native C++ bool to the runtime.
  addSymbol(
      registry, "__quantum__rt__write_result", AbiType::Void,
      {AbiType::I1, AbiType::Pointer}, +[](uint8_t bits, Result* result) {
        __quantum__rt__write_result((bits & 1U) != 0, result);
      });
  addSymbol(registry, "__quantum__rt__result_record_output", AbiType::Void,
            {AbiType::Pointer, AbiType::Pointer},
            &__quantum__rt__result_record_output);
  addSymbol(
      registry, "__quantum__rt__bool_record_output", AbiType::Void,
      {AbiType::I1, AbiType::Pointer}, +[](uint8_t bits, const char* label) {
        __quantum__rt__bool_record_output((bits & 1U) != 0, label);
      });
  addSymbol(registry, "__quantum__rt__int_record_output", AbiType::Void,
            {AbiType::I64, AbiType::Pointer},
            &__quantum__rt__int_record_output);
  addSymbol(registry, "__quantum__rt__double_record_output", AbiType::Void,
            {AbiType::F64, AbiType::Pointer},
            &__quantum__rt__double_record_output);
  addSymbol(registry, "__quantum__rt__tuple_record_output", AbiType::Void,
            {AbiType::I64, AbiType::Pointer},
            &__quantum__rt__tuple_record_output);
  addSymbol(registry, "__quantum__rt__array_record_output", AbiType::Void,
            {AbiType::I64, AbiType::Pointer},
            &__quantum__rt__array_record_output);
  addSymbol(registry, "__quantum__rt__result_array_record_output",
            AbiType::Void, {AbiType::I64, AbiType::Pointer, AbiType::Pointer},
            &__quantum__rt__result_array_record_output);
  return registry;
}

static auto selectRuntimeSymbols(const llvm::Module& module)
    -> Expected<std::vector<std::pair<std::string, void*>>> {
  static const auto REGISTRY = createRuntimeRegistry();
  std::vector<std::pair<std::string, void*>> selected;
  for (const auto& function : module) {
    if (!function.isDeclaration() || function.use_empty() ||
        !function.getName().starts_with("__quantum__")) {
      continue;
    }
    const auto it = REGISTRY.find(function.getName().str());
    if (it == REGISTRY.end()) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Unsupported QIR runtime declaration '" + function.getName().str() +
              "'");
    }
    if (auto error = validateNativeABI(
            function.getCallingConv(), function.getAttributes(),
            "QIR runtime declaration '" + function.getName() + "'")) {
      return error;
    }
    const auto& symbol = it->second;
    if (!matches(*function.getFunctionType(), symbol)) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          llvm::formatv(
              "QIR declaration '{0}' has unsupported type {1}; expected {2}",
              function.getName(), *function.getFunctionType(), describe(symbol))
              .str());
    }
    selected.emplace_back(function.getName().str(), symbol.address);
  }
  for (const auto& function : module) {
    for (const auto& instruction : llvm::instructions(function)) {
      const auto* call = llvm::dyn_cast<llvm::CallBase>(&instruction);
      if (call == nullptr) {
        continue;
      }
      const auto* callee = llvm::dyn_cast<llvm::Function>(
          call->getCalledOperand()->stripPointerCastsAndAliases());
      if (callee == nullptr || !callee->isDeclaration() ||
          !callee->getName().starts_with("__quantum__")) {
        continue;
      }
      if (auto error = validateNativeABI(
              call->getCallingConv(), call->getAttributes(),
              "QIR runtime call to '" + callee->getName() + "'")) {
        return error;
      }
      if (call->getFunctionType() != callee->getFunctionType()) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "QIR runtime call to '" + callee->getName().str() +
                "' must match its declaration");
      }
    }
  }
  return selected;
}

Expected<llvm::orc::ThreadSafeModule>
JitSession::loadModuleFromMemory(const llvm::StringRef irBytes,
                                 const llvm::StringRef bufferName) {
  llvm::orc::ThreadSafeContext context{std::make_unique<llvm::LLVMContext>()};
  llvm::SMDiagnostic err;
  auto buffer = llvm::MemoryBuffer::getMemBufferCopy(irBytes, bufferName);
  auto m = context.withContextDo([&](llvm::LLVMContext* ctx) {
    return parseIR(buffer->getMemBufferRef(), err, *ctx);
  });
  if (!m) {
    std::string message;
    llvm::raw_string_ostream stream(message);
    err.print(DEBUG_TYPE, stream);
    return llvm::make_error<llvm::StringError>(std::move(message),
                                               llvm::inconvertibleErrorCode());
  }
  return llvm::orc::ThreadSafeModule(std::move(m), std::move(context));
}

JitSession::JitSession(Execution execution, std::optional<uint64_t> randomSeed,
                       llvm::raw_ostream* output)
    : runtime_(std::make_unique<Runtime>(randomSeed)), execution_(execution) {
  if (output != nullptr) {
    runtime_->setOstream(*output);
  } else {
    runtime_->disableOutput();
  }
}

Expected<std::unique_ptr<JitSession>>
JitSession::create(llvm::StringRef irBytes, llvm::StringRef bufferName,
                   Execution execution, std::optional<uint64_t> randomSeed,
                   llvm::raw_ostream* output, std::optional<size_t> maxQubits) {
  return create(irBytes, bufferName, execution, randomSeed, output, maxQubits,
                {});
}

Expected<std::unique_ptr<JitSession>>
JitSession::create(llvm::StringRef irBytes, llvm::StringRef bufferName,
                   Execution execution, std::optional<uint64_t> randomSeed,
                   llvm::raw_ostream* output, std::optional<size_t> maxQubits,
                   llvm::StringRef expectedProfile) {
  auto loadedModule = loadModuleFromMemory(irBytes, bufferName);
  if (!loadedModule) {
    return loadedModule.takeError();
  }
  auto session = std::unique_ptr<JitSession>(
      new JitSession(execution, randomSeed, output));
  if (maxQubits) {
    session->runtime_->maxQubits_ =
        std::min(*maxQubits, dd::Package::MAX_POSSIBLE_QUBITS);
  }
  if (auto error = session->initialize(std::move(*loadedModule), execution,
                                       expectedProfile)) {
    // A failed construction must not run program destructors.
    session->jit_.reset();
    return error;
  }
  return session;
}

JitSession::~JitSession() { deinitialize(); }

Expected<int64_t> JitSession::run() { return runWithRuntime(*runtime_); }

Expected<int64_t> JitSession::runWithRuntime(Runtime& runtime) {
  if (runtime.extractState_ && !initializesRuntime_) {
    runtime.reset();
  }
  auto* previous = Runtime::bind(&runtime);
  const auto restoreRuntime =
      llvm::scope_exit([previous] { Runtime::bind(previous); });
  const auto code = entryPointFn_();
  if (runtime.invalidStateExtraction_ && runtime.deferredOutputs_ == nullptr) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "QIR state extraction cannot reset or operate on a measured qubit");
  }
  return code;
}

Expected<int64_t> JitSession::sample(size_t shots,
                                     std::vector<std::string>& results,
                                     bool* stateAvailable, bool emitHeader) {
  return sampleWithRuntime(*runtime_, shots, results, emitHeader,
                           stateAvailable);
}

Expected<int64_t>
JitSession::sample(size_t shots,
                   llvm::function_ref<void(std::string_view)> emit,
                   bool* stateAvailable, bool emitHeader,
                   std::optional<SampledOutput>* terminalOutput) {
  return sampleWithRuntimeImpl(
      *runtime_, shots, [&](const std::string& shot) { emit(shot); }, emit,
      emitHeader, stateAvailable, terminalOutput);
}

Expected<int64_t>
JitSession::sampleCounts(size_t shots, std::map<std::string, size_t>& counts,
                         bool* stateAvailable) {
  counts.clear();
  auto& runtime = *runtime_;
  auto* output = runtime.os;
  runtime.disableOutput();
  const auto restore = llvm::scope_exit([&] { runtime.os = output; });
  if (shots != 0 &&
      (samplingOutputs_ || branchSampling_ == BranchSampling::TerminalTrial)) {
    std::vector<dd::SamplingOutput> outputs;
    runtime.deferredOutputs_ = &outputs;
    runtime.extractState_ = true;
    const auto endTrial = llvm::scope_exit([&] {
      runtime.extractState_ = false;
      runtime.deferredOutputs_ = nullptr;
    });
    if (auto code = runWithRuntime(runtime); !code || *code != 0) {
      if (stateAvailable != nullptr) {
        *stateAvailable = false;
      }
      return code;
    }
    if (!runtime.invalidStateExtraction_) {
      auto sampled = dd::Package::sampleCounts(runtime.qState.edge, outputs,
                                               shots, runtime.mt);
      if (!sampled) {
        return sampled.takeError();
      }
      counts = std::move(*sampled);
      if (stateAvailable != nullptr) {
        *stateAvailable = true;
      }
      return 0;
    }
  }
  if (!canSampleBranches() || shots == 0) {
    return sample(
        shots, [&](std::string_view shot) { ++counts[std::string(shot)]; },
        stateAvailable, false);
  }
  if (stateAvailable != nullptr) {
    *stateAvailable = false;
  }
  return sampleBranchesWithRuntime(
      runtime, shots,
      [&](const std::string& shot, size_t count) { counts[shot] += count; });
}

Expected<int64_t> JitSession::sampleBranchesWithRuntime(
    Runtime& runtime, size_t shots,
    llvm::function_ref<void(const std::string&, size_t)> emit) {
  if (!canSampleBranches() ||
      (&runtime != runtime_.get() && !shareCompiledCode_)) {
    return createStringError(
        std::errc::invalid_argument,
        "QIR entry point cannot group branches with this runtime");
  }
  if (shots == 0) {
    return 0;
  }
  auto* output = runtime.os;
  runtime.disableOutput();
  const auto restoreOutput = llvm::scope_exit([&] { runtime.os = output; });
  Runtime::SamplingBranches branches{.count = shots};
  runtime.samplingBranches_ = &branches;
  const auto restoreBranches =
      llvm::scope_exit([&] { runtime.samplingBranches_ = nullptr; });
  for (;;) {
    if (!initializesRuntime_) {
      runtime.reset();
    }
    if (auto code = runWithRuntime(runtime); !code || *code != 0) {
      return code;
    }
    emit(runtime.getMeasurements(), branches.count);
    if (branches.pending.empty()) {
      return 0;
    }
    auto next = std::move(branches.pending.back());
    branches.pending.pop_back();
    branches.path = std::move(next.first);
    branches.count = next.second;
  }
}

Expected<int64_t>
JitSession::sampleWithRuntime(Runtime& runtime, size_t shots,
                              std::vector<std::string>& results,
                              bool emitHeader, bool* stateAvailable) {
  if (&runtime != runtime_.get() && !shareCompiledCode_) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "QIR entry point cannot be shared across workers");
  }
  if (stateAvailable != nullptr) {
    *stateAvailable = false;
  }
  if (execution_ != Execution::Sampling) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Cannot sample a QIR state-extraction session");
  }
  results.clear();
  results.reserve(shots);
  return sampleWithRuntimeImpl(
      runtime, shots,
      [&](std::string&& shot) { results.push_back(std::move(shot)); },
      [&](std::string_view shot) { results.emplace_back(shot); }, emitHeader,
      stateAvailable, nullptr);
}

Expected<int64_t>
JitSession::sampleWithRuntime(Runtime& runtime, size_t shots,
                              llvm::function_ref<void(std::string_view)> emit,
                              bool emitHeader, bool* stateAvailable) {
  return sampleWithRuntimeImpl(
      runtime, shots, [&](const std::string& shot) { emit(shot); }, emit,
      emitHeader, stateAvailable, nullptr);
}

Expected<int64_t> JitSession::sampleWithRuntimeImpl(
    Runtime& runtime, size_t shots,
    llvm::function_ref<void(std::string&&)> emitOwned,
    llvm::function_ref<void(std::string_view)> emitBorrowed, bool emitHeader,
    bool* stateAvailable, std::optional<SampledOutput>* terminalOutput) {
  if (&runtime != runtime_.get() && !shareCompiledCode_) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "QIR entry point cannot be shared across workers");
  }
  if (stateAvailable != nullptr) {
    *stateAvailable = false;
  }
  if (execution_ != Execution::Sampling) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Cannot sample a QIR state-extraction session");
  }
  if (terminalOutput != nullptr) {
    terminalOutput->reset();
  }
  if (emitHeader) {
    runtime.outputProgramHeader();
  }
  const auto execute = [&] {
    if (!initializesRuntime_) {
      runtime.reset();
    }
    runtime.outputShotStart();
    auto code = runWithRuntime(runtime);
    if (!code) {
      return code;
    }
    runtime.outputShotEnd(*code);
    return code;
  };
  if (samplingOutputs_ && shots != 0) {
    SampledOutput record;
    llvm::raw_string_ostream captured(record.text);
    auto* output = runtime.os;
    runtime.deferMeasurements_ = true;
    const auto restore = llvm::scope_exit([&] {
      runtime.deferMeasurements_ = false;
      runtime.os = output;
      runtime.outputResultPositions_ = nullptr;
    });
    if (output != nullptr) {
      runtime.setOstream(captured);
      runtime.outputResultPositions_ = &record.resultOffsets;
    }
    if (auto code = execute(); !code || *code != 0) {
      return code;
    }
    if (output != nullptr && terminalOutput == nullptr) {
      const auto writeShot = [&](std::string_view shot) {
        for (size_t i = 0; i < record.resultOffsets.size(); ++i) {
          record.text[record.resultOffsets[i]] = shot[i];
        }
        *output << record.text;
      };
      if (auto error = runtime.sampleMeasurements(
              *samplingOutputs_, shots,
              [&](std::string&& shot) {
                writeShot(shot);
                emitOwned(std::move(shot));
              },
              [&](std::string_view shot) {
                writeShot(shot);
                emitBorrowed(shot);
              })) {
        return error;
      }
    } else {
      if (auto error = runtime.sampleMeasurements(*samplingOutputs_, shots,
                                                  emitOwned, emitBorrowed)) {
        return error;
      }
      if (output != nullptr) {
        *terminalOutput = std::move(record);
      }
    }
    if (stateAvailable != nullptr) {
      *stateAvailable = true;
    }
    return 0;
  }
  for (size_t i = 0; i < shots; ++i) {
    if (auto code = execute(); !code || *code != 0) {
      return code;
    }
    emitBorrowed(runtime.getMeasurements());
  }
  return 0;
}

auto JitSession::runtime() -> Runtime& { return *runtime_; }

bool JitSession::canSampleTerminal() const {
  return samplingOutputs_.has_value();
}

bool JitSession::canShareCompiledCode() const { return shareCompiledCode_; }

Expected<std::unique_ptr<Runtime>>
JitSession::makeWorkerRuntime(uint64_t seed) const {
  if (!shareCompiledCode_ || execution_ != Execution::Sampling) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "QIR entry point cannot be shared across workers");
  }
  auto worker = std::make_unique<Runtime>(seed);
  worker->maxQubits_ = runtime_->maxQubits_;
  worker->outputSchema = runtime_->outputSchema;
  worker->metadata = runtime_->metadata;
  if (auto error = worker->configureStaticResources(runtime_->staticQubits_,
                                                    runtime_->staticResults_)) {
    return error;
  }
  return worker;
}

void JitSession::initNativeTargets() {
  static std::once_flag flag;
  std::call_once(flag, [] {
    static const llvm::codegen::RegisterCodeGenFlags CGF;

    // If we have a native target, initialize it to ensure it is linked in and
    // usable by the JIT.
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
  });
}

static Expected<std::optional<size_t>>
readStaticCapacity(const llvm::Module& llvmModule,
                   const llvm::Function& entryPoint, llvm::StringRef flagName,
                   llvm::StringRef attributeName) {
  if (auto* flag = llvmModule.getModuleFlag(flagName)) {
    const auto* dynamic = llvm::mdconst::dyn_extract<llvm::ConstantInt>(flag);
    if (dynamic == nullptr || dynamic->getValue().getLimitedValue() > 1) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Invalid QIR resource flag '" + flagName.str() + "'");
    }
    if (!dynamic->isZero()) {
      return std::nullopt;
    }
  }
  const auto attribute = entryPoint.getFnAttribute(attributeName);
  if (!attribute.isValid()) {
    return std::nullopt;
  }
  uint64_t capacity = 0;
  if (attribute.getValueAsString().getAsInteger(10, capacity) ||
      capacity > std::numeric_limits<size_t>::max()) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Invalid QIR resource capacity '" +
                                 attributeName.str() + "'");
  }
  return static_cast<size_t>(capacity);
}

/// Replace calls to a native alias by its standard runtime gate.
static Error expandNativeAlias(llvm::Function& function,
                               const mlir::NativeGateAlias& alias,
                               llvm::StringRef replacement) {
  auto& module = *function.getParent();
  auto& context = module.getContext();
  auto* f64 = llvm::Type::getDoubleTy(context);
  auto* ptr = llvm::PointerType::getUnqual(context);
  auto* voidType = llvm::Type::getVoidTy(context);
  const auto numNative = alias.numNativeParameters();
  llvm::SmallVector<llvm::Type*> nativeTypes(numNative, f64);
  nativeTypes.append(alias.numQubits, ptr);
  if (function.getFunctionType() !=
      llvm::FunctionType::get(voidType, nativeTypes, false)) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Native QIR gate '" + function.getName() +
                                 "' must take only its native parameters");
  }
  if (auto error = validateNativeABI(
          function.getCallingConv(), function.getAttributes(),
          "QIR runtime declaration '" + function.getName() + "'")) {
    return error;
  }
  llvm::SmallVector<llvm::Type*> runtimeTypes(alias.parameters.size(), f64);
  runtimeTypes.append(alias.numQubits, ptr);
  const auto runtime = module.getOrInsertFunction(
      replacement, llvm::FunctionType::get(voidType, runtimeTypes, false));
  llvm::FunctionCallee phase;
  if (alias.globalPhase != 0.) {
    phase = module.getOrInsertFunction(
        "__quantum__qis__gphase__body",
        llvm::FunctionType::get(voidType, {f64}, false));
  }
  for (auto* user : llvm::make_early_inc_range(function.users())) {
    auto* call = llvm::dyn_cast<llvm::CallInst>(user);
    if (call == nullptr || call->getCalledOperand() != &function) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Native QIR gate '" + function.getName() + "' requires direct calls");
    }
    llvm::IRBuilder<> builder(call);
    const llvm::SmallVector<llvm::Value*> operands(call->args());
    auto arguments = alias.expandParameters<llvm::Value*>(
        llvm::ArrayRef(operands).take_front(numNative),
        [&](double value) -> llvm::Value* {
          return llvm::ConstantFP::get(f64, value);
        });
    llvm::append_range(arguments,
                       llvm::ArrayRef(operands).drop_front(numNative));
    if (phase) {
      builder.CreateCall(phase, llvm::ConstantFP::get(f64, alias.globalPhase));
    }
    builder.CreateCall(runtime, arguments);
    call->eraseFromParent();
  }
  function.eraseFromParent();
  return Error::success();
}

/// Rename target spellings of QIS declarations to MQT Core runtime gates.
static Error normalizeNativeQISNames(llvm::Module& module) {
  for (auto& function : llvm::make_early_inc_range(module)) {
    auto name = function.getName();
    if (!function.isDeclaration() || !name.consume_front("__quantum__qis__")) {
      continue;
    }
    auto [gate, specialization] = name.split("__");
    auto canonical = mlir::canonicalOperationName(gate);
    const auto alias = specialization == "body"
                           ? mlir::nativeGateAlias(canonical)
                           : std::nullopt;
    if (alias) {
      canonical = alias->canonicalName.str();
    }
    // Runtime names of the QIR gate table that differ from compiler names.
    canonical = llvm::StringSwitch<std::string>(canonical)
                    .Case("r", "prx")
                    .Case("u", "u3")
                    .Case("id", "i")
                    .Case("measure", "mz")
                    .Default(canonical);
    if (llvm::StringRef(canonical).ends_with("dg")) {
      canonical.resize(canonical.size() - 2);
      if (specialization == "body") {
        specialization = "adj";
      } else if (specialization == "ctl") {
        specialization = "ctladj";
      } else {
        continue;
      }
    }
    if (!alias && canonical == gate) {
      continue;
    }
    const auto replacement =
        (llvm::Twine("__quantum__qis__") + canonical + "__" + specialization)
            .str();
    if (alias) {
      if (auto error = expandNativeAlias(function, *alias, replacement)) {
        return error;
      }
      continue;
    }
    if (auto* existing = module.getFunction(replacement)) {
      if (existing->getFunctionType() != function.getFunctionType()) {
        return createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "Conflicting native QIR function signatures");
      }
      if (auto error = validateNativeABI(
              function.getCallingConv(), function.getAttributes(),
              "QIR runtime declaration '" + function.getName() + "'")) {
        return error;
      }
      function.replaceAllUsesWith(existing);
      function.eraseFromParent();
    } else {
      function.setName(replacement);
    }
  }
  return Error::success();
}

Error JitSession::initialize(llvm::orc::ThreadSafeModule loadedModule,
                             const Execution execution,
                             llvm::StringRef expectedProfile) {

  std::string entryPointName;
  std::vector<std::pair<std::string, void*>> runtimeSymbols;
  bool hasAggregateLoads = false;
  bool allowTerminalSampling = false;
  auto preparation = loadedModule.withModuleDo([&](llvm::Module& module)
                                                   -> Error {
    if (auto error = normalizeNativeQISNames(module)) {
      return error;
    }
    std::string verification;
    llvm::raw_string_ostream diagnostics(verification);
    if (llvm::verifyModule(module, &diagnostics)) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Invalid QIR module: " + verification);
    }
    // Missing version flags remain valid for existing authored programs.
    for (const auto* key : {"qir_major_version", "qir_minor_version"}) {
      if (auto* metadata = module.getModuleFlag(key)) {
        const auto* value =
            llvm::mdconst::dyn_extract<llvm::ConstantInt>(metadata);
        if (value == nullptr || value->getValue().isNegative() ||
            (llvm::StringRef(key) == "qir_major_version" &&
             value->getValue() != 2)) {
          return createStringError(
              std::make_error_code(std::errc::invalid_argument),
              "QIR requires nonnegative numeric version flags and major "
              "version 2");
        }
      }
    }
    for (const auto& function : module) {
      for (const auto& block : function) {
        for (const auto& instruction : block) {
          hasAggregateLoads |= llvm::isa<llvm::LoadInst>(instruction) &&
                               instruction.getType()->isAggregateType();
          const auto* call = llvm::dyn_cast<llvm::CallBase>(&instruction);
          const auto* callee =
              call == nullptr ? nullptr : call->getCalledFunction();
          if (callee != nullptr &&
              callee->getName().starts_with("__quantum__qis__") &&
              !callee->getName().starts_with("__quantum__qis__mz")) {
            ++quantumCallSites_;
          }
        }
      }
    }
    shareCompiledCode_ =
        execution == Execution::Sampling &&
        // A shared entry point skips each peer runtime's lifecycle hooks.
        module.getNamedGlobal("llvm.global_ctors") == nullptr &&
        module.getNamedGlobal("llvm.global_dtors") == nullptr &&
        llvm::all_of(module.globals(),
                     [](const auto& global) {
                       return global.isConstant() && !global.isDeclaration();
                     }) &&
        module.aliases().empty() && module.ifuncs().empty() &&
        llvm::all_of(module, [](const auto& function) {
          return !function.isDeclaration() || function.use_empty() ||
                 function.isIntrinsic() ||
                 function.getName().starts_with("__quantum__");
        });
    auto selected = selectEntryPoint(module);
    if (!selected) {
      return selected.takeError();
    }
    auto& entryPoint = **selected;
    if (!expectedProfile.empty()) {
      const auto profile = entryPoint.getFnAttribute(QIR_PROFILES_ATTR);
      if (!profile.isStringAttribute() ||
          profile.getValueAsString() != expectedProfile) {
        return createStringError(
            std::errc::invalid_argument,
            "QIR entry point must declare the '%s' profile",
            expectedProfile.str().c_str());
      }
    }
    entryPointName = entryPoint.getName().str();
    runtime_->setOutputSchema(readOutputSchema(entryPoint));
    std::vector<std::pair<std::string, std::string>> metadata;
    for (const auto attribute : entryPoint.getAttributes().getFnAttrs()) {
      if (attribute.isStringAttribute()) {
        metadata.emplace_back(attribute.getKindAsString().str(),
                              attribute.getValueAsString().str());
      }
    }
    runtime_->setMetadata(std::move(metadata));
    if (execution == Execution::StateExtraction) {
      auto prepared = prepareForStateExtraction(entryPoint);
      if (!prepared) {
        return prepared.takeError();
      }
      runtime_->extractState_ = entryPoint.getFnAttribute(QIR_PROFILES_ATTR)
                                    .getValueAsString()
                                    .compare(ADAPTIVE_PROFILE) == 0;
    }
    auto symbols = selectRuntimeSymbols(module);
    if (!symbols) {
      return symbols.takeError();
    }
    runtimeSymbols = std::move(*symbols);
    auto qubits = readStaticCapacity(
        module, entryPoint, "dynamic_qubit_management", "required_num_qubits");
    if (!qubits) {
      return qubits.takeError();
    }
    auto results =
        readStaticCapacity(module, entryPoint, "dynamic_result_management",
                           "required_num_results");
    if (!results) {
      return results.takeError();
    }
    if (auto error = runtime_->configureStaticResources(*qubits, *results)) {
      return error;
    }
    const auto* first =
        llvm::dyn_cast<llvm::CallInst>(&entryPoint.getEntryBlock().front());
    initializesRuntime_ =
        first != nullptr && first->getCalledFunction() != nullptr &&
        first->getCalledFunction()->isDeclaration() &&
        first->getCalledFunction()->getName() == "__quantum__rt__initialize";
    // Destructors may inspect the last shot's collapsed state and Result
    // values.
    allowTerminalSampling =
        execution == Execution::Sampling &&
        module.getNamedGlobal("llvm.global_dtors") == nullptr;
    if (allowTerminalSampling) {
      samplingOutputs_ = getStaticSamplingOutputs(entryPoint);
    }
    return Error::success();
  });
  if (preparation) {
    return preparation;
  }
  initNativeTargets();

  // Get TargetTriple and DataLayout from the main module if they're explicitly
  // set.
  std::optional<llvm::Triple> tt;
  std::optional<llvm::DataLayout> dl;
  loadedModule.withModuleDo([&](llvm::Module& m) {
    if (!m.getTargetTriple().empty()) {
      tt = m.getTargetTriple();
    }
    if (!m.getDataLayout().isDefault()) {
      dl = m.getDataLayout();
    }
  });

  // Use the ordinary module JIT; no function-lazy modules are submitted.
  llvm::orc::LLJITBuilder builder;

  // Use the module's target triple if set, otherwise detect the host's.
  auto host = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!host) {
    return host.takeError();
  }
  if (tt) {
    if (tt->getArch() != host->getTargetTriple().getArch() ||
        tt->getOS() != host->getTargetTriple().getOS()) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "QIR target triple must match the execution host");
    }
    host->getTargetTriple() = *tt;
  }
  builder.setJITTargetMachineBuilder(*host);

  // Apply the module's explicit data layout if present.
  if (dl) {
    builder.setDataLayout(dl);
  }

  // Optional architecture override from the -march codegen flag.
  if (!llvm::codegen::getMArch().empty()) {
    builder.getJITTargetMachineBuilder()->getTargetTriple().setArchName(
        llvm::codegen::getMArch());
  }

  // Apply CPU, features, relocation model, and code model from codegen flags.
  if (const auto cpu = llvm::codegen::getCPUStr(); !cpu.empty()) {
    builder.getJITTargetMachineBuilder()->setCPU(cpu);
  }
  builder.getJITTargetMachineBuilder()
      ->addFeatures(llvm::codegen::getFeatureList())
      .setRelocationModel(llvm::codegen::getExplicitRelocModel())
      .setCodeModel(llvm::codegen::getExplicitCodeModel());

  // Enable debugging of JIT'd code (only works on JITLink for ELF and MachO).
  builder.setPrePlatformSetup(tryEnableDebugSupport);

  // Build the JIT.
  auto expectedJit = builder.create();
  if (!expectedJit) {
    return expectedJit.takeError();
  }
  jit_ = std::move(*expectedJit);

  // Register QIR runtime symbols.
  auto& jd = jit_->getMainJITDylib();
  llvm::orc::SymbolMap hostSymbols;
  for (const auto& [name, ptr] : runtimeSymbols) {
    hostSymbols[jit_->mangleAndIntern(name)] = {
        llvm::orc::ExecutorAddr::fromPtr(ptr), llvm::JITSymbolFlags::Exported};
  }
  if (auto err = jd.define(llvm::orc::absoluteSymbols(hostSymbols))) {
    return err;
  }

  // GDB listener (no error path)
  auto* objLayer = &jit_->getObjLinkingLayer();
  if (auto* rtDyldObjLayer =
          dyn_cast<llvm::orc::RTDyldObjectLinkingLayer>(objLayer)) {
    rtDyldObjLayer->registerJITEventListener(
        *llvm::JITEventListener::createGDBRegistrationListener());
  }

  // If this is a Mingw or Cygwin executor then we need to alias __main to
  // orc_rt_int_void_return_0.
  if (jit_->getTargetTriple().isOSCygMing()) {
    auto& workaroundJD = jit_->getProcessSymbolsJITDylib()
                             ? *jit_->getProcessSymbolsJITDylib()
                             : jit_->getMainJITDylib();
    if (auto err = workaroundJD.define(llvm::orc::absoluteSymbols({
            {
                jit_->mangleAndIntern("__main"),
                {
                    llvm::orc::ExecutorAddr::fromPtr(mingwNoopMain),
                    llvm::JITSymbolFlags::Exported,
                },
            },
        }))) {
      return err;
    }
  }

  // Avoid optimizer startup for programs eligible for terminal sampling.
  if (!samplingOutputs_ &&
      (execution == Execution::Sampling || hasAggregateLoads)) {
    loadedModule.withModuleDo([&](llvm::Module& module) {
      module.setDataLayout(jit_->getDataLayout());
      module.setTargetTriple(jit_->getTargetTriple());
      llvm::LoopAnalysisManager loopAnalyses;
      llvm::FunctionAnalysisManager functionAnalyses;
      llvm::CGSCCAnalysisManager cgsccAnalyses;
      llvm::ModuleAnalysisManager moduleAnalyses;
      llvm::PipelineTuningOptions tuning;
      tuning.LoopUnrolling = false;
      llvm::PassBuilder passBuilder(nullptr, tuning);
      passBuilder.registerModuleAnalyses(moduleAnalyses);
      passBuilder.registerCGSCCAnalyses(cgsccAnalyses);
      passBuilder.registerFunctionAnalyses(functionAnalyses);
      passBuilder.registerLoopAnalyses(loopAnalyses);
      passBuilder.crossRegisterProxies(loopAnalyses, functionAnalyses,
                                       cgsccAnalyses, moduleAnalyses);
      llvm::ModulePassManager pipeline;
      // Keep aggregate copies compact through scalar replacement and codegen.
      pipeline.addPass(
          llvm::createModuleToFunctionPassAdaptor(llvm::MemCpyOptPass()));
      if (execution == Execution::Sampling) {
        pipeline.addPass(passBuilder.buildModuleSimplificationPipeline(
            llvm::OptimizationLevel::O1, llvm::ThinOrFullLTOPhase::None));
      }
      pipeline.run(module, moduleAnalyses);
      auto& entryPoint = *module.getFunction(entryPointName);
      if (allowTerminalSampling) {
        samplingOutputs_ = getStaticSamplingOutputs(entryPoint);
      }
      if (!samplingOutputs_ && execution == Execution::Sampling) {
        branchSampling_ = classifyBranchSampling(entryPoint);
        if (!canShareCompiledCode() && canGroupWorkerCounts()) {
          branchSampling_ = BranchSampling::PerShot;
        }
      }
    });
  }

  if (auto err = jit_->addIRModule(std::move(loadedModule))) {
    return err;
  }

  // Run any static constructors.
  auto* previous = Runtime::bind(runtime_.get());
  const auto restore =
      llvm::scope_exit([previous] { Runtime::bind(previous); });
  if (auto err = jit_->initialize(jit_->getMainJITDylib())) {
    return err;
  }

  // Resolve the selected QIR entry point.
  auto entryPointAddress = jit_->lookup(entryPointName);
  if (!entryPointAddress) {
    return entryPointAddress.takeError();
  }
  entryPointFn_ = entryPointAddress->toPtr<EntryPointFn*>();
  return Error::success();
}

void JitSession::deinitialize() const {
  if (!jit_) {
    return;
  }
  auto* previous = Runtime::bind(runtime_.get());
  const auto restore =
      llvm::scope_exit([previous] { Runtime::bind(previous); });
  if (auto err = jit_->deinitialize(jit_->getMainJITDylib())) {
    llvm::errs() << "JitSession deinitialize failed: "
                 << llvm::toString(std::move(err)) << "\n";
  }
}

} // namespace qir
