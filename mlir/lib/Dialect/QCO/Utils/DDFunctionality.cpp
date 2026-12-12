/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"

#include "dd/CachedEdge.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Package.hpp"
#include "dd/ShotStreams.hpp"
#include "dd/StateGeneration.hpp"
#include "dd/WorkerBudget.hpp"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDAdapter.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Threading.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::qco {
static dd::WorkerBudget& workerBudget() {
  static dd::WorkerBudget budget;
  return budget;
}

namespace {

struct QubitMap {
  DenseMap<Value, dd::Qubit> qubits;
  size_t numQubits = 0;

  void bind(Value value, dd::Qubit q) { qubits[value] = q; }

  [[nodiscard]] std::optional<dd::Qubit> lookup(Value value) const {
    const auto it = qubits.find(value);
    if (it == qubits.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  LogicalResult remapWires(WireOpInterface wires) {
    for (auto [in, out] :
         llvm::zip_equal(wires.getInputQubits(), wires.getOutputQubits())) {
      const auto q = lookup(in);
      if (!q) {
        return wires.emitError()
               << "qubit SSA value is not mapped for QCO DD construction";
      }
      bind(out, *q);
    }
    return success();
  }

  FailureOr<SmallVector<dd::Qubit>> lookupRange(ValueRange values,
                                                Operation* op) const {
    SmallVector<dd::Qubit> out;
    out.reserve(values.size());
    for (Value value : values) {
      const auto q = lookup(value);
      if (!q) {
        return op->emitError()
               << "qubit SSA value is not mapped for QCO DD construction";
      }
      out.push_back(*q);
    }
    return out;
  }
};

/// Physical wires stored at each tensor index; extracted positions are empty.
using TensorSlots = SmallVector<std::optional<dd::Qubit>>;
using TensorState = std::shared_ptr<TensorSlots>;

struct TensorMap {
  DenseMap<Value, TensorState> tensors;

  void bind(Value value, TensorState slots) {
    tensors[value] = std::move(slots);
  }

  [[nodiscard]] TensorState lookup(Value value) const {
    const auto it = tensors.find(value);
    return it == tensors.end() ? nullptr : it->second;
  }

  [[nodiscard]] TensorMap clone() const {
    TensorMap copy;
    DenseMap<const TensorSlots*, TensorState> cloned;
    for (const auto& [value, slots] : tensors) {
      auto& target = cloned[slots.get()];
      if (!target) {
        target = std::make_shared<TensorSlots>(*slots);
      }
      copy.bind(value, target);
    }
    return copy;
  }
};

struct ClassicalEnv {
  struct RegisterBit {
    std::optional<bool> value;
    std::optional<dd::Qubit> deferredWire;
  };
  using RegisterState = std::vector<RegisterBit>;
  struct MemRefStorage {
    std::shared_ptr<SmallVector<Attribute>> values;

    SmallVector<Attribute>& writable() {
      if (values.use_count() != 1) {
        values = std::make_shared<SmallVector<Attribute>>(*values);
      }
      return *values;
    }
  };
  struct MemRefState {
    SmallVector<int64_t> shape;
    SmallVector<int64_t> strides;
    // Views share storage; branches share its buffer until a write.
    std::shared_ptr<MemRefStorage> storage;
    int64_t offset = 0;
    size_t size = 0;

    [[nodiscard]] bool isContiguous() const {
      int64_t stride = 1;
      for (size_t dimension = shape.size(); dimension-- > 0;) {
        if (shape[dimension] > 1 && strides[dimension] != stride) {
          return false;
        }
        stride *= shape[dimension];
      }
      return true;
    }
  };

  DenseMap<Value, Attribute> values;
  // Consecutive single-use tensor inserts can share one construction buffer.
  DenseMap<Value, SmallVector<Attribute>> pendingInserts;
  DenseMap<Value, dd::Qubit> deferredMeasurements;
  Operation** deferredMeasurementUse = nullptr;
  /// Shared storage preserves CBit register identity across `func.call`.
  DenseMap<Value, std::shared_ptr<RegisterState>> registers;
  /// Shared storage preserves caller-visible writes through `func.call`.
  DenseMap<Value, std::shared_ptr<MemRefState>> memrefs;

  [[nodiscard]] ClassicalEnv clone() const {
    ClassicalEnv copy = *this;
    DenseMap<const RegisterState*, std::shared_ptr<RegisterState>>
        registersCopy;
    for (auto& [value, storage] : copy.registers) {
      auto& target = registersCopy[storage.get()];
      if (!target) {
        target = std::make_shared<RegisterState>(*storage);
      }
      storage = target;
    }
    DenseMap<const MemRefStorage*, std::shared_ptr<MemRefStorage>> memrefsCopy;
    for (auto& [value, view] : copy.memrefs) {
      auto& target = memrefsCopy[view->storage.get()];
      if (!target) {
        target = std::make_shared<MemRefStorage>(*view->storage);
      }
      view = std::make_shared<MemRefState>(*view);
      view->storage = target;
    }
    return copy;
  }

  [[nodiscard]] Attribute lookup(Value value) const {
    if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
      return constant.getValue();
    }
    return values.lookup(value);
  }

  [[nodiscard]] RegisterBit lookupBit(Value value) const {
    assert(value.getType().isInteger(1));
    if (const auto wire = deferredMeasurements.find(value);
        wire != deferredMeasurements.end()) {
      return {.deferredWire = wire->second};
    }
    if (const auto bit = dyn_cast_if_present<IntegerAttr>(lookup(value))) {
      return {.value = !bit.getValue().isZero()};
    }
    return {};
  }

  LogicalResult bindFrom(Value source, Value dest, Operation* op) {
    auto value = lookup(source);
    if (!value) {
      if (deferredMeasurements.contains(source) &&
          deferredMeasurementUse != nullptr) {
        *deferredMeasurementUse = op;
        return failure();
      }
      return op->emitError()
             << "classical SSA value is not mapped for QCO DD simulation";
    }
    values[dest] = value;
    return success();
  }
};

struct GateCache {
  struct Entry {
    size_t numQubits;
    SmallVector<dd::Qubit> targets;
    dd::Controls controls;
    SmallVector<double> parameters;
    dd::MatrixDD matrix;
  };
  dd::Package& dd;
  Block* uncachedBlock = nullptr;
  DenseMap<Operation*, SmallVector<Entry, 1>> entries;

  explicit GateCache(dd::Package& package) : dd(package) {}

  /// Each cached matrix is a registered root; a failed release is an invariant
  /// violation and cannot be recovered while unwinding.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  ~GateCache() {
    for (const auto& item : entries) {
      for (const auto& variant : item.second) {
        dd.decRef(variant.matrix);
      }
    }
  }
};

struct WalkState {
  QubitMap* qubits;
  TensorMap* tensors;
  ClassicalEnv* classical;
  dd::Package* dd;
  GateCache* gates = nullptr;
  std::mt19937_64* rng = nullptr;
  const DenseSet<Operation*>* deferredMeasurements = nullptr;
  DenseSet<dd::Qubit>* deferredMeasuredWires = nullptr;
  size_t remainingWhileIterations;
  size_t maxQubits;
  llvm::SmallPtrSet<Operation*, 4> activeCalls;
  SymbolTableCollection& symbols;
};

using RuntimeValue = std::variant<dd::Qubit, TensorState, Attribute,
                                  std::shared_ptr<ClassicalEnv::RegisterState>,
                                  std::shared_ptr<ClassicalEnv::MemRefState>>;
struct LoopRange {
  llvm::APInt induction, step, trips;
};
struct SamplingPlan {
  bool dynamic = false;
  SmallVector<Value> outputs;
  size_t outputWidth = 0;
  DenseSet<Operation*> deferredMeasurements;
};
} // namespace

[[nodiscard]] static bool isQTensorType(Type type) {
  const auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType && tensorType.getRank() == 1 &&
         isa<QubitType>(tensorType.getElementType());
}

static FailureOr<Attribute>
lookupAttribute(Value value, const ClassicalEnv& classical, Operation* op) {
  auto attribute = classical.lookup(value);
  if (!attribute) {
    if (classical.deferredMeasurements.contains(value) &&
        classical.deferredMeasurementUse != nullptr) {
      *classical.deferredMeasurementUse = op;
      return failure();
    }
    return op->emitError()
           << "classical SSA value is not mapped for QCO DD simulation";
  }
  return attribute;
}

static FailureOr<double>
resolveDouble(Value value, const ClassicalEnv& classical, Operation* op) {
  if (const auto floating =
          dyn_cast_if_present<FloatAttr>(classical.lookup(value))) {
    return floating.getValue().convertToDouble();
  }
  if (const auto constant = mqt::valueToDouble(value)) {
    return *constant;
  }
  return op->emitError()
         << "floating-point SSA value has no concrete QCO DD binding";
}

using StandardGateFactory = llvm::Expected<dd::MatrixDD> (*)(
    dd::Package&, ArrayRef<double>, ArrayRef<dd::Qubit>, const dd::Controls&);

namespace {
struct DecodedStandardGate {
  StandardGateFactory build;
  SmallVector<double, 3> parameters;
};
} // namespace

template <typename GateOp, size_t NumParams>
static auto
buildStandardGateDD(dd::Package& package, ArrayRef<double> parameters,
                    ArrayRef<dd::Qubit> targets, const dd::Controls& controls)
    -> llvm::Expected<dd::MatrixDD> {
  assert(parameters.size() == NumParams);
  std::array<double, NumParams> values{};
  std::copy_n(parameters.begin(), NumParams, values.begin());
  return makeGateDD(package, getStandardGateMatrix<GateOp>(values), targets,
                    controls);
}

/// `std::nullopt` if @p unitary is not a standard gate; failure if its unitary
/// parameters are not concrete.
static FailureOr<std::optional<DecodedStandardGate>>
decodeStandardGate(UnitaryOpInterface unitary, const ClassicalEnv& classical) {
  Operation* op = unitary.getOperation();
  TypeSwitch<Operation*, StandardGateFactory> typeSwitch(op);
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  typeSwitch.Case<KEY##Op>(                                                    \
      [](auto) { return &buildStandardGateDD<KEY##Op, PARAMS>; });
#include "mqt/Conversion/GateTable.def"
  const auto factory = typeSwitch.Default(nullptr);
  if (factory == nullptr) {
    return std::optional<DecodedStandardGate>{std::nullopt};
  }

  DecodedStandardGate gate{.build = factory, .parameters = {}};
  for (Value param : unitary.getParameters()) {
    auto concrete = resolveDouble(param, classical, op);
    if (failed(concrete)) {
      return failure();
    }
    if (!std::isfinite(*concrete)) {
      return op->emitError()
             << "gate parameters must be finite for QCO DD simulation";
    }
    gate.parameters.push_back(*concrete);
  }
  return std::optional{std::move(gate)};
}

template <typename StateDD>
static LogicalResult applyUnitaryMatrix(UnitaryOpInterface unitary,
                                        WalkState& walk, StateDD& state) {
  Operation* op = unitary.getOperation();
  if (auto gphase = dyn_cast<GPhaseOp>(op)) {
    auto theta = resolveDouble(gphase.getTheta(), *walk.classical, op);
    if (failed(theta)) {
      return failure();
    }
    if (!std::isfinite(*theta)) {
      return gphase.emitError()
             << "global phase must be finite for QCO DD simulation";
    }
    const auto phase = GPhaseOp::unitaryMatrix(*theta).value;
    auto id = dd::Package::makeIdent();
    id.w = walk.dd->cn.lookup(phase.real(), phase.imag());
    state = walk.dd->applyOperation(id, state);
    return success();
  }
  if (isa<BarrierOp>(op)) {
    return walk.qubits->remapWires(unitary);
  }
  DynamicMatrix local;
  if (auto power = dyn_cast<PowOp>(op)) {
    auto exponent = resolveDouble(power.getExponent(), *walk.classical, op);
    if (failed(exponent)) {
      return failure();
    }
    auto matrix = power.getUnitaryMatrix(*exponent);
    if (!matrix) {
      return power.emitError()
             << "power requires a constant body and a finite exponent";
    }
    local = std::move(*matrix);
  } else if (!unitary.hasCompileTimeKnownUnitaryMatrix() ||
             !unitary.getUnitaryMatrixDynamic(local)) {
    return unitary.emitError()
           << "unitary must have a compile-time constant matrix";
  }

  auto wiresOr = walk.qubits->lookupRange(unitary.getInputQubits(), op);
  if (failed(wiresOr)) {
    return failure();
  }
  ArrayRef<dd::Qubit> wires = *wiresOr;
  if (wires.size() >= 63 ||
      std::cmp_not_equal(local.rows(), uint64_t{1} << wires.size())) {
    return unitary.emitError()
           << "unitary matrix dimension does not match its target count";
  }

  auto matrix = makeGateDD(*walk.dd, local, wires);
  if (!matrix) {
    return op->emitError(llvm::toString(matrix.takeError()));
  }
  state = walk.dd->applyOperation(*matrix, state);
  return walk.qubits->remapWires(unitary);
}

template <typename StateDD>
static LogicalResult applyDecodedStandard(UnitaryOpInterface unitary,
                                          const DecodedStandardGate& gate,
                                          const dd::Controls& controls,
                                          WalkState& walk, StateDD& state) {
  SmallVector<Value> targetVals;
  for (size_t i = 0; i < unitary.getNumTargets(); ++i) {
    targetVals.push_back(unitary.getInputTarget(i));
  }
  auto targets = walk.qubits->lookupRange(targetVals, unitary.getOperation());
  if (failed(targets)) {
    return failure();
  }
  dd::MatrixDD matrix;
  if constexpr (std::is_same_v<StateDD, dd::VectorDD>) {
    if (walk.gates != nullptr &&
        unitary->getBlock() != walk.gates->uncachedBlock) {
      auto& variants = walk.gates->entries[unitary.getOperation()];
      auto found = llvm::find_if(variants, [&](const GateCache::Entry& entry) {
        return entry.numQubits == walk.qubits->numQubits &&
               llvm::equal(entry.targets, *targets) &&
               entry.controls == controls &&
               llvm::equal(entry.parameters, gate.parameters);
      });
      if (found != variants.end()) {
        matrix = found->matrix;
      } else {
        auto result = gate.build(*walk.dd, gate.parameters, *targets, controls);
        if (!result) {
          return unitary.emitError(llvm::toString(result.takeError()));
        }
        matrix = *result;
        // Bound gate-cache storage to eight matrices per operation.
        if (variants.size() < 8) {
          walk.dd->incRef(matrix);
          variants.push_back(GateCache::Entry{
              .numQubits = walk.qubits->numQubits,
              .targets =
                  SmallVector<dd::Qubit>(targets->begin(), targets->end()),
              .controls = controls,
              .parameters = SmallVector<double>(gate.parameters.begin(),
                                                gate.parameters.end()),
              .matrix = matrix,
          });
        }
      }
    } else {
      auto result = gate.build(*walk.dd, gate.parameters, *targets, controls);
      if (!result) {
        return unitary.emitError(llvm::toString(result.takeError()));
      }
      matrix = *result;
    }
  } else {
    auto result = gate.build(*walk.dd, gate.parameters, *targets, controls);
    if (!result) {
      return unitary.emitError(llvm::toString(result.takeError()));
    }
    matrix = *result;
  }
  state = walk.dd->applyOperation(matrix, state);
  return walk.qubits->remapWires(unitary);
}

static LogicalResult validateReturn(func::ReturnOp returnOp,
                                    const QubitMap& qubits,
                                    const TensorMap& tensors) {
  dd::Qubit expected = 0;
  for (Value value : returnOp.getOperands()) {
    if (isQTensorType(value.getType())) {
      const auto slots = tensors.lookup(value);
      if (!slots) {
        return returnOp.emitError()
               << "returned qtensor is not mapped for QCO DD simulation";
      }
      for (const auto wire : *slots) {
        if (!wire || *wire != expected) {
          return returnOp.emitError()
                 << "returned qubits must preserve canonical wire order";
        }
        ++expected;
      }
      continue;
    }
    if (!isa<QubitType>(value.getType())) {
      continue;
    }
    const auto mapped = qubits.lookup(value);
    if (!mapped) {
      return returnOp.emitError()
             << "returned qubit SSA value is not mapped for QCO DD "
                "construction";
    }
    if (*mapped != expected) {
      return returnOp.emitError()
             << "returned qubits must preserve canonical wire order; qubit "
                "result "
             << static_cast<size_t>(expected) << " maps to wire "
             << static_cast<size_t>(*mapped);
    }
    ++expected;
  }
  return success();
}

[[nodiscard]] static bool isSupportedClassicalType(Type type) {
  return isa<IndexType, IntegerType>(type) || type.isF64();
}

static LogicalResult validateConstant(arith::ConstantOp constant) {
  auto tensorType = dyn_cast<RankedTensorType>(constant.getType());
  const bool isScalarTensor =
      tensorType && isSupportedClassicalType(tensorType.getElementType()) &&
      isa<DenseElementsAttr>(constant.getValue());
  if (!isSupportedClassicalType(constant.getType()) && !isScalarTensor) {
    return constant.emitError()
           << "QCO DD simulation only supports scalar integer, index, and f64 "
              "constants or dense integer, index, or f64 tensor constants";
  }
  return success();
}

static LogicalResult
applyArgumentBindings(func::FuncOp func,
                      const DDArgumentBindings& argumentBindings,
                      ClassicalEnv& classical) {
  size_t boundArguments = 0;
  for (Value argument : func.getArguments()) {
    const auto binding = argumentBindings.find(argument);
    if (binding == argumentBindings.end()) {
      continue;
    }
    ++boundArguments;
    const Attribute attr = binding->second;
    const Type type = argument.getType();
    if (isQTensorType(type)) {
      const auto extent = dyn_cast<IntegerAttr>(attr);
      if (cast<RankedTensorType>(type).isDynamicDim(0) && extent &&
          isa<IndexType>(extent.getType())) {
        continue;
      }
    } else if (const auto typed = dyn_cast<TypedAttr>(attr);
               isSupportedClassicalType(type) && typed &&
               typed.getType() == type) {
      classical.values[argument] = attr;
      continue;
    }
    return func.emitError() << "QCO DD binding attribute " << attr
                            << " does not match argument type " << type;
  }
  if (boundArguments != argumentBindings.size()) {
    return func.emitError()
           << "QCO DD bindings must target entry-block arguments";
  }
  return success();
}

static FailureOr<bool> lookupBool(Value value, const ClassicalEnv& classical,
                                  Operation* op) {
  auto attr = lookupAttribute(value, classical, op);
  const auto integer =
      succeeded(attr) ? dyn_cast<IntegerAttr>(*attr) : IntegerAttr{};
  if (!integer || !value.getType().isInteger(1)) {
    return failure();
  }
  return !integer.getValue().isZero();
}

static FailureOr<int64_t>
lookupIndex(Value value, const ClassicalEnv& classical, Operation* op) {
  auto attr = lookupAttribute(value, classical, op);
  const auto integer =
      succeeded(attr) ? dyn_cast<IntegerAttr>(*attr) : IntegerAttr{};
  if (!integer || !isa<IndexType>(value.getType())) {
    return failure();
  }
  return integer.getValue().getSExtValue();
}

static FailureOr<double> lookupFloat(Value value, const ClassicalEnv& classical,
                                     Operation* op) {
  auto attr = lookupAttribute(value, classical, op);
  const auto floating =
      succeeded(attr) ? dyn_cast<FloatAttr>(*attr) : FloatAttr{};
  if (!floating || !value.getType().isF64()) {
    return failure();
  }
  return floating.getValue().convertToDouble();
}

static FailureOr<llvm::APInt>
lookupInteger(Value value, const ClassicalEnv& classical, Operation* op) {
  if (!isa<IntegerType, IndexType>(value.getType())) {
    return op->emitError() << "expected an integer or index SSA value";
  }
  auto attr = lookupAttribute(value, classical, op);
  const auto integer =
      succeeded(attr) ? dyn_cast<IntegerAttr>(*attr) : IntegerAttr{};
  if (!integer) {
    return failure();
  }
  return integer.getValue();
}

static void bindInteger(Value dest, const llvm::APInt& value,
                        ClassicalEnv& classical) {
  const Type type = dest.getType();
  const unsigned width =
      isa<IndexType>(type) ? 64U : cast<IntegerType>(type).getWidth();
  classical.values[dest] = IntegerAttr::get(type, value.zextOrTrunc(width));
}

static void allocateRegister(cbit::AllocOp alloc, ClassicalEnv& classical) {
  const auto width =
      static_cast<size_t>(alloc.getResult().getType().getWidth());
  ClassicalEnv::RegisterBit initialValue;
  if (alloc.getInitialization() == cbit::Initialization::Zero) {
    initialValue.value = false;
  }
  classical.registers[alloc.getResult()] =
      std::make_shared<ClassicalEnv::RegisterState>(width, initialValue);
}

static FailureOr<size_t> resolveRegisterIndex(Value index,
                                              cbit::RegisterType type,
                                              const ClassicalEnv& classical,
                                              Operation* op) {
  auto resolved = lookupIndex(index, classical, op);
  if (failed(resolved)) {
    return failure();
  }
  if (*resolved < 0 || *resolved >= type.getWidth()) {
    return op->emitError() << "CBit register index " << *resolved
                           << " is out of bounds for width " << type.getWidth();
  }
  return static_cast<size_t>(*resolved);
}

static LogicalResult storeRegister(cbit::StoreOp store,
                                   ClassicalEnv& classical) {
  const auto regIt = classical.registers.find(store.getReg());
  if (regIt == classical.registers.end()) {
    return store.emitError()
           << "CBit register is not mapped for QCO DD simulation";
  }
  auto index = resolveRegisterIndex(store.getIndex(), store.getReg().getType(),
                                    classical, store);
  if (failed(index)) {
    return failure();
  }
  const auto bit = classical.lookupBit(store.getValue());
  if (!bit.value && !bit.deferredWire) {
    return store.emitError()
           << "classical SSA value is not mapped for QCO DD simulation";
  }
  (*regIt->second)[*index] = bit;
  return success();
}

static LogicalResult loadRegister(cbit::LoadOp load, ClassicalEnv& classical) {
  const auto regIt = classical.registers.find(load.getReg());
  if (regIt == classical.registers.end()) {
    return load.emitError()
           << "CBit register is not mapped for QCO DD simulation";
  }
  auto index = resolveRegisterIndex(load.getIndex(), load.getReg().getType(),
                                    classical, load);
  if (failed(index)) {
    return failure();
  }
  const auto& cell = (*regIt->second)[*index];
  if (cell.deferredWire && classical.deferredMeasurementUse != nullptr) {
    *classical.deferredMeasurementUse = load.getOperation();
    return failure();
  }
  if (!cell.value) {
    return load.emitError() << "read from an undefined CBit register element";
  }
  bindInteger(load.getResult(),
              llvm::APInt(1, static_cast<uint64_t>(*cell.value)), classical);
  return success();
}

static LogicalResult readRegister(cbit::ReadOp read, ClassicalEnv& classical) {
  const auto regIt = classical.registers.find(read.getReg());
  if (regIt == classical.registers.end()) {
    return read.emitError()
           << "CBit register is not mapped for QCO DD simulation";
  }
  llvm::APInt value(read.getResult().getType().getWidth(), 0);
  for (const auto [index, cell] : llvm::enumerate(*regIt->second)) {
    if (cell.deferredWire && classical.deferredMeasurementUse != nullptr) {
      *classical.deferredMeasurementUse = read.getOperation();
      return failure();
    }
    if (!cell.value) {
      return read.emitError() << "read from an undefined CBit register element";
    }
    value.setBitVal(static_cast<unsigned>(index), *cell.value);
  }
  bindInteger(read.getResult(), value, classical);
  return success();
}

static LogicalResult writeRegister(cbit::WriteOp write,
                                   ClassicalEnv& classical) {
  const auto regIt = classical.registers.find(write.getReg());
  if (regIt == classical.registers.end()) {
    return write.emitError()
           << "CBit register is not mapped for QCO DD simulation";
  }
  auto value = lookupInteger(write.getValue(), classical, write);
  if (failed(value)) {
    return failure();
  }
  for (auto&& [index, bit] : llvm::enumerate(*regIt->second)) {
    bit.value.emplace((*value)[static_cast<unsigned>(index)]);
    bit.deferredWire.reset();
  }
  return success();
}

static FailureOr<Attribute*> lookupMemRefSlot(Value memref, ValueRange indices,
                                              ClassicalEnv& classical,
                                              Operation* op,
                                              bool forWrite = false) {
  const auto type = dyn_cast<MemRefType>(memref.getType());
  if (!type || indices.size() != static_cast<size_t>(type.getRank()) ||
      !isSupportedClassicalType(type.getElementType())) {
    return op->emitError() << "QCO DD simulation only supports memrefs of "
                              "integer, index, or f64 values";
  }
  const auto it = classical.memrefs.find(memref);
  if (it == classical.memrefs.end()) {
    return op->emitError()
           << "classical memref is not mapped for QCO DD simulation";
  }
  int64_t offset = it->second->offset;
  for (const auto [dimension, value] : llvm::enumerate(indices)) {
    auto index = lookupIndex(value, classical, op);
    if (failed(index)) {
      return failure();
    }
    const auto extent = it->second->shape[dimension];
    if (*index < 0 || *index >= extent) {
      return op->emitError()
             << "classical memref index out of range for QCO DD simulation";
    }
    offset += *index * it->second->strides[dimension];
  }
  auto& storage = *it->second->storage;
  auto& values = forWrite ? storage.writable() : *storage.values;
  return &values[static_cast<size_t>(offset)];
}

template <typename AllocOp>
static LogicalResult applyMemRefAlloc(AllocOp alloc, ClassicalEnv& classical) {
  const auto type = alloc.getType();
  if (!type || !type.getLayout().isIdentity() ||
      !isSupportedClassicalType(type.getElementType())) {
    return alloc.emitError()
           << "QCO DD simulation only supports identity-layout memrefs of "
              "integer, index, or f64 values";
  }
  if (!alloc.getSymbolOperands().empty()) {
    return alloc.emitError()
           << "QCO DD simulation does not support symbolic memref operands";
  }
  auto storage = std::make_shared<ClassicalEnv::MemRefState>();
  size_t dynamicDimension = 0;
  for (auto extent : type.getShape()) {
    if (ShapedType::isDynamic(extent)) {
      auto dynamicSize = lookupIndex(
          alloc.getDynamicSizes()[dynamicDimension++], classical, alloc);
      if (failed(dynamicSize)) {
        return failure();
      }
      extent = *dynamicSize;
    }
    if (extent < 0) {
      return alloc.emitError() << "classical memref size must be non-negative";
    }
    storage->shape.push_back(extent);
  }
  int64_t size = llvm::is_contained(storage->shape, 0) ? 0 : 1;
  for (const auto extent : storage->shape) {
    if (extent != 0 && size > std::numeric_limits<int64_t>::max() / extent) {
      return alloc.emitError()
             << "classical memref element count overflows i64";
    }
    size *= extent;
  }
  storage->size = static_cast<size_t>(size);
  storage->storage = std::make_shared<ClassicalEnv::MemRefStorage>();
  storage->storage->values =
      std::make_shared<SmallVector<Attribute>>(storage->size);
  storage->strides.resize(storage->shape.size());
  int64_t stride = 1;
  for (size_t dimension = storage->shape.size(); dimension-- > 0;) {
    storage->strides[dimension] = stride;
    // Zero-element allocations have no addressable strides.
    stride = size == 0 ? 0 : stride * storage->shape[dimension];
  }
  classical.memrefs[alloc.getResult()] = std::move(storage);
  return success();
}

static LogicalResult
applyArrayInitializer(bufferization::MaterializeInDestinationOp init,
                      ClassicalEnv& classical) {
  auto constant = init.getSource().getDefiningOp<arith::ConstantOp>();
  auto data = constant ? dyn_cast<DenseElementsAttr>(constant.getValue())
                       : DenseElementsAttr{};
  auto alloc = init.getDest().getDefiningOp<memref::AllocaOp>();
  const auto target = classical.memrefs.find(init.getDest());
  if (!data || !alloc || !alloc.getType().hasStaticShape() ||
      data.getType().getShape() != alloc.getType().getShape() ||
      target == classical.memrefs.end()) {
    return init.emitError() << "array initialization requires a dense constant "
                               "and whole static local storage";
  }
  auto values = data.getValues<Attribute>();
  // Reuse local storage without overwriting another branch's shared buffer.
  auto& storage = target->second->storage->values;
  if (storage.use_count() != 1) {
    storage = std::make_shared<SmallVector<Attribute>>();
  }
  storage->assign(values.begin(), values.end());
  return success();
}

static LogicalResult snapshotArray(bufferization::ToTensorOp op,
                                   ClassicalEnv& classical) {
  auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
  auto storage = classical.memrefs.lookup(op.getBuffer());
  if (!type || !storage ||
      type.getShape() != ArrayRef<int64_t>(storage->shape) ||
      !op.getBuffer().getDefiningOp<memref::AllocaOp>() ||
      storage->size != storage->storage->values->size()) {
    return op.emitError("array snapshots require whole static local storage");
  }
  auto& elements = *storage->storage->values;
  if (llvm::any_of(elements, [](Attribute element) { return !element; })) {
    return op.emitError("cannot return uninitialized array elements");
  }
  classical.values[op.getResult()] = DenseElementsAttr::get(type, elements);
  return success();
}

/// jeff imports a returned array as a rank-one tensor updated by value.
static LogicalResult applyTensorInsert(tensor::InsertOp insert,
                                       ClassicalEnv& classical) {
  auto type = insert.getResult().getType();
  if (type.getRank() != 1 || !type.hasStaticShape() ||
      !isSupportedClassicalType(type.getElementType())) {
    return insert.emitError(
        "QCO DD simulation requires a static rank-one scalar tensor");
  }
  auto index = lookupIndex(insert.getIndices().front(), classical, insert);
  auto element = lookupAttribute(insert.getScalar(), classical, insert);
  if (failed(index) || failed(element)) {
    return failure();
  }
  if (*index < 0 || *index >= type.getDimSize(0)) {
    return insert.emitError("tensor index out of range");
  }
  SmallVector<Attribute> elements;
  auto source = insert.getDest();
  if (auto it = classical.pendingInserts.find(source);
      it != classical.pendingInserts.end()) {
    elements = std::move(it->second);
    classical.pendingInserts.erase(it);
  } else {
    auto data =
        dyn_cast_if_present<DenseElementsAttr>(classical.lookup(source));
    if (!data) {
      return insert.emitError("tensor update requires a dense array");
    }
    auto values = data.getValues<Attribute>();
    elements.assign(values.begin(), values.end());
  }
  elements[static_cast<size_t>(*index)] = *element;
  if (insert->hasOneUse()) {
    auto next = dyn_cast<tensor::InsertOp>(*insert->getUsers().begin());
    if (next && next->getBlock() == insert->getBlock() &&
        next.getDest() == insert.getResult()) {
      classical.pendingInserts[insert.getResult()] = std::move(elements);
      return success();
    }
  }
  classical.values[insert.getResult()] = DenseElementsAttr::get(type, elements);
  return success();
}

static LogicalResult applyMemRefStore(memref::StoreOp store,
                                      ClassicalEnv& classical) {
  auto slot =
      lookupMemRefSlot(store.getMemref(), store.getIndices(), classical, store,
                       /*forWrite=*/true);
  if (failed(slot)) {
    return failure();
  }
  auto value = lookupAttribute(store.getValue(), classical, store);
  if (failed(value)) {
    return failure();
  }
  **slot = *value;
  return success();
}

static LogicalResult applyMemRefLoad(memref::LoadOp load,
                                     ClassicalEnv& classical) {
  auto slot =
      lookupMemRefSlot(load.getMemref(), load.getIndices(), classical, load);
  if (failed(slot)) {
    return failure();
  }
  if (!**slot) {
    return load.emitError()
           << "read from an uninitialized classical memref element";
  }
  classical.values[load.getResult()] = **slot;
  return success();
}

static LogicalResult applyMemRefSubview(memref::SubViewOp subview,
                                        ClassicalEnv& classical) {
  const auto source = classical.memrefs.find(subview.getSource());
  if (source == classical.memrefs.end()) {
    return subview.emitError()
           << "classical memref is not mapped for QCO DD simulation";
  }
  if (subview.getType().getRank() == 0) {
    return subview.emitError()
           << "QCO DD simulation requires nonzero-rank memref subviews";
  }
  const auto dropped = subview.getDroppedDims();
  const auto offsets = subview.getMixedOffsets();
  const auto sizes = subview.getMixedSizes();
  const auto strides = subview.getMixedStrides();
  const auto resolve = [&](OpFoldResult value) -> FailureOr<int64_t> {
    if (const auto attribute = dyn_cast<Attribute>(value)) {
      return cast<IntegerAttr>(attribute).getInt();
    }
    return lookupIndex(cast<Value>(value), classical, subview);
  };
  auto view = std::make_shared<ClassicalEnv::MemRefState>();
  view->storage = source->second->storage;
  view->size = 1;
  view->offset = source->second->offset;
  for (const auto [dimension, extent] :
       llvm::enumerate(source->second->shape)) {
    auto start = resolve(offsets[dimension]);
    auto size = resolve(sizes[dimension]);
    auto stride = resolve(strides[dimension]);
    if (failed(start) || failed(size) || failed(stride)) {
      return failure();
    }
    int64_t span = 0;
    int64_t last = 0;
    if (*size < 0 || *stride == 0 || *start < 0 ||
        (*size == 0 ? *start > extent : *start >= extent) ||
        (*size > 0 && (llvm::MulOverflow(*size - 1, *stride, span) != 0 ||
                       llvm::AddOverflow(*start, span, last) != 0 || last < 0 ||
                       last >= extent))) {
      return subview.emitError() << "classical memref subview is out of bounds";
    }
    const auto sourceStride = source->second->strides[dimension];
    int64_t offset = 0;
    int64_t viewStride = 1;
    if (llvm::MulOverflow(*start, sourceStride, offset) != 0 ||
        llvm::AddOverflow(view->offset, offset, view->offset) != 0 ||
        (*size > 1 &&
         llvm::MulOverflow(*stride, sourceStride, viewStride) != 0)) {
      return subview.emitError()
             << "classical memref subview offset overflows i64";
    }
    if (!dropped.test(dimension)) {
      view->shape.push_back(*size);
      view->strides.push_back(viewStride);
      view->size *= static_cast<size_t>(*size);
    }
  }
  classical.memrefs[subview.getResult()] = std::move(view);
  return success();
}

static LogicalResult applyMemRefCopy(memref::CopyOp copy,
                                     ClassicalEnv& classical) {
  const auto source = classical.memrefs.find(copy.getSource());
  const auto target = classical.memrefs.find(copy.getTarget());
  if (source == classical.memrefs.end() || target == classical.memrefs.end()) {
    return copy.emitError()
           << "classical memref is not mapped for QCO DD simulation";
  }
  if (source->second->shape != target->second->shape) {
    return copy.emitError() << "classical memref copy requires matching shapes";
  }
  const auto& from = *source->second;
  const auto& to = *target->second;
  if (from.size == 0) {
    return success();
  }
  if (from.storage == to.storage && from.offset == to.offset &&
      from.strides == to.strides) {
    return success();
  }
  const bool contiguous = from.isContiguous() && to.isContiguous();
  if (contiguous && from.offset == 0 && to.offset == 0 &&
      from.size == from.storage->values->size() &&
      to.size == to.storage->values->size()) {
    to.storage->values = from.storage->values;
    return success();
  }
  auto& values = to.storage->writable();
  // Distinct views must not overlap; OpenQASM handles overlap with scratch.
  if (contiguous) {
    std::copy_n(from.storage->values->begin() + from.offset, from.size,
                values.begin() + to.offset);
    return success();
  }
  for (size_t index = 0; index < from.size; ++index) {
    auto remaining = index;
    auto sourceOffset = from.offset;
    auto targetOffset = to.offset;
    for (size_t dimension = from.shape.size(); dimension-- > 0;) {
      const auto extent = static_cast<size_t>(from.shape[dimension]);
      const auto coordinate = static_cast<int64_t>(remaining % extent);
      sourceOffset += coordinate * from.strides[dimension];
      targetOffset += coordinate * to.strides[dimension];
      remaining /= extent;
    }
    values[static_cast<size_t>(targetOffset)] =
        (*from.storage->values)[static_cast<size_t>(sourceOffset)];
  }
  return success();
}

template <typename OpTy, typename Combine>
static LogicalResult applyDivision(OpTy op, ClassicalEnv& classical,
                                   Combine combine) {
  auto rhs = lookupInteger(op.getRhs(), classical, op);
  if (failed(rhs)) {
    return failure();
  }
  if (rhs->isZero()) {
    return op.emitError() << "division by zero during QCO DD simulation";
  }
  auto lhs = lookupInteger(op.getLhs(), classical, op);
  if (failed(lhs)) {
    return failure();
  }
  bindInteger(op.getResult(), combine(*lhs, *rhs), classical);
  return success();
}

static LogicalResult applyIntegerCast(Value in, Value out, Operation* op,
                                      ClassicalEnv& classical, bool isSigned) {
  auto value = lookupInteger(in, classical, op);
  if (failed(value)) {
    return failure();
  }
  const unsigned width = isa<IndexType>(out.getType())
                             ? 64U
                             : cast<IntegerType>(out.getType()).getWidth();
  if (width > value->getBitWidth()) {
    *value = isSigned ? value->sext(width) : value->zext(width);
  } else if (width < value->getBitWidth()) {
    *value = value->trunc(width);
  }
  bindInteger(out, *value, classical);
  return success();
}

static LogicalResult foldClassicalOp(Operation& op, ClassicalEnv& classical) {
  if (llvm::any_of(op.getOperandTypes(),
                   [](Type type) { return !isSupportedClassicalType(type); }) ||
      llvm::any_of(op.getResultTypes(),
                   [](Type type) { return !isSupportedClassicalType(type); })) {
    return op.emitError()
           << "QCO DD simulation only supports integer, index, and f64 values";
  }

  // Fold a clone because some arithmetic folders canonicalize in place.
  Operation* clone = op.clone();
  const auto destroyClone = llvm::scope_exit([&] { clone->destroy(); });
  Attribute result;
  for (unsigned attempt = 0; attempt < 2 && !result; ++attempt) {
    SmallVector<Attribute> operands;
    operands.reserve(clone->getNumOperands());
    for (Value operand : clone->getOperands()) {
      auto attr = lookupAttribute(operand, classical, &op);
      if (failed(attr)) {
        return failure();
      }
      operands.push_back(*attr);
    }

    SmallVector<OpFoldResult, 1> results;
    if (failed(clone->fold(operands, results))) {
      break;
    }
    if (results.size() == 1) {
      result = dyn_cast_if_present<Attribute>(results.front());
      if (!result) {
        const auto value = cast<Value>(results.front());
        if (value != clone->getResult(0)) {
          return classical.bindFrom(value, op.getResult(0), &op);
        }
      }
    } else if (!results.empty()) {
      break;
    }
  }
  if (!result) {
    return op.emitError()
           << "could not evaluate classical op during QCO DD simulation";
  }
  classical.values[op.getResult(0)] = result;
  return success();
}

template <typename OpTy, typename Combine>
static LogicalResult applyIntegerBinaryOp(OpTy op, ClassicalEnv& classical,
                                          Combine combine) {
  auto lhs = lookupInteger(op.getLhs(), classical, op);
  auto rhs = lookupInteger(op.getRhs(), classical, op);
  if (failed(lhs) || failed(rhs)) {
    return failure();
  }
  if constexpr (std::is_same_v<OpTy, arith::ShLIOp> ||
                std::is_same_v<OpTy, arith::ShRUIOp> ||
                std::is_same_v<OpTy, arith::ShRSIOp>) {
    if (rhs->uge(lhs->getBitWidth())) {
      return op.emitError()
             << "shift amount out of range for QCO DD simulation";
    }
  }
  if constexpr (requires { op.getOverflowFlags(); }) {
    if (op.getOverflowFlags() != arith::IntegerOverflowFlags::none) {
      return foldClassicalOp(*op, classical);
    }
  }
  if constexpr (requires { op.getIsExact(); }) {
    if (op.getIsExact()) {
      return foldClassicalOp(*op, classical);
    }
  }
  bindInteger(op.getResult(), combine(*lhs, *rhs), classical);
  return success();
}

static LogicalResult applyFloatOp(Operation& op, ClassicalEnv& classical) {
  // Keep MLIR's flag-dependent folds and explicit rounding modes.
  if (auto flagged = dyn_cast<arith::ArithFastMathInterface>(op);
      (flagged && flagged.getFastMathFlagsAttr().getValue() !=
                      arith::FastMathFlags::none) ||
      op.hasAttr("roundingmode")) {
    return foldClassicalOp(op, classical);
  }
  SmallVector<llvm::APFloat, 2> operands;
  for (Value operand : op.getOperands()) {
    auto attr = lookupAttribute(operand, classical, &op);
    if (failed(attr)) {
      return failure();
    }
    auto floating = dyn_cast<FloatAttr>(*attr);
    if (!floating) {
      return op.emitError() << "expected an f64 SSA value";
    }
    // Folders can preserve NaN payloads through algebraic identities.
    if (!floating.getValue().isFinite()) {
      return foldClassicalOp(op, classical);
    }
    operands.push_back(floating.getValue());
  }
  auto& lhs = operands.front();
  if (isa<math::LogOp, math::SqrtOp>(op) && lhs.isNegative()) {
    return foldClassicalOp(op, classical);
  }
  if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
    bindInteger(cmp.getResult(),
                llvm::APInt(1, static_cast<uint64_t>(arith::applyCmpPredicate(
                                   cmp.getPredicate(), lhs, operands[1]))),
                classical);
    return success();
  }
  const llvm::APFloat result =
      TypeSwitch<Operation*, llvm::APFloat>(&op)
          .Case([&](arith::AddFOp) { return lhs + operands[1]; })
          .Case([&](arith::SubFOp) { return lhs - operands[1]; })
          .Case([&](arith::MulFOp) { return lhs * operands[1]; })
          .Case([&](arith::DivFOp) { return lhs / operands[1]; })
          .Case([&](arith::RemFOp) {
            lhs.mod(operands[1]);
            return lhs;
          })
          .Case([&](arith::NegFOp) { return -lhs; })
          .Case([&](arith::MaximumFOp) {
            return llvm::maximum(lhs, operands[1]);
          })
          .Case([&](arith::MinimumFOp) {
            return llvm::minimum(lhs, operands[1]);
          })
          .Case(
              [&](arith::MaxNumFOp) { return llvm::maxnum(lhs, operands[1]); })
          .Case(
              [&](arith::MinNumFOp) { return llvm::minnum(lhs, operands[1]); })
          .Case([&](math::AbsFOp) { return llvm::abs(lhs); })
          .Case([&](math::CeilOp) {
            lhs.roundToIntegral(llvm::APFloat::rmTowardPositive);
            return lhs;
          })
          .Case([&](math::FloorOp) {
            lhs.roundToIntegral(llvm::APFloat::rmTowardNegative);
            return lhs;
          })
          .Case([&](math::CosOp) {
            return llvm::APFloat(std::cos(lhs.convertToDouble()));
          })
          .Case([&](math::SinOp) {
            return llvm::APFloat(std::sin(lhs.convertToDouble()));
          })
          .Case([&](math::TanOp) {
            return llvm::APFloat(std::tan(lhs.convertToDouble()));
          })
          .Case([&](math::ExpOp) {
            return llvm::APFloat(std::exp(lhs.convertToDouble()));
          })
          .Case([&](math::LogOp) {
            return llvm::APFloat(std::log(lhs.convertToDouble()));
          })
          .Case([&](math::SqrtOp) {
            return llvm::APFloat(std::sqrt(lhs.convertToDouble()));
          })
          .Case([&](math::PowFOp) {
            return llvm::APFloat(
                std::pow(lhs.convertToDouble(), operands[1].convertToDouble()));
          });
  classical.values[op.getResult(0)] =
      FloatAttr::get(op.getResult(0).getType(), result);
  return success();
}

static LogicalResult bindValuePairs(ValueRange sources, ValueRange dests,
                                    WalkState& walk, Operation* op);

static LogicalResult applyClassicalOp(Operation& op, WalkState& walk) {
  auto& classical = *walk.classical;
  const auto isUnsupportedFloat = [](Type type) {
    return isa<FloatType>(type) && !type.isF64();
  };
  if (llvm::any_of(op.getOperandTypes(), isUnsupportedFloat) ||
      llvm::any_of(op.getResultTypes(), isUnsupportedFloat)) {
    return op.emitError()
           << "QCO DD simulation only supports f64 classical values";
  }
  return TypeSwitch<Operation*, LogicalResult>(&op)
      .Case([&](arith::AddIOp integer) {
        return applyIntegerBinaryOp(integer, classical, std::plus<>{});
      })
      .Case([&](arith::SubIOp integer) {
        return applyIntegerBinaryOp(integer, classical, std::minus<>{});
      })
      .Case([&](arith::MulIOp integer) {
        return applyIntegerBinaryOp(integer, classical, std::multiplies<>{});
      })
      .Case([&](arith::AndIOp integer) {
        return applyIntegerBinaryOp(integer, classical, std::bit_and<>{});
      })
      .Case([&](arith::OrIOp integer) {
        return applyIntegerBinaryOp(integer, classical, std::bit_or<>{});
      })
      .Case([&](arith::XOrIOp integer) {
        return applyIntegerBinaryOp(integer, classical, std::bit_xor<>{});
      })
      .Case([&](arith::MaxSIOp integer) {
        return applyIntegerBinaryOp(integer, classical, llvm::APIntOps::smax);
      })
      .Case([&](arith::MinSIOp integer) {
        return applyIntegerBinaryOp(integer, classical, llvm::APIntOps::smin);
      })
      .Case([&](arith::MaxUIOp integer) {
        return applyIntegerBinaryOp(integer, classical, llvm::APIntOps::umax);
      })
      .Case([&](arith::MinUIOp integer) {
        return applyIntegerBinaryOp(integer, classical, llvm::APIntOps::umin);
      })
      .Case([&](arith::ShLIOp shift) {
        return applyIntegerBinaryOp(
            shift, classical,
            [](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return lhs.shl(rhs);
            });
      })
      .Case([&](arith::ShRUIOp shift) {
        return applyIntegerBinaryOp(
            shift, classical,
            [](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return lhs.lshr(rhs);
            });
      })
      .Case([&](arith::ShRSIOp shift) {
        return applyIntegerBinaryOp(
            shift, classical,
            [](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return lhs.ashr(rhs);
            });
      })
      .Case([&](arith::CmpIOp cmp) {
        return applyIntegerBinaryOp(
            cmp, classical,
            [&](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return llvm::APInt(1,
                                 static_cast<uint64_t>(arith::applyCmpPredicate(
                                     cmp.getPredicate(), lhs, rhs)));
            });
      })
      .Case([&](math::CtPopOp count) -> LogicalResult {
        auto value = lookupInteger(count.getOperand(), classical, count);
        if (failed(value)) {
          return failure();
        }
        bindInteger(count.getResult(),
                    llvm::APInt(value->getBitWidth(), value->popcount()),
                    classical);
        return success();
      })
      .Case<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
            arith::RemFOp, arith::NegFOp, arith::CmpFOp, arith::MaximumFOp,
            arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp, math::AbsFOp,
            math::CeilOp, math::CosOp, math::ExpOp, math::FloorOp, math::LogOp,
            math::SinOp, math::SqrtOp, math::TanOp, math::PowFOp>(
          [&](Operation* floating) {
            return applyFloatOp(*floating, classical);
          })
      .Case<math::AcosOp, math::AsinOp, math::AtanOp, math::Atan2Op>(
          [&](Operation* inverse) {
            return foldClassicalOp(*inverse, classical);
          })
      .Case<LLVM::FshlOp, LLVM::FshrOp>([&](Operation* shift) -> LogicalResult {
        auto lhs = lookupInteger(shift->getOperand(0), classical, shift);
        auto rhs = lookupInteger(shift->getOperand(1), classical, shift);
        auto distance = lookupInteger(shift->getOperand(2), classical, shift);
        if (failed(lhs) || failed(rhs) || failed(distance)) {
          return failure();
        }
        const auto width = lhs->getBitWidth();
        const auto amount = static_cast<unsigned>(distance->urem(width));
        const bool left = isa<LLVM::FshlOp>(shift);
        auto value = amount == 0
                         ? (left ? *lhs : *rhs)
                         : lhs->shl(left ? amount : width - amount) |
                               rhs->lshr(left ? width - amount : amount);
        bindInteger(shift->getResult(0), value, classical);
        return success();
      })
      .Case([&](arith::DivUIOp value) {
        return applyDivision(
            value, classical,
            [](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return lhs.udiv(rhs);
            });
      })
      .Case([&](arith::DivSIOp value) {
        return applyDivision(
            value, classical,
            [](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return lhs.sdiv(rhs);
            });
      })
      .Case([&](arith::RemUIOp value) {
        return applyDivision(
            value, classical,
            [](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return lhs.urem(rhs);
            });
      })
      .Case([&](arith::RemSIOp value) {
        return applyDivision(
            value, classical,
            [](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              return lhs.srem(rhs);
            });
      })
      .Case([&](arith::SelectOp select) -> LogicalResult {
        auto condition = lookupBool(select.getCondition(), classical, select);
        if (failed(condition)) {
          return failure();
        }
        Value selected =
            *condition ? select.getTrueValue() : select.getFalseValue();
        return bindValuePairs(selected, select.getResult(), walk, select);
      })
      .Case<arith::ExtUIOp, arith::IndexCastUIOp, arith::TruncIOp>(
          [&](auto cast) {
            return applyIntegerCast(cast.getIn(), cast.getOut(), cast,
                                    classical, false);
          })
      .Case<arith::ExtSIOp, arith::IndexCastOp>([&](auto cast) {
        return applyIntegerCast(cast.getIn(), cast.getOut(), cast, classical,
                                true);
      })
      .Case<arith::SIToFPOp, arith::UIToFPOp>(
          [&](Operation* castOp) -> LogicalResult {
            if (auto cast = dyn_cast<arith::UIToFPOp>(castOp);
                cast && cast.getNonNeg()) {
              return foldClassicalOp(*castOp, classical);
            }
            auto value =
                lookupInteger(castOp->getOperand(0), classical, castOp);
            if (failed(value)) {
              return failure();
            }
            llvm::APFloat result(0.0);
            result.convertFromAPInt(*value, isa<arith::SIToFPOp>(castOp),
                                    llvm::APFloat::rmNearestTiesToEven);
            classical.values[castOp->getResult(0)] =
                FloatAttr::get(castOp->getResult(0).getType(), result);
            return success();
          })
      .Case<arith::FPToSIOp, arith::FPToUIOp>(
          [&](Operation* castOp) -> LogicalResult {
            auto value = lookupFloat(castOp->getOperand(0), classical, castOp);
            if (failed(value)) {
              return failure();
            }
            Value out = castOp->getResult(0);
            const unsigned width = cast<IntegerType>(out.getType()).getWidth();
            const bool isSigned = isa<arith::FPToSIOp>(castOp);
            llvm::APSInt result(width, /*isUnsigned=*/!isSigned);
            bool exact = false;
            const auto status = llvm::APFloat(*value).convertToInteger(
                result, llvm::APFloat::rmTowardZero, &exact);
            if ((status & llvm::APFloat::opInvalidOp) != 0) {
              return castOp->emitError()
                     << "floating-point value is outside the destination "
                        "integer range during QCO DD simulation";
            }
            bindInteger(out, result, classical);
            return success();
          })
      .Default([](Operation* unsupported) {
        return unsupported->emitError()
               << "unsupported classical op for QCO DD simulation: "
               << unsupported->getName().getStringRef();
      });
}

static FailureOr<LoopRange> resolveLoop(scf::ForOp forOp,
                                        ClassicalEnv& classical) {
  auto lower = lookupInteger(forOp.getLowerBound(), classical, forOp);
  auto upper = lookupInteger(forOp.getUpperBound(), classical, forOp);
  auto step = lookupInteger(forOp.getStep(), classical, forOp);
  if (failed(lower) || failed(upper) || failed(step)) {
    return failure();
  }
  if (!step->isStrictlyPositive()) {
    return forOp.emitError(
        "scf.for step must be positive for QCO DD simulation");
  }

  const bool unsignedCmp = forOp.getUnsignedCmp();
  if (!(unsignedCmp ? lower->ult(*upper) : lower->slt(*upper))) {
    return LoopRange{
        .induction = *lower,
        .step = *step,
        .trips = llvm::APInt(1, 0),
    };
  }

  const unsigned wideWidth = lower->getBitWidth() + 1;
  const auto extend = [unsignedCmp, wideWidth](const llvm::APInt& value) {
    return unsignedCmp ? value.zext(wideWidth) : value.sext(wideWidth);
  };
  const llvm::APInt lowerWide = extend(*lower);
  const llvm::APInt upperWide = extend(*upper);
  const llvm::APInt stepWide = step->zext(wideWidth);
  const llvm::APInt span = upperWide - lowerWide;
  const llvm::APInt trips =
      (span + stepWide - llvm::APInt(wideWidth, 1)).udiv(stepWide);
  return LoopRange{.induction = lowerWide, .step = stepWide, .trips = trips};
}

static LogicalResult bindValuePairs(ValueRange sources, ValueRange dests,
                                    WalkState& walk, Operation* op) {
  SmallVector<RuntimeValue> values;
  values.reserve(sources.size());
  for (auto [src, dest] : llvm::zip_equal(sources, dests)) {
    if (isa<QubitType>(dest.getType())) {
      const auto q = walk.qubits->lookup(src);
      if (!q) {
        return op->emitError()
               << "qubit SSA value is not mapped for QCO DD construction";
      }
      values.emplace_back(*q);
    } else if (isQTensorType(dest.getType())) {
      const auto slots = walk.tensors->lookup(src);
      if (!slots) {
        return op->emitError()
               << "qtensor SSA value is not mapped for QCO DD simulation";
      }
      values.emplace_back(slots);
    } else if (isa<cbit::RegisterType>(dest.getType())) {
      const auto it = walk.classical->registers.find(src);
      if (it == walk.classical->registers.end()) {
        return op->emitError()
               << "CBit register is not mapped for QCO DD simulation";
      }
      values.emplace_back(it->second);
    } else if (isa<MemRefType>(dest.getType())) {
      const auto it = walk.classical->memrefs.find(src);
      if (it == walk.classical->memrefs.end()) {
        return op->emitError()
               << "classical memref is not mapped for QCO DD simulation";
      }
      values.emplace_back(it->second);
    } else {
      if (const auto deferred = walk.classical->deferredMeasurements.find(src);
          deferred != walk.classical->deferredMeasurements.end()) {
        values.emplace_back(deferred->second);
        continue;
      }
      auto value = walk.classical->lookup(src);
      if (!value) {
        return op->emitError()
               << "classical SSA value is not mapped for QCO DD simulation";
      }
      values.emplace_back(value);
    }
  }

  for (auto [value, dest] : llvm::zip_equal(values, dests)) {
    if (isa<QubitType>(dest.getType())) {
      walk.qubits->bind(dest, std::get<dd::Qubit>(value));
    } else if (isQTensorType(dest.getType())) {
      walk.tensors->bind(dest, std::get<TensorState>(value));
    } else if (isa<cbit::RegisterType>(dest.getType())) {
      walk.classical->registers[dest] =
          std::get<std::shared_ptr<ClassicalEnv::RegisterState>>(value);
    } else if (isa<MemRefType>(dest.getType())) {
      walk.classical->memrefs[dest] =
          std::get<std::shared_ptr<ClassicalEnv::MemRefState>>(value);
    } else if (std::holds_alternative<dd::Qubit>(value)) {
      walk.classical->values.erase(dest);
      walk.classical->deferredMeasurements[dest] = std::get<dd::Qubit>(value);
    } else {
      walk.classical->deferredMeasurements.erase(dest);
      walk.classical->values[dest] = std::get<Attribute>(value);
    }
  }
  return success();
}

template <typename StateDD>
static LogicalResult applyOp(Operation& op, WalkState& walk, StateDD& state);

template <typename StateDD>
static FailureOr<func::ReturnOp>
walkFunctionBody(func::FuncOp func, WalkState& walk, StateDD& state);

template <typename StateDD>
static LogicalResult walkBlock(Block& block, WalkState& walk, StateDD& state) {
  for (Operation& op : block.without_terminator()) {
    if (failed(applyOp(op, walk, state))) {
      return failure();
    }
  }
  return success();
}

static FailureOr<Block*> selectBranch(Operation* op, WalkState& walk) {
  return TypeSwitch<Operation*, FailureOr<Block*>>(op)
      .Case<IfOp, scf::IfOp>([&](auto ifOp) -> FailureOr<Block*> {
        auto condition = lookupBool(ifOp.getCondition(), *walk.classical, op);
        if (failed(condition)) {
          return failure();
        }
        Region& region =
            *condition ? ifOp.getThenRegion() : ifOp.getElseRegion();
        if (region.empty()) {
          if (op->getNumResults() != 0) {
            return op->emitError("selected empty region has results");
          }
          return static_cast<Block*>(nullptr);
        }
        Block& block = region.front();
        if constexpr (std::is_same_v<decltype(ifOp), IfOp>) {
          if (failed(bindValuePairs(ifOp.getQubits(), block.getArguments(),
                                    walk, op))) {
            return failure();
          }
        }
        return &block;
      })
      .Case<IndexSwitchOp, scf::IndexSwitchOp>(
          [&](auto switchOp) -> FailureOr<Block*> {
            auto selector = lookupIndex(switchOp.getArg(), *walk.classical, op);
            if (failed(selector)) {
              return failure();
            }
            Region* region = &switchOp.getDefaultRegion();
            for (auto [i, value] : llvm::enumerate(switchOp.getCases())) {
              if (value == *selector) {
                region = &switchOp.getCaseRegions()[i];
                break;
              }
            }
            Block& block = region->front();
            if constexpr (std::is_same_v<decltype(switchOp), IndexSwitchOp>) {
              if (failed(bindValuePairs(switchOp.getTargets(),
                                        block.getArguments(), walk, op))) {
                return failure();
              }
            }
            return &block;
          });
}

static FailureOr<TensorSlots> allocateZeroQubits(size_t count, WalkState& walk,
                                                 dd::VectorDD& state,
                                                 Operation* op) {
  if (count > walk.maxQubits - walk.qubits->numQubits) {
    return op->emitError() << "QCO function exceeds the supported qubit range";
  }
  const size_t required = walk.qubits->numQubits + count;
  if (walk.dd->qubits() < required) {
    if (auto error = walk.dd->resize(required)) {
      return op->emitError(llvm::toString(std::move(error)));
    }
  }

  const size_t first = walk.qubits->numQubits;
  dd::VectorDD extended;
  if (count == 1 && !state.w.approximatelyZero()) {
    // Append a normalized zero wire and preserve the existing root weight.
    const auto node = walk.dd->makeDDNode(
        static_cast<dd::Qubit>(first),
        std::array{
            dd::vCachedEdge{state.p, dd::ComplexValue{1., 0.}},
            dd::vCachedEdge::zero(),
        });
    extended = {.p = node.p, .w = state.w};
    walk.dd->incRef(extended);
  } else {
    auto zeros = dd::makeZeroState(count, *walk.dd, first);
    if (!zeros) {
      return op->emitError(llvm::toString(zeros.takeError()));
    }
    extended = llvm::cantFail(
        walk.dd->kronecker(*zeros, state, first, /*incIdx=*/false));
    walk.dd->incRef(extended);
    walk.dd->decRef(*zeros);
  }
  walk.dd->decRef(state);
  state = extended;

  TensorSlots slots;
  slots.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    slots.emplace_back(static_cast<dd::Qubit>(first + i));
  }
  walk.qubits->numQubits += count;
  return slots;
}

static LogicalResult checkDeferredMeasurementUse(UnitaryOpInterface unitary,
                                                 WalkState& walk) {
  if (walk.deferredMeasuredWires == nullptr ||
      walk.deferredMeasuredWires->empty() ||
      isa<BarrierOp>(unitary.getOperation())) {
    return success();
  }
  auto wires = walk.qubits->lookupRange(unitary.getInputQubits(),
                                        unitary.getOperation());
  if (failed(wires)) {
    return failure();
  }
  if (llvm::none_of(*wires, [&](dd::Qubit wire) {
        return walk.deferredMeasuredWires->contains(wire);
      })) {
    return success();
  }
  *walk.classical->deferredMeasurementUse = unitary.getOperation();
  return failure();
}

template <typename StateDD>
static LogicalResult applyOp(Operation& op, WalkState& walk, StateDD& state) {
  return TypeSwitch<Operation*, LogicalResult>(&op)
      .template Case<StaticOp, SinkOp, qtensor::DeallocOp>(
          [](auto) { return success(); })
      .Case(
          [](arith::ConstantOp constant) { return validateConstant(constant); })
      .Case([&](tensor::InsertOp insert) {
        return applyTensorInsert(insert, *walk.classical);
      })
      .Case([&](tensor::ExtractOp extract) -> LogicalResult {
        auto value =
            lookupAttribute(extract.getTensor(), *walk.classical, extract);
        if (failed(value)) {
          return failure();
        }
        auto table = dyn_cast<DenseElementsAttr>(*value);
        if (!table || extract.getIndices().size() != 1) {
          return extract.emitError()
                 << "QCO DD simulation requires a dense rank-one scalar tensor";
        }
        auto index =
            lookupIndex(extract.getIndices().front(), *walk.classical, extract);
        if (failed(index)) {
          return failure();
        }
        if (*index < 0 || *index >= table.getNumElements()) {
          return extract.emitError() << "tensor index out of range";
        }
        walk.classical->values[extract.getResult()] =
            table.getValues<Attribute>()[*index];
        return success();
      })
      .Case([&](AllocOp alloc) -> LogicalResult {
        if constexpr (!std::is_same_v<StateDD, dd::VectorDD>) {
          if (!walk.qubits->lookup(alloc.getResult())) {
            return alloc.emitError()
                   << "dynamic qubit allocation is not supported for QCO DD "
                      "functionality construction";
          }
          return success();
        } else {
          auto slots = allocateZeroQubits(1, walk, state, alloc);
          if (failed(slots)) {
            return failure();
          }
          walk.qubits->bind(alloc.getResult(), *slots->front());
          return success();
        }
      })
      .Case([&](qtensor::AllocOp alloc) -> LogicalResult {
        if constexpr (!std::is_same_v<StateDD, dd::VectorDD>) {
          if (!walk.tensors->lookup(alloc.getResult())) {
            return alloc.emitError()
                   << "dynamic qtensor allocation is not supported for QCO DD "
                      "functionality construction";
          }
          return success();
        } else {
          auto size = lookupIndex(alloc.getSize(), *walk.classical, alloc);
          if (failed(size)) {
            return failure();
          }
          if (*size <= 0) {
            return alloc.emitError()
                   << "qtensor allocation size must be positive";
          }
          auto slots = allocateZeroQubits(static_cast<size_t>(*size), walk,
                                          state, alloc);
          if (failed(slots)) {
            return failure();
          }
          walk.tensors->bind(alloc.getResult(),
                             std::make_shared<TensorSlots>(std::move(*slots)));
          return success();
        }
      })
      .Case([&](qtensor::FromElementsOp fromElements) -> LogicalResult {
        auto wires =
            walk.qubits->lookupRange(fromElements.getElements(), fromElements);
        if (failed(wires)) {
          return failure();
        }
        TensorSlots slots;
        slots.reserve(wires->size());
        for (const dd::Qubit wire : *wires) {
          slots.emplace_back(wire);
        }
        walk.tensors->bind(fromElements.getResult(),
                           std::make_shared<TensorSlots>(std::move(slots)));
        return success();
      })
      .Case([&](qtensor::ExtractOp extract) -> LogicalResult {
        const auto input = walk.tensors->lookup(extract.getTensor());
        auto index = lookupIndex(extract.getIndex(), *walk.classical, extract);
        if (!input || failed(index)) {
          if (!input) {
            extract.emitError()
                << "qtensor is not mapped for QCO DD simulation";
          }
          return failure();
        }
        if (*index < 0 || static_cast<size_t>(*index) >= input->size()) {
          return extract.emitError() << "qtensor index out of range";
        }
        auto& wire = (*input)[static_cast<size_t>(*index)];
        if (!wire) {
          return extract.emitError()
                 << "qtensor element has already been extracted";
        }
        walk.qubits->bind(extract.getResult(), *wire);
        wire.reset();
        walk.tensors->bind(extract.getOutTensor(), input);
        return success();
      })
      .Case([&](qtensor::InsertOp insert) -> LogicalResult {
        const auto input = walk.tensors->lookup(insert.getDest());
        const auto wire = walk.qubits->lookup(insert.getScalar());
        auto index = lookupIndex(insert.getIndex(), *walk.classical, insert);
        if (!input || !wire || failed(index)) {
          if (!input || !wire) {
            insert.emitError()
                << "qtensor or qubit is not mapped for QCO DD simulation";
          }
          return failure();
        }
        if (*index < 0 || static_cast<size_t>(*index) >= input->size()) {
          return insert.emitError() << "qtensor index out of range";
        }
        (*input)[static_cast<size_t>(*index)] = wire;
        walk.tensors->bind(insert.getResult(), input);
        return success();
      })
      .template Case<memref::AllocOp, memref::AllocaOp>(
          [&](auto alloc) { return applyMemRefAlloc(alloc, *walk.classical); })
      .Case([&](bufferization::ToTensorOp view) {
        return snapshotArray(view, *walk.classical);
      })
      .Case([&](bufferization::AllocTensorOp copy) -> LogicalResult {
        if (!copy.getCopy()) {
          return copy.emitError(
              "QCO DD simulation requires an initialized tensor");
        }
        // Tensor attributes already own an immutable copy of the elements.
        return walk.classical->bindFrom(copy.getCopy(), copy.getResult(), copy);
      })
      .Case([&](bufferization::MaterializeInDestinationOp init) {
        return applyArrayInitializer(init, *walk.classical);
      })
      .Case([&](memref::StoreOp store) {
        return applyMemRefStore(store, *walk.classical);
      })
      .Case([&](memref::LoadOp load) {
        return applyMemRefLoad(load, *walk.classical);
      })
      .Case([&](memref::CopyOp copy) {
        return applyMemRefCopy(copy, *walk.classical);
      })
      .Case([&](memref::SubViewOp subview) {
        return applyMemRefSubview(subview, *walk.classical);
      })
      .Case([&](memref::DimOp dim) -> LogicalResult {
        const auto storage = walk.classical->memrefs.find(dim.getSource());
        auto index = lookupIndex(dim.getIndex(), *walk.classical, dim);
        if (storage == walk.classical->memrefs.end() || failed(index) ||
            *index < 0 ||
            std::cmp_greater_equal(*index, storage->second->shape.size())) {
          return dim.emitError() << "classical memref dimension is unavailable "
                                    "or out of bounds";
        }
        bindInteger(dim.getResult(),
                    llvm::APInt(64, storage->second->shape[*index]),
                    *walk.classical);
        return success();
      })
      .Case([&](cbit::AllocOp alloc) {
        allocateRegister(alloc, *walk.classical);
        return success();
      })
      .Case([&](cbit::LoadOp load) {
        return loadRegister(load, *walk.classical);
      })
      .Case([&](cbit::ReadOp read) {
        return readRegister(read, *walk.classical);
      })
      .Case([&](cbit::WriteOp write) {
        return writeRegister(write, *walk.classical);
      })
      .Case([&](cbit::StoreOp store) {
        return storeRegister(store, *walk.classical);
      })
      .Case([](memref::DeallocOp) { return success(); })
      .Case([&](DelayOp delay) { return walk.qubits->remapWires(delay); })
      .Case([&](MeasureOp measureOp) -> LogicalResult {
        if constexpr (!std::is_same_v<StateDD, dd::VectorDD>) {
          return measureOp.emitError()
                 << "measurements are not supported for QCO DD functionality "
                    "construction";
        } else {
          const bool deferred =
              walk.deferredMeasurements != nullptr &&
              walk.deferredMeasurements->contains(measureOp.getOperation());
          if (walk.rng == nullptr && !deferred) {
            return measureOp.emitError()
                   << "measurements require simulate(..., rng)";
          }
          const auto q = walk.qubits->lookup(measureOp.getQubitIn());
          if (!q) {
            return measureOp.emitError()
                   << "qubit SSA value is not mapped for QCO DD construction";
          }
          if (deferred) {
            walk.classical->deferredMeasurements[measureOp.getResult()] = *q;
            walk.deferredMeasuredWires->insert(*q);
            walk.qubits->bind(measureOp.getQubitOut(), *q);
            return success();
          }
          auto bit = walk.dd->measureOneCollapsing(state, *q, *walk.rng);
          if (!bit) {
            return op.emitError(llvm::toString(bit.takeError()));
          }
          walk.classical->values[measureOp.getResult()] =
              BoolAttr::get(measureOp.getContext(), *bit == '1');
          walk.qubits->bind(measureOp.getQubitOut(), *q);
          return success();
        }
      })
      .Case([&](ResetOp resetOp) -> LogicalResult {
        if constexpr (!std::is_same_v<StateDD, dd::VectorDD>) {
          return resetOp.emitError()
                 << "resets are not supported for QCO DD functionality "
                    "construction";
        } else {
          if (walk.rng == nullptr) {
            return resetOp.emitError() << "resets require simulate(..., rng)";
          }
          const auto q = walk.qubits->lookup(resetOp.getQubitIn());
          if (!q) {
            return resetOp.emitError()
                   << "qubit SSA value is not mapped for QCO DD construction";
          }
          auto bit = walk.dd->measureOneCollapsing(state, *q, *walk.rng);
          if (!bit) {
            return op.emitError(llvm::toString(bit.takeError()));
          }
          if (*bit == '1') {
            const auto matrix = llvm::cantFail(
                makeGateDD(*walk.dd, XOp::getUnitaryMatrix(), {*q}));
            state = walk.dd->applyOperation(matrix, state);
          }
          walk.qubits->bind(resetOp.getQubitOut(), *q);
          return success();
        }
      })
      .template Case<IfOp, IndexSwitchOp, scf::IfOp, scf::IndexSwitchOp>(
          [&](Operation* branch) -> LogicalResult {
            auto selected = selectBranch(branch, walk);
            if (failed(selected)) {
              return failure();
            }
            if (*selected == nullptr) {
              return success();
            }
            if (failed(walkBlock(**selected, walk, state))) {
              return failure();
            }
            return bindValuePairs((*selected)->getTerminator()->getOperands(),
                                  branch->getResults(), walk, branch);
          })
      .Case([&](scf::ForOp forOp) -> LogicalResult {
        auto range = resolveLoop(forOp, *walk.classical);
        if (failed(range)) {
          return failure();
        }

        Block& body = *forOp.getBody();
        SmallVector<Value> carried(forOp.getInits().begin(),
                                   forOp.getInits().end());

        for (auto remaining = range->trips; !remaining.isZero();
             --remaining, range->induction += range->step) {
          auto iterArgs = body.getArguments().drop_front();
          if (failed(bindValuePairs(carried, iterArgs, walk, forOp))) {
            return failure();
          }
          bindInteger(
              body.getArgument(0),
              range->induction.trunc(range->induction.getBitWidth() - 1),
              *walk.classical);
          if (failed(walkBlock(body, walk, state))) {
            return failure();
          }
          auto yield = cast<scf::YieldOp>(body.getTerminator());
          carried.assign(yield.getOperands().begin(),
                         yield.getOperands().end());
        }
        return bindValuePairs(carried, forOp.getResults(), walk, forOp);
      })
      .Case([&](scf::WhileOp whileOp) -> LogicalResult {
        Block& before = whileOp.getBefore().front();
        Block& after = whileOp.getAfter().front();
        SmallVector<Value> carried(whileOp.getInits().begin(),
                                   whileOp.getInits().end());
        while (true) {
          if (failed(bindValuePairs(carried, before.getArguments(), walk,
                                    whileOp)) ||
              failed(walkBlock(before, walk, state))) {
            return failure();
          }
          auto condition = whileOp.getConditionOp();
          auto value =
              lookupBool(condition.getCondition(), *walk.classical, whileOp);
          if (failed(value)) {
            return failure();
          }
          if (!*value) {
            return bindValuePairs(condition.getArgs(), whileOp.getResults(),
                                  walk, whileOp);
          }
          if (walk.remainingWhileIterations == 0) {
            return whileOp.emitError("QCO DD execution exceeds the configured "
                                     "while-iteration limit");
          }
          --walk.remainingWhileIterations;
          if (failed(bindValuePairs(condition.getArgs(), after.getArguments(),
                                    walk, whileOp)) ||
              failed(walkBlock(after, walk, state))) {
            return failure();
          }
          auto yield = whileOp.getYieldOp();
          carried.assign(yield.getOperands().begin(),
                         yield.getOperands().end());
        }
      })
      .template Case<func::CallOp, CallOp>([&](auto call) -> LogicalResult {
        auto callee = walk.symbols.lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (!callee) {
          return call.emitError() << "call callee '" << call.getCallee()
                                  << "' could not be resolved";
        }
        if (callee.isDeclaration()) {
          return call.emitError() << "call callee must have a body";
        }
        Operation* calleeOp = callee.getOperation();
        if (!walk.activeCalls.insert(calleeOp).second) {
          return call.emitError()
                 << "recursive call is not supported for QCO DD "
                    "simulation";
        }
        const auto guard =
            llvm::scope_exit([&] { walk.activeCalls.erase(calleeOp); });

        if (failed(bindValuePairs(call.getArgOperands(), callee.getArguments(),
                                  walk, call))) {
          return failure();
        }

        auto returnOp = walkFunctionBody(callee, walk, state);
        if (failed(returnOp)) {
          return failure();
        }

        // Map callee return operands onto call results via the return op.
        return bindValuePairs(returnOp->getOperands(), call.getResults(), walk,
                              call);
      })
      .Case([&](CtrlOp ctrlOp) -> LogicalResult {
        if (failed(checkDeferredMeasurementUse(ctrlOp, walk))) {
          return failure();
        }
        if (auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(
                *ctrlOp.getBody())) {
          auto decoded = decodeStandardGate(inner, *walk.classical);
          if (failed(decoded)) {
            return failure();
          }
          if (*decoded) {
            auto controlQubits =
                walk.qubits->lookupRange(ctrlOp.getControlsIn(), ctrlOp);
            if (failed(controlQubits)) {
              return failure();
            }
            dd::Controls controls;
            for (dd::Qubit q : *controlQubits) {
              controls.emplace(q);
            }
            return applyDecodedStandard(ctrlOp, **decoded, controls, walk,
                                        state);
          }
        }
        return applyUnitaryMatrix(ctrlOp, walk, state);
      })
      .Case([&](UnitaryOpInterface unitary) -> LogicalResult {
        if (failed(checkDeferredMeasurementUse(unitary, walk))) {
          return failure();
        }
        auto decoded = decodeStandardGate(unitary, *walk.classical);
        if (failed(decoded)) {
          return failure();
        }
        if (*decoded) {
          return applyDecodedStandard(unitary, **decoded, {}, walk, state);
        }
        return applyUnitaryMatrix(unitary, walk, state);
      })
      .Default([&](Operation* unsupported) -> LogicalResult {
        if (isa<ub::PoisonOp>(unsupported) && unsupported->use_empty()) {
          return success();
        }
        const StringRef dialect = unsupported->getName().getDialectNamespace();
        if (dialect == arith::ArithDialect::getDialectNamespace() ||
            dialect == math::MathDialect::getDialectNamespace() ||
            isa<LLVM::FshlOp, LLVM::FshrOp>(unsupported)) {
          return applyClassicalOp(*unsupported, walk);
        }
        return unsupported->emitError()
               << "unsupported op for QCO DD construction: "
               << unsupported->getName().getStringRef();
      });
}

template <typename StateDD>
static FailureOr<func::ReturnOp>
walkFunctionBody(func::FuncOp func, WalkState& walk, StateDD& state) {
  if (!func.getBody().hasOneBlock()) {
    return func.emitError() << "QCO DD execution requires one-block functions";
  }
  Block& block = func.getBody().front();
  if (failed(walkBlock(block, walk, state))) {
    return failure();
  }
  return cast<func::ReturnOp>(block.getTerminator());
}

template <typename StateDD>
static LogicalResult walkFunction(func::FuncOp func, WalkState& walk,
                                  StateDD& state) {
  auto returnOp = walkFunctionBody(func, walk, state);
  if (failed(returnOp)) {
    return failure();
  }
  return validateReturn(*returnOp, *walk.qubits, *walk.tensors);
}

namespace {
struct PreparedState {
  QubitMap qubits;
  TensorMap tensors;
  ClassicalEnv classical;
};
} // namespace

static FailureOr<PreparedState>
prepare(func::FuncOp func, dd::Package& dd,
        const DDArgumentBindings& argumentBindings, size_t maxQubits,
        bool bindEntryAllocations = false) {
  if (func.isDeclaration() || !func.getBody().hasOneBlock()) {
    return func.emitError()
           << "QCO DD execution requires a one-block function body";
  }

  maxQubits = std::min(maxQubits, dd::Package::MAX_POSSIBLE_QUBITS);
  PreparedState prepared;
  if (failed(
          applyArgumentBindings(func, argumentBindings, prepared.classical))) {
    return failure();
  }
  QubitMap& qubits = prepared.qubits;
  for (StaticOp staticOp : func.getBody().front().getOps<StaticOp>()) {
    const auto index = static_cast<size_t>(staticOp.getIndex());
    if (index >= maxQubits) {
      return staticOp.emitError()
             << "static qubit index exceeds the supported qubit range";
    }
    const auto q = static_cast<dd::Qubit>(index);
    qubits.bind(staticOp.getQubit(), q);
    qubits.numQubits = std::max(qubits.numQubits, static_cast<size_t>(q) + 1);
  }
  if (qubits.numQubits == 0) {
    size_t next = 0;
    for (Value arg : func.getArguments()) {
      if (isa<QubitType>(arg.getType())) {
        if (next >= maxQubits) {
          return func.emitError()
                 << "QCO function exceeds the supported qubit range";
        }
        qubits.bind(arg, static_cast<dd::Qubit>(next++));
      } else if (isQTensorType(arg.getType())) {
        const auto type = cast<RankedTensorType>(arg.getType());
        int64_t size = type.getDimSize(0);
        if (type.isDynamicDim(0)) {
          const auto binding = argumentBindings.find(arg);
          if (binding == argumentBindings.end()) {
            return func.emitError()
                   << "dynamic qtensor arguments require an index extent";
          }
          size = cast<IntegerAttr>(binding->second).getValue().getSExtValue();
          if (size < 0) {
            return func.emitError()
                   << "dynamic qtensor extent must be non-negative";
          }
        }
        const auto count = static_cast<size_t>(size);
        if (count > maxQubits - next) {
          return func.emitError()
                 << "QCO function exceeds the supported qubit range";
        }
        TensorSlots slots;
        slots.reserve(count);
        for (size_t i = 0; i < count; ++i) {
          slots.emplace_back(static_cast<dd::Qubit>(next++));
        }
        prepared.tensors.bind(arg,
                              std::make_shared<TensorSlots>(std::move(slots)));
      }
    }
    qubits.numQubits = next;
  }
  if (bindEntryAllocations) {
    for (Operation& operation : func.getBody().front()) {
      if (auto alloc = dyn_cast<AllocOp>(operation)) {
        if (qubits.numQubits >= maxQubits) {
          return alloc.emitError()
                 << "QCO function exceeds the supported qubit range";
        }
        qubits.bind(alloc.getResult(),
                    static_cast<dd::Qubit>(qubits.numQubits++));
      } else if (auto tensorAlloc = dyn_cast<qtensor::AllocOp>(operation)) {
        const auto type = tensorAlloc.getResult().getType();
        if (type.isDynamicDim(0)) {
          continue;
        }
        const auto count = static_cast<size_t>(type.getDimSize(0));
        if (count > maxQubits - qubits.numQubits) {
          return tensorAlloc.emitError()
                 << "QCO function exceeds the supported qubit range";
        }
        TensorSlots slots;
        slots.reserve(count);
        for (size_t i = 0; i < count; ++i) {
          slots.emplace_back(static_cast<dd::Qubit>(qubits.numQubits++));
        }
        prepared.tensors.bind(tensorAlloc.getResult(),
                              std::make_shared<TensorSlots>(std::move(slots)));
      }
    }
  }
  if (dd.qubits() < qubits.numQubits) {
    if (auto error = dd.resize(qubits.numQubits)) {
      return func.emitError(llvm::toString(std::move(error)));
    }
  }
  return prepared;
}

FailureOr<dd::MatrixDD>
buildFunctionality(func::FuncOp func, dd::Package& dd,
                   const DDArgumentBindings& argumentBindings,
                   const DDExecutionOptions& options) {
  auto prepared = prepare(func, dd, argumentBindings, options.maxQubits,
                          /*bindEntryAllocations=*/true);
  if (failed(prepared)) {
    return failure();
  }
  QubitMap qubits = std::move(prepared->qubits);
  TensorMap tensors = std::move(prepared->tensors);
  ClassicalEnv classical = std::move(prepared->classical);
  SymbolTableCollection symbols;
  WalkState walkState{
      .qubits = &qubits,
      .tensors = &tensors,
      .classical = &classical,
      .dd = &dd,
      .rng = nullptr,
      .remainingWhileIterations = options.maxWhileIterations,
      .maxQubits =
          std::min(options.maxQubits, dd::Package::MAX_POSSIBLE_QUBITS),
      .symbols = symbols,
  };
  walkState.activeCalls.insert(func.getOperation());

  dd::MatrixDD state = dd::MatrixDD::one();
  if (failed(walkFunction(func, walkState, state))) {
    dd.decRef(state);
    return failure();
  }
  return state;
}

static FailureOr<dd::VectorDD>
simulateImpl(func::FuncOp func, const dd::VectorDD& in, dd::Package& dd,
             const PreparedState& prepared, std::mt19937_64* rng,
             const DDExecutionOptions& options, SymbolTableCollection& symbols,
             const DenseSet<Operation*>* deferredMeasurements = nullptr,
             ClassicalEnv* finalClassical = nullptr,
             DenseSet<dd::Qubit>* deferredMeasuredWires = nullptr,
             Operation** deferredMeasurementUse = nullptr,
             bool validateQuantumReturn = true,
             GateCache* gateCache = nullptr) {
  const size_t inputQubits =
      in.isTerminal() ? 0U : static_cast<size_t>(in.p->v) + 1U;
  if (inputQubits > options.maxQubits) {
    dd.decRef(in);
    return func.emitError() << "input state exceeds the supported qubit range";
  }
  if (inputQubits < prepared.qubits.numQubits) {
    dd.decRef(in);
    return func.emitError()
           << "input state has " << inputQubits << " qubits but function uses "
           << prepared.qubits.numQubits;
  }
  QubitMap qubits = prepared.qubits;
  qubits.numQubits = inputQubits;
  TensorMap tensors = prepared.tensors.clone();
  ClassicalEnv classical = prepared.classical;
  classical.deferredMeasurementUse = deferredMeasurementUse;
  WalkState walkState{
      .qubits = &qubits,
      .tensors = &tensors,
      .classical = &classical,
      .dd = &dd,
      .gates = gateCache,
      .rng = rng,
      .deferredMeasurements = deferredMeasurements,
      .deferredMeasuredWires = deferredMeasuredWires,
      .remainingWhileIterations = options.maxWhileIterations,
      .maxQubits =
          std::min(options.maxQubits, dd::Package::MAX_POSSIBLE_QUBITS),
      .symbols = symbols,
  };
  walkState.activeCalls.insert(func.getOperation());

  dd::VectorDD state = in;
  auto returnOp = walkFunctionBody(func, walkState, state);
  if (failed(returnOp) ||
      (validateQuantumReturn &&
       failed(validateReturn(*returnOp, qubits, tensors)))) {
    dd.decRef(state);
    return failure();
  }
  if (finalClassical != nullptr) {
    *finalClassical = std::move(classical);
  }
  return state;
}

FailureOr<dd::VectorDD> simulate(func::FuncOp func, const dd::VectorDD& in,
                                 dd::Package& dd, std::mt19937_64& rng,
                                 const DDArgumentBindings& argumentBindings,
                                 const DDExecutionOptions& options) {
  auto prepared = prepare(func, dd, argumentBindings, options.maxQubits);
  if (failed(prepared)) {
    dd.decRef(in);
    return failure();
  }
  SymbolTableCollection symbols;
  return simulateImpl(func, in, dd, *prepared, &rng, options, symbols);
}

FailureOr<std::vector<Attribute>>
simulateOutputs(func::FuncOp func, std::mt19937_64& rng,
                const DDArgumentBindings& argumentBindings,
                const DDExecutionOptions& options) {
  auto owner = dd::Package::create(0);
  if (!owner) {
    return func.emitError(llvm::toString(owner.takeError()));
  }
  auto& package = **owner;
  auto prepared = prepare(func, package, argumentBindings, options.maxQubits);
  if (failed(prepared)) {
    return failure();
  }
  auto initial = dd::makeZeroState(prepared->qubits.numQubits, package);
  if (!initial) {
    return func.emitError(llvm::toString(initial.takeError()));
  }
  SymbolTableCollection symbols;
  ClassicalEnv classical;
  auto state = simulateImpl(func, *initial, package, *prepared, &rng, options,
                            symbols, nullptr, &classical);
  if (failed(state)) {
    return failure();
  }
  package.decRef(*state);
  auto* terminator = func.getBody().front().getTerminator();
  std::vector<Attribute> results;
  results.reserve(terminator->getNumOperands());
  for (Value output : terminator->getOperands()) {
    if (auto reg = classical.registers.lookup(output)) {
      SmallVector<bool> bits;
      bits.reserve(reg->size());
      for (const auto& cell : *reg) {
        if (!cell.value) {
          return terminator->emitError(
              "returned bit register contains an undefined element");
        }
        bits.push_back(*cell.value);
      }
      results.push_back(DenseBoolArrayAttr::get(func.getContext(), bits));
      continue;
    }
    auto value = lookupAttribute(output, classical, terminator);
    if (failed(value)) {
      return failure();
    }
    results.push_back(*value);
  }
  return results;
}

static bool mayMeasureOrReset(func::FuncOp func, DenseSet<Operation*>& active,
                              DenseMap<Operation*, bool>& cachedResults,
                              SymbolTableCollection& symbols) {
  if (const auto it = cachedResults.find(func); it != cachedResults.end()) {
    return it->second;
  }
  if (!active.insert(func).second) {
    return true;
  }
  const auto guard = llvm::scope_exit([&] { active.erase(func); });
  const auto result = func.getBody().walk([&](Operation* op) -> WalkResult {
    if (isa<MeasureOp, ResetOp>(op)) {
      return WalkResult::interrupt();
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee || callee.isDeclaration() ||
          mayMeasureOrReset(callee, active, cachedResults, symbols)) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  const bool found = result.wasInterrupted();
  cachedResults[func] = found;
  return found;
}

static void analyzeSampling(func::FuncOp func, SamplingPlan& plan) {
  DenseMap<Operation*, bool> cachedResults;
  SymbolTableCollection symbols;
  func.getBody().walk([&](Operation* op) {
    if (isa<ResetOp>(op)) {
      plan.dynamic = true;
      return;
    }
    if (isa<MeasureOp>(op)) {
      plan.deferredMeasurements.insert(op);
      return;
    }
    auto call = dyn_cast<func::CallOp>(op);
    if (!call) {
      return;
    }
    auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    DenseSet<Operation*> active;
    if (!callee || callee.isDeclaration() ||
        mayMeasureOrReset(callee, active, cachedResults, symbols)) {
      plan.dynamic = true;
    }
  });
}

static FailureOr<SamplingPlan>
getSamplingPlan(func::FuncOp func, bool statevectorAnalysis = false) {
  Block& entry = func.getBody().front();
  SamplingPlan plan;
  auto returnOp = dyn_cast<func::ReturnOp>(entry.getTerminator());
  if (!returnOp) {
    return func.emitError()
           << "single-block QCO DD execution requires func.return";
  }

  for (Value value : returnOp.getOperands()) {
    if (isa<cbit::RegisterType>(value.getType()) ||
        value.getType().isInteger(1)) {
      plan.outputs.push_back(value);
      plan.outputWidth +=
          value.getType().isInteger(1)
              ? 1U
              : cast<cbit::RegisterType>(value.getType()).getWidth();
    } else if (!statevectorAnalysis && !isa<QubitType>(value.getType()) &&
               !isQTensorType(value.getType())) {
      return returnOp.emitError()
             << "QCO DD sampling supports only CBit registers and Boolean "
                "classical outputs";
    }
  }

  analyzeSampling(func, plan);
  return plan;
}

FailureOr<dd::VectorDD>
simulateStatevector(func::FuncOp func, dd::Package& dd,
                    const DDArgumentBindings& argumentBindings,
                    const DDExecutionOptions& options) {
  auto prepared = prepare(func, dd, argumentBindings, options.maxQubits);
  if (failed(prepared)) {
    return failure();
  }
  auto plan = getSamplingPlan(func, /*statevectorAnalysis=*/true);
  if (failed(plan)) {
    return failure();
  }
  if (plan->dynamic) {
    return func.emitError()
           << "statevector extraction supports only terminal measurements "
              "whose results are unused, returned directly, or stored in "
              "returned CBit registers";
  }
  DenseSet<dd::Qubit> measuredWires;
  Operation* deferredMeasurementUse = nullptr;
  auto initial = dd::makeZeroState(prepared->qubits.numQubits, dd);
  if (!initial) {
    return func.emitError(llvm::toString(initial.takeError()));
  }
  SymbolTableCollection symbols;
  auto state =
      simulateImpl(func, *initial, dd, *prepared, nullptr, options, symbols,
                   &plan->deferredMeasurements, nullptr, &measuredWires,
                   &deferredMeasurementUse, /*validateQuantumReturn=*/false);
  if (failed(state) && deferredMeasurementUse != nullptr) {
    return deferredMeasurementUse->emitError()
           << "statevector extraction cannot use a measurement result or "
              "measured qubit before program end";
  }
  return state;
}

FailureOr<std::vector<dd::fp>>
expectationValues(func::FuncOp func,
                  std::span<const dd::PauliObservable> observables,
                  const DDArgumentBindings& argumentBindings,
                  const DDExecutionOptions& options) {
  auto owner = dd::Package::create(0);
  if (!owner) {
    return func.emitError(llvm::toString(owner.takeError()));
  }
  auto& package = **owner;
  auto state = simulateStatevector(func, package, argumentBindings, options);
  if (failed(state)) {
    return failure();
  }
  const auto guard = llvm::scope_exit([&] { package.decRef(*state); });
  auto values = package.expectationValues(*state, observables);
  if (!values) {
    return func.emitError(llvm::toString(values.takeError()));
  }
  return std::move(*values);
}

static LogicalResult visitOutputBits(
    ArrayRef<Value> outputs, const ClassicalEnv& classical,
    function_ref<LogicalResult(const ClassicalEnv::RegisterBit&, Value)>
        visit) {
  for (Value value : llvm::reverse(outputs)) {
    const bool isScalar = value.getType().isInteger(1);
    ClassicalEnv::RegisterBit scalar;
    ArrayRef<ClassicalEnv::RegisterBit> bits;
    if (isScalar) {
      scalar = classical.lookupBit(value);
      bits = scalar;
    } else {
      const auto reg = classical.registers.find(value);
      if (reg == classical.registers.end()) {
        return emitError(value.getLoc())
               << "returned CBit register is not mapped for QCO DD simulation";
      }
      bits = *reg->second;
    }
    for (size_t i = bits.size(); i > 0; --i) {
      const size_t index = i - 1;
      const auto& cell = bits[index];
      if (!cell.value && !cell.deferredWire) {
        if (isScalar) {
          return emitError(value.getLoc()) << "returned Boolean value is not "
                                              "mapped for QCO DD simulation";
        }
        return emitError(value.getLoc())
               << "returned CBit register element " << index << " is undefined";
      }
      if (failed(visit(cell, value))) {
        return failure();
      }
    }
  }
  return success();
}

static FailureOr<std::string> encodeOutcome(ArrayRef<Value> outputs,
                                            const ClassicalEnv& classical,
                                            std::string basis,
                                            size_t outputWidth) {
  if (outputs.empty()) {
    return basis;
  }
  std::string outcome;
  outcome.reserve(outputWidth);
  if (failed(visitOutputBits(
          outputs, classical,
          [&](const auto& bit, Value value) -> LogicalResult {
            if (bit.value) {
              outcome.push_back(*bit.value ? '1' : '0');
            } else if (*bit.deferredWire < basis.size()) {
              outcome.push_back(basis[basis.size() - 1 - *bit.deferredWire]);
            } else {
              return emitError(value.getLoc())
                     << "output qubit is outside the state";
            }
            return success();
          }))) {
    return failure();
  }
  return outcome;
}

static FailureOr<std::map<std::string, size_t>>
sampleTerminalCounts(func::FuncOp func, const dd::VectorDD& state,
                     const SamplingPlan& plan, const ClassicalEnv& classical,
                     size_t shots, std::mt19937_64& rng) {
  SmallVector<dd::SamplingOutput> outputs;
  if (plan.outputs.empty()) {
    const size_t width = state.isTerminal() ? 0 : size_t{state.p->v} + 1;
    for (size_t i = width; i > 0; --i) {
      outputs.emplace_back(static_cast<dd::Qubit>(i - 1));
    }
  } else if (failed(visitOutputBits(plan.outputs, classical,
                                    [&](const auto& bit, Value) {
                                      if (bit.value) {
                                        outputs.emplace_back(*bit.value);
                                      } else {
                                        outputs.emplace_back(*bit.deferredWire);
                                      }
                                      return success();
                                    }))) {
    return failure();
  }
  auto counts = dd::Package::sampleCounts(state, outputs, shots, rng);
  if (!counts) {
    return func.emitError(llvm::toString(counts.takeError()));
  }
  return std::move(*counts);
}

static std::optional<DenseSet<Operation*>>
collectBranchingOps(func::FuncOp func) {
  DenseSet<Operation*> regions;
  DenseSet<Operation*> active;
  DenseMap<Operation*, bool> cached;
  SymbolTableCollection symbols;
  const auto collect = [&](const auto& self,
                           func::FuncOp current) -> FailureOr<bool> {
    if (!current || current.isDeclaration() ||
        !current.getBody().hasOneBlock()) {
      return failure();
    }
    if (const auto it = cached.find(current); it != cached.end()) {
      return it->second;
    }
    if (!active.insert(current).second) {
      return failure();
    }
    const auto guard = llvm::scope_exit([&] { active.erase(current); });
    bool found = false;
    const auto result = current.getBody().walk([&](Operation* op) {
      bool branches = isa<MeasureOp, ResetOp>(op);
      if (auto call = dyn_cast<func::CallOp>(op)) {
        auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        auto nested = self(self, callee);
        if (failed(nested)) {
          return WalkResult::interrupt();
        }
        branches = *nested;
        if (branches) {
          regions.insert(op);
        }
      }
      if (branches) {
        found = true;
        for (Operation* parent = op->getParentOp();
             parent != current.getOperation(); parent = parent->getParentOp()) {
          if (!isa<scf::ForOp, scf::WhileOp, IfOp, IndexSwitchOp, scf::IfOp,
                   scf::IndexSwitchOp>(parent)) {
            return WalkResult::interrupt();
          }
          regions.insert(parent);
        }
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return failure();
    }
    cached.try_emplace(current, found);
    return found;
  };
  auto found = collect(collect, func);
  if (failed(found) || !*found) {
    return std::nullopt;
  }
  return regions;
}

static FailureOr<std::map<std::string, size_t>>
sampleBranches(func::FuncOp func, dd::Package& dd, size_t shots,
               std::mt19937_64& rng, const PreparedState& prepared,
               const SamplingPlan& plan,
               const DenseSet<Operation*>& branchingOps,
               std::vector<std::string>* shotResults,
               const DDExecutionOptions& options, bool collectCounts) {
  struct Frame {
    Operation* op;
    std::optional<LoopRange> range;
  };
  struct Group {
    dd::VectorDD state;
    QubitMap qubits;
    TensorMap tensors;
    ClassicalEnv classical;
    size_t remainingWhileIterations;
    size_t count;
    SmallVector<Frame, 2> frames;
  };
  std::map<std::string, size_t> counts;
  auto initial = dd::makeZeroState(prepared.qubits.numQubits, dd);
  if (!initial) {
    return func.emitError(llvm::toString(initial.takeError()));
  }
  Group first{
      .state = *initial,
      .qubits = prepared.qubits,
      .tensors = prepared.tensors.clone(),
      .classical = prepared.classical.clone(),
      .remainingWhileIterations = options.maxWhileIterations,
      .count = shots,
  };
  Block& entry = func.getBody().front();
  SymbolTableCollection symbols;
  GateCache gateCache(dd);
  const auto visit = [&](const auto& self, Block::iterator current,
                         Group group) -> LogicalResult {
    const auto guard = llvm::scope_exit([&] { dd.decRef(group.state); });
    WalkState walk{
        .qubits = &group.qubits,
        .tensors = &group.tensors,
        .classical = &group.classical,
        .dd = &dd,
        .gates = &gateCache,
        .rng = &rng,
        .remainingWhileIterations = group.remainingWhileIterations,
        .maxQubits =
            std::min(options.maxQubits, dd::Package::MAX_POSSIBLE_QUBITS),
        .symbols = symbols,
    };
    walk.activeCalls.insert(func.getOperation());
    while (!group.frames.empty() ||
           current != entry.getTerminator()->getIterator()) {
      if (!group.frames.empty() && current->hasTrait<OpTrait::IsTerminator>()) {
        auto& frame = group.frames.back();
        if (auto forOp = dyn_cast<scf::ForOp>(frame.op)) {
          auto yield = cast<scf::YieldOp>(*current);
          auto& range = *frame.range;
          --range.trips;
          if (!range.trips.isZero()) {
            range.induction += range.step;
            if (failed(
                    bindValuePairs(yield.getOperands(),
                                   forOp.getBody()->getArguments().drop_front(),
                                   walk, forOp))) {
              return failure();
            }
            bindInteger(
                forOp.getBody()->getArgument(0),
                range.induction.trunc(range.induction.getBitWidth() - 1),
                group.classical);
            current = forOp.getBody()->begin();
            continue;
          }
          if (failed(bindValuePairs(yield.getOperands(), forOp.getResults(),
                                    walk, forOp))) {
            return failure();
          }
        } else if (auto whileOp = dyn_cast<scf::WhileOp>(frame.op)) {
          if (auto condition = dyn_cast<scf::ConditionOp>(*current)) {
            auto value =
                lookupBool(condition.getCondition(), group.classical, whileOp);
            if (failed(value)) {
              return failure();
            }
            if (*value) {
              if (walk.remainingWhileIterations == 0) {
                return whileOp.emitError("QCO DD execution exceeds the "
                                         "configured while-iteration limit");
              }
              --walk.remainingWhileIterations;
              if (failed(bindValuePairs(condition.getArgs(),
                                        whileOp.getAfterArguments(), walk,
                                        whileOp))) {
                return failure();
              }
              current = whileOp.getAfter().front().begin();
              continue;
            }
            if (failed(bindValuePairs(condition.getArgs(), whileOp.getResults(),
                                      walk, whileOp))) {
              return failure();
            }
          } else {
            auto yield = cast<scf::YieldOp>(*current);
            if (failed(bindValuePairs(yield.getOperands(),
                                      whileOp.getBeforeArguments(), walk,
                                      whileOp))) {
              return failure();
            }
            current = whileOp.getBefore().front().begin();
            continue;
          }
        } else if (failed(bindValuePairs(current->getOperands(),
                                         frame.op->getResults(), walk,
                                         frame.op))) {
          return failure();
        }
        current = std::next(frame.op->getIterator());
        group.frames.pop_back();
        continue;
      }
      Operation& op = *current;
      if (auto call = dyn_cast<func::CallOp>(op);
          call && branchingOps.contains(&op)) {
        auto callee = walk.symbols.lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (failed(bindValuePairs(call.getArgOperands(), callee.getArguments(),
                                  walk, call))) {
          return failure();
        }
        group.frames.push_back({.op = call, .range = std::nullopt});
        current = callee.getBody().front().begin();
        continue;
      }

      if (auto forOp = dyn_cast<scf::ForOp>(op);
          forOp && branchingOps.contains(&op)) {
        auto range = resolveLoop(forOp, group.classical);
        if (failed(range)) {
          return failure();
        }
        if (range->trips.isZero()) {
          if (failed(bindValuePairs(forOp.getInits(), forOp.getResults(), walk,
                                    forOp))) {
            return failure();
          }
          ++current;
          continue;
        }
        if (failed(bindValuePairs(forOp.getInits(),
                                  forOp.getBody()->getArguments().drop_front(),
                                  walk, forOp))) {
          return failure();
        }
        bindInteger(forOp.getBody()->getArgument(0),
                    range->induction.trunc(range->induction.getBitWidth() - 1),
                    group.classical);
        group.frames.push_back({
            .op = forOp,
            .range = std::move(range),
        });
        current = forOp.getBody()->begin();
        continue;
      }
      if (auto whileOp = dyn_cast<scf::WhileOp>(op);
          whileOp && branchingOps.contains(&op)) {
        if (failed(bindValuePairs(whileOp.getInits(),
                                  whileOp.getBeforeArguments(), walk,
                                  whileOp))) {
          return failure();
        }
        group.frames.push_back({
            .op = whileOp,
            .range = std::nullopt,
        });
        current = whileOp.getBefore().front().begin();
        continue;
      }
      if (isa<IfOp, IndexSwitchOp, scf::IfOp, scf::IndexSwitchOp>(op) &&
          branchingOps.contains(&op)) {
        auto selected = selectBranch(&op, walk);
        if (failed(selected)) {
          return failure();
        }
        if (*selected == nullptr) {
          ++current;
          continue;
        }
        group.frames.push_back({.op = &op, .range = std::nullopt});
        current = (*selected)->begin();
        continue;
      }
      auto measure = dyn_cast<MeasureOp>(op);
      auto reset = dyn_cast<ResetOp>(op);
      if ((!measure && !reset) || group.count == 1) {
        if (failed(applyOp(op, walk, group.state))) {
          return failure();
        }
        ++current;
        continue;
      }
      const auto q = group.qubits.lookup(measure ? measure.getQubitIn()
                                                 : reset.getQubitIn());
      if (!q) {
        return op.emitError()
               << "qubit SSA value is not mapped for QCO DD construction";
      }
      const auto [pzero, pone] =
          dd::Package::determineMeasurementProbabilities(group.state, *q);
      const auto sum = pzero + pone;
      if (std::abs(sum - 1) > 0.001) {
        return op.emitError() << "numerical instability during measurement";
      }
      const auto probabilityZero = pzero / sum;
      size_t zeroCount = 0;
      // Small groups retain the individual RNG path through the DD.
      if (group.count < 256) {
        std::uniform_real_distribution<dd::fp> dist(0., 1.);
        for (size_t i = 0; i < group.count; ++i) {
          zeroCount += dist(rng) < probabilityZero;
        }
      } else {
        zeroCount = std::binomial_distribution<size_t>(group.count,
                                                       probabilityZero)(rng);
      }
      const auto oneCount = group.count - zeroCount;
      auto advance = std::next(current);
      const auto collapse = [&](Group& branch, bool measuredZero) {
        dd.performCollapsingMeasurement(
            branch.state, *q, measuredZero ? pzero : pone, measuredZero);
        if (measure) {
          branch.classical.values[measure.getResult()] =
              BoolAttr::get(measure.getContext(), !measuredZero);
          branch.qubits.bind(measure.getQubitOut(), *q);
        } else {
          if (!measuredZero) {
            const auto matrix =
                llvm::cantFail(makeGateDD(dd, XOp::getUnitaryMatrix(), {*q}));
            branch.state = dd.applyOperation(matrix, branch.state);
          }
          branch.qubits.bind(reset.getQubitOut(), *q);
        }
      };
      if (zeroCount == 0 || oneCount == 0) {
        collapse(group, oneCount == 0);
        current = advance;
        continue;
      }
      group.remainingWhileIterations = walk.remainingWhileIterations;
      Group other{
          .state = group.state,
          .qubits = group.qubits,
          .tensors = group.tensors.clone(),
          .classical = group.classical.clone(),
          .remainingWhileIterations = walk.remainingWhileIterations,
          .count = oneCount,
          .frames = group.frames,
      };
      dd.incRef(other.state);
      group.count = zeroCount;
      collapse(group, true);
      collapse(other, false);
      // Equal nodes represent the same normalized state up to root phase.
      if (reset && group.state.p == other.state.p) {
        group.count += other.count;
        dd.decRef(other.state);
        current = advance;
        continue;
      }
      // Recurse into the smaller group to bound stack depth by log2(shots).
      if (group.count < other.count) {
        std::swap(group, other);
      }
      if (failed(self(self, advance, std::move(other)))) {
        return failure();
      }
      current = advance;
    }
    if (failed(validateReturn(cast<func::ReturnOp>(entry.getTerminator()),
                              group.qubits, group.tensors))) {
      return failure();
    }
    if (shotResults == nullptr && collectCounts) {
      auto sampled = sampleTerminalCounts(func, group.state, plan,
                                          group.classical, group.count, rng);
      if (failed(sampled)) {
        return failure();
      }
      for (const auto& [outcome, count] : *sampled) {
        counts[outcome] += count;
      }
      return success();
    }
    if (!plan.outputs.empty()) {
      auto outcome =
          encodeOutcome(plan.outputs, group.classical, {}, plan.outputWidth);
      if (failed(outcome)) {
        return failure();
      }
      if (collectCounts) {
        counts[*outcome] += group.count;
      }
      if (shotResults != nullptr) {
        shotResults->insert(shotResults->end(), group.count, *outcome);
      }
      return success();
    }
    for (size_t i = 0; i < group.count; ++i) {
      auto outcome = dd.measureAll(group.state, false, rng);
      if (!outcome) {
        return func.emitError(llvm::toString(outcome.takeError()));
      }
      if (collectCounts) {
        ++counts[*outcome];
      }
      if (shotResults != nullptr) {
        shotResults->push_back(std::move(*outcome));
      }
    }
    return success();
  };
  if (failed(visit(visit, entry.begin(), std::move(first)))) {
    return failure();
  }
  return counts;
}

static LogicalResult
sampleImpl(func::FuncOp func, dd::Package& dd, size_t shots,
           std::mt19937_64& rng, const PreparedState& prepared,
           std::vector<std::string>* shotResults, dd::VectorDD* retainedState,
           const SamplingPlan& plan, const DDExecutionOptions& options,
           std::map<std::string, size_t>* counts,
           bool* adaptiveFallback = nullptr) {
  assert((counts != nullptr || shotResults != nullptr) &&
         "missing sample destination");
  auto initial = dd::makeZeroState(prepared.qubits.numQubits, dd);
  if (!initial) {
    return func.emitError(llvm::toString(initial.takeError()));
  }
  const auto in = *initial;
  const auto inputGuard = llvm::scope_exit([&] { dd.decRef(in); });
  SymbolTableCollection symbols;
  GateCache gateCache(dd);
  const auto record = [&](const ClassicalEnv& classical,
                          std::string basis) -> LogicalResult {
    auto outcome = encodeOutcome(plan.outputs, classical, std::move(basis),
                                 plan.outputWidth);
    if (failed(outcome)) {
      return failure();
    }
    if (counts != nullptr) {
      ++(*counts)[*outcome];
    }
    if (shotResults != nullptr) {
      shotResults->push_back(std::move(*outcome));
    }
    return success();
  };

  // Only the terminal trial can request fallback to adaptive execution.
  if (adaptiveFallback != nullptr) {
    // Entry-block gates execute only once during a terminal trial.
    gateCache.uncachedBlock = &func.getBody().front();
    ClassicalEnv classical;
    DenseSet<dd::Qubit> measuredWires;
    Operation* deferredMeasurementUse = nullptr;
    dd.incRef(in);
    auto state =
        simulateImpl(func, in, dd, prepared, nullptr, options, symbols,
                     &plan.deferredMeasurements, &classical, &measuredWires,
                     &deferredMeasurementUse, true, &gateCache);
    if (succeeded(state)) {
      const auto guard = llvm::scope_exit([&] { dd.decRef(*state); });
      if (shotResults == nullptr) {
        auto sampled =
            sampleTerminalCounts(func, *state, plan, classical, shots, rng);
        if (failed(sampled)) {
          return failure();
        }
        *counts = std::move(*sampled);
      } else {
        for (size_t i = 0; i < shots; ++i) {
          auto outcome = dd.measureAll(*state, false, rng);
          if (!outcome) {
            return func.emitError(llvm::toString(outcome.takeError()));
          }
          if (failed(record(classical, std::move(*outcome)))) {
            return failure();
          }
        }
      }
      if (retainedState != nullptr) {
        *retainedState = *state;
        dd.incRef(*state);
      }
      return success();
    }
    if (deferredMeasurementUse == nullptr) {
      return failure();
    }
    *adaptiveFallback = true;
    return success();
  }

  for (size_t i = 0; i < shots; ++i) {
    ClassicalEnv classical;
    dd.incRef(in);
    auto state =
        simulateImpl(func, in, dd, prepared, &rng, options, symbols, nullptr,
                     &classical, nullptr, nullptr, true, &gateCache);
    if (failed(state)) {
      return failure();
    }
    const auto guard = llvm::scope_exit([&] { dd.decRef(*state); });
    std::string basis;
    if (plan.outputs.empty()) {
      auto outcome = dd.measureAll(*state, false, rng);
      if (!outcome) {
        return func.emitError(llvm::toString(outcome.takeError()));
      }
      basis = std::move(*outcome);
    }
    if (failed(record(classical, std::move(basis)))) {
      return failure();
    }
  }
  return success();
}

static FailureOr<std::map<std::string, size_t>>
sampleProgram(func::FuncOp func, size_t shots, std::optional<uint32_t> seed,
              const DDArgumentBindings& argumentBindings,
              std::vector<std::string>* shotResults,
              DDSamplingState* retainedState, const DDExecutionOptions& options,
              size_t requestedWorkers, bool collectCounts,
              function_ref<size_t(size_t)> requestWorkers) {
  if (retainedState != nullptr) {
    *retainedState = {};
  }
  if (shotResults != nullptr) {
    shotResults->clear();
  }
  size_t workers = shots == 0 ? 0 : workerBudget().reserve(1);
  const auto release =
      llvm::scope_exit([&] { workerBudget().release(workers); });
  auto packageResult = dd::Package::create(0);
  if (!packageResult) {
    return func.emitError(llvm::toString(packageResult.takeError()));
  }
  auto dd = std::move(*packageResult);
  const auto baseSeed = seed ? *seed : std::random_device{}();
  std::mt19937_64 rng(baseSeed);
  auto prepared = prepare(func, *dd, argumentBindings, options.maxQubits);
  if (failed(prepared)) {
    return failure();
  }
  auto plan = getSamplingPlan(func);
  if (failed(plan)) {
    return failure();
  }
  if (shots == 0) {
    return std::map<std::string, size_t>{};
  }
  if (shotResults != nullptr) {
    shotResults->reserve(shots);
  }
  std::map<std::string, size_t> counts;
  auto* histogram = collectCounts ? &counts : nullptr;
  if (!plan->dynamic) {
    bool adaptive = false;
    if (failed(sampleImpl(func, *dd, shots, rng, *prepared, shotResults,
                          retainedState != nullptr ? &retainedState->state
                                                   : nullptr,
                          *plan, options, histogram, &adaptive))) {
      return failure();
    }
    if (!adaptive) {
      if (retainedState != nullptr) {
        retainedState->dd = std::move(dd);
      }
      return counts;
    }
  }
  if (auto regions = collectBranchingOps(func)) {
    // shortcut: Shared structured-branch evaluation corrupts concurrent
    // shot groups; isolate its IR before enabling multiple workers.
    return sampleBranches(func, *dd, shots, rng, *prepared, *plan, *regions,
                          shotResults, options, collectCounts);
  }
  if (requestedWorkers == 0) {
    // Keep small jobs serial and bound repeated prefix work per package.
    requestedWorkers = std::clamp(shots / 256, size_t{1}, size_t{8});
  }
  requestedWorkers = std::min(requestedWorkers, shots);
  if (requestedWorkers > 1 && func.getContext()->isMultithreadingEnabled()) {
    workers = workerBudget().reserve(requestedWorkers, workers);
  }
  if (requestWorkers && workers > 1) {
    const size_t accepted = requestWorkers(workers);
    if (accepted == 0 || accepted > workers) {
      return func.emitError()
             << "sampling worker grant must be between 1 and " << workers;
    }
    workerBudget().release(workers - accepted);
    workers = accepted;
  }
  const size_t streamCount = seed ? requestedWorkers : workers;
  if (streamCount == 1) {
    if (failed(sampleImpl(func, *dd, shots, rng, *prepared, shotResults,
                          nullptr, *plan, options, histogram))) {
      return failure();
    }
    return counts;
  }
  SmallVector<std::unique_ptr<dd::Package>, 8> packages;
  packages.reserve(workers);
  packages.push_back(std::move(dd));
  for (size_t i = 1; i < workers; ++i) {
    auto created = dd::Package::create(prepared->qubits.numQubits);
    if (!created) {
      return func.emitError(llvm::toString(created.takeError()));
    }
    packages.push_back(std::move(*created));
  }
  const auto streams = dd::makeShotStreams(shots, streamCount, baseSeed);
  SmallVector<std::map<std::string, size_t>, 8> parts(
      collectCounts ? workers - 1 : 0);
  SmallVector<std::vector<std::string>, 8> samples(
      shotResults != nullptr ? streamCount : 0);
  const auto run = [&](size_t index, std::map<std::string, size_t>* part) {
    for (size_t i = index; i < streamCount; i += workers) {
      std::mt19937_64 streamRng(streams[i].seed);
      if (shotResults != nullptr) {
        samples[i].reserve(streams[i].shots);
      }
      if (failed(sampleImpl(func, *packages[index], streams[i].shots, streamRng,
                            *prepared,
                            shotResults != nullptr ? &samples[i] : nullptr,
                            nullptr, *plan, options, part))) {
        return failure();
      }
    }
    return success();
  };
  SmallVector<std::future<LogicalResult>, 8> tasks;
  for (size_t i = 1; i < workers; ++i) {
    tasks.push_back(std::async(std::launch::async, run, i,
                               collectCounts ? &parts[i - 1] : nullptr));
  }
  bool allSucceeded = succeeded(run(0, histogram));
  for (auto& task : tasks) {
    allSucceeded &= succeeded(task.get());
  }
  if (!allSucceeded) {
    return failure();
  }
  for (auto& sample : samples) {
    shotResults->insert(shotResults->end(),
                        std::make_move_iterator(sample.begin()),
                        std::make_move_iterator(sample.end()));
  }
  for (auto& part : parts) {
    while (!part.empty()) {
      auto entry = counts.insert(part.extract(part.begin()));
      if (!entry.inserted) {
        entry.position->second += entry.node.mapped();
      }
    }
  }
  return counts;
}

FailureOr<std::map<std::string, size_t>>
sample(func::FuncOp func, size_t shots, std::optional<uint32_t> seed,
       const DDArgumentBindings& argumentBindings,
       std::vector<std::string>* shotResults, DDSamplingState* retainedState,
       const DDExecutionOptions& options, size_t workers) {
  return sample(func, shots, seed, argumentBindings, shotResults, retainedState,
                options, workers, nullptr);
}

FailureOr<std::map<std::string, size_t>>
sample(func::FuncOp func, size_t shots, std::optional<uint32_t> seed,
       const DDArgumentBindings& argumentBindings,
       std::vector<std::string>* shotResults, DDSamplingState* retainedState,
       const DDExecutionOptions& options, size_t workers,
       function_ref<size_t(size_t)> requestWorkers) {
  return sampleProgram(func, shots, seed, argumentBindings, shotResults,
                       retainedState, options, workers, true, requestWorkers);
}

LogicalResult sampleShots(func::FuncOp func, size_t shots,
                          std::optional<uint32_t> seed,
                          std::vector<std::string>& shotResults,
                          const DDArgumentBindings& argumentBindings,
                          DDSamplingState* retainedState,
                          const DDExecutionOptions& options, size_t workers,
                          function_ref<size_t(size_t)> requestWorkers) {
  return success(succeeded(sampleProgram(func, shots, seed, argumentBindings,
                                         &shotResults, retainedState, options,
                                         workers, false, requestWorkers)));
}

} // namespace mlir::qco
