/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BV.hpp"
#include "bench/FanOut.hpp"
#include "bench/GHZ.hpp"
#include "bench/Grover.hpp"
#include "bench/GroverWeakMeasurement.hpp"
#include "bench/MagicStateDistillation.hpp"
#include "bench/ModularMultiplier.hpp"
#include "bench/Multiplexer.hpp"
#include "bench/QAOA.hpp"
#include "bench/QFT.hpp"
#include "bench/QFTAdder.hpp"
#include "bench/QPE.hpp"
#include "bench/RepeatUntilSuccess.hpp"
#include "bench/Shor.hpp"
#include "bench/Teleportation.hpp"
#include "bench/WState.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/Pauli.hpp"
#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"
#include "qdmi/Parameters.hpp"
#include "qdmi/QDMI.hpp"

#include "Array.hpp"
#include "NativeCommands.h"
#include "QDMIRuntime.h"
#include "Result.hpp"
#include "Target/PennyLane/PennyLane.h"
#include "Target/Qiskit/Qiskit.h"
#include "Target/Qiskit/QiskitVersion.h"

#include "capnp/common.h"
#include "capnp/message.h"
#include "capnp/serialize.h"
#include "kj/array.h"
#include "kj/exception.h"
#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/filesystem.h"
#include "nanobind/stl/map.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/pair.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/variant.h"
#include "nanobind/stl/vector.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

using bindings::bindResult;
using bindings::PythonCustomJobParameter;
using bindings::toJobParameters;
using bindings::unwrap;

using DenseVector = nb::ndarray<nb::numpy, std::complex<dd::fp>, nb::ndim<1>,
                                nb::c_contig, nb::device::cpu>;
using DenseMatrix = nb::ndarray<nb::numpy, std::complex<dd::fp>, nb::ndim<2>,
                                nb::c_contig, nb::device::cpu>;
using JeffSegment = nb::ndarray<nb::memview, const uint8_t, nb::ndim<1>,
                                nb::c_contig, nb::device::cpu>;

template <class T>
static void constructFromExpected(T& self, llvm::Expected<T>&& result) {
  std::construct_at(&self, unwrap(std::move(result)));
}

static void requireValid(const mlir::Program& program) {
  if (!program.isValid()) {
    throw nb::builtin_exception(
        nb::exception_type::runtime_error,
        "This compiler program has already been consumed.");
  }
}

template <class ProgramType>
[[nodiscard]] static ProgramType copyProgram(const ProgramType& program) {
  requireValid(program);
  return program.copy();
}

template <class T>
[[nodiscard]] static nb::typed<nb::list, T>
toPythonList(llvm::ArrayRef<T> values) {
  nb::list_builder result(values.size());
  for (const auto& value : values) {
    result.put(value);
  }
  return result.commit();
}

/// Run @p fn under a diagnostic handler and raise the chosen Python exception,
/// appending any emitted MLIR diagnostics to @p message.
template <nb::exception_type Exception = nb::exception_type::value_error,
          typename Fn>
static auto withDiagnostics(mlir::MLIRContext* context, const char* message,
                            Fn&& fn) {
  std::string diagnostics;
  const mlir::ScopedDiagnosticHandler handler(
      context, [&](mlir::Diagnostic& diag) {
        if (!diagnostics.empty()) {
          diagnostics.push_back('\n');
        }
        llvm::raw_string_ostream os(diagnostics);
        if (!llvm::isa<mlir::UnknownLoc>(diag.getLocation())) {
          os << diag.getLocation() << ": ";
        }
        os << diag;
        for (auto& note : diag.getNotes()) {
          os << "\nnote: ";
          if (!llvm::isa<mlir::UnknownLoc>(note.getLocation())) {
            os << note.getLocation() << ": ";
          }
          os << note;
        }
        return mlir::success();
      });
  auto result = std::forward<Fn>(fn)();
  if (mlir::failed(result)) {
    std::string full = message;
    if (!diagnostics.empty()) {
      full.append(": ").append(diagnostics);
    }
    throw nb::builtin_exception(Exception, full.c_str());
  }
  if constexpr (!std::is_same_v<decltype(result), mlir::LogicalResult>) {
    return std::move(*result);
  }
}

namespace {
template <auto Method> struct FallibleMemberAdapter;

template <class Class, class... Args,
          mlir::LogicalResult (Class::*Method)(Args...)>
struct FallibleMemberAdapter<Method> {
  static void call(Class& self, Args... args) {
    if constexpr (std::is_base_of_v<mlir::Program, Class>) {
      requireValid(self);
    }
    withDiagnostics<nb::exception_type::runtime_error>(
        self.context().get(), "Compiler action failed",
        [&] { return (self.*Method)(std::forward<Args>(args)...); });
  }
};

template <class Class, class... Args,
          mlir::LogicalResult (Class::*Method)(Args...) const>
struct FallibleMemberAdapter<Method> {
  static void call(const Class& self, Args... args) {
    if constexpr (std::is_base_of_v<mlir::Program, Class>) {
      requireValid(self);
    }
    withDiagnostics<nb::exception_type::runtime_error>(
        self.context().get(), "Compiler action failed",
        [&] { return (self.*Method)(std::forward<Args>(args)...); });
  }
};
} // namespace

[[nodiscard]] static mlir::func::FuncOp
entryFunc(const mlir::QCOProgram& program) {
  requireValid(program);
  return mlir::mqt::getEntryPoint(program.module());
}

template <class T>
static void registerParameterBinding(nb::class_<T, mlir::Program>& binding) {
  binding
      .def_prop_ro(
          "parameters",
          [](const T& program) {
            requireValid(program);
            return program.parameters();
          },
          "Named f64 scalar and fixed-length array inputs in function argument "
          "order.")
      .def(
          "bind_parameters",
          [](T& program,
             const nb::typed<nb::mapping, nb::str, mlir::ParameterValue>&
                 values,
             bool copy) -> nb::typed<nb::object, T> {
            requireValid(program);
            nb::dict snapshot;
            try {
              snapshot.update(values);
            } catch (const nb::python_error&) {
              throw nb::type_error("values must be a mapping with string keys");
            }
            std::map<std::string, mlir::ParameterValue> bindings;
            for (const auto [key, value] : snapshot) {
              std::string name;
              if (!nb::try_cast(key, name)) {
                throw nb::type_error(
                    "values must be a mapping with string keys");
              }
              // NumPy < 2.4 can coerce one-element rows to floats.
              if (nb::cast<int>(nb::getattr(value, "ndim", nb::int_(0))) > 1) {
                throw nb::value_error(
                    "array parameter values must be one-dimensional");
              }
              mlir::ParameterValue parameter;
              if (!nb::try_cast(value, parameter)) {
                throw nb::type_error(
                    "parameter values must be floats or one-dimensional "
                    "sequences of floats");
              }
              bindings.emplace(std::move(name), std::move(parameter));
            }
            auto result = copy ? nb::cast(program.copy())
                               : nb::cast(program, nb::rv_policy::reference);
            auto& bound = nb::cast<T&>(result);
            withDiagnostics(bound.module().getContext(),
                            "cannot bind parameters",
                            [&] { return bound.bindParameters(bindings); });
            return result;
          },
          "values"_a, nb::kw_only(), "copy"_a = false,
          R"pb(Bind named scalar and array parameters and return the bound program.

Binding modifies this program unless ``copy=True`` requests an independent copy.

Inputs must be f64 scalars or fixed-length, one-dimensional f64 arrays.
Supply arrays as sequences or NumPy arrays with the expected length.
Partial binding preserves unbound inputs and their source identities.
Unknown names, mismatched scalar or array values, incorrect lengths,
non-finite values, and references to the entry point raise ValueError
without changing the program.

Binding folds expressions using the bound values. Folding failures may
leave the program modified. Use ``copy=True`` to preserve the input.)pb");
}

template <class T>
static void registerInspection(nb::class_<T, mlir::Program>& binding) {
  binding
      .def(
          "inspect",
          [](const T& program) {
            requireValid(program);
            return program.inspect();
          },
          R"pb(Inspect quantum resources and static IR statistics.

Returns a :class:`QuantumProgramInfo` snapshot with gate, control-flow, and
full operation counts.)pb")
      .def(
          "num_gates",
          [](const T& program) {
            requireValid(program);
            return program.numGates();
          },
          R"pb(Return MQT Core's static gate count of the entry-point IR.

Unitary operations, measurements, and resets each count once. Barriers are
excluded. Each modifier or call counts once without expanding its body. Gates
in every control-flow region count once, regardless of runtime paths or loop
iterations.)pb")
      .def(
          "num_single_qubit_gates",
          [](const T& program) {
            requireValid(program);
            return program.numSingleQubitGates();
          },
          R"pb(Count gates acting on exactly one qubit.

Uses the counting rules of :meth:`num_gates`, including measurements and resets.)pb")
      .def(
          "num_two_qubit_gates",
          [](const T& program) {
            requireValid(program);
            return program.numTwoQubitGates();
          },
          R"pb(Count gates acting on exactly two qubits.

Uses the counting rules of :meth:`num_gates`.)pb")
      .def(
          "gate_counts",
          [](const T& program) {
            requireValid(program);
            return program.gateCounts();
          },
          R"pb(Count entry-point gates by name.

Uses the counting rules of :meth:`num_gates`. Controls on a single primitive
gate add a ``c`` per control: ``cx``, ``ccx``.
Other single-gate modifiers use ``inv(h)``, ``pow(rx)``, or ``ctrl(inv(x))``;
multiple controls use ``ctrl(2,inv(x))``. Parameters do not split buckets.
Composite bodies or unused modifier targets retain ``ctrl``, ``inv``, or
``pow``. Calls use the callee name; explicit phases use ``gphase``.)pb")
      .def(
          "control_flow_counts",
          [](const T& program) {
            requireValid(program);
            return program.controlFlowCounts();
          },
          R"pb(Count entry-point control-flow operations.

Keys are full MLIR names such as ``scf.for`` and ``qco.if``. Every region is
visited once, without expanding calls. Region terminators
such as ``scf.yield`` are excluded.)pb");
}

template <class ProgramType>
[[nodiscard]] static ProgramType copiedOrConsumed(ProgramType& program,
                                                  const bool copy) {
  requireValid(program);
  if (copy) {
    return program.copy();
  }
  return std::move(program);
}

/// Check whether @p input unambiguously looks like source text.
[[nodiscard]] static bool isSourceString(const std::string_view input) {
  auto source = input;
  while (!source.empty() &&
         std::isspace(static_cast<unsigned char>(source.front())) != 0) {
    source.remove_prefix(1);
  }
  return input.find('\n') != std::string_view::npos ||
         input.find("OPENQASM") != std::string_view::npos ||
         (source.starts_with("module") && source.size() > 6U &&
          std::isspace(static_cast<unsigned char>(source[6])) != 0);
}

namespace {
/// Python output choices include objects constructed outside the native
/// compiler.
enum class OutputFormat : uint8_t {
  QCImport = static_cast<uint8_t>(mlir::ProgramFormat::QCImport),
  QCO = static_cast<uint8_t>(mlir::ProgramFormat::QCO),
  QCOOptimized = static_cast<uint8_t>(mlir::ProgramFormat::QCOOptimized),
  QC = static_cast<uint8_t>(mlir::ProgramFormat::QC),
  OpenQASM3 = static_cast<uint8_t>(mlir::ProgramFormat::OpenQASM3),
  Jeff = static_cast<uint8_t>(mlir::ProgramFormat::Jeff),
  QIRBase = static_cast<uint8_t>(mlir::ProgramFormat::QIRBase),
  QIRAdaptive = static_cast<uint8_t>(mlir::ProgramFormat::QIRAdaptive),
  IQMJSON = static_cast<uint8_t>(mlir::ProgramFormat::IQMJSON),
  OpenQASM2 = static_cast<uint8_t>(mlir::ProgramFormat::OpenQASM2),
  Qiskit,
  QPY,
};
struct ImportedProgram {
  mlir::CompilerInput program;
  OutputFormat format;
};

struct PythonInputTypes {
  nb::object sequence =
      nb::module_::import_("collections.abc").attr("Sequence");
  nb::object pathLike = nb::module_::import_("os").attr("PathLike");
  nb::object string = nb::borrow<nb::object>(nb::str("").type());
  nb::object list = nb::borrow<nb::object>(nb::list().type());
  nb::object tuple = nb::borrow<nb::object>(nb::tuple().type());
  nb::object qiskitCircuit;

  [[nodiscard]] nb::handle quantumCircuit() {
    // Absence is retryable because Qiskit can be imported after this module.
    if (!qiskitCircuit) {
      const auto modules =
          nb::cast<nb::dict>(nb::module_::import_("sys").attr("modules"));
      const auto circuit = modules.get("qiskit.circuit", nb::none());
      if (!circuit.is_none()) {
        auto type = nb::getattr(circuit, "QuantumCircuit", nb::none());
        if (!type.is_none()) {
          qiskitCircuit = std::move(type);
        }
      }
    }
    return qiskitCircuit;
  }

  [[nodiscard]] nb::handle inputType(nb::handle item) {
    if (nb::isinstance<nb::str>(item)) {
      return string;
    }
    if (nb::hasattr(item, "__fspath__") && nb::isinstance(item, pathLike)) {
      return pathLike;
    }
    for (const auto type : {
             nb::type<mlir::QCProgram>(),
             nb::type<mlir::QCOProgram>(),
             nb::type<mlir::JeffProgram>(),
             nb::type<mlir::OpenQASMProgram>(),
         }) {
      if (nb::isinstance(item, type)) {
        return type;
      }
    }
    if (const auto type = quantumCircuit();
        type && nb::isinstance(item, type)) {
      return type;
    }
    return {};
  }
};

template <auto Function> struct PythonInputAdapter;

template <class Result, class... Args,
          Result (*Function)(PythonInputTypes&, Args...)>
struct PythonInputAdapter<Function> {
  std::shared_ptr<PythonInputTypes> types;

  Result operator()(Args... args) const {
    return Function(*types, std::forward<Args>(args)...);
  }
};
} // namespace

/// Construct a frontend program from a file path.
[[nodiscard]] static ImportedProgram
programFromPath(const std::filesystem::path& path) {
  if (path.empty()) {
    throw nb::builtin_exception(nb::exception_type::runtime_error,
                                "Input path must not be empty.");
  }

  std::error_code error;
  const auto exists = std::filesystem::exists(path, error);
  if (error) {
    throw nb::builtin_exception(
        nb::exception_type::runtime_error,
        llvm::formatv("Failed to inspect path '{0}': {1}", path.string(),
                      error.message())
            .str()
            .c_str());
  }
  if (!exists) {
    throw nb::builtin_exception(
        nb::exception_type::runtime_error,
        llvm::formatv("Input file '{0}' does not exist.", path.string())
            .str()
            .c_str());
  }
  if (!std::filesystem::is_regular_file(path, error) || error) {
    throw nb::builtin_exception(
        nb::exception_type::runtime_error,
        llvm::formatv("Input path '{0}' is not a file.", path.string())
            .str()
            .c_str());
  }

  const auto format = mlir::inputFormatForPath(path.string());
  if (!format) {
    throw nb::builtin_exception(
        nb::exception_type::runtime_error,
        llvm::formatv("Input file '{0}' has unsupported extension '{1}'.",
                      path.string(), path.extension().string())
            .str()
            .c_str());
  }
  auto program = unwrap(mlir::loadCompilerInput(path, format));
  // Default to the input representation; QCO input continues optimized.
  const auto defaultFormat =
      *format == mlir::InputFormat::OpenQASM ? OutputFormat::OpenQASM3
      : *format == mlir::InputFormat::Jeff   ? OutputFormat::Jeff
      : std::holds_alternative<mlir::QCOProgram>(program)
          ? OutputFormat::QCOOptimized
          : OutputFormat::QC;
  return {.program = std::move(program), .format = defaultFormat};
}

/// Construct a frontend program from a string containing source or path.
[[nodiscard]] static ImportedProgram
programFromString(const std::string_view input) {
  if (isSourceString(input)) {
    if (input.find("OPENQASM") != std::string_view::npos) {
      return {
          .program = unwrap(mlir::QCProgram::fromOpenQASMString(input)),
          .format = OutputFormat::OpenQASM3,
      };
    }
    return {
        .program = unwrap(mlir::QCProgram::fromMLIRString(input)),
        .format = OutputFormat::QC,
    };
  }
  return programFromPath(std::filesystem::path(input));
}

/// Convert a Python object to a compiler program.
///
/// Consume typed MLIR programs unless @p copy requests an independent copy.
/// Text, paths and external circuit objects remain borrowed.
[[nodiscard]] static ImportedProgram
programFromInput(PythonInputTypes& types, const nb::handle program,
                 const bool copy, const bool ignoreInputLayout = false) {
  if (nb::isinstance<nb::str>(program)) {
    const auto input = nb::cast<std::string_view>(program);
    const nb::gil_scoped_release release;
    return programFromString(input);
  }
  if (nb::hasattr(program, "__fspath__")) {
    const auto path = nb::cast<std::filesystem::path>(program);
    const nb::gil_scoped_release release;
    return programFromPath(path);
  }
  if (nb::isinstance<mlir::QCProgram>(program)) {
    auto& value = nb::cast<mlir::QCProgram&>(program);
    return {
        .program = copiedOrConsumed(value, copy),
        .format = OutputFormat::QC,
    };
  }
  if (nb::isinstance<mlir::QCOProgram>(program)) {
    auto& value = nb::cast<mlir::QCOProgram&>(program);
    return {
        .program = copiedOrConsumed(value, copy),
        .format = OutputFormat::QCOOptimized,
    };
  }
  if (nb::isinstance<mlir::JeffProgram>(program)) {
    auto& value = nb::cast<mlir::JeffProgram&>(program);
    return {
        .program = copiedOrConsumed(value, copy),
        .format = OutputFormat::Jeff,
    };
  }
  if (nb::isinstance<mlir::OpenQASMProgram>(program)) {
    const auto& value = nb::cast<const mlir::OpenQASMProgram&>(program);
    const nb::gil_scoped_release release;
    return {
        .program = unwrap(mlir::QCProgram::fromOpenQASMString(value.source())),
        .format = OutputFormat::OpenQASM3,
    };
  }

  if (const auto type = types.quantumCircuit();
      type && nb::isinstance(program, type)) {
    return {
        .program = bindings::qiskit::importCircuit(program, /*native=*/false,
                                                   ignoreInputLayout),
        .format = OutputFormat::Qiskit,
    };
  }
  throw nb::builtin_exception(
      nb::exception_type::runtime_error,
      llvm::formatv("Program type {0} is not supported.",
                    nb::cast<std::string>(program.type().attr("__name__")))
          .str()
          .c_str());
}

/// Resolve an open device or registered ID.
[[nodiscard]] static qdmi::Device resolveDevice(const nb::handle target) {
  if (nb::isinstance<qdmi::Device>(target)) {
    return nb::cast<qdmi::Device>(target);
  }
  if (nb::isinstance<nb::str>(target)) {
    const auto id = nb::cast<std::string>(target);
    const nb::gil_scoped_release release;
    return unwrap(qdmi::Session::openDevice(id));
  }
  throw nb::type_error("target must be a QDMI Device or registered device ID");
}

/// Lowering constraints for the requested Python representation.
[[nodiscard]] static mlir::PayloadSpecification
payloadForOutput(OutputFormat output) {
  switch (output) {
  case OutputFormat::OpenQASM2:
  case OutputFormat::OpenQASM3:
  case OutputFormat::IQMJSON:
  case OutputFormat::QIRBase:
  case OutputFormat::QIRAdaptive:
    return unwrap(mlir::PayloadSpecification::forProgramFormat(
        static_cast<mlir::ProgramFormat>(output)));
  case OutputFormat::Qiskit:
    return bindings::qiskit::payloadSpecification();
  case OutputFormat::QPY:
    return unwrap(
        mlir::payloadSpecificationForProgramFormat(QDMI_PROGRAM_FORMAT_QPY));
  default:
    // Intermediate representations have no execution transport constraints.
    return unwrap(mlir::PayloadSpecification::create(
        {.id = "mqt", .version = "1.0", .profile = ""},
        {
            {.id = mlir::ProgramCapability::FORWARD_BRANCHING.str()},
            {.id = mlir::ProgramCapability::COUNTED_ITERATION.str()},
            {.id = mlir::ProgramCapability::CONDITIONAL_LOOP.str()},
            {.id = mlir::ProgramCapability::MULTIWAY_BRANCHING.str()},
            {.id = mlir::ProgramCapability::CLASSICAL_ASSIGNMENT.str()},
        }));
  }
}

[[nodiscard]] static nb::object writeQPY(nb::handle circuit) {
  auto buffer = nb::module_::import_("io").attr("BytesIO")();
  nb::module_::import_("qiskit.qpy")
      .attr("dump")(circuit, buffer, "version"_a = mlir::mqt::QPY_VERSION);
  return buffer.attr("getvalue")();
}

[[nodiscard]] static nb::object compiledResult(mlir::CompiledProgram compiled,
                                               nb::handle program) {
  auto result = nb::cast(std::move(compiled));
  if (nb::hasattr(program, "cregs")) {
    nb::list bits;
    for (auto reg : program.attr("cregs")) {
      for (auto bit : reg) {
        bits.append(bit);
      }
    }
    const auto partitioned =
        nb::cast<bool>(bits.attr("__eq__")(program.attr("clbits")));
    nb::dict header;
    header["name"] = program.attr("name");
    header["memory_slots"] = program.attr("num_clbits");
    header["metadata"] =
        nb::module_::import_("copy").attr("deepcopy")(program.attr("metadata"));
    nb::list registers;
    for (auto reg : program.attr("cregs")) {
      nb::list item;
      item.append(reg.attr("name"));
      item.append(reg.attr("size"));
      registers.append(item);
    }
    header["creg_sizes"] = registers;
    result.attr("_qiskit_header") =
        partitioned ? nb::object(header) : nb::none();
  }
  return result;
}

/// Compile one program with an already resolved target and output default.
[[nodiscard]] static nb::object compileSingleProgram(
    PythonInputTypes& types, const nb::handle program, const nb::handle target,
    const std::optional<mlir::TargetEnvironment>& targetEnvironment,
    std::optional<mlir::TargetEnvironment>& outputEnvironment,
    std::optional<OutputFormat> output, bool copy,
    const std::string& qcoPipeline, const mlir::CompilationOptions& options,
    const bool ignoreInputLayout, const bool includeOutputLayout) {
  const bool compiledOutput =
      !output && targetEnvironment &&
      targetEnvironment->target().hasDeviceConstraints();
  if (ignoreInputLayout || !includeOutputLayout) {
    const auto circuitType = types.quantumCircuit();
    const bool qiskitInput =
        circuitType && types.inputType(program).is(circuitType);
    if (ignoreInputLayout && !qiskitInput) {
      throw nb::value_error(
          "ignore_input_layout=True requires a Qiskit circuit input");
    }
    const bool qiskitOutput =
        output ? *output == OutputFormat::Qiskit || *output == OutputFormat::QPY
               : !compiledOutput && qiskitInput;
    if (!includeOutputLayout && !qiskitOutput) {
      throw nb::value_error(
          "include_output_layout=False requires Qiskit or explicit QPY output");
    }
  }
  auto input = programFromInput(types, program, copy, ignoreInputLayout);
  if (compiledOutput) {
    auto compiled = [&] {
      const nb::gil_scoped_release release;
      return unwrap(mlir::CompiledProgram::compile(
          std::move(input.program), *targetEnvironment, options));
    }();
    return compiledResult(std::move(compiled), program);
  }

  const auto selected = output.value_or(input.format);
  if (!target.is_none() && !outputEnvironment) {
    auto payload = payloadForOutput(selected);
    if (targetEnvironment) {
      const auto& requested = targetEnvironment->payloadSpecification();
      const auto targetOutput = requested.compilerOutput();
      if (selected == OutputFormat::QC ||
          selected == OutputFormat::QCOOptimized ||
          selected == OutputFormat::Jeff ||
          (selected != OutputFormat::Qiskit &&
           targetOutput == static_cast<mlir::ProgramFormat>(selected))) {
        payload = requested;
      } else {
        payload = payload.restrictCapabilities(requested);
      }
      outputEnvironment.emplace(targetEnvironment->target(),
                                std::move(payload));
    } else {
      outputEnvironment.emplace(nb::cast<const mlir::CompilerTarget&>(target),
                                std::move(payload));
    }
  }
  // Device compilation composes input layouts; other pipelines clear them.
  const bool qiskitOutput =
      selected == OutputFormat::Qiskit || selected == OutputFormat::QPY;
  if (qiskitOutput && !outputEnvironment) {
    std::visit(
        [](const auto& value) {
          if constexpr (std::is_base_of_v<
                            mlir::Program,
                            std::remove_cvref_t<decltype(value)>>) {
            if (value.module()->hasAttr(mlir::mqt::kLayoutAttr)) {
              throw nb::builtin_exception(
                  nb::exception_type::runtime_error,
                  "Qiskit and QPY output require input without layout "
                  "metadata; use "
                  "to_qiskit() for a layout-preserving conversion");
            }
          }
        },
        input.program);
  }
  const auto nativeOutput = qiskitOutput
                                ? mlir::ProgramFormat::QC
                                : static_cast<mlir::ProgramFormat>(selected);
  auto compiled = [&] {
    const nb::gil_scoped_release release;
    auto result =
        outputEnvironment
            ? mlir::runDefaultPipeline(std::move(input.program), nativeOutput,
                                       *outputEnvironment, options)
            : mlir::runDefaultPipeline(std::move(input.program), nativeOutput,
                                       qcoPipeline, options);
    if (!result) {
      throw nb::builtin_exception(nb::exception_type::runtime_error,
                                  llvm::toString(result.takeError()).c_str());
    }
    return std::move(*result);
  }();
  if (qiskitOutput) {
    auto qc = std::move(std::get<mlir::QCProgram>(compiled));
    if (!includeOutputLayout) {
      qc.module()->removeAttr(mlir::mqt::kLayoutAttr);
    }
    auto result = selected == OutputFormat::QPY
                      ? bindings::qiskit::exportCircuitForQPY(std::move(qc))
                      : bindings::qiskit::exportCircuit(std::move(qc));
    if (input.format == OutputFormat::Qiskit) {
      result.attr("name") = program.attr("name");
      result.attr("metadata") = nb::module_::import_("copy").attr("deepcopy")(
          program.attr("metadata"));
    }
    if (selected == OutputFormat::QPY) {
      return writeQPY(result);
    }
    return result;
  }
  return nb::cast(std::move(compiled));
}

/// Compile a scalar input or a homogeneous sequence using one target snapshot.
[[nodiscard]] static nb::object compilePythonProgram(
    PythonInputTypes& types, const nb::handle program, const nb::handle target,
    std::optional<OutputFormat> output, bool copy,
    const std::string& qcoPipeline,
    const std::optional<mlir::CompilationOptions>& suppliedOptions,
    const bool ignoreInputLayout, const bool includeOutputLayout) {
  const auto options = suppliedOptions.value_or(mlir::CompilationOptions{});
  if (!target.is_none() && qcoPipeline != "mqt-qco-default") {
    throw nb::value_error(
        "A custom QCO pipeline cannot be combined with a target");
  }
  if (!target.is_none() &&
      (output == OutputFormat::QCImport || output == OutputFormat::QCO)) {
    throw nb::value_error(
        "QC_IMPORT and raw QCO output stop before target compilation");
  }

  const bool compilerTarget = nb::isinstance<mlir::CompilerTarget>(target);
  const bool environmentTarget =
      nb::isinstance<mlir::TargetEnvironment>(target);
  const bool deviceTarget =
      nb::isinstance<qdmi::Device>(target) || nb::isinstance<nb::str>(target);
  std::optional<nb::tuple> programs;
  const bool builtinSequence =
      program.type().is(types.list) || program.type().is(types.tuple);
  if (!nb::isinstance<nb::str>(program) &&
      !nb::hasattr(program, "__fspath__") &&
      !nb::isinstance<mlir::Program>(program) &&
      !nb::isinstance<mlir::OpenQASMProgram>(program) &&
      !nb::isinstance<nb::bytes>(program) &&
      !nb::isinstance<nb::bytearray>(program) &&
      !nb::isinstance<nb::memoryview>(program) &&
      (builtinSequence || nb::isinstance(program, types.sequence))) {
    if (builtinSequence || !types.inputType(program)) {
      programs.emplace(program);
      if (!programs->empty()) {
        const nb::handle first = (*programs)[0];
        const auto type = types.inputType(first);
        for (size_t i = 0; i < programs->size(); ++i) {
          const nb::handle item = (*programs)[i];
          if (!type || (!item.type().is(first.type()) &&
                        !types.inputType(item).is(type))) {
            throw nb::type_error(
                llvm::formatv("Program sequences must contain one supported "
                              "input kind; invalid element at index {0}",
                              i)
                    .str()
                    .c_str());
          }
        }
      }
    }
  }

  if (programs && options.traceFile) {
    throw nb::value_error(
        "trace_file requires a scalar program input; compile each program "
        "separately with its own trace file");
  }

  std::optional<mlir::TargetEnvironment> targetEnvironment;
  if (deviceTarget) {
    const auto device = resolveDevice(target);
    const nb::gil_scoped_release release;
    targetEnvironment = unwrap(mlir::targetEnvironmentFromDevice(device));
  } else if (environmentTarget) {
    targetEnvironment = nb::cast<const mlir::TargetEnvironment&>(target);
  } else if (!target.is_none() && nb::hasattr(target, "_environment") &&
             nb::isinstance<mlir::TargetEnvironment>(
                 target.attr("_environment"))) {
    targetEnvironment =
        nb::cast<const mlir::TargetEnvironment&>(target.attr("_environment"));
  } else if (!target.is_none() && !compilerTarget) {
    targetEnvironment.emplace(
        bindings::qiskit::importTargetEnvironment(target, std::nullopt, false));
  }
  if (targetEnvironment &&
      targetEnvironment->payloadSpecification().format().id == "qiskit") {
    output = output.value_or(OutputFormat::Qiskit);
  }

  std::optional<mlir::TargetEnvironment> outputEnvironment;
  if (!programs) {
    return compileSingleProgram(
        types, program, target, targetEnvironment, outputEnvironment, output,
        copy, qcoPipeline, options, ignoreInputLayout, includeOutputLayout);
  }
  nb::list_builder results(programs->size());
  for (const auto item : *programs) {
    results.put(compileSingleProgram(
        types, item, target, targetEnvironment, outputEnvironment, output, copy,
        qcoPipeline, options, ignoreInputLayout, includeOutputLayout));
  }
  return results.commit();
}

[[nodiscard]] static nb::object serializeProgram(const nb::handle program,
                                                 const nb::handle target) {
  auto native = nb::isinstance<mlir::QCProgram>(program)
                    ? nb::cast<const mlir::QCProgram&>(program).copy()
                    : bindings::qiskit::importCircuit(program, true);
  auto compiled = [&] {
    if (nb::isinstance<mlir::TargetEnvironment>(target)) {
      const auto& environment =
          nb::cast<const mlir::TargetEnvironment&>(target);
      const nb::gil_scoped_release release;
      return unwrap(
          mlir::CompiledProgram::serialize(std::move(native), environment));
    }
    const auto device = resolveDevice(target);
    const nb::gil_scoped_release release;
    return unwrap(mlir::CompiledProgram::serialize(std::move(native), device));
  }();
  return compiledResult(std::move(compiled), program);
}

[[nodiscard]] static qdmi::Job
submitProgram(PythonInputTypes& types, const nb::handle program,
              const nb::handle target, int64_t numShots,
              std::optional<QDMI_Program_Format> programFormat,
              std::optional<uint32_t> seed,
              const std::optional<PythonCustomJobParameter>& custom1,
              const std::optional<PythonCustomJobParameter>& custom2,
              const std::optional<PythonCustomJobParameter>& custom3,
              const std::optional<PythonCustomJobParameter>& custom4,
              const std::optional<PythonCustomJobParameter>& custom5,
              const std::optional<mlir::CompilationOptions>& options) {
  if (numShots < 0) {
    throw nb::value_error("num_shots must be nonnegative");
  }
  const auto device = resolveDevice(target);
  const auto parameters =
      toJobParameters(static_cast<size_t>(numShots), seed, custom1, custom2,
                      custom3, custom4, custom5);
  if (nb::isinstance<mlir::CompiledProgram>(program)) {
    if (options) {
      throw nb::value_error(
          "Compilation options do not apply to an already compiled program");
    }
    const auto& compiled = nb::cast<const mlir::CompiledProgram&>(program);
    if (programFormat && *programFormat != compiled.programFormat()) {
      throw nb::value_error(
          "program_format conflicts with the compiled payload");
    }
    const nb::gil_scoped_release release;
    return unwrap(mlir::submitProgram(device, compiled, parameters));
  }
  auto input = programFromInput(types, program, true).program;
  const nb::gil_scoped_release release;
  return unwrap(
      mlir::submitProgram(device, std::move(input), parameters, programFormat,
                          options.value_or(mlir::CompilationOptions{})));
}

template <class Function>
[[nodiscard]] static auto withQCOProgram(PythonInputTypes& types,
                                         const nb::handle program,
                                         Function&& function) {
  if (nb::isinstance<mlir::QCOProgram>(program)) {
    return std::forward<Function>(function)(
        nb::cast<const mlir::QCOProgram&>(program));
  }
  auto compiled = [&] {
    auto input = programFromInput(types, program, true).program;
    const nb::gil_scoped_release release;
    return unwrap(
        mlir::runDefaultPipeline(std::move(input), mlir::ProgramFormat::QCO));
  }();
  return std::forward<Function>(function)(std::get<mlir::QCOProgram>(compiled));
}

[[nodiscard]] static dd::MatrixDD
buildQCOFunctionality(const mlir::QCOProgram& program, dd::Package& ddPackage) {
  auto func = entryFunc(program);
  return withDiagnostics(
      func.getContext(), "cannot build DD functionality for this QCO program",
      [&] { return mlir::qco::buildFunctionality(func, ddPackage); });
}

[[nodiscard]] static dd::VectorDD simulateQCO(const mlir::QCOProgram& program,
                                              const dd::VectorDD& initialState,
                                              dd::Package& ddPackage,
                                              std::optional<uint32_t> seed) {
  if (dd::VectorDD::trackingRequired(initialState) &&
      !ddPackage.getRootSet<dd::vNode>().contains(initialState)) {
    throw nb::value_error(
        "initial_state must have a live reference in dd_package");
  }
  auto func = entryFunc(program);
  std::mt19937_64 rng(seed ? *seed : std::random_device{}());
  return withDiagnostics(
      func.getContext(), "cannot simulate this QCO program",
      [&] { return mlir::qco::simulate(func, initialState, ddPackage, rng); });
}

[[nodiscard]] static std::map<std::string, size_t>
sampleQCO(const mlir::QCOProgram& program, size_t shots,
          std::optional<uint32_t> seed) {
  auto func = entryFunc(program);
  return withDiagnostics(func.getContext(), "cannot sample this QCO program",
                         [&] { return mlir::qco::sample(func, shots, seed); });
}

[[nodiscard]] static std::vector<dd::fp> expectationValuesQCO(
    const mlir::QCOProgram& program,
    const std::vector<std::map<std::string, dd::fp>>& observables) {
  llvm::SmallVector<dd::PauliObservable> nativeObservables;
  nativeObservables.reserve(observables.size());
  for (const auto& observable : observables) {
    auto& terms = nativeObservables.emplace_back();
    terms.reserve(observable.size());
    for (const auto& [paulis, coefficient] : observable) {
      terms.push_back({.paulis = paulis, .coefficient = coefficient});
    }
  }
  auto func = entryFunc(program);
  const nb::gil_scoped_release release;
  return withDiagnostics(
      func.getContext(), "cannot evaluate expectations for this QCO program",
      [&] { return mlir::qco::expectationValues(func, nativeObservables); });
}

[[nodiscard]] static DenseVector toDenseVector(const dd::VectorDD& state) {
  if (!state.isTerminal()) {
    const auto numQubits = static_cast<size_t>(state.p->v) + 1U;
    if (numQubits >= std::numeric_limits<size_t>::digits ||
        (size_t{1} << numQubits) >
            std::numeric_limits<size_t>::max() / sizeof(std::complex<dd::fp>)) {
      throw nb::value_error(
          "dense statevector dimensions exceed addressable memory");
    }
  }
  return bindings::ownedArray(unwrap(dd::getVector(state)));
}

[[nodiscard]] static DenseMatrix toDenseMatrix(const dd::MatrixDD& matrix,
                                               size_t numQubits) {
  if (numQubits >= std::numeric_limits<size_t>::digits) {
    throw nb::value_error("dense unitary dimensions exceed addressable memory");
  }

  const size_t dim = size_t{1} << numQubits;
  if (dim >
      std::numeric_limits<size_t>::max() / sizeof(std::complex<dd::fp>) / dim) {
    throw nb::value_error("dense unitary dimensions exceed addressable memory");
  }
  auto dataPtr = std::make_unique<dd::CVec>(dim * dim);
  auto* const data = dataPtr->data();
  unwrap(dd::traverseMatrix(
      matrix, std::complex<dd::fp>{1., 0.}, 0ULL, 0ULL,
      [data, dim](size_t i, size_t j, const std::complex<dd::fp>& value) {
        data[i * dim + j] = value;
      },
      numQubits));
  const nb::capsule owner(dataPtr.get(), [](void* ptr) noexcept {
    delete static_cast<dd::CVec*>(ptr);
  });
  [[maybe_unused]] const auto* const releasedDataPtr = dataPtr.release();
  return DenseMatrix(data, {dim, dim}, owner);
}

[[nodiscard]] static DenseMatrix
buildDenseFunctionality(PythonInputTypes& types, const nb::handle program) {
  return withQCOProgram(types, program, [](const mlir::QCOProgram& qco) {
    auto ddPackage = unwrap(dd::Package::create(0));
    const auto matrix = buildQCOFunctionality(qco, *ddPackage);
    return toDenseMatrix(matrix, ddPackage->qubits());
  });
}

template <class Payload>
[[nodiscard]] static qdmi::Job
executeQIR(const Payload& payload, QDMI_Program_Format format, size_t shots,
           std::optional<uint32_t> seed) {
  const nb::gil_scoped_release release;
  auto device = unwrap(qdmi::openDDSIMDevice());
  qdmi::JobParameters parameters{.shots = shots, .seed = seed};
  auto job = unwrap(device.submitJob(payload, format, parameters));
  unwrap(job.wait());
  if (unwrap(job.check()) != QDMI_JOB_STATUS_DONE) {
    throw std::runtime_error(
        "QIR execution failed; check the profile and supported operations");
  }
  return job;
}

[[nodiscard]] static qdmi::Job
executeQIRProgram(const mlir::QIRProgram& program, size_t shots,
                  std::optional<uint32_t> seed) {
  auto copy = copyProgram(program);
  llvm::SmallVector<char> buffer;
  llvm::raw_svector_ostream stream(buffer);
  withDiagnostics(program.context().get(), "cannot export QIR",
                  [&] { return std::move(copy).intoBitcode(stream); });
  const auto format = program.profile() == mlir::QIRProfile::Base
                          ? QDMI_PROGRAM_FORMAT_QIRBASEMODULE
                          : QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE;
  return executeQIR(std::as_bytes(std::span(buffer)), format, shots, seed);
}

[[nodiscard]] static std::optional<qdmi::Job>
executeQIRInput(nb::handle program, size_t shots,
                std::optional<uint32_t> seed) {
  if (nb::isinstance<mlir::QIRProgram>(program)) {
    return executeQIRProgram(nb::cast<const mlir::QIRProgram&>(program), shots,
                             seed);
  }
  if (nb::isinstance<nb::bytes>(program)) {
    const auto bytes = nb::borrow<nb::bytes>(program);
    const llvm::StringRef payload(static_cast<const char*>(bytes.data()),
                                  bytes.size());
    const auto format = [&] {
      const nb::gil_scoped_release release;
      return unwrap(mlir::detectQIRFormat(payload));
    }();
    return executeQIR(std::as_bytes(std::span(payload.data(), payload.size())),
                      *format, shots, seed);
  }
  if (nb::isinstance<nb::str>(program)) {
    const auto payload = nb::cast<std::string_view>(program);
    const auto format = [&] {
      const nb::gil_scoped_release release;
      return unwrap(mlir::detectQIRFormat(payload, true));
    }();
    if (format) {
      // Python's UTF-8 storage includes the QDMI text terminator.
      return executeQIR(
          std::as_bytes(std::span(payload.data(), payload.size() + 1)), *format,
          shots, seed);
    }
  }
  return std::nullopt;
}

[[nodiscard]] static DenseVector qirState(const qdmi::Job& job) {
  return bindings::readResultArray<std::complex<dd::fp>>(
      job, QDMI_JOB_RESULT_STATEVECTOR_DENSE, 0);
}

[[nodiscard]] static DenseVector simulateDense(PythonInputTypes& types,
                                               const nb::handle program) {
  if (auto job = executeQIRInput(program, 0, std::nullopt)) {
    return qirState(*job);
  }
  return withQCOProgram(types, program, [](const mlir::QCOProgram& qco) {
    auto ddPackage = unwrap(dd::Package::create(0));
    auto func = entryFunc(qco);
    const auto state = withDiagnostics(
        func.getContext(), "cannot simulate this QCO program",
        [&] { return mlir::qco::simulateStatevector(func, *ddPackage); });
    return toDenseVector(state);
  });
}

[[nodiscard]] static std::map<std::string, size_t>
sample(PythonInputTypes& types, const nb::handle program, size_t shots,
       std::optional<uint32_t> seed) {
  // DDSIM runs zero-shot jobs as statevector simulations; zero samples need
  // no run.
  if (shots == 0) {
    return {};
  }
  if (auto job = executeQIRInput(program, shots, seed)) {
    const nb::gil_scoped_release release;
    return unwrap(job->getCounts());
  }
  return withQCOProgram(types, program, [&](const mlir::QCOProgram& qco) {
    return sampleQCO(qco, shots, seed);
  });
}

[[nodiscard]] static std::vector<dd::fp> expectationValues(
    PythonInputTypes& types, const nb::handle program,
    const std::vector<std::map<std::string, dd::fp>>& observables) {
  return withQCOProgram(types, program, [&](const mlir::QCOProgram& qco) {
    return expectationValuesQCO(qco, observables);
  });
}

template <class Benchmark>
[[nodiscard]] static mlir::QCProgram
generateBenchmark(const Benchmark& benchmark) {
  auto generated = bench::generate(benchmark);
  if (mlir::failed(generated)) {
    throw nb::builtin_exception(nb::exception_type::runtime_error,
                                "failed to generate benchmark");
  }
  return std::move(*generated);
}

[[nodiscard]] static llvm::Expected<std::string>
exportQPY(mlir::QCProgram program) {
  const nb::gil_scoped_acquire acquire;
  try {
    auto circuit = bindings::qiskit::exportCircuitForQPY(std::move(program));
    auto data = nb::cast<nb::bytes>(writeQPY(circuit));
    return std::string(data.c_str(), data.size());
  } catch (const nb::python_error& error) {
    // A Python failure does not mean that the target rejects the program.
    return llvm::createStringError(error.what());
  } catch (const std::exception& error) {
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument), error.what());
  }
}

// NOLINTNEXTLINE(misc-use-internal-linkage): module entry point.
void registerMLIR(nb::module_& m) {
  m.doc() = "MQT Core MLIR compiler bindings.";
  const auto metadata = nb::module_::import_("importlib.metadata");
  bool qpyAvailable = false;
  try {
    const auto version = metadata.attr("version")("qiskit");
    if (nb::isinstance<nb::str>(version) &&
        bindings::qiskit::supportsVersion(nb::cast<std::string>(version))) {
      mlir::setQPYExporter(&exportQPY);
      qpyAvailable = true;
    }
  } catch (const nb::python_error& error) {
    if (!error.matches(metadata.attr("PackageNotFoundError"))) {
      throw;
    }
  }

  nb::module_::import_("typing");
  const auto inputTypes = std::make_shared<PythonInputTypes>();
  [[maybe_unused]] const auto initialQiskitType = inputTypes->quantumCircuit();

#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  m.def("_generate_benchmark", &generateBenchmark<bench::TYPE>, "benchmark"_a, \
        "Generate the QC program for a benchmark instance.");
#include "bench/BenchmarkFamilies.inc"

  nb::enum_<mlir::QIRProfile>(m, "QIRProfile", "QIR target profiles.")
      .value("BASE", mlir::QIRProfile::Base, "The QIR Base Profile.")
      .value("ADAPTIVE", mlir::QIRProfile::Adaptive,
             "The QIR Adaptive Profile.");
  nb::enum_<OutputFormat>(m, "OutputFormat", "Default compiler output formats.")
      .value("QC_IMPORT", OutputFormat::QCImport,
             "QC directly after frontend import.")
      .value("QCO", OutputFormat::QCO,
             "QCO immediately after conversion, before optimization.")
      .value("QCO_OPTIMIZED", OutputFormat::QCOOptimized,
             "QCO after the configured optimization pipeline.")
      .value("QC", OutputFormat::QC, "QC after the optimized QCO round trip.")
      .value("OPENQASM2", OutputFormat::OpenQASM2,
             "OpenQASM 2 with bound parameters.")
      .value("OPENQASM3", OutputFormat::OpenQASM3,
             "OpenQASM 3 after the optimized QCO round trip.")
      .value("IQM_JSON", OutputFormat::IQMJSON,
             "An IQM circuit for an explicit physical target.")
      .value("JEFF", OutputFormat::Jeff, "Serializable ``jeff`` MLIR.")
      .value("QIR_BASE", OutputFormat::QIRBase, "QIR for the Base Profile.")
      .value("QIR_ADAPTIVE", OutputFormat::QIRAdaptive,
             "QIR for the Adaptive Profile.")
      .value("QISKIT", OutputFormat::Qiskit, "A Qiskit QuantumCircuit.")
      .value("QPY", OutputFormat::QPY, "A QPY 17 binary circuit.");

  nb::enum_<mlir::PayloadEncoding>(m, "PayloadEncoding",
                                   "Text or binary program encoding.")
      .value("TEXT", mlir::PayloadEncoding::Text)
      .value("BINARY", mlir::PayloadEncoding::Binary);

  nb::class_<mlir::PayloadFormat>(
      m, "PayloadFormat",
      "Selected program format and accepted receiver versions.")
      .def(nb::init<std::string, std::string, std::string,
                    mlir::PayloadEncoding>(),
           "format_id"_a, "version"_a, "profile"_a = "",
           "encoding"_a = mlir::PayloadEncoding::Text)
      .def_rw("format_id", &mlir::PayloadFormat::id)
      .def_rw("version", &mlir::PayloadFormat::version)
      .def_rw("profile", &mlir::PayloadFormat::profile)
      .def_rw("encoding", &mlir::PayloadFormat::encoding);

  auto programConstraint =
      nb::class_<mlir::ProgramConstraint>(
          m, "ProgramConstraint", "One limit on a supported program feature.")
          .def(nb::init<std::string, uint64_t>(), "constraint_id"_a, "value"_a)
          .def_rw("constraint_id", &mlir::ProgramConstraint::id)
          .def_rw("value", &mlir::ProgramConstraint::value);
  programConstraint.attr("MAX_NESTING_DEPTH") =
      mlir::ProgramConstraint::MAX_NESTING_DEPTH.str();
  programConstraint.attr("MAX_ITERATION_COUNT") =
      mlir::ProgramConstraint::MAX_ITERATION_COUNT.str();
  programConstraint.attr("MAX_CASE_COUNT") =
      mlir::ProgramConstraint::MAX_CASE_COUNT.str();

  auto programCapability =
      nb::class_<mlir::ProgramCapability>(
          m, "ProgramCapability",
          "One program feature supported for execution.")
          .def(nb::init<std::string, uint64_t,
                        std::vector<mlir::ProgramConstraint>>(),
               "capability_id"_a, "value"_a = 0,
               "constraints"_a = std::vector<mlir::ProgramConstraint>{})
          .def_rw("capability_id", &mlir::ProgramCapability::id)
          .def_rw("value", &mlir::ProgramCapability::value)
          .def_rw("constraints", &mlir::ProgramCapability::constraints);
  programCapability.attr("CLASSICAL_ASSIGNMENT") =
      mlir::ProgramCapability::CLASSICAL_ASSIGNMENT.str();
  programCapability.attr("FORWARD_BRANCHING") =
      mlir::ProgramCapability::FORWARD_BRANCHING.str();
  programCapability.attr("COUNTED_ITERATION") =
      mlir::ProgramCapability::COUNTED_ITERATION.str();
  programCapability.attr("CONDITIONAL_LOOP") =
      mlir::ProgramCapability::CONDITIONAL_LOOP.str();
  programCapability.attr("MULTIWAY_BRANCHING") =
      mlir::ProgramCapability::MULTIWAY_BRANCHING.str();

  nb::class_<mlir::PayloadSpecification>(
      m, "PayloadSpecification", nb::is_generic(),
      nb::sig("class PayloadSpecification(typing.Generic[_TargetResultT_co])"),
      R"pb(The format and program features selected for execution.

A device may accept several formats with different restrictions. This object
records one selection: its format, version, encoding, and allowed features,
such as branches or loops. Pair it with a :class:`CompilerTarget` in a
:class:`TargetEnvironment` to compile for that combination.)pb")
      .def(
          "__init__",
          [](mlir::PayloadSpecification& self, mlir::PayloadFormat format,
             std::vector<mlir::ProgramCapability> capabilities,
             const bool optionalCapabilitiesKnown) {
            constructFromExpected(self, mlir::PayloadSpecification::create(
                                            std::move(format),
                                            std::move(capabilities),
                                            optionalCapabilitiesKnown));
          },
          "payload_format"_a,
          "capabilities"_a = std::vector<mlir::ProgramCapability>{},
          "optional_capabilities_known"_a = false)
      .def_static(
          "from_program_format",
          [](QDMI_Program_Format format) {
            return unwrap(mlir::payloadSpecificationForProgramFormat(format));
          },
          "program_format"_a,
          "The compiler-supported baseline features for a QDMI program format.")
      .def_prop_ro(
          "format",
          [](const mlir::PayloadSpecification& environment) {
            return environment.format();
          },
          "The selected program format and accepted receiver versions.")
      .def_prop_ro(
          "capabilities",
          [](const mlir::PayloadSpecification& environment) {
            return toPythonList(environment.capabilities());
          },
          "The program features allowed by this specification.")
      .def_prop_ro("optional_capabilities_known",
                   &mlir::PayloadSpecification::optionalCapabilitiesKnown,
                   "Whether optional capability metadata is complete.");

  auto compilerTarget = nb::class_<mlir::CompilerTarget>(
      m, "CompilerTarget", R"pb(Immutable MQT compiler target.

A target describes the hardware facts used during compilation without opening
a device connection. Connectivity can be all-to-all or an explicit list of
connections. Native operations can be unrestricted or listed individually with
their supported sites and parameters. Use a :class:`TargetEnvironment` to combine
these hardware facts with the format and program features accepted for execution.)pb");

  auto durationUnit = nb::class_<mlir::CompilerTarget::DurationUnit>(
      compilerTarget, "DurationUnit", "Unit for raw target timing metadata.");
  durationUnit
      .def(
          "__init__",
          [](mlir::CompilerTarget::DurationUnit& self, std::string unit,
             const double scaleFactor) {
            constructFromExpected(self,
                                  mlir::CompilerTarget::DurationUnit::create(
                                      std::move(unit), scaleFactor));
          },
          "unit"_a, "scale_factor"_a)
      .def_prop_ro(
          "unit",
          [](const mlir::CompilerTarget::DurationUnit& value) {
            return std::string_view(value.unit());
          },
          "The reported duration unit.")
      .def_prop_ro("scale_factor",
                   &mlir::CompilerTarget::DurationUnit::scaleFactor,
                   "The multiplier applied to raw timing values.");

  auto targetSite = nb::class_<mlir::CompilerTarget::Site>(
      compilerTarget, "Site", nb::pooled(),
      "A hardware site and its optional metadata.");
  targetSite
      .def(
          "__init__",
          [](mlir::CompilerTarget::Site& self,
             const mlir::CompilerTarget::SiteId siteId,
             std::optional<std::string> name, const std::optional<uint64_t> t1,
             const std::optional<uint64_t> t2) {
            constructFromExpected(self, mlir::CompilerTarget::Site::create(
                                            siteId, std::move(name), t1, t2));
          },
          "site_id"_a, "name"_a = nb::none(), "t1"_a = nb::none(),
          "t2"_a = nb::none())
      .def_prop_ro("id", &mlir::CompilerTarget::Site::id,
                   "The target-defined nonnegative site identifier.")
      .def_prop_ro(
          "name",
          [](const mlir::CompilerTarget::Site& site) {
            const auto name = site.name();
            return name ? std::optional<std::string_view>(*name) : std::nullopt;
          },
          "The reported site name, if available.")
      .def_prop_ro("t1", &mlir::CompilerTarget::Site::t1,
                   "The raw T1 coherence time, if available.")
      .def_prop_ro("t2", &mlir::CompilerTarget::Site::t2,
                   "The raw T2 coherence time, if available.");

  auto siteTuple = nb::class_<mlir::CompilerTarget::SiteTuple>(
      compilerTarget, "SiteTuple",
      "A supported ordered placement with optional calibration.");
  siteTuple
      .def(
          "__init__",
          [](mlir::CompilerTarget::SiteTuple& self,
             const std::vector<mlir::CompilerTarget::SiteId>& sites,
             const std::optional<uint64_t> duration,
             const std::optional<double> fidelity) {
            constructFromExpected(self, mlir::CompilerTarget::SiteTuple::create(
                                            sites, duration, fidelity));
          },
          "sites"_a, "duration"_a = nb::none(), "fidelity"_a = nb::none())
      .def_prop_ro(
          "sites",
          [](const mlir::CompilerTarget::SiteTuple& tuple) {
            return toPythonList(tuple.sites());
          },
          "The ordered target site identifiers.")
      .def_prop_ro("duration", &mlir::CompilerTarget::SiteTuple::duration,
                   "The raw operation duration, if available.")
      .def_prop_ro("fidelity", &mlir::CompilerTarget::SiteTuple::fidelity,
                   "The operation fidelity, if available.");

  nb::implicitly_convertible<std::vector<mlir::CompilerTarget::SiteId>,
                             mlir::CompilerTarget::SiteTuple>();

  nb::enum_<mlir::CompilerTarget::OperationCapability::Arity::Kind>(
      compilerTarget, "OperationArityKind",
      "How an operation capability accepts qubit widths.")
      .value("FIXED",
             mlir::CompilerTarget::OperationCapability::Arity::Kind::Fixed)
      .value("VARIADIC",
             mlir::CompilerTarget::OperationCapability::Arity::Kind::Variadic);

  auto operationArity =
      nb::class_<mlir::CompilerTarget::OperationCapability::Arity>(
          compilerTarget, "OperationArity", "Accepted operation qubit widths.");
  operationArity
      .def_static("fixed",
                  &mlir::CompilerTarget::OperationCapability::Arity::fixed,
                  "value"_a, "Create an exact operation arity.")
      .def_static("variadic",
                  &mlir::CompilerTarget::OperationCapability::Arity::variadic,
                  "minimum"_a,
                  R"pb(Create an operation arity with an inclusive minimum.

Capability construction requires a positive minimum.)pb")
      .def_prop_ro("kind",
                   &mlir::CompilerTarget::OperationCapability::Arity::kind,
                   "The arity kind.")
      .def_prop_ro("value",
                   &mlir::CompilerTarget::OperationCapability::Arity::value,
                   "The exact arity or inclusive variadic minimum.")
      .def("accepts",
           &mlir::CompilerTarget::OperationCapability::Arity::accepts,
           "width"_a, "Whether this arity accepts a concrete width.");

  auto targetOperation = nb::class_<mlir::CompilerTarget::OperationCapability>(
      compilerTarget, "OperationCapability", nb::pooled(),
      "A target operation capability, calibration, and ordered "
      "applicability.");
  targetOperation
      .def(
          "__init__",
          [](mlir::CompilerTarget::OperationCapability& self, std::string name,
             const mlir::CompilerTarget::OperationCapability::Arity arity,
             const size_t numParameters,
             std::optional<std::vector<mlir::CompilerTarget::SiteTuple>>
                 siteTuples,
             const std::optional<uint64_t> duration,
             const std::optional<double> fidelity,
             std::vector<std::optional<double>> fixedParameters,
             std::optional<std::string> canonicalName,
             std::vector<std::optional<
                 mlir::CompilerTarget::OperationCapability::ParameterBounds>>
                 parameterBounds) {
            constructFromExpected(
                self,
                mlir::CompilerTarget::OperationCapability::create(
                    std::move(name), arity, numParameters,
                    std::move(siteTuples)
                        .value_or(
                            std::vector<mlir::CompilerTarget::SiteTuple>{}),
                    duration, fidelity, std::move(fixedParameters),
                    std::move(canonicalName), std::move(parameterBounds)));
          },
          "name"_a, "arity"_a, "num_parameters"_a, "site_tuples"_a = nb::none(),
          "duration"_a = nb::none(), "fidelity"_a = nb::none(), nb::kw_only(),
          "fixed_parameters"_a = std::vector<std::optional<double>>{},
          "canonical_name"_a = nb::none(),
          "parameter_bounds"_a = std::vector<std::optional<
              mlir::CompilerTarget::OperationCapability::ParameterBounds>>{})
      .def(
          "__init__",
          [](mlir::CompilerTarget::OperationCapability& self, std::string name,
             const size_t arity, const size_t numParameters,
             std::optional<std::vector<mlir::CompilerTarget::SiteTuple>>
                 siteTuples,
             const std::optional<uint64_t> duration,
             const std::optional<double> fidelity,
             std::vector<std::optional<double>> fixedParameters,
             std::optional<std::string> canonicalName,
             std::vector<std::optional<
                 mlir::CompilerTarget::OperationCapability::ParameterBounds>>
                 parameterBounds) {
            constructFromExpected(
                self,
                mlir::CompilerTarget::OperationCapability::create(
                    std::move(name), arity, numParameters,
                    std::move(siteTuples)
                        .value_or(
                            std::vector<mlir::CompilerTarget::SiteTuple>{}),
                    duration, fidelity, std::move(fixedParameters),
                    std::move(canonicalName), std::move(parameterBounds)));
          },
          "name"_a, "arity"_a, "num_parameters"_a, "site_tuples"_a = nb::none(),
          "duration"_a = nb::none(), "fidelity"_a = nb::none(), nb::kw_only(),
          "fixed_parameters"_a = std::vector<std::optional<double>>{},
          "canonical_name"_a = nb::none(),
          "parameter_bounds"_a = std::vector<std::optional<
              mlir::CompilerTarget::OperationCapability::ParameterBounds>>{})
      .def_prop_ro(
          "name",
          [](const mlir::CompilerTarget::OperationCapability& operation) {
            return std::string_view(operation.name());
          },
          "The exact reported operation name.")
      .def_prop_ro(
          "canonical_name",
          [](const mlir::CompilerTarget::OperationCapability& operation) {
            return std::string_view(operation.canonicalName());
          },
          "The normalized compiler operation name.")
      .def_prop_ro("arity", &mlir::CompilerTarget::OperationCapability::arity,
                   "The accepted operation arity.")
      .def_prop_ro("num_parameters",
                   &mlir::CompilerTarget::OperationCapability::numParameters,
                   "The number of real-valued parameters.")
      .def_prop_ro(
          "site_tuples",
          [](const mlir::CompilerTarget::OperationCapability& operation) {
            return toPythonList(operation.siteTuples());
          },
          "Supported ordered placements with optional calibration; empty means "
          "general applicability.")
      .def_prop_ro(
          "parameter_bounds",
          [](const mlir::CompilerTarget::OperationCapability& operation) {
            return toPythonList(operation.parameterBounds());
          },
          "Inclusive parameter intervals; None leaves a parameter unbounded.")
      .def_prop_ro(
          "fixed_parameters",
          [](const mlir::CompilerTarget::OperationCapability& operation) {
            return toPythonList(operation.fixedParameters());
          },
          R"pb(Fixed values or None per parameter; empty means unrestricted.

Constants use absolute tolerance 1e-15 without angle wrapping.)pb")
      .def_prop_ro("duration",
                   &mlir::CompilerTarget::OperationCapability::duration,
                   "The raw default duration, if available.")
      .def_prop_ro("fidelity",
                   &mlir::CompilerTarget::OperationCapability::fidelity,
                   "The default fidelity, if available.");

  auto qiskit = m.def_submodule("_qiskit", "Qiskit backend integration.");
  qiskit.def("backend_target", &bindings::qiskit::backendTarget,
             "environment"_a, "description"_a,
             nb::sig("def backend_target(environment: "
                     "mqt.core.mlir.TargetEnvironment, description: str) -> "
                     "qiskit.transpiler.Target | None"),
             R"pb(Build the Qiskit transpiler target of a device environment.

Args:
    environment: Device target and payload capabilities.
    description: Description of the Qiskit target.

Returns:
    The native operations on computational sites with their calibration, and
    the supported control flow, or None if no site supports single-qubit gates
    and measurement.)pb");

  nb::enum_<mlir::CompilerTarget::GateKind>(
      compilerTarget, "GateKind", "Recognized native gate capability.")
      .value("U", mlir::CompilerTarget::GateKind::U)
      .value("X", mlir::CompilerTarget::GateKind::X)
      .value("SX", mlir::CompilerTarget::GateKind::SX)
      .value("RZ", mlir::CompilerTarget::GateKind::RZ)
      .value("RX", mlir::CompilerTarget::GateKind::RX)
      .value("RY", mlir::CompilerTarget::GateKind::RY)
      .value("R", mlir::CompilerTarget::GateKind::R)
      .value("RXX", mlir::CompilerTarget::GateKind::RXX)
      .value("RYY", mlir::CompilerTarget::GateKind::RYY)
      .value("RZX", mlir::CompilerTarget::GateKind::RZX)
      .value("RZZ", mlir::CompilerTarget::GateKind::RZZ)
      .value("ISWAP", mlir::CompilerTarget::GateKind::ISWAP)
      .value("CZ", mlir::CompilerTarget::GateKind::CZ)
      .value("CX", mlir::CompilerTarget::GateKind::CX)
      .value("ECR", mlir::CompilerTarget::GateKind::ECR)
      .value("SQRTISWAP", mlir::CompilerTarget::GateKind::SQRTISWAP);

  nb::enum_<mlir::CompilerTarget::SingleQubitBasis>(
      compilerTarget, "SingleQubitBasis",
      "Recognized target-wide single-qubit synthesis basis.")
      .value("U", mlir::CompilerTarget::SingleQubitBasis::U)
      .value("ZSXX", mlir::CompilerTarget::SingleQubitBasis::ZSXX)
      .value("R", mlir::CompilerTarget::SingleQubitBasis::R)
      .value("GPI", mlir::CompilerTarget::SingleQubitBasis::GPI)
      .value("XZX", mlir::CompilerTarget::SingleQubitBasis::XZX)
      .value("XYX", mlir::CompilerTarget::SingleQubitBasis::XYX)
      .value("ZYZ", mlir::CompilerTarget::SingleQubitBasis::ZYZ)
      .value("ZXZ", mlir::CompilerTarget::SingleQubitBasis::ZXZ);

  nb::enum_<mlir::CompilerTarget::AngleSupport>(
      compilerTarget, "AngleSupport",
      "Angle domain used by native entangler synthesis.")
      .value("FIXED", mlir::CompilerTarget::AngleSupport::Fixed)
      .value("UNRESTRICTED", mlir::CompilerTarget::AngleSupport::Unrestricted)
      .value("ZERO_TO_HALF_PI",
             mlir::CompilerTarget::AngleSupport::ZeroToHalfPi);

  nb::class_<mlir::CompilerTarget::Entangler>(
      compilerTarget, "Entangler",
      "A native synthesis entangler and its angle support.")
      .def_ro("gate", &mlir::CompilerTarget::Entangler::gate,
              "The native gate kind.")
      .def_prop_ro("parameterized",
                   &mlir::CompilerTarget::Entangler::parameterized,
                   "Whether synthesis can vary the entangler angle.")
      .def_ro("angles", &mlir::CompilerTarget::Entangler::angles,
              "The angle domain used by synthesis.");

  auto synthesisBasis = nb::class_<mlir::CompilerTarget::SynthesisBasis>(
      compilerTarget, "SynthesisBasis",
      "One synthesis basis usable across the complete target.");
  synthesisBasis
      .def_ro("single_qubit",
              &mlir::CompilerTarget::SynthesisBasis::singleQubit,
              "The single-qubit synthesis basis.")
      .def_ro("entangler", &mlir::CompilerTarget::SynthesisBasis::entangler,
              "The two-qubit entangler, or None when none is usable.");

  nb::enum_<mlir::CompilerTarget::Connectivity::Kind>(
      compilerTarget, "ConnectivityKind", "The target connectivity model.")
      .value("ALL_TO_ALL", mlir::CompilerTarget::Connectivity::Kind::AllToAll)
      .value("EXPLICIT", mlir::CompilerTarget::Connectivity::Kind::Explicit);

  auto connectivity = nb::class_<mlir::CompilerTarget::Connectivity>(
      compilerTarget, "Connectivity", "A target connectivity model.");
  connectivity
      .def(
          "__init__",
          [](mlir::CompilerTarget::Connectivity& self,
             const std::vector<mlir::CompilerTarget::Coupling>& couplings) {
            new (&self) mlir::CompilerTarget::Connectivity(
                mlir::CompilerTarget::Connectivity::fromCouplings(couplings));
          },
          "couplings"_a, "Create an explicit connectivity model.")
      .def_static("all_to_all", &mlir::CompilerTarget::Connectivity::allToAll,
                  "Create an all-to-all connectivity model.")
      .def_prop_ro("kind", &mlir::CompilerTarget::Connectivity::kind,
                   "The connectivity model.")
      .def_prop_ro(
          "couplings",
          [](const mlir::CompilerTarget::Connectivity& value) {
            return toPythonList(value.couplings());
          },
          "The explicit couplings, if present.");

  nb::enum_<mlir::CompilerTarget::NativeOperations::Kind>(
      compilerTarget, "NativeOperationsKind",
      "The native-operation support model.")
      .value("UNRESTRICTED",
             mlir::CompilerTarget::NativeOperations::Kind::Unrestricted)
      .value("EXPLICIT",
             mlir::CompilerTarget::NativeOperations::Kind::Explicit);

  auto nativeOperations = nb::class_<mlir::CompilerTarget::NativeOperations>(
      compilerTarget, "NativeOperations", "Native-operation support.");
  nativeOperations
      .def(
          "__init__",
          [](mlir::CompilerTarget::NativeOperations& self,
             const std::vector<mlir::CompilerTarget::OperationCapability>&
                 operations) {
            new (&self) mlir::CompilerTarget::NativeOperations(
                mlir::CompilerTarget::NativeOperations::fromOperations(
                    operations));
          },
          "operations"_a, "Create explicit native-operation support.")
      .def_static("from_qiskit", &bindings::qiskit::importNativeOperations,
                  "source"_a, nb::kw_only(), "operation_names"_a = nb::none(),
                  nb::sig("def from_qiskit(source: qiskit.transpiler.Target | "
                          "qiskit.providers.BackendV2, *, operation_names: "
                          "collections.abc.Iterable[str] | None = None) -> "
                          "mqt.core.mlir.CompilerTarget.NativeOperations"),
                  "Import gate capabilities and parameter constraints, "
                  "ignoring physical placement.\n\n"
                  "Unsupported explicit selections raise ValueError; otherwise "
                  "they warn and are omitted.")
      .def_static("unrestricted",
                  &mlir::CompilerTarget::NativeOperations::unrestricted,
                  "Create unrestricted native-operation support.")
      .def_prop_ro("kind", &mlir::CompilerTarget::NativeOperations::kind,
                   "The native-operation support model.")
      .def_prop_ro(
          "operations",
          [](const mlir::CompilerTarget::NativeOperations& value) {
            return toPythonList(value.operations());
          },
          "The explicit operations, if present.");

  compilerTarget
      .def_static(
          "for_gate_set",
          [](mlir::CompilerTarget::NativeOperations operations) {
            return unwrap(
                mlir::CompilerTarget::forGateSet(std::move(operations)));
          },
          "native_operations"_a,
          "Create a gate-set target without device constraints.")
      .def_prop_ro(
          "has_device_constraints", &mlir::CompilerTarget::hasDeviceConstraints,
          "Whether compilation assigns program qubits to device sites.")
      .def(
          "__init__",
          [](mlir::CompilerTarget& self, const size_t numSites,
             mlir::CompilerTarget::Connectivity connectivity,
             mlir::CompilerTarget::NativeOperations nativeOperations,
             std::optional<mlir::CompilerTarget::DurationUnit> durationUnit) {
            constructFromExpected(self, mlir::CompilerTarget::create(
                                            numSites, std::move(connectivity),
                                            std::move(nativeOperations),
                                            std::move(durationUnit)));
          },
          "num_sites"_a, nb::kw_only(), "connectivity"_a, "native_operations"_a,
          "duration_unit"_a = nb::none())
      .def(
          "__init__",
          [](mlir::CompilerTarget& self, std::string name,
             const size_t numSites,
             mlir::CompilerTarget::Connectivity connectivity,
             mlir::CompilerTarget::NativeOperations nativeOperations,
             std::optional<mlir::CompilerTarget::DurationUnit> durationUnit) {
            constructFromExpected(
                self, mlir::CompilerTarget::create(std::move(name), numSites,
                                                   std::move(connectivity),
                                                   std::move(nativeOperations),
                                                   std::move(durationUnit)));
          },
          "name"_a, "num_sites"_a, nb::kw_only(), "connectivity"_a,
          "native_operations"_a, "duration_unit"_a = nb::none())
      .def(
          "__init__",
          [](mlir::CompilerTarget& self,
             std::vector<mlir::CompilerTarget::Site> sites,
             mlir::CompilerTarget::Connectivity connectivity,
             mlir::CompilerTarget::NativeOperations nativeOperations,
             std::optional<mlir::CompilerTarget::DurationUnit> durationUnit) {
            constructFromExpected(
                self, mlir::CompilerTarget::create(std::move(sites),
                                                   std::move(connectivity),
                                                   std::move(nativeOperations),
                                                   std::move(durationUnit)));
          },
          "sites"_a, nb::kw_only(), "connectivity"_a, "native_operations"_a,
          "duration_unit"_a = nb::none())
      .def(
          "__init__",
          [](mlir::CompilerTarget& self, std::string name,
             std::vector<mlir::CompilerTarget::Site> sites,
             mlir::CompilerTarget::Connectivity connectivity,
             mlir::CompilerTarget::NativeOperations nativeOperations,
             std::optional<mlir::CompilerTarget::DurationUnit> durationUnit) {
            constructFromExpected(self, mlir::CompilerTarget::create(
                                            std::move(name), std::move(sites),
                                            std::move(connectivity),
                                            std::move(nativeOperations),
                                            std::move(durationUnit)));
          },
          "name"_a, "sites"_a, nb::kw_only(), "connectivity"_a,
          "native_operations"_a, "duration_unit"_a = nb::none())
      .def(
          "__str__",
          [](const mlir::CompilerTarget& target) {
            auto context = mlir::createCompilerContext();
            std::string result;
            llvm::raw_string_ostream stream(result);
            stream << target.materialize(*context);
            return result;
          },
          "Serialize the target as a typed MLIR attribute.")
      .def_static(
          "from_device",
          [](const qdmi::Device& device) {
            auto target = [&device] {
              const nb::gil_scoped_release release;
              return mlir::compilerTargetFromDevice(device);
            }();
            return unwrap(std::move(target));
          },
          "device"_a, "Snapshot a circuit-model QDMI device.")
      .def_static("from_qiskit", &bindings::qiskit::importTarget, "source"_a,
                  nb::kw_only(), "operation_names"_a = nb::none(),
                  "name"_a = nb::none(),
                  nb::sig("def from_qiskit(source: qiskit.transpiler.Target | "
                          "qiskit.providers.BackendV2, *, operation_names: "
                          "collections.abc.Iterable[str] | None = None, "
                          "name: str | None = None) -> CompilerTarget"),
                  R"pb(Snapshot native operations and connectivity from Qiskit.

Args:
    source: Qiskit Target or BackendV2. Physical import requires a known positive qubit count.
    operation_names: Qiskit Target operation names to retain. Default device
        discovery includes CX, CY, and CZ among controlled gates. Explicitly
        select additional supported controls by name.
    name: Override the target name. By default, use the backend name when
        source is a BackendV2; a Target produces an unnamed snapshot.

Returns:
    An independent compiler target. Unrepresentable gates are omitted with
    warnings when operation_names is not set. Device targets retain available
    gate fidelities, durations, and qubit coherence times.

Raises:
    TypeError: If source is neither a Target nor a BackendV2.
    ValueError: If the selected operations or connectivity cannot be represented.)pb")
      .def_static(
          "from_device_id",
          [](const std::string& deviceId, const nb::kwargs& sessionParameters) {
            const auto device = nb::cast<qdmi::Device>(
                nb::module_::import_("mqt.core.qdmi")
                    .attr("open_device")(deviceId, **sessionParameters));
            auto target = [&device] {
              const nb::gil_scoped_release release;
              return mlir::compilerTargetFromDevice(device);
            }();
            return unwrap(std::move(target));
          },
          "device_id"_a, "session_parameters"_a,
          "Open a device through :func:`mqt.core.qdmi.open_device` and "
          "snapshot its compiler target.")
      .def_prop_ro(
          "name",
          [](const mlir::CompilerTarget& target) {
            const auto name = target.name();
            return name ? std::optional<std::string_view>(*name) : std::nullopt;
          },
          "The target name, if available.")
      .def_prop_ro("duration_unit", &mlir::CompilerTarget::durationUnit,
                   "The target timing unit, if available.")
      .def_prop_ro(
          "placeable_sites", &mlir::CompilerTarget::placeableSites,
          "Sites supporting a compiler-targetable single-qubit gate.\n\n"
          "If the target supports measurement, these sites must also "
          "support readout.")
      .def_prop_ro(
          "max_site_id", &mlir::CompilerTarget::maxSiteId,
          "The largest physical site ID, or None for a gate-set target.")
      .def_prop_ro("num_sites", &mlir::CompilerTarget::numSites,
                   "The number of target sites.")
      .def_prop_ro(
          "sites",
          [](const mlir::CompilerTarget& target) {
            return toPythonList(target.sites());
          },
          "Detailed sites in compiler-vertex order.")
      .def_prop_ro("connectivity_kind", &mlir::CompilerTarget::connectivityKind,
                   "The target connectivity model.")
      .def_prop_ro(
          "couplings",
          [](const mlir::CompilerTarget& target) {
            return toPythonList(target.couplings());
          },
          "Canonical undirected couplings in target site IDs.")
      .def_prop_ro("native_operations_kind",
                   &mlir::CompilerTarget::nativeOperationsKind,
                   "The target native-operation support model.")
      .def_prop_ro(
          "operations",
          [](const mlir::CompilerTarget& target) {
            return toPythonList(target.operations());
          },
          "Operation capabilities in reported order.")
      .def_prop_ro(
          "supported_gates",
          [](const mlir::CompilerTarget& target) {
            return toPythonList(target.supportedGates());
          },
          "Recognized native gates supported by the target.")
      .def_prop_ro("synthesis_basis", &mlir::CompilerTarget::synthesisBasis,
                   nb::rv_policy::copy,
                   "A target-wide single-qubit basis with an optional "
                   "entangler, or None when no single-qubit basis is usable.")
      .def(
          "supports_operation",
          [](const mlir::CompilerTarget& target, const std::string_view name,
             const size_t arity, const std::optional<size_t> numParameters,
             const std::optional<std::vector<mlir::CompilerTarget::SiteId>>&
                 sites,
             const std::vector<std::optional<double>>& parameters) {
            if (sites) {
              return target.supportsOperation(name, arity, numParameters,
                                              *sites, parameters);
            }
            return target.supportsOperation(name, arity, numParameters,
                                            std::nullopt, parameters);
          },
          "name"_a, "arity"_a, "num_parameters"_a = nb::none(),
          "sites"_a = nb::none(), nb::kw_only(),
          "parameters"_a.sig("()") = std::vector<std::optional<double>>{},
          R"pb(Check whether the target supports an operation.

Args:
    name: Operation name. Recognized aliases are normalized.
    arity: Number of qubits used by the operation.
    num_parameters: Number of real-valued parameters. None accepts any count.
    sites: Ordered target site IDs. None checks support on any placement.
    parameters: Known parameter values. Omitted or None values require
        unrestricted support.)pb");

  nb::class_<mlir::TargetEnvironment>(
      m, "TargetEnvironment", nb::is_generic(),
      nb::sig("class TargetEnvironment(typing.Generic[_TargetResultT_co])"),
      R"pb(A compiler target paired with an execution format and its restrictions.

The target describes available gates and connectivity. The payload specification
describes how the program will be represented and which classical operations and
control flow it may use. Keep the environment to compile several programs for
the same combination, or create one from a device with :meth:`from_device`.)pb")
      .def(nb::init<mlir::CompilerTarget, mlir::PayloadSpecification>(),
           "target"_a, "payload_specification"_a)
      .def_static(
          "from_qiskit", &bindings::qiskit::importTargetEnvironment, "source"_a,
          nb::kw_only(), "native_num_qubits"_a = nb::none(), "strict"_a = false,
          nb::sig(
              "def from_qiskit(source: qiskit.transpiler.Target | "
              "qiskit.providers.BackendV2, *, native_num_qubits: int | None "
              "= None, strict: bool = False) -> "
              "TargetEnvironment[qiskit.circuit.QuantumCircuit]"),
          R"pb(Snapshot a Qiskit target and its output capabilities.

Args:
    source: Qiskit Target or BackendV2.
    native_num_qubits: Build a gate-set target without device placement.
        Pass the circuit's positive width to skip wider gates. None retains
        the device topology.
    strict: Raise ValueError for an applicable gate or constraint that MQT Core
        cannot represent. By default, warn and omit unsupported gates.

Returns:
    The compiler target and supported Qiskit program features.)pb")
      .def_static(
          "from_device",
          [](const nb::handle device,
             std::optional<QDMI_Program_Format> programFormat) {
            const auto resolved = resolveDevice(device);
            const nb::gil_scoped_release release;
            return unwrap(
                mlir::targetEnvironmentFromDevice(resolved, programFormat));
          },
          "device"_a, nb::kw_only(), "program_format"_a = nb::none(),
          nb::sig("def from_device(device: mqt.core.qdmi.Device | str, *, "
                  "program_format: mqt.core.qdmi.ProgramFormat | None = None) "
                  "-> TargetEnvironment[CompiledProgram]"),
          "Snapshot a QDMI device and select its execution format.")
      .def_prop_ro("target", &mlir::TargetEnvironment::target,
                   "The compiler target.")
      .def_prop_ro(
          "payload_specification",
          &mlir::TargetEnvironment::payloadSpecification,
          "The selected execution format and supported program features.");

  auto program = nb::class_<mlir::Program>(
      m, "Program", R"pb(Base class for a typed MLIR compiler program.

Programs own their MLIR module. Conversions can consume a program; use
``is_valid`` to check whether it can still be used.)pb");
  program
      .def_prop_ro("is_valid", &mlir::Program::isValid,
                   "Whether this program still owns its module.")
      .def(
          "operation_counts",
          [](const mlir::Program& value) {
            requireValid(value);
            return value.operationCounts();
          },
          R"pb(Count every operation by its full MLIR name.

Includes the root module, helper functions, modifier bodies, terminators,
and nested modules.)pb")
      .def_prop_ro(
          "ir",
          [](const mlir::Program& value) {
            requireValid(value);
            return value.str();
          },
          "The textual MLIR representation of this program.")
      .def(
          "__str__",
          [](const mlir::Program& value) {
            requireValid(value);
            return value.str();
          },
          "Return the textual MLIR representation of this program.");

  nb::class_<mlir::MappingOptions>(m, "MappingOptions",
                                   "Native mapping controls.")
      .def(nb::init<std::optional<size_t>, size_t, size_t, size_t,
                    std::string>(),
           nb::kw_only(), "trials"_a = nb::none(),
           "iterations"_a = mlir::MappingOptions{}.iterations,
           "lookahead"_a = mlir::MappingOptions{}.lookahead,
           "search_memory_limit"_a = mlir::MappingOptions{}.searchMemoryLimit,
           "placement_ranking"_a = mlir::MappingOptions{}.placementRanking)
      .def_rw("trials", &mlir::MappingOptions::trials,
              "Positive trial count; None uses the available logical CPU "
              "count, with a minimum of 8.")
      .def_rw("iterations", &mlir::MappingOptions::iterations,
              "Forward/backward refinement rounds; zero scores each start "
              "directly.")
      .def_rw("lookahead", &mlir::MappingOptions::lookahead,
              "Additional two-qubit gates considered during routing; zero "
              "disables lookahead.")
      .def_rw(
          "search_memory_limit", &mlir::MappingOptions::searchMemoryLimit,
          R"pb(Estimated node and layout bytes per routing search, per concurrent trial.

Zero disables node expansion. Container overhead, caches, and IR are extra.)pb")
      .def_rw("placement_ranking", &mlir::MappingOptions::placementRanking,
              R"pb(Post-synthesis calibrated CZ placement ranking.

Use ``none`` to retain direct placement without ranking (the default),
``direct`` to enumerate directly, or ``patterns`` for the twelve-cycle selector.
Unsupported programs or missing calibration retain their placement.)pb");

  nb::class_<mlir::CompilationOptions>(m, "CompilationOptions",
                                       R"pb(Shared compiler controls.

An explicit seed overrides all compiler randomness; None preserves pass defaults and custom pipeline seeds.)pb")
      .def(nb::init<std::optional<uint64_t>, bool, bool, mlir::MappingOptions,
                    std::optional<std::filesystem::path>>(),
           nb::kw_only(), "seed"_a = nb::none(), "enable_timing"_a = false,
           "enable_statistics"_a = false, "mapping"_a = mlir::MappingOptions{},
           "trace_file"_a = nb::none())
      .def_rw("seed", &mlir::CompilationOptions::seed)
      .def_rw("enable_timing", &mlir::CompilationOptions::enableTiming)
      .def_rw("enable_statistics", &mlir::CompilationOptions::enableStatistics)
      .def_rw("mapping", &mlir::CompilationOptions::mapping)
      .def_rw(
          "trace_file", &mlir::CompilationOptions::traceFile,
          R"pb(File for a Chrome trace of the native compilation, or None to disable tracing.

The trace records MLIR actions, such as pass runs and pattern applications.
Each call overwrites the file. Program sequences reject this option.)pb");

  nb::class_<mlir::QuantumProgramInfo>(
      m, "QuantumProgramInfo", R"pb(Quantum resources and static IR statistics.

Use :meth:`QCProgram.inspect` or :meth:`QCOProgram.inspect` to collect a snapshot.)pb")
      .def_ro("num_qubits", &mlir::QuantumProgramInfo::numQubits,
              R"pb(Declared quantum capacity.

Counts allocated qubits or distinct static site IDs. ``None`` means the width
is unknown. Resource inspection includes helper functions and excludes nested
modules; it describes declared capacity rather than peak live width.)pb")
      .def_ro("static_qubits", &mlir::QuantumProgramInfo::staticQubits,
              R"pb(Sorted distinct physical site IDs.

Includes declarations in helper functions and excludes nested modules.)pb")
      .def_ro("has_control_flow", &mlir::QuantumProgramInfo::hasControlFlow,
              R"pb(Whether the module contains control flow.

Includes branches and region-control operations in helper functions, but
excludes nested modules.)pb")
      .def_ro("num_gates", &mlir::QuantumProgramInfo::numGates,
              "MQT Core's static entry-point gate count.\n\nSee "
              ":meth:`QCProgram.num_gates`.")
      .def_ro("num_single_qubit_gates",
              &mlir::QuantumProgramInfo::numSingleQubitGates,
              "Static single-qubit gate count.\n\n"
              "See :meth:`QCProgram.num_single_qubit_gates`.")
      .def_ro("num_two_qubit_gates",
              &mlir::QuantumProgramInfo::numTwoQubitGates,
              "Static two-qubit gate count.\n\n"
              "See :meth:`QCProgram.num_two_qubit_gates`.")
      .def_ro(
          "gate_counts", &mlir::QuantumProgramInfo::gateCounts,
          "Entry-point gate histogram.\n\nSee :meth:`QCProgram.gate_counts`.")
      .def_ro("control_flow_counts",
              &mlir::QuantumProgramInfo::controlFlowCounts,
              "Entry-point control-flow histogram.\n\n"
              "See :meth:`QCProgram.control_flow_counts`.")
      .def_ro("operation_counts", &mlir::QuantumProgramInfo::operationCounts,
              "Full module operation histogram.\n\n"
              "See :meth:`Program.operation_counts`.");

  auto qcProgram = nb::class_<mlir::QCProgram, mlir::Program>(
      m, "QCProgram", nb::pooled(), R"pb(A compiler program in the QC dialect.

QC programs use reference semantics and represent frontend quantum programs
before conversion to QCO.)pb");
  qcProgram
      .def_static("from_mlir_str", bindResult(&mlir::QCProgram::fromMLIRString),
                  "source"_a,
                  "Parse QC MLIR with a function marked ``mqt.entry_point``.")
      .def_static(
          "from_mlir_file", bindResult(&mlir::QCProgram::fromMLIRFile),
          "path"_a,
          "Read a QC MLIR file with a function marked ``mqt.entry_point``.")
      .def_static(
          "from_quake",
          [](const std::variant<std::string_view, nb::bytes>& source) {
            const auto* bytes = std::get_if<nb::bytes>(&source);
            const auto data =
                bytes == nullptr
                    ? std::get<std::string_view>(source)
                    : std::string_view{bytes->c_str(), bytes->size()};
            const nb::gil_scoped_release release;
            return unwrap(mlir::QCProgram::fromQuakeString(data));
          },
          "source"_a,
          R"pb(Import a specialized CUDA-Q kernel as a QC program.

The kernel must have one straight-line entry point with statically sized qubit
allocations and terminal measurements. A measurement may precede operations on
other qubits. The result register contains the measured qubits in allocation
order. Importing the program does not require CUDA-Q to be installed.

Args:
    source: Generic Quake MLIR assembly as text or UTF-8 bytes, or MLIR
        bytecode. Write CUDA-Q bytecode with ``desired_version=4`` to include
        the operation attributes needed for import.

Returns:
    The QC program, ready for compilation or conversion to another format.)pb")
      .def_static("from_openqasm_str",
                  bindResult(&mlir::QCProgram::fromOpenQASMString), "source"_a,
                  R"pb(Translate supported OpenQASM to QC MLIR.

Accepts versionless input and versions 2.0, 3.0, and 3.1.)pb")
      .def_static("from_openqasm_file",
                  bindResult(&mlir::QCProgram::fromOpenQASMFile), "path"_a,
                  R"pb(Translate a supported OpenQASM file to QC MLIR.

Accepts versionless input and versions 2.0, 3.0, and 3.1.)pb")
      .def_static(
          "from_qiskit",
          [](const nb::handle circuit, const bool native) {
            return bindings::qiskit::importCircuit(circuit, native);
          },
          "circuit"_a, nb::kw_only(), "native"_a = false,
          nb::sig("def from_qiskit(circuit: qiskit.circuit.QuantumCircuit, *, "
                  "native: bool = False) -> QCProgram"),
          R"pb(Translate a Qiskit {py:class}`~qiskit.circuit.QuantumCircuit` to QC MLIR.

Args:
    circuit: Circuit to import. A complete transpiler layout is retained as
        metadata.
    native: Whether the circuit is already compiled for a device. Fixes circuit
        indices to device qubits and preserves gate names and operands without
        importing definitions. The caller validates device support and placements.)pb")
      .def_static(
          "from_pennylane", &bindings::pennylane::importCircuit, "tape"_a,
          nb::kw_only(), "wires"_a = nb::none(),
          nb::sig("def from_pennylane(tape: pennylane.tape.QuantumScript, *, "
                  "wires: collections.abc.Sequence[collections.abc.Hashable] | "
                  "None = None) -> QCProgram"),
          R"pb(Translate a preprocessed PennyLane {py:class}`~pennylane.tape.QuantumScript` to QC MLIR.

The tape must contain supported native gates after decomposition, measurement
basis rotations, and mid-circuit measurement deferral. Touched wires are measured;
untouched wires contribute known zeros. Results follow the supplied wire order
(the tape's wire order by default).
PennyLane's terminal measurements are evaluated from these samples by the device.

Args:
    tape: Preprocessed tape to import.
    wires: Wire order for the measured results. Defaults to the tape's wire order.)pb")
      .def("copy", &copyProgram<mlir::QCProgram>,
           "Return an independent copy of this program.")
      .def(
          "cleanup", &FallibleMemberAdapter<&mlir::QCProgram::cleanup>::call,
          R"pb(Fold classical values and remove structural scaffolding in place.

Preserve supplied unitary gates. Use explicit quantum optimization passes to
cancel, fuse, or specialize gates.)pb")
      .def(
          "normalize_global_phases",
          &FallibleMemberAdapter<&mlir::QCProgram::normalizeGlobalPhases>::call,
          "Normalize scoped global phases in place.")
      .def(
          "to_openqasm2",
          [](mlir::QCProgram& program, const bool copy) {
            auto source = copiedOrConsumed(program, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "cannot export QC program to OpenQASM 2",
                [&] { return std::move(source).intoOpenQASM2(); });
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Emit OpenQASM 2, discarding program-wide global phase.

Direct export preserves the program qubits. It inlines functions and unrolls
bounded loops, including loops with a bound supplied by the caller. Parameters
must be bound, indices static, and classical storage limited to output
registers written by measurements. Register-equality conditions can guard gates, resets, and
measurements. Other runtime control flow and modifiers without an OpenQASM 2
form raise an error.

The source is consumed, including on failure. Set ``copy=True`` to preserve it.

Args:
    copy: Export a copy of the program.)pb")
      .def(
          "to_openqasm3",
          [](mlir::QCProgram& program, const bool copy) {
            auto source = copiedOrConsumed(program, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "cannot export QC program to OpenQASM 3",
                [&] { return std::move(source).intoOpenQASM3(); });
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Emit this QC program as OpenQASM 3.

Direct export preserves the program qubits and emits reusable gate definitions.
It inlines other helpers. Use ``compile_program`` to optimize before export.

The source is consumed, including when export fails. Set ``copy=True`` to preserve it.

Args:
    copy: Preserve the source program by exporting a copy.)pb")
      .def(
          "to_qiskit",
          [](mlir::QCProgram& program, const mlir::CompilerTarget* target,
             const bool copy) {
            return bindings::qiskit::exportCircuit(
                copiedOrConsumed(program, copy), target);
          },
          nb::kw_only(), "target"_a = nb::none(), "copy"_a = false,
          nb::sig("def to_qiskit(self, *, target: CompilerTarget | None = "
                  "None, copy: bool = False) -> qiskit.circuit.QuantumCircuit"),
          R"pb(Convert this program to a Qiskit circuit.

The source is consumed, including when export fails. Set ``copy=True`` to preserve it.
The exporter restores attached layout metadata when it is compatible with the
selected target.

Args:
    target: Select gate names and use static site IDs as physical qubit
        indices. An explicit device target requires statically mapped qubits.
        None uses the attached environment's payload limits and applies its
        device mapping to statically mapped qubits.
    copy: Preserve the source program by exporting a copy.)pb")
      .def(
          "to_qco",
          [](mlir::QCProgram& value, const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "Compiler action failed",
                [&] { return std::move(source).intoQCO(); });
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Convert this program to QCO.

The source is consumed even on failure. Set ``copy=True`` to preserve it.)pb")
      .def(
          "to_iqm_json",
          [](mlir::QCProgram& value, const mlir::CompilerTarget& target,
             const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "Compiler action failed",
                [&] { return std::move(source).intoIQMJSON(target); });
          },
          "target"_a, nb::kw_only(), "copy"_a = false,
          R"pb(Serialize PRX/CZ gates and terminal readout as IQM JSON.

Qubits must be static target sites. Each output bit must have one terminal
measurement. Entry-point global phases are normalized and discarded.
This performs no routing, gate synthesis, or optimization.
The source is consumed even on failure. Set ``copy=True`` to preserve it.)pb")
      .def(
          "to_qir",
          [](mlir::QCProgram& value, const mlir::QIRProfile profile,
             const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "Compiler action failed",
                [&] { return std::move(source).intoQIR(profile); });
          },
          "profile"_a, nb::kw_only(), "copy"_a = false,
          R"pb(Lower this program to QIR for the requested profile.

Entry results may be direct measurements or CBit registers. Adaptive Profile
also supports computed Boolean (``i1``) results. Other scalar outputs are
unsupported. The generated QIR returns a zero execution status.
Both profiles lower supported controls, inverses, and powers on individual operations.
Base requires straight-line quantum operations. Adaptive retains loops and promotes
eligible classical memory to SSA values. Use ``compile_program`` to inline calls
with quantum-register arguments and unroll eligible multi-operation modifiers and
bounded Base loops.
The source is consumed even on failure. Set ``copy=True`` to preserve it.)pb");

  auto qcoProgram = nb::class_<mlir::QCOProgram, mlir::Program>(
      m, "QCOProgram", R"pb(A compiler program in the QCO dialect.

QCO programs use value semantics and expose optimization and transformation
operations.)pb");
  qcoProgram
      .def_static("from_mlir_str",
                  bindResult(&mlir::QCOProgram::fromMLIRString), "source"_a,
                  "Parse QCO MLIR with a function marked ``mqt.entry_point``.")
      .def_static(
          "from_mlir_file", bindResult(&mlir::QCOProgram::fromMLIRFile),
          "path"_a,
          "Read a QCO MLIR file with a function marked ``mqt.entry_point``.")
      .def("copy", &copyProgram<mlir::QCOProgram>,
           "Return an independent copy of this program.")
      .def(
          "cleanup", &FallibleMemberAdapter<&mlir::QCOProgram::cleanup>::call,
          R"pb(Fold classical values and remove structural scaffolding in place.

Preserve supplied unitary gates. Use explicit quantum optimization passes to
cancel, fuse, or specialize gates.)pb")
      .def("normalize_global_phases",
           &FallibleMemberAdapter<
               &mlir::QCOProgram::normalizeGlobalPhases>::call,
           "Normalize scoped global phases in place.")
      .def(
          "run_pass_pipeline",
          [](mlir::QCOProgram& program, const std::string& pipeline,
             const mlir::TargetEnvironment* environment,
             // Snapshot mutable options before releasing the GIL.
             // NOLINTNEXTLINE(performance-unnecessary-value-param)
             mlir::CompilationOptions options, bool preserveLayout) {
            FallibleMemberAdapter<&mlir::QCOProgram::runPassPipeline>::call(
                program, pipeline, options, environment, preserveLayout);
          },
          "pipeline"_a, nb::kw_only(), "target_environment"_a = nb::none(),
          "options"_a = mlir::CompilationOptions{}, "preserve_layout"_a = false,
          nb::call_guard<nb::gil_scoped_release>(),
          R"pb(Run a textual MLIR pass pipeline in place.

The supplied target environment replaces the existing one after parsing succeeds
and remains attached for subsequent passes. None retains the existing environment.
Only the requested passes run; no default target compilation stages are added.
Layout metadata is cleared unless ``preserve_layout=True``. Set this only when
the passes keep wire and site identities or update the layout to reflect changes.
The flag itself does not create or validate a mapping. Execution failure can leave
partial changes; use ``copy()`` to preserve the input.)pb")
      .def("merge_single_qubit_rotation_gates",
           &FallibleMemberAdapter<
               &mlir::QCOProgram::mergeSingleQubitRotationGates>::call,
           "Merge compatible consecutive single-qubit rotation gates.")
      .def(
          "fuse_single_qubit_unitary_runs",
          &FallibleMemberAdapter<
              &mlir::QCOProgram::fuseSingleQubitUnitaryRuns>::call,
          nb::kw_only(), "basis"_a = "zyz",
          "Fuse single-qubit unitary runs into the chosen decomposition basis.")
      .def("unroll_quantum_loops",
           &FallibleMemberAdapter<&mlir::QCOProgram::unrollQuantumLoops>::call,
           nb::kw_only(), "unroll_factor"_a = -1,
           "Unroll quantum loops, optionally using a maximum unroll factor.")
      .def("lift_hadamards",
           &FallibleMemberAdapter<&mlir::QCOProgram::liftHadamards>::call,
           "Move Hadamard gates through compatible operations.")
      .def("reuse_qubits",
           &FallibleMemberAdapter<&mlir::QCOProgram::reuseQubits>::call,
           "Reuse independent single-qubit allocations.")
      .def("run_qubit_reuse_pipeline",
           &FallibleMemberAdapter<
               &mlir::QCOProgram::runQubitReusePipeline>::call,
           "Prepare the program for qubit reuse and reuse eligible qubits.")
      .def("decompose_multi_controlled",
           &FallibleMemberAdapter<
               &mlir::QCOProgram::decomposeMultiControlled>::call,
           nb::kw_only(), "min_qubits"_a = 3,
           R"pb(Clean up and decompose gates on at least min_qubits qubits.

The cleanup keeps unused qubits available as ancillas. Supports controlled
X/Y/Z/P/SWAP and RX/RY/RZ gates and qco.rccx. min_qubits must be at least 3.
The pass borrows and restores ancilla qubits when this reduces the estimated
entangling cost. It allocates no additional qubits.)pb")
      .def(
          "compile_for_target",
          [](mlir::QCOProgram& program,
             const mlir::TargetEnvironment& environment,
             mlir::CompilationOptions options) {
            requireValid(program);
            withDiagnostics<nb::exception_type::runtime_error>(
                program.module().getContext(), "Target compilation failed",
                [&] {
                  const nb::gil_scoped_release release;
                  return program.compileForTarget(environment, options);
                });
          },
          "target_environment"_a, nb::kw_only(),
          "options"_a = mlir::CompilationOptions{},
          R"pb(Compile for the target and attach layout metadata when possible.

Compose an attached layout without sites, such as an imported Qiskit layout, with
placement and routing when every qubit is allocated in the entry block. Reject other
layout metadata. Do not rely on program contents if compilation fails. Failures raise
RuntimeError with MLIR diagnostics.)pb")
      .def(
          "synthesize_for_target",
          [](mlir::QCOProgram& program,
             const mlir::TargetEnvironment& environment,
             mlir::CompilationOptions options) {
            requireValid(program);
            withDiagnostics<nb::exception_type::runtime_error>(
                program.module().getContext(), "Target synthesis failed", [&] {
                  return program.synthesizeForTarget(environment, options);
                });
          },
          "target_environment"_a, nb::kw_only(),
          "options"_a = mlir::CompilationOptions{},
          R"pb(Synthesize native operations without routing.

For device targets, allocated program qubits require all-to-all connectivity
and receive layout metadata when possible. Static device-site references keep
their IDs and must fit the target topology. Do not rely on the program contents if synthesis fails.
Failures raise RuntimeError with the emitted MLIR diagnostics.)pb")
      .def(
          "to_qiskit",
          [](mlir::QCOProgram& program, const mlir::CompilerTarget* target,
             const bool copy) {
            auto source = copiedOrConsumed(program, copy);
            const auto context = source.context();
            auto qc = withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "Compiler action failed",
                [&] { return std::move(source).intoQC(); });
            return bindings::qiskit::exportCircuit(std::move(qc), target);
          },
          nb::kw_only(), "target"_a = nb::none(), "copy"_a = false,
          nb::sig("def to_qiskit(self, *, target: CompilerTarget | None = "
                  "None, copy: bool = False) -> qiskit.circuit.QuantumCircuit"),
          R"pb(Convert this program through QC to a Qiskit circuit.

The source is consumed, including when conversion or export fails. Set ``copy=True`` to preserve it.
The exporter restores attached layout metadata when it is compatible with the
selected target.

Args:
    target: Select gate names and use static site IDs as physical qubit
        indices. An explicit device target requires statically mapped qubits.
        None uses the attached environment's payload limits and applies its
        device mapping to statically mapped qubits.
    copy: Preserve the source program by exporting a copy.)pb")
      .def(
          "to_qc",
          [](mlir::QCOProgram& value, const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "Compiler action failed",
                [&] { return std::move(source).intoQC(); });
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Convert this program to QC.

The source is consumed even on failure. Set ``copy=True`` to preserve it.)pb")
      .def(
          "to_jeff",
          [](mlir::QCOProgram& value, const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "Compiler action failed",
                [&] { return std::move(source).intoJeff(); });
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Convert this program to ``jeff`` MLIR.

The source is consumed even on failure. Set ``copy=True`` to preserve it.)pb");

  registerInspection(qcProgram);
  registerInspection(qcoProgram);
  registerParameterBinding(qcProgram);
  registerParameterBinding(qcoProgram);

  auto jeffProgram = nb::class_<mlir::JeffProgram, mlir::Program>(
      m, "JeffProgram",
      R"pb(A serializable compiler program in the ``jeff`` dialect.

``jeff`` programs can be stored as bytes or files and converted back to QCO for
further compilation.)pb");
  jeffProgram
      .def_static(
          "from_segments",
          [](const std::vector<JeffSegment>& segments) {
            if (segments.empty()) {
              throw nb::value_error("at least one jeff segment is required");
            }
            std::vector<kj::ArrayPtr<const capnp::word>> views;
            std::vector<kj::Array<capnp::word>> aligned;
            views.reserve(segments.size());
            for (const auto& segment : segments) {
              if (segment.size() % sizeof(capnp::word) != 0U) {
                throw nb::value_error("jeff segment size must be a multiple of "
                                      "the Cap'n Proto word size");
              }
              const auto size = segment.size() / sizeof(capnp::word);
              const auto* data =
                  reinterpret_cast<const capnp::word*>(segment.data());
              if (reinterpret_cast<uintptr_t>(data) % alignof(capnp::word) !=
                  0U) {
                auto words = kj::heapArray<capnp::word>(size);
                std::memcpy(words.begin(), segment.data(), segment.size());
                data = words.begin();
                aligned.push_back(std::move(words));
              }
              views.emplace_back(data, size);
            }
            std::optional<llvm::Expected<mlir::JeffProgram>> program;
            auto exception = kj::runCatchingExceptions([&] {
              capnp::SegmentArrayMessageReader reader(
                  kj::arrayPtr(views.data(), views.size()));
              program = mlir::JeffProgram::fromMessage(
                  reader.getRoot<::jeff::Module>());
            });
            KJ_IF_MAYBE (error, exception) {
              throw nb::builtin_exception(nb::exception_type::runtime_error,
                                          error->getDescription().cStr());
            }
            return unwrap(std::move(*program));
          },
          "segments"_a.noconvert(),
          R"pb(Deserialize a ``jeff`` program from Cap'n Proto segments.

Each segment must be a contiguous one-dimensional byte buffer whose size is a
multiple of eight. Keep the buffers unchanged until this call returns. Aligned
buffers are borrowed; unaligned buffers are copied into aligned storage. The
returned program does not retain the buffers.)pb")
      .def_static(
          "from_bytes",
          [](const nb::bytes& bytes) {
            const auto view =
                std::span(reinterpret_cast<const std::byte*>(bytes.c_str()),
                          bytes.size());
            return unwrap(mlir::JeffProgram::fromBytes(view));
          },
          "data"_a, "Deserialize a ``jeff`` program from bytes.")
      .def_static("from_file", bindResult(&mlir::JeffProgram::fromFile),
                  "path"_a, "Read a ``jeff`` program from a file.")
      .def("copy", &copyProgram<mlir::JeffProgram>,
           "Return an independent copy of this program.")
      .def("cleanup", &FallibleMemberAdapter<&mlir::JeffProgram::cleanup>::call,
           "Run the standard ``jeff`` cleanup pipeline in place.")
      .def(
          "to_segment_views",
          [](const mlir::JeffProgram& value) {
            requireValid(value);
            auto message = std::make_unique<capnp::MallocMessageBuilder>();
            withDiagnostics<nb::exception_type::runtime_error>(
                value.module().getContext(), "cannot serialize jeff program",
                [&] { return value.toMessage(*message); });
            const nb::capsule owner(message.get(), [](void* pointer) noexcept {
              delete static_cast<capnp::MallocMessageBuilder*>(pointer);
            });
            auto* builder = message.release();
            std::vector<JeffSegment> result;
            for (auto segment : builder->getSegmentsForOutput()) {
              const auto bytes = segment.asBytes();
              result.push_back(
                  JeffSegment(reinterpret_cast<const uint8_t*>(bytes.begin()),
                              {bytes.size()}, owner));
            }
            return result;
          },
          R"pb(Serialize this program into read-only Cap'n Proto segment views.

The views keep their message storage alive independently of this program. No
segment data is copied or flattened.)pb")
      .def(
          "to_bytes",
          [](const mlir::JeffProgram& value) {
            requireValid(value);
            capnp::MallocMessageBuilder message;
            withDiagnostics<nb::exception_type::runtime_error>(
                value.module().getContext(), "cannot serialize jeff program",
                [&] { return value.toMessage(message); });
            const auto serialized = capnp::messageToFlatArray(message);
            const auto bytes = serialized.asBytes();
            return nb::bytes(bytes.begin(), bytes.size());
          },
          "Serialize this program to its ``jeff`` byte representation.")
      .def("write", &FallibleMemberAdapter<&mlir::JeffProgram::write>::call,
           "path"_a, "Write this program to a ``jeff`` file.")
      .def(
          "to_qco",
          [](mlir::JeffProgram& value, const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "Compiler action failed",
                [&] { return std::move(source).intoQCO(); });
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Convert this program to QCO.

The source is consumed even on failure. Set ``copy=True`` to preserve it.)pb");

  nb::class_<mlir::IQMJSONProgram>(
      m, "IQMJSONProgram", "An immutable output-only IQM circuit object.")
      .def_prop_ro("source", &mlir::IQMJSONProgram::source,
                   "The emitted IQM JSON source.")
      .def(
          "write",
          [](const mlir::IQMJSONProgram& program,
             const std::filesystem::path& path) {
            if (auto error = program.write(path)) {
              throw nb::builtin_exception(
                  nb::exception_type::runtime_error,
                  llvm::toString(std::move(error)).c_str());
            }
          },
          "path"_a, "Write the IQM JSON source to a file.")
      .def("__str__", &mlir::IQMJSONProgram::str,
           "Return the emitted IQM JSON source.");

  nb::class_<mlir::OpenQASMProgram>(
      m, "OpenQASMProgram",
      "An immutable compiler program containing OpenQASM 3 source.")
      .def_prop_ro("source", &mlir::OpenQASMProgram::source,
                   "The emitted OpenQASM 3 source.")
      .def(
          "write",
          [](const mlir::OpenQASMProgram& program,
             const std::filesystem::path& path) {
            if (auto error = program.write(path)) {
              throw nb::builtin_exception(
                  nb::exception_type::runtime_error,
                  llvm::toString(std::move(error)).c_str());
            }
          },
          "path"_a, "Write the emitted source to a file.")
      .def("__str__", &mlir::OpenQASMProgram::str,
           "Return the emitted OpenQASM 3 source.");

  auto qirProgram = nb::class_<mlir::QIRProgram, mlir::Program>(
      m, "QIRProgram", R"pb(A compiler program lowered to QIR.

QIR programs retain their target profile and can be emitted as LLVM IR or
LLVM bitcode.)pb");
  qirProgram
      .def(
          "simulate",
          [](const mlir::QIRProgram& self) {
            return qirState(executeQIRProgram(self, 0, std::nullopt));
          },
          "Return the uncollapsed statevector in QIR runtime qubit order; "
          "reset and measurement-dependent "
          "feedback are unsupported.")
      .def(
          "sample",
          [](const mlir::QIRProgram& self, size_t shots,
             std::optional<uint32_t> seed) -> std::map<std::string, size_t> {
            // Zero shots would run a statevector simulation instead.
            if (shots == 0) {
              return {};
            }
            auto job = executeQIRProgram(self, shots, seed);
            const nb::gil_scoped_release release;
            return unwrap(job.getCounts());
          },
          "shots"_a = 1024U, "seed"_a = nb::none(),
          R"pb(Sample the recorded outputs of a QIR program.

Args:
    shots: Number of shots. Zero returns an empty histogram.
    seed: Optional unsigned 32-bit seed. An explicit value produces reproducible results.

Returns:
    Counts keyed by the recorded output bitstrings.)pb")
      .def("copy", &copyProgram<mlir::QIRProgram>,
           "Return an independent copy of this program.")
      .def("cleanup", &FallibleMemberAdapter<&mlir::QIRProgram::cleanup>::call,
           "Run the standard QIR cleanup pipeline in place.")
      .def_prop_ro("profile", &mlir::QIRProgram::profile,
                   "The QIR target profile used to produce this program.")
      .def(
          "to_llvm_ir",
          [](mlir::QIRProgram& value, const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            return withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "cannot export QIR as LLVM IR",
                [&] { return std::move(source).intoLLVMIR(); });
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Consume this program and emit LLVM IR text.

The source is consumed even on failure. Set ``copy=True`` to preserve it.

Args:
    copy: Preserve the source program by exporting a copy.)pb")
      .def(
          "to_bitcode",
          [](mlir::QIRProgram& value, const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            std::string bytes;
            llvm::raw_string_ostream stream(bytes);
            withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "cannot export QIR as bitcode",
                [&] { return std::move(source).intoBitcode(stream); });
            return nb::bytes(bytes.data(), bytes.size());
          },
          nb::kw_only(), "copy"_a = false,
          R"pb(Consume this program and emit LLVM bitcode.

The source is consumed even on failure. Set ``copy=True`` to preserve it.

Args:
    copy: Preserve the source program by exporting a copy.)pb")
      .def(
          "write_bitcode",
          [](mlir::QIRProgram& value, const std::filesystem::path& path,
             const bool copy) {
            auto source = copiedOrConsumed(value, copy);
            const auto context = source.context();
            withDiagnostics<nb::exception_type::runtime_error>(
                context.get(), "cannot write QIR bitcode",
                [&] { return std::move(source).writeBitcode(path); });
          },
          "path"_a, nb::kw_only(), "copy"_a = false,
          R"pb(Consume this program and write LLVM bitcode to a file.

The source is consumed even on failure. Set ``copy=True`` to preserve it.

Args:
    path: Destination file.
    copy: Preserve the source program by exporting a copy.)pb");

  qcoProgram.def(
      "build_functionality", &buildQCOFunctionality, "dd_package"_a,
      // Keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 2>(),
      R"pb(Build a matrix DD for a static unitary QCO program.

Args:
    dd_package: DD package with enough qubits for the program.

Returns:
    Matrix DD of the program functionality.

Raises:
    ValueError: When the program is unsupported for functionality construction.)pb");

  qcoProgram.def(
      "simulate", &simulateQCO, "initial_state"_a, "dd_package"_a,
      "seed"_a = nb::none(),
      // Keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 3>(),
      R"pb(Simulate a QCO program on a DD state.

Args:
    initial_state: Input state DD that spans at least the program's qubits and
        has a live reference in ``dd_package``. Higher wires are preserved. A
        valid input reference is consumed.
    dd_package: DD package with enough qubits for the program.
    seed: Optional unsigned 32-bit seed. An explicit value produces reproducible results.

Returns:
    Output state DD.

Raises:
    ValueError: When ``initial_state`` has no live reference in ``dd_package``,
        has too few qubits, or the program is unsupported for simulation.)pb");

  qcoProgram.def(
      "expectation_values", &expectationValuesQCO, "observables"_a,
      R"pb(Evaluate Pauli observables on the state prepared by this program.

The calculation starts with all qubits in zero and evaluates every observable on
the resulting state before measurement. It uses decision diagrams, so it does not
need dense state or observable arrays. The program remains available after the
call. Terminal measurements are deferred under the same conditions as
:func:`mqt.core.mlir.simulate`; resets and measurement-dependent evolution are
unsupported.

Args:
    observables: Sequence of mappings from Pauli strings to finite real
        coefficients. Each string spans every program wire and contains only
        ``I``, ``X``, ``Y`` and ``Z``, with the rightmost character acting on
        wire zero. An empty mapping represents the zero observable.

Returns:
    Numerical expectation values in observable order.

Raises:
    ValueError: When an observable is invalid or the program cannot prepare an
        uncollapsed state, or an expectation is not finite.)pb");

  qcoProgram.def("sample", &sampleQCO, "shots"_a = 1024U, "seed"_a = nb::none(),
                 R"pb(Sample the declared outputs of a QCO program.

Args:
    shots: Number of shots (default 1024).
    seed: Optional unsigned 32-bit seed. An explicit value produces reproducible results.

Returns:
    Histogram keys use conventional count-string order. The last returned
    CBit register or Boolean value comes first, and each register is MSB-first.
    Other classical output types are rejected. Without classical results,
    final ``measureAll`` bitstrings are used instead.

Raises:
    ValueError: When the program is unsupported for sampling.)pb");

  m.def("build_functionality",
        PythonInputAdapter<&buildDenseFunctionality>{inputTypes}, "program"_a,
        nb::sig("def build_functionality(program: str | os.PathLike[str] | "
                "qiskit.circuit.QuantumCircuit | QCProgram | QCOProgram | "
                "JeffProgram | OpenQASMProgram) -> "
                "typing.Annotated[numpy.typing.NDArray[numpy.complex128], "
                "{'shape': (None, None)}]"),
        R"pb(Build the full unitary matrix of a supported compiler input.

The DD package is managed internally. The matrix is materialized directly into
the returned NumPy array without an additional copy. The full matrix grows
exponentially, and the caller is responsible for requesting a result that fits
in memory.

Raises:
    MemoryError: When the dense matrix does not fit in memory.
    ValueError: When the program is unsupported or the matrix dimensions exceed
        addressable memory.)pb");

  m.def("simulate", PythonInputAdapter<&simulateDense>{inputTypes}, "program"_a,
        nb::sig("def simulate(program: str | os.PathLike[str] | "
                "qiskit.circuit.QuantumCircuit | QCProgram | QCOProgram | "
                "JeffProgram | OpenQASMProgram | QIRProgram | bytes) -> "
                "typing.Annotated[numpy.typing.NDArray[numpy.complex128], "
                "{'shape': (None,)}]"),
        R"pb(Simulate a program with all inputs bound from the all-zero state.

The program must have no unbound inputs. This function returns the statevector
before final measurements. Those measurements must be returned directly or
stored in returned classical registers. MQT Core manages the decision diagram internally.

For a custom initial state, resets, or mid-circuit measurement feedback, use
:meth:`QCOProgram.simulate` with an explicit DD package.

Args:
    program: Compiler input, compiled QIR, or QIR text/bitcode.
        QIR profile and version are read from module metadata. Other inputs
        lower to QCO.

Returns:
    Full statevector in runtime qubit order, materialized into a NumPy array.
    Compiled QIR may remove or reorder source qubits.

Raises:
    MemoryError: When the dense statevector does not fit in memory.
    ValueError: When the program has unbound inputs, is unsupported for statevector
        simulation, or the statevector dimensions exceed addressable memory.
    RuntimeError: When QIR execution fails.)pb");

  m.def("sample", PythonInputAdapter<&sample>{inputTypes}, "program"_a,
        "shots"_a = 1024U, "seed"_a = nb::none(),
        nb::sig("def sample(program: str | os.PathLike[str] | "
                "qiskit.circuit.QuantumCircuit | QCProgram | QCOProgram | "
                "JeffProgram | OpenQASMProgram | QIRProgram | bytes, shots: "
                "int = 1024, seed: int | None = None) -> dict[str, int]"),
        R"pb(Sample a supported compiler input or QIR program.

An existing QCO program is used without copying. See :meth:`QCOProgram.sample`
for shot counts, seeds, result ordering, and errors. QIR text and bitcode run in
the bundled DDSIM worker, which reads the profile and version from the module
metadata. Execute only trusted QIR: its profile declaration
does not validate arbitrary LLVM code.)pb");

  m.def(
      "expectation_values", PythonInputAdapter<&expectationValues>{inputTypes},
      "program"_a, "observables"_a,
      nb::sig("def expectation_values(program: str | os.PathLike[str] | "
              "qiskit.circuit.QuantumCircuit | QCProgram | QCOProgram | "
              "JeffProgram | OpenQASMProgram, observables: "
              "collections.abc.Sequence[collections.abc.Mapping[str, float]]) "
              "-> list[float]"),
      R"pb(Evaluate Pauli observables after translating or converting an input to QCO.

An existing QCO program is used without copying. See
:meth:`QCOProgram.expectation_values` for supported observables, state
preparation, and errors.)pb");

  nb::class_<mlir::ResultLayout>(
      m, "ResultLayout",
      R"pb(Reconstruct program output bits from device samples.

This map describes classical output order, not qubit placement. Entry i in
:attr:`bits` gives the raw sample bit used for program output bit i, or None
when that output is always zero. Both indices count from the least significant
bit; displayed bitstrings put the most significant bit first.)pb")
      .def_ro("raw_width", &mlir::ResultLayout::rawWidth,
              "The number of bits in each raw receiver sample.")
      .def_ro("bits", &mlir::ResultLayout::bits,
              "Program output bit to raw sample bit, or None for zero, in "
              "LSB-first order.")
      .def(
          "decode_bits",
          [](const mlir::ResultLayout& self, const std::string& raw) {
            return unwrap(self.decodeBits(raw));
          },
          "raw"_a,
          "Decode one MSB-first binary sample to logical output order.");

  m.def(
      "decode_counts",
      [](std::map<std::string, size_t> counts, std::optional<size_t> width,
         size_t shots, const std::optional<mlir::ResultLayout>& layout) {
        return unwrap(
            mlir::decodeCounts(std::move(counts), width, shots, layout));
      },
      "counts"_a, "width"_a, "shots"_a, "layout"_a = nb::none(),
      "Validate binary counts and reconstruct logical outcomes, ignoring ASCII "
      "spaces.");
  m.def(
      "decode_shots",
      [](std::vector<std::string> samples, std::optional<size_t> width,
         size_t shots, const std::optional<mlir::ResultLayout>& layout) {
        return unwrap(
            mlir::decodeShots(std::move(samples), width, shots, layout));
      },
      "samples"_a, "width"_a, "shots"_a, "layout"_a = nb::none(),
      "Validate and reconstruct logical samples in shot order, ignoring ASCII "
      "spaces.");

  nb::class_<mlir::CompiledProgram>(
      m, "CompiledProgram", nb::dynamic_attr(),
      R"pb(A serialized program ready for QDMI submission.

The object retains the target and format specification used for compilation.
Submission checks that the destination supports them before creating a job.
Its result layout reconstructs the program's classical output order from
device samples.)pb")
      .def_prop_ro("result_width", &mlir::CompiledProgram::resultWidth,
                   "Logical bit width, or None for non-bit outputs.")
      .def(
          "_validate_environment",
          [](const mlir::CompiledProgram& self,
             const mlir::TargetEnvironment& environment) {
            if (auto error = mlir::validateTargetCompatibility(
                    self.environment(), environment)) {
              throw nb::value_error(llvm::toString(std::move(error)).c_str());
            }
          },
          "environment"_a,
          "Check every program before submitting any format group in a "
          "batch.")
      .def_prop_ro(
          "result_layout", &mlir::CompiledProgram::resultLayout,
          "Logical output reconstruction, or None for an identity layout.")
      .def_prop_ro("program_format", &mlir::CompiledProgram::programFormat,
                   "The exact QDMI program format.")
      .def_prop_ro(
          "payload",
          [](const mlir::CompiledProgram& self) -> nb::object {
            const auto& payload = self.payload();
            if (qdmi::isBinaryProgramFormat(self.programFormat())) {
              return nb::bytes(payload.data(), payload.size());
            }
            return nb::str(payload.data(), payload.size());
          },
          nb::sig("def payload(self) -> str | bytes"),
          "The serialized program.")
      .def_prop_ro(
          "target",
          [](const mlir::CompiledProgram& self) {
            return self.environment().target();
          },
          "The hardware snapshot used for compilation.")
      .def_prop_ro(
          "payload_specification",
          [](const mlir::CompiledProgram& self) {
            return self.environment().payloadSpecification();
          },
          "The execution format and supported features used for compilation.");

  m.def(
      "compile_program", PythonInputAdapter<&compilePythonProgram>{inputTypes},
      "program"_a, nb::kw_only(), "target"_a = nb::none(),
      "output"_a = nb::none(), "copy"_a = false,
      "qco_pipeline"_a = "mqt-qco-default", "options"_a = nb::none(),
      "ignore_input_layout"_a = false, "include_output_layout"_a = true,
      R"pb(Compile a program or a homogeneous sequence for a gate set or hardware target.

Pass one program to compile it, or a list or tuple of programs of the same
input kind to compile a batch. A batch returns a list in input order, even when
empty or containing only one program. Subclasses of supported input types are
accepted. Strings and paths each represent one program; generators and binary
buffers are unsupported.

An explicit ``output`` selects each result's representation. Without it, a
Qiskit target or environment using the Qiskit format selects QuantumCircuit. A QDMI
backend, device or other device target environment selects :class:`CompiledProgram`
for :func:`submit_program`. Otherwise, each input retains its format family:
OpenQASM source returns :class:`OpenQASMProgram`,
QC MLIR returns :class:`QCProgram`, jeff files return :class:`JeffProgram`, and
QCO inputs return optimized QCO.

A target created by ``CompilerTarget.for_gate_set`` synthesizes gates without device placement.
It preserves program-qubit order and idle qubits, including terminal permutations,
and retains the input format family by default. Inputs must have fixed-width
entry-block allocations and no static device-site references or layout metadata. Site-specific
capabilities are rejected; ``NativeOperations.from_qiskit`` imports gates
without physical placement.

Compilation takes ownership of typed MLIR inputs, making the original objects
unusable. Set ``copy=True`` to compile copies when you need the originals again.
Source text, paths, Qiskit circuits, and OpenQASM programs remain reusable.

For a batch, input kinds are checked before compilation starts. If compilation
fails, no results are returned. Inputs processed up to and including the failing
program may already have been consumed; later inputs remain usable.

Args:
    program: Source text, a file path, a Qiskit circuit, a typed compiler program,
        or a homogeneous sequence of these inputs.
    target: A CompilerTarget, TargetEnvironment, Qiskit BackendV2 or Target,
        QDMI Device, or device ID.
    output: The returned representation. QC_IMPORT and raw QCO are checkpoints
        before target compilation and cannot be combined with a target.
    copy: Preserve typed inputs by compiling copies. Defaults to False.
    qco_pipeline: The QCO pipeline, defaulting to "mqt-qco-default".
        Custom pipelines require no target.
    options: Shared compilation controls.
    ignore_input_layout: Treat the current wires of a Qiskit input as fresh
        program qubits. Defaults to False. True requires a Qiskit circuit input.
    include_output_layout: Attach layout metadata to Qiskit and explicit QPY
        outputs when available. Defaults to True. Physical wire indices and
        measurement destinations are preserved either way. False requires
        Qiskit or explicit QPY output.

For a device, format selection prefers QPY when supported Qiskit is installed,
then OpenQASM 3, Adaptive QIR (binary, then text), IQM JSON, Base QIR (binary,
then text), and OpenQASM 2. Use a :class:`TargetEnvironment` to select an exact
execution format. An explicit ``output`` can instead request a representation
for inspection or exchange; it need not be executable on the device. Jeff output
does not retain hardware placement.)pb");

  m.def(
      "serialize_program", &serializeProgram, "program"_a, nb::kw_only(),
      "target"_a,
      nb::sig("def serialize_program(program: QCProgram | "
              "qiskit.circuit.QuantumCircuit, *, target: TargetEnvironment | "
              "mqt.core.qdmi.Device | str) -> CompiledProgram"),
      R"pb(Serialize an already native circuit without compiling or routing it.

Use this for a circuit that already uses the device's native gates and physical
sites. Serialization rejects unknown physical sites and operations, parameter
values, or ordered placements that the device does not advertise. For programs
with fixed physical sites, serialization arranges final measurements in site
order and records how to restore the requested output order. Dynamically
allocated programs retain their classical outputs. The input remains available
after serialization.

Args:
    program: A native Qiskit circuit or QC program with static target sites.
    target: The destination device, registered device ID, or TargetEnvironment.

Raises:
    ValueError: If the device or the selected payload format does not support
        an operation, its placement, or a physical site.
)pb");

  m.def("submit_program", PythonInputAdapter<&submitProgram>{inputTypes},
        "program"_a, nb::kw_only(), "target"_a, "num_shots"_a = 1024,
        "program_format"_a = nb::none(), "seed"_a = nb::none(),
        "custom1"_a.noconvert() = nb::none(),
        "custom2"_a.noconvert() = nb::none(),
        "custom3"_a.noconvert() = nb::none(),
        "custom4"_a.noconvert() = nb::none(),
        "custom5"_a.noconvert() = nb::none(), "options"_a = nb::none(),
        R"pb(Compile source or submit a compiled program to a device.

``target`` accepts a registered device ID or an open device. For source input,
``program_format`` selects the exact QDMI execution format, including text or
binary QIR; omitting it selects a supported native format.

A compiled program reuses its serialized data after checking compatibility with
the destination. Job results use the device's measurement order. When
``compiled.result_layout`` is present, use its decoding methods to restore the
program's output order. Source input that needs this mapping is rejected;
compile it explicitly and keep the resulting :class:`CompiledProgram`.)pb");

  m.def(
      "_run_compiler",
      [qpyAvailable](std::vector<std::string> arguments) {
        if (arguments.empty()) {
          throw nb::value_error(
              "Compiler arguments must include the command name");
        }
        // LLVM command-line state cannot be reused or called concurrently.
        static std::atomic<bool> invoked = false;
        if (invoked.exchange(true)) {
          throw std::runtime_error(
              "The compiler command can only run once per process");
        }
        std::vector<char*> argv;
        argv.reserve(arguments.size() + 1);
        for (auto& argument : arguments) {
          argv.push_back(argument.data());
        }
        argv.push_back(nullptr);
        return mqtCoreRunCompiler(static_cast<int>(arguments.size()),
                                  argv.data(),
                                  qpyAvailable ? &exportQPY : nullptr);
      },
      "arguments"_a, nb::call_guard<nb::gil_scoped_release>(),
      "Run the compiler command once. LLVM options can terminate the process.");

  bindings::registerQDMIRuntime(m);
  bindings::pennylane::registerBindings(m);
  bindings::qiskit::registerResultBindings(qiskit);
}
} // namespace mqt
