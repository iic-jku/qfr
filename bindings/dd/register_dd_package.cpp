/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/StateGeneration.hpp"

#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/complex.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"   // NOLINT(misc-include-cleaner)
#include "nanobind/stl/set.h"        // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/unique_ptr.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"     // NOLINT(misc-include-cleaner)

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

using bindings::bindResult;
using bindings::unwrap;

namespace {
template <class Measure>
auto withMeasurementRng(std::optional<uint32_t> seed, Measure measure) {
  if (seed) {
    std::mt19937_64 rng(*seed);
    return measure(rng);
  }
  static thread_local std::mt19937_64 rng(std::random_device{}());
  return measure(rng);
}

template <class Node>
void requireRoot(dd::Package& package, const dd::Edge<Node>& edge) {
  if (dd::Edge<Node>::trackingRequired(edge) &&
      !package.getRootSet<Node>().contains(edge)) {
    throw nb::value_error("Edge is not part of the root set.");
  }
}

template <class Node>
void releaseRoot(dd::Package& package, const dd::Edge<Node>& edge) {
  requireRoot(package, edge);
  package.decRef(edge);
}
} // namespace

using VectorInput =
    nb::ndarray<nb::numpy, const std::complex<dd::fp>, nb::ndim<1>>;
using MatrixInput =
    nb::ndarray<nb::numpy, const std::complex<dd::fp>, nb::ndim<2>>;
using SingleQubitMatrix =
    nb::ndarray<nb::numpy, std::complex<dd::fp>, nb::shape<2, 2>>;
using TwoQubitMatrix =
    nb::ndarray<nb::numpy, std::complex<dd::fp>, nb::shape<4, 4>>;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerDDPackage(const nb::module_& m) {
  auto dd =
      nb::class_<dd::Package>(m, "DDPackage",
                              R"pb(Create and manipulate decision diagrams.

The package owns DD storage, unique tables, and cached computation results.
It provides reference counting and garbage collection.

Notes:
    It is undefined behavior to pass VectorDD or MatrixDD objects that were created with a different DDPackage to the methods of the DDPackage.
    The only exception is the identity DD returned by identity(), which represents the global one-terminal and can be used with any DDPackage instance.

Args:
    num_qubits: The maximum number of qubits that the DDPackage can handle.
        Defaults to 32; use `resize` to grow the capacity.)pb");

  // Constructor
  dd.def(nb::new_([](size_t numQubits) {
           return unwrap(dd::Package::create(numQubits));
         }),
         "num_qubits"_a = dd::Package::DEFAULT_QUBITS);

  // Resizing the package
  dd.def("resize", bindResult(&dd::Package::resize), "num_qubits"_a,
         R"pb(Grow the DDPackage to accommodate more qubits.

Args:
    num_qubits: The requested capacity, at least the current capacity.

Raises:
    ValueError: If num_qubits is less than the current capacity or exceeds the supported limit.)pb");

  // Getting the number of qubits the package is configured for
  dd.def_prop_ro("max_qubits", &dd::Package::qubits,
                 "The maximum number of qubits that the DDPackage can handle.");

  //------------------------------------------------------------------------///
  // Vector DD Generation
  //------------------------------------------------------------------------///

  dd.def(
      "zero_state",
      [](dd::Package& p, const size_t numQubits) {
        return unwrap(makeZeroState(numQubits, p));
      },
      "num_qubits"_a,
      // keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 1>(),
      R"pb(Create the DD for the zero state :math:`| 0 \ldots 0 \rangle`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.

Returns:
    The DD for the zero state.
    The resulting state is guaranteed to have its reference count increased.)pb");

  dd.def(
      "computational_basis_state",
      [](dd::Package& p, const size_t numQubits,
         const std::vector<bool>& state) {
        return unwrap(makeBasisState(numQubits, state, p));
      },
      "num_qubits"_a, "state"_a,
      // keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 1>(),
      R"pb(Create the DD for the computational basis state :math:`| b_{n - 1} \ldots b_0 \rangle`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.
    state: The state as a list of booleans.
        Must be at least `num_qubits` long.

Returns:
    The DD for the computational basis state.
    The resulting state is guaranteed to have its reference count increased.)pb");

  nb::enum_<dd::BasisStates>(m, "BasisStates", "Enumeration of basis states.")
      .value("zero", dd::BasisStates::zero,
             R"pb(The computational basis state :math:`|0\rangle`.)pb")
      .value("one", dd::BasisStates::one,
             R"pb(The computational basis state :math:`|1\rangle`.)pb")
      .value(
          "plus", dd::BasisStates::plus,
          R"pb(The superposition state :math:`|+\rangle = \frac{1}{\sqrt{2}} (|0\rangle + |1\rangle)`.)pb")
      .value(
          "minus", dd::BasisStates::minus,
          R"pb(The superposition state :math:`|-\rangle = \frac{1}{\sqrt{2}} (|0\rangle - |1\rangle)`.)pb")
      .value(
          "right", dd::BasisStates::right,
          R"pb(The superposition state :math:`|R\rangle = \frac{1}{\sqrt{2}} (|0\rangle - i |1\rangle)`.)pb")
      .value(
          "left", dd::BasisStates::left,
          R"pb(The superposition state :math:`|L\rangle = \frac{1}{\sqrt{2}} (|0\rangle + i |1\rangle)`.)pb");

  dd.def(
      "basis_state",
      [](dd::Package& p, const size_t numQubits,
         const std::vector<dd::BasisStates>& state) {
        return unwrap(makeBasisState(numQubits, state, p));
      },
      "num_qubits"_a, "state"_a,
      // keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 1>(),
      R"pb(Create the DD for the basis state :math:`| B_{n - 1} \ldots B_0 \rangle`, where :math:`B_i \in \{0, 1, +\, -\, L, R\}`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.
    state: The state as an iterable of :class:`BasisStates`.
        Must be at least `num_qubits` long.

Returns:
    The DD for the basis state.
    The resulting state is guaranteed to have its reference count increased.)pb");

  dd.def(
      "ghz_state",
      [](dd::Package& p, const size_t numQubits) {
        return unwrap(makeGHZState(numQubits, p));
      },
      "num_qubits"_a,
      // keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 1>(),
      R"pb(Create the DD for the GHZ state :math:`\frac{1}{\sqrt{2}} (| 0 \ldots 0 \rangle + |1 \ldots 1 \rangle)`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.

Returns:
    The DD for the GHZ state.
    The resulting state is guaranteed to have its reference count increased.)pb");

  dd.def(
      "w_state",
      [](dd::Package& p, const size_t numQubits) {
        return unwrap(makeWState(numQubits, p));
      },
      "num_qubits"_a,
      // keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 1>(),
      R"pb(Create the DD for the W state :math:`|W\rangle`.

.. math::
    |W\rangle = \frac{1}{\sqrt{n}} (| 100 \ldots 0 \rangle + | 010 \ldots 0 \rangle + \ldots + | 000 \ldots 1 \rangle)

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.

Returns:
    The DD for the W state.
    The resulting state is guaranteed to have its reference count increased.)pb");

  dd.def(
      "from_vector",
      [](dd::Package& p, const VectorInput& v) {
        return unwrap(dd::makeStateFromVector(v.shape(0), v.view(), p));
      },
      "state"_a,
      // keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 1>(), R"pb(Create a DD from a state vector.

Args:
    state: The state vector. Read-only and strided arrays are supported.
        Must have a length that is a power of 2.
        Must not require more qubits than the DDPackage is configured with.

Returns:
    The DD for the vector.
    The resulting state is guaranteed to have its reference count increased.)pb");

  dd.def(
      "measure_collapsing",
      [](dd::Package& p, dd::vEdge& v, const dd::Qubit q,
         std::optional<uint32_t> seed) {
        requireRoot(p, v);
        return withMeasurementRng(seed, [&](auto& rng) {
          return unwrap(p.measureOneCollapsing(v, q, rng));
        });
      },
      "vec"_a, "qubit"_a, nb::kw_only(), "seed"_a = nb::none(),
      R"pb(Measure a qubit and collapse the DD.

Notes:
    Automatically manages the reference count of the input and output DDs.
    The input DD must have a non-zero reference count.

Args:
    vec: The input DD.
    qubit: The qubit to measure.
    seed: Optional seed for this measurement.

Returns:
    The measurement outcome.)pb");

  dd.def(
      "measure_all",
      [](dd::Package& p, dd::vEdge& v, const bool collapse,
         std::optional<uint32_t> seed) {
        if (collapse) {
          requireRoot(p, v);
        }
        return withMeasurementRng(seed, [&](auto& rng) {
          return unwrap(p.measureAll(v, collapse, rng));
        });
      },
      "vec"_a, "collapse"_a = false, nb::kw_only(), "seed"_a = nb::none(),
      R"pb(Measure all qubits.

Notes:
    Automatically manages the reference count of the input and output DDs.
    The input DD must have a non-zero reference count.

Args:
    vec: The input DD.
    collapse: Whether to collapse the DD.
    seed: Optional seed for this measurement.

Returns:
    The measurement outcome.)pb");

  dd.def_static("identity", &dd::Package::makeIdent,
                R"pb(Create the DD for the identity matrix :math:`I`.

Notes:
    Returns the global one-terminal (identity matrix), which is package-agnostic and safe to use across DDPackage instances.

Returns:
    The DD for the identity matrix.)pb");

  dd.def(
      "single_qubit_gate",
      [](dd::Package& p, const SingleQubitMatrix& mat, const dd::Qubit target) {
        return unwrap(
            p.makeGateDD({mat(0, 0), mat(0, 1), mat(1, 0), mat(1, 1)}, target));
      },
      "matrix"_a, "target"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(), R"pb(Create the DD for a single-qubit gate.

Args:
    matrix: The :math:`2 \times 2` matrix representing the single-qubit gate.
    target: The target qubit.

Returns:
    The DD for the single-qubit gate.)pb");

  dd.def(
      "controlled_single_qubit_gate",
      [](dd::Package& p, const SingleQubitMatrix& mat,
         const dd::Control& control, const dd::Qubit target) {
        return unwrap(p.makeGateDD({mat(0, 0), mat(0, 1), mat(1, 0), mat(1, 1)},
                                   control, target));
      },
      "matrix"_a, "control"_a, "target"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(),
      nb::sig(
          "def controlled_single_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (2, 2)}],"
          "control: mqt.core.dd.Control | int,"
          "target: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a controlled single-qubit gate.

Args:
    matrix: The :math:`2 \times 2` matrix representing the single-qubit gate.
    control: The control qubit.
    target: The target qubit.

Returns:
    The DD for the controlled single-qubit gate.)pb");

  dd.def(
      "multi_controlled_single_qubit_gate",
      [](dd::Package& p, const SingleQubitMatrix& mat,
         const dd::Controls& controls, const dd::Qubit target) {
        return unwrap(p.makeGateDD({mat(0, 0), mat(0, 1), mat(1, 0), mat(1, 1)},
                                   controls, target));
      },
      "matrix"_a, "controls"_a, "target"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(),
      nb::sig(
          "def multi_controlled_single_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (2, 2)}],"
          "controls: collections.abc.Set[mqt.core.dd.Control | int],"
          "target: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a multi-controlled single-qubit gate.

Args:
    matrix: The :math:`2 \times 2` matrix representing the single-qubit gate.
    controls: The control qubits.
    target: The target qubit.

Returns:
    The DD for the multi-controlled single-qubit gate.)pb");

  dd.def(
      "two_qubit_gate",
      [](dd::Package& p, const TwoQubitMatrix& mat, const dd::Qubit target0,
         const dd::Qubit target1) {
        return unwrap(p.makeTwoQubitGateDD(
            {
                std::array{mat(0, 0), mat(0, 1), mat(0, 2), mat(0, 3)},
                {mat(1, 0), mat(1, 1), mat(1, 2), mat(1, 3)},
                {mat(2, 0), mat(2, 1), mat(2, 2), mat(2, 3)},
                {mat(3, 0), mat(3, 1), mat(3, 2), mat(3, 3)},
            },
            target0, target1));
      },
      "matrix"_a, "target0"_a, "target1"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(), R"pb(Create the DD for a two-qubit gate.

Args:
    matrix: The :math:`4 \times 4` matrix representing the two-qubit gate.
    target0: The first target qubit.
    target1: The second target qubit.

Returns:
    The DD for the two-qubit gate.)pb");

  dd.def(
      "controlled_two_qubit_gate",
      [](dd::Package& p, const TwoQubitMatrix& mat, const dd::Control& control,
         const dd::Qubit target0, const dd::Qubit target1) {
        return unwrap(p.makeTwoQubitGateDD(
            {
                std::array{mat(0, 0), mat(0, 1), mat(0, 2), mat(0, 3)},
                {mat(1, 0), mat(1, 1), mat(1, 2), mat(1, 3)},
                {mat(2, 0), mat(2, 1), mat(2, 2), mat(2, 3)},
                {mat(3, 0), mat(3, 1), mat(3, 2), mat(3, 3)},
            },
            control, target0, target1));
      },
      "matrix"_a, "control"_a, "target0"_a, "target1"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(),
      nb::sig(
          "def controlled_two_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (4, 4)}],"
          "control: mqt.core.dd.Control | int,"
          "target0: int, target1: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a controlled two-qubit gate.

Args:
    matrix: The :math:`4 \times 4` matrix representing the two-qubit gate.
    control: The control qubit.
    target0: The first target qubit.
    target1: The second target qubit.

Returns:
    The DD for the controlled two-qubit gate.)pb");

  dd.def(
      "multi_controlled_two_qubit_gate",
      [](dd::Package& p, const TwoQubitMatrix& mat,
         const dd::Controls& controls, const dd::Qubit target0,
         const dd::Qubit target1) {
        return unwrap(p.makeTwoQubitGateDD(
            {
                std::array{mat(0, 0), mat(0, 1), mat(0, 2), mat(0, 3)},
                {mat(1, 0), mat(1, 1), mat(1, 2), mat(1, 3)},
                {mat(2, 0), mat(2, 1), mat(2, 2), mat(2, 3)},
                {mat(3, 0), mat(3, 1), mat(3, 2), mat(3, 3)},
            },
            controls, target0, target1));
      },
      "matrix"_a, "controls"_a, "target0"_a, "target1"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(),
      nb::sig(
          "def multi_controlled_two_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (4, 4)}],"
          "controls: collections.abc.Set[mqt.core.dd.Control | int],"
          "target0: int, target1: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a multi-controlled two-qubit gate.

Args:
    matrix: The :math:`4 \times 4` matrix representing the two-qubit gate.
    controls: The control qubits.
    target0: The first target qubit.
    target1: The second target qubit.

Returns:
    The DD for the multi-controlled two-qubit gate.)pb");

  dd.def(
      "from_matrix",
      [](dd::Package& p, const MatrixInput& mat) {
        const auto rows = mat.shape(0);
        const auto cols = mat.shape(1);
        if (rows != cols) {
          throw nb::value_error("Matrix must be square.");
        }
        return unwrap(p.makeDDFromMatrix(rows, mat.view()));
      },
      "matrix"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(), R"pb(Create a DD from a matrix.

Args:
    matrix: The matrix. Must be square and have a size that is a power of 2.
        Read-only and strided arrays are supported.

Returns:
    The DD for the matrix.)pb");

  // Reference counting and garbage collection
  dd.def("inc_ref_vec", &dd::Package::incRef<dd::vNode>, "vec"_a,
         "Increment the reference count of a vector.");
  dd.def("inc_ref_mat", &dd::Package::incRef<dd::mNode>, "mat"_a,
         "Increment the reference count of a matrix.");
  dd.def("dec_ref_vec", &releaseRoot<dd::vNode>, "vec"_a,
         "Decrement the reference count of a vector.");
  dd.def("dec_ref_mat", &releaseRoot<dd::mNode>, "mat"_a,
         "Decrement the reference count of a matrix.");
  dd.def("garbage_collect", &dd::Package::garbageCollect, "force"_a = false,
         R"pb(Perform garbage collection on the DDPackage.

Args:
    force: Whether to force garbage collection.
        If set to True, garbage collection is performed regardless of the current memory usage.
        If set to False, garbage collection is only performed if the memory usage exceeds a certain threshold.

Returns:
    Whether any nodes were collected during garbage collection.)pb");

  // Operations on DDs
  dd.def("vector_add",
         static_cast<dd::vEdge (dd::Package::*)(
             const dd::vEdge&, const dd::vEdge&)>(&dd::Package::add),
         "lhs"_a, "rhs"_a,
         // keep the DD package alive while the returned vector DD is alive.
         nb::keep_alive<0, 1>(), R"pb(Add two vectors.

Notes:
    It is the caller's responsibility to update the reference count of the input and output vectors after the operation.

    Both vectors must have the same number of qubits.

Args:
    lhs: The left vector.
    rhs: The right vector.

Returns:
    The sum of the two vectors.)pb");

  dd.def("matrix_add",
         static_cast<dd::mEdge (dd::Package::*)(
             const dd::mEdge&, const dd::mEdge&)>(&dd::Package::add),
         "lhs"_a, "rhs"_a,
         // keep the DD package alive while the returned matrix DD is alive.
         nb::keep_alive<0, 1>(), R"pb(Add two matrices.

Notes:
    It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

    Both matrices must have the same number of qubits.

Args:
    lhs: The left matrix.
    rhs: The right matrix.

Returns:
    The sum of the two matrices.)pb");

  dd.def("conjugate", &dd::Package::conjugate, "vec"_a,
         // keep the DD package alive while the returned vector DD is alive.
         nb::keep_alive<0, 1>(), R"pb(Conjugate a vector.

Notes:
    It is the caller's responsibility to update the reference count of the input and output vectors after the operation.

Args:
    vec: The vector.

Returns:
    The conjugated vector.)pb");

  dd.def("conjugate_transpose", &dd::Package::conjugateTranspose, "mat"_a,
         // keep the DD package alive while the returned matrix DD is alive.
         nb::keep_alive<0, 1>(), R"pb(Conjugate transpose a matrix.

Notes:
    It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

Args:
    mat: The matrix.

Returns:
    The conjugate transposed matrix.)pb");

  dd.def(
      "matrix_vector_multiply",
      [](dd::Package& p, const dd::mEdge& mat, const dd::vEdge& vec) {
        return p.multiply(mat, vec);
      },
      "mat"_a, "vec"_a,
      // keep the DD package alive while the returned vector DD is alive.
      nb::keep_alive<0, 1>(), R"pb(Multiply a matrix with a vector.

Notes:
    It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

    The vector must have at least as many qubits as the matrix non-trivially acts on.

Args:
    mat: The matrix.
    vec: The vector.

Returns:
    The product of the matrix and the vector.)pb");

  dd.def(
      "matrix_multiply",
      [](dd::Package& p, const dd::mEdge& lhs, const dd::mEdge& rhs) {
        return p.multiply(lhs, rhs);
      },
      "lhs"_a, "rhs"_a,
      // keep the DD package alive while the returned matrix DD is alive.
      nb::keep_alive<0, 1>(), R"pb(Multiply two matrices.

Notes:
    It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

Args:
    lhs: The left matrix.
    rhs: The right matrix.

Returns:
    The product of the two matrices.)pb");

  dd.def(
      "inner_product",
      [](dd::Package& p, const dd::vEdge& lhs, const dd::vEdge& rhs) {
        return std::complex<dd::fp>{p.innerProduct(lhs, rhs)};
      },
      "lhs"_a, "rhs"_a, R"pb(Compute the inner product of two vectors.

Notes:
    Both vectors must have the same number of qubits.

Args:
    lhs: The left vector.
    rhs: The right vector.

Returns:
    The inner product of the two vectors.)pb");

  dd.def("fidelity", &dd::Package::fidelity, "lhs"_a, "rhs"_a,
         R"pb(Compute the fidelity of two vectors.

Notes:
    Both vectors must have the same number of qubits.

Args:
    lhs: The left vector.
    rhs: The right vector.

Returns:
    The fidelity of the two vectors.)pb");

  dd.def("expectation_value", bindResult(&dd::Package::expectationValue),
         "observable"_a, "state"_a,
         R"pb(Compute the expectation value of an observable.

Notes:
    The state must have at least as many qubits as the observable non-trivially acts on.

Args:
    observable: The observable.
    state: The state.

Returns:
    The expectation value of the observable.)pb");

  dd.def("vector_kronecker", bindResult(&dd::Package::kronecker<dd::vNode>),
         "top"_a, "bottom"_a, "bottom_num_qubits"_a, "increment_index"_a = true,
         // keep the DD package alive while the returned vector DD is alive.
         nb::keep_alive<0, 1>(),
         R"pb(Compute the Kronecker product of two vectors.

Notes:
    It is the caller's responsibility to update the reference count of the input and output vectors after the operation.

Args:
    top: The top vector.
    bottom: The bottom vector.
    bottom_num_qubits: The number of qubits of the bottom vector.
    increment_index: Whether to increment the indexes of the top vector.

Returns:
    The Kronecker product of the two vectors.)pb");

  dd.def("matrix_kronecker", bindResult(&dd::Package::kronecker<dd::mNode>),
         "top"_a, "bottom"_a, "bottom_num_qubits"_a, "increment_index"_a = true,
         // keep the DD package alive while the returned matrix DD is alive.
         nb::keep_alive<0, 1>(),
         R"pb(Compute the Kronecker product of two matrices.

Notes:
    It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

Args:
    top: The top matrix.
    bottom: The bottom matrix.
    bottom_num_qubits: The number of qubits of the bottom matrix.
    increment_index: Whether to increment the indexes of the top matrix.

Returns:
    The Kronecker product of the two matrices.)pb");

  dd.def("partial_trace", bindResult(&dd::Package::partialTrace), "mat"_a,
         "eliminate"_a,
         // keep the DD package alive while the returned matrix DD is alive.
         nb::keep_alive<0, 1>(), R"pb(Compute the partial trace of a matrix.

Args:
    mat: The matrix.
    eliminate: The qubits to eliminate. Must be at least as long as the number of qubits of the matrix.

Returns:
    The partial trace of the matrix.)pb");

  dd.def(
      "trace",
      [](dd::Package& p, const dd::mEdge& mat, const size_t numQubits) {
        return std::complex<dd::fp>{unwrap(p.trace(mat, numQubits))};
      },
      "mat"_a, "num_qubits"_a, R"pb(Compute the trace of a matrix.

Args:
    mat: The matrix.
    num_qubits: The number of qubits of the matrix.

Returns:
    The trace of the matrix.)pb");
}

} // namespace mqt
