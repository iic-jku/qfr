# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""MQT Core decision diagram module."""

import enum
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from typing_extensions import override

class Control:
    """Control a raw matrix DD operation with one qubit.

    Args:
        qubit: Control qubit index.
        type_: Control polarity.
    """

    def __init__(self, qubit: int, type_: Control.Type = ...) -> None: ...

    class Type(enum.Enum):
        """Control polarity."""

        Pos = 1

        Neg = 0

    @property
    def qubit(self) -> int:
        """Control qubit index."""

    @property
    def type_(self) -> Control.Type:
        """Control polarity."""

    @override
    def __eq__(self, arg: object, /) -> bool: ...
    @override
    def __ne__(self, arg: object, /) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class VectorDD:
    """A class representing a vector decision diagram (DD)."""

    def is_terminal(self) -> bool:
        """Check if the DD is a terminal node."""

    def is_zero_terminal(self) -> bool:
        """Check if the DD is a zero terminal node."""

    def size(self) -> int:
        """Get the size of the DD by traversing it once."""

    def __getitem__(self, key: int) -> complex:
        """Get the amplitude of a basis state by index."""

    def get_amplitude(self, num_qubits: int, decisions: str) -> complex:
        """Get the amplitude of a basis state by decisions.

        Args:
            num_qubits: The number of qubits.
            decisions: The decisions as a string of bits (`0` or `1`), where `decisions[i]` corresponds to the successor to follow at level `i` of the DD.
                Must be at least `num_qubits` long.

        Returns:
            The amplitude of the basis state.
        """

    def get_vector(
        self, threshold: float = 0.0
    ) -> Annotated[NDArray[np.complex128], {"shape": (None,), "order": "C", "device": "cpu"}]:
        """Get the state vector represented by the DD.

        Args:
            threshold: The threshold for not including amplitudes in the state vector. Defaults to 0.0.

        Returns:
            The state vector.

        Raises:
            MemoryError: If the memory allocation fails.
        """

    def to_bytes(self, binary: bool = True) -> bytes:
        """Serialize the DD to bytes.

        Args:
            binary: Whether to use the binary serialization format. Defaults to True.
                If False, the textual serialization format is used.

        Returns:
            The serialized DD.

        Notes:
            The binary format is not portable across different architectures or platforms.
        """

    @staticmethod
    def from_bytes(dd_package: DDPackage, data: bytes, binary: bool = True) -> VectorDD:
        """Deserialize a DD from bytes.

        Args:
            dd_package: The DD package that owns the deserialized DD.
            data: The serialized DD.
            binary: Whether the data uses the binary serialization format. Defaults to True.
                If False, the textual serialization format is expected.

        Returns:
            The deserialized DD.

        Notes:
            The binary format is not portable across different architectures or platforms.
        """

    def to_dot(
        self,
        colored: bool = True,
        edge_labels: bool = False,
        classic: bool = False,
        memory: bool = False,
        format_as_polar: bool = True,
    ) -> str:
        """Convert the DD to a DOT graph that can be plotted via Graphviz.

        Args:
            colored: Whether to use colored edge weights
            edge_labels: Whether to include edge weights as labels.
            classic: Whether to use the classic DD visualization style.
            memory: Whether to include memory information. For debugging purposes only.
            format_as_polar: Whether to format the edge weights in polar coordinates.

        Returns:
            The DOT graph.
        """

    def to_svg(
        self,
        filename: str,
        colored: bool = True,
        edge_labels: bool = False,
        classic: bool = False,
        memory: bool = False,
        format_as_polar: bool = True,
    ) -> None:
        """Convert the DD to an SVG file that can be viewed in a browser.

        Uses PyGraphviz 2 or later when installed. Otherwise, requires the `dot` command
        from Graphviz to be available in the PATH.

        Args:
            filename: The filename of the SVG file. Any file extension will be replaced by `.dot` and then `.svg`.
            colored: Whether to use colored edge weights.
            edge_labels: Whether to include edge weights as labels.
            classic: Whether to use the classic DD visualization style.
            memory: Whether to include memory information. For debugging purposes only.
            format_as_polar: Whether to format the edge weights in polar coordinates.
        """

class MatrixDD:
    """A class representing a matrix decision diagram (DD)."""

    def is_terminal(self) -> bool:
        """Check if the DD is a terminal node."""

    def is_zero_terminal(self) -> bool:
        """Check if the DD is a zero terminal node."""

    def is_identity(self, up_to_global_phase: bool = True) -> bool:
        """Check if the DD represents the identity matrix.

        Args:
            up_to_global_phase: Whether to ignore global phase.

        Returns:
            Whether the DD represents the identity matrix.
        """

    def size(self) -> int:
        """Get the size of the DD by traversing it once."""

    def get_entry(self, num_qubits: int, row: int, col: int) -> complex:
        """Get the entry of the matrix by row and column index."""

    def get_entry_by_path(self, num_qubits: int, decisions: str) -> complex:
        """Get the entry of the matrix by decisions.

        Args:
            num_qubits: The number of qubits; must cover the matrix DD.
            decisions: The decisions as a string of `0`, `1`, `2`, or `3`, where `decisions[i]` corresponds to the successor to follow at level `i` of the DD.
                Must be at least `num_qubits` long.

        Returns:
            The entry of the matrix.
        """

    def get_matrix(
        self, num_qubits: int, threshold: float = 0.0
    ) -> Annotated[NDArray[np.complex128], {"shape": (None, None), "order": "C", "device": "cpu"}]:
        """Get the matrix represented by the DD.

        Args:
            num_qubits: The number of qubits; must cover the matrix DD and be at most 20.
            threshold: The threshold for not including entries in the matrix. Defaults to 0.0.

        Returns:
            The matrix.

        Raises:
            MemoryError: If the memory allocation fails.
        """

    def to_bytes(self, binary: bool = True) -> bytes:
        """Serialize the DD to bytes.

        Args:
            binary: Whether to use the binary serialization format. Defaults to True.
                If False, the textual serialization format is used.

        Returns:
            The serialized DD.

        Notes:
            The binary format is not portable across different architectures or platforms.
        """

    @staticmethod
    def from_bytes(dd_package: DDPackage, data: bytes, binary: bool = True) -> MatrixDD:
        """Deserialize a DD from bytes.

        Args:
            dd_package: The DD package that owns the deserialized DD.
            data: The serialized DD.
            binary: Whether the data uses the binary serialization format. Defaults to True.
                If False, the textual serialization format is expected.

        Returns:
            The deserialized DD.

        Notes:
            The binary format is not portable across different architectures or platforms.
        """

    def to_dot(
        self,
        colored: bool = True,
        edge_labels: bool = False,
        classic: bool = False,
        memory: bool = False,
        format_as_polar: bool = True,
    ) -> str:
        """Convert the DD to a DOT graph that can be plotted via Graphviz.

        Args:
            colored: Whether to use colored edge weights
            edge_labels: Whether to include edge weights as labels.
            classic: Whether to use the classic DD visualization style.
            memory: Whether to include memory information. For debugging purposes only.
            format_as_polar: Whether to format the edge weights in polar coordinates.

        Returns:
            The DOT graph.
        """

    def to_svg(
        self,
        filename: str,
        colored: bool = True,
        edge_labels: bool = False,
        classic: bool = False,
        memory: bool = False,
        format_as_polar: bool = True,
    ) -> None:
        """Convert the DD to an SVG file that can be viewed in a browser.

        Uses PyGraphviz 2 or later when installed. Otherwise, requires the `dot` command
        from Graphviz to be available in the PATH.

        Args:
            filename: The filename of the SVG file. Any file extension will be replaced by `.dot` and then `.svg`.
            colored: Whether to use colored edge weights.
            edge_labels: Whether to include edge weights as labels.
            classic: Whether to use the classic DD visualization style.
            memory: Whether to include memory information. For debugging purposes only.
            format_as_polar: Whether to format the edge weights in polar coordinates.
        """

class DDPackage:
    """Create and manipulate decision diagrams.

    The package owns DD storage, unique tables, and cached computation results.
    It provides reference counting and garbage collection.

    Notes:
        It is undefined behavior to pass VectorDD or MatrixDD objects that were created with a different DDPackage to the methods of the DDPackage.
        The only exception is the identity DD returned by identity(), which represents the global one-terminal and can be used with any DDPackage instance.

    Args:
        num_qubits: The maximum number of qubits that the DDPackage can handle.
            Defaults to 32; use `resize` to grow the capacity.
    """

    def __init__(self, num_qubits: int = 32) -> None: ...
    def resize(self, num_qubits: int) -> None:
        """Grow the DDPackage to accommodate more qubits.

        Args:
            num_qubits: The requested capacity, at least the current capacity.

        Raises:
            ValueError: If num_qubits is less than the current capacity or exceeds the supported limit.
        """

    @property
    def max_qubits(self) -> int:
        """The maximum number of qubits that the DDPackage can handle."""

    def zero_state(self, num_qubits: int) -> VectorDD:
        """Create the DD for the zero state :math:`| 0 \\ldots 0 \\rangle`.

        Args:
            num_qubits: The number of qubits.
                Must not be greater than the number of qubits the DDPackage is configured with.

        Returns:
            The DD for the zero state.
            The resulting state is guaranteed to have its reference count increased.
        """

    def computational_basis_state(self, num_qubits: int, state: Sequence[bool]) -> VectorDD:
        """Create the DD for the computational basis state :math:`| b_{n - 1} \\ldots b_0 \\rangle`.

        Args:
            num_qubits: The number of qubits.
                Must not be greater than the number of qubits the DDPackage is configured with.
            state: The state as a list of booleans.
                Must be at least `num_qubits` long.

        Returns:
            The DD for the computational basis state.
            The resulting state is guaranteed to have its reference count increased.
        """

    def basis_state(self, num_qubits: int, state: Sequence[BasisStates]) -> VectorDD:
        """Create the DD for the basis state :math:`| B_{n - 1} \\ldots B_0 \\rangle`, where :math:`B_i \\in \\{0, 1, +\\, -\\, L, R\\}`.

        Args:
            num_qubits: The number of qubits.
                Must not be greater than the number of qubits the DDPackage is configured with.
            state: The state as an iterable of :class:`BasisStates`.
                Must be at least `num_qubits` long.

        Returns:
            The DD for the basis state.
            The resulting state is guaranteed to have its reference count increased.
        """

    def ghz_state(self, num_qubits: int) -> VectorDD:
        """Create the DD for the GHZ state :math:`\\frac{1}{\\sqrt{2}} (| 0 \\ldots 0 \\rangle + |1 \\ldots 1 \\rangle)`.

        Args:
            num_qubits: The number of qubits.
                Must not be greater than the number of qubits the DDPackage is configured with.

        Returns:
            The DD for the GHZ state.
            The resulting state is guaranteed to have its reference count increased.
        """

    def w_state(self, num_qubits: int) -> VectorDD:
        """Create the DD for the W state :math:`|W\\rangle`.

        .. math::
            |W\\rangle = \\frac{1}{\\sqrt{n}} (| 100 \\ldots 0 \\rangle + | 010 \\ldots 0 \\rangle + \\ldots + | 000 \\ldots 1 \\rangle)

        Args:
            num_qubits: The number of qubits.
                Must not be greater than the number of qubits the DDPackage is configured with.

        Returns:
            The DD for the W state.
            The resulting state is guaranteed to have its reference count increased.
        """

    def from_vector(self, state: Annotated[NDArray[np.complex128], {"shape": (None,), "writable": False}]) -> VectorDD:
        """Create a DD from a state vector.

        Args:
            state: The state vector. Read-only and strided arrays are supported.
                Must have a length that is a power of 2.
                Must not require more qubits than the DDPackage is configured with.

        Returns:
            The DD for the vector.
            The resulting state is guaranteed to have its reference count increased.
        """

    def measure_collapsing(self, vec: VectorDD, qubit: int, *, seed: int | None = None) -> str:
        """Measure a qubit and collapse the DD.

        Notes:
            Automatically manages the reference count of the input and output DDs.
            The input DD must have a non-zero reference count.

        Args:
            vec: The input DD.
            qubit: The qubit to measure.
            seed: Optional seed for this measurement.

        Returns:
            The measurement outcome.
        """

    def measure_all(self, vec: VectorDD, collapse: bool = False, *, seed: int | None = None) -> str:
        """Measure all qubits.

        Notes:
            Automatically manages the reference count of the input and output DDs.
            The input DD must have a non-zero reference count.

        Args:
            vec: The input DD.
            collapse: Whether to collapse the DD.
            seed: Optional seed for this measurement.

        Returns:
            The measurement outcome.
        """

    @staticmethod
    def identity() -> MatrixDD:
        """Create the DD for the identity matrix :math:`I`.

        Notes:
            Returns the global one-terminal (identity matrix), which is package-agnostic and safe to use across DDPackage instances.

        Returns:
            The DD for the identity matrix.
        """

    def single_qubit_gate(self, matrix: Annotated[NDArray[np.complex128], {"shape": (2, 2)}], target: int) -> MatrixDD:
        """Create the DD for a single-qubit gate.

        Args:
            matrix: The :math:`2 \\times 2` matrix representing the single-qubit gate.
            target: The target qubit.

        Returns:
            The DD for the single-qubit gate.
        """

    def controlled_single_qubit_gate(
        self, matrix: Annotated[NDArray[np.complex128], {"shape": (2, 2)}], control: Control | int, target: int
    ) -> MatrixDD:
        """Create the DD for a controlled single-qubit gate.

        Args:
            matrix: The :math:`2 \\times 2` matrix representing the single-qubit gate.
            control: The control qubit.
            target: The target qubit.

        Returns:
            The DD for the controlled single-qubit gate.
        """

    def multi_controlled_single_qubit_gate(
        self,
        matrix: Annotated[NDArray[np.complex128], {"shape": (2, 2)}],
        controls: AbstractSet[Control | int],
        target: int,
    ) -> MatrixDD:
        """Create the DD for a multi-controlled single-qubit gate.

        Args:
            matrix: The :math:`2 \\times 2` matrix representing the single-qubit gate.
            controls: The control qubits.
            target: The target qubit.

        Returns:
            The DD for the multi-controlled single-qubit gate.
        """

    def two_qubit_gate(
        self, matrix: Annotated[NDArray[np.complex128], {"shape": (4, 4)}], target0: int, target1: int
    ) -> MatrixDD:
        """Create the DD for a two-qubit gate.

        Args:
            matrix: The :math:`4 \\times 4` matrix representing the two-qubit gate.
            target0: The first target qubit.
            target1: The second target qubit.

        Returns:
            The DD for the two-qubit gate.
        """

    def controlled_two_qubit_gate(
        self,
        matrix: Annotated[NDArray[np.complex128], {"shape": (4, 4)}],
        control: Control | int,
        target0: int,
        target1: int,
    ) -> MatrixDD:
        """Create the DD for a controlled two-qubit gate.

        Args:
            matrix: The :math:`4 \\times 4` matrix representing the two-qubit gate.
            control: The control qubit.
            target0: The first target qubit.
            target1: The second target qubit.

        Returns:
            The DD for the controlled two-qubit gate.
        """

    def multi_controlled_two_qubit_gate(
        self,
        matrix: Annotated[NDArray[np.complex128], {"shape": (4, 4)}],
        controls: AbstractSet[Control | int],
        target0: int,
        target1: int,
    ) -> MatrixDD:
        """Create the DD for a multi-controlled two-qubit gate.

        Args:
            matrix: The :math:`4 \\times 4` matrix representing the two-qubit gate.
            controls: The control qubits.
            target0: The first target qubit.
            target1: The second target qubit.

        Returns:
            The DD for the multi-controlled two-qubit gate.
        """

    def from_matrix(
        self, matrix: Annotated[NDArray[np.complex128], {"shape": (None, None), "writable": False}]
    ) -> MatrixDD:
        """Create a DD from a matrix.

        Args:
            matrix: The matrix. Must be square and have a size that is a power of 2.
                Read-only and strided arrays are supported.

        Returns:
            The DD for the matrix.
        """

    def inc_ref_vec(self, vec: VectorDD) -> None:
        """Increment the reference count of a vector."""

    def inc_ref_mat(self, mat: MatrixDD) -> None:
        """Increment the reference count of a matrix."""

    def dec_ref_vec(self, vec: VectorDD) -> None:
        """Decrement the reference count of a vector."""

    def dec_ref_mat(self, mat: MatrixDD) -> None:
        """Decrement the reference count of a matrix."""

    def garbage_collect(self, force: bool = False) -> bool:
        """Perform garbage collection on the DDPackage.

        Args:
            force: Whether to force garbage collection.
                If set to True, garbage collection is performed regardless of the current memory usage.
                If set to False, garbage collection is only performed if the memory usage exceeds a certain threshold.

        Returns:
            Whether any nodes were collected during garbage collection.
        """

    def vector_add(self, lhs: VectorDD, rhs: VectorDD) -> VectorDD:
        """Add two vectors.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output vectors after the operation.

            Both vectors must have the same number of qubits.

        Args:
            lhs: The left vector.
            rhs: The right vector.

        Returns:
            The sum of the two vectors.
        """

    def matrix_add(self, lhs: MatrixDD, rhs: MatrixDD) -> MatrixDD:
        """Add two matrices.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

            Both matrices must have the same number of qubits.

        Args:
            lhs: The left matrix.
            rhs: The right matrix.

        Returns:
            The sum of the two matrices.
        """

    def conjugate(self, vec: VectorDD) -> VectorDD:
        """Conjugate a vector.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output vectors after the operation.

        Args:
            vec: The vector.

        Returns:
            The conjugated vector.
        """

    def conjugate_transpose(self, mat: MatrixDD) -> MatrixDD:
        """Conjugate transpose a matrix.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

        Args:
            mat: The matrix.

        Returns:
            The conjugate transposed matrix.
        """

    def matrix_vector_multiply(self, mat: MatrixDD, vec: VectorDD) -> VectorDD:
        """Multiply a matrix with a vector.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

            The vector must have at least as many qubits as the matrix non-trivially acts on.

        Args:
            mat: The matrix.
            vec: The vector.

        Returns:
            The product of the matrix and the vector.
        """

    def matrix_multiply(self, lhs: MatrixDD, rhs: MatrixDD) -> MatrixDD:
        """Multiply two matrices.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

        Args:
            lhs: The left matrix.
            rhs: The right matrix.

        Returns:
            The product of the two matrices.
        """

    def inner_product(self, lhs: VectorDD, rhs: VectorDD) -> complex:
        """Compute the inner product of two vectors.

        Notes:
            Both vectors must have the same number of qubits.

        Args:
            lhs: The left vector.
            rhs: The right vector.

        Returns:
            The inner product of the two vectors.
        """

    def fidelity(self, lhs: VectorDD, rhs: VectorDD) -> float:
        """Compute the fidelity of two vectors.

        Notes:
            Both vectors must have the same number of qubits.

        Args:
            lhs: The left vector.
            rhs: The right vector.

        Returns:
            The fidelity of the two vectors.
        """

    def expectation_value(self, observable: MatrixDD, state: VectorDD) -> float:
        """Compute the expectation value of an observable.

        Notes:
            The state must have at least as many qubits as the observable non-trivially acts on.

        Args:
            observable: The observable.
            state: The state.

        Returns:
            The expectation value of the observable.
        """

    def vector_kronecker(
        self, top: VectorDD, bottom: VectorDD, bottom_num_qubits: int, increment_index: bool = True
    ) -> VectorDD:
        """Compute the Kronecker product of two vectors.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output vectors after the operation.

        Args:
            top: The top vector.
            bottom: The bottom vector.
            bottom_num_qubits: The number of qubits of the bottom vector.
            increment_index: Whether to increment the indexes of the top vector.

        Returns:
            The Kronecker product of the two vectors.
        """

    def matrix_kronecker(
        self, top: MatrixDD, bottom: MatrixDD, bottom_num_qubits: int, increment_index: bool = True
    ) -> MatrixDD:
        """Compute the Kronecker product of two matrices.

        Notes:
            It is the caller's responsibility to update the reference count of the input and output matrices after the operation.

        Args:
            top: The top matrix.
            bottom: The bottom matrix.
            bottom_num_qubits: The number of qubits of the bottom matrix.
            increment_index: Whether to increment the indexes of the top matrix.

        Returns:
            The Kronecker product of the two matrices.
        """

    def partial_trace(self, mat: MatrixDD, eliminate: Sequence[bool]) -> MatrixDD:
        """Compute the partial trace of a matrix.

        Args:
            mat: The matrix.
            eliminate: The qubits to eliminate. Must be at least as long as the number of qubits of the matrix.

        Returns:
            The partial trace of the matrix.
        """

    def trace(self, mat: MatrixDD, num_qubits: int) -> complex:
        """Compute the trace of a matrix.

        Args:
            mat: The matrix.
            num_qubits: The number of qubits of the matrix.

        Returns:
            The trace of the matrix.
        """

class BasisStates(enum.Enum):
    """Enumeration of basis states."""

    zero = 0
    """The computational basis state :math:`|0\\rangle`."""

    one = 1
    """The computational basis state :math:`|1\\rangle`."""

    plus = 2
    """
    The superposition state :math:`|+\\rangle = \\frac{1}{\\sqrt{2}} (|0\\rangle + |1\\rangle)`.
    """

    minus = 3
    """
    The superposition state :math:`|-\\rangle = \\frac{1}{\\sqrt{2}} (|0\\rangle - |1\\rangle)`.
    """

    right = 4
    """
    The superposition state :math:`|R\\rangle = \\frac{1}{\\sqrt{2}} (|0\\rangle - i |1\\rangle)`.
    """

    left = 5
    """
    The superposition state :math:`|L\\rangle = \\frac{1}{\\sqrt{2}} (|0\\rangle + i |1\\rangle)`.
    """
