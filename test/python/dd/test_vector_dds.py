# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for VectorDDs in the MQT Core DD package."""

from __future__ import annotations

import gc

import numpy as np
import pytest

from mqt.core.dd import BasisStates, DDPackage, VectorDD


def test_vector_array_ownership() -> None:
    """Test vector array ownership and write access."""
    package = DDPackage(2)
    vector_dd = package.zero_state(2)
    vector = vector_dd.get_vector()

    assert vector.dtype == np.complex128
    assert vector.shape == (4,)
    assert vector.flags.c_contiguous
    assert vector.flags.writeable  # spellchecker:disable-line

    vector[0] = 2 + 3j
    assert np.allclose(vector_dd.get_vector(), [1, 0, 0, 0])

    view = vector[::2]
    package.dec_ref_vec(vector_dd)
    del vector, vector_dd, package
    gc.collect()

    assert np.allclose(view, [2 + 3j, 0])
    view[0] = -1j
    assert np.allclose(view[0], -1j)


def test_basis_states() -> None:
    """Construct representative states through each Python binding."""
    package = DDPackage(3)
    states = (
        (package.basis_state(2, [BasisStates.plus, BasisStates.one]), [0, 0, 2**-0.5, 2**-0.5]),
        (package.ghz_state(3), [2**-0.5, 0, 0, 0, 0, 0, 0, 2**-0.5]),
        (package.w_state(3), np.array([0, 1, 1, 0, 1, 0, 0, 0]) / np.sqrt(3)),
    )
    for state, expected in states:
        np.testing.assert_allclose(state.get_vector(), expected)
        package.dec_ref_vec(state)


def test_seeded_measurement() -> None:
    """Each explicit seed restarts the measurement on the supplied state."""
    package = DDPackage(8)
    state = package.basis_state(8, [BasisStates.plus] * 8)
    for seed in (0, 2**32 - 1):
        expected = package.measure_all(state, seed=seed)
        assert package.measure_all(state, seed=seed) == expected
    package.dec_ref_vec(state)


def test_from_strided_vector() -> None:
    """Preserve offsets, negative strides, and read-only broadcast amplitudes."""
    package = DDPackage(3)
    values = np.arange(16, dtype=np.float64)
    vector = values + 1j * (values + 1)
    for view in (vector[1::2], vector[7::-1], np.broadcast_to(vector[3], (8,))):
        state = package.from_vector(view)
        package.garbage_collect(force=True)
        assert np.allclose(state.get_vector(), view)
        package.dec_ref_vec(state)


def test_from_vector_dimensions() -> None:
    """Reject oversized vectors and retain scalar states across collection."""
    package = DDPackage(1)
    for length in (3, 4, 8):
        with pytest.raises(ValueError, match=r"power of two|capacity"):
            package.from_vector(np.zeros(length, dtype=np.complex128))
    empty_package = DDPackage(0)
    with pytest.raises(ValueError, match="capacity"):
        empty_package.from_vector(np.zeros(2, dtype=np.complex128))
    for vector in (np.empty(0, dtype=np.complex128), np.array([0.25 + 0.5j])):
        state = empty_package.from_vector(vector)
        empty_package.garbage_collect(force=True)
        expected = vector if vector.size else np.array([1])
        assert np.allclose(state.get_vector(), expected)
        empty_package.dec_ref_vec(state)


def test_measurement_rejects_missing_qubits() -> None:
    """Reject qubits outside the state even when they fit in the package."""
    package = DDPackage(4)
    for width in (0, 2):
        state = package.zero_state(width)
        before = state.get_vector().copy()
        with pytest.raises(ValueError, match="outside the state"):
            package.measure_collapsing(state, width)
        assert np.array_equal(state.get_vector(), before)
        package.dec_ref_vec(state)


@pytest.mark.parametrize("measure_all", [False, True])
@pytest.mark.parametrize("released", [False, True])
def test_collapsing_measurement_requires_root(*, measure_all: bool, released: bool) -> None:
    """Reject released roots and roots owned by another package before modifying them."""
    owner = DDPackage(2)
    state = owner.ghz_state(2)
    before = state.get_vector().copy()
    if released:
        owner.dec_ref_vec(state)
        package = owner
    else:
        package = DDPackage(2)

    if measure_all:
        with pytest.raises(ValueError, match="Edge is not part of the root set"):
            package.measure_all(state, collapse=True)
    else:
        with pytest.raises(ValueError, match="Edge is not part of the root set"):
            package.measure_collapsing(state, 0)

    assert np.array_equal(state.get_vector(), before)
    if not released:
        owner.dec_ref_vec(state)


@pytest.mark.parametrize("width", [0, 1, 3])
def test_indexing(width: int) -> None:
    """Use logical vector length for positive and negative indices."""
    package = DDPackage(width)
    state = package.computational_basis_state(width, [True] * width)
    dense = state.get_vector()
    for index in range(-len(dense), len(dense)):
        assert state[index] == dense[index]
    for index in (-len(dense) - 1, len(dense), -(1 << 63)):
        with pytest.raises(IndexError):
            _ = state[index]
    package.dec_ref_vec(state)


@pytest.mark.parametrize("width", [63, 64, 65])
def test_wide_indexing(width: int) -> None:
    """Normalize negative indices without overflowing the native width."""
    package = DDPackage(width)
    for index in (0, 1, -1, -2, -(1 << 63)):
        normalized = index % (1 << width)
        state = package.computational_basis_state(width, [bool(normalized & (1 << bit)) for bit in range(width)])
        assert state[index] == 1
        assert state[index + 1] == 0
        package.dec_ref_vec(state)


def test_invalid_path() -> None:
    """Raise a Python exception for invalid vector path digits."""
    package = DDPackage(1)
    state = package.zero_state(1)
    with pytest.raises(ValueError, match="invalid digit"):
        state.get_amplitude(1, "2")
    assert state.get_amplitude(1, "0ignored") == 1
    package.dec_ref_vec(state)


@pytest.mark.parametrize("data", [b"1\n1\n0 2 (-1 1) ()\n", b"1\n1\n0 0 (-1 1) ()\n1 2 (0 1) ()\n"])
def test_deserialize_skipped_levels(data: bytes) -> None:
    """Reject malformed vectors before measurement can encounter a missing qubit."""
    with pytest.raises(RuntimeError, match="consecutive qubit levels"):
        VectorDD.from_bytes(DDPackage(3), data, binary=False)


def test_untracked_release() -> None:
    """Reject an unbalanced release at the Python boundary."""
    package = DDPackage(1)
    state = package.zero_state(1)
    package.dec_ref_vec(state)
    with pytest.raises(ValueError, match="Edge is not part of the root set"):
        package.dec_ref_vec(state)
