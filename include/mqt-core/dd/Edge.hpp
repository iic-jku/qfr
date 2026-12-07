/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Edge.hpp
/// Decision-diagram edges and edge traversal helpers.

#pragma once

#include "dd/Complex.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/RealNumber.hpp"

#include "llvm/Support/Error.h"

#include <array>
#include <complex>
#include <cstddef>
#include <functional>
#include <string>
#include <unordered_set>

namespace dd {

class ComplexNumbers;
class MemoryManager;

using AmplitudeFunc = std::function<void(std::size_t, const std::complex<fp>&)>;
using ProbabilityFunc = std::function<void(std::size_t, const fp&)>;
using MatrixEntryFunc =
    std::function<void(std::size_t, std::size_t, const std::complex<fp>&)>;

/// A weighted edge pointing to a DD node
///
/// This struct is used to represent the core data structure of the DD
/// package. It is a wrapper around a pointer to a DD node and a complex edge
/// weight.
/// @tparam Node Type of the DD node
template <class Node> struct Edge {
  Node* p;
  Complex w;

  /// Compares node pointers and approximately compares the weights.
  ///
  /// Weight comparison uses a tolerance to account for floating-point error.
  constexpr bool operator==(const Edge& other) const {
    return p == other.p && w.approximatelyEquals(other.w);
  }
  constexpr bool operator!=(const Edge& other) const {
    return !operator==(other);
  }

  /// Get the static zero terminal
  ///
  /// @return the zero terminal
  static constexpr Edge zero() { return terminal(Complex::zero()); }

  /// Get the static one terminal
  ///
  /// @return the one terminal
  static constexpr Edge one() { return terminal(Complex::one()); }

  /// Get a terminal DD with a given edge weight
  ///
  /// @param w the edge weight
  /// @return the terminal DD representing (w)
  [[nodiscard]] static constexpr Edge terminal(const Complex& w) {
    return Edge{Node::getTerminal(), w};
  }

  /// Check whether an edge requires tracking.
  ///
  /// @param e The edge to check.
  /// @return Whether the edge requires tracking.
  [[nodiscard]] static constexpr bool trackingRequired(const Edge& e) {
    return !e.isTerminal() || !constants::isStaticNumber(e.w.r) ||
           !constants::isStaticNumber(e.w.i);
  }

  /// Check whether this is a terminal
  ///
  /// @return whether this is a terminal
  [[nodiscard]] constexpr bool isTerminal() const {
    return Node::isTerminal(p);
  }

  /// Minimum number of qubits needed to cover the root level.
  [[nodiscard]] constexpr size_t minWidth() const {
    return isTerminal() ? 0 : static_cast<size_t>(p->v) + 1;
  }

  /// Returns an error if width does not cover the root level.
  [[nodiscard]] llvm::Error checkWidth(size_t width) const;

  /// Check whether this is a zero terminal
  ///
  /// @return whether this is a zero terminal
  [[nodiscard]] constexpr bool isZeroTerminal() const {
    return isTerminal() && w.exactlyZero();
  }

  /// Check whether this is a one terminal
  ///
  /// @return whether this is a one terminal
  [[nodiscard]] constexpr bool isOneTerminal() const {
    return isTerminal() && w.exactlyOne();
  }

  /// Get a single element of the vector or matrix represented by the DD
  ///
  /// @param numQubits number of qubits in the considered DD
  /// @param decisions string {0, 1, 2, 3}^n describing which outgoing edge
  /// should be followed (for vectors entries are limited to 0 and 1) If string
  /// is longer than required, the additional characters are ignored.
  /// Returns an error if the path or requested width is too short
  /// Returns an error if a used path digit is outside the radix
  /// @return the complex amplitude of the specified element
  [[nodiscard]] llvm::Expected<std::complex<fp>>
  getValueByPath(std::size_t numQubits, const std::string& decisions) const;

  /// Get the size of the DD
  ///
  /// The size of a DD is defined as the number of nodes (including the
  /// terminal node) in the DD.
  /// @return the size of the DD
  [[nodiscard]] std::size_t size() const;

  /// Mark the edge as used.
  void mark() const noexcept;

  /// Unmark the edge.
  void unmark() const noexcept;

private:
  /// Recursively traverse the DD and count the number of nodes
  ///
  /// @param visited set of visited nodes
  /// @return the size of the DD
  [[nodiscard]] std::size_t
  size(std::unordered_set<const Node*>& visited) const;
};

/// Get a normalized vector DD from a fresh node and a list of edges
///
/// @param p the fresh node
/// @param e the list of edges that form the successor nodes
/// @param mm a reference to the memory manager (for returning unused nodes)
/// @param cn a reference to the complex number manager (for adding new
/// complex numbers)
/// @return the normalized vector DD
Edge<vNode> normalize(vNode* p, const std::array<Edge<vNode>, RADIX>& e,
                      MemoryManager& mm, ComplexNumbers& cn);

/// Get a single element of the vector represented by the DD
///
/// @param edge the vector DD
/// @param i index of the element
/// Returns an error if the index is outside the vector
/// @return the complex value of the amplitude
[[nodiscard]] llvm::Expected<std::complex<fp>>
getValueByIndex(const Edge<vNode>& edge, size_t i);

/// Get the vector represented by the DD
///
/// @param edge the vector DD
/// @param threshold amplitudes with a magnitude below this threshold will be
/// ignored
/// Returns an error if the vector dimension does not fit in size_t.
/// @return the vector
[[nodiscard]] llvm::Expected<CVec> getVector(const Edge<vNode>& edge,
                                             fp threshold = 0.);

/// Get the sparse vector represented by the DD
///
/// @param edge the vector DD
/// @param threshold amplitudes with a magnitude below this threshold will be
/// ignored
/// Returns an error if basis indices do not fit in size_t.
/// @return the sparse vector
[[nodiscard]] llvm::Expected<SparseCVec>
getSparseVector(const Edge<vNode>& edge, fp threshold = 0.);

/// Visit vector amplitudes in ascending basis-index order without storing them.
///
/// Zero-weight child edges and paths below @p threshold are skipped. The
/// callback is borrowed for this call and must be nonempty and nonthrowing.
/// Basis indices must fit in size_t.
/// Fails before invoking the callback if a basis index cannot fit in size_t.
[[nodiscard]] llvm::Error traverseVector(const Edge<vNode>& edge,
                                         const AmplitudeFunc& f,
                                         fp threshold = 0.);

/// Print the vector represented by the DD
///
/// @note This function scales exponentially with the number of qubits.
/// Returns an error if the vector dimension does not fit in size_t.
[[nodiscard]] llvm::Error printVector(const Edge<vNode>& edge);

/// Add the amplitudes of a vector DD to a vector
///
/// @param edge the vector DD
/// @param amplitudes the destination vector, sized for the full DD dimension
/// Returns an error if the DD dimension does not fit in size_t or the
/// destination vector is too small.
[[nodiscard]] llvm::Error addToVector(const Edge<vNode>& edge,
                                      CVec& amplitudes);

/// Get a normalized matrix DD from a fresh node and a list of edges
///
/// @param p the fresh node
/// @param e the list of edges that form the successor nodes
/// @param mm a reference to the memory manager (for returning unused nodes)
/// @param cn a reference to the complex number manager (for adding new
/// complex numbers)
/// @return the normalized matrix DD
Edge<mNode> normalize(mNode* p, const std::array<Edge<mNode>, NEDGE>& e,
                      MemoryManager& mm, ComplexNumbers& cn);

/// Check whether the matrix represented by the DD is the identity
///
/// @return whether the matrix is the identity
[[nodiscard]] inline bool isIdentity(const Edge<mNode>& edge,
                                     const bool upToGlobalPhase = true) {
  if (edge.p != nullptr) {
    return false;
  }
  if (upToGlobalPhase) {
    return !edge.w.exactlyZero();
  }
  return edge.w.exactlyOne();
}

/// Get a single element of the matrix represented by the DD
///
/// @param edge the matrix DD
/// @param numQubits number of qubits in the considered DD
/// @param i row index of the element
/// @param j column index of the element
/// Returns an error if either index is outside the matrix or the
/// requested width does not cover the DD.
/// @return the complex value of the entry
[[nodiscard]] llvm::Expected<std::complex<fp>>
getValueByIndex(const Edge<mNode>& edge, size_t numQubits, size_t i, size_t j);

/// Get the matrix represented by the DD
///
/// @param edge the matrix DD
/// @param numQubits number of qubits in the considered DD
/// @param threshold entries with a magnitude below this threshold will be
/// ignored
/// Returns an error if the width does not cover the DD or the matrix
/// dimension does not fit in size_t.
/// @return the matrix
[[nodiscard]] llvm::Expected<CMat>
getMatrix(const Edge<mNode>& edge, size_t numQubits, fp threshold = 0.);

/// Get the sparse matrix represented by the DD
///
/// @param edge the matrix DD
/// @param numQubits number of qubits in the considered DD
/// @param threshold entries with a magnitude below this threshold will be
/// ignored
/// Returns an error if the width does not cover the DD or basis
/// indices do not fit in size_t.
/// @return the sparse matrix
[[nodiscard]] llvm::Expected<SparseCMat>
getSparseMatrix(const Edge<mNode>& edge, size_t numQubits, fp threshold = 0.);

/// Print the matrix represented by the DD
///
/// @param edge the matrix DD
/// @param numQubits number of qubits in the considered DD
/// @note This function scales exponentially with the number of qubits.
/// Returns an error if the width does not cover the DD or the matrix
/// dimension does not fit in size_t.
[[nodiscard]] llvm::Error printMatrix(const Edge<mNode>& edge,
                                      size_t numQubits);

/// Recursively traverse the DD and call a function for each non-zero
/// matrix entry.
///
/// One nonempty, nonthrowing callback instance is used for the entire
/// traversal.
/// @param edge the matrix DD
/// @param amp the accumulated amplitude from previous traversals
/// @param i the current row index in the matrix
/// @param j the current column index in the matrix
/// @param f This function is called for each non-zero matrix entry with the
/// row index, the column index and the amplitude as arguments.
/// @param level the current level in the DD (ranges from 1 to n for regular
/// nodes and is 0 for the terminal node)
/// @param threshold entries with a magnitude below this threshold will be
/// ignored
/// Returns an error if the level does not cover the DD or basis
/// indices do not fit in size_t.
[[nodiscard]] llvm::Error traverseMatrix(const Edge<mNode>& edge,
                                         const std::complex<fp>& amp, size_t i,
                                         size_t j, MatrixEntryFunc f,
                                         size_t level, fp threshold = 0.);
} // namespace dd

template <class Node> struct std::hash<dd::Edge<Node>> {
  std::size_t operator()(dd::Edge<Node> const& e) const noexcept;
};
