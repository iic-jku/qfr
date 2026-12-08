/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file ComplexNumbers.hpp
/// Complex-number table and arithmetic manager for decision diagrams.

#pragma once

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/RealNumberUniqueTable.hpp"

#include "llvm/Support/Error.h"

#include <complex>
#include <cstddef>

namespace dd {

struct ComplexValue;

/// A class for managing complex numbers in the DD package.
class ComplexNumbers {

public:
  /// Default constructor.
  explicit ComplexNumbers(RealNumberUniqueTable& table)
      : uniqueTable(&table) {};
  /// Default destructor.
  ~ComplexNumbers() = default;

  /// Set the numerical tolerance for comparisons of floats.
  ///
  /// This is global to all packages. Existing DDs are not recanonicalized.
  ///
  /// @param tol The new positive, normal tolerance.
  /// Return failure if the tolerance is not positive and normal.
  [[nodiscard]] static llvm::Error setTolerance(fp tol);

  /// Compute the squared magnitude of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The squared magnitude.
  [[nodiscard]] static fp mag2(const Complex& a) noexcept;

  /// Compute the magnitude of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The magnitude.
  [[nodiscard]] static fp mag(const Complex& a) noexcept;

  /// Compute the argument of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The argument.
  [[nodiscard]] static fp arg(const Complex& a) noexcept;

  /// Compute the complex conjugate of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The complex conjugate.
  /// @note Conjugation is efficiently handled by just flipping the sign of the
  /// imaginary pointer.
  [[nodiscard]] static Complex conj(const Complex& a) noexcept;

  /// Compute the negation of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The negation.
  /// @note Negation is efficiently handled by just flipping the sign of both
  /// pointers.
  [[nodiscard]] static Complex neg(const Complex& a) noexcept;

  /// Lookup a complex value in the complex table; if not found add it.
  ///
  /// @param c The complex number.
  /// @return The found or added complex number.
  [[nodiscard]] Complex lookup(const Complex& c);

  /// @see lookup(fp r, fp i)
  [[nodiscard]] Complex lookup(const std::complex<fp>& c);

  /// @see lookup(fp r, fp i)
  [[nodiscard]] Complex lookup(const ComplexValue& c);

  /// Lookup a real value in the complex table; if not found add it.
  ///
  /// @param r The real number.
  /// @return The found or added complex number with real part r and imaginary
  /// part zero.
  [[nodiscard]] Complex lookup(fp r);

  /// Lookup a complex value in the complex table; if not found add it.
  ///
  /// @param r The real part.
  /// @param i The imaginary part.
  /// @return The found or added complex number.
  /// @see RealNumberUniqueTable::lookup
  [[nodiscard]] Complex lookup(fp r, fp i);

  /// Preserve matrix root components, including nonzero values below tolerance.
  ///
  /// Nonzero special constants keep their existing tolerance priority.
  [[nodiscard]] Complex lookupRoot(const ComplexValue& c) {
    return {
        .r = uniqueTable->lookupRoot(c.r),
        .i = uniqueTable->lookupRoot(c.i),
    };
  }

  /// Turn a root CachedEdge into Edge via lookup.
  ///
  /// Matrix roots preserve range; vector roots retain ordinary lookup.
  ///
  /// @tparam Node The type of the node.
  /// @param ce The cached edge.
  /// @return The edge with looked-up weight. The zero terminal if the new
  /// weight is exactly zero.
  template <class Node>
  [[nodiscard]] Edge<Node> lookup(const CachedEdge<Node>& ce) {
    const auto weight = [&] {
      if constexpr (IsMatrix<Node>) {
        return lookupRoot(ce.w);
      } else {
        return lookup(ce.w);
      }
    }();
    auto e = Edge<Node>{ce.p, weight};
    if (e.w.exactlyZero()) {
      e.p = Node::getTerminal();
    }
    return e;
  }

  /// Check whether a complex number is one of the static ones.
  ///
  /// @param c The complex number.
  /// @return Whether the complex number is one of the static ones.
  [[nodiscard]] static constexpr bool isStaticComplex(const Complex& c) {
    return c.exactlyZero() || c.exactlyOne();
  }

  /// Get the number of stored real numbers.
  ///
  /// @return The number of stored real numbers.
  [[nodiscard]] std::size_t realCount() const noexcept;

private:
  /// A pointer to the unique table to use for calculations
  RealNumberUniqueTable* uniqueTable;
};
} // namespace dd
