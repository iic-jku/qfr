/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir {
class RewriterBase;
}

namespace mlir::qco::decomposition {

/// Tolerance for complex symmetric `M2` diagonalization.
inline constexpr double WEYL_DIAGONALIZATION_TOLERANCE = 1e-13;

/// Tolerance for Weyl round-trip reconstruction and orthogonality after the
/// full decomposition pipeline.
///
/// Looser than @ref MATRIX_TOLERANCE because
/// of accumulated 4x4 multiplications in the Weyl chamber algorithm.
inline constexpr double WEYL_TOLERANCE = 1e-12;

/// Default average-gate fidelity for @ref TwoQubitWeylDecomposition::create.
inline constexpr double WEYL_DEFAULT_FIDELITY = 1.0 - WEYL_TOLERANCE;

/// Maps `|Tr(U^dag V)|` to average gate fidelity for 2-qubit unitaries.
///
/// Horodecki et al., Phys. Rev. A 60, 1888 (1999):
/// `F_avg = (d + |Tr(U^dag V)|^2) / (d(d+1))`.
///
/// @note Adapted from Qiskit's `trace_to_fid`.
[[nodiscard]] inline double traceToFidelity(const Complex& trace) {
  const auto dimension = 4.0;
  return (dimension + std::norm(trace)) / (dimension * (dimension + 1));
}

/// Euclidean remainder mapping `a` into `[0, |b|)` for `b != 0`.
[[nodiscard]] inline double remEuclid(double a, double b) {
  if (b == 0.0) {
    llvm::reportFatalInternalError("remEuclid expects non-zero divisor");
  }
  const auto r = std::fmod(a, b);
  return (r < 0.0) ? r + std::abs(b) : r;
}

/// Weyl decomposition of a 2-qubit unitary.
///
/// A 4x4 unitary is factored as
/// `(K1l ⊗ K1r) * U_canon(a,b,c) * (K2l ⊗ K2r)` up to global phase, where
/// `U_canon(a,b,c) = RXX(-2a) * RYY(-2b) * RZZ(-2c)`.
///
/// @note Adapted from TwoQubitWeylDecomposition in the IBM Qiskit framework.
///       (C) Copyright IBM 2026
///
///       This code is licensed under the Apache License, Version 2.0. You may
///       obtain a copy of this license in the LICENSE.txt file in the root
///       directory of this source tree or at
///       https://www.apache.org/licenses/LICENSE-2.0.
///
///       Any modifications or derivative works of this code must retain this
///       copyright notice, and modified files need to carry a notice
///       indicating that they have been altered from the originals.
class TwoQubitWeylDecomposition {
public:
  /// Decomposes a 2-qubit unitary into Weyl coordinates and single-qubit
  /// factors.
  ///
  /// Returns `std::nullopt` on numerical nonconvergence or a failed numerical
  /// postcondition.
  ///
  /// A matrix accepted by the dense-unitary verifier can still fail
  /// decomposition at the stricter Weyl tolerance.
  ///
  /// When @p fidelity is set, @ref applySpecialization may replace `(a, b, c)`
  /// with specialized coordinates whose average gate fidelity meets the bound.
  /// At unit fidelity, the coordinates must agree within diagonalization
  /// precision. `std::nullopt` skips specialization. Invalid values (non-finite
  /// or outside `[0, 1]`) trigger a fatal error.
  ///
  /// @param unitaryMatrix Input 4x4 unitary (up to global phase).
  /// @param fidelity Optional average gate-fidelity floor in `[0, 1]`.
  /// @param seed Seed for numerical retries after the fixed first attempt.
  [[nodiscard]] static std::optional<TwoQubitWeylDecomposition>
  create(const Matrix4x4& unitaryMatrix, std::optional<double> fidelity,
         uint64_t seed = 2023);

  [[nodiscard]] Matrix4x4 getCanonicalMatrix() const {
    return getCanonicalMatrix(a_, b_, c_);
  }

  [[nodiscard]] double a() const { return a_; }
  [[nodiscard]] double b() const { return b_; }
  [[nodiscard]] double c() const { return c_; }
  [[nodiscard]] std::array<double, 3> coordinates() const {
    return {a_, b_, c_};
  }
  [[nodiscard]] double globalPhase() const { return globalPhase_; }

  /// Single-qubit factor on qubit 0 after the canonical gate.
  [[nodiscard]] const Matrix2x2& k1l() const { return k1l_; }
  /// Single-qubit factor on qubit 0 before the canonical gate.
  [[nodiscard]] const Matrix2x2& k2l() const { return k2l_; }
  /// Single-qubit factor on qubit 1 after the canonical gate.
  [[nodiscard]] const Matrix2x2& k1r() const { return k1r_; }
  /// Single-qubit factor on qubit 1 before the canonical gate.
  [[nodiscard]] const Matrix2x2& k2r() const { return k2r_; }

  [[nodiscard]] static Matrix4x4 getCanonicalMatrix(double a, double b,
                                                    double c);

  /// Reconstructs `U = (K1l ⊗ K1r) · CAN(a,b,c) · (K2l ⊗ K2r) · e^{iφ}`.
  [[nodiscard]] Matrix4x4 unitaryMatrix() const;

private:
  bool applySpecialization(const std::optional<double>& requestedFidelity);

  bool finalizeSpecializationPhase(bool flippedFromOriginal,
                                   double preSpecializationA,
                                   double preSpecializationB,
                                   double preSpecializationC,
                                   const std::optional<double>& fidelity);

  double a_{};
  double b_{};
  double c_{};
  double globalPhase_{};
  Matrix2x2 k1l_;
  Matrix2x2 k2l_;
  Matrix2x2 k1r_;
  Matrix2x2 k2r_;
};

/// Native two-qubit synthesis result.
///
/// Emission order: for each `i`, apply `singleQubitFactors[2*i+1]` on q0 and
/// `singleQubitFactors[2*i]` on q1, then the basis gate (except after the last
/// pair). Factor count is `2 * (numBasisUses + 1)` (at most @ref
/// kMaxSingleQubitBasisFactors).
inline constexpr std::size_t kMaxSingleQubitBasisFactors = 8;

[[nodiscard]] constexpr std::size_t
singleQubitFactorCount(const std::uint8_t numBasisUses) {
  return 2u * (static_cast<std::size_t>(numBasisUses) + 1u);
}

struct TwoQubitNativeDecomposition {
  std::uint8_t numBasisUses = 0;
  SmallVector<Matrix2x2> singleQubitFactors;
  double globalPhase = 0.0;
  /// Per-use rotation angles; empty means the fixed synthesis gate.
  SmallVector<double, 3> entanglerParameters;
};

/// Reconstructs the target unitary from a native basis decomposition.
///
/// Applies `singleQubitFactors` and `numBasisUses` copies of @p basisGate in
/// the emission order documented on @ref TwoQubitNativeDecomposition, then the
/// global phase. For a parameterized decomposition, @p basisGate must be the
/// corresponding Pauli rotation at pi/2; each use takes its stored angle.
[[nodiscard]] Matrix4x4
unitaryMatrix(const TwoQubitNativeDecomposition& decomposition,
              const Matrix4x4& basisGate);

/// Decomposer for a fixed two-qubit basis gate (e.g. CX/CZ).
///
/// @note Adapted from TwoQubitBasisDecomposer in the IBM Qiskit framework.
///       (C) Copyright IBM 2026
///
///       This code is licensed under the Apache License, Version 2.0. You may
///       obtain a copy of this license in the LICENSE.txt file in the root
///       directory of this source tree or at
///       https://www.apache.org/licenses/LICENSE-2.0.
///
///       Any modifications or derivative works of this code must retain this
///       copyright notice, and modified files need to carry a notice
///       indicating that they have been altered from the originals.
class TwoQubitBasisDecomposer {
public:
  /// Precomputes basis-gate data for repeated target decompositions.
  ///
  /// Creation performs a full Weyl decomposition of @p basisMatrix and
  /// precomputes the single-qubit templates used by @ref twoQubitDecompose.
  /// Reuse one instance for many targets that share the same entangler
  /// (e.g. CX) via @ref decomposeTarget.
  [[nodiscard]] static TwoQubitBasisDecomposer
  create(const Matrix4x4& basisMatrix, double basisFidelity);

  /// Decomposes a target Weyl decomposition into single-qubit factors and
  /// basis-gate uses.
  ///
  /// @param targetDecomposition Weyl decomposition of the target unitary.
  /// @param numBasisGateUses Requested number of basis-gate applications in
  /// `{0, 1, 2, 3}`. Pass `std::nullopt` to pick the count that maximizes
  /// the average gate fidelity weighted by `basisFidelity` per use. Counts
  /// `{0, 1, 2, 3}` are supported for a super-controlled basis and `{0, 1}`
  /// otherwise.
  /// @return A native decomposition on success, or `std::nullopt` when the
  /// requested count is unsupported (e.g. more than one basis gate for a
  /// non-super-controlled basis, or a value outside `{0, 1, 2, 3}`).
  [[nodiscard]] std::optional<TwoQubitNativeDecomposition>
  twoQubitDecompose(const TwoQubitWeylDecomposition& targetDecomposition,
                    std::optional<std::uint8_t> numBasisGateUses) const;

  /// Selects the supported count that maximizes fidelity, as in @ref
  /// twoQubitDecompose.
  ///
  /// Coordinates must come from a successful Weyl decomposition.
  [[nodiscard]] uint8_t numBasisGates(std::array<double, 3> coordinates) const;

  /// Decomposes @p targetUnitary using this cached basis decomposer.
  ///
  /// Only the target undergoes Weyl decomposition; basis precomputation from
  /// @ref create is reused. Returns `std::nullopt` if the target's numerical
  /// decomposition fails or the requested basis-gate count is unsupported.
  [[nodiscard]] std::optional<TwoQubitNativeDecomposition>
  decomposeTarget(const Matrix4x4& targetUnitary,
                  std::optional<std::uint8_t> numBasisGateUses = std::nullopt,
                  uint64_t seed = 2023) const;

  /// Emit RXX(x) RYY(y) RZZ(z), conjugated by local Clifford frames, with three
  /// applications of a super-controlled fixed basis gate.
  ///
  /// Pauli rotation bases use their pi/2 interaction.
  [[nodiscard]] SmallVector<Value, 2>
  emitCartan(RewriterBase& rewriter, Location loc, Value qubit0, Value qubit1,
             std::array<Value, 3> angles,
             const std::array<Matrix2x2, 2>& frames,
             const CompilerTarget::SynthesisBasis& basis) const;

private:
  /// Precomputed single-qubit templates for super-controlled basis
  /// synthesis.
  ///
  /// Populated once in @ref create from the Weyl decomposition of the basis
  /// gate. Members are combined with target Weyl factors (`K1l`, `K1r`, `K2l`,
  /// `K2r`) and parameterized `RZ` rotations in @ref decomp2Supercontrolled and
  /// @ref decomp3Supercontrolled.
  ///
  /// Naming: suffix `l` / `r` is the q0 / q1 factor in `kron(q0_factor,
  /// q1_factor)`. Pairs `*la` / `*ra` and `*lb` / `*rb` sandwich an `RZ` on
  /// that wire
  /// (`u1ra*RZ(-2c)*u1rb`, `u2la*RZ(-2a)*u2lb`, `u2ra*RZ(2b)*u2rb`, etc.).
  /// `u3*` / `u2*` / `u1*` / `u0*` index layers from outside (post-`K2`) to
  /// inside (pre-`K1`) in the three-basis layout; `q*` members are the
  /// two-basis-only substitutes for the inner `u0*` and the `u2*a` halves of
  /// layer 1. `u3*`, `u2l*b`, and `u2r*b` are reused in both decomp paths.
  ///
  /// Emission order matches @ref TwoQubitNativeDecomposition: layer `i` applies
  /// `kron(factors[2*i+1], factors[2*i])`, then the basis gate `E` (except
  /// after the last layer). `E` is the fixed basis entangler (e.g. CX).
  ///
  // clang-format off
  /// @verbatim
  /// Two basis gates (numBasisUses = 2); left = outer, right = inner:
  ///
  ///          +---------+         +-------------------+         +---------+
  ///     q_0: | u3l.K2l |----+----| q1la.RZ(-2a).u2lb |----+----| K1l.q0l |
  ///          +---------+    |    +-------------------+    |    +---------+
  ///                         E                             E
  ///          +---------+    |    +-------------------+    |    +---------+
  ///     q_1: | u3r.K2r |----+----| q1ra.RZ(2b).u2rb  |----+----| K1r.q0r |
  ///          +---------+         +-------------------+         +---------+
  ///
  /// Three basis gates (numBasisUses = 3):
  ///
  ///          +---------+         +-------------------+         +-------------------+         +---------+
  ///     q_0: | u3l.K2l |----+----| u2la.RZ(-2a).u2lb |----+----|        u1l        |----+----| K1l.u0l |
  ///          +---------+    |    +-------------------+    |    +-------------------+    |    +---------+
  ///                         E                             E                             E
  ///          +---------+    |    +-------------------+    |    +-------------------+    |    +---------+
  ///     q_1: | u3r.K2r |----+----| u2ra.RZ(2b).u2rb  |----+----| u1ra.RZ(-2c).u1rb |----+----| K1r.u0r |
  ///          +---------+         +-------------------+         +-------------------+         +---------+
  /// @endverbatim
  // clang-format on
  struct SmbPrecomputed {
    Matrix2x2 u0l;  ///< Inner q0 template (3-basis); combined with `K1l`.
    Matrix2x2 u0r;  ///< Inner q1 template (3-basis); combined with `K1r`.
    Matrix2x2 u1l;  ///< Middle-layer q0 factor (3-basis only).
    Matrix2x2 u1ra; ///< q1 factor before `RZ(-2c)` (3-basis middle layer).
    Matrix2x2 u1rb; ///< q1 factor after `RZ(-2c)` (3-basis middle layer).
    Matrix2x2 u2la; ///< q0 factor before `RZ(-2a)`.
    Matrix2x2 u2lb; ///< q0 factor after `RZ(-2a)`; shared with 2-basis path.
    Matrix2x2 u2ra; ///< q1 factor before `RZ(2b)` (3-basis only).
    Matrix2x2 u2rb; ///< q1 factor after `RZ(2b)`; shared with 2-basis path.
    Matrix2x2 u3l;  ///< Outermost q0 template; combined with `K2l`; shared with
                    ///< 2-basis path.
    Matrix2x2 u3r;  ///< Outermost q1 template; combined with `K2r`; shared with
                    ///< 2-basis path.
    Matrix2x2 q0l;  ///< Inner q0 template (2-basis); combined with `K1l`.
    Matrix2x2 q0r;  ///< Inner q1 template (2-basis); combined with `K1r`.
    Matrix2x2 q1la; ///< q0 factor before `RZ(-2a)` (2-basis layer 1).
    Matrix2x2 q1ra; ///< q1 factor before `RZ(2b)` (2-basis layer 1).
  };

  static void decomp0(SmallVectorImpl<Matrix2x2>& out,
                      const TwoQubitWeylDecomposition& target);
  void decomp1(SmallVectorImpl<Matrix2x2>& out,
               const TwoQubitWeylDecomposition& target) const;
  void decomp2Supercontrolled(SmallVectorImpl<Matrix2x2>& out,
                              const TwoQubitWeylDecomposition& target) const;
  void decomp3Supercontrolled(SmallVectorImpl<Matrix2x2>& out,
                              const TwoQubitWeylDecomposition& target) const;

  TwoQubitBasisDecomposer() = default;

  double basisFidelity{};
  TwoQubitWeylDecomposition basisWeyl;
  bool isSuperControlled{};
  SmbPrecomputed smb{};
};

/// Cached templates for a native fixed gate or a Pauli rotation at pi/2.
[[nodiscard]] const TwoQubitBasisDecomposer&
cachedNativeBasisDecomposer(CompilerTarget::GateKind entangler);

/// Decomposes a target two-qubit unitary using the given basis gate.
///
/// Builds a fresh basis decomposer per call. For a fixed basis gate decomposed
/// many times, prefer caching `TwoQubitBasisDecomposer::create(basisMatrix,
/// basisFidelity)` and calling `TwoQubitBasisDecomposer::decomposeTarget` for
/// each target.
[[nodiscard]] std::optional<TwoQubitNativeDecomposition>
decomposeTwoQubitWithBasis(
    const Matrix4x4& target, const Matrix4x4& basisMatrix,
    double basisFidelity = 1.0,
    std::optional<std::uint8_t> numBasisUses = std::nullopt);

/// Result of two-qubit synthesis, including its accumulated phase.
struct SynthesizedUnitary2Q {
  Value qubit0;
  Value qubit1;
  double globalPhase = 0.0;
};

/// Decomposes a two-qubit unitary using @p entangler, returning `std::nullopt`
/// if the numerical decomposition fails.
///
/// Requires a supported entangler: fixed CX, CZ, ECR, ISWAP, or SQRTISWAP;
/// or RXX, RYY, RZX, or RZZ with any declared angle support.
/// All entanglers use @ref WEYL_DEFAULT_FIDELITY for the target's Weyl
/// specialization.
///
/// SQRTISWAP uses the minimum number of square-root iSWAP gates (0--3), up to
/// WEYL_TOLERANCE in the interaction coefficients. Unrestricted RXX/RYY/RZX/RZZ
/// use one rotation per nonzero Cartan coordinate.
[[nodiscard]] std::optional<TwoQubitNativeDecomposition>
decomposeUnitary2QWeyl(const Matrix4x4& target,
                       CompilerTarget::Entangler entangler,
                       uint64_t seed = 2023);

/// Constructs native factors from a validated Weyl decomposition.
///
/// Requires a result of @ref TwoQubitWeylDecomposition::create with
/// @ref WEYL_DEFAULT_FIDELITY and a supported native entangler. The seed
/// applies to numerical subproblems in native factor construction.
[[nodiscard]] std::optional<TwoQubitNativeDecomposition>
decomposeUnitary2QWeyl(const TwoQubitWeylDecomposition& target,
                       CompilerTarget::Entangler entangler,
                       uint64_t seed = 2023);

/// Counts entanglers from validated, specialized Weyl coordinates.
///
/// Requires coordinates from @ref TwoQubitWeylDecomposition::create with
/// @ref WEYL_DEFAULT_FIDELITY and a supported native entangler.
[[nodiscard]] uint8_t countUnitary2QWeyl(std::array<double, 3> coordinates,
                                         CompilerTarget::Entangler entangler);

/// Emits a prepared two-qubit decomposition in the selected target basis.
///
/// The basis must contain an entangler.
[[nodiscard]] SynthesizedUnitary2Q
emitUnitary2QWeyl(OpBuilder& builder, Location loc, Value qubit0, Value qubit1,
                  const TwoQubitNativeDecomposition& decomposition,
                  const CompilerTarget::SynthesisBasis& basis);

} // namespace mlir::qco::decomposition
