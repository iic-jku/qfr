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

#include "mqt/Compiler/NativeGates.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir {

class MLIRContext;
class Operation;

/// Immutable description of the operations and topology available to
/// compilation.
///
/// This is a snapshot of target properties, not a live device connection.
///
/// Gate-set targets have no device sites or placement constraints.
/// Hardware sites retain their target-defined nonnegative i64
/// identifiers. Routing algorithms use dense zero-based vertices in site order.
/// Connectivity is either all-to-all or explicitly enumerated. Native-operation
/// support is either unrestricted or explicitly enumerated.
///
/// Compiler targets have shared immutable storage, making copies cheap while
/// preserving validated topology and capability caches.
class CompilerTarget {
public:
  using SiteId = int64_t;
  using Coupling = std::pair<SiteId, SiteId>;

  /// Topology patterns grouped by type, independent of native gate support.
  class TopologyPatterns {
  public:
    enum class Type : uint8_t {
      FourCycle,
      QubitPair,
      Star,
      Chain4,
      Chain6,
      SixCycle,
      EightCycle,
      Grid2x3,
      Grid2x4,
      TwelveCycle,
    };

    /// Packed rows of dense compiler vertices, without per-occurrence
    /// allocation.
    class Group {
    public:
      using Edge = std::pair<size_t, size_t>;

      /// Return the topology pattern type shared by all occurrences in this
      /// group.
      [[nodiscard]] Type type() const noexcept;
      /// Return the number of vertices per occurrence (four for a four-cycle).
      [[nodiscard]] size_t arity() const noexcept;
      /// Return undirected template edges, each listed once in local indices.
      [[nodiscard]] llvm::ArrayRef<Edge> edges() const noexcept;
      /// Return template neighbours of a local vertex; vertex < arity().
      [[nodiscard]] llvm::ArrayRef<size_t> neighbours(size_t vertex) const;
      /// Return the number of stored occurrences, not the number of vertices.
      [[nodiscard]] size_t size() const noexcept;
      /// Return the dense vertex indices of occurrence index; index < size().
      [[nodiscard]] llvm::ArrayRef<size_t> operator[](size_t index) const;

    private:
      friend class CompilerTarget;
      Group(Type type, size_t arity, llvm::ArrayRef<Edge> edges);
      Type type_;
      llvm::ArrayRef<Edge> edges_;
      // Templates have at most twelve vertices, each with at most three
      // neighbours.
      llvm::SmallVector<llvm::SmallVector<size_t, 3>, 4> neighbours_;
      llvm::SmallVector<size_t, 0> vertices_;
    };

    /// Oriented tuples and column/site postings for equality joins.
    ///
    /// Rows include every template automorphism in deterministic order.
    class Index {
    public:
      [[nodiscard]] size_t arity() const noexcept;
      [[nodiscard]] size_t size() const noexcept;
      [[nodiscard]] llvm::ArrayRef<size_t> operator[](size_t row) const;
      [[nodiscard]] llvm::ArrayRef<size_t> candidates(size_t column,
                                                      size_t vertex) const;

    private:
      friend class CompilerTarget;
      Index(const Group& group, size_t numSites);
      size_t arity_;
      size_t numSites_;
      llvm::SmallVector<size_t, 0> tuples_;
      llvm::SmallVector<size_t, 0> offsets_;
      llvm::SmallVector<size_t, 0> rows_;
    };
  };

  /// Target connectivity.
  class Connectivity {
  public:
    enum class Kind : uint8_t { AllToAll, Explicit };

    /// Create unrestricted all-to-all connectivity.
    [[nodiscard]] static Connectivity allToAll();

    /// Create explicitly enumerated connectivity.
    [[nodiscard]] static Connectivity
    fromCouplings(llvm::ArrayRef<Coupling> couplings);

    /// Return the connectivity kind.
    [[nodiscard]] Kind kind() const noexcept;

    /// Return explicitly enumerated couplings, if any.
    [[nodiscard]] llvm::ArrayRef<Coupling> couplings() const noexcept;

  private:
    friend class CompilerTarget;

    Connectivity(Kind kind, llvm::ArrayRef<Coupling> couplings);

    Kind kind_;
    llvm::SmallVector<Coupling> couplings_;
  };

  /// Unit shared by all raw timing metadata on a target.
  ///
  /// A raw duration denotes `value * scaleFactor()` units.
  class DurationUnit {
  public:
    /// Create a validated duration unit.
    [[nodiscard]] static llvm::Expected<DurationUnit>
    create(std::string unit, double scaleFactor);

    /// Return the target's duration unit.
    [[nodiscard]] llvm::StringRef unit() const noexcept;

    /// Return the length of one device tick in seconds for physical time units.
    [[nodiscard]] std::optional<double> seconds() const noexcept;

    /// Return the positive finite multiplier for raw timing values.
    [[nodiscard]] double scaleFactor() const noexcept;

  private:
    DurationUnit(std::string unit, double scaleFactor);

    std::string unit_;
    double scaleFactor_;
  };

  /// A hardware site and its optional target metadata.
  class Site {
  public:
    /// Create validated hardware-site metadata.
    [[nodiscard]] static llvm::Expected<Site>
    create(SiteId id, std::optional<std::string> name = std::nullopt,
           std::optional<uint64_t> t1 = std::nullopt,
           std::optional<uint64_t> t2 = std::nullopt);

    /// Return the target-defined nonnegative site identifier.
    [[nodiscard]] SiteId id() const noexcept;

    /// Return the reported site name, if available.
    [[nodiscard]] std::optional<llvm::StringRef> name() const noexcept;

    /// Return the raw T1 coherence time, if available.
    [[nodiscard]] std::optional<uint64_t> t1() const noexcept;

    /// Return the raw T2 coherence time, if available.
    [[nodiscard]] std::optional<uint64_t> t2() const noexcept;

    /// Return whether the site reports a T1 or T2 coherence time.
    [[nodiscard]] bool hasCoherenceTimes() const noexcept { return t1_ || t2_; }

  private:
    Site(SiteId id, std::optional<std::string> name, std::optional<uint64_t> t1,
         std::optional<uint64_t> t2);

    SiteId id_;
    std::optional<std::string> name_;
    std::optional<uint64_t> t1_;
    std::optional<uint64_t> t2_;
  };

  /// One supported ordered placement and its optional calibration data.
  class SiteTuple {
  public:
    /// Create a validated site tuple with optional calibration overrides.
    [[nodiscard]] static llvm::Expected<SiteTuple>
    create(llvm::ArrayRef<SiteId> sites,
           std::optional<uint64_t> duration = std::nullopt,
           std::optional<double> fidelity = std::nullopt);

    /// Return the ordered target site identifiers.
    [[nodiscard]] llvm::ArrayRef<SiteId> sites() const noexcept;

    /// Return the raw duration override; nullopt uses the operation default.
    [[nodiscard]] std::optional<uint64_t> duration() const noexcept;

    /// Return the fidelity override; nullopt uses the operation default.
    [[nodiscard]] std::optional<double> fidelity() const noexcept;

  private:
    SiteTuple(llvm::ArrayRef<SiteId> sites, std::optional<uint64_t> duration,
              std::optional<double> fidelity);

    llvm::SmallVector<SiteId, 2> sites_;
    std::optional<uint64_t> duration_;
    std::optional<double> fidelity_;
  };

  /// An operation capability described by a target.
  ///
  /// The reported name is retained verbatim while @ref canonicalName identifies
  /// its compiler operation. By default it is derived from the reported name;
  /// an explicit override describes named instances such as rx_90. Operations
  /// with no site tuples accept any valid placement. A two-site placement must
  /// be a coupling. A nonempty list restricts operand order and placement.
  /// Missing tuple calibration values inherit the operation defaults.
  class OperationCapability {
  public:
    using ParameterBounds = std::pair<double, double>;
    /// The accepted number of qubits for an operation capability.
    class Arity {
    public:
      enum class Kind : uint8_t { Fixed, Variadic };

      /// Create an exact operation arity.
      [[nodiscard]] static Arity fixed(size_t value) noexcept;

      /// Create an operation arity with the given inclusive minimum.
      ///
      /// Capability construction requires a positive minimum.
      [[nodiscard]] static Arity variadic(size_t minimum) noexcept;

      /// Return the arity kind.
      [[nodiscard]] Kind kind() const noexcept;

      /// Return the exact arity or inclusive variadic minimum.
      [[nodiscard]] size_t value() const noexcept;

      /// Return whether this arity accepts a concrete operation width.
      [[nodiscard]] bool accepts(size_t width) const noexcept;

      friend bool operator==(const Arity&, const Arity&) = default;

    private:
      Arity(Kind kind, size_t value) noexcept;

      Kind kind_;
      size_t value_;
    };

    /// Create a validated operation capability.
    [[nodiscard]] static llvm::Expected<OperationCapability>
    create(std::string name, size_t arity, size_t numParameters,
           std::vector<SiteTuple> siteTuples = {},
           std::optional<uint64_t> duration = std::nullopt,
           std::optional<double> fidelity = std::nullopt,
           std::vector<std::optional<double>> fixedParameters = {},
           std::optional<std::string> canonicalName = std::nullopt,
           std::vector<std::optional<ParameterBounds>> parameterBounds = {});

    /// Create a validated operation capability.
    [[nodiscard]] static llvm::Expected<OperationCapability>
    create(std::string name, Arity arity, size_t numParameters,
           std::vector<SiteTuple> siteTuples = {},
           std::optional<uint64_t> duration = std::nullopt,
           std::optional<double> fidelity = std::nullopt,
           std::vector<std::optional<double>> fixedParameters = {},
           std::optional<std::string> canonicalName = std::nullopt,
           std::vector<std::optional<ParameterBounds>> parameterBounds = {});

    /// Return the exact reported operation name.
    [[nodiscard]] llvm::StringRef name() const noexcept;

    /// Return the compiler operation name, independently of its reported name.
    [[nodiscard]] llvm::StringRef canonicalName() const noexcept;

    /// Return the native alias that the reported name spells, if any.
    ///
    /// Emitters pass only the alias's open parameters to such an operation.
    [[nodiscard]] std::optional<NativeGateAlias> nativeAlias() const;

    /// Return the accepted operation arity.
    [[nodiscard]] Arity arity() const noexcept;

    /// Return the number of real-valued operation parameters.
    [[nodiscard]] size_t numParameters() const noexcept;

    /// Fixed parameter values; nullopt accepts any value.
    ///
    /// Empty is unrestricted. Nonempty lists contain numParameters() entries.
    /// Constants match with absolute tolerance 1e-15, without reducing angles
    /// modulo a period.
    [[nodiscard]] llvm::ArrayRef<std::optional<double>>
    fixedParameters() const noexcept;

    /// Inclusive parameter intervals; empty entries impose no bound.
    ///
    /// Unknown values do not satisfy a bounded or fixed parameter constraint.
    [[nodiscard]] llvm::ArrayRef<std::optional<ParameterBounds>>
    parameterBounds() const noexcept;

    /// Check one concrete or unknown parameter against both constraints.
    [[nodiscard]] bool acceptsParameter(size_t index,
                                        std::optional<double> value) const;

    /// Return all supported ordered placements, or empty for general support.
    [[nodiscard]] llvm::ArrayRef<SiteTuple> siteTuples() const noexcept;

    /// Return the raw default operation duration, if available.
    [[nodiscard]] std::optional<uint64_t> duration() const noexcept;

    /// Return the default operation fidelity, if available.
    [[nodiscard]] std::optional<double> fidelity() const noexcept;

  private:
    OperationCapability(
        std::string name, std::string canonicalName, Arity arity,
        size_t numParameters, std::vector<SiteTuple> siteTuples,
        std::optional<uint64_t> duration, std::optional<double> fidelity,
        std::vector<std::optional<double>> fixedParameters,
        std::vector<std::optional<ParameterBounds>> parameterBounds);

    std::string name_;
    std::string canonicalName_;
    Arity arity_;
    size_t numParameters_;
    std::vector<std::optional<double>> fixedParameters_;
    std::vector<std::optional<ParameterBounds>> parameterBounds_;
    std::vector<SiteTuple> siteTuples_;
    std::optional<uint64_t> duration_;
    std::optional<double> fidelity_;
  };

  /// Native-operation support. Each canonical operation with the same arity,
  /// parameter count, and fixed parameter values has one native spelling
  /// across all sites and parameter bounds.
  class NativeOperations {
  public:
    enum class Kind : uint8_t { Unrestricted, Explicit };

    /// Create unrestricted native-operation support.
    [[nodiscard]] static NativeOperations unrestricted();

    /// Create explicitly enumerated native-operation support.
    [[nodiscard]] static NativeOperations
    fromOperations(llvm::ArrayRef<OperationCapability> operations);

    /// Return the native-operation support kind.
    [[nodiscard]] Kind kind() const noexcept;

    /// Return explicitly enumerated operations, if any.
    [[nodiscard]] llvm::ArrayRef<OperationCapability>
    operations() const noexcept;

  private:
    friend class CompilerTarget;

    NativeOperations(Kind kind, llvm::ArrayRef<OperationCapability> operations);

    Kind kind_;
    llvm::SmallVector<OperationCapability> operations_;
  };

  /// Recognized native gate capability independent of synthesis code.
  enum class GateKind : uint8_t {
    U,
    X,
    SX,
    RZ,
    RX,
    RY,
    R,
    RXX,
    RYY,
    RZX,
    RZZ,
    ISWAP,
    CZ,
    CX,
    ECR,
    SQRTISWAP,
  };

  /// Recognized globally usable single-qubit synthesis basis.
  enum class SingleQubitBasis : uint8_t {
    U,    ///< `U(θ, φ, λ)`.
    ZSXX, ///< RZ and fixed quarter turns, with optional half turns.
    R,    ///< At most two equatorial rotations `R(θ, φ)`.
    XZX,  ///< `RX(φ) * RZ(θ) * RX(λ)`.
    XYX,  ///< `RX(φ) * RY(θ) * RX(λ)`.
    ZYZ,  ///< `RZ(φ) * RY(θ) * RZ(λ)`.
    ZXZ,  ///< `RZ(φ) * RX(θ) * RZ(λ)`.
    GPI,  ///< R(π, φ) and R(π/2, φ) with unrestricted φ; GPi export corrects
          ///< phase.
  };

  /// Native RX, RY, or R(theta, 0) quarter turns for the ZSXX Euler recipe.
  struct QuarterTurnGates {
    GateKind gate = GateKind::RX;
    double quarterTurnAngle;
    std::optional<double> halfTurnAngle;

    friend bool operator==(const QuarterTurnGates&,
                           const QuarterTurnGates&) = default;
  };

  /// Synthesis domains for a native entangler's rotation parameter.
  enum class AngleSupport : uint8_t { Fixed, Unrestricted, ZeroToHalfPi };

  /// A native entangler and its supported synthesis domain.
  struct Entangler {
    GateKind gate;
    AngleSupport angles = AngleSupport::Fixed;

    [[nodiscard]] bool parameterized() const noexcept {
      return angles != AngleSupport::Fixed;
    }

    friend bool operator==(const Entangler&, const Entangler&) = default;
  };

  /// One single-qubit basis and optional entangler usable across the target.
  struct SynthesisBasis {
    SingleQubitBasis singleQubit;
    std::optional<Entangler> entangler;
    std::optional<QuarterTurnGates> quarterTurnGates;
    /// Whether the Euler recipe can emit a half turn in one native gate.
    bool hasHalfTurn = true;
    /// Emit Z rotations as phase gates with their compensating global phase.
    bool phaseRotation = false;

    friend bool operator==(const SynthesisBasis&,
                           const SynthesisBasis&) = default;
  };

  /// Create a gate-set target without device sites or placement constraints.
  [[nodiscard]] static llvm::Expected<CompilerTarget>
  forGateSet(NativeOperations nativeOperations);

  /// Whether this target constrains placement on device sites.
  [[nodiscard]] bool hasDeviceConstraints() const noexcept;

  /// Create an unnamed target with dense site IDs `0..numSites-1`.
  [[nodiscard]] static llvm::Expected<CompilerTarget>
  create(size_t numSites, Connectivity connectivity,
         NativeOperations nativeOperations,
         std::optional<DurationUnit> durationUnit = std::nullopt);

  /// Create a named target with dense site IDs `0..numSites-1`.
  [[nodiscard]] static llvm::Expected<CompilerTarget>
  create(std::string name, size_t numSites, Connectivity connectivity,
         NativeOperations nativeOperations,
         std::optional<DurationUnit> durationUnit = std::nullopt);

  /// Create an unnamed target from detailed sites.
  [[nodiscard]] static llvm::Expected<CompilerTarget>
  create(std::vector<Site> sites, Connectivity connectivity,
         NativeOperations nativeOperations,
         std::optional<DurationUnit> durationUnit = std::nullopt);

  /// Create a named target from detailed sites.
  [[nodiscard]] static llvm::Expected<CompilerTarget>
  create(std::string name, std::vector<Site> sites, Connectivity connectivity,
         NativeOperations nativeOperations,
         std::optional<DurationUnit> durationUnit = std::nullopt);

  /// Reconstruct a validated compiler target from its MLIR attribute.
  [[nodiscard]] static llvm::Expected<CompilerTarget>
  create(mqt::CompilationTargetAttr attribute);

  /// Copying shares immutable storage; rvalues copy and keep the source valid.
  CompilerTarget(const CompilerTarget&) noexcept = default;
  CompilerTarget& operator=(const CompilerTarget&) noexcept = default;
  ~CompilerTarget() = default;

  /// Return the target name, if provided.
  [[nodiscard]] std::optional<llvm::StringRef> name() const noexcept;

  /// Return the unit shared by all raw timing metadata, if provided.
  [[nodiscard]] const std::optional<DurationUnit>&
  durationUnit() const noexcept;

  /// Return the number of compiler vertices and hardware sites.
  [[nodiscard]] size_t numSites() const noexcept;

  /// Return the largest physical site ID, or nullopt for a gate-set target.
  [[nodiscard]] std::optional<SiteId> maxSiteId() const noexcept;

  /// Return detailed sites in dense compiler-vertex order.
  [[nodiscard]] llvm::ArrayRef<Site> sites() const noexcept;

  /// Return sites supporting a single-qubit gate.
  ///
  /// If the target supports measurement, require readout on these sites too.
  [[nodiscard]] std::vector<SiteId> placeableSites() const;

  /// Return the placeable sites if placement does not admit every site.
  [[nodiscard]] std::optional<llvm::SmallVector<SiteId>>
  placeableSiteSubset() const;

  /// Return candidate sites that support a complete single-qubit basis.
  [[nodiscard]] std::vector<SiteId>
  singleQubitSynthesisSites(llvm::ArrayRef<SiteId> candidates) const;

  /// Return target site identifiers in dense compiler-vertex order.
  [[nodiscard]] llvm::ArrayRef<SiteId> siteIds() const noexcept;

  /// Return the dense compiler vertex for a target site identifier.
  [[nodiscard]] std::optional<size_t> vertexForSite(SiteId site) const noexcept;

  /// Return the target site identifier for a valid dense compiler vertex.
  [[nodiscard]] SiteId siteForVertex(size_t vertex) const;

  /// Return the connectivity kind.
  [[nodiscard]] Connectivity::Kind connectivityKind() const noexcept;

  /// Return sorted canonical undirected couplings in target site IDs.
  [[nodiscard]] llvm::ArrayRef<Coupling> couplings() const noexcept;

  /// Return four-cycle, qubit-pair, and star groups in that order.
  ///
  /// Occurrence order is deterministic. Pairs store each edge once, smaller
  /// vertex first. Each four-cycle starts at its smallest vertex and its second
  /// vertex is smaller than its last. Chords are allowed; distinct cycles on
  /// the same four vertices remain distinct. Stars store their center followed
  /// by three sorted neighbors; edges between those neighbors are allowed. No
  /// architecture classification is performed.
  ///
  /// All-to-all connectivity returns nullopt, representing topology patterns
  /// implicitly. Explicit topologies retain a group for each selected type,
  /// even if empty. They enumerate lazily, with storage proportional to the
  /// number of occurrences. The thread-safe cache is shared by copies; the
  /// returned view stays valid while any copy of this target lives.
  [[nodiscard]] std::optional<llvm::ArrayRef<TopologyPatterns::Group>>
  topologyPatterns() const;

  /// Return one complete topology-pattern group, prepared lazily by type.
  ///
  /// In addition to topologyPatterns(), this supports four- and six-vertex
  /// chains, six-, eight-, and twelve-vertex cycles, and full 2×3 and 2×4
  /// grids. Chains and cycles use consecutive template vertices; grids use
  /// row-major vertices. Extra target edges are allowed. Occurrences are unique
  /// up to template automorphisms and use deterministic order, without assuming
  /// hardware coordinates.
  ///
  /// Each additional type stops preparation after 2,000,000 candidate probes
  /// or 65,536 occurrences. Exceeding either limit discards the entire group;
  /// nullptr means unavailable, never a complete empty group. Callers can use
  /// smaller patterns instead. All-to-all connectivity also returns nullptr.
  /// Existing types retain their uncapped topologyPatterns() behavior. Cache
  /// ownership and view lifetime are the same as for topologyPatterns().
  [[nodiscard]] const TopologyPatterns::Group*
  topologyPattern(TopologyPatterns::Type type) const;

  /// Return a lazily cached oriented index for a complete pattern group.
  ///
  /// Returns nullptr when topologyPattern(type) is unavailable. Immutable
  /// indexes are initialized thread-safely and shared by target copies. Views
  /// live as long as any target copy. Storage grows with sites, oriented
  /// occurrences and their postings, including the uncapped pair, star, and
  /// four-cycle groups. Only requested types allocate an index.
  [[nodiscard]] const TopologyPatterns::Index*
  topologyPatternIndex(TopologyPatterns::Type type) const;

  /// Return whether two valid dense compiler vertices are adjacent.
  [[nodiscard]] bool areAdjacent(size_t source, size_t target) const;

  /// Return the cached minimum number of couplings between valid dense
  /// vertices.
  ///
  /// Explicit topologies cache breadth-first searches because every coupling
  /// has unit cost.
  [[nodiscard]] size_t distanceBetween(size_t source, size_t target) const;

  /// Return the shared immutable row-major distance matrix for explicit
  /// targets.
  ///
  /// Dense-vertex entry source * numSites() + target holds their shortest-path
  /// distance; use vertexForSite() to convert site IDs.
  /// All-to-all targets return an empty view without allocating a matrix.
  /// The view remains valid while this target or a copy of it exists.
  [[nodiscard]] llvm::ArrayRef<size_t> distanceMatrix() const;

  /// Return a shortest path of dense vertices, including both endpoints.
  ///
  /// Uses the distance cache shared by target copies. Among equally short
  /// paths, choose the smallest next vertex at each step. Equal endpoints
  /// return a one-vertex path. Both endpoints must be valid dense vertices; use
  /// siteForVertex() to convert path entries to target site IDs.
  [[nodiscard]] llvm::SmallVector<size_t>
  shortestPathBetween(size_t source, size_t target) const;

  /// Invoke @p callback for every neighbour of a valid dense vertex.
  void forEachNeighbour(size_t vertex,
                        llvm::function_ref<void(size_t)> callback) const;

  /// Return the maximum degree of the target's routing topology.
  [[nodiscard]] size_t maxDegree() const noexcept;

  /// Return the native-operation support kind.
  [[nodiscard]] NativeOperations::Kind nativeOperationsKind() const noexcept;

  /// Return operation capabilities in reported order.
  [[nodiscard]] llvm::ArrayRef<OperationCapability> operations() const noexcept;

  /// Return whether an operation supports unrestricted parameter values.
  [[nodiscard]] bool
  supportsOperation(llvm::StringRef name, size_t arity,
                    std::optional<size_t> numParameters = std::nullopt) const;

  /// Return whether an operation supports unrestricted values on ordered sites.
  [[nodiscard]] bool supportsOperation(llvm::StringRef name, size_t arity,
                                       std::optional<size_t> numParameters,
                                       llvm::ArrayRef<SiteId> sites) const;

  /// Check parameter values, optionally on ordered sites.
  ///
  /// Unknown values require unrestricted support.
  [[nodiscard]] bool
  supportsOperation(llvm::StringRef name, size_t arity,
                    std::optional<size_t> numParameters,
                    std::optional<llvm::ArrayRef<SiteId>> sites,
                    llvm::ArrayRef<std::optional<double>> parameters) const;

  /// Native capability and the control packing required by its calling form.
  struct OperationMatch {
    const OperationCapability* capability = nullptr;
    bool genericControls = false;
  };

  /// Select a capability for a compiler operation and its operands.
  ///
  /// Prefer named controlled operations, then variadic base operations.
  /// Reported names with the same compiler name and signature, such as `cp` and
  /// `cu1`, are aliases; the first reported one that supports the sites is
  /// selected. Unknown sites require support at every legal ordered placement.
  /// The capability is null for unsupported operations and unrestricted
  /// native-operation sets.
  [[nodiscard]] OperationMatch
  findOperation(llvm::StringRef name, size_t arity,
                llvm::ArrayRef<std::optional<double>> parameters,
                std::optional<llvm::ArrayRef<SiteId>> sites,
                size_t numControls = 0,
                llvm::function_ref<bool(const OperationCapability&)> filter =
                    nullptr) const;

  /// Resolve parameter values on demand when a capability constrains them.
  [[nodiscard]] OperationMatch
  findOperation(llvm::StringRef name, size_t arity, size_t numParameters,
                llvm::function_ref<std::optional<double>(size_t)> parameterAt,
                std::optional<llvm::ArrayRef<SiteId>> sites, size_t numControls,
                llvm::function_ref<bool(const OperationCapability&)> filter =
                    nullptr) const;

  /// Resolve a receiver-defined call by its exact reported name when present.
  /// A recognized native alias takes the parameters left open by its
  /// definition. Other spellings use compiler operation matching.
  [[nodiscard]] const OperationCapability*
  findNativeCall(llvm::StringRef name, size_t arity,
                 llvm::ArrayRef<std::optional<double>> parameters,
                 std::optional<llvm::ArrayRef<SiteId>> sites,
                 llvm::function_ref<bool(const OperationCapability&)> filter =
                     nullptr) const;

  /// Return whether a QCO operation is supported without knowing its sites.
  [[nodiscard]] bool supports(::mlir::Operation* operation) const;

  /// Return whether a QCO operation is supported on ordered target sites.
  [[nodiscard]] bool supports(::mlir::Operation* operation,
                              llvm::ArrayRef<SiteId> sites) const;

  /// Return whether a recognized gate is supported by the target.
  ///
  /// Pauli rotations query the fixed synthesis primitive at angle pi/2.
  /// Square-root iSWAP also accepts XXPlusYY(-pi/2, 0).
  [[nodiscard]] bool supports(GateKind gate) const;

  /// Return whether a recognized gate is supported on ordered target sites.
  [[nodiscard]] bool supports(GateKind gate,
                              llvm::ArrayRef<SiteId> sites) const;

  /// Check the entangler's synthesis domain without knowing its sites.
  [[nodiscard]] bool supports(Entangler entangler) const;

  /// Check the entangler's synthesis domain on ordered sites.
  [[nodiscard]] bool supports(Entangler entangler,
                              llvm::ArrayRef<SiteId> sites) const;

  /// Return the recognized gates supported by the target.
  [[nodiscard]] llvm::ArrayRef<GateKind> supportedGates() const noexcept;

  /// Return a globally usable single-qubit basis with an optional entangler.
  ///
  /// The cached basis remains valid while this target or a copy exists.
  [[nodiscard]] const std::optional<SynthesisBasis>&
  synthesisBasis() const noexcept;

  /// Return whether native operations or a synthesis basis cover unknown sites.
  [[nodiscard]] bool supportsIndexedSynthesis() const noexcept;

  /// Return globally usable entanglers in deterministic preference order.
  ///
  /// Each gate appears once, with its widest supported synthesis domain.
  /// The first entry is the default entangler in synthesisBasis(). The list is
  /// empty if no single-qubit synthesis basis is usable across the target.
  [[nodiscard]] llvm::ArrayRef<Entangler> synthesisEntanglers() const noexcept;

  /// Materialize the source target facts as a typed MLIR attribute.
  [[nodiscard]] mqt::CompilationTargetAttr
  materialize(MLIRContext& context) const;

  /// Return whether both handles share one immutable snapshot.
  ///
  /// Copies share their snapshot. Separately built targets never do, even if
  /// their facts are equal.
  [[nodiscard]] bool
  sharesSnapshot(const CompilerTarget& other) const noexcept {
    return storage_ == other.storage_;
  }

private:
  struct Storage;

  explicit CompilerTarget(std::shared_ptr<const Storage> storage);

  [[nodiscard]] static llvm::Expected<CompilerTarget>
  createImpl(std::optional<std::string> name, std::vector<Site> sites,
             Connectivity connectivity, NativeOperations nativeOperations,
             std::optional<DurationUnit> durationUnit,
             bool deviceConstraints = true);

  [[nodiscard]] bool
  supportsImpl(::mlir::Operation* operation,
               std::optional<llvm::ArrayRef<SiteId>> sites) const;

  std::shared_ptr<const Storage> storage_;
};

} // namespace mlir
