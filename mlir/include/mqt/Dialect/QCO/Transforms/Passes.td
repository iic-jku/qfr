// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QCO_TRANSFORMS_PASSES_TD
#define MLIR_DIALECT_QCO_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

class TargetAwareQCOOptimization<string argument>
    : Pass<argument, "mlir::ModuleOp"> {
  list<Option> targetOptions = [Option<"useTarget", "use-target", "bool",
                                       "false",
                                       "Use the attached target environment; "
                                       "fail if it is missing or invalid.">];
  let options = targetOptions;
}

def CombineControlledGates
    : TargetAwareQCOOptimization<"combine-controlled-gates"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Combine gates along the same ordered control and target wires";
  let description = [{
    Combines `qco.ctrl` operations in the same block when every control and
    target result is the corresponding input of the next operation. The
    control/target partition must match. Linear qubit values make intervening
    operations independent of these wires. The combined body is placed at the
    second operation, retaining dominance of captured parameters. Bodies stay
    within their block; the pass does not combine across loop iterations.

    The pass concatenates bodies in order. Quantum simplification or rotation fusion
    can simplify the combined body. Target pipelines preserve native control
    groups and their bodies, including fixed-parameter operations. They retain
    native controlled U fusion, then unroll surviving composites before routing
    and native synthesis. Combining is a separate pass so canonicalization does
    not recreate composite target operations. Set `use-target=true` to use this
    target-aware behavior with the attached `mqt.target_env`; the default
    combines gates independently of target metadata.
  }];
}

def MergeSingleQubitRotationGates
    : Pass<"merge-single-qubit-rotation-gates", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect"];
  let summary = "Merge consecutive named single-qubit gates into U gates";
  let description = [{
    Merges maximal runs of at least two supported gates on the same qubit into
    at most one U gate. Isolated gates remain unchanged.

    Supported gate types: `rx`, `ry`, `rz`, `p`, `r`, `u2`, `u`, `x`, `y`,
    `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg`, and `id`.

    Constant runs use the matrix composition and Euler synthesis shared with
    native-target synthesis. Identity runs need no gate.
    Symbolic RZ-RX-RZ and RZ-RY-RZ chains reuse their Euler angles directly;
    either outer RZ may be absent. H/RZ pairs in either order also use direct
    angles via Hadamard conjugation. Other dynamic chains use quaternion
    composition and emit `arith` / `math` expressions for runtime Euler angles.

    Before symbolic angle arithmetic, each evaluated gate operand is normalized
    modulo $4\pi$, preserving its full unitary under control. Constants fold
    immediately; symbolic operands use $4\arctan(\tan(\theta/4))$, which remains
    bindable after Qiskit and jeff export. This bounds each gate operand to
    $[-2\pi, 2\pi]$ without restricting shared scalar inputs or expressions.

    A `gphase` correction preserves exact matrix equality, including inside
    controlled bodies. The pass combines, normalizes, and removes trivial
    corrections in their respective scopes. Euler angles are not unique;
    their particular representative is not part of the pass contract.
  }];
}

def FuseSingleQubitUnitaryRuns
    : TargetAwareQCOOptimization<"fuse-single-qubit-unitary-runs"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect",
                           "::mlir::qtensor::QTensorDialect"];
  let summary = "Fuse single-qubit unitary runs using Euler resynthesis";
  let description = [{
    Matches maximal runs of consecutive single-qubit unitary operations on the
    same qubit wire (anchored at each run head), composes their constant unitary
    matrices, and replaces a run with an equivalent sequence of basis gates when
    beneficial: when the run contains a gate outside the target `basis`, or when
    Euler resynthesis would shorten it (`synthesizeUnitary1QEuler`). Runs that are
    already in the target `basis` and no shorter than the canonical synthesis
    length are left unchanged.

    The emitted basis is controlled via the `basis` option (e.g. `zyz`, `zsxx`).
    The `gpi` option uses equatorial rotations `R(π, φ)` and `R(π/2, φ)`
    with unrestricted axis angle `φ` in radians. Native GPi/GPi2 export
    accounts for the GPi global-phase difference; see
    [native single-qubit gates](target_compilation.md#native-single-qubit-gates).
    A `gphase` correction is inserted when needed so the rewritten sequence
    matches the composed matrix exactly (not only up to global phase).

    The pass also composes supported named gates with dynamic `f64` parameters
    and emits conservative runtime sequences in the requested basis. Dynamic
    `pow` and arbitrary dynamic unitaries remain unchanged.

    Symbolic ZXZ/ZYZ chains reuse their angles directly in the `u`, `zyz`,
    `zxz`, and `zsxx` bases; XZX/XYX chains do so in `xzx`, `xyx`, and `r`.
    Either outer rotation may be absent. Gate operands are normalized modulo
    $4\pi$ before angle arithmetic, as in `merge-single-qubit-rotation-gates`.
    H/RZ pairs in either order use direct angles in every basis, requiring at
    most three gates (one in the `u` basis).
    These conversions need no quaternion extraction or conditional expressions.
    Other dynamic chains use runtime Euler-angle extraction.

    With `use-target=true`, select the attached target's synthesis basis instead
    of `basis` and preserve its supported operations. A target without a usable
    synthesis basis leaves the input unchanged.
  }];
  let options = targetOptions#[Option<
      "basis", "basis", "std::string", "\"zyz\"",
      "Target Euler basis (zyz, zxz, xzx, xyx, u, zsxx, r, gpi).">];
}

def FuseTwoQubitGates : TargetAwareQCOOptimization<"fuse-two-qubit-gates"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::arith::ArithDialect"];
  let summary = "Fuse constant two-qubit runs before placement";
  let description = [{
    Resynthesize constant two-qubit runs, including interleaved single-qubit
    gates, when both the number of two-qubit operations in the IR and the
    estimated native two-qubit count decrease. Barriers, non-unitary operations
    and unavailable matrices end a run. A failed decomposition leaves the run
    unchanged.

    The default uses U and CZ gates independently of target metadata. Set
    `use-target=true` to select the attached target's synthesis basis and
    preserve its supported operations. A target without a usable two-qubit
    synthesis basis leaves the input unchanged. This pass does not assign
    physical sites; use `target-native-synthesis` for placed circuits.
  }];
}

//===----------------------------------------------------------------------===//

def QuantumLoopUnroll
    : InterfacePass<"quantum-loop-unroll", "FunctionOpInterface"> {
  let dependentDialects = ["mlir::qco::QCODialect", "mlir::scf::SCFDialect"];
  let summary = "Unroll bounded loops containing quantum operations";
  let description = [{
    This pass unrolls `scf.for` operations which contain quantum operations. Classical loops are not unrolled.

    Because the pass uses the `mlir::loopUnrollByFactor` utility internally, the same assumptions and restrictions hold for both.
    See the [MLIR documentation](https://mlir.llvm.org/doxygen/include_2mlir_2Dialect_2SCF_2Utils_2Utils_8h.html) for more information.
  }];
  let options = [Option<"unrollFactor", "unroll-factor", "int64_t",
                        /*default=*/"-1",
                        "Use this unroll factor for all loops being unrolled, "
                        "set it to -1, and it will fully unroll.">];
}

//===----------------------------------------------------------------------===//
// Payload legalization passes
//===----------------------------------------------------------------------===//

class PayloadControlFlowPass<string argument>
    : Pass<argument, "mlir::ModuleOp"> {
  list<Option> payloadOptions = [Option<
      "payloadSpec", "payload-spec", "std::string", "\"\"",
      "Explicit #mqt.payload_spec; defaults to mqt.target_env.">];
}

def UnrollLoopsForPayload : PayloadControlFlowPass<"unroll-loops-for-payload"> {
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::mqt::MQTDialect",
                           "mlir::qtensor::QTensorDialect",
                           "mlir::scf::SCFDialect"];
  let summary =
      "Unroll static loops required by the payload or qubit placement";
  let description = [{
    Uses an explicit `payload-spec` attribute when set, otherwise reads
    `mqt.target_env`. Explicit payloads do not require hardware metadata. Fully unrolls
    static `scf.for` operations that its counted-iteration capability does not
    cover. When the payload does not support a `scf.while`, recovers `scf.for`
    from loops with a signed strict upper bound, constant bounds, and a positive
    constant step whose counter cannot overflow. The condition region must only
    compare the counter and forward iteration arguments in order. Other while
    loops remain unchanged.
    Local classical memory is promoted and static branches fold between
    expansion rounds, exposing constant accesses and nested loop bounds.
    In target-environment mode, Adaptive QIR can retain tensor indices on an
    all-to-all target when its native operations work at every placement.
    Site-restricted extras are also allowed when a synthesis basis covers
    unknown sites and any advertised measurement or reset does too. Other
    targets require fixed indices and specialize tensor-carrying loops. Scalar loops
    remain when supported by the payload. Run QCO cleanup first to move
    complete constant-slot tensor accesses outside structured control flow.
    Constant inner sweeps can become scalar-qubit loops after tensor cleanup,
    preserving enclosing loops. This analysis stays within nested loop chains.
    The `max-operations` option limits cloned body operations to one billion by default.
    Run constant propagation and QCO cleanup again after this pass, then
    `legalize-qco-control-flow` to check the remaining branches and loops.
    After folding static branches, the pass checks that all SCF loops carry
    linear QCO state through iteration arguments instead of capturing it.
  }];
  let options =
      payloadOptions#[Option<"maxOperations", "max-operations", "uint64_t",
                             "1'000'000'000",
                             "Maximum number of cloned loop-body operations.">];
}

def LegalizeControlFlow : PayloadControlFlowPass<"legalize-qco-control-flow"> {
  let options = payloadOptions;
  let dependentDialects = ["mlir::mqt::MQTDialect", "mlir::qco::QCODialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
  let summary = "Legalize QCO and SCF control flow for the selected payload";
  let description = [{
    Uses an explicit `payload-spec` attribute when set, otherwise reads
    `mqt.target_env`. Explicit payloads do not require hardware metadata. The pass
    retains covered QCO and SCF branches and loops, lowers unsupported index switches to nested
    forward branches when possible, and rejects residual structural control
    flow that the payload does not support.
    Switch expansion checks the selected forward-branching depth limit before
    rewriting and limits the resulting total control-flow nesting depth to 256.
    This compiler safety limit does not restrict retained native switches.
    Run this pass after `unroll-loops-for-payload`, constant propagation, and
    QCO cleanup so newly constant control flow can fold before legality checks.
    Before conversion, the pass checks that all SCF loops carry linear QCO
    state through iteration arguments instead of capturing it.
  }];
}

//===----------------------------------------------------------------------===//
// Transpilation Passes
//===----------------------------------------------------------------------===//

def ElidePermutations : Pass<"elide-permutations", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect",
                           "mlir::arith::ArithDialect"];
  let summary = "Elide virtual SWAPs before placement";
  let description = [{
    Tracks wire permutations through QCO and structured control flow, removing
    unconditional SWAPs and retargeting later operations. Materializes
    permutations where resource identity or region interfaces require them.
    Fixed physical qubits, modifier bodies, regions that capture quantum values,
    and unstructured function bodies retain their wiring. Dynamic tensor
    accesses reconcile pending permutations on that tensor. At terminal
    readout, tagged tensor registers can share an output permutation. Their
    disposal follows the last access to the underlying qubits.

    Programs without source labels keep their physical output order:
    permutations are reconciled before measurements and function exits.
    Programs prepared by `mqt-target-prepare` instead keep terminal output
    permutations virtual through final observations and disposal. The pass
    composes them into the `routing` of the circuit-wire `mqt.layout`, the form
    an imported Qiskit `final_layout` takes. Placement composes that layout
    into the published qubit layout.

    With `terminal-only`, the pass only elides SWAPs in the straight-line
    suffix of the entry block that follows its last non-SWAP multi-qubit
    operation, reset, region, or opaque quantum boundary. Intermediate
    measurements and disposal also end the suffix. Single-qubit gates may
    follow those SWAPs. Earlier SWAPs remain, so a program already routed for a
    sparse topology keeps its local interactions. This mode requires source
    labels from `mqt-target-prepare`; other programs remain unchanged. Target
    compilation uses it for explicit coupling graphs, and the
    `elide-terminal-swaps` pipeline is a shorthand for it.

    Run after inlining and cleanup, before fusion and placement.
  }];
  let options = [Option<"terminalOnly", "terminal-only", "bool",
                        /*default=*/"false",
                        "Only record the terminal SWAPs of the entry block.">];
}

def PlacementPass : Pass<"place-qubits", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect"];
  let summary = "Assign physical sites without routing";
  let description = [{
    Assign dynamically allocated qubits to sites of the attached target in
    deterministic order. Already placed programs remain unchanged. This does
    not enforce adjacency; use `place-and-route` for sparse topologies.

    Input qubit labels prepared by `mqt-target-prepare` produce layout metadata,
    including any output permutation recorded by `elide-permutations`. Supported tensor and control-flow forms follow the
    placement requirements of target compilation.
  }];
}

def MappingPass : Pass<"place-and-route", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Place and route a program for an explicit target topology";
  let description = [{
    This pass maps top-level scalar and tensor-backed dynamically allocated
    qubits in a quantum program to the static sites of a `CompilerTarget`. It
    requires an explicit undirected coupling topology: arbitrary one-qubit
    operations pass through, and every two-qubit operation is routed to
    adjacent target vertices. Higher-arity unitaries must be decomposed before
    mapping. Target-defined site identifiers are retained in the resulting
    `qco.static` operations.

    The entry function and supported structured-control-flow regions must each
    contain one block. Calls that carry qubits must be inlined before mapping.
    Classical side effects must use CBit operations, MemRef operations, or
    `bufferization.materialize_in_destination` with
    value-associated memory effects. The pass preserves their source order
    across potentially aliased handles and includes their measurement feedback
    in routing dependencies. Opaque calls and other memory effects must be
    lowered before mapping. Tensor allocations must follow a flat
    extract/insert/deallocate chain without tensor control flow.

    Measurements advance during routing when their results or qubit successors
    are needed by subsequent quantum work. This dependency analysis includes
    nested captures and ordered classical memory effects. Other measurements
    remain terminal. Placement preserves the logical classification while
    inserting SWAPs and threading physical workspace through regions.

    First, the pass assigns each allocated program qubit to a device site.
    This initial assignment is called the initial layout. The layout covers the
    complete target. The pass materializes all target sites as routing workspace
    and carries them through structured control flow. Cleanup after mapping
    removes unused sites. The pass traverses the circuit
    and inserts `qco.swap` operations to ensure that all two-qubit operations
    are executable on the target architecture, a process known as routing.

    Each routing block has one wire slot per physical site. Its layout is the
    sole mapping from program qubits to those sites. Candidate evaluation keeps
    empty cursors for idle sites; final placement materializes their qubits.
    Virtual SWAPs exchange the cursors at their two sites, matching the SSA
    successors of emitted SWAPs. Both traversal directions stop at region
    boundaries, including on topology-only targets. Child blocks start from
    the entry layout, branches converge, and loop bodies restore their entry
    layout. For `scf.while`, the before-region exit places the after region
    and loop results; the after region restores the loop-entry layout.

    Each routing search finds a sequence of `SWAP` operations that makes the
    leading two-qubit interaction executable. The remaining interactions in
    the window guide the heuristic; they need not be executable when the
    search finishes. The `nlookahead` parameter limits these additional
    interactions.

    The cost function of the A* search is defined as follows:

    - `f(n) = g(n) + h(n)`
    - `g(n) = alpha * cost(n)`
    - `h(n) = swapCost * sum(pow(lambda, i) * h(gate, p) for [i, gate] in enumerate(window))`

    Where:

    - `p` is the dynamic-to-static mapping associated with search node `n`.
    - `window` contains at most `1 + nlookahead` two-qubit operations in wire-frontier order.
    - `cost(n)` is the accumulated SWAP cost from the root to node `n`.
      Without native costs, each SWAP costs one.
    - `swapCost` is the uniform standalone SWAP cost, or one without native costs.
    - `dist(i, j)` returns the distance between the qubits `i` and `j` on the target's coupling graph.
    - `h(gate, p)` is `dist(p[gate.first], p[gate.second]) - 1`.

    When a native-cost estimate is available and standalone SWAP cost is uniform
    across target edges, refinement, scoring, and final routing measure both terms in native
    two-qubit gates. The first SWAP receives the signed adjustment
    `cost(prefix + SWAP) - cost(prefix) - cost(SWAP)` for the pending two-qubit
    run. Fusion can reduce this cost. Extending a cheaper prefix can also raise
    it. This adjustment is applied once. Later steps use standalone SWAP cost.
    Layout dominance compares accumulated cost, including the adjustment.
    Backward refinement prepends the SWAP to the already-routed suffix instead.
    Both directions compose matrices in circuit order. Each traversal starts
    with empty accounting state and reuses its numerical caches. Missing or
    nonuniform SWAP costs retain distance costs for all searches.
    This is heuristic search, not a guarantee of optimal native cost.

    Routing uses undirected target connectivity. Target-native synthesis realizes operations and inserted SWAPs in a supported operand direction.

    Each search limits retained nodes using `search-memory-limit`, an estimated
    byte budget for the nodes and their qubit layouts (256 MiB by default).
    At least the root node is retained; zero disables node expansion.
    Search states are identified by the positions of all program qubits,
    including idle spectators. Unused-site labels do not distinguish states.
    Candidates are discarded when those positions already have an equal or
    lower search cost. They skip heuristic evaluation and do not consume
    retained-node capacity.
    The pass stops allocating nodes at the limit, checks the remaining queue,
    and, if no solution is queued, completes the route with SWAPs that reduce
    the leading pair's distance. This always makes progress on a connected
    target. Changing the budget can change the selected initial layout and
    final gate count or depth; more memory does not guarantee fewer gates.
    Queue, visited-map, allocator, and linear fallback workspace overhead are
    additional. Each concurrent trial reuses this bounded storage across its
    searches and releases it when the trial finishes. Final SWAP insertion uses
    separate storage after the trials finish. Target distance caches, wire
    layouts, and native-cost tracking use additional memory. Concurrent trials
    share precomputed Weyl coordinates for repeated two-qubit matrices and
    keep their own numerical caches.

    For straight-line scalar interactions and scalar `scf.for` loops with
    positive static trip counts, the pass first checks the identity layout.
    Nested loops contribute interaction weights according to their trip counts.
    For disjoint paths and isolated program qubits, the pass also tries to
    embed all paths along a single walk on the target. The walk prefers
    neighbors with fewer unused edges. A bounded embedding search also tries the
    full interaction graph. When discarding the least frequent edges retains
    at least 80% of interactions, it can try that subgraph. Both searches
    share up to 100,000 attempted assignments. The remaining gates still route.
    A complete embedding skips trials when scoring SWAPs or when only one
    distinct layout remains. When comparing layouts by native cost, the mapper
    scores a complete embedding in one forward traversal. On a uniform CZ or CX
    target, a forest of single-use controlled Pauli gates already attains one
    entangler per edge, so a complete embedding can skip trials there too.
    Otherwise the greedy layout places frequently interacting qubits near each
    other. Other control flow and
    zero or unknown trip counts use identity and random starts.

    The `ntrials` option sets the number of starting layouts to generate.
    The pass tries the greedy layout when available, then identity if a slot
    remains, and fills the rest of the slots with seeded random layouts.
    A distinct embedding can replace the last random start. When no embedding
    fills that slot, the mapper tries up to four exchanges
    in the greedy layout. A budget of one million pair and neighbor visits
    limits the number of complete exchange sweeps.
    Each exchange reduces the sum of interaction frequencies times site
    distances and may move a qubit to an unused site. A distinct improved
    layout replaces the last distinct random start.
    It refines each distinct starting layout once. Each trial performs up to
    `niterations` rounds of forward and backward routing, stopping when both
    the layout and wire cursors repeat at the end of a round. With zero
    rounds the starting layouts are compared directly.

    The default is two refinement rounds. The default trial count is the
    number of logical CPUs available to LLVM, with a minimum of eight.
    Disabling multithreading runs the same trials sequentially. Set both
    `ntrials` and `seed` for reproducible choices across machines.

    For a target with a usable native entangler basis, the pass scores candidate layouts with a read-only
    forward traversal of original gates and virtual SWAPs. The estimate shares
    native support, operand direction, and numerical decomposition with
    native synthesis. It composes constant runs on
    each physical pair, including intervening constant single-qubit gates, and
    preserves supported operations unless fusion reduces two-qubit count.
    Immediate inverse pairs do not break an earlier pending run. Other pair
    changes, symbolic gates, barriers, measurements, resets, and region boundaries
    end runs. Branch reconciliation and loop-restoration SWAPs are included.

    The pass ranks candidates by estimated native two-qubit count, then estimated
    qubit-dependency depth. Within a trial, the latest equally scoring layout
    wins. Across trials, the earliest equally scoring trial wins.
    Counts are static: loop bodies and branch arms contribute their operations
    without execution frequencies. Depth is the maximum within any block; it
    excludes classical scheduling and is not a runtime control-flow bound.
    General canonicalization and cleanup are not simulated, so the estimate can
    differ from final synthesis. Only the winning route is materialized.

    If native scoring is unavailable, the candidate uses its forward traversal's
    SWAP count as a fallback. Candidates with an available native estimate rank
    before fallback candidates. Topology-only mapping remains supported; final
    target compilation diagnoses unsupported native operations. Scoring and final
    routing use the same traversal hooks and first-SWAP cost guidance.
  }];
  let options =
      [Option<"nlookahead", "nlookahead", "std::size_t", "20",
              "The number of lookahead steps.">,
       Option<"alpha", "alpha", "float", "1.0F",
              "The alpha cost factor. Must be finite and > 0.">,
       Option<"lambda", "lambda", "float", "0.5F",
              "The lambda factor in the cost function.">,
       Option<"niterations", "niterations", "std::size_t", "2",
              "The maximum number of forwards and backwards traversals to "
              "improve the initial layout. Must be >= 0.">,
       Option<
           "ntrials", "ntrials", "std::size_t",
           "std::max(8U, llvm::hardware_concurrency().compute_thread_count())",
           "The maximum number of starting layouts. Defaults to "
           "the available logical CPU count, with a minimum of 8. "
           "Must be > 0.">,
       Option<"seed", "seed", "std::size_t", "42",
              "A seed used for randomization.">,
       Option<"searchMemoryLimit", "search-memory-limit", "size_t",
              "256UL * 1024 * 1024",
              "Estimated node and layout bytes per search. "
              "Zero disables node expansion.">];
  let statistics = [Statistic<"numSwaps", "num-inserted-swaps",
                              "The number of inserted SWAPs">];
}

def TargetNativeSynthesis : Pass<"target-native-synthesis", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect"];
  let summary = "Synthesize operations for the native target basis";
  let description = [{
    Use the target in `mqt.target_env` to lower single- and two-qubit gates.
    Native gates can be kept even if they are outside the synthesis basis.
    On a device, the order of the assigned sites matters. A symmetric gate
    can use the reverse placement without changing the order of its outputs.

    For a constant two-qubit run, compare the cost of resynthesizing the run
    with the cost of lowering each gate separately. Fuse only when the number
    of native two-qubit gates decreases. Runs can include single-qubit gates.
    Barriers, non-unitary operations and unavailable matrices end a run.
    Equal-cost runs and failed decompositions fall back to individual lowering.

    Runtime angles are supported for parameterized single-qubit gates, Pauli
    rotations (`rxx`, `ryy`, `rzx`, `rzz`), single-controlled rotations
    (`rx`, `ry`, `rz`, `p`) and `xx_plus_yy` or `xx_minus_yy` with zero
    phase offset. A controlled `u2` can use a native controlled `u` that
    accepts π/2 as its first angle. Remaining non-native gates need a
    compile-time matrix.

    Single-qubit fusion can absorb a Z rotation across a diagonal entangler.
    Z frames can also pass through control wires. Phase corrections inside
    modifier bodies stay local because they can become relative phases.

    Individual lowering fails if a required basis, entangler or decomposition
    is unavailable. The input may be modified on failure.
  }];
  let options = [Option<"seed", "seed", "uint64_t", "2023",
                        "Seed for numerical synthesis retries.">];
}

def VerifyTargetConformance
    : Pass<"verify-target-conformance", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Verify that a mapped program conforms to its compiler target";
  let description = [{
    Check unitary operations, measurements, resets and delays against the
    target in `mqt.target_env`. Gate-set targets require no placement.
    Device targets require valid static sites and consistent wire assignments
    across branches and loop backedges. When indexed access selects a site
    at runtime, the operation needs uniform support across the target's
    ordered placements.
  }];
}

//===----------------------------------------------------------------------===//
// Optimization Passes
//===----------------------------------------------------------------------===//

def PauliTwirl2QGates : Pass<"pauli-twirl-2q-gates", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect"];
  let summary = "Apply Pauli twirling to supported two-qubit gates";
  let description = [{
    Surrounds each supported two-qubit gate with two single-qubit Pauli gates
    before and after the gate. The pass selects uniformly from the 16 twirls
    that preserve the exact gate unitary and inserts a global-phase correction
    when required. Identity gates remain explicit.

    The pass supports controlled X and Z gates with one control and one target,
    ECR gates, and iSWAP gates. Gates nested in modifier regions remain
    unchanged.
  }];
  let options = [Option<"seed", "seed", "uint64_t", "42",
                        "Seed used to select Pauli twirls.">];
}

def HadamardLifting : Pass<"hadamard-lifting", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "This pass attempts to move Hadamard gates as far away from "
                "measurements as possible by commuting them "
                "with Pauli gates. This is done in order to apply measurement "
                "lifting more efficiently, which is a sub-routine of "
                "qubit reuse. Additionally, it can change target and control "
                "qubits from Pauli-Z gates to make Hadamard lifting "
                "applicable. It also lifts Hadamard gates over CNOT gates if "
                "that moves a measurement directly after a control.";
  let description = [{
    This pass lifts Hadamard gates away from the measurements in order to apply measurement lifting more effectively.
    Measurement lifting is a subroutine of the qubit reuse routine. The goal is to measure qubits earlier in the
    circuit to reuse them and to potentially remove some quantum gates.

    Measurement lifting commutes measurements with Pauli and phase gates. However, the routine stops if a Hadamard gate
    is applied before the measurement takes place. Hadamard lifting attempts to move Hadamards further in front of the
    circuit, in order to improve the results provided by measurement lifting.

    Hadamard lifting uses the following commutation rules:
    ```text
         ┌───┐ ┌───┐      ┌───┐ ┌───┐
        ─┤ X ├─┤ H ├─ => ─┤ H ├─┤ Z ├─
         └───┘ └───┘      └───┘ └───┘
         ┌───┐ ┌───┐      ┌───┐ ┌───┐
        ─┤ Z ├─┤ H ├─ => ─┤ H ├─┤ X ├─
         └───┘ └───┘      └───┘ └───┘
         ┌───┐ ┌───┐      ┌───┐ ┌───┐                                ┌───────┐
        ─┤ Y ├─┤ H ├─ => ─┤ H ├─┤ Y ├─, while adding a global phase: │ G(pi) │
         └───┘ └───┘      └───┘ └───┘                                └───────┘
    ```

    Hadamard lifting is only applied to commute Hadamard gates further in front in the circuit, not the other way
    around. A global phase is added if the Hadamard gate is commuted with a Pauli-Y gate, as YH = -HY.

    The routine is only applied to non-controlled Pauli and Hadamard gates.

    In order to reduce multi-qubit gates, a second transformation routine is applied. Using the commutation rule
    ```text
                 ┌───┐┌───┐┌───┐
        ──■──    ┤ H ├┤ X ├┤ H ├
        ┌─┴─┐ => │───│└─┬─┘│───│
        ┤ X ├    ┤ H ├──■──┤ H ├
        └───┘    └───┘     └───┘
    ```

    the following transformation is applied to circuits where a Hadamard gate follows a target gate of a controlled
    Pauli-X gate, which is followed by a measurement:
    ```text
                              ┌───┐┌───┐┌───┐
        ──■─────────────      ┤ H ├┤ X ├┤ H ├──
        ┌─┴─┐┌───┐┌──────┐ => │───│└─┬─┘│───┘──┐
        ┤ X ├┤ H ├┤ Meas │    ┤ H ├──■──┤ Meas │
        └───┘└───┘└──────┘    └───┘     └──────┘
    ```

    Afterward the measurement lifting routine could transform the CNOT into a classically controlled Pauli-X.

  }];
}

def MeasurementLifting : Pass<"measurement-lifting", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect"];
  let summary = "Move measurements before compatible unitary operations";
  let description = [{
    This pass moves computational-basis measurements toward the start of a
    circuit. A measurement of a control can move before the controlled
    operation. A single-qubit diagonal operation immediately before a
    measurement is removed because it cannot affect either the outcome or the
    post-measurement qubit. Multi-qubit diagonal operations are only commuted:
    removing them could discard phase kickback on another qubit. Measurements
    also move before `x` and `y`, with the classical result inverted.

    Earlier measurements enable qubit reuse and subsequent optimizations.
  }];
}

def ReplaceClassicalControls
    : Pass<"replace-classical-controls", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
  ];
  let summary = "Replace measured controls and diagonal targets with "
                "classical data flow";
  let description = [{
    This pass rewrites a `qco.ctrl` that immediately consumes one or more
    measured controls into one `qco.if`. Multiple measurement outcomes are
    combined into the condition, while unmeasured controls remain quantum
    controls inside it. The controlled body is not duplicated.

    The pass also simplifies supported diagonal operations with measured
    targets. A measured `rz` target becomes an outcome-dependent phase on the
    controls. One measured `rzz` target turns the operation into an
    outcome-dependent `rz` on the other target; two measured targets leave only
    phase kickback on coherent controls. If every participating qubit has been
    measured, the diagonal operation is removed. Other single-target phase
    gates can exchange a measured target with an unmeasured control before the
    general rewrite.

    Replacing quantum controls with classical conditions reduces quantum
    interactions and can enable qubit reuse and subsequent optimizations.
  }];
}

def ReuseQubits : Pass<"reuse-qubits", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary =
      "This pass attempts to utilize qubit reuse to reduce the number of "
      "resources required for a quantum program. "
      "It does so by looking for qubits that do not interact with each other "
      "directly or indirectly and attempting to reset and reuse one of them "
      "for the other. "
      "By combining this pass with the `measurement-lifting` and "
      "`replace-classical-controls` passes, it is possible to reduce the "
      "number of qubits required for a quantum program significantly.";
  let description = [{
    This pass searches for qubits that do not interact with each other directly or indirectly and attempts to reset
    and reuse one of them for the other. Improved results can be achieved by combining this pass with the
    `measurement-lifting` and `replace-classical-controls` passes, which can reduce the number of qubits required for a quantum program significantly.
    Only single-qubit allocations are considered for reuse, no `qtensor` allocations.

    Before rewriting non-unitary functions, the pass summarizes the memory effects
    of unitary helpers and their transitive callees. Proven effect-free calls
    permit reuse; scoped global phases and unknown effects remain barriers.
    Unitary helpers are not rewritten, and summaries are discarded after each
    pass invocation.

    Use the `mqt-qubit-reuse` pipeline to run the preparation passes followed by this pass.
  }];
}

def RemoveDeadGates : Pass<"remove-dead-gates", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Remove quantum gates whose results cannot be observed";
  let description = [{
    This pass removes dead quantum operations by walking backwards from
    `qco.sink` and `qco.reset` operations. It removes memory-effect-free
    unitary operations and other removable quantum operations until it reaches
    an operation whose result is observable or whose effects must be preserved.

    Dead-gate removal is explicit rather than part of canonicalization because
    measurement-free programs may intentionally represent state preparation or
    larger quantum building blocks. The `mqt-qubit-reuse` pipeline runs this
    pass before attempting to reuse qubits.
  }];
}

//===----------------------------------------------------------------------===//
// Decomposition Passes
//===----------------------------------------------------------------------===//

def DecomposeMultiControlled
    : TargetAwareQCOOptimization<"decompose-multi-controlled"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect",
                           "::mlir::arith::ArithDialect"];
  let summary = "Decompose multi-controlled gates by width and control count";
  let description = [{
    Decomposes multi-qubit controlled operations that act on at least
    `min-qubits` qubits (default 3: everything wider than a two-qubit gate).
    Supported shapes: `qco.ctrl` with a sole `qco.x`, `qco.y`, `qco.z`,
    `qco.rx`, `qco.ry`, `qco.rz`, `qco.rxx`, `qco.ryy`, `qco.rzx`, `qco.rzz`,
    `qco.swap`, or `qco.p` body, and
    `qco.rccx`. Rotation and phase angles may be constants or runtime SSA values,
    including classical expressions inside the control region.
    Controls over composite bodies are distributed across their operations
    before decomposition, subject to the same width threshold. Nested inverse
    bodies are unrolled in reverse order; power bodies require a constant integer
    exponent and operations on disjoint wires.

    With `use-target=true`, retain target-native operations on all-to-all
    targets or already placed programs. Allocated program qubits on an explicit topology
    still use target-independent decomposition before routing. The default
    ignores attached target metadata.

    | Family | Width (qubits) | Decomposition |
    | ------ | -------------- | ------------- |
    | X/Z | 3 | Elementary CCX/CCZ; `rccx` when `min-qubits` is at most 3 |
    | X/Z | 4 | Elementary CCCX/CCCZ |
    | X/Z | 5–9 | Phase-corrected MCP(π) via relative-phase RZ half-gates |
    | X/Z | 10–23 | da Silva-Park SP22 MCP(π) core (`H · MCP(π) · H` for X) |
    | X/Z | ≥24 | Huang-Palsberg (HP24) phase ladder with relative-phase partitioned incrementers |
    | Y | ≥3 | X decomposition with `S†` before and `S` after on the target |
    | RX/RY/RZ | 3–4 | Gray-code rotations on the target |
    | RX/RY/RZ | ≥5 | Relative-phase control halves with quarter-angle RZ rotations; basis changes give RX/RY |
    | RXX/RYY/RZX/RZZ | ≥3 | Pauli basis changes and two CX gates around a controlled RZ on the second target |
    | Phase | 3 | Optimized `C^2(P)` |
    | Phase | 4–9 | Relative-phase RZ construction with recursive scalar-phase correction |
    | Phase | ≥10 | da Silva-Park SP22 linear-depth |
    | Constant phase | any (`±π`) | Routed through the Z path |
    | SWAP | ≥ `min-qubits` | `MCSWAP(C, a, b) = CX(a,b) · MCX(C ∪ {b}, a) · CX(a,b)` |

    Width is the total number of qubits the gate acts on (controls plus
    targets). Set `min-controls` to also require a minimum number of controls.
    For example, `min-controls=256` preserves gates with up to 255 controls
    regardless of the number of targets. The `qco.rccx` gate has two controls.

    HP24 borrows one of the gate's qubits as a dirty ancilla for odd control
    counts and two for even counts. The exact adjoint restores them and cancels
    the incrementer's relative phases. The CX-equivalent cost model selects
    MCP(π) through 22 controls and HP24 from 23 controls.

    Rotation synthesis uses a linear number of gates and no additional
    qubits. Each relative-phase half borrows controls from the opposite half;
    forward and inverse halves cancel all residual phases, preserving the
    conditional phase of a rotation by `2π`.

    Phase synthesis needs no additional qubits and uses a quadratic number of
    gates. Runtime angles require only power-of-two scaling.

    For controlled SWAP, `C ∪ {b}` is the original control set together with
    SWAP target `b`, and the MCX target is the other SWAP qubit `a`. The
    emitted MCX is then lowered by the X path under the same `min-qubits`
    threshold.

    Intermediate building blocks may be left as `qco.ctrl` / `qco.rccx` when
    `min-qubits` keeps them; the greedy rewriter lowers further when the
    threshold allows.

    The pass can borrow qubits defined before the gate and consumed after it
    in the same block, including provably occupied tensor slots. It uses them
    as ancilla qubits when this reduces estimated CX equivalents before routing.
    It allocates no qubits and restores each ancilla qubit's state and
    correlations. Allocations and resets can prove a clean zero. For target
    compilation, declared allocations must fit the target. On explicit
    topologies, the pass borrows only before physical sites are assigned.
  }];
  let options =
      targetOptions#[Option<"minQubits", "min-qubits", "uint64_t", "3",
                            "Minimum gate width including controls and targets "
                            "(at least 3).">,
                     Option<"minControls", "min-controls", "uint64_t", "0",
                            "Minimum number of controls.">];
}

def ContextSensitiveSpecialization
    : Pass<"quantum-context-sensitive-specialization", "mlir::ModuleOp"> {
  let summary = "Specialize helpers for known qubit states and constant angles";
  let description = [{
    Suppose a helper applies a Z gate to its first argument. If the caller
    passes a freshly allocated qubit, Z leaves its state `|0⟩` unchanged.
    The pass gives that call a private copy of the helper with Z removed.
    Calls that pass an unknown state can still use the original helper.

    The pass tracks the six eigenstates of the Pauli gates. For example, H
    takes `|0⟩` to `|+⟩`, and S takes `|+⟩` to `|+i⟩`. A reset establishes
    `|0⟩` again. The pass also follows qubits inserted into or extracted from
    a tensor when it can identify the slot's contents. It removes a gate only
    if the state and its phase agree before and after the gate. A control in
    `|1⟩` can be dropped. A control in `|0⟩` can skip the whole operation
    when it is safe to skip the body's classical computations as well.

    A caller can also supply an exact `f64` constant for a used parameter.
    For 0, π/2, π, 3π/2, and 2π, the copy uses the caller's constant
    throughout its body. This lets later passes fold rotations even when
    different callers supply different angles.

    Both direct function calls and unitary calls can share a copy. The first
    two distinct contexts that simplify a helper get a copy by default. Set
    `max-specializations` to change this limit or to zero to disable the pass.
    Calls inside an inverse or a power other than one can specialize angles.
    Qubit-state specialization requires a forward application of the helper.
  }];
  let options = [Option<"maxSpecializations", "max-specializations", "uint32_t",
                        "2", "Maximum number of private copies per helper">];
}

def QuantumArgumentPromotion
    : Pass<"quantum-argument-promotion", "mlir::ModuleOp"> {
  let summary = "Replace qubit-tensor arguments by the qubits a callee uses";
  let description = [{
        Replace the register argument and its corresponding result with the
        scalar qubits accessed at constant indices. The callee must restore
        each qubit to its original slot before returning the register. Each
        caller extracts and restores a slot once, even if the callee accesses
        it repeatedly.

        The function must be private with known direct callers. Promotion must
        introduce at most as many extract/insert pairs across call sites as
        it removes from the callee.
    }];

  let dependentDialects = ["::mlir::func::FuncDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::qtensor::QTensorDialect",
                           "mlir::qco::QCODialect"];
}

def AuxiliaryQubitHoisting
    : Pass<"quantum-auxiliary-qubit-hoisting", "mlir::ModuleOp"> {
  let summary = "Move helper scratch allocations to their callers";
  let description = [{
    A helper may allocate a temporary qubit and release it before returning.
    This pass moves the allocation just before each call and the release just
    after it. The helper takes the temporary qubit as an extra argument and
    returns it with its other results. At a call inside a loop, allocation
    and release still run in each iteration.

    Moving a qubit to the caller extends its lifetime. The pass moves scalar
    scratch only when the original lifetimes overlap and the move cannot
    increase peak qubit use. It processes private, single-block helpers with
    direct calls, starting with their callees and skipping recursion. This
    can move scratch through several levels toward the entry block required
    for mapping and QIR lowering. A module-wide budget limits how many extra
    call operands it introduces.
  }];

  let dependentDialects = ["::mlir::func::FuncDialect",
                           "mlir::qco::QCODialect"];
}

def QuantumFunctionBoundaryCommutation
    : Pass<"quantum-function-boundary-commutation", "mlir::ModuleOp"> {
  let summary = "Cancel inverse gate pairs across direct calls";
  let description = [{
    A caller may apply S just before passing a qubit to a private helper
    that starts with Sdg. If every caller supplies the same inverse, the
    pass can remove Sdg from the helper and S from each caller. The same
    rule applies to gates on returned qubits.

    If only some callers match a leading fixed single-qubit gate, the pass
    moves that gate to the calls that still need it when doing so does not
    increase the total number of gates in the IR. All calls keep the same
    helper and signature.

    The pass matches standard fixed-gate inverses such as H/H, S/Sdg,
    T/Tdg, and SX/SXdg, as well as gates such as SWAP, ECR, and DCX. It also
    matches rotations and phase gates with opposite constant angles or
    an explicit negation of the same SSA value. A multi-qubit gate must
    meet the call boundary on all of its wires. Indirect symbol uses and
    self-recursion prevent cancellation.
  }];
}

//===----------------------------------------------------------------------===//
// Verification Passes
//===----------------------------------------------------------------------===//

def VerifyQCOProgram : Pass<"qco-verify", "mlir::ModuleOp"> {
  let summary = "Verify the module and the linearity of its QCO values";
  let description = [{
    Fail if the module does not verify or if a QCO qubit or qubit tensor does
    not have exactly one use, as checked by `qco::verifyLinearity`. Static
    qubits must have distinct site indices and belong to the entry block of
    the function marked `mqt.entry_point`. The pass does not change the IR.

    Operation verification alone does not establish QCO linearity. Insert this
    pass after passes that may not preserve it, such as user-supplied passes in
    a compiler pipeline.
  }];
}

#endif // MLIR_DIALECT_QCO_TRANSFORMS_PASSES_TD
