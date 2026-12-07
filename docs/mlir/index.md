# MLIR dialects and passes

This reference describes the MQT Compiler Collection's MLIR infrastructure. For
compilation, simulation, and device execution, start with
{doc}`compilation and execution <../compilation/index>`. Compiler contributions
follow the [development policy](../development.md#mlir).

A dialect defines related operations and types within MLIR. MQT Core uses
several dialects so that importing a circuit, optimizing it, and managing its
classical data can each use a suitable representation:

- The {doc}`MQT dialect <MQT>` stores frontend-neutral program metadata that
  remains meaningful across dialect conversions.
- The {doc}`QC dialect <QC>` uses reference semantics and is designed as a
  compatibility dialect that simplifies translations from and to existing
  representations such as Qiskit circuits, OpenQASM, or QIR.
- The {doc}`QCO dialect <QCO>` uses value semantics and is mainly designed for
  running optimizations.
- The {doc}`QTensor dialect <QTensor>` adds support for one-dimensional tensors
  of qubits with linear semantics and is used in the QCO dialect to represent
  collections of qubits such as registers.
- The {doc}`CBit dialect <CBit>` represents initialized classical-bit registers
  shared by QC and QCO.

These dialects define various canonicalization patterns and transformation
passes that enable the compilation of quantum programs to native quantum
hardware. Passes that are not tied to a single dialect are documented on the
{doc}`passes <Transforms>` page. For interoperability, we provide
{doc}`conversions <Conversions>` between dialects.

QC and QCO entry functions return classical program data and cannot return
qubits or quantum registers. Helper functions may pass and return quantum state.
Programs without results use a void entry function; a returned integer zero is
still data. The C++ program builders infer the entry signature in `finalize()`
from its return values. Scalar results survive OpenQASM, QC, QCO, and jeff
interchange. Each exporter defines its supported result types;
{doc}`QIR <../qir/index>` accepts direct measurements and CBit registers and
creates its runtime exit status during conversion.

(quantum-resource-contract)=

## Quantum resource rules

The compiler must track which qubit each operation acts on, even as its state
changes. QC, QCO, and QTensor use different representations for this
information, but share the rules below so that conversion between them preserves
behavior. The {doc}`register tutorial <../tutorials/control_flow>` introduces
these rules with an executable example.

Quantum SSA representations have prior examples such as
[QSSA](https://arxiv.org/abs/2109.02409). The rules below specify MQT Core's
representation: exactly-one-use and positional wire correspondence are distinct
requirements. `WireOpInterface` pairs the first quantum input with the first
quantum output, and so on; use counts alone do not establish that relation.

When writing IR or a transformation, observe these requirements:

- A program with an entry point may allocate scratch qubits in a helper or a
  nested block. Release them in the block that allocates them. Allocations in
  the entry block of the entry point may live until the program ends. Mapping
  and QIR lowering require all dynamic allocations in that entry block.
- Quantum operands of a gate or helper call denote disjoint resources. A
  register and one of its elements cannot be separate operands of the same call.
  Multiple references to a qubit are allowed when used sequentially.
- Each register slot retains the same qubit identity throughout its lifetime.
  `qtensor.extract` borrows that qubit; `qtensor.insert` restores it to the same
  slot. Gates change quantum states, including `swap`, which exchanges states
  without changing the identities stored in the register. QC register stores may
  initialize a slot in a reference buffer or write the same reference back to
  its slot.
- Restore every extracted qubit before passing a register to a helper, carrying
  it through a structured region, or returning it. QCO allows a tensor and its
  extracted qubits to be released separately. When converting to QC, restore all
  slots before deallocating an owned register.
- Quantum results of helpers and structured control flow correspond to quantum
  inputs in the same order. Updated quantum arguments form a suffix after the
  ordinary function results. Quantum values in QCO have exactly one use. The
  QCO-to-QC pass and public QCO program APIs use `qco::verifyLinearity` to check
  use counts, positional correspondence, and complete registers at function and
  region boundaries.

Define each physical site once with `qco.static` in the entry block of the
`mqt.entry_point` function. Pass that qubit as an argument when a helper needs
it. This also applies to MLIR modules supplied to `--run-pipeline`.

A QC reference buffer can group qubits that already exist. Its QCO counterpart
is `qtensor.from_elements`. After placement, the buffer holds references to
physical sites. You can discard this buffer with slots still extracted. The
physical qubits remain available. During
[gate-set synthesis](target_compilation.md#gate-set-synthesis), the register can
own individually allocated program qubits, including idle qubits. A program can
prepare these qubits before assembling the register. Deallocating the complete
register releases each owned qubit once.

Indices must be in bounds. Distinct runtime indices used together must select
non-overlapping resources; extraction and reinsertion indices must select the
same slot. Bounds and non-overlap are program preconditions. QCO-to-QC proves
restoration from identical SSA values, equal constants, or arithmetic equality
supported by MLIR value-bounds analysis; unproved restoration fails before
rewriting. Other conversions diagnose known violations and unsupported IR
shapes, but do not prove arbitrary index relationships or insert runtime checks.
Type checking and use counts alone do not establish these index relationships.

Slot identity refers to the underlying register and index. A view or slice may
renumber those indices; it does not change the qubits they denote. Overlapping
views may be used sequentially, but their overlapping resources cannot be
separate quantum operands of one operation. Each conversion documents which view
representations it accepts.

For example, this helper borrows one qubit. The caller restores it before
passing the complete register to the next loop iteration:

```mlir
func.func private @flip(%q: !qco.qubit) -> !qco.qubit {
  %out = qco.x %q : !qco.qubit
  return %out : !qco.qubit
}
func.func @main() attributes {mqt.entry_point} {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %reg = qtensor.alloc(%two) : tensor<2x!qco.qubit>
  %out = scf.for %i = %zero to %two step %one
      iter_args(%current = %reg) -> (tensor<2x!qco.qubit>) {
    %rest, %q = qtensor.extract %current[%i] : tensor<2x!qco.qubit>
    %flipped = func.call @flip(%q) : (!qco.qubit) -> !qco.qubit
    %full = qtensor.insert %flipped into %rest[%i] : tensor<2x!qco.qubit>
    scf.yield %full : tensor<2x!qco.qubit>
  }
  qtensor.dealloc %out : tensor<2x!qco.qubit>
  return
}
```

Calling a whole-register helper with `%rest` before reinsertion is invalid: that
argument still has an extracted slot. Yielding `%rest` and `%flipped` as
separate loop-carried values also violates these rules. Keep `%rest` in the
caller while a scalar helper processes `%q`, then restore `%full` before a
whole-register call or loop yield.

QC represents the same loop with `memref.load` and an in-place scalar helper; no
write-back is needed. A loaded QC reference remains valid across later gates,
helper calls, and identity stores because its register slot is stable. Round
trips preserve program behavior, not the number or placement of loads.

```{toctree}
:maxdepth: 2

MQT
QC
QCO
QTensor
CBit
Transforms
Conversions
```
