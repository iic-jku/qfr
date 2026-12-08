# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the MLIR compiler Python bindings."""

from __future__ import annotations

import json
import re
import sys
from functools import partial
from itertools import starmap
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import assert_type

import numpy as np
import pytest
import qiskit
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3
from qiskit.circuit import Gate, library
from qiskit.quantum_info import DensityMatrix, Operator
from qiskit_support import supports_qiskit_translation

from mqt.core.mlir import (
    CompilationOptions,
    CompiledProgram,
    CompilerTarget,
    IQMJSONProgram,
    JeffProgram,
    MappingOptions,
    OpenQASMProgram,
    OutputFormat,
    PayloadEncoding,
    PayloadFormat,
    PayloadSpecification,
    ProgramCapability,
    ProgramConstraint,
    QCOProgram,
    QCProgram,
    QIRProfile,
    QIRProgram,
    TargetEnvironment,
    build_functionality,
    compile_program,
    sample,
    serialize_program,
    simulate,
    submit_program,
)
from mqt.core.qdmi import Device, ProgramFormat, open_ddsim_device

requires_qiskit_translation = pytest.mark.skipif(
    not supports_qiskit_translation(),
    reason=f"no Qiskit translation is registered for {qiskit.__version__}",
)


MLIR_STRING = r"""module {
  func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() : memref<2x!qc.qubit>
    %q = memref.load %alloc[%c0] : memref<2x!qc.qubit>
    qc.h %q : !qc.qubit
    %q_0 = memref.load %alloc[%c1] : memref<2x!qc.qubit>
    qc.ctrl(%q) targets (%q_3 = %q_0) {
      qc.x %q_3 : !qc.qubit
      qc.yield
    } : {!qc.qubit}, {!qc.qubit}
    %alloc_1 = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
    %b = qc.measure %q : !qc.qubit -> i1
    cbit.store %b, %alloc_1[%c0] : !cbit.reg<2>
    %b_2 = qc.measure %q_0 : !qc.qubit -> i1
    cbit.store %b_2, %alloc_1[%c1] : !cbit.reg<2>
    memref.dealloc %alloc : memref<2x!qc.qubit>
    return %alloc_1 : !cbit.reg<2>
  }
}
"""

QASM_STRING = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
bit[2] c = measure q;
"""


def test_mlir_parser_details_reach_python(capfd: pytest.CaptureFixture[str]) -> None:
    """Capture parser details before a program and its context exist."""
    with pytest.raises(RuntimeError, match="custom op 'not'") as error:
        QCProgram.from_mlir_str("not an MLIR module")
    assert ":1:1" in str(error.value)
    assert not capfd.readouterr().err


def test_quake_import(tmp_path: Path) -> None:
    """Import Quake assembly from either Python input representation."""
    source = """module {
      func.func @kernel(%unused: f64) attributes {"cudaq-entrypoint"} {
        %q = "quake.alloca"() : () -> !quake.ref
        "quake.x"(%q) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
        %m = "quake.mz"(%q) : (!quake.ref) -> !cc.measure_handle
        "quake.dealloc"(%q) : (!quake.ref) -> ()
        return
      }
    }"""
    program = QCProgram.from_quake(source)
    assert QCProgram.from_quake(source.encode()).ir == program.ir
    assert sample(program, shots=1) == {"1": 1}
    # A complete bytecode header with an empty producer string and no sections.
    with pytest.raises(RuntimeError, match="in bytecode version 4"):
        QCProgram.from_quake(b"ML\xefR\x09\x00")
    path = tmp_path / "kernel.qke"
    path.write_text(source, encoding="utf-8")
    assert sample(path, shots=1) == {"1": 1}


def test_mlir_verifier_notes_reach_python(capfd: pytest.CaptureFixture[str]) -> None:
    """Keep the operation note attached to a verifier error."""
    with pytest.raises(RuntimeError, match="operand #0") as error:
        QCProgram.from_mlir_str("""module {
          func.func @main() {
            %a = arith.constant 0.0 : f64
            %b = arith.addi %a, %a : f64
            return
          }
        }""")
    assert "note:" in str(error.value)
    assert "see current operation" in str(error.value)
    assert not capfd.readouterr().err


def _test_payload_specification() -> PayloadSpecification:
    """Return one explicit selected payload contract for target tests."""
    return PayloadSpecification(
        PayloadFormat("qir", "2.1.0", "base", PayloadEncoding.BINARY),
        [
            ProgramCapability(
                ProgramCapability.FORWARD_BRANCHING, 0, [ProgramConstraint(ProgramConstraint.MAX_NESTING_DEPTH, 8)]
            )
        ],
        optional_capabilities_known=True,
    )


def _test_target_environment(target: CompilerTarget) -> TargetEnvironment:
    """Pair a compiler target with the test payload specification.

    Returns:
        The complete target environment.
    """
    return TargetEnvironment(target, _test_payload_specification())


def test_compile_program_jeff_file() -> None:
    """Compile a ``.jeff`` file."""
    path = Path(__file__).parent.parent / "circuits" / "bell.jeff"

    result = compile_program(path)
    assert isinstance(result, JeffProgram)
    np.testing.assert_allclose(simulate(result), np.array([1, 0, 0, 1]) / np.sqrt(2), rtol=0, atol=1e-12)


@pytest.mark.parametrize("form", ["source", "path", "named_module"])
def test_compile_program_mlir_input(form: str, tmp_path: Path) -> None:
    """Compile MLIR source and files while preserving Bell-state measurements."""
    source: str | Path = MLIR_STRING
    if form != "source":
        source = tmp_path / ("module.mlir" if form == "named_module" else "program.mlir")
        source.write_text(MLIR_STRING, encoding="utf-8")

    result = compile_program(source)
    assert isinstance(result, QCProgram)
    assert set(sample(result, shots=32, seed=1)) == {"00", "11"}


def test_compile_program_qco_mlir_file(tmp_path: Path) -> None:
    """Compile a QCO ``.mlir`` file as optimized QCO."""
    source = tmp_path / "program.mlir"
    source.write_text(compile_program(MLIR_STRING, output=OutputFormat.QCO).ir, encoding="utf-8")

    result = compile_program(source)
    assert isinstance(result, QCOProgram)
    assert set(sample(result, shots=32, seed=1)) == {"00", "11"}


def test_compile_program_mlir_string_with_leading_whitespace() -> None:
    """Compile a whitespace-prefixed single-line MLIR string."""
    source = (
        " module { func.func @main() attributes {mqt.entry_point} {"
        " %0 = qc.alloc : !qc.qubit qc.dealloc %0 : !qc.qubit return } }"
    )

    result = compile_program(source)

    assert isinstance(result, QCProgram)
    assert result.ir.startswith("module")


@pytest.mark.parametrize("version_header", ["", "OPENQASM 2.0;", "OPENQASM 3.0;", "OPENQASM 3.1;"])
def test_openqasm_import_versions(version_header: str, tmp_path: Path) -> None:
    """Both OpenQASM factories accept every supported version."""
    source = f'{version_header}\ninclude "qelib1.inc"; qreg q[1]; h q[0];'
    path = tmp_path / "program.qasm"
    path.write_text(source, encoding="utf-8")

    for program in (QCProgram.from_openqasm_str(source), QCProgram.from_openqasm_file(path)):
        assert program.is_valid
        assert program.num_gates() == 1
        assert compile_program(program, output=OutputFormat.QCO).is_valid


def test_compile_program_rejects_unsupported_file(tmp_path: Path) -> None:
    """Reject an existing file with an unsupported extension."""
    path = tmp_path / "program.txt"
    path.write_text(MLIR_STRING, encoding="utf-8")

    with pytest.raises(RuntimeError, match="unsupported extension"):
        compile_program(path)


@pytest.mark.parametrize("form", ["source", "single_line", "path", "path_string"])
def test_compile_program_qasm_input(form: str, tmp_path: Path) -> None:
    """Keep OpenQASM output for source strings and files."""
    source: str | Path = QASM_STRING
    if form == "single_line":
        source = QASM_STRING.replace("\n", " ")
    elif form in {"path", "path_string"}:
        path = tmp_path / "program.qasm"
        path.write_text(QASM_STRING, encoding="utf-8")
        source = path if form == "path" else str(path)

    result = compile_program(source)
    assert isinstance(result, OpenQASMProgram)
    assert set(sample(result, shots=32, seed=1)) == {"00", "11"}


@pytest.mark.parametrize("bind_in_qco", [False, True])
def test_classical_array_input_parameters(*, bind_in_qco: bool) -> None:
    """Bind array initializers in QC or QCO before execution."""
    program = QCProgram.from_openqasm_str("""OPENQASM 3.1;
input float theta;
array[float, 2] angles = {0.0, theta};
qubit q;
for int i in [0:1] { U(angles[i], 0, 0) q; }
output bit result;
result = measure q;
""")
    bound = program.to_qco() if bind_in_qco else program
    assert bound.parameters == ["theta"]
    bound.bind_parameters({"theta": np.pi})
    assert bound.parameters == []
    assert sample(bound, shots=4, seed=42) == {"1": 4}


@pytest.mark.parametrize(
    "backend", ["openqasm", "jeff", "qir", pytest.param("qiskit", marks=requires_qiskit_translation)]
)
def test_promoted_array_exports(backend: str) -> None:
    """Preserve a copied array entry across export backends."""
    program = QCProgram.from_openqasm_str("""OPENQASM 3.0;
array[float, 2, 2] angles = {{0.0, 0.0}, {0.0, pi}};
int i = -1;
angles[0, 0] = angles[1, i];
qubit q;
U(angles[0, 0], 0, 0) q;
output bit result;
result = measure q;
""")
    program.cleanup()
    if backend == "qir":
        assert program.to_qir(QIRProfile.BASE).to_llvm_ir()
        return
    if backend == "openqasm":
        restored = program.to_openqasm3()
    elif backend == "jeff":
        restored = program.to_qco().to_jeff()
    else:
        restored = program.to_qiskit()
    assert sample(restored, shots=1, seed=42) == {"1": 1}


@requires_qiskit_translation
def test_compile_program_qiskit_quantum_circuit() -> None:
    """Compile a ``QuantumCircuit``."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(range(2), range(2))

    result = compile_program(qc)
    assert isinstance(result, QuantumCircuit)
    assert set(sample(result, shots=32, seed=1)) == {"00", "11"}


@requires_qiskit_translation
def test_compile_program_qiskit_quantum_circuit_subclass() -> None:
    """Compile a user-defined Qiskit ``QuantumCircuit`` subclass."""

    class CustomQuantumCircuit(QuantumCircuit):
        """A user-defined circuit type."""

    qc = CustomQuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(range(2), range(2))

    result = compile_program(qc)

    assert isinstance(result, QuantumCircuit)
    assert set(sample(result, shots=32, seed=1)) == {"00", "11"}


def test_jeff_program_round_trip(tmp_path: Path) -> None:
    """Store and load a ``JeffProgram`` through bytes and a file."""
    path = tmp_path / "program.jeff"
    result = compile_program(QASM_STRING, output=OutputFormat.JEFF)
    assert isinstance(result, JeffProgram)

    path.write_bytes(result.to_bytes())
    loaded = JeffProgram.from_file(path)
    optimized = compile_program(loaded)
    assert_type(optimized, JeffProgram)
    assert isinstance(optimized, JeffProgram)
    assert not loaded.is_valid
    assert set(sample(optimized, shots=32, seed=1)) == {"00", "11"}


@pytest.mark.parametrize("buffer_type", ["view", "bytes", "bytearray", "unaligned"])
def test_jeff_segment_round_trip(buffer_type: str) -> None:
    """Import segment buffers and release them before using the program."""
    program = compile_program(QASM_STRING, output=OutputFormat.JEFF)
    segments = program.to_segment_views()
    assert all(isinstance(segment, memoryview) and segment.readonly for segment in segments)
    with pytest.raises(TypeError):
        segments[0][0] = 0

    buffers: list[bytes | bytearray | memoryview]
    if buffer_type == "bytes":
        buffers = [bytes(segment) for segment in segments]
    elif buffer_type == "bytearray":
        buffers = [bytearray(segment) for segment in segments]
    elif buffer_type == "unaligned":
        buffers = [memoryview(bytearray(b"\0" + bytes(segment)))[1:] for segment in segments]
    else:
        buffers = [memoryview(segment) for segment in segments]
    del program, segments

    restored = JeffProgram.from_segments(buffers)
    while buffers:
        buffer = buffers.pop()
        if isinstance(buffer, bytearray) or (isinstance(buffer, memoryview) and not buffer.readonly):
            buffer[:] = b"\0" * len(buffer)
        if isinstance(buffer, memoryview):
            buffer.release()
        del buffer
    assert set(sample(restored, shots=32, seed=1)) == {"00", "11"}


def test_jeff_multiple_segments() -> None:
    """Preserve a program whose encoding spans multiple segments."""
    source = 'OPENQASM 3.0; include "stdgates.inc"; qubit q;\n' + "x q;\n" * 1200
    program = QCProgram.from_openqasm_str(source).to_qco().to_jeff()
    segments = program.to_segment_views()
    assert len(segments) > 1
    restored = JeffProgram.from_segments(segments).to_qco()
    assert restored.num_gates() == 1200


@pytest.mark.parametrize(
    "segments",
    [
        [],
        [b"short"],
        [memoryview(b"\0" * 16)[::2]],
        [memoryview(np.zeros(8, dtype=np.uint64))],
        [memoryview(np.zeros((2, 4), dtype=np.uint8))],
    ],
)
def test_jeff_rejects_invalid_segments(segments: list[bytes | memoryview]) -> None:
    """Reject empty segment lists, partial words, and invalid buffer layouts."""
    with pytest.raises((TypeError, ValueError)):
        JeffProgram.from_segments(segments)


@pytest.mark.parametrize("segment", [b"\xff" * 8, b"\0" * 8])
def test_jeff_rejects_invalid_segment_message(segment: bytes) -> None:
    """Translate an invalid Cap'n Proto root into a Python exception."""
    with pytest.raises(RuntimeError):
        JeffProgram.from_segments([segment])


@pytest.mark.parametrize("method", ["to_segment_views", "to_bytes"])
def test_jeff_serialization_rejects_invalid_metadata(method: str) -> None:
    """Raise on malformed metadata instead of returning a partial message."""
    program = QCOProgram.from_mlir_str("""
        module {
          func.func @main(%theta: f64 {jeff.metadata = [
            {name = "mqt.input_name", value = array<i8: 0>}
          ]}) attributes {mqt.entry_point} {
            return
          }
        }
    """).to_jeff()
    with pytest.raises(RuntimeError, match="Metadata payload size must be a multiple"):
        getattr(program, method)()


@pytest.mark.parametrize("method", ["to_segment_views", "to_bytes"])
def test_consumed_jeff_serialization_raises(method: str) -> None:
    """Reject serialization after consuming the program."""
    program = QCProgram.from_openqasm_str(QASM_STRING).to_qco().to_jeff()
    program.to_qco()
    with pytest.raises(RuntimeError, match="already been consumed"):
        getattr(program, method)()


def test_compile_program_jeff_input_runs_from_qco(tmp_path: Path) -> None:
    """Compile a serialized jeff program through the QCO pipeline entry point."""
    path = tmp_path / "program.jeff"
    compile_program(QASM_STRING, output=OutputFormat.JEFF).write(path)

    result = compile_program(path, output=OutputFormat.QCO)

    assert isinstance(result, QCOProgram)
    assert "qco." in result.ir


def test_program_conversions_are_composable() -> None:
    """Compose frontend, cleanup, conversion, and optimization stages."""
    source = QCProgram.from_openqasm_str(QASM_STRING)
    qco = source.to_qco(copy=True)
    assert source.is_valid
    assert isinstance(qco, QCOProgram)

    qco.cleanup()
    qco.merge_single_qubit_rotation_gates()
    optimized = compile_program(qco, copy=True)
    assert_type(optimized, QCOProgram)
    assert isinstance(optimized, QCOProgram)
    assert qco.is_valid
    result = optimized.to_qc()
    assert not optimized.is_valid
    result.cleanup()
    assert set(sample(result, shots=32, seed=1)) == {"00", "11"}


def test_openqasm_program_direct_and_pipeline_output(tmp_path: Path) -> None:
    """Emit OpenQASM directly from QC and through the optimized pipeline."""
    source = QCProgram.from_openqasm_str(QASM_STRING)
    preserved = source.to_openqasm3(copy=True)
    assert source.is_valid
    direct = source.to_openqasm3()

    assert isinstance(direct, OpenQASMProgram)
    assert not source.is_valid
    assert direct.source == preserved.source
    assert direct.source.startswith("OPENQASM 3;")
    assert str(direct) == direct.source

    path = tmp_path / "program.qasm"
    direct.write(path)
    assert path.read_text(encoding="utf-8") == direct.source
    with pytest.raises(RuntimeError, match="failed to open OpenQASM output file"):
        direct.write(tmp_path / "missing" / "output.qasm")
    assert set(sample(path, shots=32, seed=1)) == {"00", "11"}

    optimized = compile_program(direct)
    assert_type(optimized, OpenQASMProgram)
    assert isinstance(optimized, OpenQASMProgram)
    assert "bit[2] c;" in optimized.source
    assert "output " not in optimized.source
    assert set(sample(optimized, shots=32, seed=1)) == {"00", "11"}

    imported = compile_program(direct, output=OutputFormat.QC_IMPORT)
    assert isinstance(imported, QCProgram)
    assert set(sample(imported, shots=32, seed=1)) == {"00", "11"}

    compiled = compile_program(direct, output=OutputFormat.QIR_ADAPTIVE)
    assert isinstance(compiled, QIRProgram)
    assert compiled.operation_counts()["llvm.func"] >= 1


@pytest.mark.parametrize("frontend", ["openqasm", "qiskit", "native"])
def test_iqm_json_program(frontend: str, tmp_path: Path) -> None:
    """Preserve the PRX/CZ unitary and permuted readout across both frontends."""
    circuit = QuantumCircuit(QuantumRegister(2, "q"), ClassicalRegister(1, "a"), ClassicalRegister(1, "a_0"))
    circuit.r(0.731, -0.419, 0)
    circuit.r(-1.173, 0.627, 1)
    circuit.cz(0, 1)
    circuit.r(1.097, 0.283, 0)
    circuit.r(-0.461, -0.937, 1)
    expected = Operator(circuit)
    circuit.measure([0, 1], [1, 0])
    if frontend in {"qiskit", "native"}:
        if not supports_qiskit_translation():
            pytest.skip("Qiskit version has no compiler translation adapter")
        source = circuit
    else:
        source = qasm3.dumps(circuit)
    target = CompilerTarget.from_device_id("mqt.sc.iqm.garnet")
    if frontend == "native":
        circuit.global_phase = 0.137
        direct = QCProgram.from_qiskit(circuit, native=True).to_iqm_json(target)
    else:
        direct = compile_program(source, target=target, output=OutputFormat.IQM_JSON)
    assert_type(direct, IQMJSONProgram)
    assert isinstance(direct, IQMJSONProgram)
    assert str(direct) == direct.source
    path = tmp_path / "circuit.json"
    direct.write(path)
    assert json.loads(path.read_text()) == json.loads(direct.source)

    instructions = json.loads(direct.source)["instructions"]
    measurements = instructions[-2:]
    assert [instruction["name"] for instruction in measurements] == ["measure", "measure"]
    assert [instruction["args"]["key"] for instruction in measurements] == ["a_1_0_0", "a_0_1_1_0"]
    # a[0] holds q[1], so reverse the readout locus to recover logical order.
    qubits = [instruction["locus"][0] for instruction in reversed(measurements)]
    assert len(set(qubits)) == 2
    assert set(qubits) <= {site.name for site in target.sites}
    unitary = np.eye(4, dtype=complex)
    for instruction in instructions[:-2]:
        if instruction["name"] == "prx":
            angle, phase = instruction["args"]["angle"], instruction["args"]["phase"]
            rotation = np.array([
                [np.cos(angle / 2), -1j * np.exp(-1j * phase) * np.sin(angle / 2)],
                [-1j * np.exp(1j * phase) * np.sin(angle / 2), np.cos(angle / 2)],
            ])
            index = qubits.index(instruction["locus"][0])
            gate = np.kron(np.eye(2), rotation) if index == 0 else np.kron(rotation, np.eye(2))
        else:
            assert instruction["name"] == "cz"
            assert set(instruction["locus"]) == set(qubits)
            gate = np.diag([1, 1, 1, -1])
        unitary = gate @ unitary
    assert Operator(unitary).equiv(expected)
    if frontend == "native":
        np.testing.assert_allclose(unitary, expected.data, atol=1e-12)


@pytest.mark.parametrize(
    "gate",
    [
        library.SXdgGate(),
        library.RGate(0.1, 0.2),
        library.U2Gate(0.2, 0.3),
        library.UGate(0.1, 0.2, 0.3),
        library.iSwapGate(),
        library.DCXGate(),
        library.ECRGate(),
        library.RXXGate(0.1),
        library.RYYGate(0.2),
        library.RZXGate(0.3),
        library.RZZGate(0.4),
        library.XXPlusYYGate(0.5, 0.6),
        library.XXMinusYYGate(0.7, 0.8),
        library.RCCXGate(),
    ],
)
@requires_qiskit_translation
def test_openqasm_helper_gate_matrix(gate: Gate) -> None:
    """Preserve global phase and output-free compilation through OpenQASM."""
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, range(gate.num_qubits))

    source = QCProgram.from_qiskit(circuit).to_openqasm3().source
    assert "output " not in source
    program = QCProgram.from_openqasm_str(source)
    round_tripped = program.to_qiskit(copy=True)

    assert round_tripped.num_clbits == 0
    assert np.allclose(Operator(round_tripped).data, Operator(circuit).data)
    assert compile_program(program, output=OutputFormat.QIR_BASE).is_valid


def test_compile_program_convert_to_qir() -> None:
    """Compile with the QIR Base Profile output format."""
    result = compile_program(QASM_STRING, output=OutputFormat.QIR_BASE)

    assert isinstance(result, QIRProgram)
    llvm_ir = result.to_llvm_ir(copy=True)
    assert result.is_valid
    assert "; ModuleID" in llvm_ir
    assert "@__quantum__qis__h__body" in llvm_ir
    bitcode = result.to_bitcode()
    assert not result.is_valid
    assert bitcode.startswith(b"BC\xc0\xde")


def test_qir_base_rejects_feedback_before_serialization() -> None:
    """Fail during conversion instead of returning an unserializable QIR program."""
    source = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
bit flag = measure q[0];
if (flag) { x q[1]; }
bit answer = measure q[1];
"""
    with pytest.raises(RuntimeError, match=r"scf\.if"):
        compile_program(source, output=OutputFormat.QIR_BASE)


def test_qir_program_writes_bitcode(tmp_path: Path) -> None:
    """Write generated LLVM bitcode to a file."""
    result = compile_program(QASM_STRING, output=OutputFormat.QIR_BASE)
    path = tmp_path / "program.bc"

    bitcode = result.to_bitcode(copy=True)
    assert result.is_valid
    result.write_bitcode(path)

    assert not result.is_valid
    assert path.read_bytes() == bitcode


def test_qir_write_failure_consumes_unless_copied(tmp_path: Path) -> None:
    """Failed writes preserve only an explicitly copied source."""
    result = compile_program(QASM_STRING, output=OutputFormat.QIR_BASE)
    path = tmp_path / "missing" / "program.bc"
    with pytest.raises(RuntimeError, match="failed to open bitcode output file"):
        result.write_bitcode(path, copy=True)
    assert result.is_valid
    with pytest.raises(RuntimeError, match="failed to open bitcode output file"):
        result.write_bitcode(path)
    assert not result.is_valid


def test_compile_program_output_format_convert_to_qir() -> None:
    """Lower a QC program directly to the QIR Adaptive Profile."""
    result = QCProgram.from_openqasm_str(QASM_STRING).to_qir(QIRProfile.ADAPTIVE)

    assert isinstance(result, QIRProgram)
    assert result.profile == QIRProfile.ADAPTIVE
    assert "@__quantum__qis__h__body" in result.to_llvm_ir()
    assert not result.is_valid


def test_compile_program_qc_import_output() -> None:
    """Expose QC directly after the frontend translation."""
    result = compile_program(QASM_STRING, output=OutputFormat.QC_IMPORT)

    assert isinstance(result, QCProgram)
    assert "qc.h" in result.ir


def test_compile_program_exposes_raw_and_optimized_qco() -> None:
    """Expose QCO before and after the configured optimization pipeline."""
    qasm = QASM_STRING.replace("h q[0];", "rz(1.0) q[0];\nrx(1.0) q[0];")

    raw = compile_program(qasm, output=OutputFormat.QCO)
    optimized = compile_program(qasm, output=OutputFormat.QCO_OPTIMIZED)

    assert isinstance(raw, QCOProgram)
    assert isinstance(optimized, QCOProgram)
    assert raw.ir != optimized.ir


@requires_qiskit_translation
@pytest.mark.parametrize("method", ["compile_for_target", "synthesize_for_target"])
def test_mc_borrow_ancillas_target_round_trip(method: str) -> None:
    """Borrow an entangled ancilla qubit in both target pipelines."""
    source = QuantumCircuit(7)
    source.h(range(5))
    source.ry(0.43, 5)
    source.cx(0, 6)
    source.append(library.XGate().control(5, annotated=False), range(6))
    source.rz(0.29, 3)
    expected = Operator(source).data[:, :64]
    source.measure_all()
    target = CompilerTarget(
        7,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("u", 1, 3),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("measure", 1, 0),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    getattr(program, method)(_test_target_environment(target), options=CompilationOptions(seed=7))
    result = program.to_qiskit(target=target)
    assert result.num_qubits == 7
    assert result.count_ops()["measure"] == 7
    assert result.count_ops()["cz"] <= 57  # 56 for the borrowed plan and one to entangle the ancilla.
    result.remove_final_measurements()
    actual = Operator(result).data[:, :64]
    phase = np.vdot(expected.ravel(), actual.ravel()) / 64
    np.testing.assert_allclose(actual, phase * expected, atol=1e-10)
    assert abs(abs(phase) - 1) < 1e-10


@requires_qiskit_translation
def test_mc_borrow_ancillas_wide_measured_roundtrip() -> None:
    """Export a measured HP24 fallback through target synthesis."""
    width = 24
    source = QuantumCircuit(width)
    source.h(0)
    source.ry(0.31, width - 1)
    source.append(library.XGate().control(width - 1, annotated=False), range(width - 1, -1, -1))
    source.rz(-0.27, 0)
    source.measure_all()
    target = CompilerTarget(
        width,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("u", 1, 3),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("measure", 1, 0),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.synthesize_for_target(_test_target_environment(target), options=CompilationOptions(seed=7))
    result = program.to_qiskit(target=target)
    assert result.num_qubits == width
    assert result.count_ops()["measure"] == width
    assert result.count_ops()["cz"] > 0


@pytest.mark.parametrize(
    ("method", "all_to_all"),
    [("compile_for_target", False), ("compile_for_target", True), ("synthesize_for_target", True)],
)
@pytest.mark.parametrize("control", ["trials", "placement_ranking"])
def test_mapping_options_reject_invalid_controls(method: str, control: str, *, all_to_all: bool) -> None:
    """Reject invalid public mapping controls before rewriting the input."""
    target = CompilerTarget(
        2,
        connectivity=(
            CompilerTarget.Connectivity.all_to_all() if all_to_all else CompilerTarget.Connectivity([(0, 1)])
        ),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program = QCProgram.from_openqasm_str(QASM_STRING).to_qco()

    mapping = MappingOptions(trials=0) if control == "trials" else MappingOptions(placement_ranking="unknown")
    message = (
        "mapping trials must be greater than zero"
        if control == "trials"
        else "placement ranking must be none, direct, or patterns"
    )
    with pytest.raises(RuntimeError, match=message):
        getattr(program, method)(_test_target_environment(target), options=CompilationOptions(seed=7, mapping=mapping))


def test_explicit_mapping_options_reach_target_compilation() -> None:
    """Construct nondefault mapping controls and execute the routed program."""
    source = """OPENQASM 3.1;
include "stdgates.inc";
qubit[4] q;
bit[4] out;
x q[0]; cx q[0], q[3]; cx q[1], q[2];
cx q[0], q[2]; cx q[1], q[3];
out = measure q;
"""
    target = CompilerTarget(
        4,
        connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2), (2, 3)]),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("u", 1, 3),
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability(
                "cz",
                2,
                0,
                [
                    CompilerTarget.SiteTuple([a, b], fidelity=fidelity)
                    for a, b, fidelity in [
                        (0, 1, 0.8),
                        (1, 0, 0.8),
                        (1, 2, 0.9),
                        (2, 1, 0.9),
                        (2, 3, 0.99),
                        (3, 2, 0.99),
                    ]
                ],
            ),
        ]),
    )
    options = CompilationOptions(
        seed=7,
        mapping=MappingOptions(
            trials=3, iterations=2, lookahead=5, search_memory_limit=1024, placement_ranking="patterns"
        ),
    )
    program = QCProgram.from_openqasm_str(source).to_qco()
    program.compile_for_target(_test_target_environment(target), options=options)
    assert sample(program, shots=1) == {"1101": 1}
    assert options.seed == 7
    assert options.mapping.trials == 3
    assert options.mapping.iterations == 2
    assert options.mapping.lookahead == 5
    assert options.mapping.search_memory_limit == 1024
    assert options.mapping.placement_ranking == "patterns"


@pytest.mark.parametrize("output_kind", ["typed", "default", "device", "submit"])
def test_compilation_entry_points_forward_mapping_options(output_kind: str, capfd: pytest.CaptureFixture[str]) -> None:
    """Keep mapping controls effective through every public target entry point."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity([(0, 1)]),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    mapping = MappingOptions(trials=0)
    options = CompilationOptions(mapping=mapping)
    if output_kind in {"submit", "device"}:
        device = open_ddsim_device(2)
        compile_call = partial(
            submit_program if output_kind == "submit" else compile_program, QASM_STRING, target=device, options=options
        )
    elif output_kind == "typed":
        compile_call = partial(
            compile_program, QASM_STRING, target=target, output=OutputFormat.QIR_BASE, options=options
        )
    else:
        compile_call = partial(compile_program, QASM_STRING, target=target, options=options)
    error_type = RuntimeError if output_kind in {"typed", "default"} else ValueError
    with pytest.raises(error_type, match="mapping trials must be greater than zero"):
        compile_call()
    assert not capfd.readouterr().err


def test_payload_compilation_preserves_error_category_and_details(capfd: pytest.CaptureFixture[str]) -> None:
    """Reject unsupported payload input with its compiler diagnostic intact."""
    source = """OPENQASM 3.0;
include "stdgates.inc";
qubit q;
h q;
bit result = measure q;
while (result) {
  x q;
  result = measure q;
}
"""
    program = QCProgram.from_openqasm_str(source)
    device = open_ddsim_device(1)
    with pytest.raises(ValueError, match=r"scf\.while") as error:
        submit_program(program, target=device, program_format=ProgramFormat.QIR_BASE_MODULE)
    assert "see current operation" in str(error.value)
    assert "<input>" in str(error.value)
    assert not capfd.readouterr().err


@pytest.mark.parametrize("shots", [1, 512])
def test_qco_sampling_preserves_worker_diagnostics(shots: int, capfd: pytest.CaptureFixture[str]) -> None:
    """Sampling failures retain their category and detail across workers."""
    program = QCOProgram.from_mlir_str("""module {
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.static 0 : !qco.qubit
        %r = func.call @helper(%q) : (!qco.qubit) -> !qco.qubit
        qco.sink %r : !qco.qubit
        return
      }
      func.func private @helper(%q: !qco.qubit) -> !qco.qubit {
        %r = qco.reset %q : !qco.qubit
        %zero = arith.constant 0 : i8
        %invalid = arith.divui %zero, %zero : i8
        return %r : !qco.qubit
      }
    }""")
    with pytest.raises(ValueError, match="division by zero"):
        program.sample(shots=shots, seed=1)
    assert not capfd.readouterr().err


@requires_qiskit_translation
def test_empty_compiled_program_round_trips_through_mlir() -> None:
    """Reload empty compiled IR through both typed program APIs."""
    circuit = QuantumCircuit(0)
    program = QCProgram.from_qiskit(circuit).to_qco()
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program.compile_for_target(_test_target_environment(target))
    assert "qco." not in program.ir
    assert "func.func @main() attributes" in program.ir

    qc = QCOProgram.from_mlir_str(program.ir).to_qc()
    assert "func.func @main() attributes" in qc.ir
    restored = QCProgram.from_mlir_str(qc.ir).to_qiskit()

    # The attached target supplies its single qubit.
    assert restored.num_qubits == 1
    assert restored.num_clbits == 0
    assert Operator(restored) == Operator(QuantumCircuit(1))


@pytest.fixture(scope="module")
def garnet_target() -> CompilerTarget:
    """Snapshot the bundled IQM Garnet device.

    Returns:
        The detached compiler target.
    """
    return CompilerTarget.from_device_id("mqt.sc.iqm.garnet")


def test_compile_program_for_qdmi_target(garnet_target: CompilerTarget) -> None:
    """Compile through the canonical target pipeline for a QDMI device."""
    result = compile_program(QASM_STRING, target=garnet_target, output=OutputFormat.QIR_BASE)

    assert isinstance(result, QIRProgram)
    assert result.profile == QIRProfile.BASE

    mapped = compile_program(QASM_STRING, output=OutputFormat.QCO)
    assert isinstance(mapped, QCOProgram)
    mapped.compile_for_target(_test_target_environment(garnet_target))
    static_sites = {int(site) for site in re.findall(r"qco\.static (\d+)", mapped.ir)}
    assert len(static_sites) == 2
    assert static_sites <= {site.id for site in garnet_target.sites}
    assert "qco.r(" in mapped.ir
    assert "qco.ctrl" in mapped.ir
    assert "qco.z " in mapped.ir
    assert mapped.ir.count("qco.measure") == 2
    assert "qco.rx" not in mapped.ir
    assert "qco.ry" not in mapped.ir


def test_compile_and_serialize_with_device_environment(tmp_path: Path) -> None:
    """Reuse one selected payload for compilation, serialization, and execution."""
    device = open_ddsim_device(2)
    environment = TargetEnvironment.from_device(device, program_format=ProgramFormat.QASM3)
    profile = tmp_path / "compile.json"
    options = CompilationOptions(trace_file=profile)

    def traced_passes() -> int:
        events = json.loads(profile.read_text())
        profile.unlink()
        return sum(event["name"] == "pass-execution" and event["ph"] == "B" for event in events)

    native = compile_program(QASM_STRING, target=environment, output=OutputFormat.QC, options=options)
    native_passes = traced_passes()
    compiled = compile_program(QASM_STRING, target=environment, options=options)
    # The trace also covers payload serialization.
    assert traced_passes() > native_passes > 0
    source_job = submit_program(QASM_STRING, target=device, num_shots=8, options=options)
    assert source_job.wait()
    assert sum(source_job.get_counts().values()) == 8
    assert traced_passes() > native_passes
    assert_type(compiled, CompiledProgram)
    assert compiled.program_format == ProgramFormat.QASM3
    serialized = serialize_program(native, target=environment)
    assert serialized.program_format == ProgramFormat.QASM3
    for program in (compiled, serialized):
        job = submit_program(program, target=device, num_shots=8)
        assert job.wait()
        assert sum(job.get_counts().values()) == 8

    restricted = TargetEnvironment(environment.target, PayloadSpecification(environment.payload_specification.format))
    restricted_program = compile_program(QASM_STRING, target=restricted)
    assert isinstance(restricted_program, CompiledProgram)
    job = submit_program(restricted_program, target=device, num_shots=8)
    assert job.wait()
    assert sum(job.get_counts().values()) == 8


def test_explicit_output_preserves_environment_payload_version() -> None:
    """The receiver's version constraint applies to explicit and implicit output."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    payload = PayloadSpecification(PayloadFormat("openqasm", ">=3.1,<4"))
    environment = TargetEnvironment(target, payload)
    compiled = compile_program(QASM_STRING, target=environment)
    explicit = compile_program(QASM_STRING, target=environment, output=OutputFormat.OPENQASM3)
    assert isinstance(compiled, CompiledProgram)
    assert isinstance(compiled.payload, str)
    assert compiled.payload.startswith("OPENQASM 3.1;")
    assert explicit.source.startswith("OPENQASM 3.1;")
    qc = compile_program(QASM_STRING, target=environment, output=OutputFormat.QC)
    assert qc.to_openqasm3().source.startswith("OPENQASM 3.1;")


@pytest.mark.parametrize("output", [OutputFormat.QC_IMPORT, OutputFormat.QCO])
def test_compile_program_rejects_early_target_output_without_consuming_input(output: OutputFormat) -> None:
    """Reject stages before target compilation without consuming typed input."""
    program = compile_program(QASM_STRING, output=OutputFormat.QCO)
    assert isinstance(program, QCOProgram)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    with pytest.raises(ValueError, match="target"):
        compile_program(program, target=target, output=output)

    assert program.is_valid


def test_qco_program_compiles_for_direct_sparse_target() -> None:
    """Expose direct target construction and typed QCO compilation."""
    target = CompilerTarget(
        "sparse target",
        [CompilerTarget.Site(10), CompilerTarget.Site(20)],
        connectivity=CompilerTarget.Connectivity([(10, 20)]),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("u", 1, 3),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("measure", 1, 0),
        ]),
    )
    assert target.name == "sparse target"
    assert [site.id for site in target.sites] == [10, 20]
    assert target.couplings == [(10, 20)]
    assert target.synthesis_basis is not None
    assert target.synthesis_basis.single_qubit == CompilerTarget.SingleQubitBasis.U
    assert target.synthesis_basis.entangler is not None
    assert target.synthesis_basis.entangler.gate == CompilerTarget.GateKind.CZ
    assert not target.synthesis_basis.entangler.parameterized

    qco = compile_program(QASM_STRING, output=OutputFormat.QCO)
    assert isinstance(qco, QCOProgram)

    qco.compile_for_target(_test_target_environment(target))

    assert {int(site) for site in re.findall(r"qco\.static (\d+)", qco.ir)} == {10, 20}
    assert "qco.u(" in qco.ir
    assert "qco.ctrl" in qco.ir
    assert "qco.z " in qco.ir
    assert qco.ir.count("qco.measure") == 2


@requires_qiskit_translation
@pytest.mark.parametrize("num_sites", [1, 2])
def test_target_compiles_single_qubit_gates_without_entangler(num_sites: int) -> None:
    """Compile a non-native rotation without inventing a two-qubit capability."""
    target = CompilerTarget(
        num_sites,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("sx", 1, 0),
            CompilerTarget.OperationCapability("x", 1, 0),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    assert target.synthesis_basis is not None
    assert target.synthesis_basis.single_qubit == CompilerTarget.SingleQubitBasis.ZSXX
    assert target.synthesis_basis.entangler is None
    source = QuantumCircuit(num_sites)
    for site in range(num_sites):
        source.ry(0.123, site)
    program = QCProgram.from_qiskit(source).to_qco()

    program.compile_for_target(_test_target_environment(target))

    assert program.is_valid
    result = program.to_qiskit(target=target)
    assert set(result.count_ops()) <= {"sx", "x", "rz"}
    assert np.allclose(Operator(result).data, Operator(source).data)


@pytest.mark.parametrize("arity", [1, CompilerTarget.OperationArity.fixed(1)])
def test_fixed_parameter_target_capability(arity: int | CompilerTarget.OperationArity) -> None:
    """Fixed target values survive bindings and restrict support queries."""
    gate = CompilerTarget.OperationCapability("rx", arity, 1, fixed_parameters=[np.pi / 2])
    assert gate.fixed_parameters == [np.pi / 2]
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            gate,
            CompilerTarget.OperationCapability("rz", 1, 1),
        ]),
    )
    assert target.synthesis_basis is not None
    assert target.synthesis_basis.single_qubit == CompilerTarget.SingleQubitBasis.ZSXX
    assert not target.supports_operation("rx", 1, 1)
    assert target.supports_operation("rx", 1, parameters=[np.pi / 2], sites=[0])
    assert not target.supports_operation("rx", 1, parameters=[np.pi])
    assert not target.supports_operation("rx", 1, parameters=[None])
    assert target.supports_operation("rz", 1, parameters=[None])
    with pytest.raises(ValueError, match="parameter count"):
        CompilerTarget.OperationCapability("rx", arity, 1, fixed_parameters=[0.0, None])
    with pytest.raises(ValueError, match="finite"):
        CompilerTarget.OperationCapability("rx", arity, 1, fixed_parameters=[np.inf])


@requires_qiskit_translation
@pytest.mark.parametrize(
    ("theta", "gate", "quarter_turn_angle", "rotation"),
    [
        (0.47, "u", np.pi / 2, "rx"),
        ("symbolic", "rx", -np.pi / 2, "rx"),
        (0.0, "p", -np.pi / 2, "ry"),
        ("symbolic", "u", np.pi / 2, "ry"),
        (np.pi, "rx", np.pi / 2, "r"),
        ("symbolic", "p", -np.pi / 2, "r"),
    ],
)
def test_fixed_rotation_compilation_preserves_phase(
    theta: float | str, gate: str, quarter_turn_angle: float, rotation: str
) -> None:
    """Use fixed RX, RY, and R quarter turns with exact phase."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability(
                rotation,
                1,
                2 if rotation == "r" else 1,
                fixed_parameters=[quarter_turn_angle, None] if rotation == "r" else [quarter_turn_angle],
            ),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    parameter = qiskit.circuit.Parameter("theta") if isinstance(theta, str) else theta
    source = QuantumCircuit(2, global_phase=0.19)
    if gate == "u":
        source.u(parameter, 0.32, -0.17, 0)
    else:
        getattr(source, gate)(parameter, 0)
    program = QCProgram.from_qiskit(source).to_qco()
    program.compile_for_target(_test_target_environment(target))
    result = program.to_qiskit()
    assert set(result.count_ops()) <= {rotation, "rz"}
    assert all(
        item.operation.params[0] == quarter_turn_angle for item in result.data if item.operation.name == rotation
    )
    values = [-0.6, 0.0, np.pi / 2, np.pi] if isinstance(parameter, qiskit.circuit.Parameter) else [0.0]
    for value in values:
        bindings = {parameter: value} if isinstance(parameter, qiskit.circuit.Parameter) else {}
        assert np.allclose(
            Operator(result.assign_parameters(bindings)).data,
            Operator(source.assign_parameters(bindings)).data,
        )


@requires_qiskit_translation
@pytest.mark.parametrize("shape", ["sum", "cancel", "partial_cancel", "cross_cancel", "after_synthesis"])
def test_fixed_rx_gate_merges_symbolic_rz(shape: str) -> None:
    """Merge the unrestricted axis without changing fixed RX gates or phase."""
    num_qubits = 2 if shape in {"cancel", "partial_cancel", "cross_cancel"} else 1
    target = CompilerTarget(
        num_qubits,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("rx", 1, 1, fixed_parameters=[np.pi / 2]),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    a, b = qiskit.circuit.ParameterVector("angle", 2)
    source = QuantumCircuit(num_qubits)
    if shape == "after_synthesis":
        source.rx(a, 0)
    else:
        source.rz(a, 0)
    source.rz(-a if shape == "cancel" else b, 0)
    if shape == "cancel":
        source.rz(a, 1)
    elif shape == "partial_cancel":
        source.rz(-b, 0)
        source.rz(b, 1)
    elif shape == "cross_cancel":
        source.rz(-a, 0)
        source.rz(a, 1)
    program = QCProgram.from_qiskit(source).to_qco()
    program.compile_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    assert (
        result.count_ops().get("rz", 0)
        <= {"sum": 1, "cancel": 1, "partial_cancel": 2, "cross_cancel": 2, "after_synthesis": 3}[shape]
    )
    assert all(item.operation.params == [np.pi / 2] for item in result.data if item.operation.name == "rx")
    for lhs, rhs in [(0.4, -0.1), (1e20, 1.0), (1e300, -1e300)]:
        values = {a: lhs, b: rhs}
        assert np.allclose(
            Operator(result.assign_parameters(values, strict=False)).data,
            Operator(source.assign_parameters(values, strict=False)).data,
            atol=1e-10,
            rtol=0,
        )


@requires_qiskit_translation
@pytest.mark.parametrize(("length", "method"), [(16, "synthesize_for_target"), (65, "compile_for_target")])
def test_long_symbolic_rz_run_exports_and_binds(length: int, method: str) -> None:
    """Fused rotations stay exportable, including for large input angles."""
    angles = qiskit.circuit.ParameterVector("angle", length)
    source = QuantumCircuit(2, global_phase=0.19)
    for angle in angles:
        source.rz(angle, 0)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("sx", 1, 0),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    getattr(program, method)(_test_target_environment(target))
    result = program.to_qiskit(target=target, copy=True)
    assert result.count_ops() == {"rz": 1}
    assert result.parameters == source.parameters
    reimported = QCProgram.from_qiskit(result).to_qiskit()
    assert program.to_jeff().is_valid
    for scale in [1.0, 1e20, 1e300]:
        values = dict(zip(angles, scale * np.linspace(-2.7, 3.1, length), strict=True))
        expected = Operator(source.assign_parameters(values)).data
        for circuit in [result, reimported]:
            # Bulk numeric evaluation avoids Qiskit's repeated symbolic substitution.
            bound = QuantumCircuit(2, global_phase=circuit.global_phase)
            bound.rz(circuit.data[0].operation.params[0].bind_all(values), 0)
            assert np.allclose(Operator(bound).data, expected, atol=1e-10, rtol=0)


@requires_qiskit_translation
@pytest.mark.parametrize(("gate", "basis", "sandwich"), [("rx", "u", False), ("rx", "zyz", True), ("ry", "zxz", True)])
def test_direct_pauli_lowering_preserves_runtime_angle(gate: str, basis: str, *, sandwich: bool) -> None:
    """Unrestricted rotations need no arithmetic on an unchanged angle."""
    theta = qiskit.circuit.Parameter("theta")
    source = QuantumCircuit(2, global_phase=0.19)
    if sandwich:
        source.rz(0.31, 0)
    getattr(source, gate)(theta, 0)
    if sandwich:
        source.rz(-0.17, 0)
    native = {"u": [("u", 3)], "zyz": [("rz", 1), ("ry", 1)], "zxz": [("rz", 1), ("rx", 1)]}[basis]
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            *(CompilerTarget.OperationCapability(name, 1, count) for name, count in native),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.synthesize_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    for value in [-1.2, 0.0, np.pi, 7.1, 1e20, 1e300]:
        assert np.allclose(
            Operator(result.assign_parameters({theta: value})).data,
            Operator(source.assign_parameters({theta: value})).data,
            atol=1e-10,
            rtol=0,
        )


@requires_qiskit_translation
@pytest.mark.parametrize("fuse", [False, True])
def test_symbolic_euler_preserves_large_constant_middle_angle(*, fuse: bool) -> None:
    """Constant Euler angles still need accurate reduction before phase folding."""
    phi = qiskit.circuit.Parameter("phi")
    source = QuantumCircuit(2)
    if fuse:
        source.rx(1e300, 0)
        source.rz(phi, 0)
    else:
        source.u(1e300, phi, -0.17, 0)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("u", 1, 3) if fuse else CompilerTarget.OperationCapability("ry", 1, 1),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.synthesize_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    for value in [-1.2, 0.0, np.pi]:
        assert np.allclose(
            Operator(result.assign_parameters({phi: value})).data,
            Operator(source.assign_parameters({phi: value})).data,
            atol=1e-10,
            rtol=0,
        )


@requires_qiskit_translation
@pytest.mark.parametrize(
    ("gate", "native_entangler"),
    [
        (gate, {"rxx": "ryy", "ryy": "rzx", "rzx": "rzz", "rzz": "rxx"}.get(gate, "cz"))
        for gate in ["rx", "ry", "rz", "rxx", "ryy", "rzx", "rzz", "cp", "crx", "cry", "crz"]
    ]
    + [
        ("rzz", "sqrt_iswap"),
        ("crx", "sqrt_iswap"),
        ("xx_plus_yy", "cz"),
        ("xx_minus_yy", "rzz"),
        ("xx_plus_yy", "sqrt_iswap"),
        ("xx_minus_yy", "sqrt_iswap"),
    ],
)
def test_runtime_pauli_rotations_compile_and_export(gate: str, native_entangler: str) -> None:
    """Keep structural rotation synthesis bindable across target lowering and export."""
    theta = qiskit.circuit.Parameter("theta")
    source = QuantumCircuit(2, global_phase=0.19)
    if gate in {"xx_plus_yy", "xx_minus_yy"}:
        exchange = library.XXPlusYYGate if gate == "xx_plus_yy" else library.XXMinusYYGate
        source.append(exchange(theta, 0.0), [0, 1])
    else:
        getattr(source, gate)(theta, *([0] if gate in {"rx", "ry", "rz"} else [0, 1]))
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity([(0, 1)]),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("rx", 1, 1, fixed_parameters=[-np.pi / 2]),
            CompilerTarget.OperationCapability(
                native_entangler,
                2,
                0 if native_entangler in {"cz", "sqrt_iswap"} else 1,
                site_tuples=[CompilerTarget.SiteTuple([1, 0])],
            ),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.compile_for_target(_test_target_environment(target))
    if gate == "crx" and native_entangler == "cz":
        assert program.to_jeff(copy=True).is_valid
    result = program.to_qiskit(target=target)
    assert set(result.count_ops()) <= {"rx", "rz", native_entangler}
    assert result.parameters == source.parameters
    expected_count = (
        0
        if gate in {"rx", "ry", "rz"}
        else 2
        if native_entangler in {"cz", "sqrt_iswap"} or gate in {"xx_plus_yy", "xx_minus_yy"}
        else 1
    )
    assert result.count_ops().get(native_entangler, 0) <= expected_count
    for value in [-1.2, 0.0, -np.pi / 2, np.pi / 2, np.pi, 2 * np.pi, 7.1]:
        actual = Operator.from_circuit(result.assign_parameters({theta: value})).data
        expected = Operator(source.assign_parameters({theta: value})).data
        assert np.allclose(actual, expected, atol=1e-10, rtol=0)


@requires_qiskit_translation
@pytest.mark.parametrize(
    ("shape", "entangler", "expected_entanglers"),
    [
        ("inverse", "cz", 0),
        ("sum", "rzz", 1),
        ("diagonal", "cz", 2),
        ("diagonal_reversed", "bounded_rzz", 2),
        ("cartan", "cz", 2),
        ("cartan", "ecr", 2),
        ("cartan", "iswap", 2),
        ("cartan", "bounded_rzz", 2),
        ("cartan", "rzz", 2),
        ("cartan", "sqrt_iswap", 2),
        ("reversed_axes", "sqrt_iswap", 2),
        ("reversed_axes", "cz", 2),
        ("exchange", "cz", 2),
        ("exchange", "bounded_rzz", 2),
        ("exchange", "sqrt_iswap", 2),
        ("exchange_inverse", "sqrt_iswap", 0),
        ("noncommuting", "cz", 4),
        ("barrier", "cz", 4),
    ],
)
def test_symbolic_pauli_composition_preserves_phase_and_native_cost(
    shape: str, entangler: str, expected_entanglers: int
) -> None:
    """Compose commuting generators while retaining boundaries and ordered axes."""
    a, b, c = (qiskit.circuit.Parameter(name) for name in ["a", "b", "c"])
    source = QuantumCircuit(2, global_phase=0.19)
    if shape.startswith("diagonal"):
        source.cp(a, 0, 1)
        source.crz(-b, 1 if shape.endswith("reversed") else 0, 0 if shape.endswith("reversed") else 1)
        source.rzz(c, 0, 1)
    elif shape == "cartan" and entangler == "sqrt_iswap":
        for _ in range(16):
            source.rxx(a, 0, 1)
            source.ryy(b, 0, 1)
    elif shape == "reversed_axes":
        source.rzx(a, 0, 1)
        source.rzx(b, 1, 0)
    elif shape.startswith("exchange"):
        source.append(library.XXPlusYYGate(a, 0.0), [0, 1])
        exchange = library.XXPlusYYGate(-a, 0.0) if shape == "exchange_inverse" else library.XXMinusYYGate(b, 0.0)
        source.append(exchange, [1, 0])
    elif shape == "barrier":
        source.rzz(a, 0, 1)
        source.barrier()
        source.rzz(b, 0, 1)
    else:
        source.rxx(a, 0, 1)
        if shape in {"inverse", "sum"}:
            source.rxx(-a if shape == "inverse" else b, 0, 1)
        else:
            getattr(source, "ryy" if shape == "cartan" else "rzx")(b, 0, 1)
    native = {"bounded_rzz": "rzz", "sqrt_iswap": "xx_plus_yy"}.get(entangler, entangler)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("rx", 1, 1),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability(
                native,
                2,
                0 if native in {"cz", "ecr", "iswap"} else 2 if native == "xx_plus_yy" else 1,
                fixed_parameters=[-np.pi / 2, 0.0] if native == "xx_plus_yy" else [],
                parameter_bounds=[(0, np.pi / 2)] if entangler == "bounded_rzz" else [],
            ),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.synthesize_for_target(_test_target_environment(target))
    if (shape, entangler) in {("cartan", "sqrt_iswap"), ("barrier", "cz")}:
        assert program.to_jeff(copy=True).is_valid
        assert QCProgram.from_openqasm_str(program.to_qc(copy=True).to_openqasm3().source).is_valid
    result = program.to_qiskit(target=target)
    assert result.count_ops().get(native, 0) <= expected_entanglers
    if shape == "cartan" and entangler == "rzz":
        assert sum(result.count_ops().get(gate, 0) for gate in ["rx", "rz"]) <= 12
    if entangler == "bounded_rzz":
        assert all(0 <= item.operation.params[0] <= np.pi / 2 for item in result.data if item.operation.name == native)
    for values in [
        (0.0, 0.0, 0.0),
        (0.0, np.pi / 2, 0.0),
        (0.0, 1e-15, 0.0),
        (np.pi / 2, np.pi / 2, 0.0),
        (0.37, -1.2, 0.7),
        (np.pi, 0.0, 4 * np.pi),
        (1e300, -1e300, 1e20),
    ]:
        bindings = dict(zip([a, b, c], values, strict=True))
        assert np.allclose(
            Operator.from_circuit(result.assign_parameters(bindings, strict=False)).data,
            Operator(source.assign_parameters(bindings, strict=False)).data,
            atol=1e-10,
            rtol=0,
        )


@requires_qiskit_translation
@pytest.mark.parametrize("shape", ["sum", "inverse", "half_turns", "measure", "reset"])
def test_equatorial_composition_and_discarded_frames(shape: str) -> None:
    """Reduce IQM gates without losing phase or observable measurement behavior."""
    a, b, axis = qiskit.circuit.ParameterVector("angle", 3)
    source = QuantumCircuit(2, 2 if shape in {"measure", "reset"} else 0)
    source.h(1)
    source.cz(0, 1)
    if shape in {"sum", "inverse"}:
        source.r(a, axis, 0)
        source.r(-a if shape == "inverse" else b, axis, 0)
    elif shape == "half_turns":
        source.r(np.pi, a, 0)
        source.r(np.pi, b, 0)
        source.r(0.3, 0.4, 0)
    else:
        source.ry(0.31, 0)
        source.rz(a, 0)
        if shape == "reset":
            source.reset(0)
            source.ry(0.42, 0)
        source.measure([0, 1], [0, 1])
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("r", 1, 2),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("reset", 1, 0),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.synthesize_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    if shape in {"inverse", "measure", "reset"}:
        assert not result.parameters
    if shape in {"sum", "inverse", "half_turns"}:
        assert result.count_ops().get("r", 0) == {"sum": 3, "inverse": 2, "half_turns": 4}[shape]
    for values in [(0.37, -1.2, 0.7), (np.pi, 0.0, 4 * np.pi), (1e300, -1e300, 1e20)]:
        bindings = dict(zip([a, b, axis], values, strict=True))
        actual = result.assign_parameters(bindings, strict=False)
        expected = source.assign_parameters(bindings, strict=False)
        if shape in {"measure", "reset"}:
            actual.remove_final_measurements()
            expected.remove_final_measurements()
            actual_state = DensityMatrix.from_instruction(actual)
            expected_state = DensityMatrix.from_instruction(expected)
            order = result.layout.final_index_layout() if result.layout is not None else None
            assert np.allclose(actual_state.probabilities(order), expected_state.probabilities(), atol=1e-10, rtol=0)
        else:
            assert np.allclose(Operator.from_circuit(actual).data, Operator(expected).data, atol=1e-10, rtol=0)


@requires_qiskit_translation
@pytest.mark.parametrize(("num_qubits", "basis"), [(2, "zsxx"), (3, "u")])
@pytest.mark.parametrize("method", ["compile_for_target", "synthesize_for_target"])
def test_symbolic_su2_compiles_and_binds_after_export(num_qubits: int, basis: str, method: str) -> None:
    """Compile symbolic SU2 circuits with bindable parameters and exact phase."""
    source = library.efficient_su2(num_qubits, reps=3, entanglement="circular")
    source.global_phase = source.parameters[0] / 5 - 0.3
    program = QCProgram.from_qiskit(source).to_qco()
    target = CompilerTarget(
        num_qubits,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            *(
                [CompilerTarget.OperationCapability("u", 1, 3)]
                if basis == "u"
                else [
                    CompilerTarget.OperationCapability("sx", 1, 0),
                    CompilerTarget.OperationCapability("x", 1, 0),
                    CompilerTarget.OperationCapability("rz", 1, 1),
                ]
            ),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    getattr(program, method)(_test_target_environment(target))
    result = program.to_qiskit(target=target, copy=True)
    assert set(result.count_ops()) <= ({"u", "cz"} if basis == "u" else {"sx", "x", "rz", "cz"})
    assert result.parameters == source.parameters
    values = dict(zip(source.parameters, np.linspace(-3 * np.pi, 3 * np.pi, source.num_parameters), strict=True))
    bound = result.assign_parameters(values)
    assert bound.num_parameters == 0
    assert program.to_jeff().is_valid
    reimported = QCProgram.from_qiskit(result).to_qiskit()
    assert reimported.parameters == source.parameters
    assert reimported.assign_parameters(values).global_phase == pytest.approx(bound.global_phase)
    assert np.allclose(Operator(bound).data, Operator(source.assign_parameters(values)).data, atol=1e-10, rtol=0)


@requires_qiskit_translation
def test_symbolic_x_euler_chain_exports_for_target() -> None:
    """Keep an X-outer Euler chain bindable through the synthesis API."""
    angles = qiskit.circuit.ParameterVector("theta", 3)
    source = QuantumCircuit(1)
    source.rx(angles[0], 0)
    source.rz(angles[1], 0)
    source.rx(angles[2], 0)
    source.global_phase = angles[0] / 5 - 0.3
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("r", 1, 2),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.synthesize_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    assert result.parameters == source.parameters
    assert set(result.count_ops()) <= {"r"}
    values = dict(zip(angles, [-3 * np.pi, 0.37, 4 * np.pi], strict=True))
    assert np.allclose(
        Operator(result.assign_parameters(values)).data,
        Operator(source.assign_parameters(values)).data,
        atol=1e-10,
        rtol=0,
    )


@requires_qiskit_translation
@pytest.mark.parametrize("shape", ["native_xyx", "non_native_xyx", "long_zsxx", "h_rz", "native_u", "long_u"])
@pytest.mark.parametrize("method", ["compile_for_target", "synthesize_for_target"])
def test_target_fusion_preserves_native_gates_and_symbolic_exports(shape: str, method: str) -> None:
    """Optional fusion preserves native gates and bindable Qiskit/jeff output."""
    angles = qiskit.circuit.ParameterVector("theta", 3)
    source = QuantumCircuit(1)
    native = {"x": 0, "sx": 0, "rz": 1, "gphase": 1}
    if shape == "native_u":
        source.u(angles[0], 0.1, 0.2, 0)
        source.u(0.3, angles[0], 0.4, 0)
        native = {"u": 3, "gphase": 1}
    elif shape == "long_u":
        source.rx(angles[0], 0)
        source.ry(0.3, 0)
        source.rx(0.7, 0)
        source.ry(angles[0], 0)
        native = {"u": 3, "gphase": 1}
    elif shape == "h_rz":
        source.h(0)
        source.rz(angles[0], 0)
        native = {"u": 3, "gphase": 1}
    elif shape == "long_zsxx":
        for angle in angles:
            source.rz(angle, 0)
            source.sx(0)
    else:
        source.rx(angles[0], 0)
        source.ry(angles[1], 0)
        source.rx(angles[2], 0)
        if shape == "native_xyx":
            native.update(rx=1, ry=1)
    native["measure"] = 0
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability(gate, 0 if gate == "gphase" else 1, parameters)
            for gate, parameters in native.items()
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    getattr(program, method)(_test_target_environment(target))
    result = program.to_qiskit(target=target, copy=True)
    assert result.parameters == source.parameters
    if shape in {"native_xyx", "long_zsxx", "native_u"}:
        assert result.count_ops() == source.count_ops()
    values = dict(zip(source.parameters, [0.31, -1.2, 2.7], strict=False))
    assert np.allclose(
        Operator(result.assign_parameters(values)).data,
        Operator(source.assign_parameters(values)).data,
        atol=1e-10,
        rtol=0,
    )
    assert program.to_jeff().is_valid


@requires_qiskit_translation
def test_symbolic_fusion_normalizes_gate_operands_after_scalar_expressions() -> None:
    """Normalize each gate use while preserving a shared symbol's scaled use."""
    angle = qiskit.circuit.Parameter("theta")
    source = QuantumCircuit(1)
    source.rz(angle / 2, 0)
    source.rx(0.37, 0)
    source.rz(angle, 0)
    program = QCProgram.from_qiskit(source).to_qco()
    program.cleanup()
    program.fuse_single_qubit_unitary_runs(basis="zsxx")
    result = program.to_qiskit(copy=True)
    assert result.parameters == source.parameters
    assert program.to_jeff().is_valid
    values = {angle: 17 * np.pi}
    assert np.allclose(
        Operator(result.assign_parameters(values)).data,
        Operator(source.assign_parameters(values)).data,
        atol=1e-10,
        rtol=0,
    )


@requires_qiskit_translation
def test_fixed_r_and_rzz_compilation_preserves_full_unitary() -> None:
    """Compile an entangled circuit using a fixed RZZ gate and radian phases."""
    source = QuantumCircuit(2)
    source.u(0.37, -0.42, 0.19, 0)
    source.cx(0, 1)
    source.ry(-0.73, 1)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("r", 1, 2, fixed_parameters=[np.pi, None]),
            CompilerTarget.OperationCapability("r", 1, 2, fixed_parameters=[np.pi / 2, None]),
            CompilerTarget.OperationCapability("rzz", 2, 1, fixed_parameters=[np.pi / 2]),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.compile_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    assert set(result.count_ops()) <= {"r", "rz", "rzz"}
    assert result.count_ops().get("rzz", 0) > 0
    for instruction in result.data:
        if instruction.operation.name == "rzz":
            assert instruction.operation.params == [np.pi / 2]
    assert np.allclose(Operator.from_circuit(result).data, Operator(source).data)


@requires_qiskit_translation
def test_target_compilation_exports_canonical_physical_qiskit_circuit() -> None:
    """Export a mapped program with the complete compiler target."""
    target = CompilerTarget(
        5,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    mapped = compile_program(QASM_STRING, output=OutputFormat.QCO)
    assert isinstance(mapped, QCOProgram)
    mapped.compile_for_target(_test_target_environment(target))
    assert 0 < mapped.ir.count("qco.static") < target.num_sites

    source_ir = mapped.ir
    restored = mapped.to_qiskit(target=target, copy=True)

    assert mapped.is_valid
    assert mapped.ir == source_ir
    assert restored == mapped.to_qc().to_qiskit(target=target)
    assert restored.num_qubits == 5
    assert [(register.name, len(register)) for register in restored.qregs] == [("q", 5)]
    assert restored.layout is not None
    assert len(restored.layout.final_index_layout()) == 2


@requires_qiskit_translation
def test_target_synthesis_decomposes_without_routing() -> None:
    """Synthesize a controlled rotation through the typed target API."""
    target = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("sx", 1, 0),
            CompilerTarget.OperationCapability("x", 1, 0),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    source = QuantumCircuit(3)
    source.h(0)
    source.append(library.RYGate(0.7).control(2, annotated=True), [0, 1, 2])
    program = QCProgram.from_qiskit(source).to_qco()
    original = program.copy()

    program.synthesize_for_target(_test_target_environment(target))

    result = program.to_qiskit(target=target)
    assert result.layout is not None
    assert set(result.count_ops()) <= {"sx", "x", "rz", "cz"}
    assert np.allclose(Operator(result).data, Operator(source).data)

    sparse = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2)]),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    with pytest.raises(RuntimeError, match="all-to-all connectivity"):
        original.synthesize_for_target(_test_target_environment(sparse))


@requires_qiskit_translation
def test_target_synthesis_resynthesizes_two_qubit_blocks() -> None:
    """Both target APIs resynthesize an RZZ/RXX block directly into CZ gates."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("u", 1, 3),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    source = QuantumCircuit(2)
    source.rzz(0.3, 0, 1)
    source.rxx(0.4, 0, 1)
    for method in ("synthesize_for_target", "compile_for_target"):
        program = QCProgram.from_qiskit(source).to_qco()
        getattr(program, method)(_test_target_environment(target))
        result = program.to_qiskit(target=target)
        assert result.count_ops().get("cz", 0) == 2
        assert np.allclose(Operator(result).data, Operator(source).data)


@requires_qiskit_translation
@pytest.mark.parametrize("qco", [False, True])
def test_qiskit_export_copy_preserves_program(*, qco: bool) -> None:
    """Preserve QC and QCO with copy=True, then consume them by default."""
    source = QuantumCircuit(2)
    source.h(0)
    source.cx(0, 1)
    program = QCProgram.from_qiskit(source)
    if qco:
        program = program.to_qco()
    source_ir = program.ir

    assert np.allclose(Operator(program.to_qiskit(copy=True)).data, Operator(source).data)
    assert program.ir == source_ir

    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    with pytest.raises(RuntimeError, match="requires statically mapped qubits"):
        program.to_qiskit(target=target, copy=True)
    assert program.ir == source_ir

    assert np.allclose(Operator(program.to_qiskit()).data, Operator(source).data)
    assert not program.is_valid
    with pytest.raises(RuntimeError, match="already been consumed"):
        program.to_qiskit()


@requires_qiskit_translation
@pytest.mark.parametrize("qco", [False, True])
def test_qiskit_export_failure_consumes_program(*, qco: bool) -> None:
    """A failed consuming export leaves the source invalid."""
    source = QuantumCircuit(2)
    source.h(0)
    program = QCProgram.from_qiskit(source)
    if qco:
        program = program.to_qco()
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    with pytest.raises(RuntimeError, match="requires statically mapped qubits"):
        program.to_qiskit(target=target)
    assert not program.is_valid


@pytest.mark.parametrize("kind", ["qc", "qco", "jeff"])
@pytest.mark.parametrize("action", ["copy", "cleanup", "compile", "compile_copy"])
def test_consumed_program_operations_raise(kind: str, action: str) -> None:
    """Report consumed program use as a Python exception across binding paths."""
    program: QCProgram | QCOProgram | JeffProgram = QCProgram.from_openqasm_str(QASM_STRING)
    if kind != "qc":
        program = program.to_qco()
        if kind == "jeff":
            program = program.to_jeff()
    if isinstance(program, QCOProgram):
        program.to_qc()
    else:
        program.to_qco()
    assert not program.is_valid

    operation = {
        "copy": program.copy,
        "cleanup": program.cleanup,
        "compile": lambda: compile_program(program),
        "compile_copy": lambda: compile_program(program, copy=True),
    }[action]
    with pytest.raises(RuntimeError, match="already been consumed"):
        operation()


def test_consumed_jeff_write_raises(tmp_path: Path) -> None:
    """Guard const member adapters before entering the native writer."""
    program = QCProgram.from_openqasm_str(QASM_STRING).to_qco().to_jeff()
    program.to_qco()
    with pytest.raises(RuntimeError, match="already been consumed"):
        program.write(tmp_path / "consumed.jeff")


@requires_qiskit_translation
def test_qiskit_export_enforces_attached_loop_limit() -> None:
    """Check the payload bound against the trip count of a descending loop."""
    circuit = QuantumCircuit(1)
    indexset = range(5, -1, -2)
    with circuit.for_loop(indexset) as iteration:
        circuit.rx(iteration, 0)
    program = QCProgram.from_qiskit(circuit, native=True).to_qco()
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )

    for limit in (len(indexset) - 1, len(indexset)):
        payload = PayloadSpecification(
            PayloadFormat("qpy", "17", encoding=PayloadEncoding.BINARY),
            [
                ProgramCapability(
                    ProgramCapability.COUNTED_ITERATION,
                    constraints=[ProgramConstraint(ProgramConstraint.MAX_ITERATION_COUNT, limit)],
                )
            ],
        )
        program.run_pass_pipeline("builtin.module()", target_environment=TargetEnvironment(target, payload))
        if limit < len(indexset):
            with pytest.raises(RuntimeError, match="counted-iteration"):
                program.to_qiskit(copy=True)
        else:
            loop = program.to_qiskit().data[0].operation
            assert list(loop.params[0]) == list(indexset)


@pytest.mark.parametrize("capability_id", [None, "forward-branching-typo"])
def test_target_compilation_preserves_diagnostics(capability_id: str | None, capfd: pytest.CaptureFixture[str]) -> None:
    """Keep native control-flow legality errors in the Python exception."""
    program = QCProgram.from_openqasm_str("""OPENQASM 3.0;
include "stdgates.inc";
qubit q;
bit c;
h q;
c = measure q;
if (c) { x q; }
""").to_qco()
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    payload = PayloadSpecification(
        PayloadFormat("openqasm", "3.1"),
        [ProgramCapability(capability_id)] if capability_id is not None else [],
    )
    valid = program.copy()
    with pytest.raises(RuntimeError, match=r"Target compilation failed.*qco\.if"):
        program.compile_for_target(TargetEnvironment(target, payload))

    # A copy shares the context, whose diagnostic handler must be restored.
    assert not capfd.readouterr().err
    with pytest.raises(RuntimeError, match="does not refer to a registered pass") as error:
        valid.run_pass_pipeline("not-a-pass")
    assert "Target compilation failed" not in str(error.value)
    assert not capfd.readouterr().err
    valid.compile_for_target(_test_target_environment(target))
    valid.to_qc()
    with pytest.raises(RuntimeError, match="already been consumed"):
        valid.compile_for_target(TargetEnvironment(target, payload))


def test_compiler_target_constructors_preserve_python_api() -> None:
    """Construct every target metadata type and target overload."""
    duration_unit = CompilerTarget.DurationUnit("ns", 1.0)
    sites = [
        CompilerTarget.Site(10, "q0", 100, 200),
        CompilerTarget.Site(20, "q1"),
    ]
    site_tuple = CompilerTarget.SiteTuple([10, 20], duration=10, fidelity=0.99)
    operation = CompilerTarget.OperationCapability(
        "cx",
        2,
        0,
        site_tuples=[site_tuple],
        duration=20,
        fidelity=0.98,
    )
    fixed_zero = CompilerTarget.OperationArity.fixed(0)
    variadic = CompilerTarget.OperationArity.variadic(2)
    global_phase = CompilerTarget.OperationCapability("gphase", fixed_zero, 1)
    multi_controlled_x = CompilerTarget.OperationCapability("x", variadic, 0)
    connectivity = CompilerTarget.Connectivity.all_to_all()
    unrestricted = CompilerTarget.NativeOperations.unrestricted()

    targets = [
        CompilerTarget(2, connectivity=connectivity, native_operations=unrestricted, duration_unit=duration_unit),
        CompilerTarget(
            "dense", 2, connectivity=connectivity, native_operations=unrestricted, duration_unit=duration_unit
        ),
        CompilerTarget(
            sites,
            connectivity=connectivity,
            native_operations=CompilerTarget.NativeOperations([operation]),
            duration_unit=duration_unit,
        ),
        CompilerTarget(
            "sparse",
            sites,
            connectivity=connectivity,
            native_operations=CompilerTarget.NativeOperations([operation]),
            duration_unit=duration_unit,
        ),
    ]

    assert [target.num_sites for target in targets] == [2, 2, 2, 2]
    assert targets[1].name == "dense"
    assert targets[3].name == "sparse"
    timed_site = targets.pop().sites[0]
    assert (timed_site.id, timed_site.name, timed_site.t1, timed_site.t2) == (10, "q0", 100, 200)
    assert site_tuple.sites == [10, 20]
    assert len(operation.site_tuples) == 1
    assert operation.site_tuples[0].sites == [10, 20]
    assert not CompilerTarget.OperationCapability("x", 1, 0).site_tuples
    assert targets[0].supports_operation("ecr", 2, sites=[0, 1])
    assert not targets[2].supports_operation("ecr", 2, sites=[10, 20])
    assert targets[2].supports_operation("cx", 2, sites=[10, 20])
    assert not targets[2].supports_operation("cx", 2, sites=[20, 10])
    assert operation.arity.kind == CompilerTarget.OperationArityKind.FIXED
    assert operation.arity.value == 2
    assert global_phase.arity.kind == CompilerTarget.OperationArityKind.FIXED
    assert global_phase.arity.value == 0
    assert fixed_zero.accepts(0)
    assert not fixed_zero.accepts(1)
    assert multi_controlled_x.arity.kind == CompilerTarget.OperationArityKind.VARIADIC
    assert multi_controlled_x.arity.value == 2
    assert not variadic.accepts(1)
    assert variadic.accepts(2)
    assert variadic.accepts(5)
    assert duration_unit.unit == "ns"


@pytest.mark.parametrize("arity", [2, CompilerTarget.OperationArity.fixed(2)])
def test_compiler_target_accepts_plain_site_tuples(arity: int | CompilerTarget.OperationArity) -> None:
    """Mix plain placements and calibrated tuples without widening support."""
    operation = CompilerTarget.OperationCapability(
        "cx", arity, 0, site_tuples=[(1, 0), [1, 2], CompilerTarget.SiteTuple([2, 0], fidelity=0.99)]
    )
    target = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([operation]),
    )
    assert [entry.sites for entry in operation.site_tuples] == [[1, 0], [1, 2], [2, 0]]
    assert [entry.fidelity for entry in operation.site_tuples] == [None, None, 0.99]
    assert target.supports_operation("cx", 2, sites=[1, 0])
    assert not target.supports_operation("cx", 2, sites=[0, 1])
    with pytest.raises(ValueError, match="site tuple does not match its arity"):
        CompilerTarget.OperationCapability("cx", arity, 0, site_tuples=[(0,)])


def test_payload_specification_preserves_python_api() -> None:
    """Construct and validate one context-free selected payload contract."""
    payload_format = PayloadFormat("qir", "2.1.0", "base", PayloadEncoding.BINARY)
    constraint = ProgramConstraint(ProgramConstraint.MAX_NESTING_DEPTH, 8)
    capability = ProgramCapability(ProgramCapability.FORWARD_BRANCHING, 0, [constraint])
    environment = PayloadSpecification(
        payload_format,
        [capability],
        optional_capabilities_known=True,
    )

    assert environment.format.format_id == "qir"
    assert environment.format.version == "2.1.0"
    assert environment.format.profile == "base"
    assert environment.format.encoding == PayloadEncoding.BINARY
    assert environment.capabilities[0].capability_id == "forward-branching"
    assert environment.capabilities[0].value == 0
    assert environment.capabilities[0].constraints[0].constraint_id == "max-control-flow-nesting-depth"
    assert environment.capabilities[0].constraints[0].value == 8
    assert environment.optional_capabilities_known
    assert ProgramCapability.COUNTED_ITERATION == "counted-iteration"
    assert ProgramCapability.CONDITIONAL_LOOP == "conditional-loop"
    assert ProgramCapability.MULTIWAY_BRANCHING == "multiway-branching"
    assert ProgramConstraint.MAX_ITERATION_COUNT == "max-iteration-count"
    assert ProgramConstraint.MAX_CASE_COUNT == "max-case-count"

    payload_format.version = "9.9.9"
    exposed_descriptor = environment.format
    exposed_descriptor.version = "8.8.8"
    exposed_capability = environment.capabilities[0]
    exposed_capability.value = 2
    capability.value = 1
    assert environment.format.version == "2.1.0"
    assert environment.capabilities[0].value == 0

    with pytest.raises(ValueError, match="numeric ceiling"):
        PayloadSpecification(PayloadFormat("qir", "2.1.0.1", "base"))


@pytest.mark.parametrize(
    ("format_id", "version", "profile", "expected_version", "expected_type"),
    [
        ("qir", "2.1", "base", "2.1.0", QIRProgram),
        ("openqasm", ">=3.1,<4", "", ">=3.1.0,<4.0.0", OpenQASMProgram),
    ],
)
def test_target_compilation_accepts_version_constraints(
    format_id: str, version: str, profile: str, expected_version: str, expected_type: type
) -> None:
    """Preserve version constraints through Python, MLIR, and target compilation."""
    payload = PayloadSpecification(PayloadFormat(format_id, version, profile))
    assert payload.format.version == expected_version
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program = compile_program(QASM_STRING, output=OutputFormat.QCO)
    program.compile_for_target(TargetEnvironment(target, payload))
    qc = program.to_qc()
    result = qc.to_qir(QIRProfile.BASE) if format_id == "qir" else qc.to_openqasm3()
    assert isinstance(result, expected_type)


def test_compiler_target_construction_preserves_validation_errors() -> None:
    """Translate explicit C++ construction errors to Python ``ValueError``."""
    with pytest.raises(TypeError):
        CompilerTarget(1)  # ty: ignore[no-matching-overload]
    for _ in range(2):
        with pytest.raises(ValueError, match="must contain at least one site"):
            CompilerTarget(
                0,
                connectivity=CompilerTarget.Connectivity.all_to_all(),
                native_operations=CompilerTarget.NativeOperations.unrestricted(),
            )
    with pytest.raises(ValueError, match="site ID must be nonnegative"):
        CompilerTarget.Site(-1)
    with pytest.raises(ValueError, match="contains a duplicate site"):
        CompilerTarget.SiteTuple([0, 0])
    with pytest.raises(ValueError, match="duration unit must not be empty"):
        CompilerTarget.DurationUnit("", 1.0)
    with pytest.raises(ValueError, match="zero-arity operation cannot contain site tuples"):
        CompilerTarget.OperationCapability(
            "gphase",
            CompilerTarget.OperationArity.fixed(0),
            1,
            site_tuples=[CompilerTarget.SiteTuple([])],
        )
    with pytest.raises(ValueError, match="variadic minimum must be positive"):
        CompilerTarget.OperationCapability("x", CompilerTarget.OperationArity.variadic(0), 0)
    with pytest.raises(ValueError, match="variadic operation cannot contain site tuples"):
        CompilerTarget.OperationCapability(
            "x",
            CompilerTarget.OperationArity.variadic(2),
            0,
            site_tuples=[CompilerTarget.SiteTuple([0, 1])],
        )
    with pytest.raises(ValueError, match="site tuple does not match its arity"):
        CompilerTarget.OperationCapability("cx", 2, 0, site_tuples=[CompilerTarget.SiteTuple([0])])


@requires_qiskit_translation
@pytest.mark.parametrize(("family", "qubits", "edges"), [("heron", 156, 176), ("nighthawk", 120, 218)])
def test_ibm_sc_models_compile(family: str, qubits: int, edges: int) -> None:
    """Packaged IBM models preserve topology through QDMI import and compilation."""
    target = CompilerTarget.from_device_id(f"mqt.sc.ibm.{family}")
    assert target.num_sites == qubits
    assert len(target.couplings) == edges
    assert {op.name for op in target.operations} == {"id", "x", "sx", "rz", "cz", "measure", "reset"}
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.rxx(0.37, 0, 2)
    circuit.ry(-0.7, 1)
    circuit.cx(1, 2)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    assert result.num_qubits == qubits
    for item in result.data:
        sites = [result.find_bit(qubit).index for qubit in item.qubits]
        assert target.supports_operation(item.operation.name, len(sites), len(item.operation.params), sites)


def test_compiler_target_from_device_id_forwards_parameters_and_compiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward driver-session options and compile with the returned target."""
    device = open_ddsim_device(1)
    calls = []

    def capture_open(device_id: str, **parameters: str) -> Device:
        calls.append((device_id, parameters))
        return device

    monkeypatch.setattr("mqt.core.qdmi.open_device", capture_open)
    by_id = CompilerTarget.from_device_id("mqt.ddsim.default", project_id="test", custom1="value")

    assert calls == [("mqt.ddsim.default", {"project_id": "test", "custom1": "value"})]
    source = 'OPENQASM 3; include "stdgates.inc"; qubit q; x q; bit c = measure q;'
    compiled = compile_program(source, target=by_id)
    assert sample(compiled, shots=1) == {"1": 1}


def test_compiler_target_from_device_id_preserves_open_errors() -> None:
    """Stable-ID construction retains Client lookup errors."""
    with pytest.raises(IndexError, match="has no device with ID"):
        CompilerTarget.from_device_id("unknown.device")
    unknown_parameters = {"unknown": "value"}
    with pytest.raises(TypeError, match="incompatible"):
        CompilerTarget.from_device_id("mqt.ddsim.default", **unknown_parameters)


def test_qco_program_runs_textual_pipeline(capfd: pytest.CaptureFixture[str]) -> None:
    """Run registered QCO passes through MLIR textual pipeline syntax."""
    qco = compile_program(QASM_STRING, output=OutputFormat.QCO)
    assert isinstance(qco, QCOProgram)

    qco.run_pass_pipeline("mqt-qco-default")
    qco.run_pass_pipeline("normalize-global-phases{drop-entry-phase=true}")
    qco.lift_hadamards()

    before = qco.ir
    with pytest.raises(RuntimeError, match="does not refer to a registered pass") as error:
        qco.run_pass_pipeline("not-a-pass")
    assert "not-a-pass" in str(error.value)
    assert qco.ir == before
    assert not capfd.readouterr().err


@requires_qiskit_translation
@pytest.mark.parametrize("topology", ["line", "all_to_all"])
@pytest.mark.parametrize("basis", ["u_cz", "zsxx_cx"])
def test_qco_program_runs_target_passes_in_stages(topology: str, basis: str) -> None:
    """Search pass orders while retaining idle inputs and routed wire identity."""
    source = QuantumCircuit(4)
    source.h(1)
    source.rx(0.3, 1)
    source.rz(0.7, 2)
    source.cx(1, 3)
    source.ccx(1, 2, 3)
    source.swap(1, 3)
    gates = (
        [("u", 1, 3), ("cz", 2, 0)]
        if basis == "u_cz"
        else [
            ("rz", 1, 1),
            ("sx", 1, 0),
            ("x", 1, 0),
            ("cx", 2, 0),
        ]
    )
    gates += [("gphase", 0, 1), ("measure", 1, 0)]
    target = CompilerTarget(
        4,
        connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2), (2, 3)])
        if topology == "line"
        else CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations(list(starmap(CompilerTarget.OperationCapability, gates))),
    )
    prepared = QCProgram.from_qiskit(source).to_qco()
    prepared.run_pass_pipeline(
        "mqt-target-prepare",
        target_environment=_test_target_environment(target),
    )
    checkpoint = prepared.ir
    actions = (
        "combine-controlled-gates{use-target=true}",
        "decompose-multi-controlled{use-target=true}",
        "fuse-single-qubit-unitary-runs{use-target=true}",
        "fuse-two-qubit-gates{use-target=true}",
    )
    elision, placement = (
        ("elide-terminal-swaps", "place-and-route{ntrials=1 niterations=1}")
        if topology == "line"
        else ("elide-permutations", "place-qubits")
    )
    expected = Operator(source).data
    for candidate, order in (
        (prepared.copy(), actions),
        (QCOProgram.from_mlir_str(checkpoint), tuple(reversed(actions))),
    ):
        for action in (*order, "unroll-modifiers", elision, placement, "mqt-target-finalize"):
            candidate.run_pass_pipeline(action, options=CompilationOptions(seed=7), preserve_layout=True)
        candidate.run_pass_pipeline("verify-target-conformance", target_environment=None, preserve_layout=True)
        result = candidate.to_qiskit(target=target, copy=True)
        assert result.layout is not None
        assert len(result.layout.final_index_layout()) == source.num_qubits
        assert np.allclose(Operator.from_circuit(result).data, expected, atol=1e-10, rtol=0)
        inspection = candidate.inspect()
        assert set(inspection.gate_counts) <= {name for name, _, _ in gates}
        assert inspection.num_two_qubit_gates == sum(len(instruction.qubits) == 2 for instruction in result.data)

    assert prepared.ir == checkpoint


@requires_qiskit_translation
def test_qco_program_textual_passes_preserve_routed_layout() -> None:
    """Keep logical wire order through separate post-routing passes and export."""
    source = QuantumCircuit(3)
    source.h(0)
    source.rx(0.3, 1)
    source.rz(0.7, 2)
    source.cx(0, 1)
    source.cx(1, 2)
    source.cx(0, 2)
    target = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2)]),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.compile_for_target(
        _test_target_environment(target), options=CompilationOptions(seed=7, mapping=MappingOptions(trials=1))
    )
    before = program.to_qiskit(target=target, copy=True)
    assert before.layout is not None
    assert before.layout.routing_permutation() != list(range(3))

    program.run_pass_pipeline("target-native-synthesis", preserve_layout=True)
    program.run_pass_pipeline("rank-qubit-placements", preserve_layout=True)
    program.run_pass_pipeline("verify-target-conformance", preserve_layout=True)
    result = program.to_qiskit(target=target)

    assert result.layout is not None
    assert result.layout.final_index_layout() == before.layout.final_index_layout()
    assert np.allclose(Operator.from_circuit(result).data, Operator(source).data, atol=1e-10, rtol=0)


def test_qco_program_textual_pipeline_replaces_target(capfd: pytest.CaptureFixture[str]) -> None:
    """A supplied environment replaces native-operation support for later passes."""
    program = QCProgram.from_openqasm_str('OPENQASM 3; include "stdgates.inc"; qubit q; x q;').to_qco()
    supported = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity([]),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program.run_pass_pipeline(
        "place-and-route{ntrials=1},verify-target-conformance",
        target_environment=_test_target_environment(supported),
    )
    unsupported = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity([]),
        native_operations=CompilerTarget.NativeOperations([CompilerTarget.OperationCapability("z", 1, 0)]),
    )

    with pytest.raises(RuntimeError, match="target does not support operation"):
        program.run_pass_pipeline("verify-target-conformance", target_environment=_test_target_environment(unsupported))
    with pytest.raises(RuntimeError, match="target does not support operation"):
        program.run_pass_pipeline("verify-target-conformance")
    assert not capfd.readouterr().err

    program.run_pass_pipeline("verify-target-conformance", target_environment=_test_target_environment(supported))


def test_qco_program_invalid_target_pipeline_preserves_input() -> None:
    """Parsing failure preserves the current target and transpiler layout."""
    program = QCProgram.from_openqasm_str(QASM_STRING).to_qco()
    original = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program.compile_for_target(_test_target_environment(original))
    before = program.ir
    assert "mqt.target_env" in before
    assert "mqt.layout" in before
    replacement = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([]),
    )

    with pytest.raises(RuntimeError, match="does not refer to a registered pass"):
        program.run_pass_pipeline("not-a-pass", target_environment=_test_target_environment(replacement))
    assert program.ir == before

    program.run_pass_pipeline("canonicalize", target_environment=_test_target_environment(original))
    assert "mqt.layout" not in program.ir


def test_qco_program_reuses_qubits() -> None:
    """Both Python reuse APIs reduce independent single-qubit allocations."""
    source = 'OPENQASM 3; include "stdgates.inc"; qubit a; qubit b; h a; h b; measure a; measure b;'
    program = QCProgram.from_openqasm_str(source).to_qco()
    for method in ("reuse_qubits", "run_qubit_reuse_pipeline"):
        reused = program.copy()
        getattr(reused, method)()
        assert reused.inspect().num_qubits == 1


def test_typed_passes_preserve_full_unitary() -> None:
    """Typed phase and decomposition APIs compose without changing amplitudes."""
    source = QuantumCircuit(3, global_phase=0.75)
    source.append(library.RXGate(0.73).control(2, annotated=False), [0, 1, 2])
    qc = QCProgram.from_openqasm_str(
        'OPENQASM 3; include "stdgates.inc"; qubit[3] q; '
        "gphase(0.25); ctrl(2) @ rx(0.73) q[0], q[1], q[2]; gphase(0.5);"
    )
    qco = qc.to_qco(copy=True)
    qc.normalize_global_phases()
    qco.normalize_global_phases()
    assert qc.ir.count("qc.gphase") == 1
    assert qco.ir.count("qco.gphase") == 1
    retained = qco.copy()
    retained.decompose_multi_controlled(min_qubits=4)
    assert "controls_out:2" in retained.ir
    qco.decompose_multi_controlled()
    assert "controls_out:2" not in qco.ir
    expected = Operator(source).data
    np.testing.assert_allclose(build_functionality(qc), expected, atol=1e-12)
    np.testing.assert_allclose(build_functionality(qco), expected, atol=1e-12)
    with pytest.raises(RuntimeError, match="requires min-qubits >= 3"):
        qco.decompose_multi_controlled(min_qubits=2)


def test_compile_program_fails_for_missing_file() -> None:
    """A missing known input file extension raises an error."""
    with pytest.raises(RuntimeError, match="does not exist"):
        compile_program("missing_program.qasm")


@pytest.mark.parametrize("qco", [False, True])
def test_program_inspection(*, qco: bool) -> None:
    """Inspect either dialect and reject queries after consumption."""
    qc = QCProgram.from_openqasm_str(QASM_STRING)
    program = qc.to_qco() if qco else qc
    info = program.inspect()
    assert info.num_gates == program.num_gates() == 4
    assert info.num_single_qubit_gates == program.num_single_qubit_gates() == 3
    assert info.num_two_qubit_gates == program.num_two_qubit_gates() == 1
    assert info.gate_counts == program.gate_counts() == {"cx": 1, "h": 1, "measure": 2}
    assert info.control_flow_counts == program.control_flow_counts() == {}
    assert info.operation_counts == program.operation_counts()
    assert info.operation_counts["qco.ctrl" if qco else "qc.ctrl"] == 1
    assert info.operation_counts["qco.x" if qco else "qc.x"] == 1
    assert info.num_qubits == 2
    assert info.static_qubits == []
    assert not info.has_control_flow
    if isinstance(program, QCOProgram):
        program.to_qc()
    else:
        program.to_qco()
    for query in (
        "inspect",
        "num_gates",
        "num_single_qubit_gates",
        "num_two_qubit_gates",
        "gate_counts",
        "control_flow_counts",
        "operation_counts",
    ):
        with pytest.raises(RuntimeError, match="consumed"):
            getattr(program, query)()


@requires_qiskit_translation
@pytest.mark.parametrize("frontend", ["qiskit", "openqasm"])
def test_program_inspection_matches_qiskit(frontend: str) -> None:
    """Count circuit operations and declared qubits through both frontends."""
    circuit = QuantumCircuit(QuantumRegister(3, "a"), QuantumRegister(2, "b"), ClassicalRegister(1, "c"))
    circuit.h(0)
    circuit.x(3)
    circuit.cx(0, 1)
    circuit.cz(1, 2)
    circuit.ccx(0, 1, 2)
    circuit.swap(2, 3)
    circuit.rx(0.3, 2)
    circuit.barrier(0)
    circuit.barrier(0, 1)
    circuit.barrier()
    circuit.measure(0, 0)
    circuit.reset(1)
    program = (
        QCProgram.from_qiskit(circuit) if frontend == "qiskit" else QCProgram.from_openqasm_str(qasm3.dumps(circuit))
    )
    expected = circuit.count_ops()
    del expected["barrier"]
    gates = [instruction for instruction in circuit.data if instruction.operation.name != "barrier"]
    single = sum(len(instruction.qubits) == 1 for instruction in gates)
    two = sum(len(instruction.qubits) == 2 for instruction in gates)
    for representation in (program, program.to_qco(copy=True)):
        info = representation.inspect()
        assert info.gate_counts == expected
        assert info.num_gates == representation.num_gates() == circuit.size()
        assert info.num_single_qubit_gates == representation.num_single_qubit_gates() == single
        assert info.num_two_qubit_gates == representation.num_two_qubit_gates() == two
        dialect = "qco" if isinstance(representation, QCOProgram) else "qc"
        assert info.operation_counts[f"{dialect}.barrier"] == 3
        assert info.num_qubits == circuit.num_qubits  # Includes the idle qubit.
        assert not info.has_control_flow
        assert info.static_qubits == []


def test_program_inspection_static_and_unknown_widths() -> None:
    """Convert site IDs and unknown widths to Python lists and None."""
    static = QCProgram.from_openqasm_str('OPENQASM 3.0; include "stdgates.inc"; x $5;').to_qco()
    assert static.inspect().static_qubits == [5]
    assert static.inspect().num_qubits == 1
    dynamic = QCProgram.from_mlir_str("""
        func.func @main(%n: index) attributes {mqt.entry_point} {
          %q = memref.alloc(%n) : memref<?x!qc.qubit>
          memref.dealloc %q : memref<?x!qc.qubit>
          return
        }
    """)
    assert dynamic.inspect().num_qubits is None


@pytest.fixture(scope="module")
def gil_probe() -> tuple[str, QCOProgram]:
    """Prepare a reusable input for the threading checks.

    Returns:
        Invalid OpenQASM for the parsing checks and a typed program for compilation.
    """
    source = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q;\n' + (
        "rx(0.1) q[0]; cx q[0],q[1]; rz(0.2) q[1];\n" * 256
    )
    return source + "unknown_gate q[0];", compile_program(source, output=OutputFormat.QCO)


@pytest.mark.parametrize("mode", ["targetless", "target_output", "target_payload", "source", "path"])
def test_native_compilation_releases_gil(tmp_path: Path, mode: str, gil_probe: tuple[str, QCOProgram]) -> None:
    """Python threads progress during native parsing and each compilation overload."""
    invalid_source, program = gil_probe
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    # Resolving a device inside the probe could release the GIL before compilation.
    environment = _test_target_environment(target)
    path = tmp_path / "invalid.qasm"
    if mode == "path":
        path.write_text(invalid_source, encoding="utf-8")
    start = Event()
    progress = Event()

    def worker() -> None:
        start.wait()
        progress.set()

    thread = Thread(target=worker)
    interval = sys.getswitchinterval()
    try:
        # Prevent interpreter time slices around the native call from passing the check.
        sys.setswitchinterval(60)
        thread.start()
        start.set()
        # A fast parser can finish several calls before Windows schedules the worker.
        deadline = monotonic() + 1
        while monotonic() < deadline:
            if mode == "targetless":
                compile_program(program, output=OutputFormat.OPENQASM3, copy=True)
            elif mode == "target_output":
                compile_program(program, target=target, output=OutputFormat.OPENQASM3, copy=True)
            elif mode == "target_payload":
                compile_program(program, target=environment, copy=True)
            else:
                # Parsing fails before the compilation release scope can be reached.
                with pytest.raises(RuntimeError, match="No OpenQASM definition found for gate 'unknown_gate'"):
                    compile_program(path if mode == "path" else invalid_source, output=OutputFormat.QCO)
            if progress.is_set():
                break
        assert progress.is_set(), "native parsing or compilation held the GIL"
    finally:
        start.set()
        thread.join(timeout=5)
        sys.setswitchinterval(interval)
    assert not thread.is_alive()
    assert program.is_valid


@pytest.mark.parametrize("seed", [0, 7, 2**63 + 7, 2**64 - 1])
def test_compilation_seed_overrides_custom_pass_seed(seed: int) -> None:
    """Override pass settings without retaining temporary compiler metadata."""
    source = QCProgram.from_openqasm_str(QASM_STRING).to_qco()
    expected = source.copy()
    expected.run_pass_pipeline(f"pauli-twirl-2q-gates{{seed={seed}}}")
    actual = source.copy()
    actual.run_pass_pipeline("pauli-twirl-2q-gates{seed=99}", options=CompilationOptions(seed=seed))
    assert actual.ir == expected.ir
    assert "mqt.compilation_seed" not in actual.ir
    compiled = compile_program(
        source,
        output=OutputFormat.QCO_OPTIMIZED,
        qco_pipeline="pauli-twirl-2q-gates{seed=99}",
        options=CompilationOptions(seed=seed),
    )
    expected.cleanup()
    assert compiled.ir == expected.ir


def test_compilation_seed_reaches_nested_modules() -> None:
    """The outer compilation seed overrides an inner module's captured seed."""
    inner = QCProgram.from_openqasm_str(QASM_STRING).to_qco()
    nested = inner.ir.replace("module {", "module attributes {mqt.compilation_seed = 99 : i64} {", 1)
    entry = "func.func @main() attributes {mqt.entry_point} { return }"
    source = QCOProgram.from_mlir_str(f"module {{ {entry} {nested} }}")
    before = source.ir
    source.run_pass_pipeline("builtin.module(pauli-twirl-2q-gates{seed=99})", options=CompilationOptions(seed=6))
    expected = QCOProgram.from_mlir_str(f"module {{ {entry} {inner.ir} }}")
    expected.run_pass_pipeline("builtin.module(pauli-twirl-2q-gates{seed=6})")
    assert source.ir.replace(" attributes {mqt.compilation_seed = 99 : i64}", "") == expected.ir
    assert source.ir != before


def test_compilation_timing_and_statistics(capfd: pytest.CaptureFixture[str]) -> None:
    """Shared options reach MLIR timing and statistics instrumentation."""
    compile_program(QASM_STRING, options=CompilationOptions(enable_timing=True, enable_statistics=True))
    output = capfd.readouterr().err
    assert "Execution time report" in output
    assert "Pass statistics report" in output


def test_trace_file_python_inputs(tmp_path: Path) -> None:
    """Python paths reach tracing, sequences reject it, and file errors raise."""
    assert CompilationOptions().trace_file is None
    profile = tmp_path / "compile.json"
    options = CompilationOptions(trace_file=profile)
    assert options.trace_file == profile
    with pytest.raises(ValueError, match="scalar program input"):
        compile_program([QASM_STRING], options=options)
    assert not profile.exists()
    QCProgram.from_openqasm_str(QASM_STRING).to_qco().run_pass_pipeline("canonicalize", options=options)
    assert "Canonicalizer" in profile.read_text()
    with pytest.raises(RuntimeError, match="failed to open trace file"):
        compile_program(QASM_STRING, options=CompilationOptions(trace_file=tmp_path))


@requires_qiskit_translation
@pytest.mark.parametrize("angle", [np.pi / 2, -np.pi / 2, np.pi])
def test_fixed_r_short_gate_sequences(angle: float) -> None:
    """Quarter and half turns need one fixed R gate plus virtual Z rotations."""
    source = QuantumCircuit(2)
    source.rx(angle, 0)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("r", 1, 2, fixed_parameters=[np.pi, None]),
            CompilerTarget.OperationCapability("r", 1, 2, fixed_parameters=[np.pi / 2, None]),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("rzz", 2, 1),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(source).to_qco()
    program.compile_for_target(_test_target_environment(target))
    result = program.to_qiskit(target=target)
    assert result.count_ops().get("r") == 1
    assert np.allclose(Operator(result).data, Operator(source).data)


@requires_qiskit_translation
@pytest.mark.parametrize("name", ["gpi", "gpi2"])
def test_compiled_native_r_jeff_round_trip(name: str) -> None:
    """Compiled native targets serialize through existing R and RZZ operations."""
    phi = qiskit.circuit.Parameter("phi")
    definition = QuantumCircuit(1)
    definition.r(np.pi if name == "gpi" else np.pi / 2, phi, 0)
    if name == "gpi":
        definition.global_phase = np.pi / 2
    gate = Gate(name, 1, [phi])
    gate.definition = definition
    source = QuantumCircuit(2, global_phase=0.19)
    source.h(0)
    source.append(gate, [1])
    source.cx(0, 1)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("r", 1, 2, fixed_parameters=[np.pi, None]),
            CompilerTarget.OperationCapability("r", 1, 2, fixed_parameters=[np.pi / 2, None]),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("rzz", 2, 1),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    for value in [-0.37, 0.0, 0.13, 4 * np.pi]:
        bound = source.assign_parameters({"phi": value})
        program = QCProgram.from_qiskit(bound).to_qco()
        program.compile_for_target(_test_target_environment(target))
        serialized = program.to_jeff().to_bytes()
        result = JeffProgram.from_bytes(serialized).to_qco().to_qiskit()
        assert np.allclose(Operator(result).data, Operator(bound).data)


@pytest.mark.parametrize("profile", [QIRProfile.BASE, QIRProfile.ADAPTIVE])
def test_native_qir_preserves_gate_signatures(profile: QIRProfile) -> None:
    """Canonical aliases share declarations; controlled U retains its phase."""
    circuit = QuantumCircuit(8)
    circuit.u(0.1, 0.2, 0.3, 7)
    circuit.append(library.U3Gate(0.1, 0.2, 0.3), [2])
    circuit.append(library.CUGate(0.1, 0.2, 0.3, 0.7), [7, 2])
    circuit.append(Gate("hop", 2, [0.25]), [7, 2])
    text = QCProgram.from_qiskit(circuit, native=True).to_qir(profile).to_llvm_ir()
    assert text.count("declare void @__quantum__qis__u3__body") == 1
    assert text.count("call void @__quantum__qis__u3__body") == 2
    assert "declare void @__quantum__qis__cu__body(double, double, double, double, ptr, ptr)" in text
    assert "declare void @__quantum__qis__hop__body(double, ptr, ptr)" in text
    assert '"required_num_qubits"="8"' in text


@pytest.mark.parametrize(("gate", "phase"), [("cu3", 0.0), ("ctrl @ U", -0.35), ("cu", 0.4)])
def test_imported_u_phase_folds_without_gate_optimization(gate: str, phase: float) -> None:
    """Generated constant phase arithmetic needs no quantum simplification."""
    parameters = "-1.4/2,0.1+0.1,0.6/2" + (",0.4" if gate == "cu" else "")
    program = QCProgram.from_openqasm_str(
        f'OPENQASM 3; include "stdgates.inc"; h $0; h $0; {gate}({parameters}) $1,$0;'
    )
    assert program.ir.count("qc.h") == 2
    assert "arith.addf" not in program.ir
    assert "arith.mulf" not in program.ir
    theta, phi, lam = -0.7, 0.2, 0.3
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = np.exp(1j * phase) * np.array([
        [c, -np.exp(1j * lam) * s],
        [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
    ])
    np.testing.assert_allclose(build_functionality(program), expected, rtol=0, atol=1e-12)


def test_sample_imported_native_cu3() -> None:
    """A native controlled-U circuit executes without a cleanup pass."""
    source = 'OPENQASM 3; include "stdgates.inc"; const uint[8] zero=0; x $1; cu3(pi,0,zero) $1,$0; bit[2] c;'
    source += " c[0]=measure $0; c[1]=measure $1;"
    assert sample(source, shots=16, seed=71) == {"11": 16}


def test_source_submission_requires_explicit_result_layout() -> None:
    """Source-only submission cannot discard nonidentity classical destinations."""
    source = "OPENQASM 3; qubit[2] q; bit[2] c; x q[0]; c[1] = measure q[0]; c[0] = measure q[1];"
    device = open_ddsim_device(2)
    with pytest.raises(ValueError, match="Compile explicitly and retain the result layout"):
        submit_program(source, target=device, num_shots=4)
    compiled = compile_program(source, target=device)
    assert compiled.result_layout is not None
    job = submit_program(compiled, target=device, num_shots=4)
    assert job.wait()
    assert {compiled.result_layout.decode_bits(bits): count for bits, count in job.get_counts().items()} == {"10": 4}
