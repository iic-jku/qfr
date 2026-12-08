# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the mqt-core CLI."""

from __future__ import annotations

import json
import os
import shutil
import sys
from importlib.metadata import distribution
from io import StringIO
from pathlib import Path
from subprocess import check_output
from typing import TYPE_CHECKING

import pytest

from mqt.core.mlir import (
    CompilerTarget,
    OpenQASMProgram,
    OutputFormat,
    QCOProgram,
    QCProgram,
    QIRProgram,
    compile_program,
)

if TYPE_CHECKING:
    from pytest_console_scripts import ScriptRunner

pytestmark = pytest.mark.script_launch_mode("subprocess")


@pytest.mark.parametrize("arguments", [[], ["--help"]])
def test_cli_help(script_runner: ScriptRunner, arguments: list[str]) -> None:
    """Show available options with no arguments or explicit help."""
    ret = script_runner.run(["mqt-core", *arguments])
    assert ret.success
    assert "mqt-core" in ret.stdout
    assert "--version" in ret.stdout
    assert "--include-dir" in ret.stdout
    assert "--cmake-dir" in ret.stdout


def test_cli_version(script_runner: ScriptRunner) -> None:
    """Test running the CLI with the --version argument."""
    ret = script_runner.run(["mqt-core", "--version"])
    assert ret.success
    assert ret.stdout.strip() == distribution("mqt-core").version


@pytest.mark.parametrize(
    ("option", "marker"), [("include-dir", "mqt_ddsim_qdmi"), ("cmake-dir", "mqt-core/mqt-core-config.cmake")]
)
def test_cli_installation_dir(script_runner: ScriptRunner, option: str, marker: str) -> None:
    """Locate the installed headers and CMake package."""
    ret = script_runner.run(["mqt-core", f"--{option}"])
    assert ret.success
    assert (Path(ret.stdout.strip()) / marker).exists()


def test_cli_relocated_installation(script_runner: ScriptRunner, tmp_path: Path) -> None:
    """Resolve installation paths after moving the package, and diagnose missing files."""
    dist = distribution("mqt-core")
    package = Path(str(dist.locate_file("mqt/core")))
    relocated = tmp_path / "relocated package"

    def link_or_copy(source: str, destination: str) -> None:
        # Linking avoids copying and re-validating the large native executable.
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    for directory in ["bin", "include", "share"]:
        shutil.copytree(package / directory, relocated / directory, copy_function=link_or_copy)
    executable = relocated / "bin" / ("mqt-core.exe" if sys.platform == "win32" else "mqt-core")
    result = script_runner.run([str(executable), "--version"])
    assert result.success
    assert result.stdout.strip() == dist.version
    for option, relative in [("include-dir", "include/mqt-core"), ("cmake-dir", "share/cmake")]:
        path = relocated / relative
        result = script_runner.run([str(executable), f"--{option}"])
        assert result.success
        assert Path(result.stdout.strip()) == path
        shutil.rmtree(path)
        result = script_runner.run([str(executable), f"--{option}"])
        assert result.returncode == 1
        assert "Installation directory not found:" in result.stderr


def test_cli_execute_module() -> None:
    """Test running the CLI by executing the mqt-core module."""
    output = check_output([sys.executable, "-m", "mqt.core", "--version"], text=True)
    assert output.strip() == distribution("mqt-core").version


@pytest.mark.parametrize("subcommand", [[], ["compile"]])
def test_compiler_cli(script_runner: ScriptRunner, tmp_path: Path, subcommand: list[str]) -> None:
    """Compile OpenQASM with the compiler bundled in the wheel."""
    source = tmp_path / "bell.qasm"
    source.write_text('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];')
    ret = script_runner.run(["mqt-core", *subcommand, str(source), "--emit=qco"])
    assert ret.success
    assert "qco.h" in ret.stdout


def test_compiler_cli_mcx_borrow_ancillas(script_runner: ScriptRunner, tmp_path: Path) -> None:
    """Borrow clean ancilla qubits and preserve every measurement."""
    source = tmp_path / "mcx.qasm"
    source.write_text(
        'OPENQASM 3.0; include "stdgates.inc"; qubit[7] q; h q[0]; '
        "ctrl(4) @ x q[0], q[1], q[2], q[3], q[4]; bit[7] c = measure q;"
    )
    ret = script_runner.run(["mqt-core", "compile", str(source), "--decompose-multi-controlled"])
    assert ret.success
    info = QCProgram.from_mlir_str(ret.stdout).inspect()
    assert info.num_qubits == 7
    assert info.gate_counts["measure"] == 7
    assert info.num_two_qubit_gates == 18


def test_compiler_cli_serialized_target(script_runner: ScriptRunner, tmp_path: Path) -> None:
    """Compile with a Python target serialized into a CLI argument."""
    target = CompilerTarget(
        'saved "target"',
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    source = tmp_path / "bell.qasm"
    source.write_text('OPENQASM 3.1; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];')
    ret = script_runner.run([
        "mqt-core",
        str(source),
        f"--target={target}",
        (
            '--payload-spec=#mqt.payload_spec<format = <id = "openqasm", version = "3.1.0", '
            'profile = "", encoding = text>, capabilities = [<id = "forward-branching", '
            "value = 0, constraints = []>], optional_capabilities_known = false>"
        ),
    ])
    assert ret.success
    assert ret.stdout.startswith("OPENQASM 3;")
    assert QCProgram.from_openqasm_str(ret.stdout).is_valid


@pytest.mark.parametrize(
    ("source_name", "output"),
    [("bell.qasm", OutputFormat.QCO_OPTIMIZED), ("layout.qc.mlir", OutputFormat.QIR_ADAPTIVE)],
)
def test_compiler_cli_matches_library(script_runner: ScriptRunner, source_name: str, output: OutputFormat) -> None:
    """CLI checkpoints and exports use the library's pass sequence."""
    source = Path(__file__).parents[2] / "mlir/unittests/Compiler/compile" / source_name
    result = compile_program(source, output=output)
    if isinstance(result, QIRProgram):
        expected = result.to_llvm_ir()
    elif isinstance(result, OpenQASMProgram):
        expected = result.source
    else:
        assert isinstance(result, (QCProgram, QCOProgram))
        expected = result.ir
    ret = script_runner.run(["mqt-core", "compile", str(source), f"--emit={output.name.lower().replace('_', '-')}"])
    assert ret.success
    assert ret.stdout.strip() == expected.strip()


def test_compiler_cli_custom_qir_pipeline(script_runner: ScriptRunner, tmp_path: Path) -> None:
    """Custom QCO pipelines still lower inverse modifiers before QIR export."""
    source = tmp_path / "inverse.qasm"
    source.write_text('OPENQASM 3; include "stdgates.inc"; qubit[1] q; inv @ s q[0];')
    pipeline = "builtin.module(canonicalize)"
    expected = compile_program(source, output=OutputFormat.QIR_ADAPTIVE, qco_pipeline=pipeline)
    assert isinstance(expected, QIRProgram)
    ret = script_runner.run([
        "mqt-core",
        "compile",
        str(source),
        "--emit=qir-adaptive",
        f"--pass-pipeline={pipeline}",
    ])
    assert ret.success
    assert ret.stdout.strip() == expected.to_llvm_ir().strip()


def test_compiler_cli_resonator_moves(script_runner: ScriptRunner, tmp_path: Path) -> None:
    """The CLI expands resonator routing into native MOVEs before export."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        [CompilerTarget.Site(0, "CR"), CompilerTarget.Site(1, "QB1"), CompilerTarget.Site(2, "QB2")],
        connectivity=CompilerTarget.Connectivity([(1, 0), (2, 0), (0, 1), (0, 2)]),
        native_operations=CompilerTarget.NativeOperations([
            capability("r", 1, 2, [[1], [2]]),
            capability("measure", 1, 0, [[1], [2]]),
            capability("cz", 2, 0, [[0, 1], [0, 2]]),
            capability("move", 2, 0, [[1, 0], [2, 0]]),
        ]),
    )
    source = tmp_path / "resonator.qasm"
    source.write_text(
        'OPENQASM 3; include "stdgates.inc"; qubit[2] q; h q[0]; h q[1]; cz q[0], q[1]; bit[2] c = measure q;'
    )
    payload = (
        '#mqt.payload_spec<format = <id = "iqm-json", version = "", profile = "", encoding = text>, '
        "capabilities = [], optional_capabilities_known = true>"
    )
    ret = script_runner.run(["mqt-core", "compile", str(source), f"--target={target}", f"--payload-spec={payload}"])
    assert ret.success
    instructions = json.loads(ret.stdout)["instructions"]
    assert sum(instruction["name"] == "move" for instruction in instructions) == 2


def test_benchmark_cli(script_runner: ScriptRunner) -> None:
    """Run the bundled benchmark driver through its console script."""
    ret = script_runner.run(["mqt-core", "bench", "list"])
    assert ret.success
    assert '"modular-multiplier"' in ret.stdout
    assert '"ghz"' in ret.stdout
    assert '"grover"' in ret.stdout
    assert '"multiplexer"' in ret.stdout
    assert '"qft-adder"' in ret.stdout
    assert '"qpe"' in ret.stdout
    assert '"repeat-until-success"' in ret.stdout
    assert '"teleportation"' in ret.stdout


@pytest.fixture
def small_ddsim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the two-qubit CLI examples with a matching DDSIM session."""
    monkeypatch.setenv(
        "MQT_CORE_QDMI_CONFIG_JSON",
        '{"schema-version":1,"qdmi":{"devices":[{"id":"mqt.ddsim.default","session":{"custom1":"2"}}]}}',
    )


@pytest.mark.parametrize("input_format", ["openqasm2", "qir-base.bc"])
@pytest.mark.usefixtures("small_ddsim")
def test_simulate_cli(script_runner: ScriptRunner, tmp_path: Path, input_format: str) -> None:
    """Sample OpenQASM 2 and Base Profile QIR through the isolated DDSIM worker."""
    if input_format == "openqasm2":
        source = tmp_path / "bell.qasm"
        source.write_text(
            'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[3]; '
            "h q[0]; cx q[0],q[1]; x q[1]; measure q[0] -> c[2]; measure q[1] -> c[1]; measure q[0] -> c[0];"
        )
    else:
        source = tmp_path / "bell.bc"
        program = compile_program(
            'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; h q[0]; cx q[0],q[1]; c = measure q;',
            output=OutputFormat.QIR_BASE,
        )
        source.write_bytes(program.to_bitcode())
    arguments = ["mqt-core", "simulate", str(source), "--shots=128", "--seed=42"]
    result = script_runner.run(arguments)
    assert result.success
    counts = json.loads(result.stdout)["counts"]
    assert set(counts) == ({"010", "101"} if input_format == "openqasm2" else {"00", "11"})
    assert sum(counts.values()) == 128
    if input_format == "openqasm2":
        assert script_runner.run(arguments).stdout == result.stdout


def test_run_installed_provider(script_runner: ScriptRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Discover a provider from wheel metadata and compile/run through its device ID."""
    from qiskit import qpy

    package = Path(str(distribution("mqt-core").locate_file("mqt/core")))
    manifest = next(package.rglob("*ddsim*.qdmi.json"))
    device = json.loads(manifest.read_text())["qdmi"]["devices"][0]
    device["id"] = "cli.test.device"
    device["session"] = {"custom1": "2"}
    device["library"] = str((manifest.parent / device["library"]).resolve())
    provider = tmp_path / "cli_provider"
    provider.mkdir()
    (provider / "__init__.py").write_text("raise RuntimeError('provider must not be imported')")
    (provider / "device.qdmi.json").write_text(json.dumps({"schema-version": 1, "qdmi": {"devices": [device]}}))
    metadata = tmp_path / "cli_provider-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: cli-provider\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[mqt.core.qdmi.manifests]\ncli = cli_provider\n")
    (metadata / "RECORD").write_text("cli_provider/device.qdmi.json,,\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    output = tmp_path / "listing.qpy"
    output.write_bytes(b"existing")
    result = script_runner.run(["mqt-core", "compile", "--emit=qpy", "-o", str(output), "--qdmi-list-devices=true"])
    assert result.success
    assert "cli.test.device" in result.stdout
    assert output.read_bytes() == b"existing"
    source = tmp_path / "bell.qasm"
    source.write_text('OPENQASM 3; include "stdgates.inc"; qubit[2] q; bit[2] c; h q[0]; cx q[0],q[1]; c=measure q;')
    compiled = tmp_path / "bell.bc"
    result = script_runner.run([
        "mqt-core",
        "compile",
        str(source),
        "--qdmi-device=cli.test.device",
        "-o",
        str(compiled),
    ])
    assert result.success
    assert compiled.read_bytes().startswith(b"BC\xc0\xde")
    qpy_output = tmp_path / "bell.qpy"
    config = tmp_path / "registry.json"
    config.write_text(json.dumps({"schema-version": 1, "qdmi": {"devices": [{**device, "id": "cli.config.device"}]}}))
    result = script_runner.run([
        "mqt-core",
        "compile",
        str(source),
        "--qdmi-device=cli.config.device",
        "-o",
        str(qpy_output),
        f"--qdmi-config={config}",
    ])
    assert result.success
    with qpy_output.open("rb") as stream:
        circuit = qpy.load(stream)[0]
    assert circuit.layout is not None
    assert circuit.num_clbits == 2
    for program in [source, compiled]:
        result = script_runner.run(["mqt-core", "run", str(program), "--qdmi-device=cli.test.device", "--shots=128"])
        assert result.success
        counts = json.loads(result.stdout)["counts"]
        assert set(counts) == {"00", "11"}
        assert sum(counts.values()) == 128


@pytest.mark.parametrize("option", ["--version", "--help-hidden"])
def test_qpy_cli_information(script_runner: ScriptRunner, tmp_path: Path, option: str) -> None:
    """Informational commands succeed without exporting or replacing a file."""
    output = tmp_path / "output.qpy"
    output.write_bytes(b"existing")
    result = script_runner.run(["mqt-core", "compile", "--emit=qpy", "-o", str(output), option])
    assert result.success
    assert result.stdout
    assert output.read_bytes() == b"existing"


@pytest.mark.parametrize("input_format", ["openqasm", "qco"])
def test_compile_stdin(script_runner: ScriptRunner, input_format: str) -> None:
    """Read OpenQASM and MLIR directly from standard input."""
    source = "OPENQASM 3; qubit q; x q;"
    arguments = ["mqt-core", "compile", "--emit=qc"]
    if input_format == "openqasm":
        arguments.append("--input-format=openqasm")
    else:
        source = QCProgram.from_openqasm_str(source).to_qco().ir
    result = script_runner.run(arguments, stdin=StringIO(source))
    assert result.success
    assert QCProgram.from_mlir_str(result.stdout).inspect().gate_counts == {"x": 1}


@pytest.mark.parametrize("suffix", ["ll", "qasm", "jeff"])
@pytest.mark.usefixtures("small_ddsim")
def test_inferred_output(script_runner: ScriptRunner, tmp_path: Path, suffix: str) -> None:
    """Infer executable formats from output filenames."""
    source = tmp_path / "input.qasm"
    source.write_text('OPENQASM 3; include "stdgates.inc"; qubit q; bit c; x q; c=measure q;')
    output = tmp_path / f"output.{suffix}"
    target = ["--qdmi-device=mqt.ddsim.default"] if suffix == "qasm" else []
    result = script_runner.run(["mqt-core", "compile", str(source), *target, "-o", str(output)])
    assert result.success
    if suffix == "ll":
        assert '"qir_profiles"="adaptive_profile"' in output.read_text()
    elif suffix == "qasm":
        assert output.read_text().startswith("OPENQASM 3")
    result = script_runner.run(["mqt-core", "simulate", str(output), "--shots=16"])
    assert result.success
    assert json.loads(result.stdout)["counts"] == {"1": 16}
