#!/usr/bin/env -S uv run --script --quiet
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# /// script
# dependencies = [
#   "nox>=2026.10.20",
#   "mqt-nox~=1.0.2",
# ]
# ///

"""Nox sessions."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

import mqt.nox
import mqt.nox.utils
import nox

nox.needs_version = ">=2026.10.20"
nox.options.default_venv_backend = "uv"
# uv copies files into environments on macOS, and macOS validates every new native library on its
# first load. Hard links let later session environments reuse files that were already validated.
# Linux and Windows already use hard links by default.
os.environ.setdefault("UV_LINK_MODE", "hardlink")

PYTHON_ALL_VERSIONS = ["3.11", "3.12", "3.13", "3.14", "3.15"]


@nox.session(reuse_venv=True, default=True)
def lint(session: nox.Session) -> None:
    """Run the linter."""
    mqt.nox.lint(session)


@nox.session(name="cpp-lint", reuse_venv=True, venv_backend="uv")
def cpp_lint(session: nox.Session) -> None:
    """Reproduce the CI cpp-linter check for changed or all C++ files."""
    all_files = session.posargs == ["--all"]
    if not all_files and (len(session.posargs) > 1 or (session.posargs and session.posargs[0].startswith("-"))):
        session.error("pass --all or at most one diff base")
    diff_base = session.posargs[0] if session.posargs else "origin/main"

    if shutil.which("cmake") is None:
        session.install("cmake")
    if shutil.which("ninja") is None:
        session.install("ninja")
    # Keep this group aligned with cpp-linter-action v2.21.0 and its inputs.
    session.install("--group", "cpp-lint")

    clang_tidy = shutil.which("clang-tidy-23") or shutil.which("clang-tidy")
    if clang_tidy is None:
        session.error("clang-tidy 23 is required")
    llvm_bin = Path(clang_tidy).resolve().parent
    version = session.run(llvm_bin / "clang-tidy", "--version", external=True, silent=True)
    if "version 23." not in (version or ""):
        session.error("clang-tidy 23 is required")

    compiler_env = {
        "CC": str(llvm_bin / "clang"),
        "CXX": str(llvm_bin / "clang++"),
    }
    session.run(
        "cmake",
        "-B",
        "build/cpp-lint",
        "--preset",
        "lint",
        env=compiler_env,
        external=True,
    )
    session.run(
        "cmake",
        "--build",
        "build/cpp-lint",
        "--target",
        "mqt-core-lint-headers",
        env=compiler_env,
        external=True,
    )

    output = session.run(
        "cpp-linter",
        "--style=",
        "--tidy-checks=",
        f"--version={llvm_bin}",
        "--ignore=build|!build/mlir/**|**/include|include|vendor/**",
        "--thread-comments=false",
        "--step-summary=false",
        "--database=build/cpp-lint",
        "--extra-arg=-std=c++20",
        "--extra-arg=-Wunused-template",
        f"--files-changed-only={'false' if all_files else 'true'}",
        "--lines-changed-only=false",
        *(() if all_files else (f"--diff-base={diff_base}",)),
        "--jobs=0",
        "--verbosity=info",
        silent=True,
    )
    session.log(output or "")
    # cpp-linter's local backend logs its result but exits zero even on findings.
    result = re.search(r"^INFO:CPP Linter:(\d+) checks-failed\r?$", output or "", re.MULTILINE)
    if result is None:
        session.error("cpp-linter did not report a check result")
    if int(result[1]) != 0:
        session.error(f"cpp-linter reported {result[1]} finding(s)")


@nox.session(python=PYTHON_ALL_VERSIONS, reuse_venv=True, default=True)
def tests(session: nox.Session) -> None:
    """Run the test suite."""
    mqt.nox.tests(session, build_isolation=False)


def _cudaq_tests(session: nox.Session, *extra_deps: str) -> None:
    mqt.nox.utils.install(session, build_isolation=False, groups=["test-runner"])
    mqt.nox.utils.run_pytest(session, pytest_args=["-n0", "test/python/plugins/test_cudaq.py"], extra_deps=extra_deps)


@nox.session(name="cudaq-compat", python="3.12", reuse_venv=True, default=False)
def cudaq_compat(session: nox.Session) -> None:
    """Test the QDMI target with the first supported CUDA-Q release."""
    _cudaq_tests(session, "cudaq==0.17.0")


@nox.session(name="cudaq-dev", python="/usr/bin/python3", venv_params=["--system-site-packages"], default=False)
def cudaq_dev(session: nox.Session) -> None:
    """Test the QDMI target with the CUDA-Q installed in NVIDIA's nightly image."""
    session.run("python", "-c", "import cudaq; print(cudaq.__version__)")
    _cudaq_tests(session)


@nox.session(python=PYTHON_ALL_VERSIONS, reuse_venv=True, venv_backend="uv", default=True)
def minimums(session: nox.Session) -> None:
    """Test the minimum versions of dependencies."""
    mqt.nox.minimums(session, build_isolation=False)


@nox.session(name="catalyst", python="3.14", reuse_venv=True)
def catalyst(session: nox.Session) -> None:
    """Run the Catalyst integration tests."""
    mqt.nox.tests(
        session,
        build_isolation=False,
        install_args=["--group", "catalyst"],
        pytest_args=["-n0", "test/python/plugins/qdmi_pennylane"],
    )


@nox.session(reuse_venv=True, venv_backend="uv", python=PYTHON_ALL_VERSIONS)
def qiskit(session: nox.Session) -> None:
    """Test against Qiskit's main branch."""
    mqt.nox.qiskit(session, build_isolation=False)


@nox.session(name="catalyst-dev", python="3.14", reuse_venv=True)
def catalyst_dev(session: nox.Session) -> None:
    """Run the Catalyst integration tests with development builds of Catalyst and PennyLane.

    Set CATALYST_WHEEL to an official wheel artifact on platforms without
    TestPyPI nightly wheels, such as Linux aarch64.
    """
    mqt.nox.utils.install(session, build_isolation=False, groups=["test"])
    session.run(
        "uv",
        "run",
        "--no-sync",
        "--prerelease=allow",
        "--with",
        os.environ.get("CATALYST_WHEEL", "pennylane-catalyst>=0.16.0.dev0"),
        "--index=https://test.pypi.org/simple",
        # TestPyPI also contains stale releases of dependencies such as xdsl.
        "--index-strategy=unsafe-best-match",
        "pytest",
        "-n0",
        "test/python/plugins/qdmi_pennylane",
        *session.posargs,
        "--cov-config=pyproject.toml",
    )


@nox.session(name="qiskit-compat", python="3.11", reuse_venv=True, venv_backend="uv")
@nox.parametrize("qiskit_minor", ["2.5"])
def qiskit_compat(session: nox.Session, qiskit_minor: str) -> None:
    """Test compiler integration against older supported Qiskit minors."""
    mqt.nox.utils.install(session, build_isolation=False, groups=["test"])
    session.run(
        "uv",
        "run",
        "--no-sync",
        "--with",
        f"qiskit~={qiskit_minor}.0",
        "pytest",
        "test/python/test_mlir_qiskit_translation.py",
        "test/python/test_mlir_qiskit_target.py",
        "test/python/test_mlir_parameter_binding.py",
        "test/python/test_mlir_loops.py",
        "test/python/test_mlir_integer_interchange.py",
        *session.posargs,
        "--cov-config=pyproject.toml",
    )


@nox.session(python="3.14", reuse_venv=True)
def docs(session: nox.Session) -> None:
    """Build the docs.

    Use ``--non-interactive`` to avoid serving.
    Pass ``-b linkcheck`` to check links.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("-b", dest="builder", default="html", help="Build target (default: html)")
    args, posargs = parser.parse_known_args(session.posargs)

    # MyST executes the README's sole Python block as the getting-started example.
    _, example = Path("README.md").read_text(encoding="utf-8").split("```python\n")
    example_file = Path("docs/_build/readme_example.py")
    example_file.parent.mkdir(parents=True, exist_ok=True)
    example_file.write_text(example.split("\n```", maxsplit=1)[0] + "\n", encoding="utf-8")

    # Retain packaged devices while excluding host file and inline configuration.
    registry = Path(session.create_tmp()) / "qdmi.json"
    registry.write_text('{"schema-version": 1, "qdmi": {"devices": []}}', encoding="utf-8")

    serve = args.builder == "html" and session.interactive
    if serve:
        session.install("sphinx-autobuild")

    env = {
        "UV_PROJECT_ENVIRONMENT": session.virtualenv.location,
        "MQT_CORE_QDMI_CONFIG_FILE": str(registry.resolve()),
        "MQT_CORE_QDMI_CONFIG_JSON": registry.read_text(encoding="utf-8"),
        # Let scikit-build-core generate the MLIR reference pages while it
        # builds the extension used to execute the documentation examples.
        "SKBUILD_CMAKE_ARGS": "-DBUILD_MQT_CORE_DOCUMENTATION=ON",
    }

    session.run(
        "uv",
        "sync",
        "--inexact",
        "--only-group",
        "build",
        "--only-group",
        "docs",
        env=env,
    )
    session.run(
        "uv",
        "run",
        "--no-dev",  # do not auto-install dev dependencies
        "--no-build-isolation-package",
        "mqt-core",  # build the project without isolation
        "--reinstall-package",
        "mqt-core",  # apply documentation CMake options instead of a cached wheel
        "sphinx-autobuild" if serve else "sphinx-build",
        "-n",  # nitpicky mode
        "-T",  # full tracebacks
        "-E",  # refresh references to the regenerated Doxygen inventory
        "-W",  # fail the session if documentation diagnostics are emitted
        f"-b={args.builder}",
        "-d",
        f"docs/_build/doctrees/{args.builder}",  # keep build caches out of published artifacts
        "docs",
        f"docs/_build/{args.builder}",
        *posargs,
        env=env,
    )

    if args.builder == "html" and not serve:
        session.run("python", "scripts/check_docs_links.py", "docs/_build/html")


@nox.session(reuse_venv=True, venv_backend="uv")
def stubs(session: nox.Session) -> None:
    """Generate type stubs for Python bindings using nanobind."""
    mqt.nox.stubs(
        session,
        modules=["mqt.core._core", "mqt.core.bench", "mqt.core.dd", "mqt.core.qdmi", "mqt.core.mlir"],
        stubgen_args=["--pattern-file", "bindings/patterns.txt"],
    )


if __name__ == "__main__":
    nox.main()
