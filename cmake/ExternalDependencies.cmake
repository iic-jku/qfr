# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# Declare all external dependencies and make sure that they are available.

include(FetchContent)
include(CMakeDependentOption)
set(FETCH_PACKAGES "")

# Each cibuildwheel run starts with an empty stamp directory. Its wheels share
# dependency sources even when isolated Python environments reset CMake's cache.
if(PROJECT_IS_TOP_LEVEL AND "$ENV{CIBUILDWHEEL}" STREQUAL "1")
  cmake_path(HASH FETCHCONTENT_BASE_DIR _deps_key)
  set(_wheel_stamp "${PROJECT_SOURCE_DIR}/build/cibuildwheel-stamps/${_deps_key}")
  if(IS_DIRECTORY "${FETCHCONTENT_BASE_DIR}" AND EXISTS "${_wheel_stamp}")
    set(FETCHCONTENT_FULLY_DISCONNECTED ON)
  endif()
  file(GENERATE OUTPUT "${_wheel_stamp}" CONTENT "")
endif()

if(BUILD_MQT_CORE_BINDINGS)
  # Detect the installed nanobind package and import it into CMake
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
endif()

# Use the reader fix until https://github.com/unitaryfoundation/jeff-mlir/pull/128 is merged.
fetchcontent_declare(
  jeff-mlir
  GIT_REPOSITORY https://github.com/unitaryfoundation/jeff-mlir.git
  GIT_TAG fb75d251254cfd13f647e0a9fb0f370d1e92e3fe
  EXCLUDE_FROM_ALL)
block()
  # Cap'n Proto defines a global `check` target when BUILD_TESTING is enabled.
  # Keep the embedding project's test setting out of this dependency.
  set(BUILD_TESTING OFF)
  # jeff's transitive Cap'n Proto dependency contains source files that cannot share a unity
  # translation unit. Keep the complete dependency subtree out of unity builds.
  set(CMAKE_UNITY_BUILD OFF)
  # Cap'n Proto requires compiler extensions.
  set(CMAKE_CXX_EXTENSIONS ON)
  fetchcontent_makeavailable(jeff-mlir)
endblock()
if(MSVC AND TARGET capnp)
  # shortcut: Cap'n Proto has GCC-only pragmas; remove when guarded upstream.
  target_compile_options(capnp PRIVATE /wd4068)
endif()

if(BUILD_MQT_CORE_TESTS)
  set(GTEST_VERSION 1.18.0 CACHE STRING "Minimum installed GoogleTest version")
  # renovate: datasource=github-tags depName=google/googletest
  set(GTEST_REV
      "063de7e9578f82b369302001269680b4b1553359" # tag=v1.18.0
      CACHE STRING "GoogleTest source revision")
  fetchcontent_declare(
    googletest
    URL https://github.com/google/googletest/archive/${GTEST_REV}.tar.gz
    EXCLUDE_FROM_ALL
    FIND_PACKAGE_ARGS ${GTEST_VERSION} NAMES GTest)
  list(APPEND FETCH_PACKAGES googletest)
endif()

set(QDMI_MINIMUM_VERSION 1.4.1)
set(QDMI_REV "f39e7083725b42e48e1ad2a6c6e8ab3ae76f4c95"
    CACHE STRING "QDMI identifier (tag, branch or commit hash)")
set(QDMI_REPO_OWNER "Munich-Quantum-Software-Stack"
    CACHE STRING "QDMI repository owner (change when using a fork)")
cmake_dependent_option(INSTALL_QDMI "Install QDMI library" ON "MQT_CORE_INSTALL" OFF)
fetchcontent_declare(
  qdmi
  GIT_REPOSITORY https://github.com/${QDMI_REPO_OWNER}/qdmi.git
  GIT_TAG ${QDMI_REV})
list(APPEND FETCH_PACKAGES qdmi)

fetchcontent_makeavailable(${FETCH_PACKAGES})
