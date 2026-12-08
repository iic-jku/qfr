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

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace qdmi::dd {
struct OperationInfo {
  const char* name{};
  std::size_t numSites{};
  std::size_t numParams{};
  bool isVariadic = false;
  bool supportsArbitraryPositiveControls = false;
};

constexpr auto controllableOperation(const char* name, const size_t numSites,
                                     const size_t numParams) -> OperationInfo {
  return OperationInfo{
      .name = name,
      .numSites = numSites,
      .numParams = numParams,
      .supportsArbitraryPositiveControls = true,
  };
}

inline constexpr std::array OPERATIONS{
    OperationInfo{.name = "gphase", .numSites = 0, .numParams = 1},
    controllableOperation("i", 1, 0),
    controllableOperation("x", 1, 0),
    OperationInfo{.name = "cx", .numSites = 2, .numParams = 0},
    OperationInfo{.name = "ccx", .numSites = 3, .numParams = 0},
    OperationInfo{
        .name = "mcx",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
    controllableOperation("y", 1, 0),
    OperationInfo{.name = "cy", .numSites = 2, .numParams = 0},
    controllableOperation("z", 1, 0),
    OperationInfo{.name = "cz", .numSites = 2, .numParams = 0},
    OperationInfo{.name = "ccz", .numSites = 3, .numParams = 0},
    controllableOperation("h", 1, 0),
    OperationInfo{.name = "ch", .numSites = 2, .numParams = 0},
    controllableOperation("s", 1, 0),
    OperationInfo{.name = "cs", .numSites = 2, .numParams = 0},
    controllableOperation("sdg", 1, 0),
    OperationInfo{.name = "csdg", .numSites = 2, .numParams = 0},
    controllableOperation("t", 1, 0),
    controllableOperation("tdg", 1, 0),
    controllableOperation("sx", 1, 0),
    OperationInfo{.name = "csx", .numSites = 2, .numParams = 0},
    controllableOperation("sxdg", 1, 0),
    OperationInfo{.name = "gpi", .numSites = 1, .numParams = 1},
    OperationInfo{.name = "gpi2", .numSites = 1, .numParams = 1},
    controllableOperation("r", 1, 2),
    controllableOperation("rx", 1, 1),
    OperationInfo{.name = "crx", .numSites = 2, .numParams = 1},
    controllableOperation("ry", 1, 1),
    OperationInfo{.name = "cry", .numSites = 2, .numParams = 1},
    controllableOperation("rz", 1, 1),
    OperationInfo{.name = "crz", .numSites = 2, .numParams = 1},
    controllableOperation("p", 1, 1),
    OperationInfo{.name = "cp", .numSites = 2, .numParams = 1},
    OperationInfo{
        .name = "mcp",
        .numSites = 0,
        .numParams = 1,
        .isVariadic = true,
    },
    OperationInfo{.name = "u1", .numSites = 1, .numParams = 1},
    OperationInfo{.name = "cu1", .numSites = 2, .numParams = 1},
    controllableOperation("u2", 1, 2),
    controllableOperation("u", 1, 3),
    OperationInfo{.name = "u3", .numSites = 1, .numParams = 3},
    OperationInfo{.name = "cu3", .numSites = 2, .numParams = 3},
    controllableOperation("swap", 2, 0),
    OperationInfo{.name = "cswap", .numSites = 3, .numParams = 0},
    controllableOperation("iswap", 2, 0),
    OperationInfo{.name = "sqrt_iswap", .numSites = 2, .numParams = 0},
    controllableOperation("dcx", 2, 0),
    controllableOperation("ecr", 2, 0),
    controllableOperation("rxx", 2, 1),
    controllableOperation("ryy", 2, 1),
    controllableOperation("rzz", 2, 1),
    controllableOperation("rzx", 2, 1),
    controllableOperation("xx_minus_yy", 2, 2),
    controllableOperation("xx_plus_yy", 2, 2),
    controllableOperation("rccx", 3, 0),
    OperationInfo{.name = "measure", .numSites = 1, .numParams = 0},
    OperationInfo{.name = "reset", .numSites = 1, .numParams = 0},
    OperationInfo{
        .name = "barrier",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
    OperationInfo{
        .name = "if_else",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
    OperationInfo{
        .name = "for_loop",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
    OperationInfo{
        .name = "while_loop",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
    OperationInfo{
        .name = "switch_case",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
    OperationInfo{
        .name = "break_loop",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
    OperationInfo{
        .name = "store",
        .numSites = 0,
        .numParams = 0,
    },
    OperationInfo{
        .name = "continue_loop",
        .numSites = 0,
        .numParams = 0,
        .isVariadic = true,
    },
};

[[nodiscard]] inline bool supportsFixedOperation(std::string_view name,
                                                 std::size_t parameters,
                                                 std::size_t sites) {
  return std::ranges::any_of(OPERATIONS, [&](const auto& operation) {
    return !operation.isVariadic && name == operation.name &&
           parameters == operation.numParams && sites == operation.numSites;
  });
}
} // namespace qdmi::dd
