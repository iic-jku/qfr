/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Placement.h"

#include "gtest/gtest.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstddef>

using namespace mlir;
using namespace mlir::qco;

TEST(TopologyEmbedding, MatchBruteForceOnEveryFiveWireGraph) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(5,
                             CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {0, 2}, {1, 2}, {1, 3}, {3, 4}}),
                             CompilerTarget::NativeOperations::unrestricted()));
  for (unsigned mask = 0; mask < (1U << 10U); ++mask) {
    SCOPED_TRACE(mask);
    SmallVector<SmallVector<size_t>, 0> graph(5);
    unsigned bit = 0;
    for (size_t a = 0; a < graph.size(); ++a) {
      for (size_t b = 0; b < a; ++b, ++bit) {
        if ((mask & (1U << bit)) != 0) {
          graph[a].push_back(b);
          graph[b].push_back(a);
        }
      }
    }
    const auto embeds = [&](const auto& layout) {
      for (const auto [wire, neighbors] : llvm::enumerate(graph)) {
        for (const auto other : neighbors) {
          if (!target.areAdjacent(layout[wire], layout[other])) {
            return false;
          }
        }
      }
      return true;
    };
    auto permutation = llvm::to_vector(llvm::seq(graph.size()));
    const auto sites = permutation;
    while (!embeds(permutation) &&
           std::ranges::next_permutation(permutation).found) {
    }
    auto result = findTopologyLayout(graph, target, 100000);
    ASSERT_EQ(result.has_value(), embeds(permutation));
    if (result) {
      ASSERT_TRUE(std::ranges::is_permutation(*result, sites));
      EXPECT_TRUE(embeds(*result));
    }
  }
}

TEST(TopologyEmbedding, ChargeIdleWiresOnceAndCompleteUnusedSites) {
  SmallVector<CompilerTarget::Coupling> edges;
  for (size_t wire = 1; wire < 100; ++wire) {
    edges.emplace_back(0, wire);
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      100, CompilerTarget::Connectivity::fromCouplings(edges),
      CompilerTarget::NativeOperations::unrestricted()));
  SmallVector<SmallVector<size_t>, 0> graph(90);
  for (size_t leaf = 1; leaf <= 3; ++leaf) {
    graph[leaf].push_back(0);
    graph[0].push_back(leaf);
  }
  EXPECT_FALSE(findTopologyLayout(graph, target, graph.size() - 1));
  auto layout = findTopologyLayout(graph, target, 100);
  ASSERT_TRUE(layout);
  ASSERT_TRUE(std::ranges::is_permutation(
      *layout, llvm::to_vector(llvm::seq(target.numSites()))));
  for (const auto leaf : graph[0]) {
    EXPECT_TRUE(target.areAdjacent((*layout)[0], (*layout)[leaf]));
  }
}

TEST(TopologyEmbedding, EnumerationStreamsCompleteLayoutsWithinBudget) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const SmallVector<SmallVector<size_t>> graph{{1}, {0}};
  SmallVector<SmallVector<size_t>> layouts;
  const auto visit = [&](ArrayRef<size_t> layout) {
    layouts.emplace_back(layout.begin(), layout.end());
    return layouts.size() == 3;
  };
  enumerateTopologyLayouts(graph, target, 1, visit);
  EXPECT_TRUE(layouts.empty());
  enumerateTopologyLayouts(graph, target, 100, visit);
  ASSERT_EQ(layouts.size(), 3);
  for (const auto& layout : layouts) {
    ASSERT_EQ(layout.size(), 2);
    EXPECT_NE(layout[0], layout[1]);
    EXPECT_LT(layout[0], 3);
    EXPECT_LT(layout[1], 3);
  }
  llvm::sort(layouts);
  EXPECT_EQ(std::ranges::adjacent_find(layouts), layouts.end());
  const auto explicitTarget = llvm::cantFail(
      CompilerTarget::create(5,
                             CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {1, 2}, {2, 3}, {0, 3}, {3, 4}}),
                             CompilerTarget::NativeOperations::unrestricted()));
  const SmallVector<SmallVector<size_t>> disconnected{{1}, {0, 2}, {1}, {}};
  layouts.clear();
  enumerateTopologyLayouts(disconnected, explicitTarget, 100000,
                           [&](ArrayRef<size_t> layout) {
                             layouts.emplace_back(layout.begin(), layout.end());
                             return false;
                           });
  llvm::sort(layouts);
  auto sites = llvm::to_vector(llvm::seq(explicitTarget.numSites()));
  SmallVector<SmallVector<size_t>> expected;
  do {
    if (explicitTarget.areAdjacent(sites[0], sites[1]) &&
        explicitTarget.areAdjacent(sites[1], sites[2])) {
      expected.emplace_back(sites.begin(), sites.begin() + disconnected.size());
    }
  } while (std::ranges::next_permutation(sites).found);
  EXPECT_EQ(layouts, expected);
}
