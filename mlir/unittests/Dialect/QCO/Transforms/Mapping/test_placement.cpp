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
    SmallVector<SmallVector<Interaction>, 0> graph(5);
    unsigned bit = 0;
    for (size_t a = 0; a < graph.size(); ++a) {
      for (size_t b = 0; b < a; ++b, ++bit) {
        if ((mask & (1U << bit)) != 0) {
          graph[a].emplace_back(b, 1);
          graph[b].emplace_back(a, 1);
        }
      }
    }
    const auto embeds = [&](const auto& layout) {
      for (const auto [wire, neighbors] : llvm::enumerate(graph)) {
        for (const auto& other : neighbors) {
          if (!target.areAdjacent(layout[wire], layout[other.neighbor])) {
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
    size_t budget = 100'000;
    auto result = findTopologyLayout(graph, target, budget);
    ASSERT_EQ(result.has_value(), embeds(permutation));
    if (result) {
      ASSERT_TRUE(std::ranges::is_permutation(*result, sites));
      EXPECT_TRUE(embeds(*result));
    }
  }
}

TEST(TopologyEmbedding, ReuseRemainingBudgetForFrequentEdges) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
      CompilerTarget::NativeOperations::unrestricted()));
  // The triangle passes the degree check but cannot fit on a line.
  SmallVector<SmallVector<Interaction>, 0> graph{
      {{.neighbor = 1, .weight = 2}, {.neighbor = 2, .weight = 2}},
      {{.neighbor = 0, .weight = 2}, {.neighbor = 2, .weight = 1}},
      {{.neighbor = 0, .weight = 2}, {.neighbor = 1, .weight = 1}},
  };
  size_t budget = 100;
  EXPECT_FALSE(findTopologyLayout(graph, target, budget));
  EXPECT_LT(budget, 100U);
  auto layout = findTopologyLayout(graph, target, budget, /*cutoff=*/1);
  ASSERT_TRUE(layout);
  EXPECT_TRUE(std::ranges::is_permutation(
      *layout, llvm::to_vector(llvm::seq(target.numSites()))));
  EXPECT_TRUE(target.areAdjacent((*layout)[0], (*layout)[1]));
  EXPECT_TRUE(target.areAdjacent((*layout)[0], (*layout)[2]));
}

TEST(TopologyEmbedding, ChargeIdleWiresOnceAndCompleteUnusedSites) {
  SmallVector<CompilerTarget::Coupling> edges;
  for (size_t wire = 1; wire < 100; ++wire) {
    edges.emplace_back(0, wire);
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      100, CompilerTarget::Connectivity::fromCouplings(edges),
      CompilerTarget::NativeOperations::unrestricted()));
  SmallVector<SmallVector<Interaction>, 0> graph(90);
  for (size_t leaf = 1; leaf <= 3; ++leaf) {
    graph[leaf].emplace_back(0, 1);
    graph[0].emplace_back(leaf, 1);
  }
  size_t budget = graph.size() - 1;
  EXPECT_FALSE(findTopologyLayout(graph, target, budget));
  budget = 100;
  auto layout = findTopologyLayout(graph, target, budget);
  ASSERT_TRUE(layout);
  EXPECT_LE(budget, 100U - graph.size());
  ASSERT_TRUE(std::ranges::is_permutation(
      *layout, llvm::to_vector(llvm::seq(target.numSites()))));
  for (const auto& leaf : graph[0]) {
    EXPECT_TRUE(target.areAdjacent((*layout)[0], (*layout)[leaf.neighbor]));
  }
}
