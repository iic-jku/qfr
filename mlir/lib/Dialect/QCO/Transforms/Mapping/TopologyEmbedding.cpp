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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <optional>
#include <utility>

namespace mlir::qco {
namespace {
struct SearchStep {
  size_t wire;
  SmallVector<size_t> previous;
};
} // namespace

// Bind interacting wires first, preferring the most already-bound neighbors.
static SmallVector<SearchStep> planSearch(ArrayRef<SmallVector<size_t>> graph) {
  SmallVector<size_t> remaining;
  for (const auto [wire, neighbors] : llvm::enumerate(graph)) {
    if (!neighbors.empty()) {
      remaining.push_back(wire);
    }
  }
  SmallVector<size_t> bound(graph.size(), 0);
  llvm::BitVector selected(graph.size());
  SmallVector<SearchStep> steps;
  while (!remaining.empty()) {
    const auto rank = [&](size_t wire) {
      return std::pair{bound[wire], graph[wire].size()};
    };
    auto* const best = llvm::max_element(
        remaining, [&](size_t a, size_t b) { return rank(a) < rank(b); });
    const auto wire = *best;
    remaining.erase(best);
    auto& step = steps.emplace_back(SearchStep{wire, {}});
    for (const auto neighbor : graph[wire]) {
      if (selected[neighbor]) {
        step.previous.push_back(neighbor);
      }
      ++bound[neighbor];
    }
    selected.set(wire);
  }
  return steps;
}

std::optional<SmallVector<size_t>>
findTopologyLayout(ArrayRef<SmallVector<size_t>> graph,
                   const CompilerTarget& target, size_t budget) {
  if (graph.size() > target.numSites() || graph.size() > budget ||
      llvm::any_of(graph, [&](const auto& neighbors) {
        return neighbors.size() > target.maxDegree();
      })) {
    return std::nullopt;
  }
  auto sites = llvm::to_vector(llvm::seq(target.numSites()));
  if (target.connectivityKind() ==
      CompilerTarget::Connectivity::Kind::AllToAll) {
    return sites;
  }

  const auto steps = planSearch(graph);
  budget -= graph.size() - steps.size(); // Each idle wire takes one free site.
  SmallVector<size_t> layout(sites.size(), sites.size());
  llvm::BitVector used(sites.size());
  // Each frame borrows the untried suffix of a sorted neighbor list.
  SmallVector<ArrayRef<size_t>> candidates(steps.size() + 1);
  candidates.front() = sites;
  size_t depth = 0;
  while (depth < steps.size()) {
    auto& choices = candidates[depth];
    if (choices.empty()) {
      if (depth == 0) {
        return std::nullopt;
      }
      used.reset(layout[steps[--depth].wire]);
      continue;
    }
    if (budget == 0) {
      return std::nullopt;
    }
    --budget;
    const auto site = choices.front();
    choices = choices.drop_front();
    const auto& step = steps[depth];
    if (used[site] ||
        target.explicitNeighbours(site).size() < graph[step.wire].size() ||
        llvm::any_of(step.previous, [&](size_t neighbor) {
          return !target.areAdjacent(site, layout[neighbor]);
        })) {
      continue;
    }
    used.set(site);
    layout[step.wire] = site;
    ++depth;
    if (depth < steps.size()) {
      auto& next = candidates[depth];
      next = sites;
      for (const auto neighbor : steps[depth].previous) {
        const auto adjacent = target.explicitNeighbours(layout[neighbor]);
        if (adjacent.size() < next.size()) {
          next = adjacent;
        }
      }
    }
  }
  auto freeSite = used.find_first_unset();
  for (auto& site : layout) {
    if (site == sites.size()) {
      site = static_cast<size_t>(freeSite);
      freeSite = used.find_next_unset(freeSite);
    }
  }
  return layout;
}

} // namespace mlir::qco
