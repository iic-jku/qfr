/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "ResonatorScheduler.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

namespace mlir::resonator {

namespace {

using Patch = SmallVector<size_t>;

} // namespace

// Even patches hold single-site gates and odd patches hold commuting CZs.
static std::vector<Patch> buildPatches(ArrayRef<Gate> gates) {
  struct Layers {
    size_t lastSingle = 0;
    size_t nextSingle = 0;
  };
  DenseMap<uint64_t, Layers> layers;
  std::vector<Patch> patches;
  for (size_t i = 0; i < gates.size(); ++i) {
    const auto& [a, b] = gates[i];
    // Insert both sites before taking references into the dense map.
    if (b) {
      layers.try_emplace(*b);
    }
    auto& left = layers[a];
    auto layer = left.nextSingle;
    if (b) {
      auto& right = layers.at(*b);
      layer = std::max(left.lastSingle, right.lastSingle) + 1;
      left.nextSingle = std::max(left.nextSingle, layer + 1);
      right.nextSingle = std::max(right.nextSingle, layer + 1);
    } else {
      left.lastSingle = layer;
    }
    if (layer >= patches.size()) {
      patches.resize(layer + 1);
    }
    patches[layer].push_back(i);
  }
  return patches;
}

static void
scheduleCZPatch(ArrayRef<Gate> gates, ArrayRef<size_t> patch,
                const DenseSet<uint64_t>& bridges,
                std::optional<uint64_t>& resident,
                function_ref<void(size_t, std::optional<uint64_t>)> visit) {
  const auto& first = gates[patch.front()];
  if (llvm::all_of(patch.drop_front(), [&](size_t index) {
        const auto& gate = gates[index];
        return (first.a == gate.a && first.b == gate.b) ||
               (first.a == gate.b && first.b == gate.a);
      })) {
    // All CZs use the same pair. Reuse an occupied endpoint first, then
    // prefer one that can bridge the following rotation patch.
    if (resident != first.a && resident != first.b) {
      resident = !bridges.contains(first.a) && bridges.contains(*first.b)
                     ? *first.b
                     : first.a;
    }
    for (const auto index : patch) {
      visit(index, resident);
    }
    return;
  }
  struct Bucket {
    // Keep entries in the per-site map compact. Most sites have few edges.
    SmallVector<size_t, 4> edges;
    size_t degree = 0;
    bool emitted = false;
  };
  llvm::MapVector<uint64_t, Bucket> buckets;
  for (const auto index : patch) {
    const auto& [a, b] = gates[index];
    for (const auto site : {a, *b}) {
      buckets[site].edges.push_back(index);
    }
  }

  // Degrees only decrease. Each covered edge adds at most one entry to a
  // lower degree bin. MapVector breaks initial ties in circuit order.
  std::vector<SmallVector<uint64_t, 2>> byDegree;
  for (auto& [site, bucket] : buckets) {
    bucket.degree = bucket.edges.size();
    if (bucket.degree >= byDegree.size()) {
      byDegree.resize(bucket.degree + 1);
    }
    byDegree[bucket.degree].push_back(site);
  }

  // Covering a site removes its edges from the remaining degrees. The bridge
  // is covered early but emits last, after other residents take shared CZs.
  const auto cover = [&](auto& entry, bool emit) {
    auto& [site, bucket] = entry;
    bucket.degree = 0;
    bucket.emitted = emit;
    for (const auto index : bucket.edges) {
      const auto& [a, b] = gates[index];
      const auto other = a == site ? *b : a;
      auto& peer = buckets.find(other)->second;
      if (emit && !peer.emitted) {
        resident = site;
        visit(index, resident);
      }
      if (peer.degree == 0) {
        continue;
      }
      if (--peer.degree != 0) {
        byDegree[peer.degree].push_back(other);
      }
    }
  };
  if (resident) {
    if (auto* it = buckets.find(*resident); it != buckets.end()) {
      cover(*it, true);
    }
  }

  auto* bridge = buckets.end();
  size_t bestDegree = 0;
  for (auto& entry : buckets) {
    if (entry.second.degree > bestDegree && bridges.contains(entry.first)) {
      bridge = &entry;
      bestDegree = entry.second.degree;
    }
  }
  if (bridge != buckets.end()) {
    cover(*bridge, false);
  }
  for (auto degree = byDegree.size() - 1; degree > 0; --degree) {
    for (const auto site : byDegree[degree]) {
      auto& entry = *buckets.find(site);
      if (entry.second.degree == degree) {
        cover(entry, true);
      }
    }
  }
  if (bridge != buckets.end()) {
    cover(*bridge, true);
  }
}

void forEachScheduledGate(
    ArrayRef<Gate> gates,
    function_ref<void(size_t, std::optional<uint64_t>)> visit) {
  const auto patches = buildPatches(gates);
  std::optional<uint64_t> resident;
  DenseSet<uint64_t> bridges;
  for (size_t p = 0; p < patches.size(); ++p) {
    const auto& patch = patches[p];
    if (p % 2 == 0) {
      for (const auto index : patch) {
        if (resident == gates[index].a) {
          resident.reset();
        }
        visit(index, resident);
      }
      continue;
    }
    bridges.clear();
    if (p + 2 < patches.size()) {
      for (const auto index : patches[p + 2]) {
        bridges.insert(gates[index].a);
        bridges.insert(*gates[index].b);
      }
      for (const auto index : patches[p + 1]) {
        bridges.erase(gates[index].a);
      }
    }
    scheduleCZPatch(gates, patch, bridges, resident, visit);
  }
}

} // namespace mlir::resonator
