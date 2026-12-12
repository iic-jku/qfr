/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/CachedEdge.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Export.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

using llvm::createStringError;
using llvm::Expected;
using llvm::StringRef;

namespace dd {

namespace {
// Visit each node after its children, in edge order. An explicit stack
// keeps the call stack independent of the number of qubits.
template <class Node, class Result, class Visit>
Result postorder(const Node* root, Result terminal, Visit visit) {
  if (root == nullptr) {
    return terminal;
  }
  struct Frame {
    const Node* node;
    size_t next = 0;
  };
  llvm::SmallDenseMap<const Node*, Result> results;
  results.try_emplace(nullptr, terminal);
  llvm::SmallVector<Frame> pending;
  pending.push_back({root});
  while (!pending.empty()) {
    auto& [node, next] = pending.back();
    if (next < node->e.size()) {
      const auto* child = node->e[next++].p;
      if (!results.contains(child)) {
        pending.push_back({child});
      }
    } else {
      results.try_emplace(node, visit(*node, results));
      pending.pop_back();
    }
  }
  return results.lookup(root);
}

template <class Node>
void serializeDD(const Edge<Node>& root, llvm::raw_ostream& os, bool binary) {
  const auto write = [&os](const auto& value) {
    os.write(reinterpret_cast<const char*>(&value), sizeof(value));
  };
  if (binary) {
    write(SERIALIZATION_VERSION);
    root.w.writeBinary(os);
  } else {
    constexpr int precision =
        IsVector<Node> ? 16 : std::numeric_limits<fp>::max_digits10;
    os << SERIALIZATION_VERSION << "\n"
       << root.w.toString(false, precision) << "\n";
  }

  int64_t nextIndex = 0;
  postorder(root.p, int64_t{-1}, [&](const Node& node, const auto& indices) {
    const auto index = nextIndex++;
    if (binary) {
      write(index);
      write(node.v);
      for (const auto& edge : node.e) {
        write(indices.lookup(edge.p));
        edge.w.writeBinary(os);
      }
    } else {
      os << index << " " << static_cast<size_t>(node.v);
      for (const auto& edge : node.e) {
        os << " (";
        if (!edge.w.approximatelyZero()) {
          os << indices.lookup(edge.p) << " " << edge.w.toString(false, 16);
        }
        os << ")";
      }
      os << "\n";
    }
    return index;
  });
}
} // namespace

void serialize(const vEdge& basic, llvm::raw_ostream& os, bool writeBinary) {
  serializeDD(basic, os, writeBinary);
}

void serialize(const mEdge& basic, llvm::raw_ostream& os, bool writeBinary) {
  serializeDD(basic, os, writeBinary);
}

template <class Node> Edge<Node> Package::transfer(Edge<Node>& original) {
  const auto root = postorder(
      original.p, Edge<Node>::one(),
      [this](const Node& node, const auto& copies) {
        std::array<Edge<Node>, std::tuple_size_v<decltype(Node::e)>> edges{};
        for (size_t i = 0; i < edges.size(); ++i) {
          const auto& edge = node.e[i];
          const auto child = copies.lookup(edge.p);
          const auto weight =
              cn.lookup(static_cast<ComplexValue>(child.w) * edge.w);
          edges[i] = weight.exactlyZero()
                         ? Edge<Node>::zero()
                         : Edge<Node>{.p = child.p, .w = weight};
        }
        return makeDDNode(node.v, edges);
      });
  return cn.lookup(
      CachedEdge<Node>{root.p, static_cast<ComplexValue>(root.w) * original.w});
}

template vEdge Package::transfer(vEdge&);
template mEdge Package::transfer(mEdge&);

namespace {
bool splitWeight(StringRef text, StringRef& real, StringRef& imaginary) {
  static constexpr auto NUMBER =
      R"(([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?)";
  static const llvm::Regex IMAGINARY_ONLY("^ ?[+-]? ?(" + std::string(NUMBER) +
                                          ")?[iI]$");
  static const llvm::Regex COMPLEX("^([+-]?" + std::string(NUMBER) +
                                   ")( ?[+-] ?(" + NUMBER + ")?[iI])?$");
  if (IMAGINARY_ONLY.match(text)) {
    real = {};
    imaginary = text;
    return true;
  }
  llvm::SmallVector<StringRef, 10> parts;
  if (!COMPLEX.match(text, &parts)) {
    return false;
  }
  real = parts[1];
  imaginary = parts[5];
  return true;
}
} // namespace

template <class Node, class Edge, size_t N>
Expected<Edge> Package::deserialize(StringRef data, const bool readBinary) {
  auto result = CachedEdge<Node>::one();
  ComplexValue rootweight{};
  // Normalization can move weight onto the incoming edge or remove an
  // identity level. Validate links against the levels in the input.
  struct Record {
    Qubit level;
    CachedEdge<Node> edge;
  };
  std::unordered_map<int64_t, Record> nodes;
  const auto deserializeNode =
      [&](int64_t index, Qubit level, const std::array<int64_t, N>& indices,
          const std::array<ComplexValue, N>& weights) -> llvm::Error {
    if (index < 0 || level >= qubits() || nodes.contains(index)) {
      return createStringError(std::errc::state_not_recoverable,
                               "Invalid serialized DD node index or qubit.");
    }
    std::array<CachedEdge<Node>, N> edges{};
    for (size_t i = 0; i < N; ++i) {
      if (indices[i] == -2) {
        continue;
      }
      size_t childWidth = 0;
      auto child = CachedEdge<Node>::one();
      if (indices[i] != -1) {
        const auto it = nodes.find(indices[i]);
        if (it == nodes.end() || it->second.level >= level) {
          return createStringError(std::errc::state_not_recoverable,
                                   "Serialized DD edges must refer to "
                                   "preceding nodes on lower qubits.");
        }
        childWidth = static_cast<size_t>(it->second.level) + 1;
        child = it->second.edge;
      }
      if constexpr (IsVector<Node>) {
        if (!weights[i].exactlyZero() && childWidth != level) {
          return createStringError(std::errc::state_not_recoverable,
                                   "Serialized vector DD edges must follow "
                                   "consecutive qubit levels.");
        }
      }
      const auto weight =
          child.w.exactlyOne() ? weights[i] : weights[i] * child.w;
      if (!std::isfinite(weight.r) || !std::isfinite(weight.i)) {
        return createStringError(std::errc::state_not_recoverable,
                                 "Serialized DD weights must be finite.");
      }
      edges[i] = {child.p, weight};
    }
    // Restoring child scales can produce finite vector components whose
    // squares overflow. Normalize at a common power-of-two scale in that case.
    const auto scale = [&edges] {
      if constexpr (IsVector<Node>) {
        const auto largest = std::max({
            std::abs(edges[0].w.r),
            std::abs(edges[0].w.i),
            std::abs(edges[1].w.r),
            std::abs(edges[1].w.i),
        });
        if (largest >= std::sqrt(std::numeric_limits<fp>::max()) / 2.) {
          return std::scalbn(1., std::ilogb(largest));
        }
      }
      return 1.;
    }();
    if (scale != 1.) {
      for (auto& edge : edges) {
        edge.w = edge.w / scale;
      }
    }
    result = makeDDNode(level, edges);
    result.w *= scale;
    if (!std::isfinite(result.w.r) || !std::isfinite(result.w.i)) {
      return createStringError(std::errc::state_not_recoverable,
                               "Serialized DD node weight overflow.");
    }
    nodes.try_emplace(index, level, result);
    return llvm::Error::success();
  };
  const auto invalid = [] {
    return createStringError(std::errc::state_not_recoverable,
                             "Invalid or truncated serialized DD.");
  };
  const auto read = [&data]<class T>(T& value) {
    if (data.size() < sizeof(T)) {
      return false;
    }
    const auto bytes = data.take_front(sizeof(T));
    std::memcpy(&value, bytes.data(), bytes.size());
    data = data.drop_front(sizeof(T));
    return true;
  };
  const auto readLine = [&data](StringRef& line) {
    if (data.empty()) {
      return false;
    }
    const auto parts = data.split('\n');
    line = parts.first;
    data = parts.second;
    return true;
  };
  if (readBinary) {
    std::remove_const_t<decltype(SERIALIZATION_VERSION)> version{};
    if (!read(version) || version != SERIALIZATION_VERSION ||
        !read(rootweight.r) || !read(rootweight.i) ||
        !std::isfinite(rootweight.r) || !std::isfinite(rootweight.i)) {
      return invalid();
    }
    while (!data.empty()) {
      int64_t index{};
      Qubit wire{};
      std::array<int64_t, N> indices{};
      std::array<ComplexValue, N> weights{};
      if (!read(index) || !read(wire)) {
        return invalid();
      }
      for (size_t i = 0; i < N; ++i) {
        if (!read(indices[i]) || !read(weights[i].r) || !read(weights[i].i)) {
          return invalid();
        }
      }
      if (auto error = deserializeNode(index, wire, indices, weights)) {
        return error;
      }
    }
  } else {
    StringRef line;
    if (!readLine(line)) {
      return invalid();
    }
    auto versionText = line.ltrim(" \t\n\v\f\r");
    const bool hadPlus = versionText.consume_front("+");
    if (versionText.empty() || (hadPlus && versionText.starts_with("-"))) {
      return createStringError(std::errc::invalid_argument,
                               "Invalid serialized DD version.");
    }
    int version{};
    const auto parsed =
        std::from_chars(versionText.begin(), versionText.end(), version);
    if (parsed.ec != std::errc{}) {
      return createStringError(parsed.ec, "Invalid serialized DD version.");
    }
    if (parsed.ptr != versionText.end() ||
        std::cmp_not_equal(version, SERIALIZATION_VERSION)) {
      return invalid();
    }

    static const llvm::Regex LINE_REGEX([] {
      std::string pattern = "^([0-9]+) ([0-9]+)";
      for (size_t i = 0; i < N; ++i) {
        pattern += R"( \(((-?[0-9]+) ([^()]*))?\))";
      }
      return pattern + " *(#[^\r]*)?$";
    }());
    llvm::SmallVector<StringRef, 16> match;
    StringRef real;
    StringRef imaginary;
    if (!readLine(line) || !splitWeight(line, real, imaginary)) {
      return invalid();
    }
    if (auto error = rootweight.fromString(real, imaginary)) {
      return error;
    }
    while (readLine(line)) {
      if (line.empty()) {
        continue;
      }
      if (!LINE_REGEX.match(line, &match)) {
        return invalid();
      }
      int64_t index{};
      uint64_t wire{};
      if (match[1].getAsInteger(10, index) || match[2].getAsInteger(10, wire)) {
        return createStringError(std::errc::result_out_of_range,
                                 "Serialized DD index is out of range.");
      }
      if (wire >= qubits()) {
        return invalid();
      }
      std::array<int64_t, N> indices{};
      indices.fill(-2);
      std::array<ComplexValue, N> weights{};
      for (size_t i = 0, group = 3; i < N; ++i, group += 3) {
        if (match[group].empty()) {
          continue;
        }
        if (!splitWeight(match[group + 2], real, imaginary)) {
          return invalid();
        }
        if (match[group + 1].getAsInteger(10, indices[i])) {
          return createStringError(std::errc::result_out_of_range,
                                   "Serialized DD edge index is out of range.");
        }
        if (auto error = weights[i].fromString(real, imaginary)) {
          return error;
        }
      }
      if (auto error = deserializeNode(index, static_cast<Qubit>(wire), indices,
                                       weights)) {
        return error;
      }
    }
  }
  result.w = result.w * rootweight;
  if (!std::isfinite(result.w.r) || !std::isfinite(result.w.i)) {
    return invalid();
  }
  return cn.lookup(result);
}

template <class Node, class Edge>
Expected<Edge> Package::deserializeFile(StringRef inputFilename,
                                        const bool readBinary) {
  auto input = llvm::MemoryBuffer::getFile(inputFilename);
  if (!input) {
    return createStringError(
        std::errc::io_error, "Cannot open serialized file: %s: %s",
        inputFilename.str().c_str(), input.getError().message().c_str());
  }
  return deserialize<Node>((*input)->getBuffer(), readBinary);
}

template Expected<vEdge> Package::deserialize<vNode>(StringRef, bool);
template Expected<mEdge> Package::deserialize<mNode>(StringRef, bool);
template Expected<vEdge> Package::deserializeFile<vNode>(StringRef, bool);
template Expected<mEdge> Package::deserializeFile<mNode>(StringRef, bool);

} // namespace dd
