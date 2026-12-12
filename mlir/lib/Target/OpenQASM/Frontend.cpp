/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/OpenQASM/Frontend.h"

#include "mqt/Target/OpenQASM/Detail/OpenQASMLexer.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMParser.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSemantics.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"

#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/VirtualFileSystem.h"

#include <cstddef>
#include <iterator>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mlir::openqasm::frontend {

std::optional<double> getBuiltinConstant(llvm::StringRef name) {
  if (name == "pi" || name == "π") {
    return std::numbers::pi;
  }
  if (name == "tau" || name == "τ") {
    return 2.0 * std::numbers::pi;
  }
  if (name == "euler" || name == "ℇ") {
    return std::numbers::e;
  }
  return std::nullopt;
}

bool isValidIdentifier(llvm::StringRef name) {
  detail::Lexer lexer(name);
  const auto token = lexer.next();
  return token.kind == detail::TokenKind::Identifier &&
         token.identifier == name &&
         lexer.next().kind == detail::TokenKind::Eof &&
         !getBuiltinConstant(name);
}

namespace {

struct ParseArtifacts {
  std::unique_ptr<llvm::SourceMgr> sources;
  detail::SyntaxProgram syntax;
  std::vector<Diagnostic> diagnostics;
};

} // namespace

struct ParsedProgram::Impl {
  std::unique_ptr<llvm::SourceMgr> sources;
  detail::SyntaxProgram syntax;

  static ParseResult retain(ParseArtifacts parsed) {
    if (!parsed.sources) {
      return {.diagnostics = std::move(parsed.diagnostics)};
    }
    auto impl = std::make_unique<Impl>(std::move(parsed.sources),
                                       std::move(parsed.syntax));
    return {
        .program =
            std::unique_ptr<ParsedProgram>(new ParsedProgram(std::move(impl))),
    };
  }
};

ParsedProgram::ParsedProgram(std::unique_ptr<Impl> implementation)
    : impl(std::move(implementation)) {}
ParsedProgram::ParsedProgram(ParsedProgram&&) noexcept = default;
ParsedProgram& ParsedProgram::operator=(ParsedProgram&&) noexcept = default;
ParsedProgram::~ParsedProgram() = default;

namespace {

constexpr size_t INCLUDE_NESTING_LIMIT = 64;
constexpr size_t EXPANDED_STATEMENT_LIMIT = 100'000'000;
constexpr size_t INCLUDE_EXPANSION_LIMIT = 1'000'000;

} // namespace

static ParseArtifacts
parseBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer,
            const llvm::SourceMgr* providedSources = nullptr) {
  auto sources = std::make_unique<llvm::SourceMgr>();
  if (providedSources != nullptr) {
    sources->setVirtualFileSystem(providedSources->getVirtualFileSystem());
    sources->setIncludeDirs(
        std::vector<std::string>(providedSources->getIncludeDirs()));
  }
  const auto mainBufferId =
      sources->AddNewSourceBuffer(std::move(buffer), llvm::SMLoc());
  llvm::StringMap<const llvm::MemoryBuffer*> providedIncludeBuffers;
  if (providedSources != nullptr) {
    for (unsigned id = 2; id <= providedSources->getNumBuffers(); ++id) {
      const auto* included = providedSources->getMemoryBuffer(id);
      providedIncludeBuffers.try_emplace(included->getBufferIdentifier(),
                                         included);
    }
  }

  detail::SyntaxBuilder builder;
  bool failedParsing = false;
  const auto finish = [&]() -> ParseArtifacts {
    if (!failedParsing) {
      return {.sources = std::move(sources), .syntax = builder.takeProgram()};
    }
    ParseArtifacts result;
    for (const auto& diagnostic : builder.getDiagnostics()) {
      result.diagnostics.push_back({
          .location = detail::sourceLocation(*sources, diagnostic.location),
          .message = diagnostic.message,
      });
    }
    if (result.diagnostics.empty()) {
      result.diagnostics.push_back({.message = "OpenQASM parsing failed"});
    }
    return result;
  };
  const auto reportIncludeNestingLimit = [&](const llvm::SMLoc location) {
    std::ignore = builder.error(
        location,
        llvm::Twine("include nesting exceeds the limit of ") +
            llvm::Twine(static_cast<unsigned>(INCLUDE_NESTING_LIMIT)));
    failedParsing = true;
  };
  const auto reportStatementLimit = [&](const llvm::SMLoc location) {
    std::ignore = builder.error(
        location,
        llvm::Twine(
            "expanded OpenQASM program exceeds the statement limit of ") +
            llvm::Twine(static_cast<unsigned>(EXPANDED_STATEMENT_LIMIT)));
    failedParsing = true;
  };
  struct ParsedSource {
    size_t bodyBegin = 0;
    size_t bodyEnd = 0;
    size_t includeBegin = 0;
    size_t includeEnd = 0;
  };
  llvm::DenseMap<unsigned, ParsedSource> parsedSources;
  llvm::StringMap<unsigned> includeBuffers;
  const auto parseSource = [&](const unsigned bufferId) {
    const auto bodyBegin = builder.getBody().size();
    const auto includeBegin = builder.getIncludes().size();
    detail::Lexer lexer(sources->getMemoryBuffer(bufferId)->getBuffer());
    detail::Parser parser(lexer, builder);
    if (failed(parser.parseProgram())) {
      failedParsing = true;
    }
    parsedSources.try_emplace(bufferId,
                              ParsedSource{
                                  .bodyBegin = bodyBegin,
                                  .bodyEnd = builder.getBody().size(),
                                  .includeBegin = includeBegin,
                                  .includeEnd = builder.getIncludes().size(),
                              });
  };
  builder.reserveFor(sources->getMemoryBuffer(mainBufferId)->getBuffer());
  parseSource(mainBufferId);
  if (builder.getIncludes().empty() &&
      builder.getBody().size() <= EXPANDED_STATEMENT_LIMIT) {
    return finish();
  }

  llvm::SmallVector<unsigned> includeTargets;
  llvm::SmallVector<size_t> includeDepths(builder.getIncludes().size(), 1);
  for (size_t includeIndex = 0; includeIndex < builder.getIncludes().size();
       ++includeIndex) {
    const auto include = builder.getIncludes()[includeIndex];
    if (includeDepths[includeIndex] > INCLUDE_NESTING_LIMIT) {
      reportIncludeNestingLimit(include.location);
      continue;
    }
    auto bufferId = includeBuffers.lookup(include.filename);
    if (bufferId == 0) {
      if (const auto* provided =
              providedIncludeBuffers.lookup(include.filename)) {
        bufferId = sources->AddNewSourceBuffer(
            llvm::MemoryBuffer::getMemBufferCopy(
                provided->getBuffer(), provided->getBufferIdentifier()),
            include.location);
      }
    }
    if (bufferId == 0) {
      std::string includedPath;
      auto included =
          sources->OpenIncludeFile(include.filename.str(), includedPath);
      if (included) {
        bufferId = includeBuffers.lookup(includedPath);
        if (bufferId == 0) {
          bufferId = sources->AddNewSourceBuffer(std::move(*included),
                                                 include.location);
          includeBuffers[includedPath] = bufferId;
        }
      }
    }
    if (bufferId == 0) {
      std::ignore = builder.error(
          include.location, llvm::Twine("could not open included file '") +
                                include.filename + "'");
      failedParsing = true;
      continue;
    }
    includeBuffers.try_emplace(include.filename, bufferId);
    if (!parsedSources.contains(bufferId)) {
      parseSource(bufferId);
      includeDepths.resize(builder.getIncludes().size(),
                           includeDepths[includeIndex] + 1);
    }
    includeTargets.push_back(bufferId);
  }
  if (failedParsing) {
    return finish();
  }

  std::vector<detail::SyntaxStatementId> expandedBody;
  std::vector<std::optional<detail::SyntaxIncludeContextId>>
      expandedIncludeContexts;
  std::vector<detail::SyntaxIncludeContext> includeContexts;
  llvm::SmallSet<unsigned, 8> activeBuffers;
  const auto appendBodyRange =
      [&](const size_t begin, const size_t end, const llvm::SMLoc location,
          const std::optional<detail::SyntaxIncludeContextId> includeContext) {
        const auto count = end - begin;
        if (count > EXPANDED_STATEMENT_LIMIT - expandedBody.size()) {
          reportStatementLimit(location);
          return false;
        }
        const auto* const bodyBegin = std::next(
            builder.getBody().begin(), static_cast<std::ptrdiff_t>(begin));
        const auto* const bodyEnd = std::next(builder.getBody().begin(),
                                              static_cast<std::ptrdiff_t>(end));
        expandedBody.insert(expandedBody.end(), bodyBegin, bodyEnd);
        expandedIncludeContexts.insert(expandedIncludeContexts.end(), count,
                                       includeContext);
        return true;
      };
  const auto appendSource =
      [&](auto&& self, const unsigned bufferId, const size_t depth,
          const std::optional<detail::SyntaxIncludeContextId> includeContext)
      -> bool {
    activeBuffers.insert(bufferId);
    const auto guard = llvm::scope_exit([&] { activeBuffers.erase(bufferId); });
    const auto parsed = parsedSources.lookup(bufferId);
    auto cursor = parsed.bodyBegin;
    for (auto includeIndex = parsed.includeBegin;
         includeIndex < parsed.includeEnd; ++includeIndex) {
      const auto offset = builder.getIncludes()[includeIndex].bodyOffset;
      const auto includeLocation = builder.getIncludes()[includeIndex].location;
      if (!appendBodyRange(cursor, offset, includeLocation, includeContext)) {
        return false;
      }
      const auto target = includeTargets[includeIndex];
      if (activeBuffers.contains(target)) {
        std::ignore =
            builder.error(includeLocation, "recursive include is not allowed");
        failedParsing = true;
        return false;
      }
      if (depth >= INCLUDE_NESTING_LIMIT) {
        reportIncludeNestingLimit(includeLocation);
        return false;
      }
      if (includeContexts.size() >= INCLUDE_EXPANSION_LIMIT) {
        std::ignore = builder.error(includeLocation,
                                    "include expansion exceeds the limit of " +
                                        llvm::Twine(INCLUDE_EXPANSION_LIMIT));
        failedParsing = true;
        return false;
      }
      const auto childContext =
          static_cast<detail::SyntaxIncludeContextId>(includeContexts.size());
      includeContexts.push_back(
          {.location = includeLocation, .parent = includeContext});
      if (!self(self, target, depth + 1, childContext)) {
        return false;
      }
      cursor = offset;
    }
    const auto* source = sources->getMemoryBuffer(bufferId);
    return appendBodyRange(
        cursor, parsed.bodyEnd,
        llvm::SMLoc::getFromPointer(source->getBufferStart()), includeContext);
  };
  std::ignore = appendSource(appendSource, mainBufferId, 0, std::nullopt);
  builder.replaceBody(std::move(expandedBody),
                      std::move(expandedIncludeContexts),
                      std::move(includeContexts));

  return finish();
}

static ParseArtifacts parseMainBuffer(llvm::SourceMgr& sourceMgr, bool copy) {
  if (sourceMgr.getNumBuffers() == 0) {
    return {
        .diagnostics =
            {
                {.message = "OpenQASM source manager has no input buffer"},
            },
    };
  }
  const auto* source = sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID());
  auto buffer =
      copy ? llvm::MemoryBuffer::getMemBufferCopy(source->getBuffer(),
                                                  source->getBufferIdentifier())
           : llvm::MemoryBuffer::getMemBuffer(source->getMemBufferRef(), false);
  return parseBuffer(std::move(buffer), &sourceMgr);
}

ParseResult parseOpenQASM(llvm::SourceMgr& sourceMgr) {
  return ParsedProgram::Impl::retain(parseMainBuffer(sourceMgr, /*copy=*/true));
}

ParseResult parseOpenQASM(const llvm::StringRef source) {
  return ParsedProgram::Impl::retain(
      parseBuffer(llvm::MemoryBuffer::getMemBufferCopy(source, "<input>")));
}

AnalysisResult analyzeOpenQASM(const ParsedProgram& parsedProgram,
                               GatePolicy gatePolicy) {
  return detail::analyzeSyntaxProgram(parsedProgram.impl->syntax,
                                      *parsedProgram.impl->sources, gatePolicy);
}

// One-shot analysis owns the result and needs the source only until it returns.
static AnalysisResult analyzeBuffer(ParseArtifacts parsed,
                                    GatePolicy gatePolicy) {
  if (!parsed.sources) {
    return {.diagnostics = std::move(parsed.diagnostics)};
  }
  return detail::analyzeSyntaxProgram(parsed.syntax, *parsed.sources,
                                      gatePolicy);
}

AnalysisResult analyzeOpenQASM(llvm::SourceMgr& sourceMgr,
                               GatePolicy gatePolicy) {
  return analyzeBuffer(parseMainBuffer(sourceMgr, /*copy=*/false), gatePolicy);
}

AnalysisResult analyzeOpenQASM(const llvm::StringRef source,
                               GatePolicy gatePolicy) {
  return analyzeBuffer(
      parseBuffer(llvm::MemoryBuffer::getMemBuffer(source, "<input>", false)),
      gatePolicy);
}

} // namespace mlir::openqasm::frontend
