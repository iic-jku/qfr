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

#include "gtest/gtest.h"

#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/VirtualFileSystem.h"

#include <array>
#include <cstddef>
#include <string>
#include <variant>

using namespace mlir;

namespace {

TEST(OpenQASMFrontendTest, AcceptsOptionalAndFutureMinorVersions) {
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM("qubit q; x q;"));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM("OPENQASM 3; qubit q; x q;"));

  EXPECT_TRUE(
      openqasm::frontend::analyzeOpenQASM("OPENQASM 3.10; qubit q; x q;"));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 2.10; qreg q[1]; U(0,0,0) q[0];"));
}

TEST(OpenQASMFrontendTest, RejectsUnsupportedOpenQASMMajorVersions) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 4.0;
qubit q;
x q;
)qasm";
  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_NE(analyzed.diagnostics.front().message.find("Unsupported OpenQASM"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, StrictPolicyRequiresTheStandardLibraryInclude) {
  constexpr llvm::StringLiteral withoutInclude = R"qasm(
OPENQASM 3.0;
qubit q;
x q;
)qasm";
  constexpr llvm::StringLiteral withInclude = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
qubit q;
x q;
)qasm";
  const auto strict = openqasm::frontend::GatePolicy::Strict;

  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(withoutInclude, strict));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(withInclude, strict));
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(withoutInclude));
}

TEST(OpenQASMFrontendTest, PreservesSourceNamesInSemanticDiagnostics) {
  llvm::SourceMgr sourceMgr;
  EXPECT_FALSE(openqasm::frontend::analyzeOpenQASM(sourceMgr));
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.0;\nqubit q;\nunknown q;\n", "fixture.qasm"),
      llvm::SMLoc());
  auto analyzed = openqasm::frontend::analyzeOpenQASM(sourceMgr);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_EQ(analyzed.diagnostics.front().location.filename, "fixture.qasm");
  EXPECT_EQ(analyzed.diagnostics.front().location.line, 3);
}

TEST(OpenQASMFrontendTest, LocatesVersionAndOutputDiagnosticsPrecisely) {
  llvm::SourceMgr versionSources;
  versionSources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy("OPENQASM 4.0;\nqubit q;\n",
                                           "unsupported-version.qasm"),
      llvm::SMLoc());
  auto version = openqasm::frontend::analyzeOpenQASM(versionSources);
  ASSERT_FALSE(version);
  ASSERT_FALSE(version.diagnostics.empty());
  EXPECT_EQ(version.diagnostics.front().location.filename,
            "unsupported-version.qasm");
  EXPECT_EQ(version.diagnostics.front().location.line, 1);

  llvm::SourceMgr outputSources;
  outputSources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.1;\nqubit q;\noutput bit result;\n",
          "incomplete-output.qasm"),
      llvm::SMLoc());
  auto output = openqasm::frontend::analyzeOpenQASM(
      outputSources, openqasm::frontend::GatePolicy::Strict);
  ASSERT_FALSE(output);
  ASSERT_FALSE(output.diagnostics.empty());
  EXPECT_EQ(output.diagnostics.front().location.filename,
            "incomplete-output.qasm");
  EXPECT_EQ(output.diagnostics.front().location.line, 3);
}

TEST(OpenQASMFrontendTest, TracksLexicalScopeAndEnclosingAssignments) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
int value = 1;
if (true) {
  int value = 2;
  value += 3;
} else {
  value = 4;
}
value += 5;
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->scalars.size(), 2);

  size_t outerAssignments = 0;
  size_t innerAssignments = 0;
  for (const auto& statement : analyzed.program->statements) {
    if (const auto* assignment =
            std::get_if<openqasm::frontend::ScalarAssignmentStatement>(
                &statement.data)) {
      outerAssignments += static_cast<size_t>(assignment->scalar == 0);
      innerAssignments += static_cast<size_t>(assignment->scalar == 1);
    }
  }
  EXPECT_EQ(outerAssignments, 2);
  EXPECT_EQ(innerAssignments, 1);
}

TEST(OpenQASMFrontendTest, OwnsAndAnalyzesProvidedIncludeBuffers) {
  openqasm::frontend::ParseResult parsed;
  {
    llvm::SourceMgr sourceMgr;
    sourceMgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBufferCopy(R"qasm(
OPENQASM 3.1;
include "custom.inc";
qubit q;
custom q;
bit result = measure q;
)qasm",
                                             "main.qasm"),
        llvm::SMLoc());
    sourceMgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBufferCopy(R"qasm(
gate custom q { x q; }
)qasm",
                                             "custom.inc"),
        llvm::SMLoc());
    parsed = openqasm::frontend::parseOpenQASM(sourceMgr);
  }

  ASSERT_TRUE(parsed) << parsed.diagnostics.front().message;
  auto analyzed = openqasm::frontend::analyzeOpenQASM(*parsed.program);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->gates.size(), 1);
  EXPECT_EQ(analyzed.program->gates.front().name, "custom");
  EXPECT_EQ(analyzed.program->gates.front().location.filename, "custom.inc");
}

TEST(OpenQASMFrontendTest, ExpandsNestedIncludesAtTheirSourceLocations) {
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(R"qasm(
OPENQASM 3.1;
include "outer.inc";
int result = outer + nested;
)qasm",
                                           "main.qasm"),
      llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(R"qasm(
int outer = 1;
include "nested.inc";
qubit q; h q;
int after = nested;
)qasm",
                                           "outer.inc"),
      llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "include \"stdgates.inc\"; int nested = 2;\n", "nested.inc"),
      llvm::SMLoc());

  auto analyzed = openqasm::frontend::analyzeOpenQASM(
      sourceMgr, openqasm::frontend::GatePolicy::Strict);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->scalars.size(), 4);
  EXPECT_EQ(analyzed.program->scalars[0].name, "outer");
  EXPECT_EQ(analyzed.program->scalars[1].name, "nested");
  EXPECT_EQ(analyzed.program->scalars[2].name, "after");
  EXPECT_EQ(analyzed.program->scalars[3].name, "result");
}

TEST(OpenQASMFrontendTest, PreservesNestedIncludeStacksInDiagnostics) {
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.1;\ninclude \"outer.inc\";\n", "main.qasm"),
      llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "include \"nested.inc\";\n", "outer.inc"),
                               llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "int value = missing;\n", "nested.inc"),
                               llvm::SMLoc());

  auto analyzed = openqasm::frontend::analyzeOpenQASM(sourceMgr);
  ASSERT_FALSE(analyzed);
  ASSERT_EQ(analyzed.diagnostics.size(), 1);
  const auto& location = analyzed.diagnostics.front().location;
  EXPECT_EQ(location.filename, "nested.inc");
  EXPECT_EQ(location.line, 1);
  ASSERT_EQ(location.includeStack.size(), 2);
  EXPECT_EQ(location.includeStack[0].filename, "outer.inc");
  EXPECT_EQ(location.includeStack[0].line, 1);
  EXPECT_EQ(location.includeStack[1].filename, "main.qasm");
  EXPECT_EQ(location.includeStack[1].line, 2);
}

TEST(OpenQASMFrontendTest, PreservesDistinctProvenanceForRepeatedIncludes) {
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.1;\ninclude \"a.inc\";\ninclude \"b.inc\";\n",
          "main.qasm"),
      llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "include \"shared.inc\";\n", "a.inc"),
                               llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "include \"shared.inc\";\n", "b.inc"),
                               llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "int duplicate = 1;\n", "shared.inc"),
                               llvm::SMLoc());

  auto analyzed = openqasm::frontend::analyzeOpenQASM(sourceMgr);
  ASSERT_FALSE(analyzed);
  ASSERT_EQ(analyzed.diagnostics.size(), 1);
  const auto& location = analyzed.diagnostics.front().location;
  EXPECT_EQ(location.filename, "shared.inc");
  ASSERT_EQ(location.includeStack.size(), 2);
  EXPECT_EQ(location.includeStack[0].filename, "b.inc");
  EXPECT_EQ(location.includeStack[0].line, 1);
  EXPECT_EQ(location.includeStack[1].filename, "main.qasm");
  EXPECT_EQ(location.includeStack[1].line, 3);
}

TEST(OpenQASMFrontendTest, CachesSearchPathIncludesAndKeepsEveryOccurrence) {
  auto files = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  ASSERT_TRUE(files->addFile(
      "/includes/body.inc", 0,
      llvm::MemoryBuffer::getMemBuffer("result += 1;", "/includes/body.inc")));
  auto traced = llvm::makeIntrusiveRefCnt<llvm::vfs::TracingFileSystem>(files);
  llvm::SourceMgr sourceMgr;
  sourceMgr.setVirtualFileSystem(traced);
  sourceMgr.setIncludeDirs({"/includes"});
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.1;\nint result = 0;\ninclude \"body.inc\";\n"
          "include \"body.inc\";\ninclude \"body.inc\";\n",
          "main.qasm"),
      llvm::SMLoc());

  auto analyzed = openqasm::frontend::analyzeOpenQASM(sourceMgr);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  // One failed direct lookup and one successful search-path lookup.
  EXPECT_EQ(traced->NumOpenFileForReadCalls, 2);
  size_t assignments = 0;
  for (const auto& statement : analyzed.program->statements) {
    if (std::holds_alternative<openqasm::frontend::ScalarAssignmentStatement>(
            statement.data)) {
      EXPECT_EQ(statement.location.filename, "/includes/body.inc");
      ASSERT_EQ(statement.location.includeStack.size(), 1);
      EXPECT_EQ(statement.location.includeStack.front().filename, "main.qasm");
      EXPECT_EQ(statement.location.includeStack.front().line, assignments + 3);
      ++assignments;
    }
  }
  EXPECT_EQ(assignments, 3);
}

TEST(OpenQASMFrontendTest, RejectsRecursiveIncludesResolvedThroughSearchPaths) {
  auto fileSystem = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  ASSERT_TRUE(fileSystem->addFile(
      "/includes/recursive.inc", 0,
      llvm::MemoryBuffer::getMemBuffer("include \"recursive.inc\";")));

  llvm::SourceMgr sourceMgr;
  sourceMgr.setVirtualFileSystem(fileSystem);
  sourceMgr.setIncludeDirs({"/includes"});
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.1; include \"recursive.inc\";", "main.qasm"),
      llvm::SMLoc());

  auto parsed = openqasm::frontend::parseOpenQASM(sourceMgr);
  ASSERT_FALSE(parsed);
  ASSERT_FALSE(parsed.diagnostics.empty());
  EXPECT_NE(parsed.diagnostics.front().message.find("recursive include"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, LimitsIncludeNesting) {
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(
          "OPENQASM 3.1; include \"depth-0.inc\";", "main.qasm"),
      llvm::SMLoc());
  for (size_t index = 0; index <= 64; ++index) {
    std::string source;
    if (index == 64) {
      source = "int leaf = 1;";
    } else {
      source = "include \"depth-" + std::to_string(index + 1) + ".inc\";";
    }
    sourceMgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBufferCopy(
            source, "depth-" + std::to_string(index) + ".inc"),
        llvm::SMLoc());
  }

  auto parsed = openqasm::frontend::parseOpenQASM(sourceMgr);
  ASSERT_FALSE(parsed);
  ASSERT_FALSE(parsed.diagnostics.empty());
  EXPECT_NE(parsed.diagnostics.front().message.find("include nesting"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, LimitsTextualIncludeExpansion) {
  for (const bool emptyLeaf : {false, true}) {
    SCOPED_TRACE(emptyLeaf);
    llvm::SourceMgr sourceMgr;
    sourceMgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBufferCopy(
            "OPENQASM 3.1; include \"level-0.inc\";", "main.qasm"),
        llvm::SMLoc());
    for (size_t index = 0; index < 21; ++index) {
      std::string source;
      if (index == 20) {
        source = emptyLeaf ? "" : "int a = 1; int b = 2; int c = 3;";
      } else {
        const auto next = "level-" + std::to_string(index + 1) + ".inc";
        source.append("include \"")
            .append(next)
            .append("\"; include \"")
            .append(next)
            .append("\";");
      }
      sourceMgr.AddNewSourceBuffer(
          llvm::MemoryBuffer::getMemBufferCopy(
              source, "level-" + std::to_string(index) + ".inc"),
          llvm::SMLoc());
    }

    auto parsed = openqasm::frontend::parseOpenQASM(sourceMgr);
    ASSERT_FALSE(parsed);
    ASSERT_FALSE(parsed.diagnostics.empty());
    EXPECT_NE(parsed.diagnostics.front().message.find("include expansion"),
              std::string::npos);
  }
}

TEST(OpenQASMFrontendTest, EnforcesUnicodeIdentifierCategoriesAndUtf8) {
  EXPECT_TRUE(openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; int θ = 1; int Ångström = θ;"));

  auto symbol =
      openqasm::frontend::analyzeOpenQASM("OPENQASM 3.1; int 💥 = 1;");
  ASSERT_FALSE(symbol);
  ASSERT_FALSE(symbol.diagnostics.empty());

  std::string invalid = "OPENQASM 3.1; int ";
  invalid.push_back(static_cast<char>(0xC3));
  invalid += " = 1;";
  auto malformed = openqasm::frontend::analyzeOpenQASM(invalid);
  ASSERT_FALSE(malformed);
  ASSERT_FALSE(malformed.diagnostics.empty());
}

TEST(OpenQASMFrontendTest, ResolvesIncludedNamesWithoutBasenameAliasing) {
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(R"qasm(
OPENQASM 3.1;
include "a/defs.inc";
include "b/defs.inc";
counter += 1;
qubit q;
if (enabled) { x q; }
bit result = measure q;
)qasm",
                                           "main.qasm"),
      llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy("int counter = 0;\n", "a/defs.inc"),
      llvm::SMLoc());
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   "bool enabled = true;\n", "b/defs.inc"),
                               llvm::SMLoc());

  auto analyzed = openqasm::frontend::analyzeOpenQASM(sourceMgr);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  ASSERT_EQ(analyzed.program->scalars.size(), 2);
  EXPECT_EQ(analyzed.program->scalars[0].name, "counter");
  EXPECT_EQ(analyzed.program->scalars[1].name, "enabled");
}

TEST(OpenQASMFrontendTest, RebindsLocalsAtEveryTextualInclude) {
  llvm::SourceMgr sources;
  sources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(R"qasm(OPENQASM 3.1;
array[int, 4] a;
int endpoint = 0;
uint result = 0;
include "body.inc";
endpoint = 2;
include "body.inc";
)qasm",
                                           "main.qasm"),
      llvm::SMLoc());
  sources.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                 "if (bool(endpoint)) { int local = endpoint; "
                                 "result = sizeof(a[:local]); }",
                                 "body.inc"),
                             llvm::SMLoc());

  auto analyzed = openqasm::frontend::analyzeOpenQASM(sources);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
  const auto& program = *analyzed.program;
  ASSERT_EQ(program.arraySizeQueries.size(), 2);
  const auto first = program.arraySizeQueries[0].range.stop;
  const auto second = program.arraySizeQueries[1].range.stop;
  ASSERT_TRUE(first && second);
  EXPECT_NE(program.expressions[*first].variable,
            program.expressions[*second].variable);
  ASSERT_EQ(program.conditions.size(), 2);
  for (size_t i = 0; i < program.conditions.size(); ++i) {
    const auto& location = program.conditions[i].location;
    ASSERT_EQ(location.includeStack.size(), 1);
    EXPECT_EQ(location.includeStack.front().line, 5 + 2 * i);
  }
}

TEST(OpenQASMFrontendTest, RejectsRecursiveAndRepeatedStandardIncludes) {
  llvm::SourceMgr recursiveSources;
  recursiveSources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy("OPENQASM 3.1; include \"a.inc\";",
                                           "main.qasm"),
      llvm::SMLoc());
  recursiveSources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy("include \"b.inc\";", "a.inc"),
      llvm::SMLoc());
  recursiveSources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy("include \"a.inc\";", "b.inc"),
      llvm::SMLoc());
  auto recursive = openqasm::frontend::parseOpenQASM(recursiveSources);
  ASSERT_FALSE(recursive);
  ASSERT_FALSE(recursive.diagnostics.empty());
  EXPECT_NE(recursive.diagnostics.front().message.find("recursive"),
            std::string::npos);

  auto repeated = openqasm::frontend::analyzeOpenQASM(
      "OPENQASM 3.1; include \"stdgates.inc\"; include "
      "\"stdgates.inc\";");
  ASSERT_FALSE(repeated);
  ASSERT_FALSE(repeated.diagnostics.empty());
  EXPECT_NE(repeated.diagnostics.front().message.find("more than once"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsIncludesInsideBlocks) {
  auto parsed = openqasm::frontend::parseOpenQASM(
      "OPENQASM 3.1; if (true) { include \"nested.inc\"; }");
  ASSERT_FALSE(parsed);
  ASSERT_FALSE(parsed.diagnostics.empty());
  EXPECT_NE(parsed.diagnostics.front().message.find("only allowed globally"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, AcceptsBothIncludeStringQuoteStyles) {
  EXPECT_TRUE(openqasm::frontend::parseOpenQASM(
      "OPENQASM 3.1; include \"stdgates.inc\";"));
  EXPECT_TRUE(openqasm::frontend::parseOpenQASM(
      "OPENQASM 3.1; include 'stdgates.inc';"));
}

TEST(OpenQASMFrontendTest, RejectsInvalidIncludeStringsAtTheOffendingByte) {
  struct InvalidInclude {
    llvm::StringRef source;
    size_t line{};
    size_t column{};
  };
  constexpr auto includes = std::to_array<InvalidInclude>({
      {.source = "include \"\";", .line = 1, .column = 10},
      {.source = "include \"bad\tname.inc\";", .line = 1, .column = 13},
      {.source = "include \"bad\nname.inc\";", .line = 1, .column = 13},
      {.source = "include \"bad\rname.inc\";", .line = 1, .column = 13},
  });

  for (const auto& include : includes) {
    SCOPED_TRACE(include.source.str());
    llvm::SourceMgr sources;
    sources.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                   include.source, "invalid-include.qasm"),
                               llvm::SMLoc());
    auto parsed = openqasm::frontend::parseOpenQASM(sources);
    ASSERT_FALSE(parsed);
    ASSERT_FALSE(parsed.diagnostics.empty());
    EXPECT_EQ(parsed.diagnostics.front().location.filename,
              "invalid-include.qasm");
    EXPECT_EQ(parsed.diagnostics.front().location.line, include.line);
    EXPECT_EQ(parsed.diagnostics.front().location.column, include.column);
  }
}

TEST(OpenQASMFrontendTest, RejectsMisplacedVersions) {
  constexpr llvm::StringLiteral misplacedVersion = R"qasm(
qubit q;
OPENQASM 3.1;
)qasm";
  auto misplaced = openqasm::frontend::analyzeOpenQASM(misplacedVersion);
  ASSERT_FALSE(misplaced);
  ASSERT_FALSE(misplaced.diagnostics.empty());
  EXPECT_NE(misplaced.diagnostics.front().message.find("must be the first"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, DiagnosesMalformedLexicalAndGrammarFamilies) {
  struct InvalidSource {
    llvm::StringRef name;
    llvm::StringRef source;
  };
  const auto fixtures = std::to_array<InvalidSource>({
      {.name = "unterminated-comment", .source = "OPENQASM 3.1; /*"},
      {
          .name = "unterminated-string",
          .source = "OPENQASM 3.1; include \"missing.inc;",
      },
      {
          .name = "missing-include",
          .source = "OPENQASM 3.1; include \"missing.inc\";",
      },
      {
          .name = "invalid-hardware-qubit",
          .source = "OPENQASM 3.1; qubit q; x $;",
      },
      {
          .name = "float-overflow",
          .source = "OPENQASM 3.1; float value = 1e99999;",
      },
      {
          .name = "unsupported-duration",
          .source = "OPENQASM 3.1; duration delay;",
      },
      {
          .name = "opaque-with-body",
          .source = "OPENQASM 2.0; opaque custom q {}",
      },
      {.name = "output-qubit", .source = "OPENQASM 3.1; output qubit q;"},
      {.name = "const-qubit", .source = "OPENQASM 3.1; const qubit q;"},
      {.name = "duplicate-version", .source = "OPENQASM 3.1; OPENQASM 3.1;"},
      {
          .name = "non-string-include",
          .source = "OPENQASM 3.1; include stdgates.inc;",
      },
      {
          .name = "gate-designator",
          .source = "OPENQASM 3.1; gate custom[2] q {}",
      },
      {
          .name = "missing-range-members",
          .source = "OPENQASM 3.1; for int i in [:] {}",
      },
      {
          .name = "missing-while-condition",
          .source = "OPENQASM 3.1; while () {}",
      },
      {
          .name = "switch-without-cases",
          .source = "OPENQASM 3.1; int value = 0; switch (value) {}",
      },
      {
          .name = "switch-case-after-default",
          .source = "OPENQASM 3.1; int value = 0; switch (value) { "
                    "default {} case 0 {} }",
      },
      {
          .name = "switch-with-repeated-default",
          .source = "OPENQASM 3.1; int value = 0; switch (value) { "
                    "case 0 {} default {} default {} }",
      },
      {
          .name = "const-without-initializer",
          .source = "OPENQASM 3.1; const int value;",
      },
  });

  for (const auto& fixture : fixtures) {
    SCOPED_TRACE(fixture.name.str());
    auto parsed = openqasm::frontend::parseOpenQASM(fixture.source);
    ASSERT_FALSE(parsed);
    ASSERT_FALSE(parsed.diagnostics.empty());
    EXPECT_FALSE(parsed.diagnostics.front().message.empty());
  }
}

TEST(OpenQASMFrontendTest, ParsesFixedAngleDeclarationsAndCasts) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
const uint WIDTH = 8;
const angle[WIDTH] fixed = angle[WIDTH](pi / 2);
angle machine = angle(tau / 4);
bit[2] value;
if (uint[2](value) == 3) {}
if (int[2](value) == -1) {}
)qasm";

  auto parsed = openqasm::frontend::parseOpenQASM(source);
  ASSERT_TRUE(parsed) << parsed.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, RejectsReservedWordsAsIdentifiers) {
  constexpr auto reservedWords = std::to_array<llvm::StringLiteral>({
      "defcalgrammar",
      "cal",
      "defcal",
      "extern",
      "box",
      "let",
      "end",
      "pragma",
      "complex",
      "void",
      "stretch",
      "durationof",
      "im",
      "#pragma",
  });
  for (const auto keyword : reservedWords) {
    SCOPED_TRACE(keyword.str());
    const std::string source = "OPENQASM 3.1; int " + keyword.str() + " = 0;";
    auto parsed = openqasm::frontend::parseOpenQASM(source);
    ASSERT_FALSE(parsed);
    ASSERT_FALSE(parsed.diagnostics.empty());
    EXPECT_NE(parsed.diagnostics.front().message.find("reserved keyword"),
              std::string::npos);
  }

  for (const auto* keyword : {
           "input",
           "array",
           "delay",
           "def",
           "return",
           "readonly",
           "mutable",
           "#dim",
       }) {
    SCOPED_TRACE(keyword);
    auto parsed = openqasm::frontend::parseOpenQASM(
        std::string("OPENQASM 3.1; int ") + keyword + " = 0;");
    ASSERT_FALSE(parsed);
    ASSERT_FALSE(parsed.diagnostics.empty());
    EXPECT_NE(parsed.diagnostics.front().message.find("expected identifier"),
              std::string::npos);
  }
}

TEST(OpenQASMFrontendTest, DiagnosesUnsupportedReservedFeatureSyntax) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; const complex value = 0;",
      "OPENQASM 3.1; for complex value in [0:1] {}",
      "OPENQASM 3.1; int value = durationof({});",
  });
  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    auto parsed = openqasm::frontend::parseOpenQASM(source);
    ASSERT_FALSE(parsed);
    ASSERT_FALSE(parsed.diagnostics.empty());
    EXPECT_NE(parsed.diagnostics.front().message.find("reserved keyword"),
              std::string::npos);
  }

  auto input =
      openqasm::frontend::parseOpenQASM("OPENQASM 3.1; input int value;");
  ASSERT_FALSE(input);
  ASSERT_FALSE(input.diagnostics.empty());
  EXPECT_NE(input.diagnostics.front().message.find("only float input"),
            std::string::npos);
}

TEST(OpenQASMFrontendTest, RejectsInvalidInputDeclarations) {
  constexpr auto sources = std::to_array<llvm::StringLiteral>({
      "OPENQASM 3.1; input float[32] theta;",
      "OPENQASM 3.1; input float theta = 1.0;",
      "OPENQASM 3.1; if (true) { input float theta; }",
      "OPENQASM 2.0; input float theta;",
  });
  for (const auto source : sources) {
    SCOPED_TRACE(source.str());
    auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
    ASSERT_FALSE(analyzed);
    ASSERT_FALSE(analyzed.diagnostics.empty());
  }
}

TEST(OpenQASMFrontendTest, EnforcesNumericSeparatorPlacement) {
  constexpr auto invalidLiterals = std::to_array<llvm::StringLiteral>({
      "1e+_2",
      "1e-_2",
      "1_e2",
      "1._2",
      "1e_2",
      "0xA__B",
      "0b_1",
      "0o7_",
      "0b2",
      "0o8",
      "0x1G",
  });
  for (const auto literal : invalidLiterals) {
    SCOPED_TRACE(literal.str());
    const std::string source =
        "OPENQASM 3.1; float value = " + literal.str() + ";";
    auto parsed = openqasm::frontend::parseOpenQASM(source);
    ASSERT_FALSE(parsed);
    ASSERT_FALSE(parsed.diagnostics.empty());
  }

  auto valid = openqasm::frontend::parseOpenQASM(
      "OPENQASM 3.1; int hex = 0xA_B; float value = 1_2.3_4e+5_6;");
  ASSERT_TRUE(valid) << valid.diagnostics.front().message;
}

TEST(OpenQASMFrontendTest, SourceManagerOverloadsPreserveParseFailures) {
  llvm::SourceMgr sources;
  sources.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBufferCopy(
                                 "OPENQASM 3.1; qubit ;", "broken.qasm"),
                             llvm::SMLoc());

  auto parsed = openqasm::frontend::parseOpenQASM(sources);
  ASSERT_FALSE(parsed);
  ASSERT_FALSE(parsed.diagnostics.empty());
  EXPECT_EQ(parsed.diagnostics.front().location.filename, "broken.qasm");

  auto analyzed = openqasm::frontend::analyzeOpenQASM(sources);
  ASSERT_FALSE(analyzed);
  ASSERT_FALSE(analyzed.diagnostics.empty());
  EXPECT_EQ(analyzed.diagnostics.front().location.filename, "broken.qasm");
}

TEST(OpenQASMFrontendTest, SupportsRequiredLiteralFormsAndOperatorPrecedence) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.1;
const int binary = 0b1010;
const int octal = 0o12;
const int hexadecimal = 0xA;
const int separated = 1_0;
const float fraction = .5;
const float trailing = 1.;
const float separated_float = 1_0.5_0;
const bool precedence = 1 < 2 == true;
int powered = 2;
powered **= 3;
qubit q;
if (precedence && powered == binary && binary == octal && octal == hexadecimal &&
    hexadecimal == separated && fraction + trailing + separated_float > 0.0) {
  x q;
}
)qasm";

  auto analyzed = openqasm::frontend::analyzeOpenQASM(source);
  ASSERT_TRUE(analyzed) << analyzed.diagnostics.front().message;
}

} // namespace
