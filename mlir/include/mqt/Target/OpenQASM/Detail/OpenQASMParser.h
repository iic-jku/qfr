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

#include "mqt/Target/OpenQASM/Detail/OpenQASMLexer.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>

namespace mlir::openqasm::frontend::detail {

/// A single-pass recursive-descent parser for OpenQASM.
///
/// The parser is target-independent. Its builder materializes a persistent
/// syntax program and stores expressions directly in its ID arena.
class Parser {
public:
  Parser(Lexer& lexer, SyntaxBuilder& sink) : lexer(lexer), sink(sink) {
    currentToken = lexer.next();
    nextToken = lexer.next();
  }

  [[nodiscard]] LogicalResult parseProgram() {
    bool hadError = false;
    while (!atEnd()) {
      if (failed(parseStatement())) {
        hadError = true;
        synchronizeAfterError();
      }
    }
    return success(!hadError);
  }

private:
  static constexpr size_t BLOCK_DEPTH_LIMIT = 64;
  static constexpr size_t RECURSIVE_EXPRESSION_DEPTH_LIMIT = 256;
  static constexpr size_t MODIFIER_DEPTH_LIMIT = 64;
  static constexpr size_t ARRAY_RANK_LIMIT = 7;

  //===--- Token scaffolding --------------------------------------------===//

  void advance() {
    currentToken = nextToken;
    nextToken = lexer.next();
  }

  void synchronizeAfterError() {
    while (!atEnd() && current().kind != TokenKind::Semicolon &&
           current().kind != TokenKind::RBrace) {
      advance();
    }
    if (!atEnd()) {
      advance();
    }
  }

  [[nodiscard]] const Token& current() const { return currentToken; }
  [[nodiscard]] const Token& peek() const { return nextToken; }
  [[nodiscard]] bool atEnd() const {
    return currentToken.kind == TokenKind::Eof;
  }

  [[nodiscard]] LogicalResult expect(const TokenKind kind) {
    if (current().kind != kind) {
      if (current().kind == TokenKind::UnsupportedKeyword) {
        return unsupportedKeyword();
      }
      return sink.error(current().loc, Twine("expected ") + describe(kind) +
                                           ", got " + describe(current().kind));
    }
    advance();
    return success();
  }

  [[nodiscard]] LogicalResult unsupportedKeyword() {
    return sink.error(current().loc, Twine("reserved keyword '") +
                                         current().spelling +
                                         "' is not supported");
  }

  [[nodiscard]] LogicalResult expectedIdentifier(const StringRef message) {
    if (current().kind == TokenKind::UnsupportedKeyword) {
      return unsupportedKeyword();
    }
    return sink.error(current().loc, message);
  }

  //===--- Allocation helpers -------------------------------------------===//

  //===--- Program and statements ---------------------------------------===//

  [[nodiscard]] LogicalResult parseStatement() {
    switch (current().kind) {
    case TokenKind::OpenQASM:
      return parseVersion();
    case TokenKind::Include:
      return parseInclude();
    case TokenKind::Array:
      return parseArrayDeclaration();
    case TokenKind::Const:
    case TokenKind::Bool:
    case TokenKind::Int:
    case TokenKind::Uint:
    case TokenKind::Float:
    case TokenKind::Angle:
      return parseScalarDeclaration(IOQualifier::None);
    case TokenKind::Duration:
      return sink.error(current().loc,
                        "'duration' declarations are not supported yet");
    case TokenKind::Qubit:
      return parseQuantumDecl();
    case TokenKind::Qreg:
      return parseQregDecl();
    case TokenKind::Bit:
      return parseClassicalDecl(/*isOutput=*/false);
    case TokenKind::CReg:
      return parseCregDecl();
    case TokenKind::Output:
      return parseOutputDecl();
    case TokenKind::Input:
      return parseInputDecl();
    case TokenKind::Gate:
      return parseGateStatement();
    case TokenKind::Def:
      return parseSubroutineDefinition();
    case TokenKind::Return: {
      const auto location = current().loc;
      advance();
      std::optional<SyntaxExpressionId> value;
      if (current().kind != TokenKind::Semicolon) {
        auto expression = parseExpression();
        if (failed(expression)) {
          return failure();
        }
        value = *expression;
      }
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
      return sink.returnStmt(location, value);
    }
    case TokenKind::Opaque:
      return parseGateStatement(/*opaque=*/true);
    case TokenKind::Barrier:
      return parseBarrier();
    case TokenKind::Reset:
      return parseReset();
    case TokenKind::Delay:
      return parseDelay();
    case TokenKind::Measure:
      return parseMeasure();
    case TokenKind::If:
      return parseIf();
    case TokenKind::For:
      return parseFor();
    case TokenKind::While:
      return parseWhile();
    case TokenKind::Break:
    case TokenKind::Continue: {
      const bool continuing = current().kind == TokenKind::Continue;
      const auto loc = current().loc;
      advance();
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
      return continuing ? sink.continueStmt(loc) : sink.breakStmt(loc);
    }
    case TokenKind::Switch:
      return parseSwitch();
    case TokenKind::Inv:
    case TokenKind::Pow:
    case TokenKind::Ctrl:
    case TokenKind::NegCtrl:
    case TokenKind::Gphase:
      return parseGateCallStatement();
    case TokenKind::Identifier:
      switch (peek().kind) {
      case TokenKind::LBracket:
      case TokenKind::Equals:
      case TokenKind::CompoundAssign:
        return parseAssignment();
      default:
        return parseGateCallStatement();
      }
    case TokenKind::UnterminatedComment:
      return sink.error(current().loc, "unterminated block comment");
    case TokenKind::UnsupportedKeyword:
      return unsupportedKeyword();
    default:
      return sink.error(current().loc, "unexpected token");
    }
  }

  /// Parse a `{ ... }` block or a single statement.
  ///
  /// The block is parsed in a new scope.
  [[nodiscard]] LogicalResult parseBlock() {
    if (blockDepth >= BLOCK_DEPTH_LIMIT) {
      return sink.error(current().loc,
                        Twine("block depth exceeds the limit of ") +
                            Twine(static_cast<unsigned>(BLOCK_DEPTH_LIMIT)));
    }
    ++blockDepth;
    const auto result = parseBlockInScope();
    --blockDepth;
    return result;
  }

  /// Parse a `{ ... }` block or a single statement.
  ///
  /// The block is parsed into the current scope.
  [[nodiscard]] LogicalResult parseBlockInScope() {
    if (current().kind == TokenKind::LBrace) {
      advance();
      while (!atEnd() && current().kind != TokenKind::RBrace) {
        if (failed(parseStatement())) {
          return failure();
        }
      }
      return expect(TokenKind::RBrace);
    }
    return parseStatement();
  }

  //===--- Helpers ------------------------------------------------------===//

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseDesignator() {
    if (failed(expect(TokenKind::LBracket))) {
      return failure();
    }
    auto expr = parseExpression();
    if (failed(expr)) {
      return failure();
    }
    if (failed(expect(TokenKind::RBracket))) {
      return failure();
    }
    return *expr;
  }

  [[nodiscard]] LogicalResult
  parseSubscript(std::optional<SyntaxExpressionId>& index,
                 std::optional<Slice>& slice,
                 std::vector<SyntaxExpressionId>* additional = nullptr) {
    if (failed(expect(TokenKind::LBracket))) {
      return failure();
    }
    auto first = parseArrayIndex(&slice);
    if (failed(first)) {
      return failure();
    }
    if (!slice || additional != nullptr) {
      index = *first;
    }
    while (additional != nullptr && current().kind == TokenKind::Comma) {
      advance();
      if (current().kind == TokenKind::RBracket) {
        break;
      }
      if (additional->size() + 1 >= ARRAY_RANK_LIMIT) {
        return sink.error(current().loc, "arrays support at most 7 indices");
      }
      auto next = parseArrayIndex();
      if (failed(next)) {
        return failure();
      }
      additional->push_back(*next);
    }
    return expect(TokenKind::RBracket);
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId>
  parseArrayIndex(std::optional<Slice>* slice = nullptr) {
    SyntaxExpression range;
    range.kind = Expr::Kind::Range;
    range.location = current().loc;
    if (current().kind != TokenKind::Colon) {
      auto first = parseExpression();
      if (failed(first)) {
        return failure();
      }
      if (current().kind != TokenKind::Colon) {
        return *first;
      }
      range.lhs = *first;
    }
    advance();
    if (current().kind != TokenKind::Colon &&
        current().kind != TokenKind::Comma &&
        current().kind != TokenKind::RBracket) {
      auto stop = parseExpression();
      if (failed(stop)) {
        return failure();
      }
      range.rhs = *stop;
    }
    if (current().kind == TokenKind::Colon) {
      range.step = range.rhs;
      range.rhs.reset();
      advance();
      if (current().kind != TokenKind::Comma &&
          current().kind != TokenKind::RBracket) {
        auto stop = parseExpression();
        if (failed(stop)) {
          return failure();
        }
        range.rhs = *stop;
      }
    }
    if (slice != nullptr) {
      *slice = Slice{.start = range.lhs, .step = range.step, .stop = range.rhs};
    }
    return sink.addExpression(std::move(range));
  }

  //===--- Version ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseVersion() {
    const auto loc = current().loc;
    advance(); // OPENQASM
    if (current().kind != TokenKind::FloatLiteral &&
        current().kind != TokenKind::IntegerLiteral) {
      return sink.error(current().loc,
                        "version must be a float or integer literal");
    }
    auto majorText = current().spelling;
    StringRef minorText;
    bool hasMinor = false;
    if (const auto separator = majorText.find('.');
        separator != StringRef::npos) {
      hasMinor = true;
      minorText = majorText.drop_front(separator + 1);
      majorText = majorText.take_front(separator);
    }
    const auto decimalDigits = [](const StringRef text) {
      return !text.empty() && llvm::all_of(text, [](const char value) {
        return value >= '0' && value <= '9';
      });
    };
    uint64_t major = 0;
    uint64_t minor = 0;
    if (!decimalDigits(majorText) || (hasMinor && !decimalDigits(minorText)) ||
        majorText.getAsInteger(10, major) ||
        (!minorText.empty() && minorText.getAsInteger(10, minor)) ||
        major > std::numeric_limits<uint32_t>::max() ||
        minor > std::numeric_limits<uint32_t>::max()) {
      return sink.error(current().loc, "invalid OpenQASM version string");
    }
    const Version version{
        .major = static_cast<uint32_t>(major),
        .minor = static_cast<uint32_t>(minor),
    };
    advance();
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.version(loc, version);
  }

  //===--- Include ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseInclude() {
    const auto loc = current().loc;
    if (blockDepth != 0) {
      return sink.error(loc, "include directives are only allowed globally");
    }
    advance(); // include
    if (current().kind != TokenKind::StringLiteral) {
      return sink.error(current().loc, "expected a string literal");
    }
    const auto filename = current().stringValue;
    advance();
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.include(loc, filename);
  }

  //===--- Declarations -------------------------------------------------===//

  [[nodiscard]] LogicalResult parseArrayDeclaration() {
    const auto loc = current().loc;
    advance(); // array
    if (failed(expect(TokenKind::LBracket))) {
      return failure();
    }
    SyntaxArrayDeclaration declaration;
    switch (current().kind) {
    case TokenKind::Bool:
      declaration.kind = ScalarKind::Bool;
      break;
    case TokenKind::Int:
      declaration.kind = ScalarKind::Int;
      break;
    case TokenKind::Uint:
      declaration.kind = ScalarKind::Uint;
      break;
    case TokenKind::Float:
      declaration.kind = ScalarKind::Float;
      break;
    case TokenKind::Angle:
      declaration.kind = ScalarKind::Angle;
      break;
    default:
      return sink.error(current().loc, "unsupported array element type");
    }
    advance();
    if (current().kind == TokenKind::LBracket) {
      auto width = parseDesignator();
      if (failed(width)) {
        return failure();
      }
      declaration.elementWidth.emplace(*width);
    }
    if (failed(expect(TokenKind::Comma))) {
      return failure();
    }
    while (true) {
      if (declaration.dimensions.size() >= ARRAY_RANK_LIMIT) {
        return sink.error(current().loc, "arrays support at most 7 dimensions");
      }
      auto length = parseExpression();
      if (failed(length)) {
        return failure();
      }
      declaration.dimensions.push_back(*length);
      if (current().kind != TokenKind::Comma) {
        break;
      }
      advance();
      if (current().kind == TokenKind::RBracket) {
        break;
      }
    }
    if (failed(expect(TokenKind::RBracket))) {
      return failure();
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected array identifier");
    }
    declaration.identifier = current().identifier;
    advance();
    if (current().kind == TokenKind::Equals) {
      advance();
      auto initializer = parseArrayInitializer(0);
      if (failed(initializer)) {
        return failure();
      }
      declaration.initializer.emplace(std::move(*initializer));
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.arrayDecl(loc, std::move(declaration));
  }

  [[nodiscard]] FailureOr<SyntaxArrayInitializer>
  parseArrayInitializer(size_t depth) {
    const auto location = current().loc;
    if (current().kind != TokenKind::LBrace) {
      auto value = parseExpression();
      if (failed(value)) {
        return failure();
      }
      return SyntaxArrayInitializer{.location = location, .value = *value};
    }
    if (depth >= ARRAY_RANK_LIMIT) {
      return sink.error(location,
                        "array initializer nesting exceeds 7 dimensions");
    }
    advance();
    std::vector<SyntaxArrayInitializer> elements;
    while (current().kind != TokenKind::RBrace) {
      auto element = parseArrayInitializer(depth + 1);
      if (failed(element)) {
        return failure();
      }
      elements.push_back(std::move(*element));
      if (current().kind != TokenKind::Comma) {
        break;
      }
      advance();
    }
    if (failed(expect(TokenKind::RBrace))) {
      return failure();
    }
    return SyntaxArrayInitializer{
        .location = location,
        .value = std::move(elements),
    };
  }

  /// Parse a scalar declaration with an optional input/output qualifier.
  [[nodiscard]] LogicalResult parseScalarDeclaration(const IOQualifier io) {
    const auto loc = current().loc;

    bool isConst = false;
    if (io == IOQualifier::None && current().kind == TokenKind::Const) {
      isConst = true;
      advance(); // const
    }

    const auto kind = current().kind;
    switch (kind) {
    case TokenKind::Bool:
    case TokenKind::Int:
    case TokenKind::Uint:
    case TokenKind::Float:
    case TokenKind::Angle:
      break;
    case TokenKind::Duration:
      return sink.error(current().loc,
                        "'duration' declarations are not supported yet");
    case TokenKind::UnsupportedKeyword:
      return unsupportedKeyword();
    default:
      return sink.error(current().loc, "expected a scalar type");
    }
    advance(); // type

    std::optional<SyntaxExpressionId> size;
    if ((kind == TokenKind::Angle || kind == TokenKind::Int ||
         kind == TokenKind::Uint || kind == TokenKind::Float) &&
        current().kind == TokenKind::LBracket) {
      auto designator = parseDesignator();
      if (failed(designator)) {
        return failure();
      }
      size = *designator;
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected identifier");
    }
    const auto id = current().identifier;
    advance();

    const bool hasInitializer = current().kind == TokenKind::Equals;
    if (io != IOQualifier::None && hasInitializer) {
      return sink.error(current().loc,
                        io == IOQualifier::Input
                            ? "input declarations cannot have an initializer"
                            : "output declarations cannot have an initializer; "
                              "assign the output in a separate statement");
    }
    if (hasInitializer) {
      advance();
    }
    if (isConst && !hasInitializer) {
      return sink.error(loc, Twine("'const' declaration of '") + id +
                                 "' requires an initializer");
    }

    std::optional<SyntaxExpressionId> initializer;
    std::optional<Operand> measureSource;
    if (hasInitializer) {
      if (current().kind == TokenKind::Measure) {
        advance();
        auto operand = parseGateOperand();
        if (failed(operand)) {
          return failure();
        }
        measureSource = *operand;
      } else {
        auto value = parseExpression();
        if (failed(value)) {
          return failure();
        }
        initializer = *value;
      }
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    auto scalarKind = ScalarKind::Float;
    if (kind == TokenKind::Bool) {
      scalarKind = ScalarKind::Bool;
    } else if (kind == TokenKind::Int) {
      scalarKind = ScalarKind::Int;
    } else if (kind == TokenKind::Uint) {
      scalarKind = ScalarKind::Uint;
    } else if (kind == TokenKind::Angle) {
      scalarKind = ScalarKind::Angle;
    }
    if (failed(sink.scalarDecl(loc, scalarKind, id, size, initializer, isConst,
                               io))) {
      return failure();
    }
    if (measureSource) {
      const BitReference target{
          .location = loc,
          .identifier = id,
          .index = std::nullopt,
      };
      return sink.measure(loc, &target, *measureSource);
    }
    return success();
  }

  /// Parse `qubit[<n>] <id>;`.
  [[nodiscard]] LogicalResult parseQuantumDecl() {
    const auto loc = current().loc;
    advance(); // qubit
    std::optional<SyntaxExpressionId> size;
    if (current().kind == TokenKind::LBracket) {
      auto designator = parseDesignator();
      if (failed(designator)) {
        return failure();
      }
      size = *designator;
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected identifier");
    }
    const auto id = current().identifier;
    advance();
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.qubitRegister(loc, id, size);
  }

  /// Parse `qreg <id>[<n>];`.
  [[nodiscard]] LogicalResult parseQregDecl() {
    const auto loc = current().loc;
    advance(); // qreg
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected identifier");
    }
    const auto id = current().identifier;
    advance();
    std::optional<SyntaxExpressionId> size;
    if (current().kind == TokenKind::LBracket) {
      auto designator = parseDesignator();
      if (failed(designator)) {
        return failure();
      }
      size = *designator;
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.qubitRegister(loc, id, size);
  }

  /// Parse `input float <id>;`.
  [[nodiscard]] LogicalResult parseInputDecl() {
    advance();
    if (current().kind != TokenKind::Float) {
      return sink.error(current().loc,
                        "only float input declarations are supported");
    }
    return parseScalarDeclaration(IOQualifier::Input);
  }

  /// Parse `output <classical-type> <id>;`.
  [[nodiscard]] LogicalResult parseOutputDecl() {
    advance(); // output
    if (current().kind == TokenKind::UnsupportedKeyword) {
      return unsupportedKeyword();
    }
    if (current().kind == TokenKind::Bit) {
      return parseClassicalDecl(/*isOutput=*/true);
    }
    if (current().kind == TokenKind::Bool || current().kind == TokenKind::Int ||
        current().kind == TokenKind::Uint ||
        current().kind == TokenKind::Float) {
      return parseScalarDeclaration(IOQualifier::Output);
    }
    if (current().kind == TokenKind::Angle ||
        current().kind == TokenKind::Duration) {
      return sink.error(current().loc,
                        "'angle' and 'duration' declarations are not supported "
                        "yet");
    }
    return sink.error(current().loc, "expected a classical output type");
  }

  /// Parse `bit[<n>] <id> (= <measurement>);`.
  [[nodiscard]] LogicalResult parseClassicalDecl(bool isOutput) {
    const auto loc = current().loc;
    advance(); // bit
    std::optional<SyntaxExpressionId> size;
    if (current().kind == TokenKind::LBracket) {
      auto designator = parseDesignator();
      if (failed(designator)) {
        return failure();
      }
      size = *designator;
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected identifier");
    }
    const auto id = current().identifier;
    advance();

    std::optional<SyntaxExpressionId> initializer;
    std::optional<Operand> measureSource;
    if (isOutput && current().kind == TokenKind::Equals) {
      return sink.error(
          current().loc,
          "output declarations cannot have an initializer; assign the output "
          "in a separate statement");
    }
    if (current().kind == TokenKind::Equals) {
      advance();
      if (current().kind == TokenKind::Measure) {
        advance();
        auto operand = parseGateOperand();
        if (failed(operand)) {
          return failure();
        }
        measureSource = *operand;
      } else {
        auto expression = parseExpression();
        if (failed(expression)) {
          return failure();
        }
        initializer = *expression;
      }
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }

    if (failed(sink.classicalRegister(loc, id, size, initializer, isOutput))) {
      return failure();
    }
    if (measureSource) {
      const BitReference target{
          .location = loc,
          .identifier = id,
          .index = std::nullopt,
      };
      return sink.measure(loc, &target, *measureSource);
    }
    return success();
  }

  /// Parse `creg <id>[<n>];`.
  [[nodiscard]] LogicalResult parseCregDecl() {
    const auto loc = current().loc;
    advance(); // creg
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected identifier");
    }
    const auto id = current().identifier;
    advance();
    std::optional<SyntaxExpressionId> size;
    if (current().kind == TokenKind::LBracket) {
      auto designator = parseDesignator();
      if (failed(designator)) {
        return failure();
      }
      size = *designator;
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.classicalRegister(loc, id, size, /*initializer=*/std::nullopt,
                                  /*output=*/false);
  }

  //===--- Assignment ---------------------------------------------------===//

  /// Parse an assignment.
  [[nodiscard]] LogicalResult parseAssignment() {
    const auto loc = current().loc;
    auto target = parseBitReference();
    if (failed(target)) {
      return failure();
    }

    const bool compound = current().kind == TokenKind::CompoundAssign;
    const auto compoundLocation = current().loc;
    const auto compoundSpelling = current().spelling;
    if (compound) {
      if (target->slice) {
        return sink.error(current().loc,
                          "indexed compound assignments are not supported");
      }
      advance();
    } else if (failed(expect(TokenKind::Equals))) {
      return failure();
    }

    if (!compound && current().kind == TokenKind::Measure) {
      advance();
      auto operand = parseGateOperand();
      if (failed(operand)) {
        return failure();
      }
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
      return sink.measure(loc, &*target, *operand);
    }

    auto value = parseExpression();
    if (failed(value)) {
      return failure();
    }
    SyntaxExpressionId assignedValue = *value;
    std::optional<SyntaxExpressionId> compoundLhs;
    if (compound) {
      const auto kind = llvm::StringSwitch<std::optional<Expr::Kind>>(
                            compoundSpelling.drop_back())
                            .Case("+", Expr::Kind::Add)
                            .Case("-", Expr::Kind::Sub)
                            .Case("*", Expr::Kind::Mul)
                            .Case("/", Expr::Kind::Div)
                            .Case("%", Expr::Kind::Mod)
                            .Case("**", Expr::Kind::Pow)
                            .Case("&", Expr::Kind::BitAnd)
                            .Case("|", Expr::Kind::BitOr)
                            .Case("^", Expr::Kind::BitXor)
                            .Case("<<", Expr::Kind::ShiftLeft)
                            .Case(">>", Expr::Kind::ShiftRight)
                            .Default(std::nullopt);
      if (!kind) {
        return sink.error(compoundLocation,
                          "unsupported compound assignment operator");
      }
      SyntaxExpression previous;
      previous.location = loc;
      previous.kind =
          target->index ? Expr::Kind::Index : Expr::Kind::Identifier;
      previous.identifier = target->identifier;
      previous.lhs = target->index;
      previous.additionalIndices = target->additionalIndices;
      compoundLhs = sink.addExpression(previous);
      assignedValue =
          makeBinary(*kind, *compoundLhs, assignedValue, compoundLocation);
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.assignment(loc, *target, assignedValue, compoundLhs);
  }

  //===--- Measure ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseMeasure() {
    const auto loc = current().loc;
    advance(); // measure
    auto operand = parseGateOperand();
    if (failed(operand)) {
      return failure();
    }
    if (current().kind == TokenKind::Semicolon) {
      advance();
      return sink.measure(loc, /*target=*/nullptr, *operand);
    }
    if (failed(expect(TokenKind::Arrow))) {
      return failure();
    }
    auto target = parseBitReference();
    if (failed(target)) {
      return failure();
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.measure(loc, &*target, *operand);
  }

  //===--- Reset --------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseReset() {
    const auto loc = current().loc;
    advance(); // reset
    auto operand = parseGateOperand();
    if (failed(operand)) {
      return failure();
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.reset(loc, *operand);
  }

  [[nodiscard]] LogicalResult parseDelay() {
    const auto loc = current().loc;
    advance(); // delay
    if (failed(expect(TokenKind::LBracket))) {
      return failure();
    }
    const auto& amount = current();
    const bool integer = amount.kind == TokenKind::IntegerLiteral;
    auto unit = peek().identifier;
    if (unit == "µs") {
      unit = "us";
    }
    if ((!integer && amount.kind != TokenKind::FloatLiteral) ||
        (unit != "dt" && unit != "ns" && unit != "us" && unit != "ms" &&
         unit != "s") ||
        (integer &&
         amount.spelling.find_first_not_of("0123456789_") != StringRef::npos) ||
        !std::all_of(amount.spelling.end(), peek().loc.getPointer(),
                     [](char ch) { return ch == ' ' || ch == '\t'; })) {
      return sink.error(amount.loc,
                        "expected a literal delay duration with a time unit");
    }
    SyntaxDelay delay{.unit = unit};
    if (unit == "dt") {
      const auto ticks = amount.exactUnsignedValue();
      if (!ticks) {
        return sink.error(
            amount.loc,
            "delay in dt requires an unsigned 64-bit integer value");
      }
      delay.duration = *ticks;
    } else if (amount.wideInteger) {
      llvm::SmallString<32> digits;
      llvm::copy_if(amount.spelling, std::back_inserter(digits),
                    [](char ch) { return ch != '_'; });
      double value = 0;
      if (StringRef(digits).getAsDouble(value) || !std::isfinite(value)) {
        return sink.error(amount.loc, "delay duration is too large");
      }
      delay.duration = value;
    } else {
      delay.duration =
          integer ? static_cast<double>(amount.intValue) : amount.floatValue;
    }
    advance(); // amount
    advance(); // unit
    if (failed(expect(TokenKind::RBracket))) {
      return failure();
    }
    auto operand = parseGateOperand();
    if (failed(operand) || failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    delay.operand = *operand;
    return sink.delay(loc, delay);
  }

  //===--- Barrier ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseBarrier() {
    const auto loc = current().loc;
    advance(); // barrier
    SmallVector<Operand> operands;
    while (current().kind != TokenKind::Semicolon) {
      auto operand = parseGateOperand();
      if (failed(operand)) {
        return failure();
      }
      operands.push_back(*operand);
      if (current().kind != TokenKind::Semicolon &&
          failed(expect(TokenKind::Comma))) {
        return failure();
      }
    }
    advance(); // ;
    return sink.barrier(loc, operands);
  }

  //===--- Gate definitions and calls -----------------------------------===//

  [[nodiscard]] LogicalResult parseGateStatement(bool opaque = false) {
    const auto loc = current().loc;
    advance(); // gate or opaque
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected gate name");
    }
    const auto id = current().identifier;
    advance();

    // Parse parameters
    SmallVector<StringRef> parameters;
    if (current().kind == TokenKind::LParen) {
      advance();
      if (current().kind != TokenKind::RParen &&
          failed(parseIdentifierList(parameters))) {
        return failure();
      }
      if (failed(expect(TokenKind::RParen))) {
        return failure();
      }
    }

    // Parse target qubits
    SmallVector<StringRef> targets;
    if (failed(parseIdentifierList(targets))) {
      return failure();
    }
    if (opaque) {
      return sink.gateDefinition(
          loc, id, parameters, targets,
          [this] { return expect(TokenKind::Semicolon); },
          /*opaque=*/true);
    }
    if (current().kind != TokenKind::LBrace) {
      return sink.error(current().loc,
                        "expected '{' to begin gate definition body");
    }
    return sink.gateDefinition(loc, id, parameters, targets,
                               [this] { return parseBlock(); });
  }

  [[nodiscard]] LogicalResult parseGateCallStatement() {
    // The scratch buffers must outlive the sink call, so they live here rather
    // than inside `parseGateCall`.
    SmallVector<Modifier> modifiers;
    SmallVector<SyntaxExpressionId> parameters;
    SmallVector<Operand> operands;
    const bool mayBeSubroutine = current().kind == TokenKind::Identifier &&
                                 peek().kind == TokenKind::LParen;
    auto call = parseGateCall(modifiers, parameters, operands);
    if (failed(call)) {
      return failure();
    }
    if (mayBeSubroutine && modifiers.empty() && operands.empty()) {
      SyntaxExpression expression;
      expression.kind = Expr::Kind::Call;
      expression.location = call->loc;
      expression.identifier = call->identifier;
      expression.arguments.assign(parameters.begin(), parameters.end());
      return sink.subroutineCall(call->loc, sink.addExpression(expression));
    }
    return sink.gateCall(*call);
  }

  [[nodiscard]] FailureOr<SyntaxSubroutineType> parseSubroutineType() {
    SyntaxSubroutineType type;
    if (current().kind == TokenKind::Readonly ||
        current().kind == TokenKind::Mutable) {
      type.readonly = current().kind == TokenKind::Readonly;
      advance();
      if (failed(expect(TokenKind::Array)) ||
          failed(expect(TokenKind::LBracket))) {
        return failure();
      }
    }
    switch (current().kind) {
    case TokenKind::Bit:
      type.bitVector = true;
      break;
    case TokenKind::Bool:
      type.scalar = ScalarKind::Bool;
      break;
    case TokenKind::Int:
      type.scalar = ScalarKind::Int;
      break;
    case TokenKind::Uint:
      type.scalar = ScalarKind::Uint;
      break;
    case TokenKind::Float:
      type.scalar = ScalarKind::Float;
      break;
    case TokenKind::Angle:
      if (!type.readonly) {
        return sink.error(current().loc,
                          "runtime angle subroutine types are not supported");
      }
      type.scalar = ScalarKind::Angle;
      break;
    default:
      return sink.error(
          current().loc,
          "expected a scalar type or readonly/mutable array reference");
    }
    advance();
    if (current().kind == TokenKind::LBracket) {
      advance();
      auto width = parseExpression();
      if (failed(width) || failed(expect(TokenKind::RBracket))) {
        return failure();
      }
      type.width = *width;
    }
    if (type.readonly) {
      if (type.bitVector) {
        return sink.error(current().loc, "unsupported array element type");
      }
      if (failed(expect(TokenKind::Comma))) {
        return failure();
      }
      if (current().kind == TokenKind::Dim) {
        advance();
        if (failed(expect(TokenKind::Equals))) {
          return failure();
        }
        auto rank = parseExpression();
        if (failed(rank)) {
          return failure();
        }
        type.rank = *rank;
      } else {
        do {
          if (type.dimensions.size() >= ARRAY_RANK_LIMIT) {
            return sink.error(current().loc,
                              "arrays support at most 7 dimensions");
          }
          auto dimension = parseExpression();
          if (failed(dimension)) {
            return failure();
          }
          type.dimensions.push_back(*dimension);
          if (current().kind != TokenKind::Comma) {
            break;
          }
          advance();
        } while (current().kind != TokenKind::RBracket);
      }
      if (failed(expect(TokenKind::RBracket))) {
        return failure();
      }
    }
    return type;
  }

  [[nodiscard]] LogicalResult parseSubroutineDefinition() {
    const auto location = current().loc;
    advance();
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected subroutine name");
    }
    SyntaxSubroutineDefinition definition;
    definition.identifier = current().identifier;
    advance();
    if (failed(expect(TokenKind::LParen))) {
      return failure();
    }
    while (current().kind != TokenKind::RParen) {
      auto type = parseSubroutineType();
      if (failed(type)) {
        return failure();
      }
      if (current().kind != TokenKind::Identifier) {
        return expectedIdentifier("expected subroutine parameter name");
      }
      definition.parameters.push_back(
          {.type = *type, .identifier = current().identifier});
      advance();
      if (current().kind != TokenKind::RParen &&
          failed(expect(TokenKind::Comma))) {
        return failure();
      }
    }
    advance();
    if (current().kind == TokenKind::Arrow) {
      advance();
      auto type = parseSubroutineType();
      if (failed(type)) {
        return failure();
      }
      if (type->readonly) {
        return sink.error(current().loc,
                          "subroutines cannot return array references");
      }
      definition.result = *type;
    }
    if (current().kind != TokenKind::LBrace) {
      return sink.error(current().loc, "expected subroutine body");
    }
    return sink.subroutineDefinition(location, std::move(definition),
                                     [this] { return parseBlock(); });
  }

  [[nodiscard]] FailureOr<GateCall>
  parseGateCall(SmallVectorImpl<Modifier>& modifiers,
                SmallVectorImpl<SyntaxExpressionId>& parameters,
                SmallVectorImpl<Operand>& operands) {
    GateCall call;
    call.loc = current().loc;

    while (current().kind == TokenKind::Inv ||
           current().kind == TokenKind::Pow ||
           current().kind == TokenKind::Ctrl ||
           current().kind == TokenKind::NegCtrl) {
      if (modifiers.size() >= MODIFIER_DEPTH_LIMIT) {
        return sink.error(
            current().loc,
            Twine("gate modifier depth exceeds the limit of ") +
                Twine(static_cast<unsigned>(MODIFIER_DEPTH_LIMIT)));
      }
      auto modifier = parseModifier();
      if (failed(modifier)) {
        return failure();
      }
      modifiers.push_back(*modifier);
      if (failed(expect(TokenKind::At))) {
        return failure();
      }
    }

    switch (current().kind) {
    case TokenKind::Gphase: {
      call.identifier = "gphase";
      advance();
      break;
    }
    case TokenKind::Identifier: {
      call.identifier = current().identifier;
      advance();
      break;
    }
    default:
      if (current().kind == TokenKind::UnsupportedKeyword) {
        return unsupportedKeyword();
      }
      return sink.error(current().loc, "expected gate name");
    }

    // Parse parameters
    if (current().kind == TokenKind::LParen) {
      // OpenQASM 2 gate parameters use real arithmetic for integer literals.
      llvm::SaveAndRestore parameterGuard(realGateParameters,
                                          sink.isOpenQASM2());
      advance();
      while (current().kind != TokenKind::RParen) {
        auto parameter = parseExpression();
        if (failed(parameter)) {
          return failure();
        }
        parameters.push_back(*parameter);
        if (current().kind != TokenKind::RParen &&
            failed(expect(TokenKind::Comma))) {
          return failure();
        }
      }
      advance(); // )
    }

    if (current().kind == TokenKind::LBracket) {
      return sink.error(current().loc,
                        "gate-call designators are outside the supported "
                        "OpenQASM subset");
    }

    // Parse target qubits
    while (current().kind != TokenKind::Semicolon) {
      auto operand = parseGateOperand();
      if (failed(operand)) {
        return failure();
      }
      operands.push_back(*operand);
      if (current().kind != TokenKind::Semicolon &&
          failed(expect(TokenKind::Comma))) {
        return failure();
      }
    }
    advance(); // ;

    call.modifiers = modifiers;
    call.parameters = parameters;
    call.operands = operands;
    return call;
  }

  [[nodiscard]] FailureOr<Modifier> parseModifier() {
    Modifier modifier;
    switch (current().kind) {
    case TokenKind::Inv:
      modifier.kind = Modifier::Kind::Inv;
      advance();
      return modifier;
    case TokenKind::Pow:
      modifier.kind = Modifier::Kind::Pow;
      advance();
      if (failed(expect(TokenKind::LParen))) {
        return failure();
      }
      {
        auto argument = parseExpression();
        if (failed(argument)) {
          return failure();
        }
        modifier.argument = *argument;
      }
      if (failed(expect(TokenKind::RParen))) {
        return failure();
      }
      return modifier;
    case TokenKind::Ctrl:
    case TokenKind::NegCtrl:
      modifier.kind = current().kind == TokenKind::Ctrl
                          ? Modifier::Kind::Ctrl
                          : Modifier::Kind::NegCtrl;
      advance();
      if (current().kind == TokenKind::LParen) {
        advance();
        auto argument = parseExpression();
        if (failed(argument)) {
          return failure();
        }
        modifier.argument = *argument;
        if (failed(expect(TokenKind::RParen))) {
          return failure();
        }
      }
      return modifier;
    default:
      return sink.error(current().loc, "expected a gate modifier");
    }
  }

  [[nodiscard]] FailureOr<Operand> parseGateOperand() {
    Operand operand;
    operand.location = current().loc;
    if (current().kind == TokenKind::HardwareQubit) {
      operand.hardwareQubit = static_cast<uint64_t>(current().intValue);
      advance();
      return operand;
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected a gate operand");
    }
    operand.identifier = current().identifier;
    advance();
    if (current().kind == TokenKind::LBracket &&
        failed(parseSubscript(operand.index, operand.slice))) {
      return failure();
    }
    return operand;
  }

  [[nodiscard]] FailureOr<BitReference> parseBitReference() {
    BitReference reference;
    reference.location = current().loc;
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected an identifier");
    }
    reference.identifier = current().identifier;
    advance();
    if (current().kind == TokenKind::LBracket &&
        failed(parseSubscript(reference.index, reference.slice,
                              &reference.additionalIndices))) {
      return failure();
    }
    return reference;
  }

  [[nodiscard]] LogicalResult
  parseIdentifierList(SmallVectorImpl<StringRef>& identifiers) {
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected an identifier");
    }
    identifiers.push_back(current().identifier);
    advance();
    while (current().kind == TokenKind::Comma) {
      advance();
      if (current().kind != TokenKind::Identifier) {
        break;
      }
      identifiers.push_back(current().identifier);
      advance();
    }
    return success();
  }

  //===--- Control flow -------------------------------------------------===//

  [[nodiscard]] LogicalResult parseIf() {
    const auto loc = current().loc;
    advance(); // if
    if (failed(expect(TokenKind::LParen))) {
      return failure();
    }
    auto conditionOrFailure = parseExpression();
    if (failed(conditionOrFailure)) {
      return failure();
    }
    if (failed(expect(TokenKind::RParen))) {
      return failure();
    }
    return sink.ifStmt(
        loc, *conditionOrFailure, [this] { return parseBlock(); },
        [this] { return parseElse(); });
  }

  [[nodiscard]] LogicalResult parseElse() {
    if (current().kind != TokenKind::Else) {
      return success();
    }
    advance(); // else
    return parseBlock();
  }

  [[nodiscard]] LogicalResult parseSwitch() {
    const auto loc = current().loc;
    advance(); // switch
    if (failed(expect(TokenKind::LParen))) {
      return failure();
    }
    auto control = parseExpression();
    if (failed(control) || failed(expect(TokenKind::RParen))) {
      return failure();
    }
    return sink.switchStmt(loc, *control, [this] { return parseSwitchBody(); });
  }

  [[nodiscard]] LogicalResult parseSwitchBody() {
    if (failed(expect(TokenKind::LBrace))) {
      return failure();
    }
    bool sawCase = false;
    bool sawDefault = false;
    while (!atEnd() && current().kind != TokenKind::RBrace) {
      const auto loc = current().loc;
      if (current().kind == TokenKind::Case) {
        if (sawDefault) {
          return sink.error(loc, "case statements must precede default");
        }
        sawCase = true;
        advance(); // case
        SmallVector<SyntaxExpressionId> labels;
        while (true) {
          auto label = parseExpression();
          if (failed(label)) {
            return failure();
          }
          labels.push_back(*label);
          if (current().kind != TokenKind::Comma) {
            break;
          }
          advance();
        }
        if (failed(sink.switchCase(loc, labels,
                                   [this] { return parseBlock(); }))) {
          return failure();
        }
        continue;
      }
      if (current().kind == TokenKind::Default) {
        if (sawDefault) {
          return sink.error(loc, "switch statement has multiple default cases");
        }
        sawDefault = true;
        advance(); // default
        if (failed(sink.switchDefault(loc, [this] { return parseBlock(); }))) {
          return failure();
        }
        continue;
      }
      return sink.error(current().loc,
                        "expected 'case' or 'default' in switch statement");
    }
    if (!sawCase) {
      return sink.error(current().loc,
                        "switch statement requires at least one case");
    }
    return expect(TokenKind::RBrace);
  }

  [[nodiscard]] LogicalResult parseFor() {
    const auto loc = current().loc;
    advance(); // for

    if (current().kind == TokenKind::UnsupportedKeyword) {
      return unsupportedKeyword();
    }
    SyntaxFor loop;
    switch (current().kind) {
    case TokenKind::Int:
      loop.type = ScalarKind::Int;
      break;
    case TokenKind::Uint:
      loop.type = ScalarKind::Uint;
      break;
    case TokenKind::Float:
      loop.type = ScalarKind::Float;
      break;
    case TokenKind::Bool:
      loop.type = ScalarKind::Bool;
      break;
    case TokenKind::Angle:
      loop.type = ScalarKind::Angle;
      break;
    default:
      return sink.error(current().loc, "expected a scalar type after 'for'");
    }
    advance(); // type
    if (loop.type != ScalarKind::Bool &&
        current().kind == TokenKind::LBracket) {
      auto width = parseDesignator();
      if (failed(width)) {
        return failure();
      }
      loop.width = *width;
    }

    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected loop variable");
    }
    loop.inductionVariable = current().identifier;
    advance(); // identifier

    if (failed(expect(TokenKind::In))) {
      return failure();
    }
    if (current().kind != TokenKind::LBracket) {
      auto iterable = parseExpression();
      if (failed(iterable)) {
        return failure();
      }
      loop.iterable = *iterable;
      return sink.forStmt(loc, std::move(loop),
                          [this] { return parseBlock(); });
    }
    advance(); // [
    auto start = parseExpression();
    if (failed(start)) {
      return failure();
    }
    if (failed(expect(TokenKind::Colon))) {
      return failure();
    }
    auto second = parseExpression();
    if (failed(second)) {
      return failure();
    }

    SyntaxExpressionId step = 0;
    SyntaxExpressionId stop = 0;
    if (current().kind == TokenKind::Colon) {
      advance();
      auto third = parseExpression();
      if (failed(third)) {
        return failure();
      }
      step = *second;
      stop = *third;
    } else {
      SyntaxExpression one;
      one.location = loc;
      one.kind = Expr::Kind::Int;
      one.integer = 1;
      step = sink.addExpression(one);
      stop = *second;
    }
    if (failed(expect(TokenKind::RBracket))) {
      return failure();
    }

    loop.start = *start;
    loop.step = step;
    loop.stop = stop;
    return sink.forStmt(loc, std::move(loop), [this] { return parseBlock(); });
  }

  [[nodiscard]] LogicalResult parseWhile() {
    const auto loc = current().loc;
    advance(); // while
    if (failed(expect(TokenKind::LParen))) {
      return failure();
    }
    auto conditionOrFailure = parseExpression();
    if (failed(conditionOrFailure)) {
      return failure();
    }
    if (failed(expect(TokenKind::RParen))) {
      return failure();
    }
    return sink.whileStmt(loc, *conditionOrFailure,
                          [this] { return parseBlock(); });
  }

  //===--- Expressions --------------------------------------------------===//

  /// Parse an expression using OpenQASM's precedence hierarchy.
  [[nodiscard]] FailureOr<SyntaxExpressionId> parseExpression() {
    auto lhs = parseLogicalOr();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::DoublePlus) {
      const auto loc = current().loc;
      advance();
      auto rhs = parseLogicalOr();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(Expr::Kind::Concat, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseLogicalOr() {
    auto lhs = parseLogicalAnd();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::PipePipe) {
      const auto loc = current().loc;
      advance();
      auto rhs = parseLogicalAnd();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(Expr::Kind::Or, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseLogicalAnd() {
    auto lhs = parseBitwiseOr();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::AmpAmp) {
      const auto loc = current().loc;
      advance();
      auto rhs = parseBitwiseOr();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(Expr::Kind::And, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseBitwiseOr() {
    auto lhs = parseBitwiseXor();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::Pipe) {
      const auto loc = current().loc;
      advance();
      auto rhs = parseBitwiseXor();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(Expr::Kind::BitOr, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseBitwiseXor() {
    auto lhs = parseBitwiseAnd();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (!sink.isOpenQASM2() && current().kind == TokenKind::Caret) {
      const auto loc = current().loc;
      advance();
      auto rhs = parseBitwiseAnd();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(Expr::Kind::BitXor, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseBitwiseAnd() {
    auto lhs = parseEquality();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::Amp) {
      const auto loc = current().loc;
      advance();
      auto rhs = parseEquality();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(Expr::Kind::BitAnd, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseEquality() {
    auto lhs = parseRelational();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::EqualsEquals ||
           current().kind == TokenKind::NotEquals) {
      const auto kind = current().kind == TokenKind::EqualsEquals
                            ? Expr::Kind::Equal
                            : Expr::Kind::NotEqual;
      const auto loc = current().loc;
      advance();
      auto rhs = parseRelational();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(kind, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseRelational() {
    auto lhs = parseShift();
    if (failed(lhs)) {
      return failure();
    }
    const auto kind = [&]() -> std::optional<Expr::Kind> {
      switch (current().kind) {
      case TokenKind::Less:
        return Expr::Kind::Less;
      case TokenKind::LessEquals:
        return Expr::Kind::LessEqual;
      case TokenKind::Greater:
        return Expr::Kind::Greater;
      case TokenKind::GreaterEquals:
        return Expr::Kind::GreaterEqual;
      default:
        return std::nullopt;
      }
    }();
    if (!kind) {
      return lhs;
    }
    const auto loc = current().loc;
    advance();
    auto rhs = parseShift();
    if (failed(rhs)) {
      return failure();
    }
    return makeBinary(*kind, *lhs, *rhs, loc);
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseShift() {
    auto lhs = parseAdditive();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::ShiftLeft ||
           current().kind == TokenKind::ShiftRight) {
      const auto kind = current().kind == TokenKind::ShiftLeft
                            ? Expr::Kind::ShiftLeft
                            : Expr::Kind::ShiftRight;
      const auto loc = current().loc;
      advance();
      auto rhs = parseAdditive();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(kind, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseAdditive() {
    auto lhs = parseTerm();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::Plus ||
           current().kind == TokenKind::Minus) {
      const auto kind =
          current().kind == TokenKind::Plus ? Expr::Kind::Add : Expr::Kind::Sub;
      const auto loc = current().loc;
      advance();
      auto rhs = parseTerm();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(kind, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseTerm() {
    auto lhs = parseUnary();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    while (current().kind == TokenKind::Asterisk ||
           current().kind == TokenKind::Slash ||
           current().kind == TokenKind::Percent) {
      auto kind = Expr::Kind::Mul;
      if (current().kind == TokenKind::Slash) {
        kind = Expr::Kind::Div;
      } else if (current().kind == TokenKind::Percent) {
        kind = Expr::Kind::Mod;
      }
      const auto loc = current().loc;
      advance();
      auto rhs = parseUnary();
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(kind, result, *rhs, loc);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseUnary() {
    ++recursiveExpressionDepth;
    auto depthGuard = llvm::scope_exit([&] { --recursiveExpressionDepth; });
    if (recursiveExpressionDepth > RECURSIVE_EXPRESSION_DEPTH_LIMIT) {
      return sink.error(
          current().loc,
          Twine("expression nesting exceeds the limit of ") +
              Twine(static_cast<unsigned>(RECURSIVE_EXPRESSION_DEPTH_LIMIT)));
    }
    if (current().kind == TokenKind::Minus ||
        current().kind == TokenKind::ExclamationPoint ||
        current().kind == TokenKind::Tilde) {
      const auto loc = current().loc;
      auto kind = Expr::Kind::Neg;
      if (current().kind == TokenKind::Tilde) {
        kind = Expr::Kind::BitNot;
      } else if (current().kind == TokenKind::ExclamationPoint) {
        kind = Expr::Kind::Not;
      }
      advance();
      auto operand = parseUnary();
      if (failed(operand)) {
        return failure();
      }
      SyntaxExpression expr;
      expr.location = loc;
      expr.kind = kind;
      expr.lhs = *operand;
      return sink.addExpression(std::move(expr));
    }
    return parsePower();
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parsePower() {
    auto lhs = parsePrimary();
    if (failed(lhs) ||
        (current().kind != TokenKind::DoubleAsterisk &&
         !(sink.isOpenQASM2() && current().kind == TokenKind::Caret))) {
      return lhs;
    }
    const auto loc = current().loc;
    advance();
    auto rhs = parseUnary();
    if (failed(rhs)) {
      return failure();
    }
    return makeBinary(Expr::Kind::Pow, *lhs, *rhs, loc);
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parsePrimary() {
    SyntaxExpression expr;
    expr.location = current().loc;
    switch (current().kind) {
    case TokenKind::StringLiteral:
      expr.kind = Expr::Kind::BitString;
      expr.identifier = current().stringValue;
      if (expr.identifier.empty() ||
          !llvm::all_of(
              expr.identifier,
              [](char c) { return c == '0' || c == '1' || c == '_'; }) ||
          llvm::all_of(expr.identifier, [](char c) { return c == '_'; })) {
        return sink.error(current().loc, "bit strings require binary digits");
      }
      advance();
      return sink.addExpression(std::move(expr));
    case TokenKind::True:
    case TokenKind::False:
      expr.kind = Expr::Kind::Bool;
      expr.boolean = current().kind == TokenKind::True;
      advance();
      return sink.addExpression(std::move(expr));
    case TokenKind::FloatLiteral:
      expr.kind = Expr::Kind::Float;
      expr.floatingPoint = current().floatValue;
      advance();
      return sink.addExpression(std::move(expr));
    case TokenKind::IntegerLiteral:
      expr.kind = Expr::Kind::Int;
      expr.integer = current().intValue;
      if (current().wideInteger) {
        expr.wideInteger = current().stringValue;
      }
      advance();
      if (realGateParameters) {
        const auto integer = sink.addExpression(expr);
        return sink.addExpression({
            .kind = Expr::Kind::FloatCast,
            .location = expr.location,
            .rhs = integer,
        });
      }
      return sink.addExpression(std::move(expr));
    case TokenKind::Bool:
    case TokenKind::Bit:
    case TokenKind::Int:
    case TokenKind::Uint:
    case TokenKind::Float:
    case TokenKind::Angle: {
      const auto type = current().kind;
      advance();
      std::optional<SyntaxExpressionId> size;
      if (current().kind == TokenKind::LBracket) {
        auto designator = parseDesignator();
        if (failed(designator)) {
          return failure();
        }
        size = *designator;
      }
      if (failed(expect(TokenKind::LParen))) {
        return failure();
      }
      auto operand = parseExpression();
      if (failed(operand) || failed(expect(TokenKind::RParen))) {
        return failure();
      }
      expr.kind = type == TokenKind::Int     ? Expr::Kind::IntCast
                  : type == TokenKind::Uint  ? Expr::Kind::UintCast
                  : type == TokenKind::Bool  ? Expr::Kind::BoolCast
                  : type == TokenKind::Float ? Expr::Kind::FloatCast
                  : type == TokenKind::Bit   ? Expr::Kind::BitCast
                                             : Expr::Kind::AngleCast;
      expr.lhs = size;
      expr.rhs = *operand;
      return sink.addExpression(std::move(expr));
    }
    case TokenKind::Identifier: {
      if (peek().kind == TokenKind::LParen) {
        const auto name = current().identifier;
        const auto kind = getMathFunctionKind(
            sink.isOpenQASM2() && name == "ln" ? "log" : name);
        if (!kind) {
          expr.kind = Expr::Kind::Call;
          expr.identifier = current().identifier;
          advance();
          advance();
          while (current().kind != TokenKind::RParen) {
            auto argument = parseExpression();
            if (failed(argument)) {
              return failure();
            }
            expr.arguments.push_back(*argument);
            if (current().kind != TokenKind::RParen &&
                failed(expect(TokenKind::Comma))) {
              return failure();
            }
          }
          advance();
          return sink.addExpression(expr);
        }
        return parseBuiltinCall(*kind, expr);
      }
      expr.kind = Expr::Kind::Identifier;
      expr.identifier = current().identifier;
      advance();
      if (current().kind == TokenKind::LBracket) {
        if (failed(parseSubscript(expr.lhs, expr.slice,
                                  &expr.additionalIndices))) {
          return failure();
        }
        expr.kind = expr.slice ? Expr::Kind::Slice : Expr::Kind::Index;
      }
      return sink.addExpression(std::move(expr));
    }
    // `pow` is also a gate modifier, so it has a dedicated token.
    case TokenKind::Pow:
      return parseBuiltinCall(Expr::Kind::BuiltinPow, expr);
    case TokenKind::SizeOf:
      return parseBuiltinCall(Expr::Kind::SizeOf, expr);
    case TokenKind::LParen: {
      advance();
      auto inner = parseExpression();
      if (failed(inner)) {
        return failure();
      }
      if (failed(expect(TokenKind::RParen))) {
        return failure();
      }
      return *inner;
    }
    case TokenKind::UnsupportedKeyword:
      return unsupportedKeyword();
    default:
      return sink.error(current().loc, "expected expression");
    }
  }

  /// Parse the argument list of a call to the built-in function @p kind.
  [[nodiscard]] FailureOr<SyntaxExpressionId>
  parseBuiltinCall(Expr::Kind kind, SyntaxExpression expr) {
    expr.kind = kind;
    advance(); // function name

    if (failed(expect(TokenKind::LParen))) {
      return failure();
    }

    auto lhs = parseExpression();
    if (failed(lhs)) {
      return failure();
    }
    expr.lhs = *lhs;

    if (kind == Expr::Kind::BuiltinMod || kind == Expr::Kind::BuiltinPow ||
        kind == Expr::Kind::RotateLeft || kind == Expr::Kind::RotateRight ||
        (kind == Expr::Kind::SizeOf && current().kind == TokenKind::Comma)) {
      if (failed(expect(TokenKind::Comma))) {
        return failure();
      }
      auto rhs = parseExpression();
      if (failed(rhs)) {
        return failure();
      }
      expr.rhs = *rhs;
    }

    if (failed(expect(TokenKind::RParen))) {
      return failure();
    }
    return sink.addExpression(std::move(expr));
  }

  [[nodiscard]] SyntaxExpressionId makeBinary(const Expr::Kind kind,
                                              SyntaxExpressionId lhs,
                                              SyntaxExpressionId rhs,
                                              const SMLoc loc) {
    SyntaxExpression expr;
    expr.location = loc;
    expr.kind = kind;
    expr.lhs = lhs;
    expr.rhs = rhs;
    return sink.addExpression(std::move(expr));
  }

  // Parser collaborators are mandatory and outlive this single parse.
  Lexer& lexer;
  SyntaxBuilder& sink;
  Token currentToken;
  Token nextToken;
  bool realGateParameters = false;
  size_t blockDepth = 0;
  size_t recursiveExpressionDepth = 0;
};

} // namespace mlir::openqasm::frontend::detail
