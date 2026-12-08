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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/SMLoc.h"

#include <cstdint>
#include <iterator>
#include <optional>

namespace mlir::openqasm::frontend::detail {

/// The kind of a lexical token.
enum class TokenKind : uint8_t {
  Eof,
  Error,
  UnterminatedComment,
  UnsupportedKeyword,

  // Keywords
  OpenQASM,
  Include,
  Const,
  Array,
  Readonly,
  Mutable,
  Dim,
  Qubit,
  Qreg,
  Bit,
  CReg,
  Gate,
  Def,
  Return,
  Opaque,
  Input,
  Output,
  Barrier,
  Reset,
  Delay,
  Measure,
  If,
  Else,
  For,
  While,
  Break,
  Continue,
  Switch,
  Case,
  Default,
  In,
  Gphase,
  Inv,
  Pow,
  SizeOf,
  Ctrl,
  NegCtrl,

  // Types
  Int,
  Uint,
  Bool,
  Float,
  Angle,
  Duration,
  True,
  False,

  // Identifiers and literals
  Identifier,
  HardwareQubit,
  StringLiteral,
  IntegerLiteral,
  FloatLiteral,

  // Punctuation
  LParen,
  RParen,
  LBracket,
  RBracket,
  LBrace,
  RBrace,
  Comma,
  Semicolon,
  Colon,
  Arrow,
  At,

  // Operators
  Equals,
  Plus,
  DoublePlus,
  Minus,
  Asterisk,
  DoubleAsterisk,
  Slash,
  Percent,
  Tilde,
  Amp,
  Pipe,
  Caret,
  ShiftLeft,
  ShiftRight,
  ExclamationPoint,
  AmpAmp,         // `&&`
  PipePipe,       // `||`
  CompoundAssign, // `+=`, `-=`, ...

  // Comparisons
  EqualsEquals,
  NotEquals,
  Less,
  LessEquals,
  Greater,
  GreaterEquals,
};

/// A human-readable name for @p kind, used in diagnostics.
[[nodiscard]] StringRef describe(TokenKind kind);

/// A single lexical token.
///
/// Spellings are zero-copy views into the source buffer. Literals are
/// pre-parsed.
struct Token {
  TokenKind kind = TokenKind::Eof;
  SMLoc loc;
  StringRef identifier;  ///< For `Identifier` tokens.
  StringRef stringValue; ///< For `StringLiteral` tokens / wide integers.
  StringRef spelling;    ///< Zero-copy source spelling.
  uint64_t intValue = 0;
  double floatValue = 0.0;
  bool wideInteger = false; ///< True when an integer literal exceeds `uint64_t`

  /// Return the exact integer value of a numeric literal when it fits.
  [[nodiscard]] std::optional<uint64_t> exactUnsignedValue() const;
};

/// A zero-copy lexer over an OpenQASM source buffer.
///
/// The lexer holds pointers into the buffer and produces tokens on demand
/// without allocating. Token locations are `SMLoc`s into the buffer, so they
/// can be resolved to line/column via the owning `llvm::SourceMgr`.
class Lexer {
public:
  explicit Lexer(StringRef buffer) : cur(buffer.begin()), end(buffer.end()) {}

  /// Produce the next token, or an `Eof`/`Error` token at the end/on failure.
  [[nodiscard]] Token next();

private:
  [[nodiscard]] bool atEnd() const { return cur == end; }

  /// The character after the cursor, or `'\0'` at the end of the buffer.
  [[nodiscard]] char peek() const {
    if (atEnd()) {
      return '\0';
    }
    const auto* const next = std::next(cur);
    return next != end ? *next : '\0';
  }

  /// Skip whitespace and comments.
  ///
  /// @return The start of an unterminated block comment, or `nullptr` if the
  /// trivia is well-formed.
  [[nodiscard]] const char* skipTrivia();

  [[nodiscard]] Token lexIdentifierOrKeyword(const char* start);
  [[nodiscard]] Token lexNumber(const char* start);
  [[nodiscard]] Token lexString(const char* start, char quote);
  [[nodiscard]] Token lexHardwareQubit(const char* start);

  const char* cur;
  const char* end;
};

} // namespace mlir::openqasm::frontend::detail
