/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/RealNumber.hpp"

#include "dd/DDDefinitions.hpp"
#include "dd/LinkedListBase.hpp"

#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cstdint>
#include <cstdlib>

namespace dd {
namespace {
constexpr std::uintptr_t NEG_FLAG = std::uintptr_t{1} << 0U;
constexpr std::uintptr_t MARK_FLAG = std::uintptr_t{1} << 1U;
constexpr std::uintptr_t IMMORTAL_FLAG = std::uintptr_t{1} << 2U;
}; // namespace

RealNumber* RealNumber::next() const noexcept {
  return RealNumber::getAlignedPointer(reinterpret_cast<RealNumber*>(next_));
}

void RealNumber::setNext(LLBase* next) noexcept {
  const auto flags =
      reinterpret_cast<uintptr_t>(next_) & (MARK_FLAG | IMMORTAL_FLAG);
  next_ = reinterpret_cast<LLBase*>(reinterpret_cast<uintptr_t>(next) | flags);
}

RealNumber* RealNumber::getAlignedPointer(const RealNumber* e) noexcept {
  return reinterpret_cast<RealNumber*>(
      reinterpret_cast<std::uintptr_t>(e) &
      (~(NEG_FLAG | MARK_FLAG | IMMORTAL_FLAG)));
}

RealNumber* RealNumber::getNegativePointer(const RealNumber* e) noexcept {
  return reinterpret_cast<RealNumber*>(reinterpret_cast<std::uintptr_t>(e) |
                                       NEG_FLAG);
}

RealNumber* RealNumber::flipPointerSign(const RealNumber* e) noexcept {
  if (exactlyZero(e)) {
    return &constants::zero;
  }
  return reinterpret_cast<RealNumber*>(reinterpret_cast<std::uintptr_t>(e) ^
                                       NEG_FLAG);
}

// Only package-owned entries participate in collection. Independent packages
// share the static numbers, including their sign-tagged aliases.
void RealNumber::mark(RealNumber* e) noexcept {
  auto* p = getAlignedPointer(e);
  if (constants::isStaticNumber(p)) {
    return;
  }
  p->next_ = reinterpret_cast<LLBase*>(
      reinterpret_cast<std::uintptr_t>(p->next_) | MARK_FLAG);
}

void RealNumber::unmark(RealNumber* e) noexcept {
  auto* p = getAlignedPointer(e);
  if (constants::isStaticNumber(p)) {
    return;
  }
  p->next_ = reinterpret_cast<LLBase*>(
      reinterpret_cast<std::uintptr_t>(p->next_) & ~MARK_FLAG);
}

void RealNumber::immortalize(RealNumber* e) noexcept {
  auto* p = getAlignedPointer(e);
  if (constants::isStaticNumber(p)) {
    return;
  }
  p->next_ = reinterpret_cast<LLBase*>(
      reinterpret_cast<std::uintptr_t>(p->next_) | IMMORTAL_FLAG);
}

bool RealNumber::isNegativePointer(const RealNumber* e) noexcept {
  return (reinterpret_cast<std::uintptr_t>(e) & NEG_FLAG) != 0U;
}

bool RealNumber::isMarked(const RealNumber* e) noexcept {
  const RealNumber* p = getAlignedPointer(e);
  return (reinterpret_cast<std::uintptr_t>(p->next_) & MARK_FLAG) != 0U;
}

bool RealNumber::isImmortal(const RealNumber* e) noexcept {
  const RealNumber* p = getAlignedPointer(e);
  return (reinterpret_cast<std::uintptr_t>(p->next_) & IMMORTAL_FLAG) != 0U;
}

fp RealNumber::val(const RealNumber* e) noexcept {
  assert(e != nullptr);
  if (isNegativePointer(e)) {
    return -getAlignedPointer(e)->value;
  }
  return e->value;
}

bool RealNumber::approximatelyEquals(const fp left, const fp right) noexcept {
  return std::abs(left - right) <= eps;
}

bool RealNumber::approximatelyEquals(const RealNumber* left,
                                     const RealNumber* right) noexcept {
  return left == right || approximatelyEquals(val(left), val(right));
}

bool RealNumber::approximatelyZero(const fp e) noexcept {
  return std::abs(e) <= eps;
}

bool RealNumber::approximatelyZero(const RealNumber* e) noexcept {
  return e == &constants::zero || approximatelyZero(val(e));
}

void RealNumber::writeBinary(const RealNumber* e, llvm::raw_ostream& os) {
  const auto temp = val(e);
  writeBinary(temp, os);
}

void RealNumber::writeBinary(const fp num, llvm::raw_ostream& os) {
  os.write(reinterpret_cast<const char*>(&num), sizeof(fp));
}

namespace constants {
// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
RealNumber zero{{nullptr}, 0.};
RealNumber one{{nullptr}, 1.};
RealNumber sqrt2over2{{nullptr}, SQRT2_2};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)
} // namespace constants
} // namespace dd
