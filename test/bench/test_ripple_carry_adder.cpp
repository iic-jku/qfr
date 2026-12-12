/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/JSON.hpp"
#include "bench/RippleCarryAdder.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include <string>
#include <system_error>

namespace mqt::bench {

TEST(RippleCarryAdder, EvaluatesCarryBeyondMachineWidth) {
  const std::string ones(130, '1');
  const std::string zeros(130, '0');
  const auto full = llvm::cantFail(RippleCarryAdder::create(
      {.addend = ones, .accumulator = zeros, .carryIn = true}));
  const auto expected = "1" + zeros;
  EXPECT_EQ(full.expectedResult(), expected);
  EXPECT_EQ(full.output().width, expected.size());
  EXPECT_EQ(full.probability(expected), 1.);
  const auto recorded =
      llvm::cantFail(full.evaluate({{expected, 3}, {"0" + zeros, 1}}));
  EXPECT_DOUBLE_EQ(recorded.totalVariationDistance, 0.25);
  EXPECT_EQ(recorded.successProbability, 0.75);

  const auto fixed = llvm::cantFail(RippleCarryAdder::create({
      .addend = ones,
      .accumulator = std::string(129, '0') + "1",
      .kind = RippleCarryAdderKind::Fixed,
  }));
  EXPECT_EQ(fixed.expectedResult(), zeros);
}

TEST(RippleCarryAdder, ResolvesDefaultsAndExplicitParameters) {
  const auto defaults = llvm::cantFail(rippleCarryAdderFromInstanceSpecificationJSON(
      R"({"schema_version":1,"benchmark":"ripple-carry-adder","parameters":{"addend":"00","accumulator":"01"}})"));
  EXPECT_EQ(defaults.expectedResult(), "001");
  EXPECT_EQ(defaults.options().kind, RippleCarryAdderKind::Full);
  EXPECT_EQ(defaults.options().method, RippleCarryAdderMethod::CDKM);
  EXPECT_FALSE(defaults.options().carryIn);
  const auto selected = llvm::cantFail(rippleCarryAdderFromInstanceSpecificationJSON(
      R"({"schema_version":1,"benchmark":"ripple-carry-adder","parameters":{"method":"vbe","kind":"half","addend":"00","accumulator":"01"}})"));
  EXPECT_NE(caseId(defaults), caseId(selected));
  EXPECT_EQ(selected.options().method, RippleCarryAdderMethod::VBE);
  EXPECT_EQ(selected.options().kind, RippleCarryAdderKind::Half);
}

TEST(RippleCarryAdder, DescribesAndResolvesCarryIn) {
  const auto schema = llvm::cantFail(llvm::json::parse(
      llvm::cantFail(describeBenchmarkJSON("ripple-carry-adder"))));
  const auto* parameters =
      schema.getAsObject()->getObject("properties")->getObject("parameters");
  ASSERT_NE(parameters, nullptr);
  ASSERT_NE(parameters->get("if"), nullptr);
  ASSERT_NE(parameters->get("then"), nullptr);
  EXPECT_EQ(
      *parameters->get("if"),
      llvm::cantFail(llvm::json::parse(
          R"({"properties":{"carry_in":{"const":true}},"required":["carry_in"]})")));
  EXPECT_EQ(*parameters->get("then"),
            llvm::cantFail(llvm::json::parse(
                R"({"properties":{"kind":{"const":"full"}}})")));

  const auto parsed = llvm::cantFail(parseInstanceSpecificationJSON(
      R"({"schema_version":1,"benchmark":"ripple-carry-adder","parameters":{"addend":"11","accumulator":"00","carry_in":true}})"));
  const auto manifest = llvm::cantFail(llvm::json::parse(parsed.manifestJSON));
  EXPECT_EQ(manifest.getAsObject()->getObject("parameters")->getString("kind"),
            "full");
  EXPECT_EQ(manifest.getAsObject()
                ->getObject("reference")
                ->getString("success_outcome"),
            "100");
}

TEST(RippleCarryAdder, RejectsInvalidParameters) {
  for (const auto* parameters : {
           R"({"addend":"","accumulator":""})",
           R"({"addend":"10","accumulator":"1"})",
           R"({"addend":"1","accumulator":"+"})",
           R"({"addend":"1","accumulator":"0","kind":"half","carry_in":true})",
           R"({"addend":"1","accumulator":"0","method":"vba"})",
           R"({"addend":"1","accumulator":"0","kind":"unknown"})",
           R"({"addend":"1","accumulator":"0","carry_in":1})",
       }) {
    const auto instance =
        std::string{
            R"({"schema_version":1,"benchmark":"ripple-carry-adder","parameters":)"} +
        parameters + "}";
    test::expectInvalidJSON(
        [&] { return rippleCarryAdderFromInstanceSpecificationJSON(instance); },
        "");
  }
  const std::string tooWide(RippleCarryAdderOptions::MAX_BITS + 1U, '0');
  test::expectError(
      RippleCarryAdder::create({.addend = tooWide, .accumulator = tooWide}),
      std::errc::invalid_argument);
}

} // namespace mqt::bench
