/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "gtest/gtest.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/VersionTuple.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace mqt::test::compiler {
template <class T> [[nodiscard]] static T valid(llvm::Expected<T> value) {
  return llvm::cantFail(std::move(value));
}

template <class T>
static void expectInvalid(llvm::Expected<T> value,
                          const std::string_view expectedMessage) {
  ASSERT_FALSE(value);
  EXPECT_EQ(llvm::toString(value.takeError()), expectedMessage);
}

/// Parse a target attribute and expect target construction to reject it.
static void expectInvalidTarget(mlir::MLIRContext& context,
                                const std::string& source,
                                const std::string_view expectedMessage) {
  SCOPED_TRACE(source);
  const auto attribute =
      mlir::dyn_cast_if_present<mlir::mqt::CompilationTargetAttr>(
          mlir::parseAttribute(source, &context));
  ASSERT_TRUE(attribute);
  expectInvalid(mlir::CompilerTarget::create(attribute), expectedMessage);
}

namespace {

using Target = mlir::CompilerTarget;
using Connectivity = Target::Connectivity;
using Coupling = Target::Coupling;
using DurationUnit = Target::DurationUnit;
using GateKind = Target::GateKind;
using OperationCapability = Target::OperationCapability;
using Arity = OperationCapability::Arity;
using NativeOperations = Target::NativeOperations;
using Site = Target::Site;
using SiteId = Target::SiteId;
using SiteTuple = Target::SiteTuple;

TEST(CompilerTargetTest, FixedRBasisRequiresRZAndUsableQuarterTurns) {
  for (const bool includeRZ : {false, true}) {
    for (const double theta : {std::numbers::pi / 4., std::numbers::pi / 2.}) {
      for (const std::optional<double> phi :
           {std::optional<double>{}, {0.}, {.1}}) {
        std::vector operations{
            valid(OperationCapability::create("r", 1, 2, {}, std::nullopt,
                                              std::nullopt, {theta, phi})),
            valid(OperationCapability::create("rzz", 2, 1)),
        };
        if (includeRZ) {
          operations.push_back(valid(OperationCapability::create("rz", 1, 1)));
        }
        const auto target =
            valid(Target::create(2, Connectivity::allToAll(),
                                 NativeOperations::fromOperations(operations)));
        const bool usable =
            includeRZ && theta == std::numbers::pi / 2. && (!phi || *phi == 0.);
        ASSERT_EQ(target.synthesisBasis().has_value(), usable);
        if (usable) {
          EXPECT_EQ(target.synthesisBasis()->singleQubit,
                    Target::SingleQubitBasis::ZSXX);
          ASSERT_TRUE(target.synthesisBasis()->quarterTurnGates);
          EXPECT_EQ(target.synthesisBasis()->quarterTurnGates->gate,
                    Target::GateKind::R);
        }
      }
    }
  }
}

TEST(PayloadSpecificationTest, ValidatesAndRoundTripsTypedAttribute) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();

  const auto payload = valid(mlir::PayloadSpecification::create(
      {
          .id = "vendor.ir",
          .version = "4.2.0",
          .profile = "dynamic",
          .encoding = mlir::PayloadEncoding::Binary,
      },
      {
          {
              .id = "forward-branching",
              .constraints =
                  {
                      {
                          .id = "max-control-flow-nesting-depth",
                          .value = 8,
                      },
                  },
          },
      },
      true));
  const auto attribute = payload.materialize(context);
  const auto reconstructed =
      valid(mlir::PayloadSpecification::create(attribute));

  EXPECT_EQ(reconstructed.format(), payload.format());
  EXPECT_EQ(reconstructed.capabilities(), payload.capabilities());
  EXPECT_TRUE(reconstructed.optionalCapabilitiesKnown());
  EXPECT_EQ(reconstructed.materialize(context), attribute);

  expectInvalid(
      mlir::PayloadSpecification::create(mlir::mqt::PayloadSpecAttr{}),
      "Invalid payload specification: Payload specification attribute must "
      "not be null");
  expectInvalid(mlir::PayloadSpecification::create(
                    {.id = "qir", .version = "2.1.0.1", .profile = "base"}),
                "Invalid payload specification: Payload version requires a "
                "numeric ceiling or >=, <, <= constraints");
  expectInvalid(
      mlir::PayloadSpecification::create({.id = "", .version = "2.1.0"}),
      "Invalid payload specification: Payload format requires an ID");
  expectInvalid(
      mlir::PayloadSpecification::create(
          {.id = std::string("qir\0", 4), .version = "2.1.0", .profile = {}}),
      "Invalid payload specification: Payload format fields must not contain "
      "null characters");
  expectInvalid(
      mlir::PayloadSpecification::create(
          {.id = "qir", .version = "2.1.0", .profile = {}},
          {{.id = "", .constraints = {}}}),
      "Invalid payload specification: Program capability ID must not be "
      "empty");
  expectInvalid(
      mlir::PayloadSpecification::create(
          {.id = "qir", .version = "2.1.0", .profile = {}},
          {{.id = std::string("x\0", 2), .constraints = {}}}),
      "Invalid payload specification: Program capability ID must not contain "
      "a null character");
  expectInvalid(
      mlir::PayloadSpecification::create(
          {.id = "qir", .version = "2.1.0", .profile = {}},
          {{.id = "capability", .constraints = {{.id = ""}}}}),
      "Invalid payload specification: Program constraint ID must not be "
      "empty");
  expectInvalid(
      mlir::PayloadSpecification::create(
          {.id = "qir", .version = "2.1.0", .profile = {}},
          {
              {
                  .id = "capability",
                  .constraints = {{.id = std::string("x\0", 2)}},
              },
          }),
      "Invalid payload specification: Program constraint ID must not contain "
      "a null character");
  expectInvalid(
      mlir::PayloadSpecification::create(
          {.id = "qir", .version = "2.1.0", .profile = "base"},
          {
              {
                  .id = "integer-computation",
                  .constraints = {{.id = "width"}, {.id = "width"}},
              },
          }),
      "Invalid payload specification: Program capability contains a duplicate "
      "constraint ID");
  expectInvalid(
      mlir::PayloadSpecification::create(
          {.id = "qir", .version = "2.1.0", .profile = "base"},
          {
              {.id = "integer-computation", .value = 64, .constraints = {}},
              {.id = "integer-computation", .value = 64, .constraints = {}},
          }),
      "Invalid payload specification: Payload specification contains "
      "a duplicate capability ID/value pair");
}

TEST(PayloadSpecificationTest, RestrictsCapabilitiesWithoutChangingFormat) {
  using Capability = mlir::ProgramCapability;
  const auto output = valid(mlir::PayloadSpecification::create(
      {.id = "qir", .version = "2.1", .profile = "adaptive"},
      {
          {
              .id = "forward-branching",
              .constraints =
                  {
                      {
                          .id = "max-control-flow-nesting-depth",
                          .value = 8,
                      },
                  },
          },
          {
              .id = "counted-iteration",
              .constraints = {{.id = "max-iteration-count", .value = 4}},
          },
          {.id = "conditional-loop", .constraints = {}},
          {.id = "qir.int-computations", .constraints = {}},
      }));
  const auto target = valid(mlir::PayloadSpecification::create(
      {.id = "vendor.ir", .version = "1", .profile = ""},
      {
          {
              .id = "forward-branching",
              .constraints =
                  {
                      {
                          .id = "max-control-flow-nesting-depth",
                          .value = 2,
                      },
                  },
          },
          {
              .id = "counted-iteration",
              .constraints =
                  {
                      {.id = "max-iteration-count", .value = 16},
                      {.id = "max-control-flow-nesting-depth", .value = 3},
                  },
          },
          {.id = "multiway-branching", .constraints = {}},
      },
      true));
  const auto restricted = output.restrictCapabilities(target);
  EXPECT_EQ(restricted.format(), output.format());
  std::vector<Capability> expected{
      {
          .id = "forward-branching",
          .constraints = {{.id = "max-control-flow-nesting-depth", .value = 2}},
      },
      {
          .id = "counted-iteration",
          .constraints =
              {
                  {.id = "max-iteration-count", .value = 4},
                  {.id = "max-control-flow-nesting-depth", .value = 3},
              },
      },
      {.id = "qir.int-computations", .constraints = {}},
  };
  EXPECT_EQ(restricted.capabilities(), llvm::ArrayRef(expected));
  EXPECT_FALSE(restricted.optionalCapabilitiesKnown());

  auto format = output.format();
  format.encoding = mlir::PayloadEncoding::Binary;
  const auto sameFormat = valid(mlir::PayloadSpecification::create(
      format, {target.capabilities().begin(), target.capabilities().end()},
      true));
  const auto allRestricted = output.restrictCapabilities(sameFormat);
  expected.pop_back();
  EXPECT_EQ(allRestricted.capabilities(), llvm::ArrayRef(expected));

  format.profile = "base";
  const auto otherProfile = valid(mlir::PayloadSpecification::create(
      format, {target.capabilities().begin(), target.capabilities().end()},
      true));
  EXPECT_EQ(output.restrictCapabilities(otherProfile).capabilities(),
            restricted.capabilities());
}

TEST(PayloadSpecificationTest, NormalizesExactVersionComponents) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  for (const auto& [input, expected] : std::array{
           std::pair{"", ""},
           std::pair{"2", "2.0.0"},
           std::pair{"2.1", "2.1.0"},
           std::pair{"2.1.3", "2.1.3"},
       }) {
    SCOPED_TRACE(input);
    // A provider format, so that the unversioned row is valid too.
    const auto payload = valid(mlir::PayloadSpecification::create(
        {.id = "example", .version = input, .profile = "base"}));
    EXPECT_EQ(payload.format().version, expected);
    EXPECT_EQ(
        valid(mlir::PayloadSpecification::create(payload.materialize(context)))
            .format(),
        payload.format());
  }

  EXPECT_EQ(valid(mlir::PayloadSpecification::create({.id = "iqm-json"}))
                .compilerOutput(),
            mlir::ProgramFormat::IQMJSON);
  const auto qir = valid(mlir::PayloadSpecification::create(
      {.id = "qir", .version = "2.1", .profile = "base"}));
  EXPECT_EQ(qir.compilerOutput(), mlir::ProgramFormat::QIRBase);
  for (const auto* version : {"3", "3.0", "3.0.0", "3.1"}) {
    const auto qasm = valid(mlir::PayloadSpecification::create(
        {.id = "openqasm", .version = version}));
    EXPECT_EQ(qasm.compilerOutput(), mlir::ProgramFormat::OpenQASM3);
  }
  expectInvalid(
      mlir::PayloadSpecification::create({.id = "openqasm", .version = "3"},
                                         {{.id = "multiway-branching"}}),
      "Invalid payload specification: OpenQASM 3.0 does not support "
      "multiway branching");
  const auto exactMajor = valid(mlir::PayloadSpecification::create(
      {.id = "qir", .version = "2", .profile = "base"}));
  EXPECT_EQ(exactMajor.compilerOutput(), mlir::ProgramFormat::QIRBase);
}

TEST(PayloadSpecificationTest, NormalizesTypedVersionShorthand) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  const auto attribute = mlir::dyn_cast_if_present<mlir::mqt::PayloadSpecAttr>(
      mlir::parseAttribute(R"mlir(#mqt.payload_spec<
        format = <id = "qir", version = "2.1", profile = "base", encoding = text>,
        capabilities = [], optional_capabilities_known = false>)mlir",
                           &context));
  ASSERT_TRUE(attribute);
  const auto payload = valid(mlir::PayloadSpecification::create(attribute));
  EXPECT_EQ(payload.format().version, "2.1.0");
  EXPECT_EQ(payload.compilerOutput(), mlir::ProgramFormat::QIRBase);
  EXPECT_EQ(payload.materialize(context).getFormat().getVersion().getValue(),
            "2.1.0");
}

TEST(TargetEnvironmentTest, OpenQASMSwitchesDoNotEnableIndexedQubits) {
  const auto target = valid(Target::create(2, Connectivity::allToAll(),
                                           NativeOperations::unrestricted()));
  using Capability = mlir::ProgramCapability;
  for (const auto& capability : std::vector<Capability>{
           {.id = "forward-branching", .constraints = {}},
           {.id = "multiway-branching", .value = 1, .constraints = {}},
           {
               .id = "multiway-branching",
               .constraints =
                   {
                       {.id = "max-case-count", .value = 2},
                   },
           },
           {
               .id = "multiway-branching",
               .constraints =
                   {
                       {.id = "max-control-flow-nesting-depth", .value = 2},
                   },
           },
       }) {
    const auto payload = valid(mlir::PayloadSpecification::create(
        {.id = "openqasm", .version = "3.1.0", .profile = {}}, {capability}));
    EXPECT_FALSE(payload.supportsUnrestrictedMultiwayBranching());
    EXPECT_FALSE(
        mlir::TargetEnvironment(target, payload).supportsIndexedQubits());
  }
  const auto payload = valid(mlir::PayloadSpecification::create(
      {.id = "openqasm", .version = "3.1.0", .profile = {}},
      {{.id = "multiway-branching", .constraints = {}}}));
  EXPECT_TRUE(payload.supportsUnrestrictedMultiwayBranching());
  EXPECT_FALSE(
      mlir::TargetEnvironment(target, payload).supportsIndexedQubits());
}

TEST(TargetEnvironmentTest, IndexedSynthesisRequiresAUniformBasis) {
  const auto u = valid(OperationCapability::create("u", 1, 3));
  const auto cz = valid(OperationCapability::create("cz", 2, 0));
  const auto measure = valid(OperationCapability::create("measure", 1, 0));
  const auto localMeasure = valid(OperationCapability::create(
      "measure", 1, 0, {valid(SiteTuple::create({0}))}));
  const auto localCZ =
      valid(OperationCapability::create("cz", 2, 0,
                                        {
                                            valid(SiteTuple::create({0, 1})),
                                            valid(SiteTuple::create({0, 2})),
                                            valid(SiteTuple::create({1, 2})),
                                        }));
  const auto environmentWith =
      [&](std::vector<OperationCapability> operations) {
        operations.push_back(valid(OperationCapability::create(
            "rccx", 3, 0, {valid(SiteTuple::create({0, 1, 2}))})));
        return mlir::TargetEnvironment(
            valid(Target::create(3, Connectivity::allToAll(),
                                 NativeOperations::fromOperations(operations))),
            valid(mlir::PayloadSpecification::forProgramFormat(
                mlir::ProgramFormat::QIRAdaptive)));
      };
  EXPECT_FALSE(environmentWith({u, localCZ, measure}).supportsIndexedQubits());
  EXPECT_FALSE(environmentWith({u, cz, localMeasure}).supportsIndexedQubits());
  const auto localReset = valid(OperationCapability::create(
      "reset", 1, 0, {valid(SiteTuple::create({0}))}));
  EXPECT_FALSE(environmentWith({u, cz, localReset}).supportsIndexedQubits());
  EXPECT_TRUE(
      environmentWith({u, cz, localMeasure, measure}).supportsIndexedQubits());
  EXPECT_FALSE(environmentWith({u}).supportsIndexedQubits());

  const auto rz = valid(OperationCapability::create("rz", 1, 1));
  const auto quarter = valid(OperationCapability::create(
      "rx", 1, 1, {}, std::nullopt, std::nullopt, {std::numbers::pi / 2.}));
  EXPECT_TRUE(environmentWith({rz, quarter, cz}).supportsIndexedQubits());
}

TEST(TargetEnvironmentTest, IndexedNativeOnlyOperationsCoverAllSites) {
  const auto first = valid(
      OperationCapability::create("x", 1, 0, {valid(SiteTuple::create({0}))}));
  const auto second = valid(
      OperationCapability::create("x", 1, 0, {valid(SiteTuple::create({1}))}));
  const auto payload = valid(mlir::PayloadSpecification::forProgramFormat(
      mlir::ProgramFormat::QIRAdaptive));
  const auto targetWith =
      [&](const std::vector<OperationCapability>& operations) {
        return valid(
            Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations(operations)));
      };
  const auto complete = targetWith({first, second});
  ASSERT_FALSE(complete.synthesisBasis());
  EXPECT_TRUE(
      mlir::TargetEnvironment(complete, payload).supportsIndexedQubits());
  const auto partial = targetWith({first});
  EXPECT_FALSE(
      mlir::TargetEnvironment(partial, payload).supportsIndexedQubits());
}

TEST(TargetEnvironmentTest, ReusesPreparedTargetStorage) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> moduleOp =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
  const auto target =
      valid(Target::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                           NativeOperations::unrestricted()));
  const mlir::TargetEnvironment environment(
      target, valid(mlir::PayloadSpecification::create(
                  {.id = "qir", .version = "2.1.0", .profile = "base"})));
  mlir::ModuleAnalysisManager moduleAnalysisManager(moduleOp.get(), nullptr);
  mlir::AnalysisManager analysisManager = moduleAnalysisManager;
  auto& analysis =
      analysisManager.getAnalysis<mlir::TargetEnvironmentAnalysis>();
  analysis.initialize(environment);
  ASSERT_TRUE(analysis);
  EXPECT_EQ(analysis.environment().target().sites().data(),
            target.sites().data());
  EXPECT_EQ(analysis.environment().target().couplings().data(),
            target.couplings().data());
  EXPECT_EQ((*moduleOp)->getAttr(mlir::mqt::TargetEnvAttr::name),
            environment.materialize(context));
  mlir::AnalysisManager::PreservedAnalyses preserved;
  analysisManager.invalidate(preserved);
  ASSERT_TRUE(
      analysisManager.getCachedAnalysis<mlir::TargetEnvironmentAnalysis>());
  EXPECT_EQ(analysisManager.getAnalysis<mlir::TargetEnvironmentAnalysis>()
                .environment()
                .target()
                .sites()
                .data(),
            target.sites().data());
}

TEST(TargetEnvironmentTest, InvalidatesCachedAnalysisAfterAttributeChange) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> moduleOp =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
  const auto payload = valid(mlir::PayloadSpecification::create(
      {.id = "qir", .version = "2.1.0", .profile = "base"}));
  mlir::attachTargetEnvironment(
      *moduleOp, mlir::TargetEnvironment(
                     valid(Target::create(1, Connectivity::allToAll(),
                                          NativeOperations::unrestricted())),
                     payload));
  mlir::ModuleAnalysisManager moduleAnalysisManager(moduleOp.get(), nullptr);
  mlir::AnalysisManager analysisManager = moduleAnalysisManager;

  const auto& initial =
      analysisManager.getAnalysis<mlir::TargetEnvironmentAnalysis>();
  ASSERT_TRUE(initial);
  EXPECT_EQ(initial.environment().target().numSites(), 1);

  mlir::attachTargetEnvironment(
      *moduleOp, mlir::TargetEnvironment(
                     valid(Target::create(2, Connectivity::allToAll(),
                                          NativeOperations::unrestricted())),
                     payload));
  mlir::AnalysisManager::PreservedAnalyses preserved;
  preserved.preserve<mlir::TargetEnvironmentAnalysis>();
  analysisManager.invalidate(preserved);
  EXPECT_FALSE(
      analysisManager.getCachedAnalysis<mlir::TargetEnvironmentAnalysis>());

  const auto& updated =
      analysisManager.getAnalysis<mlir::TargetEnvironmentAnalysis>();
  ASSERT_TRUE(updated);
  EXPECT_EQ(updated.environment().target().numSites(), 2);
}

TEST(CompilerTargetTest, ConstructsDenseUnnamedAllToAllTarget) {
  const auto target = valid(Target::create(3, Connectivity::allToAll(),
                                           NativeOperations::unrestricted()));
  const auto named =
      valid(Target::create("simulator", 2, Connectivity::allToAll(),
                           NativeOperations::unrestricted()));

  EXPECT_FALSE(target.name());
  ASSERT_TRUE(named.name());
  EXPECT_EQ(*named.name(), "simulator");
  EXPECT_EQ(named.siteIds(), (llvm::ArrayRef<SiteId>{0, 1}));
  EXPECT_FALSE(target.durationUnit());
  EXPECT_EQ(target.siteIds(), (llvm::ArrayRef<SiteId>{0, 1, 2}));
  EXPECT_EQ(target.vertexForSite(0), 0);
  EXPECT_EQ(target.vertexForSite(2), 2);
  EXPECT_FALSE(target.vertexForSite(3));
  EXPECT_EQ(target.siteForVertex(1), 1);
  EXPECT_EQ(target.connectivityKind(), Connectivity::Kind::AllToAll);
  EXPECT_TRUE(target.couplings().empty());
  EXPECT_TRUE(target.areAdjacent(0, 2));
  EXPECT_FALSE(target.areAdjacent(1, 1));
  EXPECT_EQ(target.distanceBetween(0, 2), 1);
  EXPECT_EQ(target.distanceBetween(2, 2), 0);
  EXPECT_TRUE(target.distanceMatrix().empty());
  EXPECT_EQ(target.shortestPathBetween(0, 2),
            (llvm::SmallVector<size_t>{0, 2}));
  EXPECT_EQ(target.shortestPathBetween(2, 2), (llvm::SmallVector<size_t>{2}));
  EXPECT_EQ(target.maxDegree(), 2);

  std::vector<size_t> neighbours;
  target.forEachNeighbour(
      1, [&](const auto neighbour) { neighbours.emplace_back(neighbour); });
  EXPECT_EQ(neighbours, (std::vector<size_t>{0, 2}));
}

TEST(CompilerTargetTest, ModelsFixedAndVariadicOperationArities) {
  const auto zero = Arity::fixed(0);
  EXPECT_EQ(zero.kind(), Arity::Kind::Fixed);
  EXPECT_EQ(zero.value(), 0U);
  EXPECT_TRUE(zero.accepts(0));
  EXPECT_FALSE(zero.accepts(1));

  const auto fixed = Arity::fixed(2);
  EXPECT_FALSE(fixed.accepts(1));
  EXPECT_TRUE(fixed.accepts(2));
  EXPECT_FALSE(fixed.accepts(3));

  const auto variadic = Arity::variadic(2);
  EXPECT_EQ(variadic.kind(), Arity::Kind::Variadic);
  EXPECT_EQ(variadic.value(), 2U);
  EXPECT_FALSE(variadic.accepts(1));
  EXPECT_TRUE(variadic.accepts(2));
  EXPECT_TRUE(variadic.accepts(7));
}

TEST(CompilerTargetTest, PreservesFullNonnegativeSiteIdDomain) {
  constexpr auto maxSite = std::numeric_limits<SiteId>::max();
  constexpr auto nextSite = maxSite - 1;
  auto siteTuple = valid(SiteTuple::create({maxSite, nextSite}));
  std::vector sites{
      valid(Site::create(maxSite)),
      valid(Site::create(nextSite)),
  };
  const auto target = valid(Target::create(
      std::move(sites), Connectivity::fromCouplings({{maxSite, nextSite}}),
      NativeOperations::fromOperations({
          valid(
              OperationCapability::create("cx", 2, 0, {std::move(siteTuple)})),
      })));

  EXPECT_EQ(target.siteIds(), (llvm::ArrayRef<SiteId>{maxSite, nextSite}));
  EXPECT_EQ(target.vertexForSite(maxSite), 0);
  EXPECT_EQ(target.vertexForSite(nextSite), 1);
  EXPECT_EQ(target.couplings(),
            (llvm::ArrayRef<Coupling>{{nextSite, maxSite}}));
  EXPECT_EQ(target.operations().front().siteTuples().front().sites(),
            (llvm::ArrayRef<SiteId>{maxSite, nextSite}));
  EXPECT_TRUE(target.supportsOperation("cx", 2, 0, {maxSite, nextSite}));
  EXPECT_FALSE(target.supportsOperation("cx", 2, 0, {nextSite, maxSite}));
  EXPECT_TRUE(target.supports(GateKind::CX, {maxSite, nextSite}));

  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  const auto attribute = target.materialize(context);
  EXPECT_EQ(valid(Target::create(attribute)).materialize(context), attribute);
}

TEST(CompilerTargetTest, CanonicalizesConnectedTopologyAndCachesDistances) {
  std::vector sites{
      valid(Site::create(7)),
      valid(Site::create(2)),
      valid(Site::create(11)),
  };
  const auto target = valid(Target::create(
      std::move(sites),
      Connectivity::fromCouplings({{11, 2}, {2, 11}, {7, 2}, {2, 7}}),
      NativeOperations::unrestricted()));

  EXPECT_EQ(target.connectivityKind(), Connectivity::Kind::Explicit);
  EXPECT_EQ(target.couplings(), (llvm::ArrayRef<Coupling>{{2, 7}, {2, 11}}));
  EXPECT_FALSE(target.supports(GateKind::CZ, {11, 7}));
  EXPECT_TRUE(target.supports(GateKind::CZ, {11, 2}));
  EXPECT_EQ(target.vertexForSite(7), 0);
  EXPECT_EQ(target.vertexForSite(2), 1);
  EXPECT_EQ(target.vertexForSite(11), 2);
  EXPECT_TRUE(target.areAdjacent(0, 1));
  EXPECT_TRUE(target.areAdjacent(1, 2));
  EXPECT_FALSE(target.areAdjacent(0, 2));
  EXPECT_EQ(target.distanceBetween(0, 2), 2);
  EXPECT_EQ(target.distanceBetween(2, 0), 2);
  EXPECT_EQ(target.distanceMatrix(),
            (llvm::ArrayRef<size_t>{0, 1, 2, 1, 0, 1, 2, 1, 0}));
  // Exercise shared ownership through the copy constructor.
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
  const auto copy = target;
  EXPECT_EQ(copy.distanceMatrix().data(), target.distanceMatrix().data());
  EXPECT_EQ(target.shortestPathBetween(0, 2),
            (llvm::SmallVector<size_t>{0, 1, 2}));
  EXPECT_EQ(target.shortestPathBetween(2, 0),
            (llvm::SmallVector<size_t>{2, 1, 0}));
  EXPECT_EQ(target.maxDegree(), 2);

  std::vector<size_t> neighbours;
  target.forEachNeighbour(
      1, [&](const auto neighbour) { neighbours.emplace_back(neighbour); });
  EXPECT_EQ(neighbours, (std::vector<size_t>{0, 2}));
}

TEST(CompilerTargetTest, TopologyPatternsShareCacheAndAllowChords) {
  const auto target = valid(Target::create(
      std::vector{
          valid(Site::create(7)),
          valid(Site::create(2)),
          valid(Site::create(11)),
          valid(Site::create(4)),
      },
      Connectivity::fromCouplings(
          {{7, 2}, {2, 11}, {11, 4}, {4, 7}, {7, 11}, {2, 7}}),
      NativeOperations::unrestricted()));
  auto first = std::async(std::launch::async,
                          [target] { return target.topologyPatterns(); });
  auto second = std::async(std::launch::async,
                           [target] { return target.topologyPatterns(); });
  auto topologyPatterns = first.get();
  ASSERT_TRUE(topologyPatterns.has_value());
  ASSERT_EQ(topologyPatterns->size(), 3);
  const auto& cycles = topologyPatterns->front();
  using Edge = Target::TopologyPatterns::Group::Edge;
  EXPECT_EQ(cycles.type(), Target::TopologyPatterns::Type::FourCycle);
  EXPECT_EQ(cycles.arity(), 4);
  EXPECT_EQ(cycles.edges(),
            (llvm::ArrayRef<Edge>{{0, 1}, {1, 2}, {2, 3}, {3, 0}}));
  ASSERT_EQ(cycles.size(), 1);
  EXPECT_EQ(cycles[0], (llvm::ArrayRef<size_t>{0, 1, 2, 3}));
  const auto& pairs = (*topologyPatterns)[1];
  EXPECT_EQ(pairs.type(), Target::TopologyPatterns::Type::QubitPair);
  EXPECT_EQ(pairs.arity(), 2);
  EXPECT_EQ(pairs.edges(), (llvm::ArrayRef<Edge>{{0, 1}}));
  const std::array<std::array<size_t, 2>, 5> expectedPairs{
      {
          {0, 1},
          {0, 2},
          {0, 3},
          {1, 2},
          {2, 3},
      },
  };
  ASSERT_EQ(pairs.size(), expectedPairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    EXPECT_EQ(pairs[i], llvm::ArrayRef<size_t>(expectedPairs[i]));
  }
  const auto& stars = (*topologyPatterns)[2];
  EXPECT_EQ(stars.type(), Target::TopologyPatterns::Type::Star);
  EXPECT_EQ(stars.arity(), 4);
  EXPECT_EQ(stars.edges(), (llvm::ArrayRef<Edge>{{0, 1}, {0, 2}, {0, 3}}));
  ASSERT_EQ(stars.size(), 2);
  EXPECT_EQ(stars[0], (llvm::ArrayRef<size_t>{0, 1, 2, 3}));
  EXPECT_EQ(stars[1], (llvm::ArrayRef<size_t>{2, 0, 1, 3}));
  for (const auto& group : *topologyPatterns) {
    for (size_t vertex = 0; vertex < group.arity(); ++vertex) {
      llvm::SmallVector<size_t, 3> expected;
      for (const auto& [a, b] : group.edges()) {
        if (a == vertex) {
          expected.push_back(b);
        } else if (b == vertex) {
          expected.push_back(a);
        }
      }
      EXPECT_EQ(group.neighbours(vertex), llvm::ArrayRef<size_t>(expected));
    }
  }
  auto shared = second.get();
  ASSERT_TRUE(shared.has_value());
  EXPECT_EQ(topologyPatterns->data(), shared->data());
  EXPECT_EQ(topologyPatterns->data(), target.topologyPatterns()->data());
  const auto complete = valid(Target::create(1000, Connectivity::allToAll(),
                                             NativeOperations::unrestricted()));
  EXPECT_FALSE(complete.topologyPatterns().has_value());
  const auto single = valid(Target::create(1, Connectivity::fromCouplings({}),
                                           NativeOperations::unrestricted()));
  auto empty = single.topologyPatterns();
  ASSERT_TRUE(empty.has_value());
  ASSERT_EQ(empty->size(), 3);
  EXPECT_EQ(empty->front().size(), 0);
  EXPECT_EQ((*empty)[1].size(), 0);
  EXPECT_EQ((*empty)[2].size(), 0);
}

TEST(CompilerTargetTest, TopologyPatternsMatchExhaustiveFiveVertexOracle) {
  constexpr size_t n = 5;
  size_t connected = 0;
  for (unsigned mask = 0; mask < (1U << 10U); ++mask) {
    std::vector<Coupling> edges;
    unsigned bit = 0;
    for (size_t a = 0; a < n; ++a) {
      for (size_t b = a + 1; b < n; ++b, ++bit) {
        if ((mask & (1U << bit)) != 0) {
          edges.emplace_back(a, b);
        }
      }
    }
    auto target = Target::create(n, Connectivity::fromCouplings(edges),
                                 NativeOperations::unrestricted());
    if (!target) {
      // Compiler targets require connected topologies.
      llvm::consumeError(target.takeError());
      continue;
    }
    ++connected;
    std::vector<std::array<size_t, 4>> expected;
    for (size_t a = 0; a < n; ++a) {
      for (size_t b = a + 1; b < n; ++b) {
        for (size_t c = a + 1; c < n; ++c) {
          for (size_t d = b + 1; d < n; ++d) {
            if (b != c && c != d && target->areAdjacent(a, b) &&
                target->areAdjacent(b, c) && target->areAdjacent(c, d) &&
                target->areAdjacent(d, a)) {
              expected.push_back({a, b, c, d});
            }
          }
        }
      }
    }
    auto topologyPatterns = target->topologyPatterns();
    ASSERT_TRUE(topologyPatterns.has_value());
    ASSERT_EQ(topologyPatterns->size(), 3);
    const auto& pairs = (*topologyPatterns)[1];
    ASSERT_EQ(pairs.size(), edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
      EXPECT_EQ(pairs[i],
                (llvm::ArrayRef<size_t>{static_cast<size_t>(edges[i].first),
                                        static_cast<size_t>(edges[i].second)}));
    }
    const auto& cycles = topologyPatterns->front();
    std::vector<std::array<size_t, 4>> actual;
    for (size_t i = 0; i < cycles.size(); ++i) {
      auto row = cycles[i];
      actual.push_back({row[0], row[1], row[2], row[3]});
    }
    llvm::sort(actual);
    EXPECT_EQ(actual, expected) << "graph mask: " << mask;
    std::vector<std::array<size_t, 4>> expectedStars;
    for (size_t center = 0; center < 5; ++center) {
      for (size_t b = 0; b < 5; ++b) {
        for (size_t c = b + 1; c < 5; ++c) {
          for (size_t d = c + 1; d < 5; ++d) {
            if (center != b && center != c && center != d &&
                target->areAdjacent(center, b) &&
                target->areAdjacent(center, c) &&
                target->areAdjacent(center, d)) {
              expectedStars.push_back({center, b, c, d});
            }
          }
        }
      }
    }
    const auto& stars = (*topologyPatterns)[2];
    ASSERT_EQ(stars.size(), expectedStars.size()) << "graph mask: " << mask;
    for (size_t i = 0; i < stars.size(); ++i) {
      EXPECT_EQ(stars[i], llvm::ArrayRef<size_t>(expectedStars[i]))
          << "graph mask: " << mask;
    }
  }
  EXPECT_EQ(connected, 728);
}

TEST(CompilerTargetTest,
     ExtendedTopologyPatternsShareCacheAndCoverLargerGrids) {
  using Type = Target::TopologyPatterns::Type;
  const auto target = valid(Target::create(8,
                                           Connectivity::fromCouplings({
                                               {0, 1},
                                               {1, 2},
                                               {2, 3},
                                               {4, 5},
                                               {5, 6},
                                               {6, 7},
                                               {0, 4},
                                               {1, 5},
                                               {2, 6},
                                               {3, 7},
                                           }),
                                           NativeOperations::unrestricted()));
  auto first = std::async(std::launch::async, [target] {
    return target.topologyPattern(Type::Grid2x4);
  });
  auto second = std::async(std::launch::async, [target] {
    return target.topologyPattern(Type::Grid2x4);
  });
  const auto* grid = first.get();
  ASSERT_NE(grid, nullptr);
  EXPECT_EQ(grid, second.get());
  ASSERT_EQ(grid->size(), 1);
  EXPECT_EQ((*grid)[0], (llvm::ArrayRef<size_t>{0, 1, 2, 3, 4, 5, 6, 7}));
  for (const auto [type, expected] : {
           std::pair{Type::Grid2x3, 2U},
           std::pair{Type::SixCycle, 2U},
           std::pair{Type::EightCycle, 1U},
       }) {
    const auto* group = target.topologyPattern(type);
    ASSERT_NE(group, nullptr);
    EXPECT_EQ(group->size(), expected);
    for (size_t row = 0; row < group->size(); ++row) {
      for (const auto& [a, b] : group->edges()) {
        EXPECT_TRUE(target.areAdjacent((*group)[row][a], (*group)[row][b]));
      }
    }
  }
  auto defaults = target.topologyPatterns();
  ASSERT_TRUE(defaults.has_value());
  ASSERT_EQ(defaults->size(), 3);
  EXPECT_EQ(target.topologyPattern(Type::FourCycle), &defaults->front());
  EXPECT_EQ(target.topologyPattern(Type::QubitPair), &(*defaults)[1]);
  EXPECT_EQ(target.topologyPattern(Type::Star), &(*defaults)[2]);

  const auto chain = valid(Target::create(
      6, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
      NativeOperations::unrestricted()));
  const auto* shortChains = chain.topologyPattern(Type::Chain4);
  ASSERT_NE(shortChains, nullptr);
  ASSERT_EQ(shortChains->size(), 3);
  for (size_t row = 0; row < shortChains->size(); ++row) {
    EXPECT_EQ((*shortChains)[row],
              (llvm::ArrayRef<size_t>{row, row + 1, row + 2, row + 3}));
  }
  const auto* longChains = chain.topologyPattern(Type::Chain6);
  ASSERT_NE(longChains, nullptr);
  EXPECT_EQ(longChains->size(), 1);
  const auto* absent = chain.topologyPattern(Type::SixCycle);
  ASSERT_NE(absent, nullptr);
  EXPECT_EQ(absent->size(), 0);
}

TEST(CompilerTargetTest, ExtendedTopologyPatternsAllowChordsAndDeduplicate) {
  using Type = Target::TopologyPatterns::Type;
  std::vector<Coupling> edges;
  for (size_t a = 0; a < 6; ++a) {
    for (size_t b = a + 1; b < 6; ++b) {
      edges.emplace_back(a, b);
    }
  }
  const auto target = valid(Target::create(
      6, Connectivity::fromCouplings(edges), NativeOperations::unrestricted()));
  // Every injective tuple is an embedding in K6. Divide by 2 path reversals,
  // 12 cycle rotations/reflections, or 4 grid reflections.
  for (const auto [type, expected] : {
           std::pair{Type::Chain4, 180U},
           std::pair{Type::Chain6, 360U},
           std::pair{Type::SixCycle, 60U},
           std::pair{Type::Grid2x3, 180U},
       }) {
    const auto* group = target.topologyPattern(type);
    ASSERT_NE(group, nullptr);
    EXPECT_EQ(group->size(), expected);
    std::vector<std::vector<size_t>> rows;
    rows.reserve(group->size());
    for (size_t row = 0; row < group->size(); ++row) {
      rows.emplace_back((*group)[row].begin(), (*group)[row].end());
    }
    llvm::sort(rows);
    EXPECT_EQ(std::ranges::unique(rows).begin(), rows.end());
  }
  const auto* tooLarge = target.topologyPattern(Type::EightCycle);
  ASSERT_NE(tooLarge, nullptr);
  EXPECT_EQ(tooLarge->size(), 0);
}

TEST(CompilerTargetTest, OrientedIndexesInitializeOnceAcrossTargetCopies) {
  using Type = Target::TopologyPatterns::Type;
  std::vector<Coupling> couplings;
  couplings.reserve(13);
  for (size_t vertex = 0; vertex < 12; ++vertex) {
    couplings.emplace_back(vertex, (vertex + 1) % 12);
  }
  // Extra edges are allowed by non-induced matching.
  couplings.emplace_back(0, 6);
  const auto target =
      valid(Target::create(12, Connectivity::fromCouplings(couplings),
                           NativeOperations::unrestricted()));
  std::barrier start(4);
  const auto initialize = [target, &start] {
    start.arrive_and_wait();
    const auto* cycle = target.topologyPatternIndex(Type::TwelveCycle);
    const auto* pair = target.topologyPatternIndex(Type::QubitPair);
    return std::pair{cycle, pair};
  };
  std::array futures{
      std::async(std::launch::async, initialize),
      std::async(std::launch::async, initialize),
      std::async(std::launch::async, initialize),
      std::async(std::launch::async, initialize),
  };
  const auto expected = futures[0].get();
  ASSERT_NE(expected.first, nullptr);
  ASSERT_NE(expected.second, nullptr);
  EXPECT_EQ(expected.first->size(), 24);
  for (size_t worker = 1; worker < futures.size(); ++worker) {
    EXPECT_EQ(futures[worker].get(), expected);
  }
  for (const auto* index : {expected.first, expected.second}) {
    const auto* group = target.topologyPattern(
        index == expected.first ? Type::TwelveCycle : Type::QubitPair);
    ASSERT_NE(group, nullptr);
    ASSERT_EQ(index->size(),
              group->size() * (index == expected.first ? 24U : 2U));
    for (size_t row = 0; row < index->size(); ++row) {
      for (const auto& [a, b] : group->edges()) {
        EXPECT_TRUE(target.areAdjacent((*index)[row][a], (*index)[row][b]));
      }
      for (size_t column = 0; column < index->arity(); ++column) {
        EXPECT_TRUE(llvm::is_contained(
            index->candidates(column, (*index)[row][column]), row));
      }
    }
  }
}

TEST(CompilerTargetTest, CappedTopologyPatternsKeepCompleteFallbacks) {
  using Type = Target::TopologyPatterns::Type;
  std::vector<Coupling> edges;
  for (size_t a = 0; a < 20; ++a) {
    for (size_t b = a + 1; b < 20; ++b) {
      edges.emplace_back(a, b);
    }
  }
  const auto target =
      valid(Target::create(20, Connectivity::fromCouplings(edges),
                           NativeOperations::unrestricted()));
  EXPECT_EQ(target.topologyPattern(Type::Chain6), nullptr);
  EXPECT_EQ(target.topologyPattern(Type::Chain6), nullptr);
  const auto* shortChains = target.topologyPattern(Type::Chain4);
  ASSERT_NE(shortChains, nullptr);
  EXPECT_EQ(shortChains->size(), 20U * 19U * 18U * 17U / 2U);
  const auto* pairs = target.topologyPattern(Type::QubitPair);
  ASSERT_NE(pairs, nullptr);
  EXPECT_EQ(pairs->size(), edges.size());
  const auto complete = valid(Target::create(20, Connectivity::allToAll(),
                                             NativeOperations::unrestricted()));
  EXPECT_EQ(complete.topologyPattern(Type::Chain6), nullptr);
}

TEST(CompilerTargetTest, ShortestPathsUseDeterministicMinimumHopRoutes) {
  const auto target = valid(Target::create(
      6,
      Connectivity::fromCouplings(
          {{5, 4}, {2, 0}, {3, 2}, {1, 3}, {4, 2}, {0, 1}, {5, 3}}),
      NativeOperations::unrestricted()));
  const std::array<std::array<size_t, 6>, 6> distances{
      {
          {0, 1, 1, 2, 2, 3},
          {1, 0, 2, 1, 3, 2},
          {1, 2, 0, 1, 1, 2},
          {2, 1, 1, 0, 2, 1},
          {2, 3, 1, 2, 0, 1},
          {3, 2, 2, 1, 1, 0},
      },
  };
  EXPECT_EQ(target.shortestPathBetween(0, 5),
            (llvm::SmallVector<size_t>{0, 1, 3, 5}));
  for (size_t source = 0; source < target.numSites(); ++source) {
    for (size_t destination = 0; destination < target.numSites();
         ++destination) {
      const auto path = target.shortestPathBetween(source, destination);
      ASSERT_EQ(path.size(), distances[source][destination] + 1);
      EXPECT_EQ(path.front(), source);
      EXPECT_EQ(path.back(), destination);
      EXPECT_EQ(target.distanceBetween(source, destination),
                distances[source][destination]);
      for (size_t step = 1; step < path.size(); ++step) {
        EXPECT_TRUE(target.areAdjacent(path[step - 1], path[step]));
      }
    }
  }
}

TEST(CompilerTargetTest, ShortestPathsOnSingleSiteTargets) {
  for (const auto& connectivity :
       {Connectivity::allToAll(), Connectivity::fromCouplings({})}) {
    const auto target = valid(
        Target::create(1, connectivity, NativeOperations::unrestricted()));
    EXPECT_EQ(target.shortestPathBetween(0, 0), (llvm::SmallVector<size_t>{0}));
    EXPECT_EQ(target.distanceBetween(0, 0), 0);
  }
}

TEST(CompilerTargetTest, RejectsInvalidMetadata) {
  expectInvalid(Target::create(0, Connectivity::allToAll(),
                               NativeOperations::unrestricted()),
                "Compiler target must contain at least one site");
  if constexpr (sizeof(size_t) >= sizeof(uint64_t)) {
    expectInvalid(
        Target::create(std::numeric_limits<size_t>::max(),
                       Connectivity::allToAll(),
                       NativeOperations::unrestricted()),
        "Compiler target site count exceeds the nonnegative i64 site domain");
  }
  expectInvalid(Site::create(-1),
                "Compiler target site ID must be nonnegative");
  expectInvalid(Site::create(0, ""),
                "Compiler target site name must not be empty when present");
  expectInvalid(Site::create(0, std::nullopt, 0),
                "Compiler target site T1 must be positive");
  expectInvalid(Site::create(0, std::nullopt, std::nullopt, 0),
                "Compiler target site T2 must be positive");
  expectInvalid(DurationUnit::create("", 1.),
                "Compiler target duration unit must not be empty");
  expectInvalid(
      DurationUnit::create("ns", 0.),
      "Compiler target duration scale factor must be positive and finite");
  expectInvalid(
      DurationUnit::create("ns", std::numeric_limits<double>::infinity()),
      "Compiler target duration scale factor must be positive and finite");
  expectInvalid(SiteTuple::create({0, 0}),
                "Compiler target site tuple contains a duplicate site");
  expectInvalid(SiteTuple::create({-1}),
                "Compiler target site tuple contains a negative site ID");
  expectInvalid(
      SiteTuple::create({0}, std::nullopt, -0.1),
      "Compiler target site-tuple fidelity must be finite and in [0, 1]");
  expectInvalid(OperationCapability::create("", 1, 0),
                "Compiler target operation name must not be empty");
  expectInvalid(OperationCapability::create("x", Arity::variadic(0), 0),
                "Compiler target operation variadic minimum must be positive");
  expectInvalid(
      OperationCapability::create(
          "gphase", Arity::fixed(0), 1,
          std::vector{valid(SiteTuple::create(std::vector<SiteId>{}))}),
      "Compiler target zero-arity operation cannot contain site tuples");
  expectInvalid(
      OperationCapability::create(
          "h", Arity::variadic(1), 0,
          std::vector{valid(SiteTuple::create(std::vector<SiteId>{0}))}),
      "Compiler target variadic operation cannot contain site tuples");
  expectInvalid(
      OperationCapability::create(
          "x", 1, 0, std::vector{valid(SiteTuple::create({0, 1}))}),
      "Compiler target operation site tuple does not match its arity");
  expectInvalid(OperationCapability::create("x", 1, 0,
                                            std::vector{
                                                valid(SiteTuple::create({0})),
                                                valid(SiteTuple::create({0})),
                                            }),
                "Compiler target operation contains a duplicate site tuple");
  expectInvalid(
      OperationCapability::create("x", 1, 0, {}, std::nullopt,
                                  std::numeric_limits<double>::quiet_NaN()),
      "Compiler target operation fidelity must be finite and in [0, 1]");

  expectInvalid(Target::create(std::vector<Site>{}, Connectivity::allToAll(),
                               NativeOperations::unrestricted()),
                "Compiler target must contain at least one site");
  expectInvalid(Target::create("", 1, Connectivity::allToAll(),
                               NativeOperations::unrestricted()),
                "Compiler target name must not be empty when present");
  expectInvalid(Target::create("invalid", 0, Connectivity::allToAll(),
                               NativeOperations::unrestricted()),
                "Compiler target must contain at least one site");
  expectInvalid(Target::create(
                    std::vector{valid(Site::create(1)), valid(Site::create(1))},
                    Connectivity::allToAll(), NativeOperations::unrestricted()),
                "Compiler target contains duplicate site IDs");
  expectInvalid(Target::create(
                    std::vector{valid(Site::create(0, std::nullopt, 1))},
                    Connectivity::allToAll(), NativeOperations::unrestricted()),
                "Compiler target timing metadata requires a duration unit");
  expectInvalid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("x", 1, 0, {}, 1)),
                     })),
      "Compiler target timing metadata requires a duration unit");
  expectInvalid(
      Target::create(
          1, Connectivity::allToAll(),
          NativeOperations::fromOperations({
              valid(OperationCapability::create(
                  "x", 1, 0, std::vector{valid(SiteTuple::create({0}, 1))})),
          })),
      "Compiler target timing metadata requires a duration unit");
  expectInvalid(Target::create(2, Connectivity::fromCouplings({{0, 0}}),
                               NativeOperations::unrestricted()),
                "Compiler target topology contains a self-coupling");
  expectInvalid(Target::create(2, Connectivity::fromCouplings({{0, 2}}),
                               NativeOperations::unrestricted()),
                "Compiler target topology references an unknown site");
  const auto cz = valid(OperationCapability::create(
      "cz", 2, 0, {valid(SiteTuple::create({2, 0}))}));
  expectInvalid(Target::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                               NativeOperations::fromOperations({cz})),
                "native operation 'cz' on sites 2, 0 requires a coupling");
  expectInvalid(Target::create(3, Connectivity::fromCouplings({{0, 1}}),
                               NativeOperations::unrestricted()),
                "Compiler target topology must be connected");
  expectInvalid(
      Target::create(
          2, Connectivity::allToAll(),
          NativeOperations::fromOperations({
              valid(OperationCapability::create(
                  "x", 1, 0, std::vector{valid(SiteTuple::create({2}))})),
          })),
      "Compiler target operation site tuple references an unknown site");
  expectInvalid(
      Target::create(1, Connectivity::allToAll(),
                     NativeOperations::fromOperations({
                         valid(OperationCapability::create("cx", 2, 0)),
                     })),
      "Compiler target operation arity exceeds its site count");
  expectInvalid(
      Target::create(
          2, Connectivity::allToAll(),
          NativeOperations::fromOperations({
              valid(OperationCapability::create("h", Arity::variadic(3), 0)),
          })),
      "Compiler target operation variadic minimum exceeds its site count");
}

TEST(CompilerTargetTest, DistinguishesOperationSupport) {
  const auto unrestricted = valid(Target::create(
      2, Connectivity::allToAll(), NativeOperations::unrestricted()));
  const auto closed = valid(Target::create(
      2, Connectivity::allToAll(), NativeOperations::fromOperations({})));
  const auto variadic = valid(Target::create(
      4, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create("gphase", Arity::fixed(0), 1)),
          valid(OperationCapability::create("h", Arity::variadic(1), 0)),
          valid(OperationCapability::create("rxx", Arity::variadic(2), 1)),
          valid(OperationCapability::create("I", Arity::fixed(1), 0)),
      })));

  EXPECT_EQ(unrestricted.nativeOperationsKind(),
            NativeOperations::Kind::Unrestricted);
  EXPECT_EQ(unrestricted.supportsOperation("device.operation", 1), true);
  EXPECT_EQ(unrestricted.supports(GateKind::CX), true);
  EXPECT_EQ(unrestricted.supportsOperation("", 1), false);
  EXPECT_EQ(unrestricted.supportsOperation("   ", 1), false);
  EXPECT_EQ(unrestricted.supportsOperation("gphase", 0), true);
  EXPECT_EQ(unrestricted.supportsOperation("x", 3), false);

  EXPECT_EQ(closed.nativeOperationsKind(), NativeOperations::Kind::Explicit);
  EXPECT_TRUE(closed.operations().empty());
  EXPECT_EQ(closed.supportsOperation("x", 1), false);
  EXPECT_EQ(closed.supports(GateKind::CX), false);
  EXPECT_TRUE(closed.supportedGates().empty());
  EXPECT_FALSE(closed.synthesisBasis());
  EXPECT_TRUE(closed.synthesisEntanglers().empty());

  EXPECT_TRUE(variadic.supportsOperation("gphase", 0, 1));
  EXPECT_FALSE(variadic.supportsOperation("gphase", 1, 1));
  EXPECT_FALSE(variadic.supportsOperation("h", 0, 0));
  EXPECT_TRUE(variadic.supportsOperation("h", 1, 0));
  EXPECT_TRUE(variadic.supportsOperation("h", 4, 0));
  EXPECT_FALSE(variadic.supportsOperation("h", 5, 0));
  EXPECT_FALSE(variadic.supportsOperation("rxx", 1, 1));
  EXPECT_TRUE(variadic.supportsOperation("rxx", 2, 1));
  EXPECT_TRUE(variadic.supportsOperation("rxx", 4, 1));
  EXPECT_FALSE(variadic.supportsOperation("rxx", 4, 0));
  EXPECT_TRUE(variadic.supportsOperation("id", 1, 0));
  EXPECT_TRUE(variadic.supportsOperation("i", 1, 0));
}

TEST(CompilerTargetTest, ResolvesSpellingWithCoverageOnEveryCoupling) {
  const auto cx =
      valid(OperationCapability::create("cx", 2, 0,
                                        {
                                            valid(SiteTuple::create({0, 1})),
                                            valid(SiteTuple::create({1, 0})),
                                            valid(SiteTuple::create({1, 2})),
                                            valid(SiteTuple::create({2, 1})),
                                        }));
  const auto target =
      valid(Target::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                           NativeOperations::fromOperations({cx})));
  EXPECT_TRUE(target.findOperation("x", 2, {}, std::nullopt, 1).capability);
}

TEST(CompilerTargetTest, PreservesCalibrationAndResolvesHomogeneousBasis) {
  const std::vector<Coupling> chain{{0, 1}, {1, 2}};
  const auto globalU = valid(OperationCapability::create("U3", 1, 3));
  const auto cz = valid(
      OperationCapability::create("cz", 2, 0,
                                  std::vector{
                                      valid(SiteTuple::create({1, 0}, 5, 0.99)),
                                      valid(SiteTuple::create({1, 2})),
                                  },
                                  7, 0.98));
  const auto target =
      valid(Target::create(3, Connectivity::fromCouplings(chain),
                           NativeOperations::fromOperations({globalU, cz}),
                           valid(DurationUnit::create("ns", 1.))));

  EXPECT_EQ(target.supportsOperation("u", 1, 3), true);
  EXPECT_EQ(target.supportsOperation(" U3 ", 1, 3), true);
  EXPECT_EQ(target.supports(GateKind::CZ), true);
  EXPECT_TRUE(llvm::is_contained(target.supportedGates(), GateKind::CZ));
  ASSERT_EQ(target.operations().size(), 2U);
  ASSERT_EQ(target.operations()[1].siteTuples().size(), 2U);
  EXPECT_EQ(target.operations()[1].siteTuples()[0].sites(),
            (llvm::ArrayRef<SiteId>{1, 0}));
  EXPECT_EQ(target.operations()[1].siteTuples()[0].duration(), 5);
  EXPECT_EQ(target.operations()[1].siteTuples()[0].fidelity(), 0.99);
  EXPECT_FALSE(target.operations()[1].siteTuples()[1].duration());
  EXPECT_FALSE(target.operations()[1].siteTuples()[1].fidelity());
  EXPECT_EQ(target.operations()[1].duration(), 7);
  EXPECT_EQ(target.operations()[1].fidelity(), 0.98);
  EXPECT_TRUE(target.supports(GateKind::CZ, {1, 2}));
  EXPECT_FALSE(target.supports(GateKind::CZ, {2, 1}));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->singleQubit, Target::SingleQubitBasis::U);
  EXPECT_EQ(target.synthesisBasis()->entangler->gate, GateKind::CZ);
}

TEST(CompilerTargetTest, RoundTripsTypedCompilationTargetAttribute) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();

  std::vector sites{
      valid(Site::create(7, "left", 100, 80)),
      valid(Site::create(2, std::nullopt, 120, std::nullopt)),
      valid(Site::create(11, "right")),
  };
  std::vector operations{
      valid(OperationCapability::create(
          " PRX ", 1, 2,
          std::vector{
              valid(SiteTuple::create({7}, 0, 0.99)),
              valid(SiteTuple::create({2}, 5, 0.98)),
          },
          0, 0.97)),
      valid(OperationCapability::create("gphase", Arity::fixed(0), 1)),
      valid(OperationCapability::create("h", Arity::variadic(1), 0)),
      valid(OperationCapability::create("u1", 1, 1)),
  };
  const auto target =
      valid(Target::create("device", std::move(sites),
                           Connectivity::fromCouplings({{7, 2}, {2, 11}}),
                           NativeOperations::fromOperations(operations),
                           valid(DurationUnit::create("ns", 0.5))));

  const auto attribute = target.materialize(context);
  auto reconstructed = valid(Target::create(attribute));

  EXPECT_EQ(reconstructed.materialize(context), attribute);
  EXPECT_EQ(reconstructed.couplings(), target.couplings());
  EXPECT_EQ(reconstructed.operations().front().duration(), 0);
  EXPECT_EQ(reconstructed.operations().front().fidelity(), 0.97);
  EXPECT_EQ(reconstructed.operations().front().siteTuples().front().duration(),
            0);
  EXPECT_EQ(reconstructed.operations().front().siteTuples().front().fidelity(),
            0.99);
  EXPECT_EQ(reconstructed.supportsOperation("r", 1, 2), true);
  EXPECT_TRUE(reconstructed.supportsOperation("r", 1, 2, {7}));
  EXPECT_FALSE(reconstructed.supportsOperation("r", 1, 2, {11}));
  EXPECT_EQ(reconstructed.supportsOperation("gphase", 0, 1), true);
  EXPECT_EQ(reconstructed.supportsOperation("h", 3, 0), true);
  EXPECT_EQ(reconstructed.operations()[1].arity(), Arity::fixed(0));
  EXPECT_EQ(reconstructed.operations()[2].arity(), Arity::variadic(1));
  EXPECT_EQ(reconstructed.operations()[3].name(), "u1");
  EXPECT_EQ(reconstructed.operations()[3].canonicalName(), "p");
  EXPECT_TRUE(reconstructed.supportsOperation("p", 1, 1, {7}));
  EXPECT_EQ(reconstructed.synthesisBasis(), target.synthesisBasis());

  // The copy must outlive replacement of its source.
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
  const auto copy = reconstructed;
  reconstructed = valid(Target::create(1, Connectivity::allToAll(),
                                       NativeOperations::unrestricted()));
  EXPECT_TRUE(copy.supportsOperation("r", 1, 2, {7}));
  EXPECT_FALSE(copy.supportsOperation("r", 1, 2, {11}));
}

TEST(CompilerTargetTest, GateSetHasNoDeviceCapacity) {
  const auto target =
      valid(Target::forGateSet(NativeOperations::fromOperations({
          valid(OperationCapability::create("u", 1, 3)),
          valid(OperationCapability::create("cx", 2, 0)),
          valid(OperationCapability::create("ccx", 3, 0)),
      })));
  EXPECT_FALSE(target.hasDeviceConstraints());
  EXPECT_EQ(target.numSites(), 0);
  EXPECT_TRUE(target.sites().empty());
  EXPECT_EQ(target.maxDegree(), 0);
  EXPECT_TRUE(target.supportsOperation("ccx", 3, 0));
  EXPECT_TRUE(target.supportsOperation("cx", 2, 0, {4, 19}));
  EXPECT_FALSE(target.supportsOperation("cx", 2, 0, {4, 4}));
  EXPECT_FALSE(target.supportsOperation("cx", 2, 0, {-1, 4}));
  ASSERT_TRUE(target.synthesisBasis());
  ASSERT_TRUE(target.synthesisBasis()->entangler);
  EXPECT_EQ(target.synthesisBasis()->entangler->gate, GateKind::CX);
  EXPECT_EQ(target.synthesisEntanglers().size(), 1);

  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  const auto attribute = target.materialize(context);
  EXPECT_TRUE(attribute.getGateSet());
  const auto reconstructed = valid(Target::create(attribute));
  EXPECT_FALSE(reconstructed.hasDeviceConstraints());
  EXPECT_EQ(reconstructed.materialize(context), attribute);
  EXPECT_EQ(reconstructed.synthesisBasis(), target.synthesisBasis());

  const auto unary = valid(Target::forGateSet(NativeOperations::fromOperations({
      valid(OperationCapability::create("u", 1, 3)),
  })));
  EXPECT_TRUE(unary.synthesisEntanglers().empty());
  const auto unrestricted =
      valid(Target::forGateSet(NativeOperations::unrestricted()));
  EXPECT_TRUE(unrestricted.supportsOperation("x", 100, 0));
  const auto parsed =
      mlir::dyn_cast<mlir::mqt::CompilationTargetAttr>(mlir::parseAttribute(
          "#mqt.compilation_target<sites = [], connectivity = all_to_all, "
          "couplings = [], native_operations = unrestricted, operations = [], "
          "gate_set = unit>",
          &context));
  ASSERT_TRUE(parsed);
  EXPECT_EQ(parsed, unrestricted.materialize(context));
}

TEST(CompilerTargetTest, GateSetRejectsDeviceConstraints) {
  expectInvalid(Target::forGateSet(NativeOperations::fromOperations({
                    valid(OperationCapability::create(
                        "x", 1, 0, {valid(SiteTuple::create({0}))})),
                })),
                "Gate-set target cannot contain site-specific operations");
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  expectInvalidTarget(
      context,
      "#mqt.compilation_target<sites = [], connectivity = all_to_all, "
      "couplings = [], native_operations = unrestricted, operations = []>",
      "Compiler target must contain at least one site");
  for (const auto* source : {
           "#mqt.compilation_target<sites = [<id = 0>], connectivity = "
           "all_to_all, couplings = [], native_operations = unrestricted, "
           "operations = [], gate_set = unit>",
           "#mqt.compilation_target<sites = [], connectivity = explicit, "
           "couplings = [], native_operations = unrestricted, operations = [], "
           "gate_set = unit>",
       }) {
    expectInvalidTarget(context, source,
                        "Gate-set target cannot contain device constraints");
  }
}

TEST(CompilerTargetTest, RejectsInvalidTargetAttributes) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  const std::string sites = "sites = [<id = 0>, <id = 1>, <id = 2>], ";
  const std::string unrestricted =
      "native_operations = unrestricted, operations = []>";
  const std::string allToAll = "connectivity = all_to_all, couplings = [], ";
  const auto operation = [](const std::string& body) {
    return "native_operations = explicit, operations = [<" + body + ">]>";
  };
  const auto check = [&](const std::string& body,
                         const std::string_view message) {
    expectInvalidTarget(context, "#mqt.compilation_target<" + body, message);
  };
  check("name = \"\", " + sites + allToAll + unrestricted,
        "Compiler target name must not be empty when present");
  check("sites = [<id = 0>, <id = 0>], " + allToAll + unrestricted,
        "Compiler target contains duplicate site IDs");
  check(sites +
            "connectivity = all_to_all, couplings = [<source = 0, "
            "target = 1>], " +
            unrestricted,
        "Compiler target couplings require explicit connectivity");
  check(sites + allToAll +
            "native_operations = unrestricted, operations = [<name = \"x\", "
            "arity = #mqt.operation_arity<kind = fixed, value = 1>, "
            "num_parameters = 0, site_tuples = []>]>",
        "Compiler target operations require explicit native operations");
  check(sites +
            "connectivity = explicit, couplings = [<source = 0, "
            "target = 3>], " +
            unrestricted,
        "Compiler target topology references an unknown site");
  check("sites = [<id = 0, t1 = 100>], " + allToAll + unrestricted,
        "Compiler target timing metadata requires a duration unit");
  check(sites +
            "connectivity = explicit, couplings = [<source = 0, target = 1>, "
            "<source = 1, target = 2>], " +
            operation("name = \"cz\", arity = #mqt.operation_arity<kind = "
                      "fixed, value = 2>, num_parameters = 0, site_tuples = "
                      "[<[2, 0]>]"),
        "native operation 'cz' on sites 2, 0 requires a coupling");
  check(sites + allToAll +
            operation("name = \"rx\", arity = #mqt.operation_arity<kind = "
                      "fixed, value = 1>, num_parameters = 1, "
                      "site_tuples = [], fixed_parameters = [1 : i64]"),
        "Compiler target fixed parameters must be finite f64 values or unit");
  check(sites + allToAll +
            operation("name = \"rx\", arity = #mqt.operation_arity<kind = "
                      "fixed, value = 1>, num_parameters = 1, "
                      "site_tuples = [], fixed_parameters = [unit, unit]"),
        "Compiler target fixed parameters must match its parameter count");
}

TEST(CompilerTargetTest, RoundTripsSupportedTargetStates) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();

  const std::array targets{
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::unrestricted())),
      valid(Target::create(2, Connectivity::fromCouplings({{0, 1}}),
                           NativeOperations::fromOperations({}))),
  };

  for (const auto& target : targets) {
    const auto attribute = target.materialize(context);
    const auto reconstructed = valid(Target::create(attribute));
    EXPECT_EQ(reconstructed.materialize(context), attribute);
  }

  expectInvalid(Target::create(mlir::mqt::CompilationTargetAttr{}),
                "Compiler target attribute must not be null");

  const auto site =
      mlir::mqt::SiteAttr::get(&context, 0, {}, std::nullopt, std::nullopt);
  const auto secondSite =
      mlir::mqt::SiteAttr::get(&context, 1, {}, std::nullopt, std::nullopt);
  expectInvalid(Target::create(mlir::mqt::CompilationTargetAttr::get(
                    &context, {}, {site, secondSite}, {},
                    mlir::mqt::ConnectivityKind::Explicit, {},
                    mlir::mqt::NativeOperationsKind::Unrestricted, {}, {})),
                "Compiler target topology must be connected");
}

TEST(CompilerTargetTest, EnforcesExactOrderedOperationApplicability) {
  std::vector sites{
      valid(Site::create(10)),
      valid(Site::create(20)),
      valid(Site::create(30)),
  };
  const auto globalU = valid(OperationCapability::create("u", 1, 3));
  const auto restrictedX = valid(OperationCapability::create(
      "x", 1, 0, std::vector{valid(SiteTuple::create({10}))}));
  const auto directionalCX =
      valid(OperationCapability::create("cx", 2, 0,
                                        std::vector{
                                            valid(SiteTuple::create({10, 20})),
                                            valid(SiteTuple::create({20, 30})),
                                        }));
  const auto exactCZ = valid(OperationCapability::create(
      "cz", 2, 0, std::vector{valid(SiteTuple::create({10, 20}))}));
  const auto threeQubit = valid(OperationCapability::create(
      "device.operation", 3, 0,
      std::vector{valid(SiteTuple::create({10, 20, 30}))}));
  const auto target = valid(Target::create(
      std::move(sites), Connectivity::fromCouplings({{10, 20}, {20, 30}}),
      NativeOperations::fromOperations(
          {globalU, restrictedX, directionalCX, exactCZ, threeQubit})));

  EXPECT_TRUE(globalU.siteTuples().empty());
  EXPECT_FALSE(restrictedX.siteTuples().empty());
  EXPECT_FALSE(directionalCX.siteTuples().empty());

  EXPECT_TRUE(target.supports(GateKind::U, {30}));
  EXPECT_TRUE(target.supports(GateKind::X, {10}));
  EXPECT_FALSE(target.supports(GateKind::X, {20}));
  EXPECT_TRUE(target.supports(GateKind::CX, {10, 20}));
  EXPECT_FALSE(target.supports(GateKind::CX, {20, 10}));
  EXPECT_TRUE(target.supports(GateKind::CX, {20, 30}));
  EXPECT_FALSE(target.supports(GateKind::CX, {30, 20}));
  EXPECT_FALSE(target.supports(GateKind::CX, {10, 30}));
  EXPECT_TRUE(target.supports(GateKind::CZ, {10, 20}));
  EXPECT_FALSE(target.supports(GateKind::CZ, {20, 10}));
  EXPECT_FALSE(target.supports(GateKind::ECR));
  EXPECT_FALSE(target.supports(GateKind::ECR, {10, 20}));
  EXPECT_FALSE(target.supports(GateKind::CX, {10}));
  EXPECT_FALSE(target.supports(GateKind::CX, {10, 10}));
  EXPECT_FALSE(target.supports(GateKind::CX, {10, 40}));
  EXPECT_TRUE(target.supportsOperation("device.operation", 3, 0, {10, 20, 30}));
  EXPECT_FALSE(
      target.supportsOperation("device.operation", 3, 0, {30, 20, 10}));
}

TEST(CompilerTargetTest, MatchesFixedParametersAndPreservesPlacements) {
  const auto rotation = valid(OperationCapability::create(
      "prx_90", 1, 2, {valid(SiteTuple::create({0}))}, std::nullopt,
      std::nullopt, {std::numbers::pi / 2., std::nullopt}, "r"));
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations({rotation})));
  EXPECT_FALSE(target.supports(GateKind::R));
  EXPECT_FALSE(target.supportsOperation("r", 1, 2));
  EXPECT_FALSE(target.synthesisBasis());
  const std::array<SiteId, 1> site{0};
  EXPECT_TRUE(target.supportsOperation("r", 1, 2, site,
                                       {std::numbers::pi / 2., std::nullopt}));
  EXPECT_FALSE(target.supportsOperation("r", 1, 2, std::array<SiteId, 1>{1},
                                        {std::numbers::pi / 2., 0.}));
  EXPECT_FALSE(target.supportsOperation("r", 1, 2, site, {std::nullopt, 0.}));
  EXPECT_FALSE(target.supportsOperation(
      "r", 1, 2, site, {std::numbers::pi / 2. + 2. * std::numbers::pi, 0.}));
  EXPECT_FALSE(target.supportsOperation("r", 1, 1, site, {1., 0.}));
  EXPECT_TRUE(target.supportsOperation("r", 1, std::nullopt, site,
                                       {std::numbers::pi / 2., 0.}));

  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  const auto attribute = target.materialize(context);
  const auto restored = valid(Target::create(attribute));
  EXPECT_EQ(restored.materialize(context), attribute);
  EXPECT_EQ(restored.operations()[0].name(), "prx_90");
  EXPECT_EQ(restored.operations()[0].canonicalName(), "r");
  EXPECT_EQ(restored.operations()[0].fixedParameters(),
            rotation.fixedParameters());
  EXPECT_TRUE(
      restored.supportsOperation("r", 1, 2, site, {std::numbers::pi / 2., 1.}));
}

TEST(CompilerTargetTest, PreservesParameterBounds) {
  const auto rotation = valid(OperationCapability::create(
      "rzz", 2, 1, {}, std::nullopt, std::nullopt, {}, std::nullopt,
      {OperationCapability::ParameterBounds{0., std::numbers::pi / 2.}}));
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations({rotation})));
  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  const auto attribute = target.materialize(context);
  const auto restored = valid(Target::create(attribute));
  EXPECT_EQ(restored.materialize(context), attribute);
  EXPECT_EQ(restored.operations()[0].parameterBounds(),
            rotation.parameterBounds());
  EXPECT_TRUE(restored.supportsOperation("rzz", 2, 1, std::nullopt, {0.3}));
  EXPECT_FALSE(restored.supportsOperation("rzz", 2, 1, std::nullopt, {-0.3}));
  EXPECT_FALSE(restored.supportsOperation("rzz", 2, 1));
}

TEST(CompilerTargetTest, RejectsInvalidFixedParameters) {
  expectInvalid(
      OperationCapability::create("rx", 1, 1, {}, std::nullopt, std::nullopt,
                                  {0., 1.}),
      "Compiler target fixed parameters must match its parameter count");
  for (double value : {
           std::numeric_limits<double>::infinity(),
           std::numeric_limits<double>::quiet_NaN(),
       }) {
    expectInvalid(OperationCapability::create("rx", 1, 1, {}, std::nullopt,
                                              std::nullopt, {value}),
                  "Compiler target fixed parameters must be finite");
  }
  const auto unrestricted = valid(
      OperationCapability::create("u", 1, 3, {}, std::nullopt, std::nullopt,
                                  {std::nullopt, std::nullopt, std::nullopt}));
  EXPECT_TRUE(unrestricted.fixedParameters().empty());
}

TEST(CompilerTargetTest, ChecksFixedValuesInsideNativeControls) {
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations({
                               valid(OperationCapability::create(
                                   "rz", Arity::variadic(1), 1, {},
                                   std::nullopt, std::nullopt, {0.25})),
                           })));
  mlir::MLIRContext context;
  context.loadDialect<mlir::arith::ArithDialect, mlir::func::FuncDialect>();
  for (double angle : {0.25, 0.5}) {
    auto program = mlir::qco::QCOProgramBuilder::build(
        &context, [&](mlir::qco::QCOProgramBuilder& builder) {
          auto half = builder.floatConstant(angle / 2);
          auto sum = mlir::arith::AddFOp::create(builder, half, half);
          auto [control, qubit] = builder.crz(
              sum.getResult(), builder.staticQubit(0), builder.staticQubit(1));
          builder.sink(control);
          builder.sink(qubit);
          return llvm::SmallVector<mlir::Value>{};
        });
    program->walk([&](mlir::qco::CtrlOp controlled) {
      EXPECT_EQ(target.supports(controlled), angle == 0.25);
    });
  }
}

TEST(CompilerTargetTest, ResolvesFixedRXGateBasisOnlyOnEverySite) {
  auto operations = std::vector{
      valid(OperationCapability::create("rz", 1, 1)),
      valid(OperationCapability::create(
          "rx", 1, 1, {valid(SiteTuple::create({0}))}, std::nullopt,
          std::nullopt, {std::numbers::pi / 2.})),
      valid(OperationCapability::create("rxx", 2, 1, {}, std::nullopt,
                                        std::nullopt, {std::numbers::pi / 4.})),
  };
  EXPECT_FALSE(
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations(operations)))
          .synthesisBasis());
  operations.emplace_back(valid(OperationCapability::create(
      "rx", 1, 1, {valid(SiteTuple::create({1}))}, std::nullopt, std::nullopt,
      {std::numbers::pi / 2.})));
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations(operations)));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->singleQubit,
            Target::SingleQubitBasis::ZSXX);
  EXPECT_FALSE(target.synthesisBasis()->entangler);
}

TEST(CompilerTargetTest, SiteCoverageDoesNotCombineDifferentNativeGates) {
  const auto rz = valid(OperationCapability::create("rz", 1, 1));
  const auto first = valid(OperationCapability::create(
      "rx", 1, 1, {valid(SiteTuple::create({0}))}, std::nullopt, std::nullopt,
      {std::numbers::pi / 2.}));
  const auto second = valid(OperationCapability::create(
      "rxm90", 1, 1, {valid(SiteTuple::create({1}))}, std::nullopt,
      std::nullopt, {-std::numbers::pi / 2.}, "rx"));
  const auto target = valid(
      Target::create(2, Connectivity::allToAll(),
                     NativeOperations::fromOperations({rz, first, second})));
  EXPECT_FALSE(target.synthesisBasis());
}

TEST(CompilerTargetTest, KeepsUnsupportedRXAnglesNativeWithoutSynthesis) {
  for (double angle : {
           0.,
           .37,
           std::numbers::pi / 4.,
           std::numbers::pi,
           2. * std::numbers::pi,
           1e-8,
       }) {
    const auto target = valid(Target::create(
        1, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create("rz", 1, 1)),
            valid(OperationCapability::create("rx", 1, 1, {}, std::nullopt,
                                              std::nullopt, {angle})),
        })));
    EXPECT_FALSE(target.synthesisBasis());
    EXPECT_TRUE(target.supportsOperation(
        "rx", 1, 1, std::nullopt, std::array<std::optional<double>, 1>{angle}));
  }
}

TEST(CompilerTargetTest, FixedPauliSynthesisRequiresFreeRZ) {
  for (const auto& [free, gate] :
       {std::pair{"rx", "ry"}, std::pair{"rz", "ry"}}) {
    const auto target = valid(Target::create(
        1, Connectivity::allToAll(),
        NativeOperations::fromOperations({
            valid(OperationCapability::create(free, 1, 1)),
            valid(OperationCapability::create("gphase", 0, 1)),
            valid(OperationCapability::create(gate, 1, 1, {}, std::nullopt,
                                              std::nullopt,
                                              {std::numbers::pi / 2.})),
        })));
    EXPECT_EQ(target.synthesisBasis().has_value(),
              std::string_view(free) == "rz");
  }
}

TEST(CompilerTargetTest, SnapshotsNativePulseSignatures) {
  const auto gpi = valid(OperationCapability::create("gpi", 1, 1));
  const auto gpi2 = valid(OperationCapability::create("gpi2", 1, 1));
  EXPECT_EQ(gpi.canonicalName(), "r");
  EXPECT_EQ(gpi.numParameters(), 2);
  ASSERT_EQ(gpi.fixedParameters().size(), 2);
  EXPECT_EQ(gpi.fixedParameters()[0], std::numbers::pi);
  EXPECT_FALSE(gpi.fixedParameters()[1]);
  ASSERT_EQ(gpi2.fixedParameters().size(), 2);
  EXPECT_EQ(gpi2.fixedParameters()[0], std::numbers::pi / 2.);
  EXPECT_FALSE(gpi2.fixedParameters()[1]);
  const auto target =
      valid(Target::create(1, Connectivity::allToAll(),
                           NativeOperations::fromOperations({gpi, gpi2})));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->singleQubit,
            Target::SingleQubitBasis::GPI);
}

TEST(CompilerTargetTest, GPIBasisRequiresBothPulsesOnEverySite) {
  auto operations = std::vector<OperationCapability>{};
  for (const auto site : {0U, 1U}) {
    for (const double theta : {std::numbers::pi, std::numbers::pi / 2.}) {
      EXPECT_FALSE(
          valid(Target::create(2, Connectivity::allToAll(),
                               NativeOperations::fromOperations(operations)))
              .synthesisBasis());
      operations.push_back(valid(OperationCapability::create(
          "r", 1, 2, {valid(SiteTuple::create({site}))}, std::nullopt,
          std::nullopt, {theta, std::nullopt})));
    }
  }
  const auto target =
      valid(Target::create(2, Connectivity::allToAll(),
                           NativeOperations::fromOperations(operations)));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->singleQubit,
            Target::SingleQubitBasis::GPI);
  EXPECT_FALSE(target.synthesisBasis()->entangler);
}

TEST(CompilerTargetTest, GPIBasisRequiresUnrestrictedAzimuth) {
  for (const bool fixedAzimuth : {false, true}) {
    auto operations = std::vector<OperationCapability>{};
    for (const double theta : {std::numbers::pi, std::numbers::pi / 2.}) {
      operations.push_back(valid(OperationCapability::create(
          "r", 1, 2, {}, std::nullopt, std::nullopt,
          {theta, fixedAzimuth ? std::optional{0.} : std::nullopt},
          std::nullopt,
          {
              std::nullopt,
              fixedAzimuth ? std::nullopt
                           : std::optional{std::pair{0., std::numbers::pi}},
          })));
    }
    EXPECT_FALSE(
        valid(Target::create(1, Connectivity::allToAll(),
                             NativeOperations::fromOperations(operations)))
            .synthesisBasis());
  }
}

TEST(CompilerTargetTest, ResolvesSingleQubitBasisWithoutEntangler) {
  for (size_t numSites : {1U, 2U}) {
    SCOPED_TRACE(numSites);
    const auto target =
        valid(Target::create(numSites, Connectivity::allToAll(),
                             NativeOperations::fromOperations({
                                 valid(OperationCapability::create("sx", 1, 0)),
                                 valid(OperationCapability::create("x", 1, 0)),
                                 valid(OperationCapability::create("rz", 1, 1)),
                             })));

    ASSERT_TRUE(target.synthesisBasis());
    EXPECT_EQ(target.synthesisBasis()->singleQubit,
              Target::SingleQubitBasis::ZSXX);
    EXPECT_FALSE(target.synthesisBasis()->entangler);
  }
}

TEST(CompilerTargetTest, ClassifiesEveryEntangler) {
  using Entangler = std::tuple<GateKind, std::string_view, size_t>;
  const std::array entanglers{
      Entangler{GateKind::CZ, "cz", 0},
      Entangler{GateKind::RXX, "rxx", 1},
      Entangler{GateKind::RYY, "ryy", 1},
      Entangler{GateKind::RZZ, "rzz", 1},
      Entangler{GateKind::ISWAP, "iswap", 0},
      Entangler{GateKind::SQRTISWAP, "sqrt_iswap", 0},
      Entangler{GateKind::CX, "cx", 0},
      Entangler{GateKind::ECR, "ecr", 0},
      Entangler{GateKind::RZX, "rzx", 1},
  };
  const std::vector<Coupling> chain{{0, 1}, {1, 2}};
  const auto globalU = valid(OperationCapability::create("u", 1, 3));

  for (const auto& [gate, name, numParameters] : entanglers) {
    SCOPED_TRACE(name);
    const auto operation =
        valid(OperationCapability::create(std::string{name}, 2, numParameters));
    const auto target = valid(
        Target::create(3, Connectivity::fromCouplings(chain),
                       NativeOperations::fromOperations({globalU, operation})));
    EXPECT_TRUE(llvm::is_contained(target.supportedGates(), gate));
    EXPECT_EQ(target.supports(gate), true);
    ASSERT_TRUE(target.synthesisBasis());
    EXPECT_EQ(target.synthesisBasis()->entangler->gate, gate);
    ASSERT_EQ(target.synthesisEntanglers().size(), 1);
    EXPECT_EQ(target.synthesisEntanglers().front(),
              *target.synthesisBasis()->entangler);
  }
}

TEST(CompilerTargetTest, RecognizesSquareRootISwapParametersAndPlacements) {
  for (const bool global : {false, true}) {
    for (const auto& [theta, beta] : {
             std::pair{-std::numbers::pi / 2., 0.},
             std::pair{std::numbers::pi / 2., 0.},
             std::pair{-std::numbers::pi / 2., 0.1},
         }) {
      SCOPED_TRACE(::testing::Message() << "global=" << global << ", theta="
                                        << theta << ", beta=" << beta);
      const auto exchange = valid(OperationCapability::create(
          "xx_plus_yy", 2, 2,
          global ? std::vector<SiteTuple>{}
                 : std::vector{
                       valid(SiteTuple::create({1, 0})),
                       valid(SiteTuple::create({2, 1})),
                   },
          std::nullopt, std::nullopt, {theta, beta}));
      const auto target = valid(Target::create(
          3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
          NativeOperations::fromOperations(
              {valid(OperationCapability::create("u", 1, 3)), exchange})));
      const bool supported = theta == -std::numbers::pi / 2. && beta == 0.;
      EXPECT_EQ(target.supports(GateKind::SQRTISWAP), supported);
      EXPECT_EQ(target.supports(GateKind::SQRTISWAP, {1, 0}), supported);
      EXPECT_EQ(target.supports(GateKind::SQRTISWAP, {0, 1}),
                supported && global);
      EXPECT_EQ(target.supports(GateKind::SQRTISWAP, {2, 1}), supported);
      EXPECT_FALSE(target.supports(GateKind::SQRTISWAP, {0, 2}));
      ASSERT_TRUE(target.synthesisBasis());
      EXPECT_EQ(target.synthesisBasis()->entangler.has_value(), supported);
      EXPECT_EQ(target.synthesisEntanglers().size(), supported ? 1 : 0);
    }
  }
}

TEST(CompilerTargetTest, CollectsEntanglersInSynthesisPreferenceOrder) {
  std::vector operations{
      valid(OperationCapability::create("u", 1, 3)),
      valid(OperationCapability::create("rxx", 2, 1, {}, std::nullopt,
                                        std::nullopt, {std::numbers::pi / 2.})),
      valid(OperationCapability::create(
          "ryy", 2, 1, {}, std::nullopt, std::nullopt, {}, std::nullopt,
          {OperationCapability::ParameterBounds{0., std::numbers::pi / 2.}})),
      valid(OperationCapability::create("rzz", 2, 1)),
      valid(OperationCapability::create("cz", 2, 0)),
      valid(OperationCapability::create("sqrt_iswap", 2, 0)),
      valid(OperationCapability::create("ecr", 2, 0,
                                        {valid(SiteTuple::create({0, 1}))})),
  };
  const std::array expected{
      Target::Entangler{
          .gate = GateKind::RZZ,
          .angles = Target::AngleSupport::Unrestricted,
      },
      Target::Entangler{
          .gate = GateKind::RYY,
          .angles = Target::AngleSupport::ZeroToHalfPi,
      },
      Target::Entangler{.gate = GateKind::RXX},
      Target::Entangler{.gate = GateKind::CZ},
      Target::Entangler{.gate = GateKind::SQRTISWAP},
  };
  for (const bool reverse : {false, true}) {
    if (reverse) {
      std::ranges::reverse(operations);
    }
    const auto target =
        valid(Target::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::fromOperations(operations)));
    EXPECT_EQ(target.synthesisEntanglers(),
              llvm::ArrayRef<Target::Entangler>{expected});
    ASSERT_TRUE(target.synthesisBasis());
    EXPECT_EQ(target.synthesisBasis()->entangler, expected.front());
  }
}

TEST(CompilerTargetTest, EntanglerCapabilitiesRespectAnglesAndOperandOrder) {
  for (const auto& [gate, name] : {
           std::pair{GateKind::RXX, "rxx"},
           std::pair{GateKind::RYY, "ryy"},
           std::pair{GateKind::RZX, "rzx"},
           std::pair{GateKind::RZZ, "rzz"},
       }) {
    SCOPED_TRACE(name);
    const auto fixed = valid(OperationCapability::create(
        name, 2, 1, {valid(SiteTuple::create({0, 1}))}, std::nullopt,
        std::nullopt, {std::numbers::pi / 2.}));
    const auto arbitrary = valid(OperationCapability::create(
        name, 2, 1,
        {valid(SiteTuple::create({1, 0})), valid(SiteTuple::create({1, 2}))}));
    const auto target =
        valid(Target::create(3, Connectivity::fromCouplings({{0, 1}, {1, 2}}),
                             NativeOperations::fromOperations({
                                 valid(OperationCapability::create("u", 1, 3)),
                                 fixed,
                                 arbitrary,
                             })));
    const Target::Entangler unrestricted{
        .gate = gate,
        .angles = Target::AngleSupport::Unrestricted,
    };
    EXPECT_TRUE(target.supports(Target::Entangler{.gate = gate}, {0, 1}));
    EXPECT_FALSE(target.supports(unrestricted, {0, 1}));
    EXPECT_TRUE(target.supports(unrestricted, {1, 0}));
    EXPECT_TRUE(target.supports(unrestricted, {1, 2}));
    EXPECT_FALSE(target.supports(unrestricted, {2, 1}));
    ASSERT_TRUE(target.synthesisBasis());
    EXPECT_EQ(target.synthesisBasis()->entangler, unrestricted);
  }
}

TEST(CompilerTargetTest, DerivesControlledEntanglersFromVariadicBases) {
  constexpr std::array bases{
      std::pair{std::string_view{"x"}, GateKind::CX},
      std::pair{std::string_view{"z"}, GateKind::CZ},
  };
  const auto globalU = valid(OperationCapability::create("u", 1, 3));

  for (const auto& [base, entangler] : bases) {
    SCOPED_TRACE(base);
    const auto variadic = valid(
        OperationCapability::create(std::string{base}, Arity::variadic(1), 0));
    const auto target = valid(
        Target::create(2, Connectivity::allToAll(),
                       NativeOperations::fromOperations({globalU, variadic})));

    EXPECT_TRUE(target.supports(entangler));
    EXPECT_TRUE(llvm::is_contained(target.supportedGates(), entangler));
    ASSERT_TRUE(target.synthesisBasis());
    EXPECT_EQ(target.synthesisBasis()->singleQubit,
              Target::SingleQubitBasis::U);
    EXPECT_EQ(target.synthesisBasis()->entangler->gate, entangler);
  }
}

TEST(CompilerTargetTest, ResolvesLargeAllToAllVariadicBasis) {
  constexpr size_t numSites = 65'535;
  const auto target = valid(Target::create(
      numSites, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create("u", 1, 3)),
          valid(OperationCapability::create("x", Arity::variadic(1), 0)),
      })));

  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_EQ(target.synthesisBasis()->singleQubit, Target::SingleQubitBasis::U);
  EXPECT_EQ(target.synthesisBasis()->entangler->gate, GateKind::CX);
}

TEST(CompilerTargetTest, SupportsRealQCOOperationsAndStructuralOps) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::qco::QCODialect, mlir::qtensor::QTensorDialect,
                  mlir::arith::ArithDialect, mlir::func::FuncDialect>();
  mlir::MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();

  auto moduleOp = mlir::qco::QCOProgramBuilder::build(
      &context, [](mlir::qco::QCOProgramBuilder& builder) {
        auto q0 = builder.staticQubit(0);
        auto q1 = builder.staticQubit(1);
        q0 = builder.x(q0);
        std::tie(q0, q1) = builder.cx(q0, q1);
        auto barrierResults = builder.barrier({q0, q1});
        q0 = barrierResults[0];
        q1 = barrierResults[1];
        std::tie(q0, q1) = builder.cz(q0, q1);
        builder.gphase(0.25);
        auto [measured, result] = builder.measure(q0);
        static_cast<void>(result);
        q0 = builder.reset(measured);
        static_cast<void>(q0);
        static_cast<void>(q1);
        return llvm::SmallVector<mlir::Value>{};
      });
  ASSERT_TRUE(moduleOp);

  mlir::Operation* x = nullptr;
  mlir::Operation* cx = nullptr;
  mlir::Operation* cz = nullptr;
  mlir::Operation* measure = nullptr;
  mlir::Operation* reset = nullptr;
  mlir::Operation* barrier = nullptr;
  mlir::Operation* gphase = nullptr;
  moduleOp->walk([&](mlir::Operation* operation) {
    if (mlir::isa<mlir::qco::XOp>(operation) && x == nullptr) {
      x = operation;
    } else if (auto controlled = mlir::dyn_cast<mlir::qco::CtrlOp>(operation)) {
      auto* body = controlled.getBodyUnitary(0).getOperation();
      if (mlir::isa<mlir::qco::XOp>(body)) {
        cx = operation;
      } else if (mlir::isa<mlir::qco::ZOp>(body)) {
        cz = operation;
      }
    } else if (mlir::isa<mlir::qco::MeasureOp>(operation)) {
      measure = operation;
    } else if (mlir::isa<mlir::qco::ResetOp>(operation)) {
      reset = operation;
    } else if (mlir::isa<mlir::qco::BarrierOp>(operation)) {
      barrier = operation;
    } else if (mlir::isa<mlir::qco::GPhaseOp>(operation)) {
      gphase = operation;
    }
  });
  ASSERT_NE(x, nullptr);
  ASSERT_NE(cx, nullptr);
  ASSERT_NE(cz, nullptr);
  ASSERT_NE(measure, nullptr);
  ASSERT_NE(reset, nullptr);
  ASSERT_NE(barrier, nullptr);
  ASSERT_NE(gphase, nullptr);

  std::vector sites{valid(Site::create(10)), valid(Site::create(20))};
  std::vector directionalTuples{valid(SiteTuple::create({10, 20}))};
  std::vector operations{
      valid(OperationCapability::create("x", 1, 0)),
      valid(OperationCapability::create("gphase", 0, 1)),
      valid(OperationCapability::create("measure", 1, 0)),
      valid(OperationCapability::create("reset", 1, 0)),
      valid(OperationCapability::create("cnot", 2, 0,
                                        std::move(directionalTuples))),
      valid(OperationCapability::create("cz", 2, 0)),
  };
  const auto target =
      valid(Target::create(std::move(sites), Connectivity::allToAll(),
                           NativeOperations::fromOperations(operations)));
  EXPECT_TRUE(target.supports(x));
  EXPECT_FALSE(target.supports(cx));
  EXPECT_TRUE(target.supports(cz));
  EXPECT_TRUE(target.supports(measure));
  EXPECT_TRUE(target.supports(reset));
  EXPECT_TRUE(target.supports(barrier));
  EXPECT_TRUE(target.supports(gphase));
  EXPECT_TRUE(target.supports(cx, {10, 20}));
  EXPECT_FALSE(target.supports(cx, {20, 10}));
  // Spellings of one compiler operation are aliases with their own sites.
  operations.push_back(valid(OperationCapability::create(
      "cx", 2, 0, {valid(SiteTuple::create({20, 10}))})));
  const auto aliased = valid(Target::create(
      {valid(Site::create(10)), valid(Site::create(20))},
      Connectivity::allToAll(), NativeOperations::fromOperations(operations)));
  const std::array<SiteId, 2> forward{10, 20};
  const std::array<SiteId, 2> backward{20, 10};
  EXPECT_EQ(aliased.findOperation("x", 2, {}, forward, 1).capability->name(),
            "cnot");
  EXPECT_EQ(aliased.findOperation("x", 2, {}, backward, 1).capability->name(),
            "cx");
  EXPECT_TRUE(target.supports(measure, {10}));
  EXPECT_TRUE(target.supports(reset, {10}));
  EXPECT_FALSE(target.supports(nullptr));
  EXPECT_FALSE(target.supports(nullptr, {10}));
  EXPECT_FALSE(target.supports(moduleOp->getOperation(), {10}));

  const auto closed = valid(Target::create(
      2, Connectivity::allToAll(), NativeOperations::fromOperations({})));
  EXPECT_EQ(closed.supports(barrier), true);
  EXPECT_EQ(closed.supports(gphase), false);
  EXPECT_EQ(closed.supports(x), false);
  EXPECT_EQ(closed.supports(measure), false);
}

TEST(CompilerTargetTest, SupportsArbitrarilyControlledBaseOperations) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::qco::QCODialect, mlir::qtensor::QTensorDialect,
                  mlir::arith::ArithDialect, mlir::func::FuncDialect>();
  mlir::MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();

  auto supportedModule = mlir::qco::QCOProgramBuilder::build(
      &context, [](mlir::qco::QCOProgramBuilder& builder) {
        static_cast<void>(
            builder.mch({builder.staticQubit(0), builder.staticQubit(1)},
                        builder.staticQubit(2)));
        static_cast<void>(
            builder.mcrx(0.25, {builder.staticQubit(3), builder.staticQubit(4)},
                         builder.staticQubit(5)));
        static_cast<void>(
            builder.mcrxx(0.5, {builder.staticQubit(6), builder.staticQubit(7)},
                          builder.staticQubit(8), builder.staticQubit(9)));
        static_cast<void>(
            builder.mcrccx({builder.staticQubit(10), builder.staticQubit(11)},
                           builder.staticQubit(12), builder.staticQubit(13),
                           builder.staticQubit(14)));
        return llvm::SmallVector<mlir::Value>{};
      });
  ASSERT_TRUE(supportedModule);

  std::vector<mlir::Operation*> supportedControls;
  supportedModule->walk([&](mlir::qco::CtrlOp controlled) {
    supportedControls.emplace_back(controlled.getOperation());
  });
  ASSERT_EQ(supportedControls.size(), 4U);

  const auto target = valid(Target::create(
      5, Connectivity::allToAll(),
      NativeOperations::fromOperations({
          valid(OperationCapability::create("h", Arity::variadic(1), 0)),
          valid(OperationCapability::create("rx", Arity::variadic(1), 1)),
          valid(OperationCapability::create("rxx", Arity::variadic(2), 1)),
          valid(OperationCapability::create("rccx", Arity::variadic(3), 0)),
      })));
  for (auto* controlled : supportedControls) {
    EXPECT_TRUE(target.supports(controlled));
  }

  const auto fixedOnly = valid(Target::create(
      5, Connectivity::allToAll(),
      NativeOperations::fromOperations(
          {valid(OperationCapability::create("h", Arity::fixed(3), 0))})));
  EXPECT_FALSE(fixedOnly.supports(supportedControls.front()));

  auto rejectedModule = mlir::qco::QCOProgramBuilder::build(
      &context, [](mlir::qco::QCOProgramBuilder& builder) {
        static_cast<void>(builder.mch({}, builder.staticQubit(0)));
        static_cast<void>(
            builder.ctrl({builder.staticQubit(1)},
                         {builder.staticQubit(2), builder.staticQubit(3)},
                         [&](mlir::ValueRange targets) {
                           return llvm::SmallVector<mlir::Value>{
                               builder.h(targets[0]),
                               builder.x(targets[1]),
                           };
                         }));
        static_cast<void>(
            builder.ctrl({builder.staticQubit(4)},
                         {builder.staticQubit(5), builder.staticQubit(6)},
                         [&](mlir::ValueRange targets) {
                           return llvm::SmallVector<mlir::Value>{
                               builder.h(targets[0]),
                               targets[1],
                           };
                         }));
        return llvm::SmallVector<mlir::Value>{};
      });
  ASSERT_TRUE(rejectedModule);

  std::vector<mlir::Operation*> rejectedControls;
  rejectedModule->walk([&](mlir::qco::CtrlOp controlled) {
    rejectedControls.emplace_back(controlled.getOperation());
  });
  ASSERT_EQ(rejectedControls.size(), 3U);
  for (auto* controlled : rejectedControls) {
    EXPECT_FALSE(target.supports(controlled));
  }
}

TEST(CompilerTargetTest, SharesLazyTopologyCacheAcrossConcurrentCopies) {
  std::vector<Site> sites;
  std::vector<Coupling> couplings;
  for (SiteId id = 0; id < 8; ++id) {
    sites.push_back(valid(Site::create(id)));
    if (id > 0) {
      couplings.emplace_back(id - 1, id);
    }
  }
  const auto target = valid(
      Target::create(std::move(sites), Connectivity::fromCouplings(couplings),
                     NativeOperations::unrestricted()));
  std::barrier start(2);
  const auto check = [target, &start] {
    start.arrive_and_wait();
    for (size_t source = 0; source < target.numSites(); ++source) {
      for (size_t destination = 0; destination < target.numSites();
           ++destination) {
        const auto path = target.shortestPathBetween(source, destination);
        const auto distance =
            source > destination ? source - destination : destination - source;
        ASSERT_EQ(path.size(), distance + 1);
        EXPECT_EQ(path.front(), source);
        EXPECT_EQ(path.back(), destination);
        EXPECT_EQ(target.distanceBetween(source, destination), distance);
        for (size_t step = 1; step < path.size(); ++step) {
          EXPECT_TRUE(target.areAdjacent(path[step - 1], path[step]));
        }
      }
    }
  };
  auto first = std::async(std::launch::async, check);
  auto second = std::async(std::launch::async, check);
  first.get();
  second.get();
}

} // namespace

TEST(PayloadSpecificationTest, NumericReceiverVersionRanges) {
  using llvm::VersionTuple;
  using mlir::mqt::PayloadVersionRange;
  const auto range = PayloadVersionRange::parse(">=2, <3");
  ASSERT_TRUE(range);
  EXPECT_TRUE(range->contains(VersionTuple(2, 99)));
  EXPECT_FALSE(range->contains(VersionTuple(3)));
  EXPECT_EQ(range, PayloadVersionRange::parse("<3,>=2.0.0"));
  EXPECT_TRUE(PayloadVersionRange::parse(">=2,<=2")->contains(VersionTuple(2)));
  EXPECT_TRUE(PayloadVersionRange::parse(">=2,<2.1")->isSubsetOf(*range));
  EXPECT_FALSE(range->isSubsetOf(*PayloadVersionRange::parse(">=2,<2.1")));
  EXPECT_FALSE(PayloadVersionRange::parse(">=2,<=2.1")
                   ->isSubsetOf(*PayloadVersionRange::parse(">=2,<2.1")));
  for (const auto* malformed : {
           "",
           ">=2,",
           ">=2,,<3",
           ">=3,<2",
           ">=2,<2",
           "~=2",
           "!=2.1",
           ">=2rc1",
           ">=2.0.0.1",
           ">=4294967296",
           ">=2.2147483648",
       }) {
    EXPECT_FALSE(PayloadVersionRange::parse(malformed)) << malformed;
  }
  const auto ceiling = PayloadVersionRange::parse("2.1");
  ASSERT_TRUE(ceiling);
  EXPECT_TRUE(ceiling->contains(VersionTuple(2, 0)));
  EXPECT_FALSE(ceiling->contains(VersionTuple(2, 1, 1)));
  const std::array known{VersionTuple(2, 0), VersionTuple(2, 1)};
  EXPECT_EQ(range->select(known, VersionTuple(2)), VersionTuple(2, 0));
  EXPECT_EQ(
      PayloadVersionRange::parse(">=2.1,<3")->select(known, VersionTuple(2)),
      VersionTuple(2, 1));
  EXPECT_FALSE(
      PayloadVersionRange::parse(">=2.2,<3")->select(known, VersionTuple(2)));

  mlir::MLIRContext context;
  context.loadDialect<mlir::mqt::MQTDialect>();
  for (const auto* version : {">=3,<4", "<4,>=3.0", "3.99"}) {
    const auto payload = valid(mlir::PayloadSpecification::create(
        {.id = "openqasm", .version = version}));
    EXPECT_EQ(payload.compilerOutput(), mlir::ProgramFormat::OpenQASM3);
    EXPECT_EQ(
        valid(mlir::PayloadSpecification::create(payload.materialize(context)))
            .versionRange(),
        payload.versionRange());
  }
  constexpr std::string_view invalidFormat =
      "Invalid payload specification: MQT Core cannot emit the selected "
      "payload format";
  for (const auto* version : {">=2,<4", ">=3.2,<4", ">=4,<5"}) {
    SCOPED_TRACE(version);
    expectInvalid(mlir::PayloadSpecification::create(
                      {.id = "openqasm", .version = version}),
                  invalidFormat);
  }
  expectInvalid(mlir::PayloadSpecification::create(
                    {.id = "qir", .version = ">=2.2,<3", .profile = "base"}),
                invalidFormat);
}

TEST(CompilerTargetTest, CanonicalizesNativeProviderAliases) {
  for (const auto& [name, canonical] : {
           std::pair{"phase", "p"},
           std::pair{"cphase", "cp"},
           std::pair{"cv", "csx"},
           std::pair{"global_phase", "gphase"},
           std::pair{"mcphase", "mcp"},
           std::pair{"mcx_gray", "mcx"},
           std::pair{"mcx_vchain", "mcx"},
           std::pair{"mcx_recursive", "mcx"},
       }) {
    SCOPED_TRACE(name);
    const auto operation = llvm::cantFail(
        mlir::CompilerTarget::OperationCapability::create(name, 1, 0));
    EXPECT_EQ(operation.canonicalName(), canonical);
    EXPECT_EQ(operation.name(), name);
  }
}

} // namespace mqt::test::compiler
