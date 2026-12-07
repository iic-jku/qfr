/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Evaluation.hpp"
#include "bench/JSON.hpp"
#include "bench/QAE.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/pair.h"        // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/variant.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"      // NOLINT(misc-include-cleaner)

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerQAE(const nb::module_& m) {
  nb::class_<bench::QAEProblem>(
      m, "Problem", "A set of good states and their total probability.")
      .def(nb::init<std::vector<std::string>, double>(), nb::kw_only(),
           "good_states"_a, "amplitude"_a)
      .def_ro("good_states", &bench::QAEProblem::goodStates,
              R"pb(The distinct big-endian bitstrings that identify good states.

Each bitstring has the same width, from 1 through 1023 bits. At least one
basis state must remain outside the good set.)pb")
      .def_ro("amplitude", &bench::QAEProblem::amplitude,
              "The probability of a good outcome before amplification, from 0 "
              "to 1.");

  nb::class_<bench::QAEEvaluation, bench::Evaluation>(
      m, "Evaluation", "Reference scores and an optional probability estimate.")
      .def_ro(
          "estimate", &bench::QAEEvaluation::estimate,
          R"pb(The probability estimate for canonical QAE, otherwise ``None``.

The most frequent pair of opposite phase bins determines the estimate.
Ties favor the lower probability.)pb");

  nb::class_<bench::QAECanonical>(
      m, "Canonical", "Estimate the probability with a phase register.")
      .def(nb::init<size_t>(), "precision"_a)
      .def_ro("precision", &bench::QAECanonical::precision,
              "The number of measured phase bits, from 1 to 31.");
  nb::class_<bench::QAEMaximumLikelihood>(
      m, "MaximumLikelihood",
      "Select one round of the maximum-likelihood schedule.")
      .def(nb::init<size_t>(), "round_index"_a)
      .def_ro("round_index", &bench::QAEMaximumLikelihood::roundIndex,
              "The round index, from 0 to 31. The Grover powers are 0, 1, 2, "
              "4, and so on.");
  nb::class_<bench::QAEIterative>(
      m, "Iterative",
      "Select a Grover power for iterative amplitude estimation.")
      .def(nb::init<size_t>(), "iterations"_a = 0)
      .def_ro(
          "iterations", &bench::QAEIterative::iterations,
          R"pb(The number of Grover iterations, from 0 to :math:`2^{31}-1`.)pb");

  auto benchmark =
      nb::class_<bench::QAE>(m, "QAE", "A validated QAE benchmark.");
  benchmark
      .def(
          "__init__",
          [](bench::QAE* self, bench::QAEProblem problem,
             bench::QAEMethod method) {
            std::construct_at(self, unwrapBenchmark(bench::QAE::create(
                                        {std::move(problem), method})));
          },
          "problem"_a, "method"_a)
      .def_prop_ro(
          "problem",
          [](const bench::QAE& self) -> const bench::QAEProblem& {
            return self.options().problem;
          },
          nb::rv_policy::reference_internal,
          "The state preparation and good-state set.")
      .def_prop_ro(
          "method",
          [](const bench::QAE& self) { return self.options().method; },
          "The selected QAE method and its circuit parameter.")
      .def_prop_ro("output", &bench::QAE::output,
                   nb::rv_policy::reference_internal,
                   "The logical output register.")
      .def("probability", benchmarkOutcome(&bench::QAE::probability),
           "outcome"_a, "Return the ideal probability of an outcome.")
      .def("evaluate", benchmarkMethod(&bench::QAE::evaluate), "counts"_a,
           R"pb(Compare sampled counts with the ideal distribution.

Canonical QAE also returns a probability estimate.)pb");
  registerBenchmarkIO(benchmark, &bench::qaeFromInstanceSpecificationJSON,
                      &bench::qaeFromManifestJSON);

  benchmark.def_static(
      "estimate_maximum_likelihood",
      [](const std::vector<std::pair<bench::QAE, bench::Counts>>& batches) {
        auto estimate = [&] {
          const nb::gil_scoped_release release;
          return bench::QAE::estimateMaximumLikelihood(batches);
        }();
        return unwrapBenchmark(std::move(estimate));
      },
      "batches"_a,
      R"pb(Estimate the good-state probability from maximum-likelihood rounds.

All rounds must use :class:`MaximumLikelihood` and the same problem.
Pass ``(round, counts)`` pairs in any order. Include each round once,
starting at zero and leaving no gaps.

The fit returns one of the maximizing probabilities if several tie.
The search cost grows exponentially with the number of rounds.)pb");

  nb::class_<bench::IQAEEstimation>(
      m, "IterativeEstimation",
      R"pb(Choose successive iQAE rounds from measured counts.

Use independent batches of
equal size. On success the interval is at most twice ``epsilon`` wide.)pb")
      .def("__init__", benchmarkInit(&bench::IQAEEstimation::create),
           "problem"_a, nb::kw_only(), "epsilon"_a, "confidence"_a = 0.95,
           "max_batches"_a = 100)
      .def_prop_ro(
          "next_round", &bench::IQAEEstimation::nextRound,
          "The next iQAE circuit, or ``None`` when estimation has ended.")
      .def_prop_ro(
          "interval", &bench::IQAEEstimation::interval,
          "The current confidence interval for the good-state probability.")
      .def(
          "observe",
          [](bench::IQAEEstimation& self, const bench::Counts& counts) {
            return unwrapBenchmark(self.observe(counts));
          },
          "counts"_a,
          R"pb(Update and return the confidence interval for the current iQAE round.

Raises:
    ValueError: The counts are invalid or estimation has already ended.
        Disjoint intervals and batch exhaustion also raise this error and
        end estimation.
    OverflowError: A batch or pooled shot count exceeds the supported range.)pb");
}

} // namespace mqt
