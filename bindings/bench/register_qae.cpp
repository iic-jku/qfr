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
#include "nanobind/stl/vector.h"      // NOLINT(misc-include-cleaner)

#include <cstddef>
#include <optional>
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
          R"pb(The probability estimate for ``Method.CANONICAL``, otherwise ``None``.

The most frequent pair of opposite phase bins determines the estimate.
Ties favor the lower probability.)pb");

  nb::enum_<bench::QAEMethod>(m, "Method", "The circuit method for QAE.")
      .value("CANONICAL", bench::QAEMethod::Canonical)
      .value("MAXIMUM_LIKELIHOOD", bench::QAEMethod::MaximumLikelihood)
      .value("ITERATIVE", bench::QAEMethod::Iterative);

  nb::class_<bench::QAEOptions>(m, "Options", "Parameters for a QAE benchmark.")
      .def(nb::init<bench::QAEProblem, bench::QAEMethod, std::optional<size_t>,
                    std::optional<size_t>, std::optional<size_t>>(),
           nb::kw_only(), "problem"_a, "method"_a = bench::QAEMethod::Canonical,
           "precision"_a = nb::none(), "round_index"_a = nb::none(),
           "iterations"_a = nb::none())
      .def_ro("problem", &bench::QAEOptions::problem,
              "The state preparation and good-state set.")
      .def_ro("method", &bench::QAEOptions::method, "The circuit method.")
      .def_ro("precision", &bench::QAEOptions::precision,
              "The number of phase bits for ``Method.CANONICAL`` only, from 1 "
              "to 31.")
      .def_ro(
          "round_index", &bench::QAEOptions::roundIndex,
          R"pb(The round index for ``Method.MAXIMUM_LIKELIHOOD`` only, from 0 to 30.

Round zero applies one Grover iteration. Each round doubles that number.)pb")
      .def_ro(
          "iterations", &bench::QAEOptions::iterations,
          R"pb(The number of Grover iterations for ``Method.ITERATIVE`` only.

Defaults to zero and accepts values up to :math:`2^{31}-1`.)pb");

  auto benchmark =
      nb::class_<bench::QAE>(m, "QAE", "A validated QAE benchmark.");
  benchmark.def("__init__", benchmarkInit(&bench::QAE::create), "options"_a)
      .def_prop_ro("options", &bench::QAE::options,
                   nb::rv_policy::reference_internal,
                   "The resolved benchmark parameters.")
      .def_prop_ro("output", &bench::QAE::output,
                   nb::rv_policy::reference_internal,
                   "The logical output register.")
      .def("probability", benchmarkOutcome(&bench::QAE::probability),
           "outcome"_a, "Return the ideal probability of an outcome.")
      .def("evaluate", benchmarkMethod(&bench::QAE::evaluate), "counts"_a,
           R"pb(Compare sampled counts with the ideal distribution.

Only ``Method.CANONICAL`` also returns a probability estimate.)pb");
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

All rounds must use ``Method.MAXIMUM_LIKELIHOOD`` and the same problem.
Pass ``(round, counts)`` pairs in any order. Include each round once,
starting at zero and leaving no gaps.

The fit returns one of the maximizing probabilities if several tie.
The search cost grows exponentially with the number of rounds.)pb");

  nb::class_<bench::IQAEEstimation>(
      m, "IterativeEstimation",
      R"pb(Choose successive iQAE rounds from measured counts.

This class is specific to ``Method.ITERATIVE``. Use independent batches of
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
        end estimation.)pb");
}

} // namespace mqt
