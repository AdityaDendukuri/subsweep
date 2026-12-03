#include "benchmark_linear.hpp"
#include "benchmark_metadata.hpp"
#include "common/oregonator.hpp"
#include "io/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <omp.h>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx reaction_steps = 20;
num::io::json config;

array<std::size_t> powers_of_two(std::size_t first, std::size_t maximum) {
    array<std::size_t> values;
    for (std::size_t value = first; value <= maximum; value *= 2) {
        values.push_back(value);
        if (value > maximum / 2)
            break;
    }
    if (values.back() != maximum)
        values.push_back(maximum);
    return values;
}

template <class Function>
real median_seconds(Function &&function, idx repeats = 0) {
    if (repeats == 0)
        repeats = config.value("factor_repeats", 3);
    array<real> seconds;
    for (idx repeat = 0; repeat < repeats; ++repeat) {
        auto start = std::chrono::steady_clock::now();
        function(repeat);
        seconds.push_back(
            std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(seconds.begin(), seconds.end());
    return seconds[seconds.size() / 2];
}

template <class Rates>
state<3> sample_entrance(const Rates &rates, unsigned seed) {
    num::rng random(seed);
    state<3> x = oregonator_initial_state();
    for (idx step = 0; step < reaction_steps; ++step) {
        auto transitions = rates.transitions(x);
        array<real> weights;
        for (const auto &[next, rate] : transitions) {
            weights.push_back(rate);
        }
        x = transitions[num::sample_categorical(weights, random)].first;
    }
    return x;
}

array<idx> entrance_population(const subnetwork<state<3>> &D, view<const state<3>> ensemble,
                               idx population) {
    array<idx> count(D.size(), 0);
    idx complete_copies = population / ensemble.size();
    idx remainder = population % ensemble.size();
    for (idx walker = 0; walker < ensemble.size(); ++walker) {
        count[*D.find(ensemble[walker])] += complete_copies + (walker < remainder);
    }
    return count;
}

num::vec<real> boundary_row(const num::lu_result<real> &LU, view<const real> w, idx i) {
    num::vec<real> e(LU.size(), 0.0);
    e[i] = 1.0;
    return last_interior_law(num::solve(num::transpose(LU), e).span(), w);
}

struct standard_problem {
    array<idx> occupied;
    num::mat<real> right_hand_sides;
};

standard_problem prepare_standard(idx states, view<const idx> entrance) {
    standard_problem problem;
    for (idx i = 0; i < entrance.size(); ++i) {
        if (entrance[i] > 0) {
            problem.occupied.push_back(i);
        }
    }
    problem.right_hand_sides = num::mat<real>(states, problem.occupied.size(), 0.0);
    for (idx k = 0; k < problem.occupied.size(); ++k) {
        problem.right_hand_sides(problem.occupied[k], k) = 1.0;
    }
    return problem;
}

array<idx> sample_standard(const num::mat<real> &Z_rows, view<const real> w,
                           const standard_problem &problem, view<const idx> entrance,
                           num::rng &random) {
    array<idx> last_interior(Z_rows.rows(), 0);
    for (idx k = 0; k < problem.occupied.size(); ++k) {
        num::vec<real> Z_row(Z_rows.rows(), 0.0);
        for (idx j = 0; j < Z_rows.rows(); ++j) {
            Z_row[j] = Z_rows(j, k);
        }
        auto count = sample_last_interior_counts(last_interior_law(Z_row, w),
                                                 entrance[problem.occupied[k]], random);
        for (idx j = 0; j < last_interior.size(); ++j) {
            last_interior[j] += count[j];
        }
    }
    return last_interior;
}

num::vec<real> exact_population_law(const num::lu_result<real> &LU, view<const real> w,
                                    view<const idx> entrance, idx population) {
    num::vec<real> law(LU.size(), 0.0);
    for (idx i = 0; i < entrance.size(); ++i) {
        if (entrance[i] == 0) {
            continue;
        }
        num::vec<real> row = boundary_row(LU, w, i);
        for (idx j = 0; j < law.size(); ++j) {
            law[j] += static_cast<real>(entrance[i]) * row[j] / population;
        }
    }
    return law;
}

real total_variation(view<const idx> count, view<const real> law, idx population) {
    real error = 0.0;
    for (idx j = 0; j < count.size(); ++j) {
        error += std::abs(static_cast<real>(count[j]) / population - law[j]);
    }
    return 0.5 * error;
}

} // namespace

int main(int argc, char **argv) {
    config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    auto rates = oregonator();
    array<state<3>> ensemble;
    idx maximum_trajectories = config.value("factor_entrance_trajectories", 512);
    idx reference_population = config.value("factor_reference_population", 1000000);
    for (idx walker = 0; walker < maximum_trajectories; ++walker) {
        ensemble.push_back(sample_entrance(rates, 1000 + static_cast<unsigned>(walker)));
    }

    array<state<3>> distinct = ensemble;
    std::ranges::sort(distinct);
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());

    // The next shared subnetwork contains every observed entrance and one reaction layer.
    auto states = enumerate_states(rates, distinct, 1);
    auto D = make_subnetwork(rates, states);
    auto LU = num::lu(D.matrix(), num::no_pivot);
    num::vec<real> w = D.exit_rates();

    real construction_seconds = median_seconds([&](idx) {
        auto fresh = make_subnetwork(rates, states);
        (void)fresh;
    });
    real factorization_seconds = median_seconds([&](idx) {
        auto fresh = num::lu(D.matrix(), num::no_pivot);
        (void)fresh;
    });

    array<real> entrance_values, standard_seconds, factor_seconds, blas_seconds;
    array<real> standard_solve_seconds, standard_draw_seconds;
    array<real> factor_setup_seconds, factor_propagation_seconds;
    array<real> standard_complete_seconds, factor_complete_seconds;
    array<idx> last_count;
    for (std::size_t count : powers_of_two(4, maximum_trajectories)) {
        idx trajectories = static_cast<idx>(count);
        view<const state<3>> current(ensemble.data(), trajectories);
        array<idx> entrance = entrance_population(D, current, reference_population);
        idx occupied = static_cast<idx>(
            std::count_if(entrance.begin(), entrance.end(), [](idx count) { return count > 0; }));
        standard_problem problem = prepare_standard(D.size(), entrance);
        num::mat<real> rows = num::solve(num::transpose(LU), problem.right_hand_sides);
        factor_sampler cached_sampler(LU, w);

        real standard = median_seconds([&](idx repeat) {
            num::rng random(200 + static_cast<unsigned>(repeat));
            auto fresh_problem = prepare_standard(D.size(), entrance);
            auto fresh_rows = num::solve(num::transpose(LU), fresh_problem.right_hand_sides);
            last_count = sample_standard(fresh_rows, w, fresh_problem, entrance, random);
        });
        real standard_solve = median_seconds(
            [&](idx) { rows = num::solve(num::transpose(LU), problem.right_hand_sides); });
        real standard_draw = median_seconds([&](idx repeat) {
            num::rng random(300 + static_cast<unsigned>(repeat));
            last_count = sample_standard(rows, w, problem, entrance, random);
        });
        real factor = median_seconds([&](idx repeat) {
            num::rng random(200 + static_cast<unsigned>(repeat));
            factor_sampler sampler(LU, w);
            last_count = sampler.sample_last_interior_counts(entrance, random);
        });
        real factor_setup = median_seconds([&](idx) {
            factor_sampler sampler(LU, w);
            last_count[0] += sampler.size() == 0;
        });
        real factor_propagation = median_seconds([&](idx repeat) {
            num::rng random(300 + static_cast<unsigned>(repeat));
            last_count = cached_sampler.sample_last_interior_counts(entrance, random);
        });
        if constexpr (num::has_blas) {
            blas_seconds.push_back(median_seconds([&](idx repeat) {
                num::rng random(400 + static_cast<unsigned>(repeat));
                auto fresh_rows =
                    benchmarks::external_blas_transpose_solve(LU, problem.right_hand_sides);
                last_count = sample_standard(fresh_rows, w, problem, entrance, random);
            }));
        }

        entrance_values.push_back(static_cast<real>(occupied));
        standard_seconds.push_back(standard);
        standard_solve_seconds.push_back(standard_solve);
        standard_draw_seconds.push_back(standard_draw);
        factor_seconds.push_back(factor);
        factor_setup_seconds.push_back(factor_setup);
        factor_propagation_seconds.push_back(factor_propagation);
        standard_complete_seconds.push_back(construction_seconds + factorization_seconds +
                                            standard);
        factor_complete_seconds.push_back(construction_seconds + factorization_seconds + factor);
    }

    array<idx> entrance = entrance_population(D, ensemble, reference_population);
    num::vec<real> reference = exact_population_law(LU, w, entrance, reference_population);
    factor_sampler sampler(LU, w);
    num::rng random(500);
    real error = total_variation(sampler.sample_last_interior_counts(entrance, random), reference,
                                 reference_population);

    if (error > 0.01)
        throw std::runtime_error("LU sampling failed its distribution check");

    omp_set_dynamic(0);
    const int maximum_threads =
        std::min(omp_get_max_threads(), config.value("max_threads", omp_get_max_threads()));
    omp_set_num_threads(1);
    array<real> walker_values, shared_per_walker;
    sweep_settings end_to_end{.capacity = 120,
                              .depth = 0,
                              .negligible_rate = 1e-6,
                              .regime = regime::block,
                              .sampling = boundary_sampling::lu,
                              .seed = 900,
                              .sweep_limit = config.value<idx>("factor_sweeps", 12)};
    const auto initial = oregonator_initial_state();
    array<state<3>> initial_subnetwork;
    const array<std::pair<state<3>, real>> initial_entrances{{initial, 1.0}};
    grow(rates, initial_subnetwork, initial_entrances, static_cast<int>(end_to_end.capacity),
         end_to_end.capacity, end_to_end.negligible_rate);
    if (initial_subnetwork.size() < end_to_end.capacity)
        throw std::runtime_error("initial subnetwork did not reach capacity");
    initial_subnetwork.resize(end_to_end.capacity);

    idx maximum_walkers = config.value("factor_max_walkers", 4096);
    for (std::size_t count : powers_of_two(1, maximum_walkers)) {
        idx walkers = static_cast<idx>(count);
        real shared = median_seconds(
            [&](idx repeat) {
                auto settings = end_to_end;
                settings.seed += static_cast<unsigned>(repeat * walkers);
                auto result = subsweep_walkers(rates, initial, walkers,
                                               std::numeric_limits<real>::infinity(),
                                               initial_subnetwork, settings);
                idx completed = 0;
                for (const auto &trajectory : result.trajectories)
                    completed += trajectory.sweeps();
                last_count.assign(1, completed);
            },
            config.value("factor_repeats", 15));

        walker_values.push_back(static_cast<real>(walkers));
        shared_per_walker.push_back(shared / static_cast<real>(walkers));
    }

    array<idx> occupied;
    for (idx i = 0; i < entrance.size(); ++i)
        if (entrance[i] > 0)
            occupied.push_back(i);
    num::mat<real> E(D.size(), occupied.size(), 0.0);
    for (idx k = 0; k < occupied.size(); ++k)
        E(occupied[k], k) = 1.0;

    array<real> thread_values, factor_speedup, solve_speedup;
    array<real> parallel_factor_seconds, parallel_solve_seconds;
    for (int threads = 1; threads <= maximum_threads; threads *= 2) {
        omp_set_num_threads(threads);
        parallel_factor_seconds.push_back(median_seconds([&](idx) {
            auto fresh = num::lu(D.matrix(), num::no_pivot);
            (void)fresh;
        }));
        parallel_solve_seconds.push_back(median_seconds([&](idx) {
            auto rows = num::solve(num::transpose(LU), E);
            (void)rows;
        }));
        thread_values.push_back(threads);
    }
    for (idx i = 0; i < thread_values.size(); ++i) {
        factor_speedup.push_back(parallel_factor_seconds.front() / parallel_factor_seconds[i]);
        solve_speedup.push_back(parallel_solve_seconds.front() / parallel_solve_seconds[i]);
    }

    auto run_metadata = benchmarks::metadata();
    run_metadata["subnetwork_states"] = D.size();
    run_metadata["reference_population"] = reference_population;
    run_metadata["entrance_trajectories"] = maximum_trajectories;
    run_metadata["timing_repeats"] = config.value("factor_repeats", 3);
    run_metadata["internal_kernel"] = "parallel no-pivot LU and multi-RHS triangular solve";
    run_metadata["external_alternative"] = "CBLAS triangular solve";

    num::io::write_json({{"metadata", run_metadata},
                         {"entrance_states", entrance_values},
                         {"standard_seconds", standard_seconds},
                         {"standard_solve_seconds", standard_solve_seconds},
                         {"standard_draw_seconds", standard_draw_seconds},
                         {"external_blas_seconds", blas_seconds},
                         {"lu_seconds", factor_seconds},
                         {"lu_setup_seconds", factor_setup_seconds},
                         {"lu_propagation_seconds", factor_propagation_seconds},
                         {"standard_complete_seconds", standard_complete_seconds},
                         {"lu_complete_seconds", factor_complete_seconds},
                         {"threads", thread_values},
                         {"factor_speedup", factor_speedup},
                         {"solve_speedup", solve_speedup},
                         {"walkers", walker_values},
                         {"shared_end_to_end_seconds_per_walker", shared_per_walker}},
                        "factor_sampling.json");
}
