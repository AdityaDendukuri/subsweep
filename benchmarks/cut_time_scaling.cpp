#include "benchmark_metadata.hpp"
#include "io/json.hpp"
#include "paper_figs/common/laplacian.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <omp.h>
#include <subsweep.hpp>
#include <utility>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx probes = 80;
constexpr idx lanczos_steps = 32;
constexpr real lanczos_tolerance = 1e-2;
constexpr idx random_seed = 7;
idx timing_repeats = 3;

template <class Function>
real median_seconds(Function &&function) {
    array<real> times;
    for (idx repeat = 0; repeat < timing_repeats; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        function();
        const auto stop = std::chrono::steady_clock::now();
        const real elapsed_seconds = std::chrono::duration<real>(stop - start).count();
        times.push_back(elapsed_seconds);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

real compute_slope(const array<real> &n, const array<real> &seconds) {
    real mean_log_n = 0.0;
    real mean_log_seconds = 0.0;
    for (idx i = 0; i < n.size(); ++i) {
        mean_log_n += std::log(n[i]);
        mean_log_seconds += std::log(seconds[i]);
    }
    mean_log_n /= static_cast<real>(n.size());
    mean_log_seconds /= static_cast<real>(n.size());
    real covariance = 0.0;
    real variance = 0.0;
    for (idx i = 0; i < n.size(); ++i) {
        const real centered_n = std::log(n[i]) - mean_log_n;
        covariance += centered_n * (std::log(seconds[i]) - mean_log_seconds);
        variance += centered_n * centered_n;
    }
    return covariance / variance;
}

struct update_case {
    num::spmat base;
    num::spmat current;
    num::vec<real> base_h;
    num::vec<real> current_h;
    num::vec<real> rho;
    array<idx> changed;
    idx entrances = 0;
};

array<update_case> realized_updates(const laplacian_chain &rates,
                                    const array<state<1>> &initial_subnetwork,
                                    const state<1> &initial, const laplacian_problem &problem,
                                    idx walkers, idx repeats, idx sweeps, unsigned seed) {
    array<update_case> cases;
    for (idx repeat = 0; repeat < repeats; ++repeat) {
        sweep_settings settings{.capacity = initial_subnetwork.size(),
                                .depth = 1,
                                .regime = regime::sparse,
                                .seed = seed + static_cast<unsigned>(repeat),
                                .sweep_limit = sweeps,
                                .keep_subnetworks = true};
        auto sequence =
            subsweep_walkers(rates, initial, walkers, 1e200, initial_subnetwork, settings);
        for (idx sweep = 1; sweep < sequence.R.size(); ++sweep) {
            const auto &before = sequence.global_state[sweep - 1];
            const auto &after = sequence.global_state[sweep];
            if (before.size() != after.size())
                continue;

            update_case sample{sequence.R[sweep - 1],
                               sequence.R[sweep],
                               num::vec<real>(after.size(), 0.0),
                               num::vec<real>(after.size(), 0.0),
                               num::vec<real>(after.size(), 0.0),
                               {},
                               0};
            for (idx row = 0; row < after.size(); ++row) {
                const idx old_state = static_cast<idx>(sequence.states[before[row]][0]);
                const idx new_state = static_cast<idx>(sequence.states[after[row]][0]);
                sample.base_h[row] = problem.h[old_state];
                sample.current_h[row] = problem.h[new_state];
                if (before[row] != after[row])
                    sample.changed.push_back(row);
            }
            for (const auto &trajectory : sequence.trajectories) {
                for (idx step = 0; step < trajectory.subnetwork.size(); ++step) {
                    if (trajectory.subnetwork[step] == sweep) {
                        sample.rho[trajectory.i[step]] += 1.0;
                        ++sample.entrances;
                        break;
                    }
                }
            }
            if (sample.entrances == 0 || sample.changed.empty())
                continue;
            for (real &value : sample.rho)
                value /= static_cast<real>(sample.entrances);
            cases.push_back(std::move(sample));
        }
    }
    return cases;
}

struct timing_summary {
    real mean = 0.0;
    real deviation = 0.0;
    real changed = 0.0;
    real entrances = 0.0;
};

std::pair<num::mat<real>, num::mat<real>> thin_qr(const num::mat<real> &A) {
    const idx rows = A.rows(), columns = A.cols();
    num::mat<real> Q(rows, columns, 0.0), R(columns, columns, 0.0);
    idx rank = 0;
    num::vec<real> column(rows, 0.0);
    for (idx j = 0; j < columns; ++j) {
        real original_norm = 0.0;
        for (idx i = 0; i < rows; ++i) {
            column[i] = A(i, j);
            original_norm += column[i] * column[i];
        }
        original_norm = std::sqrt(original_norm);
        for (idx pass = 0; pass < 2; ++pass) {
            for (idx q = 0; q < rank; ++q) {
                real coefficient = 0.0;
                for (idx i = 0; i < rows; ++i)
                    coefficient += Q(i, q) * column[i];
                R(q, j) += coefficient;
                for (idx i = 0; i < rows; ++i)
                    column[i] -= coefficient * Q(i, q);
            }
        }
        real norm = 0.0;
        for (real value : column)
            norm += value * value;
        norm = std::sqrt(norm);
        if (norm <= 64.0 * std::numeric_limits<real>::epsilon() * std::max(real(1), original_norm))
            continue;
        R(rank, j) = norm;
        for (idx i = 0; i < rows; ++i)
            Q(i, rank) = column[i] / norm;
        ++rank;
    }
    return {std::move(Q), std::move(R)};
}

[[nodiscard]] num::vec<real>
symmetric_woodbury_scores(const num::cholesky_result &base, view<const real> base_inverse_diagonal,
                          const num::mat<real> &base_matrix, const num::mat<real> &current_matrix,
                          view<const idx> changed, view<const real> rho,
                          view<const real> current_h) {
    using namespace num::ops;
    const idx n = base_matrix.rows();
    const idx k = changed.size();
    num::mat<real> U(n, 2 * k, 0.0);
    num::mat<real> core(2 * k, 2 * k, 0.0);
    for (idx a = 0; a < k; ++a) {
        const idx slot = changed[a];
        U(slot, a) = 1.0;
        core(a, k + a) = 1.0;
        core(k + a, a) = 1.0;
        for (idx i = 0; i < n; ++i)
            U(i, k + a) = current_matrix(i, slot) - base_matrix(i, slot);
        for (idx b = 0; b < k; ++b) {
            core(a, b) =
                base_matrix(changed[a], changed[b]) - current_matrix(changed[a], changed[b]);
        }
    }

    auto [Q, R] = thin_qr(U);
    const num::mat<real> compressed = R * core * transpose(R);
    const num::woodbury_solver correction(base, num::low_rank_update{Q * compressed, std::move(Q)});
    const num::vec<real> diagonal = correction.inverse_diagonal(base_inverse_diagonal);

    num::vec<real> transpose_rhs(n, 0.0), forward_rhs(n, 0.0);
    for (idx i = 0; i < n; ++i) {
        transpose_rhs[i] = rho[i] / current_h[i];
        forward_rhs[i] = current_h[i];
    }
    num::vec<real> u = num::solve(correction, transpose_rhs);
    num::vec<real> Z1 = num::solve(correction, forward_rhs);
    for (idx i = 0; i < n; ++i) {
        u[i] *= current_h[i];
        Z1[i] /= current_h[i];
    }
    return cut_time_scores(u, Z1, diagonal);
}

timing_summary time_dense_updates(const array<update_case> &cases, bool woodbury) {
    array<real> seconds;
    timing_summary summary;
    bool validated = false;
    for (const update_case &sample : cases) {
        if (woodbury) {
            num::vec<real> inverse_base_h(sample.base_h.size(), 0.0);
            for (idx i = 0; i < inverse_base_h.size(); ++i)
                inverse_base_h[i] = 1.0 / sample.base_h[i];
            const num::spmat base_symmetric =
                num::sparse_diagonal_similarity(sample.base, inverse_base_h);
            const num::mat<real> base_matrix = num::dense(base_symmetric);
            const auto base = num::cholesky(num::assume_spd(base_matrix));
            const num::vec<real> base_diagonal = num::inverse_diagonal(base, sample.base.n_rows());
            const auto start = std::chrono::steady_clock::now();
            num::vec<real> inverse_current_h(sample.current_h.size(), 0.0);
            for (idx i = 0; i < inverse_current_h.size(); ++i)
                inverse_current_h[i] = 1.0 / sample.current_h[i];
            const num::spmat current_symmetric =
                num::sparse_diagonal_similarity(sample.current, inverse_current_h);
            const auto scores = symmetric_woodbury_scores(
                base, base_diagonal, base_matrix, num::dense(current_symmetric), sample.changed,
                sample.rho, sample.current_h);
            const auto stop = std::chrono::steady_clock::now();
            seconds.push_back(std::chrono::duration<real>(stop - start).count());
            if (!validated && sample.rho.size() <= 400) {
                const auto fresh = num::cholesky(sample.current, sample.current_h);
                const auto expected =
                    cut_time_scores(num::solve(num::transpose(fresh), sample.rho),
                                    num::solve(fresh, num::vec<real>(sample.rho.size(), 1.0)),
                                    num::inverse_diagonal(fresh, sample.current.n_rows()));
                real relative_error = 0.0;
                for (idx i = 0; i < expected.size(); ++i)
                    relative_error =
                        std::max(relative_error, std::abs(scores[i] - expected[i]) /
                                                     std::max(real(1), std::abs(expected[i])));
                if (!(relative_error < 1e-7))
                    throw std::runtime_error("symmetric Woodbury cut-time validation failed");
                validated = true;
            }
            (void)scores;
        } else {
            const auto start = std::chrono::steady_clock::now();
            const auto factor = num::cholesky(sample.current, sample.current_h);
            const num::vec<real> diagonal = num::inverse_diagonal(factor, sample.current.n_rows());
            const auto scores = cut_time_scores(
                num::solve(num::transpose(factor), sample.rho),
                num::solve(factor, num::vec<real>(sample.rho.size(), 1.0)), diagonal);
            const auto stop = std::chrono::steady_clock::now();
            seconds.push_back(std::chrono::duration<real>(stop - start).count());
            (void)scores;
        }
        summary.changed += static_cast<real>(sample.changed.size());
        summary.entrances += static_cast<real>(sample.entrances);
    }
    if (seconds.empty())
        throw std::runtime_error("dense update benchmark produced no changed subnetworks");
    for (real value : seconds)
        summary.mean += value;
    summary.mean /= static_cast<real>(seconds.size());
    summary.changed /= static_cast<real>(seconds.size());
    summary.entrances /= static_cast<real>(seconds.size());
    if (seconds.size() > 1) {
        for (real value : seconds)
            summary.deviation += (value - summary.mean) * (value - summary.mean);
        summary.deviation = std::sqrt(summary.deviation / static_cast<real>(seconds.size() - 1));
    }
    return summary;
}

struct simulation_summary {
    real seconds = 0.0;
    real reuse_fraction = 0.0;
};

simulation_summary full_simulation(const laplacian_chain &rates,
                                   const array<state<1>> &initial_subnetwork,
                                   const state<1> &initial, idx walkers, idx sweeps, regime solver,
                                   shedding_rule shedding, bool reuse, int threads, idx repeats,
                                   unsigned seed) {
    array<real> seconds;
    idx reused = 0;
    idx eligible = 0;
    omp_set_num_threads(threads);
    for (idx repeat = 0; repeat < repeats; ++repeat) {
        sweep_settings settings{.capacity = initial_subnetwork.size(),
                                .depth = 1,
                                .regime = solver,
                                .shedding = shedding,
                                .seed = seed + static_cast<unsigned>(repeat),
                                .shedding_probes = probes,
                                .shedding_lanczos_steps = lanczos_steps,
                                .shedding_tolerance = lanczos_tolerance,
                                .sweep_limit = sweeps,
                                .reuse_factor = reuse};
        const auto start = std::chrono::steady_clock::now();
        array<walker_sweep_profile> profile;
        const auto result = subsweep_walkers(rates, initial, walkers, 1e200, initial_subnetwork,
                                             settings, &profile);
        const auto stop = std::chrono::steady_clock::now();
        if (result.trajectories.empty() || result.trajectories.front().sweeps() != sweeps)
            throw std::runtime_error("full simulation did not complete the requested sweeps");
        seconds.push_back(std::chrono::duration<real>(stop - start).count());
        for (idx sweep = 1; sweep < profile.size(); ++sweep) {
            reused += profile[sweep].factor_reused ? 1 : 0;
            ++eligible;
        }
    }
    std::ranges::sort(seconds);
    return {seconds[seconds.size() / 2],
            eligible ? static_cast<real>(reused) / static_cast<real>(eligible) : 0.0};
}

} // namespace

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    timing_repeats = config.value("repeats", 3);
    num::debug::set_level(num::debug::diagnostic_level::basic);
    laplacian_problem problem =
        load_laplacian(config.value("laplacian_file", "laplacians/cs-medium.json"));
    laplacian_chain rates{problem.laplacian, problem.h};
    constexpr idx basin = 0;
    const int parallel_threads =
        std::min(omp_get_max_threads(), config.value("max_threads", omp_get_max_threads()));
    auto sizes = config.value("cut_time_states",
                              array<std::size_t>{512, 729, 1000, 1331, 1728, 2197, 2744, 3375, 4000,
                                                 5000, 6000, 7500, 9000, 10000});
    idx dense_cutoff = config.value("dense_cutoff", 2744);
    idx walkers = config.value("walkers", 1);
    idx walker_repeats = config.value("walker_repeats", 3);
    idx walker_sweeps = config.value("walker_sweeps", 6);
    idx simulation_repeats = config.value("simulation_repeats", 1);

    array<real> n_values, dense_n_values;
    array<real> dense_rebuild_times, dense_rebuild_errors;
    array<real> woodbury_one_times, woodbury_one_errors;
    array<real> woodbury_walker_times, woodbury_walker_errors;
    array<real> one_walker_changed_state_means, walker_changed_state_means;
    array<real> one_walker_entrance_means, walker_entrance_means;
    array<real> sparse_serial_times, sparse_parallel_times;
    array<real> simulation_dense_rebuild_times, simulation_woodbury_one_times;
    array<real> simulation_woodbury_walker_times, simulation_sparse_serial_times;
    array<real> simulation_sparse_parallel_times;
    array<real> simulation_woodbury_one_reuse, simulation_woodbury_walker_reuse;
    for (std::size_t size : sizes) {
        auto neighborhood = laplacian_neighborhood(problem, problem.starts[basin], size + 1);
        if (neighborhood.size() <= size)
            break;
        array<state<1>> states;
        for (idx i = 0; i < size; ++i)
            states.push_back(state<1>{static_cast<int>(neighborhood[i])});
        idx n = states.size();
        if (n == problem.laplacian.n_rows())
            break;
        if (!n_values.empty() && static_cast<idx>(n_values.back()) == n)
            break;
        auto D = make_subnetwork(rates, states);

        num::vec<real> rho(n, 0.0);
        rho[*D.find(state<1>{static_cast<int>(problem.starts[basin])})] = 1.0;
        num::vec<real> symmetrizer(n);
        for (idx i = 0; i < n; ++i)
            symmetrizer[i] = problem.h[static_cast<idx>(D.states()[i][0])];

        num::vec<real> estimated_scores;
        auto sparse_scores = [&] {
            estimated_scores = approximate_cut_time_scores(D, rho, symmetrizer,
                                                           {.preconditioner = num::ac2,
                                                            .probes = probes,
                                                            .lanczos_steps = lanczos_steps,
                                                            .tolerance = lanczos_tolerance,
                                                            .seed = random_seed});
        };
        omp_set_num_threads(1);
        real sparse_serial_seconds = median_seconds(sparse_scores);
        omp_set_num_threads(parallel_threads);
        real sparse_parallel_seconds = median_seconds(sparse_scores);

        if (n <= dense_cutoff) {
            const state<1> initial{static_cast<int>(problem.starts[basin])};
            const auto one_cases = realized_updates(rates, states, initial, problem, 1,
                                                    walker_repeats, walker_sweeps, random_seed + n);
            const auto walker_cases =
                realized_updates(rates, states, initial, problem, walkers, walker_repeats,
                                 walker_sweeps, random_seed + 1000 + n);
            const timing_summary one = time_dense_updates(one_cases, true);
            const timing_summary population = time_dense_updates(walker_cases, true);
            const timing_summary rebuild = time_dense_updates(walker_cases, false);
            dense_n_values.push_back(static_cast<real>(n));
            dense_rebuild_times.push_back(rebuild.mean);
            dense_rebuild_errors.push_back(rebuild.deviation);
            woodbury_one_times.push_back(one.mean);
            woodbury_one_errors.push_back(one.deviation);
            woodbury_walker_times.push_back(population.mean);
            woodbury_walker_errors.push_back(population.deviation);
            one_walker_changed_state_means.push_back(one.changed);
            walker_changed_state_means.push_back(population.changed);
            one_walker_entrance_means.push_back(one.entrances);
            walker_entrance_means.push_back(population.entrances);
            simulation_dense_rebuild_times.push_back(
                full_simulation(rates, states, initial, walkers, walker_sweeps, regime::dense,
                                shedding_rule::exact, false, 1, simulation_repeats,
                                random_seed + 2000 + n)
                    .seconds);
            const auto woodbury_one = full_simulation(rates, states, initial, 1, walker_sweeps,
                                                      regime::dense, shedding_rule::exact, true, 1,
                                                      simulation_repeats, random_seed + 3000 + n);
            simulation_woodbury_one_times.push_back(woodbury_one.seconds);
            simulation_woodbury_one_reuse.push_back(woodbury_one.reuse_fraction);
            const auto woodbury_walkers = full_simulation(
                rates, states, initial, walkers, walker_sweeps, regime::dense, shedding_rule::exact,
                true, 1, simulation_repeats, random_seed + 4000 + n);
            simulation_woodbury_walker_times.push_back(woodbury_walkers.seconds);
            simulation_woodbury_walker_reuse.push_back(woodbury_walkers.reuse_fraction);
        }

        const state<1> initial{static_cast<int>(problem.starts[basin])};
        simulation_sparse_serial_times.push_back(
            full_simulation(rates, states, initial, walkers, walker_sweeps, regime::sparse,
                            shedding_rule::randomized, false, 1, simulation_repeats,
                            random_seed + 5000 + n)
                .seconds);
        simulation_sparse_parallel_times.push_back(
            full_simulation(rates, states, initial, walkers, walker_sweeps, regime::sparse,
                            shedding_rule::randomized, false, parallel_threads, simulation_repeats,
                            random_seed + 6000 + n)
                .seconds);

        n_values.push_back(static_cast<real>(n));
        sparse_serial_times.push_back(sparse_serial_seconds);
        sparse_parallel_times.push_back(sparse_parallel_seconds);
    }
    if (n_values.size() > 1) {
        num::io::write_json(
            {{"metadata", benchmarks::metadata()},
             {"states", n_values},
             {"dense_states", dense_n_values},
             {"dense_rebuild_seconds", dense_rebuild_times},
             {"dense_rebuild_error", dense_rebuild_errors},
             {"woodbury_one_seconds", woodbury_one_times},
             {"woodbury_one_error", woodbury_one_errors},
             {"woodbury_walker_seconds", woodbury_walker_times},
             {"woodbury_walker_error", woodbury_walker_errors},
             {"walkers", walkers},
             {"walker_repeats", walker_repeats},
             {"walker_sweeps", walker_sweeps},
             {"walker_entrance_mean", walker_entrance_means},
             {"one_walker_entrance_mean", one_walker_entrance_means},
             {"walker_changed_state_mean", walker_changed_state_means},
             {"one_walker_changed_state_mean", one_walker_changed_state_means},
             {"sparse_serial_seconds", sparse_serial_times},
             {"sparse_parallel_seconds", sparse_parallel_times},
             {"simulation_dense_rebuild_seconds", simulation_dense_rebuild_times},
             {"simulation_woodbury_one_seconds", simulation_woodbury_one_times},
             {"simulation_woodbury_one_reuse", simulation_woodbury_one_reuse},
             {"simulation_woodbury_walker_seconds", simulation_woodbury_walker_times},
             {"simulation_woodbury_walker_reuse", simulation_woodbury_walker_reuse},
             {"simulation_sparse_serial_seconds", simulation_sparse_serial_times},
             {"simulation_sparse_parallel_seconds", simulation_sparse_parallel_times},
             {"simulation_sweeps", walker_sweeps},
             {"parallel_threads", parallel_threads},
             {"dense_rebuild_slope", compute_slope(dense_n_values, dense_rebuild_times)},
             {"woodbury_one_slope", compute_slope(dense_n_values, woodbury_one_times)},
             {"woodbury_walker_slope", compute_slope(dense_n_values, woodbury_walker_times)},
             {"sparse_serial_slope", compute_slope(n_values, sparse_serial_times)},
             {"sparse_parallel_slope", compute_slope(n_values, sparse_parallel_times)},
             {"simulation_dense_rebuild_slope",
              compute_slope(dense_n_values, simulation_dense_rebuild_times)},
             {"simulation_woodbury_one_slope",
              compute_slope(dense_n_values, simulation_woodbury_one_times)},
             {"simulation_woodbury_walker_slope",
              compute_slope(dense_n_values, simulation_woodbury_walker_times)},
             {"simulation_sparse_serial_slope",
              compute_slope(n_values, simulation_sparse_serial_times)},
             {"simulation_sparse_parallel_slope",
              compute_slope(n_values, simulation_sparse_parallel_times)}},
            "committor_cut_time_scaling.json");
    }
}
