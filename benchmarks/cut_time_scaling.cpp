#include "benchmark_metadata.hpp"
#include "io/json.hpp"
#include "paper_figs/common/laplacian.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <omp.h>
#include <subsweep.hpp>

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
    idx maximum_dense_states = config.value("dense_cutoff", 2744);
    idx walkers = config.value("walkers", 1);

    array<real> n_values, dense_n_values;
    array<real> dense_rebuild_times, dense_update_times;
    array<real> sparse_serial_times, sparse_parallel_times;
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
        auto D = make_subnetwork(rates, std::move(states));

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

        num::vec<real> exact_scores;
        if (n <= maximum_dense_states) {
            real dense_rebuild_seconds = median_seconds([&] {
                auto factor = num::cholesky(D.matrix(), symmetrizer);
                exact_scores =
                    exact_cut_time_scores(D, rho, factor, num::inverse_diagonal(factor, n));
            });

            array<idx> no_changes;
            dense_inverse previous(D.dense_matrix(), symmetrizer, nullptr, no_changes);
            array<state<1>> next_states;
            for (idx i = 0; i + 1 < n; ++i)
                next_states.push_back(D.states()[i]);
            next_states.push_back(state<1>{static_cast<int>(neighborhood[size])});
            update_subnetwork(D, std::move(next_states), rates);
            if (D.changed().size() != 1)
                throw std::runtime_error("dense update benchmark must replace one state");

            rho = num::vec<real>(n, 0.0);
            rho[*D.find(state<1>{static_cast<int>(problem.starts[basin])})] = 1.0;
            for (idx i = 0; i < n; ++i)
                symmetrizer[i] = problem.h[static_cast<idx>(D.states()[i][0])];

            const idx entrances = std::min(walkers, n);
            num::mat<real> entrance_rhs(n, entrances, 0.0);
            for (idx k = 0; k < entrances; ++k) {
                const idx row = entrances == 1 ? 0 : k * (n - 1) / (entrances - 1);
                entrance_rhs(row, k) = 1.0;
            }

            num::mat<real> entrance_occupations;
            real dense_update_seconds = median_seconds([&] {
                dense_inverse updated(D.dense_matrix(), symmetrizer, &previous, D.changed());
                if (!updated.reused())
                    throw std::runtime_error("dense update benchmark rebuilt the inverse");
                num::vec<real> inverse_diagonal(n);
                for (idx i = 0; i < n; ++i)
                    inverse_diagonal[i] = updated.matrix()(i, i);
                exact_scores = exact_cut_time_scores(D, rho, updated, inverse_diagonal);
                entrance_occupations = num::solve(num::transpose(updated), entrance_rhs);
            });
            dense_n_values.push_back(static_cast<real>(n));
            dense_rebuild_times.push_back(dense_rebuild_seconds);
            dense_update_times.push_back(dense_update_seconds);
        }

        n_values.push_back(static_cast<real>(n));
        sparse_serial_times.push_back(sparse_serial_seconds);
        sparse_parallel_times.push_back(sparse_parallel_seconds);
    }
    if (n_values.size() > 1) {
        num::io::write_json(
            {{"metadata", benchmarks::metadata()},
             {"states", n_values},
             {"dense_states", dense_n_values},
             {"dense_seconds", dense_rebuild_times},
             {"dense_update_seconds", dense_update_times},
             {"walkers", walkers},
             {"sparse_serial_seconds", sparse_serial_times},
             {"sparse_parallel_seconds", sparse_parallel_times},
             {"parallel_threads", parallel_threads},
             {"dense_slope", compute_slope(dense_n_values, dense_rebuild_times)},
             {"dense_update_slope", compute_slope(dense_n_values, dense_update_times)},
             {"sparse_serial_slope", compute_slope(n_values, sparse_serial_times)},
             {"sparse_parallel_slope", compute_slope(n_values, sparse_parallel_times)}},
            "committor_cut_time_scaling.json");
    }
}
