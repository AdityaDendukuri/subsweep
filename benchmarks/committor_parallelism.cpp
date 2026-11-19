#include "benchmark_metadata.hpp"
#include "io/json.hpp"
#include "paper_figs/common/laplacian.hpp"
#include "subsweep/laplace.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numerics.hpp>
#include <omp.h>
#include <stdexcept>

using num::array;
using num::idx;
using num::real;
using namespace subsweep;
using namespace subsweep::examples;

namespace {

real sink = 0.0;
idx timing_repeats = 7;

template <class Function>
real median_seconds(Function &&function) {
    array<real> times;
    for (idx repeat = 0; repeat < timing_repeats; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        const real checksum = function();
        const real seconds =
            std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count();
        times.push_back(seconds);
        sink += checksum;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

array<int> thread_counts(int maximum) {
    array<int> threads{1};
    for (int count = 2; count <= maximum; count *= 2)
        threads.push_back(count);
    return threads;
}

} // namespace

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    timing_repeats = config.value("parallel_repeats", 3);
    num::debug::set_level(num::debug::diagnostic_level::basic);
    omp_set_dynamic(0);
    int active_threads = 1;
#pragma omp parallel
#pragma omp single
    active_threads = omp_get_num_threads();
    std::cout << "OpenMP maximum: " << omp_get_max_threads() << ", active team: " << active_threads
              << '\n';
    const int maximum_threads =
        std::min(omp_get_max_threads(), config.value("max_threads", omp_get_max_threads()));
    const array<int> threads = thread_counts(maximum_threads);
    array<real> thread_values, probe_seconds, talbot_seconds;

    laplacian_problem problem =
        load_laplacian(config.value("laplacian_file", "laplacians/cs-medium.json"));
    constexpr idx basin = 0;
    const idx capacity = config.value("committor_states", 4000);

    laplacian_chain rates{problem.laplacian, problem.h};
    array<state<1>> states;
    for (idx i : laplacian_neighborhood(problem, problem.starts[basin], capacity))
        states.push_back(state<1>{static_cast<int>(i)});
    if (states.size() == problem.laplacian.n_rows())
        throw std::invalid_argument("committor_states must define a proper subnetwork");
    auto D = make_subnetwork(rates, std::move(states));

    num::vec<real> h(D.size(), 0.0);
    const idx initial_row = *D.find(state<1>{static_cast<int>(problem.starts[basin])});
    for (idx i = 0; i < D.size(); ++i)
        h[i] = problem.h[static_cast<idx>(D.states()[i][0])];

    const num::inverse_diagonal_options inverse_options{
        .preconditioner = num::ac2,
        .probes = static_cast<idx>(config.value("parallel_probes", 256)),
        .lanczos_steps = 32,
        .tolerance = 1e-2,
        .seed = 29,
    };
    num::vec<real> inverse_scale(D.size(), 0.0);
    for (idx j = 0; j < D.size(); ++j)
        inverse_scale[j] = 1.0 / h[j];
    const num::spmat symmetric = num::sparse_diagonal_similarity(D.matrix(), inverse_scale);
    const num::spmat grounded = num::sparse_congruence(symmetric, h);
    const auto approximate = num::grounded_approxchol_factor(
        grounded, inverse_options.preconditioner, inverse_options.seed ^ 0x9e3779b9U);
    const idx talbot_times = config.value("parallel_talbot_times", 16);
    array<array<num::contour_node>> contours;
    for (real exponent : num::linspace(-12.0, -5.0, talbot_times))
        contours.push_back(num::real_talbot_contour(std::pow(10.0, exponent), 14));
    const array<sweep_transform> transforms{{.R = D.matrix()}};

    for (int count : threads) {
        omp_set_num_threads(count);
        const real probe_time = median_seconds([&] {
            auto diagonal = num::inverse_diagonal(D.matrix(), h, approximate, inverse_options);
            return diagonal[diagonal.size() / 2];
        });
        const real talbot_time = median_seconds([&] {
            auto density = inverse_laplace_batch(transforms, initial_row, contours);
            return density.back().front()[density.back().front().size() / 2];
        });
        thread_values.push_back(count);
        probe_seconds.push_back(probe_time);
        talbot_seconds.push_back(talbot_time);
    }

    num::io::write_json({{"metadata", benchmarks::metadata()},
                         {"threads", thread_values},
                         {"probe_seconds", probe_seconds},
                         {"talbot_seconds", talbot_seconds},
                         {"probes", inverse_options.probes},
                         {"talbot_times", talbot_times},
                         {"timing", "wall seconds with a retained AC2 factor"}},
                        "committor_parallel_runtime.json");

    return sink == -1.0;
}
