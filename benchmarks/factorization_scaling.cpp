#include "benchmark_metadata.hpp"
#include "io/json.hpp"
#include "paper_figs/common/models.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

idx timing_repeats = 3;

template <class Function>
real median_seconds(Function &&function) {
    array<real> seconds;
    for (idx repeat = 0; repeat < timing_repeats; ++repeat) {
        auto start = std::chrono::steady_clock::now();
        function();
        seconds.push_back(
            std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count());
    }
    std::ranges::sort(seconds);
    return seconds[seconds.size() / 2];
}

real asymptotic_slope(const array<real> &states, const array<real> &seconds) {
    if (states.size() != seconds.size() || states.size() < 2)
        throw std::invalid_argument("factorization slope requires at least two timings");
    const real threshold = states.back() / 4.0;
    array<real> slopes;
    for (idx i = 0; i < states.size(); ++i) {
        if (states[i] < threshold)
            continue;
        for (idx j = i + 1; j < states.size(); ++j) {
            slopes.push_back(std::log(seconds[j] / seconds[i]) / std::log(states[j] / states[i]));
        }
    }
    if (slopes.empty())
        throw std::invalid_argument("factorization slope range contains fewer than two sizes");
    std::sort(slopes.begin(), slopes.end());
    return slopes[slopes.size() / 2];
}

array<state<3>> select_states(const decltype(oregonator()) &rates, idx capacity) {
    array<state<3>> result;
    grow(rates, result, {{oregonator_initial, 1.0}}, 100, capacity, 0.0);
    if (result.size() < capacity)
        throw std::runtime_error("Oregonator enumeration did not reach the requested capacity");
    result.resize(capacity);
    return result;
}

} // namespace

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    timing_repeats = config.value("repeats", 3);
    auto rates = oregonator();
    auto capacities =
        config.value("factorization_states", array<std::size_t>{100, 150, 220, 320, 460, 650, 900,
                                                                1200, 1600, 2200, 3000, 4000});
    array<real> states, dense_seconds, dense_solve_seconds, dense_total_seconds;
    array<real> block_seconds, block_solve_seconds, block_total_seconds;
    array<real> lapack_seconds, lapack_solve_seconds, lapack_total_seconds;
    real checksum = 0.0;

    for (std::size_t size : capacities) {
        idx capacity = static_cast<idx>(size);
        auto D = make_subnetwork(rates, select_states(rates, capacity));
        auto sparse_matrix = D.matrix();
        auto dense_matrix = D.dense_matrix();
        num::vec<real> entrance(D.size(), 0.0), ones(D.size(), 1.0);
        entrance[*D.find(oregonator_initial)] = 1.0;

        auto dense_factor = num::lu(dense_matrix, num::no_pivot);
        real dense_factor_time = median_seconds([&] {
            dense_factor = num::lu(dense_matrix, num::no_pivot);
            checksum += dense_factor.LU(0, 0);
        });
        real dense_solve_time = median_seconds([&] {
            checksum += num::solve(num::transpose(dense_factor), entrance)[0];
            checksum += num::solve(dense_factor, ones)[0];
        });

        auto block_factor = num::lu(sparse_matrix, num::blocks(D.levels()));
        real block_factor_time = median_seconds([&] {
            block_factor = num::lu(sparse_matrix, num::blocks(D.levels()));
            checksum += block_factor.diagonal.front().LU(0, 0);
        });
        real block_solve_time = median_seconds([&] {
            checksum += num::solve(num::transpose(block_factor), entrance)[0];
            checksum += num::solve(block_factor, ones)[0];
        });

        dense_seconds.push_back(dense_factor_time);
        dense_solve_seconds.push_back(dense_solve_time);
        dense_total_seconds.push_back(dense_factor_time + dense_solve_time);
        block_seconds.push_back(block_factor_time);
        block_solve_seconds.push_back(block_solve_time);
        block_total_seconds.push_back(block_factor_time + block_solve_time);

        if constexpr (num::has_lapack) {
            auto lapack_factor = num::lapack::lu(dense_matrix);
            real lapack_factor_time = median_seconds([&] {
                lapack_factor = num::lapack::lu(dense_matrix);
                checksum += lapack_factor.LU(0, 0);
            });
            real lapack_solve_time = median_seconds([&] {
                checksum += num::solve(num::transpose(lapack_factor), entrance)[0];
                checksum += num::solve(lapack_factor, ones)[0];
            });
            lapack_seconds.push_back(lapack_factor_time);
            lapack_solve_seconds.push_back(lapack_solve_time);
            lapack_total_seconds.push_back(lapack_factor_time + lapack_solve_time);
        }
        states.push_back(static_cast<real>(D.size()));
    }

    auto run_metadata = benchmarks::metadata();
    run_metadata["timing_repeats"] = timing_repeats;
    run_metadata["dense_internal"] = "parallel no-pivot blocked LU";
    run_metadata["dense_external"] = "pivoted LAPACK LU";
    run_metadata["block_internal"] = "block-tridiagonal LU";

    num::io::write_json(
        {{"metadata", run_metadata},
         {"states", states},
         {"dense_seconds", dense_seconds},
         {"dense_solve_seconds", dense_solve_seconds},
         {"dense_total_seconds", dense_total_seconds},
         {"block_seconds", block_seconds},
         {"block_solve_seconds", block_solve_seconds},
         {"block_total_seconds", block_total_seconds},
         {"lapack_seconds", lapack_seconds},
         {"lapack_solve_seconds", lapack_solve_seconds},
         {"lapack_total_seconds", lapack_total_seconds},
         {"dense_slope", asymptotic_slope(states, dense_seconds)},
         {"block_slope", asymptotic_slope(states, block_seconds)},
         {"lapack_slope", lapack_seconds.empty() ? 0.0 : asymptotic_slope(states, lapack_seconds)},
         {"slope_range", "largest quarter of tested state sizes"},
         {"slope_estimator", "median pairwise log slope"}},
        "factorization_scaling.json");
    return checksum == -1.0;
}
