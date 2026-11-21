#include "benchmark_metadata.hpp"
#include "io/json.hpp"
#include "paper_figs/common/models.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx sweep_count = 1000;
constexpr unsigned first_seed = 42;
volatile real sink = 0.0;

struct run_result {
    real seconds;
    real retained_prefix;
};

run_result run(idx capacity, bool reuse, unsigned seed) {
    auto rates = oregonator();
    sweep_settings settings{.capacity = capacity,
                            .depth = 1,
                            .negligible_rate = 1e-6,
                            .shed_by_level = true,
                            .seed = seed,
                            .sweep_limit = sweep_count};
    real retained_prefix = 0.0;
    idx reuse_count = 0;
    auto block_factor = [&](const auto &D, auto previous) {
        if (!reuse) {
            previous = nullptr;
        }
        auto factor = num::lu(D.matrix(), num::blocks(D.levels()), previous, D.changed());
        if (factor.reused()) {
            retained_prefix += static_cast<real>(factor.reused_blocks) / factor.factor.blocks();
            ++reuse_count;
        }
        return factor;
    };

    const auto start = std::chrono::steady_clock::now();
    auto score = [&](const auto &D, const auto &rho, const auto &u, const auto &Z) {
        return shedding_scores(rates, D, rho, u, Z, settings);
    };
    auto result = sweep_walkers(rates, oregonator_initial, 1, std::numeric_limits<real>::infinity(),
                                capacity_selection<state<3>>(rates, settings), block_factor, score,
                                sweep_count, seed);
    const real seconds =
        std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count();

    if (result.trajectories.front().sweeps() != sweep_count) {
        throw std::runtime_error("Oregonator walker did not complete every sweep");
    }
    sink += result.trajectories.front().times.back();
    return {seconds, reuse_count ? retained_prefix / reuse_count : 0.0};
}

struct timing {
    real fresh;
    real reuse;
    real speedup;
    real retained_prefix;
};

timing median(idx capacity) {
    std::array<real, 5> fresh, reuse, speedup, retained_prefix;
    for (idx repeat = 0; repeat < fresh.size(); ++repeat) {
        run_result fresh_run, reuse_run;
        if (repeat % 2 == 0) {
            fresh_run = run(capacity, false, first_seed + repeat);
            reuse_run = run(capacity, true, first_seed + repeat);
        } else {
            reuse_run = run(capacity, true, first_seed + repeat);
            fresh_run = run(capacity, false, first_seed + repeat);
        }
        fresh[repeat] = fresh_run.seconds;
        reuse[repeat] = reuse_run.seconds;
        speedup[repeat] = fresh[repeat] / reuse[repeat];
        retained_prefix[repeat] = reuse_run.retained_prefix;
    }
    std::ranges::sort(fresh);
    std::ranges::sort(reuse);
    std::ranges::sort(speedup);
    std::ranges::sort(retained_prefix);
    return {fresh[2], reuse[2], speedup[2], retained_prefix[2]};
}

} // namespace

int main() {
    array<real> capacity_values, fresh_time, reuse_time, retained_prefix, speedup;

    for (idx capacity = 60; capacity <= 900; capacity += 30) {
        const timing value = median(capacity);
        capacity_values.push_back(static_cast<real>(capacity));
        fresh_time.push_back(value.fresh);
        reuse_time.push_back(value.reuse);
        retained_prefix.push_back(value.retained_prefix);
        speedup.push_back(value.speedup);
    }

    num::io::json data{{"metadata", benchmarks::metadata()}, {"capacity", capacity_values},
                       {"fresh_seconds", fresh_time},        {"reuse_seconds", reuse_time},
                       {"retained_prefix", retained_prefix}, {"speedup", speedup}};
    num::io::write_json(data, "computational_scaling.json");

    return sink == -1.0 ? 1 : 0;
}
