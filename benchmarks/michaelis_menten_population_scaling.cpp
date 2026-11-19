#include "benchmark_metadata.hpp"
#include "io/json.hpp"
#include "paper_figs/common/models.hpp"
#include <chrono>
#include <cmath>
#include <numerics.hpp>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr int enzyme_total = 10;
constexpr real final_time = 10.0;
num::io::json config;

array<state<4>> reachable_states(int substrate_total) {
    array<state<4>> states;
    for (int complex = 0; complex <= enzyme_total; ++complex)
        for (int product = 0; product <= substrate_total - complex; ++product)
            states.push_back(
                {substrate_total - complex - product, enzyme_total - complex, complex, product});
    return states;
}

struct result {
    real seconds;
    real mean_product;
};

real ssa_seconds(const reaction_network<4> &rates, int substrate_total) {
    auto start = std::chrono::steady_clock::now();
    idx trajectories = config.value("trajectories", 1000);
    for (idx trajectory = 0; trajectory < trajectories; ++trajectory) {
        num::rng random(83 + static_cast<unsigned>(trajectory));
        state<4> x{substrate_total, enzyme_total, 0, 0};
        real time = 0.0;
        while (time < final_time && x[3] < substrate_total) {
            auto transitions = rates.transitions(x);
            array<real> weights;
            real total = 0.0;
            for (const auto &[destination, rate] : transitions) {
                weights.push_back(rate);
                total += rate;
            }
            time += std::exponential_distribution<real>(total)(random);
            if (time < final_time)
                x = transitions[num::sample_categorical(weights, random)].first;
        }
    }
    return std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count();
}

result full_fsp(const reaction_network<4> &rates, int substrate_total) {
    auto start = std::chrono::steady_clock::now();
    auto states = reachable_states(substrate_total);
    unordered_map<state<4>, idx> row;
    for (idx i = 0; i < states.size(); ++i)
        row.emplace(states[i], i);

    array<idx> rows, columns;
    array<real> values;
    real largest_rate = 0.0;
    for (idx i = 0; i < states.size(); ++i) {
        real total = 0.0;
        for (const auto &[destination, rate] : rates.transitions(states[i])) {
            rows.push_back(row.at(destination));
            columns.push_back(i);
            values.push_back(rate);
            total += rate;
        }
        rows.push_back(i);
        columns.push_back(i);
        values.push_back(-total);
        largest_rate = std::max(largest_rate, total);
    }

    num::spmat Q = num::spmat::from_triplets(states.size(), states.size(), rows, columns, values);
    num::vec<real> p(states.size(), 0.0);
    p[row.at(state<4>{substrate_total, enzyme_total, 0, 0})] = 1.0;
    int steps = static_cast<int>(std::ceil(final_time * largest_rate / 20.0));
    for (int step = 0; step < steps; ++step)
        p = num::expv(final_time / steps, Q, p, 30, 1e-11);
    num::clip_and_normalize_nonnegative(p);

    real mean = 0.0;
    for (idx i = 0; i < states.size(); ++i)
        mean += states[i][3] * p[i];
    return {std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count(), mean};
}

result subsweep_density(const reaction_network<4> &rates, int substrate_total) {
    auto start = std::chrono::steady_clock::now();
    state<4> initial{substrate_total, enzyme_total, 0, 0};
    sweep_settings settings{.capacity = 60,
                            .depth = 1,
                            .regime = regime::dense,
                            .walkers = config.value<idx>("max_walkers", 10000),
                            .negligible_mass = 1e-6};
    auto sequence = subsweep_population(rates, initial, config.value<idx>("sweeps", 50), settings);
    auto density = reconstruct_density(sequence, num::real_talbot_contour(final_time, 24));

    real mean = 0.0;
    for (idx i = 0; i < density.states.size(); ++i)
        mean += density.states[i][3] * density.probability[i];
    return {std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count(), mean};
}

} // namespace

int main(int argc, char **argv) {
    config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    auto rates = michaelis_menten();
    num::io::json data;
    data["metadata"] = benchmarks::metadata();
    auto populations =
        config.value("populations", array<std::size_t>{50, 100, 200, 400, 800, 1600, 3200, 6400});
    for (std::size_t population : populations) {
        int total = static_cast<int>(population);
        data["ssa_seconds"].push_back(ssa_seconds(rates, total));
        result fsp = full_fsp(rates, total);
        result sweep = subsweep_density(rates, total);
        data["population"].push_back(total);
        data["fsp_seconds"].push_back(fsp.seconds);
        data["subsweep_seconds"].push_back(sweep.seconds);
        data["relative_error"].push_back(std::abs(sweep.mean_product - fsp.mean_product) /
                                         fsp.mean_product);
    }
    num::io::write_json(data, "michaelis_menten_population_scaling.json");
}
