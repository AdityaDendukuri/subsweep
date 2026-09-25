// Records and experiment settings used only by the manuscript programs.
#pragma once

#include "quadrature/talbot.hpp"
#include <subsweep.hpp>

namespace subsweep::examples {

struct sweep_settings {
    idx capacity = 30;
    int enumeration_depth = 1;
    idx samples = 0;
    idx sweep_limit = 100000;
    real negligible_rate = 1e-6;

    [[nodiscard]] idx sample_count() const { return samples == 0 ? capacity : samples; }
};

template <typename State>
using recorded_sweeps = sweep_sequence<State>;

template <typename State>
[[nodiscard]] distribution<State> talbot(const recorded_sweeps<State> &sequence, real time,
                                         idx modes = 14, bool normalize = true) {
    auto contour = [modes](real t, auto accumulate_node) {
        num::inverse_laplace_accumulate(t, modes, std::move(accumulate_node));
    };
    return reconstruct_density(sequence, time, contour, normalize);
}

template <typename State>
[[nodiscard]] table<State, real> resample(const table<State, real> &q, idx samples,
                                          num::rng &random) {
    array<State> states;
    array<real> weights;
    real total = 0.0;
    for (const auto &[state, mass] : q) {
        states.push_back(state);
        weights.push_back(std::max(real{0.0}, mass));
        total += weights.back();
    }
    table<State, real> rho;
    if (!(total > 0.0) || samples == 0) {
        return rho;
    }
    num::categorical_sampler choose(weights);
    for (idx draw = 0; draw < samples; ++draw) {
        rho[states[choose(random)]] += total / static_cast<real>(samples);
    }
    return rho;
}

} // namespace subsweep::examples
