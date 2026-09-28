// records and experiment settings used only by the manuscript programs
#pragma once

#include "paper_figs/common/models.hpp"
#include <subsweep.hpp>

namespace subsweep::examples {

struct sweep_settings {
    idx capacity = 30;
    int enumeration_depth = 1;
    idx samples = 0;
    idx sweep_limit = 100000;
    real negligible_rate = 1e-6;
    // break ties in shedding by the chain's levels, highest level first
    bool shed_by_level = false;

    [[nodiscard]] idx sample_count() const { return samples == 0 ? capacity : samples; }
};

// `samples` equal-weight draws from q, with the total mass of q
inline unordered_map<state, real> resample(const unordered_map<state, real> &q, idx samples,
                                           num::rng &random) {
    array<state> states;
    array<real> weights;
    real total = 0.0;
    for (const auto &[state, mass] : q) {
        states.push_back(state);
        weights.push_back(std::max(real{0.0}, mass));
        total += weights.back();
    }
    unordered_map<state, real> rho;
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
