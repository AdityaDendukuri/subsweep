// direct jump-and-hold simulation used as the paper's reference method
#pragma once

#include "stochastic/categorical.hpp"
#include "subsweep/sweeping/walkers.hpp"
#include <limits>
#include <random>

namespace subsweep::examples {

template <int Species, typename Rates>
[[nodiscard]] trajectory<state<Species>>
simulate_ssa(const Rates &rates, const state<Species> &initial, real final_time, unsigned seed,
             idx event_limit = std::numeric_limits<idx>::max()) {
    num::rng random(seed);
    trajectory<state<Species>> result{{0.0}, {initial}};
    state<Species> current = initial;
    real time = 0.0;

    while (time < final_time && result.sweeps() < event_limit) {
        array<state<Species>> destinations;
        array<real> jump_rates;
        real total_rate = 0.0;
        for (auto &[destination, rate] : rates.transitions(current)) {
            destinations.push_back(std::move(destination));
            jump_rates.push_back(rate);
            total_rate += rate;
        }
        if (!(total_rate > 0.0)) {
            break;
        }

        real next_time = time + std::exponential_distribution<real>(total_rate)(random);
        if (next_time > final_time) {
            time = final_time;
            break;
        }
        current = destinations[num::sample_categorical(jump_rates, random)];
        time = next_time;
        result.times.push_back(time);
        result.states.push_back(current);
    }

    if (result.sweeps() < event_limit && result.times.back() < final_time) {
        result.times.push_back(final_time);
        result.states.push_back(current);
    }
    return result;
}

} // namespace subsweep::examples
