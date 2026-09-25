// Direct jump-and-hold simulation used as the paper's reference method.
#pragma once

#include "subsweep/ordered.hpp"
#include <limits>
#include <random>

namespace subsweep::examples {

template <typename Rates, typename State>
[[nodiscard]] trajectory<State> simulate_ssa(const Rates &rates, const State &initial,
                                             real final_time, unsigned seed,
                                             idx event_limit = std::numeric_limits<idx>::max()) {
    num::rng random(seed);
    trajectory<State> result{{0.0}, {initial}};
    State current = initial;
    real time = 0.0;

    while (time < final_time && result.sweeps() < event_limit) {
        array<State> destinations;
        array<real> jump_rates;
        real total_rate = 0.0;
        rates(current, [&](State destination, real rate) {
            destinations.push_back(std::move(destination));
            jump_rates.push_back(rate);
            total_rate += rate;
        });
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

template <typename State>
[[nodiscard]] idx ssa_events(const trajectory<State> &result, real) {
    return result.sweeps();
}

} // namespace subsweep::examples
