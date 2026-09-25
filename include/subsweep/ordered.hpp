// Ordered subnetwork sweeping (Algorithm 1 of the paper).
#pragma once

#include "stochastic/rng.hpp"
#include "subsweep/exit.hpp"
#include <limits>

namespace subsweep {

template <typename State>
struct weighted_state {
    State state;
    real weight = 0.0;
};

template <typename State>
struct trajectory {
    array<real> times;
    array<State> states;

    [[nodiscard]] idx sweeps() const {
        if (states.size() < 2) {
            return 0;
        }
        const bool closes_at_final_time = states.back() == states[states.size() - 2];
        return states.size() - 1 - static_cast<idx>(closes_at_final_time);
    }
};

// `choose_D(entrances)` constructs D and R. `compute_Z(D)` returns an implicit
// representation of Z = R^{-1} using any of the three computational regimes.
template <typename State, typename Rates, typename ChooseD, typename ComputeZ>
[[nodiscard]] array<trajectory<State>>
ordered_subsweep(const Rates &rates, const State &initial, idx walkers, real final_time,
                 ChooseD choose_D, ComputeZ compute_Z,
                 idx sweep_limit = std::numeric_limits<idx>::max(), real negligible_rate = 0.0,
                 unsigned seed = 42) {
    if (walkers == 0 || !(final_time > 0.0)) {
        throw std::invalid_argument("ordered subsweep needs walkers and a positive final time");
    }

    array<trajectory<State>> trajectories(walkers);
    array<State> current(walkers, initial);
    array<real> time(walkers, 0.0);
    array<idx> sweep_count(walkers, 0);
    array<num::rng> random;
    for (idx walker = 0; walker < walkers; ++walker) {
        random.emplace_back(seed + static_cast<unsigned>(walker));
        trajectories[walker].times.push_back(0.0);
        trajectories[walker].states.push_back(initial);
    }

    while (true) {
        array<bool> active(walkers, false);
        idx active_count = 0;
        for (idx walker = 0; walker < walkers; ++walker) {
            active[walker] = time[walker] < final_time && sweep_count[walker] < sweep_limit &&
                             total_rate(rates, current[walker]) > negligible_rate;
            active_count += active[walker] ? 1 : 0;
        }
        if (active_count == 0) {
            break;
        }

        table<State, idx> entrance_row;
        array<weighted_state<State>> entrances;
        array<idx> count;
        for (idx walker = 0; walker < walkers; ++walker) {
            if (!active[walker]) {
                continue;
            }
            auto [entry, added] = entrance_row.emplace(current[walker], entrances.size());
            if (added) {
                entrances.push_back({current[walker], 0.0});
                count.push_back(0);
            }
            ++count[entry->second];
        }
        for (idx k = 0; k < entrances.size(); ++k) {
            entrances[k].weight = static_cast<real>(count[k]) / active_count;
        }

        auto D = choose_D(entrances);
        auto Z = compute_Z(D);
        num::mat E(D.size(), entrances.size(), 0.0);
        for (idx k = 0; k < entrances.size(); ++k) {
            const auto i = D.find(entrances[k].state);
            if (!i) {
                throw std::invalid_argument("each entrance must belong to the subnetwork");
            }
            E(*i, k) = 1.0;
        }
        num::mat columns;
        num::solve(num::transpose(Z), E, columns);
        num::mat Z_rows = num::transpose(columns);
        num::solve(num::transpose(Z), columns, columns);
        num::mat Z2_rows = num::transpose(columns);
        num::vec w = exit_rates(D.matrix());

        for (idx walker = 0; walker < walkers; ++walker) {
            if (!active[walker]) {
                continue;
            }
            const idx k = entrance_row.at(current[walker]);
            view<const real> Z_i(Z_rows.data() + k * D.size(), D.size());
            view<const real> Z2_i(Z2_rows.data() + k * D.size(), D.size());
            const num::vec p_pre_exit = pre_exit_law(Z_i, w);
            const idx j = num::sample_categorical(p_pre_exit, random[walker]);
            const real duration = conditional_expected_exit_time(Z_i, Z2_i, j);
            if (!(duration > 0.0) || time[walker] + duration >= final_time) {
                time[walker] = final_time;
                continue;
            }

            time[walker] += duration;
            current[walker] = sample_exit_state(rates, D, j, random[walker]);
            ++sweep_count[walker];
            trajectories[walker].times.push_back(time[walker]);
            trajectories[walker].states.push_back(current[walker]);
        }
    }

    for (idx walker = 0; walker < walkers; ++walker) {
        if (sweep_count[walker] < sweep_limit && trajectories[walker].times.back() < final_time) {
            trajectories[walker].times.push_back(final_time);
            trajectories[walker].states.push_back(trajectories[walker].states.back());
        }
    }
    return trajectories;
}

} // namespace subsweep
