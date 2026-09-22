// Ordered subsweeping: Algorithm 1 of the paper.
#pragma once

#include "stochastic/rng.hpp"
#include "subsweep/selection.hpp"
#include <limits>

namespace subsweep {

// A macrotrajectory records exterior states reached by successive sweeps. Its
// times are conditional expectations, so it is an expected-time estimator rather than
// a time-resolved sample of the CTMC.
template <typename State = counts>
struct conditional_expected_time_trajectory {
    array<real> times;
    array<State> states;
    [[nodiscard]] idx sweeps() const { return states.empty() ? 0 : states.size() - 1; }
};

template <typename State>
struct exit_step {
    idx last_inside = 0;
    State first_outside;
    real expected_duration = 0.0;
};

// The three probabilistic operations in Algorithm 1, with the conditional time
// replaced by its first moment as allowed by the hitting-time theorem.
template <typename State, typename RNG>
[[nodiscard]] exit_step<State>
sample_exit_with_expected_duration(const restriction<State> &local, const first_exit_law &law,
                                   const State &initial, RNG &random) {
    const idx start = *local.find(initial);
    const sampled_last_state last = law.sample_last_inside(start, random);
    return {last.last_inside, local.sample_first_outside(last.last_inside, random),
            last.expected_duration};
}

// Use this overload when R_{I,I} was assembled directly. The callback samples
// X_tau conditional on the supplied value of X_{tau-}.
template <typename State, typename RNG, typename SampleOutside>
requires requires(SampleOutside &sample_outside, const State &last_inside, RNG &random) {
    {sample_outside(last_inside, random)}->std::same_as<State>;
}
[[nodiscard]] exit_step<State> sample_exit_with_expected_duration(const restriction<State> &local,
                                                                  const first_exit_law &law,
                                                                  const State &initial,
                                                                  SampleOutside &&sample_outside,
                                                                  RNG &random) {
    const idx start = *local.find(initial);
    const sampled_last_state last = law.sample_last_inside(start, random);
    return {last.last_inside, sample_outside(local.state(last.last_inside), random),
            last.expected_duration};
}

namespace detail {

template <typename State>
struct grouped_walkers {
    array<weighted_state<State>> support;
    table<State, idx> which;
    array<idx> counts;
};

template <typename State>
[[nodiscard]] grouped_walkers<State> group_walkers(const array<State> &state,
                                                   const array<bool> &active) {
    grouped_walkers<State> grouped;
    idx total = 0;
    for (bool is_active : active) {
        total += is_active ? 1 : 0;
    }
    for (idx walker = 0; walker < state.size(); ++walker) {
        if (!active[walker]) {
            continue;
        }
        const auto [entry, added] = grouped.which.emplace(state[walker], grouped.support.size());
        if (added) {
            grouped.support.push_back({state[walker], 0.0});
            grouped.counts.push_back(0);
        }
        ++grouped.counts[entry->second];
        grouped.support[entry->second].weight =
            static_cast<real>(grouped.counts[entry->second]) / static_cast<real>(total);
    }
    return grouped;
}

} // namespace detail

template <typename State, rate_oracle<State> Rates, typename StateSelection, typename Workspace>
requires
    first_exit_solver_for<Workspace,
                          State> [[nodiscard]] array<conditional_expected_time_trajectory<State>>
    ordered_expected_time_trajectories(const Rates &rates, const State &initial, idx walkers,
                                       real horizon, StateSelection &states_for_sweep,
                                       Workspace &workspace, options settings = {},
                                       matrix_structure<State> structure = {}, unsigned seed = 42) {
    if (walkers == 0 || !(horizon > 0.0) || settings.capacity == 0) {
        throw std::invalid_argument("ordered subsweeping needs walkers, a horizon, and a capacity");
    }
    array<conditional_expected_time_trajectory<State>> paths(walkers);
    array<State> state(walkers, initial);
    array<real> time(walkers, 0.0);
    array<idx> sweeps(walkers, 0);
    array<num::rng> random;
    for (idx walker = 0; walker < walkers; ++walker) {
        random.emplace_back(seed + static_cast<unsigned>(walker));
        paths[walker].times.push_back(0.0);
        paths[walker].states.push_back(initial);
    }

    while (true) {
        array<bool> active(walkers, false);
        idx active_count = 0;
        for (idx walker = 0; walker < walkers; ++walker) {
            active[walker] = time[walker] < horizon &&
                             sweeps[walker] < settings.tuning.sweep_limit &&
                             total_rate(rates, state[walker]) > settings.tuning.negligible_rate;
            active_count += active[walker] ? 1 : 0;
        }
        if (active_count == 0) {
            break;
        }

        const auto grouped = detail::group_walkers(state, active);
        array<State> states = states_for_sweep(grouped.support);
        const restriction<State> local =
            select_subnetwork(rates, grouped.support, std::move(states), settings.capacity,
                              settings.rule, workspace, structure);
        array<idx> current;
        for (const auto &point : grouped.support) {
            current.push_back(*local.find(point.state));
        }
        const first_exit_law law = solve_first_exit(local, current, grouped.counts, workspace,
                                                    settings.rule == shedding::cut_time);

        for (idx walker = 0; walker < walkers; ++walker) {
            if (!active[walker]) {
                continue;
            }
            const exit_step<State> exit =
                sample_exit_with_expected_duration(local, law, state[walker], random[walker]);
            if (!(exit.expected_duration > 0.0) ||
                time[walker] + exit.expected_duration >= horizon) {
                time[walker] = horizon;
                continue;
            }
            time[walker] += exit.expected_duration;
            state[walker] = exit.first_outside;
            ++sweeps[walker];
            paths[walker].times.push_back(time[walker]);
            paths[walker].states.push_back(state[walker]);
        }
    }
    for (idx walker = 0; walker < walkers; ++walker) {
        if (paths[walker].times.back() < horizon) {
            paths[walker].times.push_back(horizon);
            paths[walker].states.push_back(paths[walker].states.back());
        }
    }
    return paths;
}

template <typename State, rate_oracle<State> Rates>
[[nodiscard]] array<conditional_expected_time_trajectory<State>>
ordered_expected_time_trajectories(const Rates &rates, const State &initial, idx walkers,
                                   real horizon, options settings = {},
                                   matrix_structure<State> structure = {}, unsigned seed = 42) {
    const auto states_for_sweep = [&](const array<weighted_state<State>> &current_distribution) {
        array<State> seeds;
        for (const auto &entry : current_distribution) {
            seeds.push_back(entry.state);
        }
        return enumerate_states(rates, seeds, settings.enumeration_depth);
    };
    auto select_states = states_for_sweep;
    first_exit_solver workspace(settings.regime, settings.tuning.probes);
    return ordered_expected_time_trajectories(rates, initial, walkers, horizon, select_states,
                                              workspace, settings, std::move(structure), seed);
}

// Theorem 4.4. The target is excluded from every subnetwork before it is hit.
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] real expected_hitting_time(const Rates &rates, const State &initial,
                                         const State &target, options settings = {},
                                         matrix_structure<State> structure = {}, idx walkers = 1,
                                         unsigned seed = 42) {
    if (initial == target) {
        return 0.0;
    }
    real estimate = 0.0;
    for (idx walker = 0; walker < walkers; ++walker) {
        num::rng random(seed + static_cast<unsigned>(walker));
        first_exit_solver workspace(settings.regime, settings.tuning.probes);
        State state = initial;
        real elapsed = 0.0;
        for (idx sweep = 0; sweep < settings.tuning.sweep_limit && state != target; ++sweep) {
            const array<weighted_state<State>> support{{state, 1.0}};
            const auto states_without_target = [&](const array<weighted_state<State>> &points) {
                array<State> seeds;
                for (const auto &point : points) {
                    seeds.push_back(point.state);
                }
                array<State> candidate = enumerate_states(rates, seeds, settings.enumeration_depth);
                array<State> kept;
                for (State &x : candidate) {
                    if (x != target) {
                        kept.push_back(std::move(x));
                    }
                }
                return kept;
            };
            auto selection = states_without_target;
            array<State> states = selection(support);
            const restriction<State> local =
                select_subnetwork(rates, support, std::move(states), settings.capacity,
                                  settings.rule, workspace, structure);
            const idx start = *local.find(state);
            const array<idx> current{start}, one{1};
            const first_exit_law law = solve_first_exit(local, current, one, workspace,
                                                        settings.rule == shedding::cut_time);
            const exit_step<State> exit =
                sample_exit_with_expected_duration(local, law, state, random);
            elapsed += exit.expected_duration;
            state = exit.first_outside;
        }
        estimate += elapsed;
    }
    return estimate / static_cast<real>(walkers);
}

} // namespace subsweep
