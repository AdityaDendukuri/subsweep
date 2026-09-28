// manuscript-specific state selection around public Algorithm 1
#pragma once

#include "container/swap_remove.hpp"
#include "paper_figs/common/sweep.hpp"
#include "stats/selection.hpp"
#include <algorithm>

namespace subsweep::examples {

// remove the `count` states with the lowest scores; ties shed the highest
// level, when `levels` gives one per state, then the latest state
inline void shed(array<state> &states, const num::vec &score,
                 const array<std::pair<state, real>> &entrances, idx count,
                 const array<idx> &levels) {
    // the entrances are never shed
    unordered_set<state> entering;
    for (const auto &[x, weight] : entrances) {
        entering.insert(x);
    }
    array<idx> candidates =
        num::filter(states.size(), [&](idx i) { return !entering.contains(states[i]); });
    auto sheds_first = [&](idx a, idx b) {
        if (score[a] != score[b]) {
            return score[a] < score[b];
        }
        if (!levels.empty() && levels[a] != levels[b]) {
            return levels[a] > levels[b];
        }
        return a > b;
    };
    std::ranges::sort(candidates, sheds_first);
    candidates.resize(std::min(count, candidates.size()));
    num::remove_indices(states, candidates);
}

// keep at most `capacity` states, shedding the lowest expected-visit scores
template <typename Rates, typename ComputeZ>
array<state> retain_states(const Rates &rates, const array<std::pair<state, real>> &entrances,
                           array<state> states, idx capacity, ComputeZ &compute_Z) {
    if (states.size() <= capacity) {
        return states;
    }
    subnetwork<state> D = make_subnetwork(rates, states);
    num::vec rho(D.size(), 0.0);
    for (const auto &[x, weight] : entrances) {
        rho[*D.find(x)] += weight;
    }
    num::vec u = occupation_times(compute_Z(D, nullptr), rho);
    num::vec score = expected_visit_scores(total_rates(D.matrix()), u, rho);
    array<state> retained(D.states().begin(), D.states().end());
    shed(retained, score, entrances, retained.size() - capacity, {});
    return retained;
}

// the entrance measure rho on D, normalized
inline num::vec entrance_measure(const subnetwork<state> &D,
                                 const array<std::pair<state, real>> &entrances) {
    real total = 0.0;
    for (const auto &[x, weight] : entrances) {
        total += weight;
    }
    num::vec rho(D.size(), 0.0);
    for (const auto &[x, weight] : entrances) {
        rho[*D.find(x)] += weight / total;
    }
    return rho;
}

// admit the current states, then grow by `enumeration_depth` layers of
// neighbors while below capacity. Returns whether growth added a state
template <typename Rates>
bool grow(const Rates &rates, array<state> &states, const array<std::pair<state, real>> &entrances,
          const sweep_settings &settings) {
    unordered_set<state> included(states.begin(), states.end());
    array<state> layer;
    for (const auto &[x, weight] : entrances) {
        if (included.insert(x).second) {
            states.push_back(x);
        }
        layer.push_back(x);
    }
    bool grown = false;
    for (int depth = 0; depth < settings.enumeration_depth && states.size() < settings.capacity;
         ++depth) {
        array<state> next;
        for (const state &x : layer) {
            for (const auto &[y, rate] : rates.transitions(x)) {
                if (included.insert(y).second && rates.total_rate(y) > settings.negligible_rate) {
                    states.push_back(y);
                    next.push_back(y);
                    grown = true;
                }
            }
        }
        layer = std::move(next);
    }
    return grown;
}

// expected-visit scores of `states` from a fresh sparse factor of their subnetwork
template <typename Rates>
num::vec fresh_scores(const Rates &rates, const array<state> &states,
                      const array<std::pair<state, real>> &entrances) {
    subnetwork<state> E = make_subnetwork(rates, states);
    num::vec rho = entrance_measure(E, entrances);
    num::vec u = occupation_times(num::lu(E.matrix(), num::sparse), rho);
    num::vec score = expected_visit_scores(total_rates(E.matrix()), u, rho);
    num::vec result(states.size(), 0.0);
    for (idx i = 0; i < states.size(); ++i) {
        result[i] = score[*E.find(states[i])];
    }
    return result;
}

// expected-visit scores of `states` from the last sweep. A state new to D scores zero
inline num::vec last_scores(const subnetwork<state> &previous, const num::vec &u,
                            const array<std::pair<state, real>> &entrances,
                            const array<state> &states) {
    num::vec score = expected_visit_scores(total_rates(previous.matrix()), u,
                                                 entrance_measure(previous, entrances));
    num::vec result(states.size(), 0.0);
    for (idx i = 0; i < states.size(); ++i) {
        if (const auto j = previous.find(states[i])) {
            result[i] = score[*j];
        }
    }
    return result;
}

// the paper's selection. D keeps the last subnetwork, admits the new current
// states, grows while below capacity, and sheds the lowest expected-visit
// scores back to capacity. Without growth the scores come from the last sweep
template <typename Rates, typename ComputeZ>
[[nodiscard]] array<trajectory<state>>
run_ordered_sweeps(const Rates &rates, const state &initial, idx walkers, real final_time,
                   sweep_settings settings, ComputeZ compute_Z, unsigned seed = 42) {
    array<std::pair<state, real>> last_entrances;
    auto choose_D = [&](const array<std::pair<state, real>> &entrances,
                        const subnetwork<state> *previous, const num::vec *u) {
        array<state> states;
        if (previous) {
            states.assign(previous->states().begin(), previous->states().end());
        }
        bool grown = grow(rates, states, entrances, settings);
        if (states.size() > settings.capacity) {
            num::vec score = grown || !previous
                                       ? fresh_scores(rates, states, entrances)
                                       : last_scores(*previous, *u, last_entrances, states);
            array<idx> levels;
            if constexpr (leveled_oracle<Rates, state>) {
                if (settings.shed_by_level) {
                    for (const state &x : states) {
                        levels.push_back(rates.level(x));
                    }
                }
            }
            shed(states, score, entrances, states.size() - settings.capacity, levels);
        }
        last_entrances = entrances;
        return states;
    };
    return ordered_subsweep(rates, initial, walkers, final_time, choose_D, compute_Z,
                            settings.sweep_limit, settings.negligible_rate, seed);
}

} // namespace subsweep::examples
