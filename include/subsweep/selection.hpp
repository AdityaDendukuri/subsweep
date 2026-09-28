// the paper's subnetwork selection and support sparsification (Sections 3 and 4)
#pragma once

#include "container/swap_remove.hpp"
#include "stats/selection.hpp"
#include "stochastic/categorical.hpp"
#include "stochastic/rng.hpp"
#include "subsweep/exit.hpp"
#include "subsweep/scores.hpp"
#include "subsweep/subnetwork.hpp"
#include "subsweep/sweep.hpp"
#include <algorithm>
#include <utility>

namespace subsweep::detail {

// rho on D from the weighted entrances, normalized
template <typename State>
[[nodiscard]] num::vec entrance_measure(const subnetwork<State> &D,
                                        const array<std::pair<State, real>> &entrances) {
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

// admit the entrances into `states`, then grow by `depth` layers of neighbors
// while below `capacity`. Returns whether growth added a state
template <typename State, listed_oracle<State> Rates>
bool grow(const Rates &rates, array<State> &states,
          const array<std::pair<State, real>> &entrances, int depth, idx capacity,
          real negligible_rate) {
    unordered_set<State> included(states.begin(), states.end());
    array<State> layer;
    for (const auto &[x, weight] : entrances) {
        if (included.insert(x).second) {
            states.push_back(x);
        }
        layer.push_back(x);
    }
    bool grown = false;
    for (int step = 0; step < depth && states.size() < capacity; ++step) {
        array<State> next;
        for (const State &x : layer) {
            for (const auto &[y, rate] : rates.transitions(x)) {
                if (included.insert(y).second && rates.total_rate(y) > negligible_rate) {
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

// remove the `count` states with the lowest scores. The entrances are never
// removed. Ties remove the highest level first, when `levels` gives one per
// state, and then the latest state
template <typename State>
void shed(array<State> &states, const num::vec &score,
          const array<std::pair<State, real>> &entrances, idx count, const array<idx> &levels) {
    unordered_set<State> entering;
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

// the expected-visit scores of `states`, from a fresh sparse factor of their subnetwork
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] num::vec fresh_visit_scores(const Rates &rates, const array<State> &states,
                                          const array<std::pair<State, real>> &entrances) {
    subnetwork<State> E = make_subnetwork(rates, states);
    num::vec rho = entrance_measure(E, entrances);
    num::vec u = occupation_times(num::lu(E.matrix(), num::sparse), rho);
    num::vec score = expected_visit_scores(total_rates(E.matrix()), u, rho);
    num::vec result(states.size(), 0.0);
    for (idx i = 0; i < states.size(); ++i) {
        result[i] = score[*E.find(states[i])];
    }
    return result;
}

// the expected-visit scores of `states` from the last sweep's D, its entrances
// and occupation times u. A state new to D scores zero
template <typename State>
[[nodiscard]] num::vec last_visit_scores(const subnetwork<State> &previous, const num::vec &u,
                                         const array<std::pair<State, real>> &entrances,
                                         const array<State> &states) {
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

// The paper's selection rule, the `choose_D` of both sweeps. D keeps the last
// subnetwork, admits the entrances, grows while below capacity, and sheds the
// lowest expected-visit scores back to capacity. A chain that does not list its
// transitions is not grown: D then gains only the states walkers exit to. The
// scores come from the last sweep when nothing was grown, and from a fresh
// factor otherwise
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] auto capacity_selection(const Rates &rates, const sweep_settings &settings) {
    return [&rates, settings, last_entrances = array<std::pair<State, real>>{}](
               const array<std::pair<State, real>> &entrances, const subnetwork<State> *previous,
               const num::vec *u) mutable {
        array<State> states;
        if (previous) {
            states.assign(previous->states().begin(), previous->states().end());
        }
        bool grown = false;
        if constexpr (listed_oracle<Rates, State>) {
            grown = grow(rates, states, entrances, settings.depth, settings.capacity,
                         settings.negligible_rate);
        } else {
            unordered_set<State> included(states.begin(), states.end());
            for (const auto &[x, weight] : entrances) {
                if (included.insert(x).second) {
                    states.push_back(x);
                }
            }
        }
        if (states.size() > settings.capacity) {
            num::vec score = grown || !previous
                                 ? fresh_visit_scores(rates, states, entrances)
                                 : last_visit_scores(*previous, *u, last_entrances, states);
            array<idx> levels;
            if constexpr (leveled_oracle<Rates, State>) {
                if (settings.shed_by_level) {
                    for (const State &x : states) {
                        levels.push_back(rates.level(x));
                    }
                }
            }
            shed(states, score, entrances, states.size() - settings.capacity, levels);
        }
        last_entrances = entrances;
        return states;
    };
}

// The unordered sweep's sparsification: `samples` independent draws from the
// boundary distribution q, each carrying an equal share of q's mass. Repeated
// draws of one state combine into one support point
struct multinomial_resampling {
    idx samples;

    template <typename State>
    [[nodiscard]] unordered_map<State, real> operator()(const unordered_map<State, real> &q,
                                                        num::rng &random) const {
        array<State> states;
        array<real> weights;
        real total = 0.0;
        for (const auto &[x, mass] : q) {
            states.push_back(x);
            weights.push_back(std::max(real{0.0}, mass));
            total += weights.back();
        }
        unordered_map<State, real> rho;
        if (!(total > 0.0) || samples == 0) {
            return rho;
        }
        num::categorical_sampler draw(weights);
        for (idx sample = 0; sample < samples; ++sample) {
            rho[states[draw(random)]] += total / static_cast<real>(samples);
        }
        return rho;
    }
};

} // namespace subsweep::detail
