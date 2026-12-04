// the paper's subnetwork selection and support sparsification (Sections 3 and 4)
#pragma once

#include "container/swap_remove.hpp"
#include "stats/selection.hpp"
#include "subsweep/sweeping/first_exit.hpp"
#include "subsweep/subnetwork/residence_time_loss.hpp"
#include "subsweep/subnetwork.hpp"
#include "subsweep/sweep.hpp"
#include <algorithm>
#include <cmath>
#include <utility>

namespace subsweep {

// rho on D from the weighted entrances, normalized
template <typename State>
[[nodiscard]] num::vec<real> entrance_measure(const subnetwork<State> &D,
                                              const array<std::pair<State, real>> &entrances) {
    real total = 0.0;
    for (const auto &[x, weight] : entrances) {
        total += weight;
    }
    num::vec<real> rho(D.size(), 0.0);
    for (const auto &[x, weight] : entrances) {
        rho[*D.find(x)] += weight / total;
    }
    return rho;
}

// admit the entrances, then grow `depth` layers while below `capacity`; true if grown
template <typename State, listed_oracle<State> Rates>
bool grow(const Rates &rates, array<State> &states, const array<std::pair<State, real>> &entrances,
          int depth, idx capacity, real negligible_rate) {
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
                if (included.insert(y).second && detail::total_rate(rates, y) > negligible_rate) {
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

// remove the `count` lowest scores, never an entrance; ties go to the highest
// level, then the latest
template <typename State>
void shed(array<State> &states, const num::vec<real> &score,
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

template <typename State, typename Rates>
[[nodiscard]] shedding_rule resolved_shedding_rule(const Rates &, const sweep_settings &settings) {
    if (settings.shedding != shedding_rule::automatic)
        return settings.shedding;
    regime chosen = settings.regime;
    if (chosen == regime::automatic)
        chosen = leveled_oracle<Rates, State> ? regime::block : regime::sparse;
    if (chosen == regime::sparse && reversible_oracle<Rates, State>)
        return shedding_rule::randomized;
    return shedding_rule::exact;
}

template <typename State, detail::oracle<State> Rates, typename Solver>
[[nodiscard]] num::vec<real> shedding_scores(const Rates &rates, const subnetwork<State> &D,
                                             const num::vec<real> &rho,
                                             const num::vec<real> &occupation, const Solver &factor,
                                             const sweep_settings &settings) {
    switch (resolved_shedding_rule<State>(rates, settings)) {
    case shedding_rule::expected_visits:
        return expected_visit_scores(D.total_rates(), occupation, rho);
    case shedding_rule::randomized:
        if constexpr (reversible_oracle<Rates, State>) {
            num::vec<real> h(D.size(), 0.0);
            for (idx i = 0; i < D.size(); ++i)
                h[i] = std::sqrt(rates.stationary_weight(D.state(i)));
            return approximate_cut_time_scores(D, rho, h,
                                               {.preconditioner = num::ac2,
                                                .probes = settings.shedding_probes,
                                                .lanczos_steps = settings.shedding_lanczos_steps,
                                                .tolerance = settings.shedding_tolerance,
                                                .seed = settings.seed});
        } else {
            return approximate_cut_time_scores(D, rho, factor,
                                               {.preconditioner = num::ac2,
                                                .probes = settings.shedding_probes,
                                                .lanczos_steps = settings.shedding_lanczos_steps,
                                                .tolerance = settings.shedding_tolerance,
                                                .seed = settings.seed});
        }
    default:
        return cut_time_scores(occupation, num::solve(factor, num::vec<real>(D.size(), 1.0)),
                               num::inverse_diagonal(factor));
    }
}

template <typename State, detail::oracle<State> Rates>
[[nodiscard]] num::vec<real> fresh_shedding_scores(const Rates &rates, const array<State> &states,
                                                   const array<std::pair<State, real>> &entrances,
                                                   const sweep_settings &settings) {
    subnetwork<State> D = make_subnetwork(rates, states);
    const num::vec<real> rho = entrance_measure(D, entrances);
    const shedding_rule rule = resolved_shedding_rule<State>(rates, settings);
    if (rule == shedding_rule::randomized) {
        if constexpr (reversible_oracle<Rates, State>) {
            num::vec<real> h(D.size(), 0.0);
            for (idx i = 0; i < D.size(); ++i)
                h[i] = std::sqrt(rates.stationary_weight(D.state(i)));
            return approximate_cut_time_scores(D, rho, h,
                                               {.preconditioner = num::ac2,
                                                .probes = settings.shedding_probes,
                                                .lanczos_steps = settings.shedding_lanczos_steps,
                                                .tolerance = settings.shedding_tolerance,
                                                .seed = settings.seed});
        } else {
            auto factor = sparse_lu(D.matrix());
            return approximate_cut_time_scores(D, rho, factor,
                                               {.preconditioner = num::ac2,
                                                .probes = settings.shedding_probes,
                                                .lanczos_steps = settings.shedding_lanczos_steps,
                                                .tolerance = settings.shedding_tolerance,
                                                .seed = settings.seed});
        }
    }
    auto factor = sparse_lu(D.matrix());
    const num::vec<real> occupation = occupation_times(factor, rho);
    if (rule == shedding_rule::expected_visits)
        return expected_visit_scores(D.total_rates(), occupation, rho);
    return cut_time_scores(occupation, num::solve(factor, num::vec<real>(D.size(), 1.0)),
                           num::inverse_diagonal(factor));
}

// Reindex scores retained from the last sweep; a new state scores zero.
template <typename State>
[[nodiscard]] num::vec<real> retained_scores(const subnetwork<State> &previous,
                                             view<const real> previous_score,
                                             const array<State> &states) {
    num::vec<real> result(states.size(), 0.0);
    for (idx i = 0; i < states.size(); ++i) {
        if (const auto j = previous.find(states[i])) {
            result[i] = previous_score[*j];
        }
    }
    return result;
}

// the paper's selection rule: admit the entrances, grow, shed back to capacity.
// `keep_last` starts from the last D, so that its factor can be reused
template <typename State, detail::oracle<State> Rates>
[[nodiscard]] auto capacity_selection(const Rates &rates, const sweep_settings &settings,
                                      bool keep_last = true) {
    return [&rates, settings, keep_last](const array<std::pair<State, real>> &entrances,
                                         const subnetwork<State> *previous,
                                         const num::vec<real> *previous_score) {
        array<State> states;
        if (keep_last && previous) {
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
            num::vec<real> score = grown || !previous || !previous_score || !keep_last
                                       ? fresh_shedding_scores(rates, states, entrances, settings)
                                       : retained_scores(*previous, *previous_score, states);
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
        return states;
    };
}

} // namespace subsweep
