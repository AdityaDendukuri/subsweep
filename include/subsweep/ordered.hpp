// ordered subnetwork sweeping (Algorithm 1 of the paper)
#pragma once

#include "stats/selection.hpp"
#include "stochastic/rng.hpp"
#include "subsweep/exit.hpp"
#include "subsweep/selection.hpp"
#include "subsweep/sweep.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <utility>

namespace subsweep {

template <typename State>
struct trajectory {
    array<real> times;
    array<State> states;

    [[nodiscard]] idx sweeps() const {
        if (states.size() < 2) {
            return 0;
        }
        // a trajectory closed at the final time repeats its last state
        bool closed = states.back() == states[states.size() - 2];
        return closed ? states.size() - 2 : states.size() - 1;
    }
};

namespace detail {

// Algorithm 1, with `choose_D` picking each D and `compute_Z` representing
// Z = R^{-1} for it
template <typename State, rate_oracle<State> Rates, typename ChooseD, typename ComputeZ>
[[nodiscard]] array<trajectory<State>>
ordered_sweeps(const Rates &rates, const State &initial, idx walkers, real final_time,
               ChooseD choose_D, ComputeZ compute_Z, idx sweep_limit, real negligible_rate,
               unsigned seed) {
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

    // the type of factor that compute_Z returns, known before the first sweep
    using factor = factor_of<ComputeZ, State>;
    // D and u are empty, and Z is absent, before the first sweep
    subnetwork<State> D;
    std::optional<factor> Z;
    num::vec u;
    while (true) {
        array<idx> active = num::filter(walkers, [&](idx walker) {
            bool before_final_time = time[walker] < final_time;
            bool below_sweep_limit = sweep_count[walker] < sweep_limit;
            bool can_leave = rates.total_rate(current[walker]) > negligible_rate;
            return before_final_time && below_sweep_limit && can_leave;
        });
        if (active.empty()) {
            break;
        }

        // the distinct current states i_1, ..., i_d, weighted by their walker counts
        auto [entrance, entrance_of] = num::group_by(
            active.size(), [&](idx a) -> const State & { return current[active[a]]; });
        array<std::pair<State, real>> entrances;
        for (idx k = 0; k < entrance.size(); ++k) {
            auto walkers_at_k = std::count(entrance_of.begin(), entrance_of.end(), k);
            entrances.push_back({entrance[k], static_cast<real>(walkers_at_k) / active.size()});
        }

        update_subnetwork(D, choose_subnetwork(choose_D, D, entrances, u), rates);
        update_factor(Z, D, compute_Z);

        // R^T U = E and R^T V = U give U(j, k) = Z_{i_k j} and V(j, k) = (Z^2)_{i_k j}
        num::mat E(D.size(), entrance.size(), 0.0);
        for (idx k = 0; k < entrance.size(); ++k) {
            auto i = D.find(entrance[k]);
            if (!i) {
                throw std::invalid_argument("each entrance must belong to the subnetwork");
            }
            E(*i, k) = 1.0;
        }
        num::mat U = num::solve(num::transpose(*Z), E);
        num::mat V = num::solve(num::transpose(*Z), U);

        // u = Z^T rho, the occupation times of the entrances
        u = num::vec(D.size(), 0.0);
        for (idx k = 0; k < entrance.size(); ++k) {
            for (idx j = 0; j < D.size(); ++j) {
                u[j] += entrances[k].second * U(j, k);
            }
        }

        // Pr(X_{tau-} = j | X_0 = i_k) = Z_{i_k j} w_j, with w = R 1
        num::vec w = exit_rates(D.matrix());
        array<num::vec> last_state_law;
        for (idx k = 0; k < entrance.size(); ++k) {
            num::vec Z_row(D.size(), 0.0);
            for (idx j = 0; j < D.size(); ++j) {
                Z_row[j] = U(j, k);
            }
            last_state_law.push_back(pre_exit_law(Z_row, w));
        }

        for (idx a = 0; a < active.size(); ++a) {
            // sample the last internal state j, then advance by E[tau | i_k, j] = V(j, k) / U(j, k)
            idx walker = active[a];
            idx k = entrance_of[a];
            idx j = num::sample_categorical(last_state_law[k], random[walker]);
            real duration = V(j, k) / U(j, k);
            if (!(duration > 0.0) || time[walker] + duration >= final_time) {
                time[walker] = final_time;
                continue;
            }

            time[walker] += duration;
            current[walker] = rates.sample_exit(D.state(j), D, random[walker]);
            ++sweep_count[walker];
            trajectories[walker].times.push_back(time[walker]);
            trajectories[walker].states.push_back(current[walker]);
        }
    }

    // close each trajectory that stopped before the final time without reaching the limit
    for (idx walker = 0; walker < walkers; ++walker) {
        if (sweep_count[walker] < sweep_limit && trajectories[walker].times.back() < final_time) {
            trajectories[walker].times.push_back(final_time);
            trajectories[walker].states.push_back(trajectories[walker].states.back());
        }
    }
    return trajectories;
}

} // namespace detail

// Algorithm 1: `walkers` trajectories of the chain from `initial` until
// `final_time`. Each sweep advances a walker by its conditional expected duration
template <typename State, rate_oracle<State> Rates>
[[nodiscard]] array<trajectory<State>> ordered_subsweep(const Rates &rates, const State &initial,
                                                        idx walkers, real final_time,
                                                        const sweep_settings &settings = {}) {
    return detail::with_regime<State, Rates>(settings.regime, [&](auto compute_Z) {
        return detail::ordered_sweeps(rates, initial, walkers, final_time,
                                      detail::capacity_selection<State>(rates, settings),
                                      compute_Z, settings.sweep_limit, settings.negligible_rate,
                                      settings.seed);
    });
}

} // namespace subsweep
