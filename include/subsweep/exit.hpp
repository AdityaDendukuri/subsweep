// first-exit operations on Z = R^{-1} for one finite subnetwork D
#pragma once

#include "linear/factorization/factor.hpp"
#include "stochastic/categorical.hpp"
#include "stochastic/rng.hpp"
#include "subsweep/subnetwork.hpp"
#include <algorithm>
#include <random>
#include <stdexcept>

namespace subsweep {

// the diagonal R_jj, the total rate out of each state
[[nodiscard]] inline num::vec<real> total_rates(const num::spmat &R) {
    num::vec<real> diagonal(R.n_rows(), 0.0);
    for (idx i = 0; i < R.n_rows(); ++i) {
        for (idx entry = R.row_ptr()[i]; entry < R.row_ptr()[i + 1]; ++entry) {
            if (R.col_idx()[entry] == i) {
                diagonal[i] += R.values()[entry];
            }
        }
    }
    return diagonal;
}

// w = R 1, the rate of leaving D from each state
[[nodiscard]] inline num::vec<real> exit_rates(const num::spmat &R) {
    num::vec<real> w(R.n_rows(), 0.0);
    for (idx i = 0; i < R.n_rows(); ++i) {
        for (idx entry = R.row_ptr()[i]; entry < R.row_ptr()[i + 1]; ++entry) {
            w[i] += R.values()[entry];
        }
        w[i] = std::max(real{0.0}, w[i]);
    }
    return w;
}

// Pr(X_{tau-}=j | X_0=i) = Z_ij (R 1)_j
[[nodiscard]] inline num::vec<real> pre_exit_law(view<const real> Z_i, view<const real> w) {
    if (Z_i.size() != w.size()) {
        throw std::invalid_argument("Z_i and R 1 must have the same size");
    }
    num::vec<real> probability(Z_i.size(), 0.0);
    real total = 0.0;
    for (idx j = 0; j < Z_i.size(); ++j) {
        probability[j] = std::max(real{0.0}, Z_i[j] * w[j]);
        total += probability[j];
    }
    if (!(total > 0.0)) {
        throw std::runtime_error("the finite state set has no reachable exit");
    }
    for (real &mass : probability) {
        mass /= total;
    }
    return probability;
}

// one sample from a discrete law on the rows of D
template <typename RNG>
[[nodiscard]] idx sample_last_internal_state(view<const real> probability, RNG &random) {
    return num::sample_categorical(probability, random);
}

namespace detail {

// one multinomial draw, returned as a count for every category
template <typename RNG>
[[nodiscard]] array<idx> sample_counts(view<const real> probability, idx draws, RNG &random) {
    array<idx> count(probability.size(), 0);
    if (draws == 0) {
        return count;
    }
    real remaining_weight = 0.0;
    for (real weight : probability) {
        if (weight < 0.0) {
            throw std::invalid_argument("sampling weights must be nonnegative");
        }
        remaining_weight += weight;
    }
    if (!(remaining_weight > 0.0)) {
        throw std::invalid_argument("at least one sampling weight must be positive");
    }

    idx remaining = draws;
    for (idx k = 0; k + 1 < probability.size(); ++k) {
        if (remaining == 0) {
            break;
        }
        real p = std::clamp(probability[k] / remaining_weight, real{0.0}, real{1.0});
        count[k] = std::binomial_distribution<idx>(remaining, p)(random);
        remaining -= count[k];
        remaining_weight -= probability[k];
        if (!(remaining_weight > 0.0)) {
            break;
        }
    }
    count.back() += remaining;
    return count;
}

} // namespace detail

template <typename RNG>
[[nodiscard]] array<idx> sample_last_internal_counts(view<const real> probability, idx draws,
                                                     RNG &random) {
    return detail::sample_counts(probability, draws, random);
}

// the physical jump from the last state in D to the first state outside D
template <typename State, rate_oracle<State> Rates, typename RNG>
[[nodiscard]] State sample_exterior_state(const Rates &rates, const subnetwork<State> &D, idx j,
                                          RNG &random) {
    if (j >= D.size()) {
        throw std::out_of_range("the last internal state is outside the subnetwork");
    }
    return rates.sample_exit(D.state(j), D, random);
}

// sample the exterior states of an unordered population and merge repeated states
template <typename State, rate_oracle<State> Rates, typename RNG>
[[nodiscard]] unordered_map<State, idx>
sample_exterior_counts(const Rates &rates, const subnetwork<State> &D,
                       view<const idx> last_internal, RNG &random) {
    if (last_internal.size() != D.size()) {
        throw std::invalid_argument(
            "last-internal counts must have one entry per subnetwork state");
    }
    unordered_map<State, idx> exterior;
    for (idx j = 0; j < D.size(); ++j) {
        for (idx draw = 0; draw < last_internal[j]; ++draw) {
            ++exterior[sample_exterior_state(rates, D, j, random)];
        }
    }
    return exterior;
}

// E[tau | X_0=i, X_{tau-}=j] = (Z^2)_ij / Z_ij
[[nodiscard]] inline real conditional_expected_exit_time(view<const real> Z_i,
                                                         view<const real> Z2_i, idx j) {
    if (Z_i.size() != Z2_i.size() || j >= Z_i.size()) {
        throw std::invalid_argument("the rows of Z and Z^2 must contain j");
    }
    return Z_i[j] > 0.0 ? Z2_i[j] / Z_i[j] : 0.0;
}

// u = Z^T rho
template <typename Factor>
[[nodiscard]] num::vec<real> occupation_times(const Factor &Z, const num::vec<real> &rho) {
    return num::solve(num::transpose(Z), rho);
}

// q = -R_{D,D^c}^T u, keyed by the first state outside D
template <typename State, listed_oracle<State> Rates>
[[nodiscard]] unordered_map<State, real>
exit_distribution(const Rates &rates, const subnetwork<State> &D, view<const real> u) {
    if (u.size() != D.size()) {
        throw std::invalid_argument("u must have one entry per subnetwork state");
    }
    unordered_map<State, real> boundary;
    for (idx j = 0; j < D.size(); ++j) {
        for (auto &[destination, rate] : rates.transitions(D.state(j))) {
            if (rate < 0.0) {
                throw std::invalid_argument("transition rates must be nonnegative");
            }
            if (rate > 0.0 && !D.find(destination)) {
                boundary[std::move(destination)] += u[j] * rate;
            }
        }
    }
    return boundary;
}

} // namespace subsweep
