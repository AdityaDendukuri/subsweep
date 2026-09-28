// first-exit operations on Z = R^{-1} for one finite subnetwork D
#pragma once

#include "linear/factorization/factor.hpp"
#include "stochastic/categorical.hpp"
#include "stochastic/rng.hpp"
#include "subsweep/subnetwork.hpp"
#include <algorithm>
#include <stdexcept>

namespace subsweep {

// the diagonal R_jj, the total rate out of each state
[[nodiscard]] inline num::vec total_rates(const num::spmat &R) {
    num::vec diagonal(R.n_rows(), 0.0);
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
[[nodiscard]] inline num::vec exit_rates(const num::spmat &R) {
    num::vec w(R.n_rows(), 0.0);
    for (idx i = 0; i < R.n_rows(); ++i) {
        for (idx entry = R.row_ptr()[i]; entry < R.row_ptr()[i + 1]; ++entry) {
            w[i] += R.values()[entry];
        }
        w[i] = std::max(real{0.0}, w[i]);
    }
    return w;
}

// Pr(X_{tau-}=j | X_0=i) = Z_ij (R 1)_j
[[nodiscard]] inline num::vec pre_exit_law(view<const real> Z_i, view<const real> w) {
    if (Z_i.size() != w.size()) {
        throw std::invalid_argument("Z_i and R 1 must have the same size");
    }
    num::vec probability(Z_i.size(), 0.0);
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
[[nodiscard]] num::vec occupation_times(const Factor &Z, const num::vec &rho) {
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
