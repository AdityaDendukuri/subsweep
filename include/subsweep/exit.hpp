// First-exit operations on Z = R^{-1} for one finite subnetwork D.
#pragma once

#include "linear/factorization/factor.hpp"
#include "stochastic/categorical.hpp"
#include "stochastic/rng.hpp"
#include "subsweep/subnetwork.hpp"
#include <algorithm>
#include <stdexcept>

namespace subsweep {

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

[[nodiscard]] inline num::vec total_rates(const num::mat &R) {
    if (R.rows() != R.cols()) {
        throw std::invalid_argument("R must be square");
    }
    num::vec diagonal(R.rows(), 0.0);
    for (idx i = 0; i < R.rows(); ++i) {
        diagonal[i] = R(i, i);
    }
    return diagonal;
}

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

[[nodiscard]] inline num::vec exit_rates(const num::mat &R) {
    if (R.rows() != R.cols()) {
        throw std::invalid_argument("R must be square");
    }
    num::vec w(R.rows(), 0.0);
    for (idx i = 0; i < R.rows(); ++i) {
        for (idx j = 0; j < R.cols(); ++j) {
            w[i] += R(i, j);
        }
        w[i] = std::max(real{0.0}, w[i]);
    }
    return w;
}

// Pr(X_{tau-}=j | X_0=i) = Z_ij (R 1)_j.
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

// E[tau | X_0=i, X_{tau-}=j] = (Z^2)_ij / Z_ij.
[[nodiscard]] inline real conditional_expected_exit_time(view<const real> Z_i,
                                                         view<const real> Z2_i, idx j) {
    if (Z_i.size() != Z2_i.size() || j >= Z_i.size()) {
        throw std::invalid_argument("the rows of Z and Z^2 must contain j");
    }
    return Z_i[j] > 0.0 ? Z2_i[j] / Z_i[j] : 0.0;
}

// Draw X_tau after X_{tau-}=D[j].
template <typename State, typename Matrix, rate_oracle<State> Rates, typename RNG>
[[nodiscard]] State sample_exit_state(const Rates &rates, const subnetwork<State, Matrix> &D, idx j,
                                      RNG &random) {
    if (j >= D.size()) {
        throw std::out_of_range("pre-exit index is outside the subnetwork");
    }
    array<State> boundary;
    array<real> weight;
    rates(D.state(j), [&](State destination, real rate) {
        if (rate > 0.0 && !D.find(destination)) {
            boundary.push_back(std::move(destination));
            weight.push_back(rate);
        }
    });
    if (boundary.empty()) {
        throw std::runtime_error("the sampled pre-exit state has no boundary transition");
    }
    return boundary[num::sample_categorical(view<const real>(weight), random)];
}

// u = Z^T rho.
template <typename Factor>
[[nodiscard]] num::vec occupation_times(const Factor &Z, const num::vec &rho) {
    return num::solve(num::transpose(Z), rho);
}

// q = -R_{D,D^c}^T u, keyed by the first state outside D.
template <typename State, typename Matrix, rate_oracle<State> Rates>
[[nodiscard]] table<State, real>
exit_distribution(const Rates &rates, const subnetwork<State, Matrix> &D, view<const real> u) {
    if (u.size() != D.size()) {
        throw std::invalid_argument("u must have one entry per subnetwork state");
    }
    table<State, real> boundary;
    for (idx j = 0; j < D.size(); ++j) {
        rates(D.state(j), [&](State destination, real rate) {
            if (rate < 0.0) {
                throw std::invalid_argument("transition rates must be nonnegative");
            }
            if (rate > 0.0 && !D.find(destination)) {
                boundary[std::move(destination)] += u[j] * rate;
            }
        });
    }
    return boundary;
}

} // namespace subsweep
