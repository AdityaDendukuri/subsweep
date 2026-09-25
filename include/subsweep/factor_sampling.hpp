// Sample X_{tau-} by walking through triangular M-matrix factors.
#pragma once

#include "linear/factorization/cholesky.hpp"
#include "linear/factorization/lu_no_pivot.hpp"
#include "stochastic/categorical.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace subsweep {

namespace detail {

inline real nonnegative(real value, real scale) {
    const real tolerance = 1e-12 * std::max(real{1.0}, scale);
    if (value < -tolerance) {
        throw std::invalid_argument(
            "factor sampling requires nonpositive off-diagonal factor entries");
    }
    return std::max(real{0.0}, value);
}

template <typename RNG>
[[nodiscard]] array<idx> multinomial(idx draws, view<const real> weights, RNG &random) {
    array<idx> count(weights.size(), 0);
    real remaining_weight = 0.0;
    for (real weight : weights) {
        if (weight < 0.0) {
            throw std::invalid_argument("multinomial weights must be nonnegative");
        }
        remaining_weight += weight;
    }
    if (!(remaining_weight > 0.0)) {
        throw std::invalid_argument("at least one multinomial weight must be positive");
    }

    idx remaining = draws;
    for (idx k = 0; k + 1 < weights.size(); ++k) {
        if (remaining == 0) {
            break;
        }
        const real probability = std::clamp(weights[k] / remaining_weight, real{0.0}, real{1.0});
        count[k] = std::binomial_distribution<idx>(remaining, probability)(random);
        remaining -= count[k];
        remaining_weight -= weights[k];
        if (!(remaining_weight > 0.0)) {
            break;
        }
    }
    count.back() += remaining;
    return count;
}

} // namespace detail

/// Exact draws of the pre-exit state X_{tau-} from triangular factors of R.
class pre_exit_walk {
  public:
    pre_exit_walk(const num::no_pivot_lu &LU, view<const real> w) : n_(LU.size()) {
        if (w.size() != n_ || LU.singular) {
            throw std::invalid_argument("factor and exit-rate dimensions must agree");
        }
        initialize(
            w, [&](idx i, idx j) { return LU.packed(i, j); },
            [&](idx i, idx j) { return i == j ? real{1.0} : LU.packed(i, j); });
    }

    pre_exit_walk(const num::cholesky_result &C, view<const real> w) : n_(C.L.rows()) {
        if (w.size() != n_ || C.L.cols() != n_ || !C.success) {
            throw std::invalid_argument("factor and exit-rate dimensions must agree");
        }

        initialize(
            w, [&](idx i, idx j) { return C.L(j, i); }, [&](idx i, idx j) { return C.L(i, j); });
    }

    template <typename RNG>
    [[nodiscard]] idx sample(idx i, RNG &random) {
        if (i >= n_) {
            throw std::out_of_range("entrance index is outside the factor");
        }

        idx j = i;
        while (true) {
            const idx choice = upper_draw_[j](random);
            if (choice == 0) {
                break;
            }
            j += choice;
        }
        while (true) {
            const idx choice = lower_draw_[j](random);
            if (choice == j) {
                return j;
            }
            j = choice;
        }
    }

    /// Draw many exchangeable walkers and return their pre-exit counts.
    template <typename RNG>
    [[nodiscard]] array<idx> sample(idx i, idx walkers, RNG &random) const {
        if (i >= n_) {
            throw std::out_of_range("entrance index is outside the factor");
        }

        array<idx> at_state(n_, 0), turning(n_, 0), pre_exit(n_, 0);
        at_state[i] = walkers;
        for (idx j = i; j < n_; ++j) {
            if (at_state[j] == 0) {
                continue;
            }
            const array<idx> count = detail::multinomial(at_state[j], upper_weights_[j], random);
            turning[j] += count[0];
            for (idx choice = 1; choice < count.size(); ++choice) {
                at_state[j + choice] += count[choice];
            }
        }

        at_state = std::move(turning);
        for (idx j = n_; j-- > 0;) {
            if (at_state[j] == 0) {
                continue;
            }
            const array<idx> count = detail::multinomial(at_state[j], lower_weights_[j], random);
            for (idx k = 0; k < j; ++k) {
                at_state[k] += count[k];
            }
            pre_exit[j] += count[j];
        }
        return pre_exit;
    }

  private:
    template <typename Upper, typename Lower>
    void initialize(view<const real> w, Upper U, Lower L) {
        // z = U 1 = L^{-1} w.
        num::vec z(n_, 0.0);
        for (idx j = 0; j < n_; ++j) {
            for (idx k = j; k < n_; ++k) {
                z[j] += U(j, k);
            }
        }

        upper_weights_.reserve(n_);
        lower_weights_.reserve(n_);
        for (idx j = 0; j < n_; ++j) {
            const real U_jj = U(j, j);
            if (!(U_jj > 0.0) || !(L(j, j) > 0.0)) {
                throw std::invalid_argument("factor sampling requires positive pivots");
            }

            // Stop at j with weight z_j, or move upward to k with weight -U_jk.
            num::vec upper(n_ - j, 0.0);
            upper[0] = detail::nonnegative(z[j], U_jj);
            for (idx k = j + 1; k < n_; ++k) {
                upper[k - j] = detail::nonnegative(-U(j, k), U_jj);
            }
            upper_weights_.push_back(std::move(upper));

            // Return j with weight w_j, or move downward to k with weight -L_jk z_k.
            num::vec lower(j + 1, 0.0);
            if (z[j] > 0.0) {
                const real scale = std::abs(L(j, j) * z[j]);
                for (idx k = 0; k < j; ++k) {
                    lower[k] = detail::nonnegative(-L(j, k) * z[k], scale);
                }
                lower[j] = detail::nonnegative(w[j], scale);
            } else {
                // This index cannot terminate the upper walk.
                lower[j] = 1.0;
            }
            lower_weights_.push_back(std::move(lower));
        }
        prepare_draws();
    }

    void prepare_draws() {
        upper_draw_.reserve(n_);
        lower_draw_.reserve(n_);
        for (idx j = 0; j < n_; ++j) {
            upper_draw_.emplace_back(upper_weights_[j].span());
            lower_draw_.emplace_back(lower_weights_[j].span());
        }
    }

    idx n_;
    array<num::vec> upper_weights_;
    array<num::vec> lower_weights_;
    array<num::categorical_sampler> upper_draw_;
    array<num::categorical_sampler> lower_draw_;
};

} // namespace subsweep
