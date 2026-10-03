// sample X_{tau-} by walking through triangular M-matrix factors
#pragma once

#include "linear/factorization/cholesky.hpp"
#include "linear/factorization/lu.hpp"
#include "stochastic/categorical.hpp"
#include "subsweep/exit.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

using num::real;

namespace subsweep {

namespace detail {

inline real nonnegative(real value, real scale) {
    real tolerance = 1e-12 * std::max(real{1.0}, scale);
    if (value < -tolerance) {
        throw std::invalid_argument(
            "factor sampling requires nonpositive off-diagonal factor entries");
    }
    return std::max(real{0.0}, value);
}

} // namespace detail

// exact two-stage samples of X_{tau-} from triangular factors of R
class two_stage_sampler {
  public:
    two_stage_sampler(const num::lu_result<real> &LU, view<const real> w) : n_(LU.size()) {
        if (w.size() != n_ || LU.singular) {
            throw std::invalid_argument("factor and exit-rate dimensions must agree");
        }
        initialize(
            w, [&](idx i, idx j) { return LU.LU(i, j); },
            [&](idx i, idx j) { return i == j ? real{1.0} : LU.LU(i, j); });
    }

    two_stage_sampler(const num::cholesky_result &C, view<const real> w) : n_(C.L.rows()) {
        if (w.size() != n_ || C.L.cols() != n_ || !C.positive_definite) {
            throw std::invalid_argument("factor and exit-rate dimensions must agree");
        }

        initialize(
            w, [&](idx i, idx j) { return C.L(j, i); }, [&](idx i, idx j) { return C.L(i, j); });
    }

    // the upward walk from i: stop at l with probability z_l / U_ll, or move to k > l
    template <typename RNG>
    [[nodiscard]] idx first_stage(idx i, RNG &random) {
        if (i >= n_) {
            throw std::out_of_range("entrance index is outside the factor");
        }
        idx l = i;
        while (idx choice = upper_draw_[l](random)) {
            l += choice;
        }
        return l;
    }

    // the downward walk from l: return j with probability w_j / (L_jj z_j), or move to k < j
    template <typename RNG>
    [[nodiscard]] idx second_stage(idx l, RNG &random) {
        idx j = l;
        while (true) {
            idx choice = lower_draw_[j](random);
            if (choice == j) {
                return j;
            }
            j = choice;
        }
    }

    // X_{tau-} from X_0 = i
    template <typename RNG>
    [[nodiscard]] idx sample(idx i, RNG &random) {
        return second_stage(first_stage(i, random), random);
    }

    // draw many exchangeable walkers and return their last-internal-state counts
    template <typename RNG>
    [[nodiscard]] array<idx> sample_counts(idx i, idx walkers, RNG &random) const {
        if (i >= n_) {
            throw std::out_of_range("entrance index is outside the factor");
        }

        array<idx> entrance(n_, 0);
        entrance[i] = walkers;
        return sample_counts(entrance, random);
    }

    // the same two stages for a population distributed over the entrance indices
    template <typename RNG>
    [[nodiscard]] array<idx> sample_counts(view<const idx> entrance, RNG &random) const {
        if (entrance.size() != n_) {
            throw std::invalid_argument("entrance counts must have one entry per factor index");
        }

        array<idx> at_state(entrance.begin(), entrance.end());
        array<idx> intermediate(n_, 0), pre_exit(n_, 0);
        for (idx j = 0; j < n_; ++j) {
            if (at_state[j] == 0) {
                continue;
            }
            array<idx> count = detail::sample_counts(upper_weights_[j], at_state[j], random);
            intermediate[j] += count[0];
            for (idx choice = 1; choice < count.size(); ++choice) {
                at_state[j + choice] += count[choice];
            }
        }

        at_state = std::move(intermediate);
        for (idx j = n_; j-- > 0;) {
            if (at_state[j] == 0) {
                continue;
            }
            array<idx> count = detail::sample_counts(lower_weights_[j], at_state[j], random);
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
        // z = U 1 = L^{-1} w
        num::vec<real> z(n_, 0.0);
        for (idx j = 0; j < n_; ++j) {
            for (idx k = j; k < n_; ++k) {
                z[j] += U(j, k);
            }
        }

        upper_weights_.reserve(n_);
        lower_weights_.reserve(n_);
        for (idx j = 0; j < n_; ++j) {
            real U_jj = U(j, j);
            if (!(U_jj > 0.0) || !(L(j, j) > 0.0)) {
                throw std::invalid_argument("factor sampling requires positive pivots");
            }

            // stop at j with weight z_j, or move upward to k with weight -U_jk
            num::vec<real> upper(n_ - j, 0.0);
            upper[0] = detail::nonnegative(z[j], U_jj);
            for (idx k = j + 1; k < n_; ++k) {
                upper[k - j] = detail::nonnegative(-U(j, k), U_jj);
            }
            upper_weights_.push_back(std::move(upper));

            // return j with weight w_j, or move downward to k with weight -L_jk z_k
            num::vec<real> lower(j + 1, 0.0);
            if (z[j] > 0.0) {
                real scale = std::abs(L(j, j) * z[j]);
                for (idx k = 0; k < j; ++k) {
                    lower[k] = detail::nonnegative(-L(j, k) * z[k], scale);
                }
                lower[j] = detail::nonnegative(w[j], scale);
            } else {
                // this index cannot terminate the upper walk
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
    array<num::vec<real>> upper_weights_;
    array<num::vec<real>> lower_weights_;
    array<num::categorical_sampler> upper_draw_;
    array<num::categorical_sampler> lower_draw_;
};

namespace detail {

// x with L x = b, for the unit lower factor of a packed LU; `transpose` solves L^T x = b
inline num::vec<real> unit_lower_solve(const num::mat<real> &LU, num::vec<real> x, bool transpose) {
    idx n = LU.rows();
    if (!transpose) {
        for (idx r = 0; r < n; ++r) {
            for (idx k = 0; k < r; ++k) {
                x[r] -= LU(r, k) * x[k];
            }
        }
    } else {
        for (idx r = n; r-- > 0;) {
            for (idx k = r + 1; k < n; ++k) {
                x[r] -= LU(k, r) * x[k];
            }
        }
    }
    return x;
}

// x with U x = b, for the upper factor of a packed LU; `transpose` solves U^T x = b
inline num::vec<real> upper_solve(const num::mat<real> &LU, num::vec<real> x, bool transpose) {
    idx n = LU.rows();
    if (!transpose) {
        for (idx r = n; r-- > 0;) {
            for (idx k = r + 1; k < n; ++k) {
                x[r] -= LU(r, k) * x[k];
            }
            x[r] /= LU(r, r);
        }
    } else {
        for (idx r = 0; r < n; ++r) {
            for (idx k = 0; k < r; ++k) {
                x[r] -= LU(k, r) * x[k];
            }
            x[r] /= LU(r, r);
        }
    }
    return x;
}

inline num::vec<real> unit_vector(idx n, idx k) {
    num::vec<real> e(n, 0.0);
    e[k] = 1.0;
    return e;
}

} // namespace detail

// T^up_il = -d/ds log[U_s^{-1}]_il at s = 0, for R + sI = L_s U_s with L_s unit
// lower. With X = L^{-1} U^{-1}, T^up_il = sum_{k<=l} (U^{-1})_ik X_kl / (U^{-1})_il
[[nodiscard]] inline real first_stage_time(const num::lu_result<real> &LU, idx i, idx l) {
    const num::mat<real> &F = LU.LU;
    idx n = LU.size();
    num::vec<real> U_row = detail::upper_solve(F, detail::unit_vector(n, i), true);
    num::vec<real> U_column = detail::upper_solve(F, detail::unit_vector(n, l), false);
    num::vec<real> X_column = detail::unit_lower_solve(F, U_column, false);
    real sum = 0.0;
    for (idx k = 0; k <= l; ++k) {
        sum += U_row[k] * X_column[k];
    }
    return sum / U_row[l];
}

// T^down_lj = -d/ds log[L_s^{-1}]_lj at s = 0, which is
// sum_{k<l} X_lk (L^{-1})_kj / (L^{-1})_lj
[[nodiscard]] inline real second_stage_time(const num::lu_result<real> &LU, idx l, idx j) {
    const num::mat<real> &F = LU.LU;
    idx n = LU.size();
    num::vec<real> X_row =
        detail::upper_solve(F, detail::unit_lower_solve(F, detail::unit_vector(n, l), true), true);
    num::vec<real> L_column = detail::unit_lower_solve(F, detail::unit_vector(n, j), false);
    real sum = 0.0;
    for (idx k = 0; k < l; ++k) {
        sum += X_row[k] * L_column[k];
    }
    return sum / L_column[l];
}

// E[tau | X_0=i, X_{tau-}=j] = sum_l pi(l | i, j) (T^up_il + T^down_lj), with
// pi(l | i, j) = (U^{-1})_il (L^{-1})_lj / Z_ij
[[nodiscard]] inline real conditional_expected_exit_time(const num::lu_result<real> &LU, idx i, idx j) {
    const num::mat<real> &F = LU.LU;
    idx n = LU.size();
    num::vec<real> U_row = detail::upper_solve(F, detail::unit_vector(n, i), true);
    num::vec<real> L_column = detail::unit_lower_solve(F, detail::unit_vector(n, j), false);
    real Z_ij = 0.0, sum = 0.0;
    for (idx l = std::max(i, j); l < n; ++l) {
        real weight = U_row[l] * L_column[l];
        if (weight != 0.0) {
            Z_ij += weight;
            sum += weight * (first_stage_time(LU, i, l) + second_stage_time(LU, l, j));
        }
    }
    return Z_ij > 0.0 ? sum / Z_ij : 0.0;
}

} // namespace subsweep
