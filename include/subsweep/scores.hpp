// State-removal scores from Section 3 of the paper.
#pragma once

#include "container/vector.hpp"
#include "core/types.hpp"
#include "linear/factorization/factor.hpp"
#include "linear/factorization/probed_inverse_diagonal.hpp"
#include <stdexcept>

namespace subsweep {

using num::idx;
using num::real;
using num::view;

// v_j = R_jj u_j - rho_j.
[[nodiscard]] inline num::vec expected_visit_scores(view<const real> total_rates,
                                                    view<const real> u, view<const real> rho) {
    if (total_rates.size() != u.size() || u.size() != rho.size()) {
        throw std::invalid_argument("R_jj, u, and rho must have the same size");
    }
    num::vec score(u.size(), 0.0);
    for (idx j = 0; j < u.size(); ++j) {
        score[j] = total_rates[j] * u[j] - rho[j];
    }
    return score;
}

// ell_j = u_j (Z 1)_j / Z_jj.
[[nodiscard]] inline num::vec cut_time_scores(view<const real> u, view<const real> Z1,
                                              view<const real> diagonal_Z) {
    if (u.size() != Z1.size() || u.size() != diagonal_Z.size()) {
        throw std::invalid_argument("u, Z 1, and diag(Z) must have the same size");
    }
    num::vec score(u.size(), 0.0);
    for (idx j = 0; j < u.size(); ++j) {
        score[j] = diagonal_Z[j] > 0.0 ? u[j] * Z1[j] / diagonal_Z[j] : 0.0;
    }
    return score;
}

// Sparse cut-time scores. The inverse diagonal is estimated with the AC2
// approximate-Cholesky construction and Gaussian probes implemented by
// num::inverse_diagonal; `options.probes` controls the estimator variance.
template <num::retained_factorization Factor>
[[nodiscard]] num::vec approximate_cut_time_scores(const Factor &Z, const num::spmat &R,
                                                   const num::vec &rho,
                                                   num::inverse_diagonal_options options = {},
                                                   view<const real> symmetrizer = {}) {
    if (rho.size() != R.n_rows()) {
        throw std::invalid_argument("rho must have one entry per row of R");
    }
    const num::vec u = num::solve(num::transpose(Z), rho);
    const num::vec Z1 = num::solve(Z, num::vec(R.n_rows(), 1.0));
    const num::vec diagonal_Z = num::inverse_diagonal(Z, R, symmetrizer, options);
    return cut_time_scores(u, Z1, diagonal_Z);
}

} // namespace subsweep
