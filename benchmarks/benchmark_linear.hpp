#pragma once

#include "blas/matrix_ops.hpp"
#include "linear/factorization/lu.hpp"
#include <stdexcept>

namespace subsweep::benchmarks {

inline num::mat<num::real>
external_blas_transpose_solve(const num::lu_result<num::real> &factor,
                              const num::mat<num::real> &right_hand_sides) {
    if (!factor.swaps.empty() || factor.size() != right_hand_sides.rows())
        throw std::invalid_argument("external BLAS solve requires an unpivoted matching factor");
    num::mat<num::real> result = right_hand_sides;
    const num::idx n = factor.size(), nrhs = right_hand_sides.cols();
    num::blas::trsm_left(factor.LU.data(), n, result.data(), nrhs, n, nrhs, true, true, false);
    num::blas::trsm_left(factor.LU.data(), n, result.data(), nrhs, n, nrhs, false, true, true);
    return result;
}

} // namespace subsweep::benchmarks
