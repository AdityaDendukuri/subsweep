// Laplace-domain composition across a recorded sequence of finite subnetworks.
#pragma once

#include "container/vector.hpp"
#include "core/types.hpp"
#include "linear/solvers/auto_resolvent.hpp"
#include "linear/sparse/sparse.hpp"
#include <stdexcept>
#include <utility>

namespace subsweep {

// T maps the solution on this stage to the entrance vector of the next one.
// It is empty for the last stage.
struct laplace_stage {
    num::spmat R;
    num::spmat T;

    explicit laplace_stage(num::spmat local)
        : R(std::move(local)),
          T(num::spmat::from_triplets(0, 0, num::array<num::idx>{}, num::array<num::idx>{},
                                      num::array<num::real>{})) {}

    laplace_stage(num::spmat local, num::spmat transfer)
        : R(std::move(local)), T(std::move(transfer)) {}

    explicit laplace_stage(const num::mat &local) : laplace_stage(to_sparse(local)) {}

  private:
    [[nodiscard]] static num::spmat to_sparse(const num::mat &A) {
        num::array<num::idx> rows, columns;
        num::array<num::real> values;
        for (num::idx i = 0; i < A.rows(); ++i) {
            for (num::idx j = 0; j < A.cols(); ++j) {
                if (A(i, j) != 0.0) {
                    rows.push_back(i);
                    columns.push_back(j);
                    values.push_back(A(i, j));
                }
            }
        }
        return num::spmat::from_triplets(A.rows(), A.cols(), rows, columns, values);
    }
};

// Evaluate the composed local densities at `time`. The contour calls the
// supplied accumulator once for each complex shift and quadrature weight.
template <typename Contour>
[[nodiscard]] num::array<num::vec> reconstruct_laplace(num::view<const laplace_stage> stages,
                                                       num::idx initial_row, num::real time,
                                                       Contour &&contour) {
    if (stages.empty() || !(time > 0.0) || initial_row >= stages.front().R.n_rows()) {
        throw std::invalid_argument(
            "Laplace reconstruction needs stages, time, and an initial row");
    }
    num::array<num::auto_resolvent_solver> resolvent;
    num::array<num::vec> result;
    for (num::idx r = 0; r < stages.size(); ++r) {
        const auto &stage = stages[r];
        if (stage.R.n_rows() != stage.R.n_cols()) {
            throw std::invalid_argument("each R must be square");
        }
        if (r + 1 < stages.size() && (stage.T.n_rows() != stages[r + 1].R.n_rows() ||
                                      stage.T.n_cols() != stage.R.n_rows())) {
            throw std::invalid_argument("T must map one stage to the next");
        }
        resolvent.emplace_back(num::scaled(num::transpose(stage.R), -1.0));
        result.emplace_back(stage.R.n_rows(), 0.0);
    }

    contour(time, [&](num::cplx shift, num::cplx weight) {
        num::array<num::cplx> rho(stages.front().R.n_rows(), 0.0);
        rho[initial_row] = 1.0;
        for (num::idx r = 0; r < stages.size(); ++r) {
            resolvent[r].factorize(shift);
            num::array<num::cplx> local;
            resolvent[r].solve(rho, local);
            for (num::idx i = 0; i < local.size(); ++i) {
                result[r][i] += (weight * local[i]).real();
            }
            if (r + 1 == stages.size()) {
                break;
            }
            rho.assign(stages[r + 1].R.n_rows(), 0.0);
            const num::spmat &T = stages[r].T;
            for (num::idx i = 0; i < T.n_rows(); ++i) {
                for (num::idx entry = T.row_ptr()[i]; entry < T.row_ptr()[i + 1]; ++entry) {
                    rho[i] += T.values()[entry] * local[T.col_idx()[entry]];
                }
            }
        }
    });
    return result;
}

} // namespace subsweep
