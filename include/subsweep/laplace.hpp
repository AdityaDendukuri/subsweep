// Laplace-domain composition across a recorded sequence of finite subnetworks
#pragma once

#include "container/vector.hpp"
#include "core/types.hpp"
#include "linear/solvers/auto_resolvent.hpp"
#include "linear/sparse/sparse.hpp"
#include "quadrature/talbot.hpp"
#include <algorithm>
#include <exception>
#include <stdexcept>

namespace subsweep {

using num::real;

// a probability on the listed states
template <typename State>
struct distribution {
    num::array<State> states;
    num::vec<real> probability;
};

// the nonnegative part of a reconstructed density, normalized when asked
inline void clip_density(num::vec<real> &probability, bool normalize) {
    num::real mass = 0.0;
    for (num::real &value : probability) {
        value = std::max(num::real{0.0}, value);
        mass += value;
    }
    if (normalize && mass > 0.0) {
        for (num::real &value : probability) {
            value /= mass;
        }
    }
}

// R of one subnetwork, and the transfer T to the next, empty for the last
struct sweep_transform {
    num::spmat R;
    num::spmat T = num::spmat::from_triplets(0, 0, {}, {}, {});
};

// Reconstruct several contours while reusing every subnetwork's symbolic resolvent analysis.
[[nodiscard]] inline num::array<num::array<num::vec<real>>>
inverse_laplace_batch(num::view<const sweep_transform> transforms, num::idx initial_row,
                      num::view<const num::array<num::contour_node>> contours,
                      num::auto_resolvent_options options = {}) {
    if (transforms.empty() || contours.empty() || initial_row >= transforms.front().R.n_rows()) {
        throw std::invalid_argument(
            "Laplace reconstruction needs transforms, contours, and an initial row");
    }
    for (const auto &nodes : contours) {
        if (nodes.empty())
            throw std::invalid_argument("Laplace reconstruction contours cannot be empty");
    }

    // The resolvent of -R_k^T for each subnetwork. Its symbolic analysis is shared by all nodes.
    num::array<num::auto_resolvent> resolvent;
    num::array<num::vec<real>> result_template;
    for (num::idx k = 0; k < transforms.size(); ++k) {
        const auto &[R, T] = transforms[k];
        if (R.n_rows() != R.n_cols()) {
            throw std::invalid_argument("each R must be square");
        }
        if (k + 1 < transforms.size() &&
            (T.n_rows() != transforms[k + 1].R.n_rows() || T.n_cols() != R.n_rows())) {
            throw std::invalid_argument("T must map one sweep to the next");
        }
        resolvent.emplace_back(num::scaled(num::transpose(R), -1.0), options);
        result_template.emplace_back(R.n_rows(), 0.0);
    }

    auto evaluate = [&](const num::contour_node &node) {
        const auto &[s, weight] = node;
        auto local = result_template;
        num::vec<num::cplx> a(transforms.front().R.n_rows(), 0.0);
        a[initial_row] = 1.0;
        for (num::idx k = 0; k < transforms.size(); ++k) {
            num::vec<num::cplx> x;
            num::solve(num::shift(resolvent[k], s), a, x);
            for (num::idx i = 0; i < x.size(); ++i) {
                local[k][i] = (weight * x[i]).real();
            }
            if (k + 1 == transforms.size()) {
                break;
            }
            const num::spmat &T = transforms[k].T;
            a = num::vec<num::cplx>(T.n_rows(), 0.0);
            for (num::idx i = 0; i < T.n_rows(); ++i) {
                for (num::idx entry = T.row_ptr()[i]; entry < T.row_ptr()[i + 1]; ++entry) {
                    a[i] += T.values()[entry] * x[T.col_idx()[entry]];
                }
            }
        }
        return local;
    };

    num::array<num::idx> contour_of_task, node_of_task;
    for (num::idx contour = 0; contour < contours.size(); ++contour) {
        for (num::idx node = 0; node < contours[contour].size(); ++node) {
            contour_of_task.push_back(contour);
            node_of_task.push_back(node);
        }
    }

    // All (contour, node) pairs are independent. The final sum retains node order.
    num::array<num::array<num::vec<real>>> contribution(contour_of_task.size());
    num::array<std::exception_ptr> failure(contour_of_task.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (num::idx task = 0; task < contour_of_task.size(); ++task) {
        try {
            contribution[task] = evaluate(contours[contour_of_task[task]][node_of_task[task]]);
        } catch (...) {
            failure[task] = std::current_exception();
        }
    }

    num::array<num::array<num::vec<real>>> result(contours.size(),
                                                  num::array<num::vec<real>>(result_template));
    for (num::idx task = 0; task < contribution.size(); ++task) {
        if (failure[task]) {
            std::rethrow_exception(failure[task]);
        }
        const num::idx contour = contour_of_task[task];
        for (num::idx k = 0; k < contribution[task].size(); ++k) {
            for (num::idx i = 0; i < contribution[task][k].size(); ++i) {
                result[contour][k][i] += contribution[task][k][i];
            }
        }
    }
    return result;
}

// The local densities of each subnetwork at one contour.
[[nodiscard]] inline num::array<num::vec<real>>
inverse_laplace(num::view<const sweep_transform> transforms, num::idx initial_row,
                num::view<const num::contour_node> nodes,
                num::auto_resolvent_options options = {}) {
    num::array<num::array<num::contour_node>> contours;
    contours.emplace_back(nodes.begin(), nodes.end());
    return std::move(inverse_laplace_batch(transforms, initial_row, contours, options).front());
}

} // namespace subsweep
