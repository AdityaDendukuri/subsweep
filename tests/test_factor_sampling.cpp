/// @file tests/test_factor_sampling.cpp
/// @brief Exact LU and Cholesky sampling of the last state before exit.

#include "check.hpp"
#include <subsweep.hpp>

using namespace subsweep;

namespace {

num::spmat nonsymmetric_rate_matrix(idx n) {
    array<idx> rows, columns;
    array<real> values;
    for (idx i = 0; i < n; ++i) {
        real diagonal = 0.2 + 0.05 * static_cast<real>(i);
        for (idx j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            const real rate = 0.1 + 0.03 * static_cast<real>((3 * i + 2 * j) % 7);
            rows.push_back(i);
            columns.push_back(j);
            values.push_back(-rate);
            diagonal += rate;
        }
        rows.push_back(i);
        columns.push_back(i);
        values.push_back(diagonal);
    }
    return num::spmat::from_triplets(n, n, rows, columns, values);
}

num::spmat symmetric_rate_matrix(idx n) {
    array<idx> rows, columns;
    array<real> values;
    num::vec diagonal(n, 0.0);
    for (idx i = 0; i < n; ++i) {
        diagonal[i] = 0.15 + 0.04 * static_cast<real>(i);
    }
    for (idx i = 0; i < n; ++i) {
        for (idx j = i + 1; j < n; ++j) {
            const real rate = 0.1 + 0.02 * static_cast<real>((i + 2 * j) % 5);
            rows.insert(rows.end(), {i, j});
            columns.insert(columns.end(), {j, i});
            values.insert(values.end(), {-rate, -rate});
            diagonal[i] += rate;
            diagonal[j] += rate;
        }
    }
    for (idx i = 0; i < n; ++i) {
        rows.push_back(i);
        columns.push_back(i);
        values.push_back(diagonal[i]);
    }
    return num::spmat::from_triplets(n, n, rows, columns, values);
}

template <typename Factor>
void compare_samples(const num::spmat &R, const Factor &factor, const char *name) {
    const idx n = R.n_rows(), entrance = n / 2, draws = 300000;
    const num::vec w = exit_rates(R);
    pre_exit_walk walk(factor, w);

    num::vec e_i(n, 0.0);
    e_i[entrance] = 1.0;
    num::vec Z_i(n, 0.0);
    num::solve(num::transpose(factor), e_i, Z_i);
    const num::vec expected = pre_exit_law(Z_i, w);

    num::rng individual_random(7), aggregate_random(11);
    array<idx> individual_count(n, 0);
    for (idx draw = 0; draw < draws; ++draw) {
        ++individual_count[walk.sample(entrance, individual_random)];
    }
    const array<idx> aggregate_count = walk.sample(entrance, draws, aggregate_random);

    idx aggregate_total = 0;
    for (idx j = 0; j < n; ++j) {
        aggregate_total += aggregate_count[j];
        check::close(static_cast<real>(individual_count[j]) / draws, expected[j],
                     std::string(name) + ": individual frequency", 5e-3);
        check::close(static_cast<real>(aggregate_count[j]) / draws, expected[j],
                     std::string(name) + ": unordered frequency", 5e-3);
    }
    check::that(aggregate_total == draws, std::string(name) + ": every walker exits");
    check::done(name);
}

} // namespace

int main() {
    std::printf("factor sampling\n");

    const num::spmat nonsymmetric = nonsymmetric_rate_matrix(9);
    const auto LU = num::lu(nonsymmetric, num::no_pivot);
    compare_samples(nonsymmetric, LU, "no-pivot LU");

    const num::spmat symmetric = symmetric_rate_matrix(9);
    const auto C = num::cholesky(num::assume_spd(num::dense(symmetric)));
    compare_samples(symmetric, C, "Cholesky");

    return check::report("factor sampling");
}
