// exact LU and Cholesky sampling of the last state before exit

#include "check.hpp"
#include "kernel/dense.hpp"
#include "linear/matrix_utils.hpp"
#include <limits>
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
            real rate = 0.1 + 0.03 * static_cast<real>((3 * i + 2 * j) % 7);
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
    num::vec<real> diagonal(n, 0.0);
    for (idx i = 0; i < n; ++i) {
        diagonal[i] = 0.15 + 0.04 * static_cast<real>(i);
    }
    for (idx i = 0; i < n; ++i) {
        for (idx j = i + 1; j < n; ++j) {
            real rate = 0.1 + 0.02 * static_cast<real>((i + 2 * j) % 5);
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
    idx n = R.n_rows(), entrance = n / 2, draws = 300000;
    num::vec<real> w = exit_rates(R);
    factor_sampler sampler(factor, w);

    auto e_i = num::unit_vector(n, entrance);
    num::vec<real> Z_i(n, 0.0);
    num::solve(num::transpose(factor), e_i, Z_i);
    num::vec<real> expected = last_interior_distr(Z_i, w);

    num::rng individual_random(7), aggregate_random(11);
    array<idx> individual_count(n, 0);
    for (idx draw = 0; draw < draws; ++draw) {
        ++individual_count[sampler.sample_last_interior(entrance, individual_random)];
    }
    array<idx> aggregate_count =
        sampler.sample_last_interior_counts(entrance, draws, aggregate_random);

    idx aggregate_total = 0;
    for (idx j = 0; j < n; ++j) {
        aggregate_total += aggregate_count[j];
        check::close(static_cast<real>(individual_count[j]) / draws, expected[j],
                     std::string(name) + ": individual frequency", 5e-3);
        check::close(static_cast<real>(aggregate_count[j]) / draws, expected[j],
                     std::string(name) + ": population frequency", 5e-3);
    }
    check::that(aggregate_total == draws, std::string(name) + ": every walker exits");

    array<idx> entrance_count(n, 0);
    entrance_count[0] = 37;
    entrance_count[n - 1] = 63;
    array<idx> mixed_count = sampler.sample_last_interior_counts(entrance_count, aggregate_random);
    idx mixed_total = 0;
    for (idx count : mixed_count) {
        mixed_total += count;
    }
    check::that(mixed_total == 100, std::string(name) + ": mixed entrance counts are preserved");
    check::done(name);
}

// the factors give the sweep's E[tau | i, j] for every i and j, and the walks
// draw (l, j) with probability (U^{-1})_il (L^{-1})_lj w_j
void check_exit_times_from_factors(const num::spmat &R, const num::lu_result<real> &LU) {
    idx n = R.n_rows();
    num::vec<real> w = exit_rates(R);
    const num::mat<real> &F = LU.LU;
    for (idx i = 0; i < n; ++i) {
        auto e_i = num::unit_vector(n, i);
        num::vec<real> Z_i = num::solve(num::transpose(LU), e_i);
        num::vec<real> Z2_i = num::solve(num::transpose(LU), Z_i);
        for (idx j = 0; j < n; ++j) {
            check::close(conditional_expected_sweep_duration(LU, i, j),
                         conditional_expected_sweep_duration(Z_i, Z2_i, j),
                         "duration contributions: the factors give E[tau | i, j]", 1e-10);
        }
    }

    idx entrance = n / 3, draws = 300000;
    factor_sampler sampler(LU, w);
    num::rng random(5);
    num::mat<real> count(n, n, 0.0);
    for (idx draw = 0; draw < draws; ++draw) {
        idx l = sampler.sample_u_chain_exit(entrance, random);
        idx j = sampler.sample_l_chain_exit(l, random);
        count(l, j) += 1.0;
    }
    num::vec<real> U_row = num::unit_vector(n, entrance);
    num::kernel::trsm_upper_transpose_inplace(U_row.data(), 1, F.data(), n, n, 1);
    for (idx l = entrance; l < n; ++l) {
        for (idx j = 0; j <= l; ++j) {
            num::vec<real> L_column = num::unit_vector(n, j);
            num::kernel::trsm_unit_lower_inplace(L_column.data(), 1, F.data(), n, n, 1);
            check::close(count(l, j) / draws, U_row[l] * L_column[l] * w[j],
                         "two stages: (l, j) follows (U^{-1})_il (L^{-1})_lj w_j", 5e-3);
        }
    }

    // The differentiated factors associate a duration contribution with the same draw. Averaging
    // marks with the same last interior state must recover E[tau | i, j].
    array<idx> time_count(n, 0);
    num::vec<real> time_sum(n, 0.0), time_square_sum(n, 0.0);
    num::rng time_random(17);
    factor_sampler time_sampler = factor_sampler::with_duration_contributions(LU, w);
    for (idx draw = 0; draw < draws; ++draw) {
        factor_sweep_sample result = time_sampler.sample_with_duration(entrance, time_random);
        ++time_count[result.last_interior];
        time_sum[result.last_interior] += result.duration_contribution;
        time_square_sum[result.last_interior] +=
            result.duration_contribution * result.duration_contribution;
    }

    auto e_i = num::unit_vector(n, entrance);
    num::vec<real> Z_i = num::solve(num::transpose(LU), e_i);
    num::vec<real> Z2_i = num::solve(num::transpose(LU), Z_i);
    for (idx j = 0; j < n; ++j) {
        check::that(time_count[j] > 0, "duration-contribution sampling: every exit is observed");
        real samples = static_cast<real>(time_count[j]);
        real mean = time_sum[j] / samples;
        real variance = std::max(real{0.0}, time_square_sum[j] / samples - mean * mean);
        real tolerance = 7.0 * std::sqrt(variance / samples) + 2e-3;
        check::close(mean, conditional_expected_sweep_duration(Z_i, Z2_i, j),
                     "duration-contribution sampling: conditional averages are exact", tolerance);
    }
    check::done("exit times from factors");
}

void check_invalid_factors_are_rejected() {
    num::lu_result<real> factor;
    factor.LU = num::mat<real>(2, 2, 0.0);
    factor.LU(0, 0) = factor.LU(1, 1) = 1.0;
    factor.LU(0, 1) = 0.1;
    num::vec<real> w(2, 1.0);

    bool rejected = false;
    try {
        factor_sampler sampler(factor, w);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check::that(rejected, "factor sampling rejects a positive off-diagonal factor entry");

    factor.LU(0, 1) = std::numeric_limits<real>::quiet_NaN();
    rejected = false;
    try {
        factor_sampler sampler(factor, w);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check::that(rejected, "factor sampling rejects a non-finite factor entry");
    check::done("invalid factors");
}

} // namespace

int main() {
    std::printf("factor sampling\n");

    num::spmat nonsymmetric = nonsymmetric_rate_matrix(9);
    auto LU = num::lu(nonsymmetric, num::no_pivot);
    compare_samples(nonsymmetric, LU, "no-pivot LU");
    check_exit_times_from_factors(nonsymmetric, LU);

    num::spmat symmetric = symmetric_rate_matrix(9);
    auto C = num::cholesky(num::assume_spd(num::dense(symmetric)));
    compare_samples(symmetric, C, "Cholesky");
    check_invalid_factors_are_rejected();

    return check::report("factor sampling");
}
