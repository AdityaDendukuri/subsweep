// compare inverse-row and triangular-factor sampling for the same exit law
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <subsweep.hpp>

using namespace subsweep;

namespace {

num::spmat rate_matrix(idx n) {
    array<idx> rows, columns;
    array<real> values;
    for (idx i = 0; i < n; ++i) {
        real diagonal = 0.1 + 0.001 * static_cast<real>(i + 1);
        for (idx j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            real rate = 0.01 + 0.001 * static_cast<real>((7 * i + 11 * j) % 17);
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

template <typename Work>
double elapsed(Work work) {
    auto start = std::chrono::steady_clock::now();
    work();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main(int argc, char **argv) {
    idx draws = argc > 1 ? std::stoul(argv[1]) : 100000;
    std::cout << "states,draws,solve_individual,factor_individual,solve_population,"
                 "factor_population\n";
    for (idx n : {idx{32}, idx{64}, idx{128}, idx{256}, idx{512}}) {
        num::spmat R = rate_matrix(n);
        num::vec<real> w = exit_rates(R);
        auto LU = num::lu(R, num::no_pivot);
        idx entrance = n / 2;

        num::vec<real> e_i(n, 0.0);
        e_i[entrance] = 1.0;
        num::rng solve_individual_random(3), factor_individual_random(3),
            solve_population_random(3), factor_population_random(3);
        idx checksum = 0;

        double solve_individual_time = elapsed([&] {
            num::vec<real> Z_i = num::solve(num::transpose(LU), e_i);
            num::vec<real> p = last_interior_law(Z_i.span(), w.span());
            num::categorical_sampler sample(p.span());
            for (idx draw = 0; draw < draws; ++draw) {
                checksum += sample(solve_individual_random);
            }
        });

        double factor_individual_time = elapsed([&] {
            factor_sampler sampler(LU, w.span());
            for (idx draw = 0; draw < draws; ++draw) {
                checksum += sampler.sample_last_interior(entrance, factor_individual_random);
            }
        });

        double solve_population_time = elapsed([&] {
            num::vec<real> Z_i = num::solve(num::transpose(LU), e_i);
            num::vec<real> p = last_interior_law(Z_i.span(), w.span());
            array<idx> count =
                sample_last_interior_counts(p.span(), draws, solve_population_random);
            for (idx j = 0; j < n; ++j) {
                checksum += j * count[j];
            }
        });

        double factor_population_time = elapsed([&] {
            factor_sampler sampler(LU, w.span());
            array<idx> count =
                sampler.sample_last_interior_counts(entrance, draws, factor_population_random);
            for (idx j = 0; j < n; ++j) {
                checksum += j * count[j];
            }
        });

        std::cout << n << ',' << draws << ',' << std::setprecision(10) << solve_individual_time
                  << ',' << factor_individual_time << ',' << solve_population_time << ','
                  << factor_population_time << '\n';
        if (checksum == 0) {
            return 1;
        }
    }

    idx n = argc > 2 ? std::stoul(argv[2]) : 256;
    num::spmat R = rate_matrix(n);
    num::vec<real> w = exit_rates(R);
    auto LU = num::lu(R, num::no_pivot);
    std::cout << "\nentrances,states,draws,solve_individual,factor_individual\n";
    array<idx> entrance_counts{idx{1}, idx{4}, idx{16}, idx{64}};
    if (n > 64) {
        entrance_counts.push_back(n);
    }
    for (idx entrances : entrance_counts) {
        array<idx> entrance(entrances);
        for (idx b = 0; b < entrances; ++b) {
            entrance[b] = b * n / entrances;
        }

        num::rng solve_random(5), factor_random(5);
        idx checksum = 0;
        double solve_time = elapsed([&] {
            array<num::categorical_sampler> laws;
            laws.reserve(entrances);
            for (idx i : entrance) {

                num::vec<real> e_i(n, 0.0);
                e_i[i] = 1.0;
                num::vec<real> Z_i = num::solve(num::transpose(LU), e_i);
                num::vec<real> p = last_interior_law(Z_i.span(), w.span());
                laws.emplace_back(p.span());
            }
            for (idx draw = 0; draw < draws; ++draw) {
                checksum += laws[draw % entrances](solve_random);
            }
        });

        double factor_time = elapsed([&] {
            factor_sampler sampler(LU, w.span());
            for (idx draw = 0; draw < draws; ++draw) {
                checksum += sampler.sample_last_interior(entrance[draw % entrances], factor_random);
            }
        });

        std::cout << entrances << ',' << n << ',' << draws << ',' << std::setprecision(10)
                  << solve_time << ',' << factor_time << '\n';
        if (checksum == 0) {
            return 1;
        }
    }

    n = 9;
    R = rate_matrix(n);
    w = exit_rates(R);
    LU = num::lu(R, num::no_pivot);
    idx entrance = n / 2;
    num::vec<real> e_i(n, 0.0);
    e_i[entrance] = 1.0;
    num::vec<real> Z_i = num::solve(num::transpose(LU), e_i);
    num::vec<real> Z2_i = num::solve(num::transpose(LU), Z_i);

    num::vec<real> first_time(n, 0.0);
    num::mat<real> second_time(n, n, 0.0);
    for (idx l = entrance; l < n; ++l) {
        first_time[l] = u_chain_duration_contribution(LU, entrance, l);
        for (idx j = 0; j <= l; ++j) {
            second_time(l, j) = l_chain_duration_contribution(LU, l, j);
        }
    }

    factor_sampler time_sampler(LU, w);
    num::rng time_random(17);
    array<idx> time_count(n, 0);
    num::vec<real> time_sum(n, 0.0), time_square_sum(n, 0.0);
    for (idx draw = 0; draw < draws; ++draw) {
        idx l = time_sampler.sample_u_chain_exit(entrance, time_random);
        idx j = time_sampler.sample_l_chain_exit(l, time_random);
        real value = first_time[l] + second_time(l, j);
        ++time_count[j];
        time_sum[j] += value;
        time_square_sum[j] += value * value;
    }

    std::cout << "\nlast_state,samples,two_solve_mean,factor_sample_mean,standard_error\n";
    for (idx j = 0; j < n; ++j) {
        real exact = conditional_expected_sweep_duration(Z_i, Z2_i, j);
        real empirical = time_sum[j] / static_cast<real>(time_count[j]);
        real variance = std::max(real{0.0}, time_square_sum[j] / static_cast<real>(time_count[j]) -
                                                empirical * empirical);
        real standard_error = std::sqrt(variance / static_cast<real>(time_count[j]));
        std::cout << j << ',' << time_count[j] << ',' << std::setprecision(10) << exact << ','
                  << empirical << ',' << standard_error << '\n';
    }
}
