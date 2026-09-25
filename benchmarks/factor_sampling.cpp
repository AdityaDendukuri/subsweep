// Compare inverse-row and triangular-factor sampling for the same exit law.
#include <algorithm>
#include <chrono>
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
            const real rate = 0.01 + 0.001 * static_cast<real>((7 * i + 11 * j) % 17);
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
    const auto start = std::chrono::steady_clock::now();
    work();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main(int argc, char **argv) {
    const idx draws = argc > 1 ? std::stoul(argv[1]) : 100000;
    std::cout << "states,draws,inverse_law,factor_individual,factor_aggregate\n";
    for (idx n : {idx{32}, idx{64}, idx{128}, idx{256}, idx{512}}) {
        const num::spmat R = rate_matrix(n);
        const num::vec w = exit_rates(R);
        const auto LU = num::lu(R, num::no_pivot);
        const idx entrance = n / 2;

        num::vec e_i(n, 0.0);
        e_i[entrance] = 1.0;
        num::rng inverse_random(3), walk_random(3), count_random(3);
        idx checksum = 0;

        const double inverse_time = elapsed([&] {
            const num::vec Z_i = num::solve(num::transpose(LU), e_i);
            const num::vec p = pre_exit_law(Z_i.span(), w.span());
            num::categorical_sampler sample(p.span());
            for (idx draw = 0; draw < draws; ++draw) {
                checksum += sample(inverse_random);
            }
        });

        const double individual_time = elapsed([&] {
            pre_exit_walk walk(LU, w.span());
            for (idx draw = 0; draw < draws; ++draw) {
                checksum += walk.sample(entrance, walk_random);
            }
        });

        const double aggregate_time = elapsed([&] {
            const pre_exit_walk walk(LU, w.span());
            const array<idx> count = walk.sample(entrance, draws, count_random);
            for (idx j = 0; j < n; ++j) {
                checksum += j * count[j];
            }
        });

        std::cout << n << ',' << draws << ',' << std::setprecision(10) << inverse_time << ','
                  << individual_time << ',' << aggregate_time << '\n';
        if (checksum == 0) {
            return 1;
        }
    }
}
