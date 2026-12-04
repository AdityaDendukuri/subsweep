// Fresh inverse-row solves versus Woodbury updates after a rank-two change.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <subsweep.hpp>

using namespace subsweep;

namespace {

volatile double sink = 0.0;

num::spmat block_matrix(idx width, idx blocks, bool changed) {
    const idx n = width * blocks;
    array<idx> rows, columns;
    array<real> values;
    for (idx i = 0; i < n; ++i) {
        real diagonal = 1.0;
        for (idx j = 0; j < n; ++j) {
            if (i == j ||
                std::abs(static_cast<long>(i / width) - static_cast<long>(j / width)) > 1) {
                continue;
            }
            const real value = -0.002 * (1.0 + static_cast<real>((11 * i + 7 * j) % 5));
            rows.push_back(i);
            columns.push_back(j);
            values.push_back(value);
            diagonal -= value;
        }
        rows.push_back(i);
        columns.push_back(i);
        values.push_back(diagonal + (changed && i + 1 == n ? 0.25 : 0.0));
    }
    return num::spmat::from_triplets(n, n, rows, columns, values);
}

template <typename Work>
double median_milliseconds(Work &&work) {
    constexpr idx batch = 20;
    array<double> samples;
    work();
    for (idx repetition = 0; repetition < 31; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        for (idx k = 0; k < batch; ++k) {
            work();
        }
        samples.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count() /
            static_cast<double>(batch));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename Factor>
void inverse_rows(const Factor &Z, view<const idx> rows, num::mat<real> &first,
                  num::mat<real> &second) {
    const idx n = [&] {
        if constexpr (requires { Z.size(); }) {
            return Z.size();
        } else {
            return Z.size;
        }
    }();
    num::mat<real> E(n, rows.size(), 0.0);
    for (idx k = 0; k < rows.size(); ++k) {
        E(rows[k], k) = 1.0;
    }
    num::mat<real> U = num::solve(num::transpose(Z), E);
    num::mat<real> V = num::solve(num::transpose(Z), U);
    first = num::mat<real>(rows.size(), n, 0.0);
    second = num::mat<real>(rows.size(), n, 0.0);
    for (idx k = 0; k < rows.size(); ++k) {
        for (idx j = 0; j < n; ++j) {
            first(k, j) = U(j, k);
            second(k, j) = V(j, k);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    const idx width = argc > 1 ? std::stoul(argv[1]) : 30;
    const idx blocks = argc > 2 ? std::stoul(argv[2]) : 20;
    const idx n = width * blocks;
    array<idx> levels(n, 0);
    for (idx i = 0; i < n; ++i) {
        levels[i] = i / width;
    }
    const num::spmat base_matrix = block_matrix(width, blocks, false);
    const num::spmat current_matrix = block_matrix(width, blocks, true);
    const auto base = num::lu(base_matrix, num::blocks(levels));
    const auto current = num::lu(current_matrix, num::blocks(levels));
    const array<idx> changed{n - 1};
    const num::low_rank_update delta =
        num::low_rank_difference(base_matrix, current_matrix, changed);

    std::ofstream csv(argc > 3 ? argv[3] : "block_distr_reuse.csv");
    csv << "entrances,fresh_ms,reuse_ms,speedup\n";
    std::cout << "entrances  fresh_ms  reuse_ms  speedup\n";
    for (idx d : {idx{1}, idx{2}, idx{4}, idx{8}, idx{16}, idx{32}, idx{64}, idx{128}}) {
        array<idx> rows(d);
        for (idx k = 0; k < d; ++k) {
            rows[k] = (13 * k + 7) % (n - 1);
        }
        num::mat<real> base_first, base_second, first, second;
        inverse_rows(base, rows, base_first, base_second);
        num::inverse_rows_workspace workspace;
        const double fresh = median_milliseconds([&] {
            inverse_rows(current, rows, first, second);
            sink += second(0, 0);
        });
        const double reuse = median_milliseconds([&] {
            num::woodbury_solver correction(base, delta);
            first = base_first;
            second = base_second;
            num::update_inverse_rows(correction, first, second, workspace);
            sink += second(0, 0);
        });
        csv << d << ',' << std::setprecision(10) << fresh << ',' << reuse << ',' << fresh / reuse
            << '\n';
        std::cout << std::setw(9) << d << std::fixed << std::setprecision(3) << std::setw(10)
                  << fresh << std::setw(10) << reuse << std::setw(9) << fresh / reuse << '\n';
    }
    return sink == -1.0 ? 1 : 0;
}
