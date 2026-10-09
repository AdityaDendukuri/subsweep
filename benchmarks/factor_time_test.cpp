// Search random transient M-matrices for a local shifted factor probability that
// increases with s. Such an event ratio cannot be a Laplace transform of a
// nonnegative holding time.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <subsweep.hpp>

using namespace subsweep;

namespace {

num::mat<real> random_m_matrix(idx n, num::rng &random) {
    std::uniform_real_distribution<real> rate(0.02, 1.0);
    std::bernoulli_distribution edge(0.45);
    num::mat<real> R(n, n, 0.0);
    for (idx i = 0; i < n; ++i) {
        real diagonal = rate(random);
        for (idx j = 0; j < n; ++j) {
            if (i != j && edge(random)) {
                R(i, j) = -rate(random);
                diagonal -= R(i, j);
            }
        }
        R(i, i) = diagonal;
    }
    return R;
}

num::vec<real> row_sums(const num::mat<real> &R) {
    num::vec<real> w(R.rows(), 0.0);
    for (idx i = 0; i < R.rows(); ++i) {
        for (idx j = 0; j < R.cols(); ++j) {
            w[i] += R(i, j);
        }
    }
    return w;
}

bool check_first_derivative(const num::mat<real> &R, view<const real> w, real s, idx trial) {
    num::mat<real> shifted = R;
    for (idx i = 0; i < R.rows(); ++i) {
        shifted(i, i) += s;
    }
    auto LU = num::lu(shifted, num::no_pivot);
    num::mat<real> derivative = num::lu_diagonal_shift_derivative(LU);
    const auto &F = LU.LU;
    const idx n = F.rows();
    num::vec<real> z(n, 0.0), dz(n, 0.0);
    for (idx i = 0; i < n; ++i) {
        for (idx j = i; j < n; ++j) {
            z[i] += F(i, j);
            dz[i] += derivative(i, j);
        }
    }

    auto violation = [&](const char *event, idx i, idx j, real score) {
        if (score >= -1e-11) {
            return false;
        }
        std::cout << "counterexample: trial=" << trial << ", n=" << n << ", s=" << s
                  << ", event=" << event << ", i=" << i << ", j=" << j
                  << ", -d log(phi)/ds=" << std::setprecision(17) << score << '\n';
        return true;
    };

    for (idx i = 0; i < n; ++i) {
        if (z[i] > 1e-13 &&
            violation("upper stop", i, i, derivative(i, i) / F(i, i) - dz[i] / z[i])) {
            return false;
        }
        for (idx j = i + 1; j < n; ++j) {
            if (-F(i, j) > 1e-13 &&
                violation("upper move", i, j,
                          derivative(i, i) / F(i, i) - derivative(i, j) / F(i, j))) {
                return false;
            }
        }
        for (idx j = 0; j < i; ++j) {
            if (-F(i, j) * z[j] > 1e-13 &&
                violation("lower move", i, j,
                          -derivative(i, j) / F(i, j) - dz[j] / z[j] + dz[i] / z[i])) {
                return false;
            }
        }
        if (w[i] > 1e-13 && violation("physical exit", i, i, dz[i] / z[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    num::rng random(7);
    constexpr idx trials = 10000;
    const real shifts[] = {0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0};
    for (idx trial = 0; trial < trials; ++trial) {
        idx n = 3 + trial % 8;
        num::mat<real> R = random_m_matrix(n, random);
        num::vec<real> w = row_sums(R);
        for (real s : shifts) {
            if (!check_first_derivative(R, w, s, trial)) {
                std::cout << "A local factor ratio increases with the Laplace shift, so the local\n"
                             "ratios are not Laplace transforms in general.\n";
                return 0;
            }
        }
    }
    std::cout << "No first-derivative violation in " << trials
              << " random M-matrices. This necessary test does not prove complete monotonicity.\n";
}
