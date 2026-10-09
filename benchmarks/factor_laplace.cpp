// Estimate one conditional Laplace transform by reweighting two-stage factor paths.
#include <cmath>
#include <iostream>
#include <subsweep.hpp>

using namespace subsweep;

int main() {
    num::mat<real> R(3, 3);
    R(0, 0) = 3.0;
    R(0, 1) = -1.0;
    R(0, 2) = -1.0;
    R(1, 0) = -0.5;
    R(1, 1) = 3.0;
    R(1, 2) = -1.5;
    R(2, 0) = -0.5;
    R(2, 1) = -1.0;
    R(2, 2) = 2.5;

    constexpr idx i = 0;
    constexpr idx j = 1;
    constexpr real s = 0.4;
    constexpr idx walkers = 1'000'000;
    const idx n = R.rows();

    num::vec<real> w(n, 0.0);
    for (idx k = 0; k < n; ++k) {
        for (idx r = 0; r < n; ++r) {
            w[k] += R(k, r);
        }
    }

    auto LU = num::lu(R, num::no_pivot);
    num::mat<real> R_s = R;
    for (idx k = 0; k < n; ++k) {
        R_s(k, k) += s;
    }
    auto LU_s = num::lu(R_s, num::no_pivot);

    // z = U 1 and z_s = U_s 1 normalize the first-stage stopping probabilities.
    num::vec<real> z(n, 0.0), z_s(n, 0.0);
    for (idx k = 0; k < n; ++k) {
        for (idx r = k; r < n; ++r) {
            z[k] += LU.LU(k, r);
            z_s[k] += LU_s.LU(k, r);
        }
    }

    num::rng random(1);
    real weight_at_j = 0.0;
    idx exits_at_j = 0;

    for (idx label = 0; label < walkers; ++label) {
        idx k = i;
        real weight = 1.0;

        // First stage: stop at k or move to a larger elimination index through U.
        while (true) {
            num::vec<real> p(n - k, 0.0), p_s(n - k, 0.0);
            p[0] = z[k] / LU.LU(k, k);
            p_s[0] = z_s[k] / LU_s.LU(k, k);
            for (idx r = k + 1; r < n; ++r) {
                p[r - k] = -LU.LU(k, r) / LU.LU(k, k);
                p_s[r - k] = -LU_s.LU(k, r) / LU_s.LU(k, k);
            }

            idx event = num::sample_categorical(p.span(), random);
            weight *= p_s[event] / p[event];
            if (event == 0) {
                break;
            }
            k += event;
        }

        // Second stage: move to a smaller index through scaled L or physically exit.
        while (true) {
            num::vec<real> p(k + 1, 0.0), p_s(k + 1, 0.0);
            for (idx r = 0; r < k; ++r) {
                p[r] = -LU.LU(k, r) * z[r] / z[k];
                p_s[r] = -LU_s.LU(k, r) * z_s[r] / z_s[k];
            }
            p[k] = w[k] / z[k];
            p_s[k] = w[k] / z_s[k];

            // The missing shifted mass exits at rate s.
            real shifted_total = s / z_s[k];
            for (real probability : p_s) {
                shifted_total += probability;
            }
            if (std::abs(shifted_total - 1.0) > 1e-12) {
                return 1;
            }

            idx event = num::sample_categorical(p.span(), random);
            weight *= p_s[event] / p[event];
            if (event == k) {
                if (k == j) {
                    weight_at_j += weight;
                    ++exits_at_j;
                }
                break;
            }
            k = event;
        }
    }

    real sampled = weight_at_j / static_cast<real>(exits_at_j);

    // Direct solves are used only to verify the sampled conditional transform.
    num::vec<real> e_i(n, 0.0);
    e_i[i] = 1.0;
    num::vec<real> Z_i = num::solve(num::transpose(LU), e_i);
    num::vec<real> shifted_Z_i = num::solve(num::transpose(LU_s), e_i);
    real exact = shifted_Z_i[j] / Z_i[j];

    std::cout << "conditional transform for i = " << i << ", j = " << j << '\n';
    std::cout << "sampled = " << sampled << '\n';
    std::cout << "exact   = " << exact << '\n';

    return std::abs(sampled - exact) < 2e-3 ? 0 : 1;
}
