// Arithmetic-work comparison on the paper's reaction systems. This counts the work
// that differs after a common factorization; it does not use wall time.
#include "paper_figs/common/models.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

struct work {
    long double solve_state = 0.0;
    long double factor_state = 0.0;
    long double solve_time = 0.0;
    long double factor_time = 0.0;
    long double entrances = 0.0;
    long double factor_nonzeros = 0.0;
    long double path_steps = 0.0;
    long double walkers = 0.0;
    idx subnetworks = 0;
};

idx factor_nonzeros(const num::mat<real> &LU) {
    idx count = 0;
    for (idx i = 0; i < LU.rows(); ++i) {
        for (idx j = 0; j < LU.cols(); ++j) {
            if ((i == j) || std::abs(LU(i, j)) > 1e-14) {
                ++count;
            }
        }
    }
    return count;
}

// Pair products in one Doolittle pass. The differentiated pass has the same graph.
long double factor_work(const num::mat<real> &LU) {
    long double products = 0.0;
    for (idx k = 0; k < LU.rows(); ++k) {
        idx below = 1, right = 0;
        for (idx i = k + 1; i < LU.rows(); ++i) {
            below += std::abs(LU(i, k)) > 1e-14;
        }
        for (idx j = k; j < LU.cols(); ++j) {
            right += std::abs(LU(k, j)) > 1e-14;
        }
        products += static_cast<long double>(below) * static_cast<long double>(right);
    }
    return products;
}

struct sampled_exit {
    idx last_interior;
    idx steps;
};

// The diagnostic counts a visit whenever a local categorical law is sampled.
template <typename RNG>
sampled_exit sample_factor_path(const num::lu_result<real> &LU, view<const real> w, idx entrance,
                                RNG &random) {
    const auto &F = LU.LU;
    const idx n = F.rows();
    num::vec<real> z(n, 0.0);
    for (idx i = 0; i < n; ++i) {
        for (idx j = i; j < n; ++j) {
            z[i] += F(i, j);
        }
    }

    idx steps = 0, l = entrance;
    while (true) {
        num::vec<real> weight(n - l, 0.0);
        weight[0] = std::max(real{0.0}, z[l]);
        for (idx j = l + 1; j < n; ++j) {
            weight[j - l] = std::max(real{0.0}, -F(l, j));
        }
        idx event = num::sample_categorical(weight.span(), random);
        ++steps;
        if (event == 0) {
            break;
        }
        l += event;
    }

    idx j = l;
    while (true) {
        num::vec<real> weight(j + 1, 0.0);
        for (idx k = 0; k < j; ++k) {
            weight[k] = std::max(real{0.0}, -F(j, k) * z[k]);
        }
        weight[j] = w[j];
        idx event = num::sample_categorical(weight.span(), random);
        ++steps;
        if (event == j) {
            return {j, steps};
        }
        j = event;
    }
}

template <typename State, rate_oracle<State> Rates>
work measure(std::string_view name, const Rates &rates, const State &initial,
             sweep_settings settings, idx walkers, idx sweeps) {
    settings.shedding = shedding_rule::expected_visits;
    subnetwork<State> D;
    num::vec<real> occupation, selection_score;
    array<State> current(walkers, initial);
    array<num::rng> exit_random, path_random;
    for (idx walker = 0; walker < walkers; ++walker) {
        exit_random.emplace_back(settings.seed + static_cast<unsigned>(walker));
        path_random.emplace_back(settings.seed + 10000U + static_cast<unsigned>(walker));
    }
    auto select_D = capacity_selection<State>(rates, settings);
    work total;

    for (idx sweep = 0; sweep < sweeps; ++sweep) {
        auto [entrance, entrance_of] =
            num::group_by(walkers, [&](idx walker) -> const State & { return current[walker]; });
        array<std::pair<State, real>> entrances;
        for (idx k = 0; k < entrance.size(); ++k) {
            idx count = static_cast<idx>(std::count(entrance_of.begin(), entrance_of.end(), k));
            entrances.push_back({entrance[k], static_cast<real>(count) / walkers});
        }

        const subnetwork<State> *previous_D = D.size() ? &D : nullptr;
        const num::vec<real> *previous_score = selection_score.size() ? &selection_score : nullptr;
        update_subnetwork(D, select_D(entrances, previous_D, previous_score), rates);
        auto LU = num::lu(D.matrix(), num::no_pivot);
        num::vec<real> w = exit_rates(D.matrix());
        const idx n = D.size(), d = entrance.size();
        const idx F = factor_nonzeros(LU.LU);

        num::mat<real> E(n, d, 0.0);
        array<idx> entrance_row(d);
        for (idx k = 0; k < d; ++k) {
            entrance_row[k] = *D.find(entrance[k]);
            E(entrance_row[k], k) = 1.0;
        }
        num::mat<real> Z_rows = num::solve(num::transpose(LU), E);

        occupation = num::vec<real>(n, 0.0);
        array<num::categorical_sampler> exit_law;
        for (idx k = 0; k < d; ++k) {
            num::vec<real> row(n, 0.0);
            for (idx j = 0; j < n; ++j) {
                row[j] = Z_rows(j, k);
                occupation[j] += entrances[k].second * row[j];
            }
            exit_law.emplace_back(last_interior_law(row, w));
        }
        selection_score =
            expected_visit_scores(D.total_rates(), occupation, entrance_measure(D, entrances));

        idx path_steps = 0;
        for (idx walker = 0; walker < walkers; ++walker) {
            idx k = entrance_of[walker];
            idx j = exit_law[k](exit_random[walker]);
            path_steps += sample_factor_path(LU, w, entrance_row[k], path_random[walker]).steps;
            current[walker] = sample_first_exterior_state(rates, D, j, exit_random[walker]);
        }

        const long double solve = static_cast<long double>(d) * F;
        const long double paths = path_steps;
        total.solve_state += solve + walkers;
        total.factor_state += F + paths;
        total.solve_time += 2.0L * solve + walkers;
        total.factor_time += factor_work(LU.LU) + F + paths;
        total.entrances += d;
        total.factor_nonzeros += F;
        total.path_steps += path_steps;
        total.walkers += walkers;
        ++total.subnetworks;

        std::cout << name << ',' << sweep << ',' << n << ',' << walkers << ',' << d << ',' << F
                  << ',' << std::setprecision(8)
                  << static_cast<double>(paths / static_cast<long double>(walkers)) << '\n';
    }
    return total;
}

void summary(std::string_view name, const work &value) {
    long double count = value.subnetworks;
    std::cout << "summary," << name << ",mean d=" << static_cast<double>(value.entrances / count)
              << ",mean F=" << static_cast<double>(value.factor_nonzeros / count)
              << ",mean h=" << static_cast<double>(value.path_steps / value.walkers)
              << ",state solve/factor="
              << static_cast<double>(value.solve_state / value.factor_state)
              << ",time solve/factor=" << static_cast<double>(value.solve_time / value.factor_time)
              << '\n';
}

} // namespace

int main() {
    constexpr idx walkers = 256, sweeps = 12;
    std::cout << "model,sweep,n,m,d,F,mean_h\n";

    sweep_settings oregonator_settings{
        .capacity = 120, .depth = 1, .shed_by_level = true, .seed = 42};
    work oregonator_work = measure("oregonator", oregonator(), oregonator_initial,
                                   oregonator_settings, walkers, sweeps);
    summary("oregonator", oregonator_work);

    sweep_settings toggle_settings{.capacity = 120, .depth = 1, .shed_by_level = true, .seed = 52};
    work toggle_work =
        measure("toggle", toggle_switch(0.08), state<2>{5, 35}, toggle_settings, walkers, sweeps);
    summary("toggle", toggle_work);

    sweep_settings michaelis_settings{.capacity = 80, .depth = 2, .seed = 62};
    work michaelis_work = measure("michaelis_menten", michaelis_menten(), michaelis_menten_initial,
                                  michaelis_settings, walkers, sweeps);
    summary("michaelis_menten", michaelis_work);
}
