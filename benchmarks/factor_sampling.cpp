#include "common/oregonator.hpp"
#include "plot/plot.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx reference_population = 1000000;
constexpr idx reaction_steps = 20;

template <class Function>
real median_seconds(Function &&function) {
    array<real> seconds;
    for (idx repeat = 0; repeat < 11; ++repeat) {
        auto start = std::chrono::steady_clock::now();
        function(repeat);
        seconds.push_back(
            std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(seconds.begin(), seconds.end());
    return seconds[seconds.size() / 2];
}

template <class Rates>
state<3> sample_entrance(const Rates &rates, unsigned seed) {
    num::rng random(seed);
    state<3> x = oregonator_initial_state();
    for (idx step = 0; step < reaction_steps; ++step) {
        auto transitions = rates.transitions(x);
        array<real> weights;
        for (const auto &[next, rate] : transitions) {
            weights.push_back(rate);
        }
        x = transitions[num::sample_categorical(weights, random)].first;
    }
    return x;
}

array<idx> entrance_population(const subnetwork<state<3>> &D, view<const state<3>> ensemble,
                               idx population) {
    array<idx> count(D.size(), 0);
    for (idx walker = 0; walker < population; ++walker) {
        const state<3> &x = ensemble[walker % ensemble.size()];
        ++count[*D.find(x)];
    }
    return count;
}

num::vec<real> boundary_row(const num::lu_result<real> &LU, view<const real> w, idx i) {
    num::vec<real> e(LU.size(), 0.0);
    e[i] = 1.0;
    return last_interior_law(num::solve(num::transpose(LU), e).span(), w);
}

array<idx> standard_subsweep(const num::lu_result<real> &LU, view<const real> w,
                             view<const idx> entrance, num::rng &random) {
    array<idx> occupied;
    for (idx i = 0; i < entrance.size(); ++i) {
        if (entrance[i] > 0) {
            occupied.push_back(i);
        }
    }
    num::mat<real> E(LU.size(), occupied.size(), 0.0);
    for (idx k = 0; k < occupied.size(); ++k) {
        E(occupied[k], k) = 1.0;
    }
    num::mat<real> Z_rows = num::solve(num::transpose(LU), E);

    array<idx> last_interior(LU.size(), 0);
    for (idx k = 0; k < occupied.size(); ++k) {
        num::vec<real> Z_row(LU.size(), 0.0);
        for (idx j = 0; j < LU.size(); ++j) {
            Z_row[j] = Z_rows(j, k);
        }
        auto count =
            sample_last_interior_counts(last_interior_law(Z_row, w), entrance[occupied[k]], random);
        for (idx j = 0; j < last_interior.size(); ++j) {
            last_interior[j] += count[j];
        }
    }
    return last_interior;
}

num::vec<real> exact_population_law(const num::lu_result<real> &LU, view<const real> w,
                                    view<const idx> entrance, idx population) {
    num::vec<real> law(LU.size(), 0.0);
    for (idx i = 0; i < entrance.size(); ++i) {
        if (entrance[i] == 0) {
            continue;
        }
        num::vec<real> row = boundary_row(LU, w, i);
        for (idx j = 0; j < law.size(); ++j) {
            law[j] += static_cast<real>(entrance[i]) * row[j] / population;
        }
    }
    return law;
}

real total_variation(view<const idx> count, view<const real> law, idx population) {
    real error = 0.0;
    for (idx j = 0; j < count.size(); ++j) {
        error += std::abs(static_cast<real>(count[j]) / population - law[j]);
    }
    return 0.5 * error;
}

} // namespace

int main() {
    auto rates = oregonator();
    array<state<3>> ensemble;
    for (idx walker = 0; walker < 256; ++walker) {
        ensemble.push_back(sample_entrance(rates, 1000 + static_cast<unsigned>(walker)));
    }

    array<state<3>> distinct = ensemble;
    std::ranges::sort(distinct);
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());

    // The next shared subnetwork contains every observed entrance and one reaction layer.
    auto states = enumerate_states(rates, distinct, 1);
    auto D = make_subnetwork(rates, states);
    auto LU = num::lu(D.matrix(), num::no_pivot);
    num::vec<real> w = D.exit_rates();

    real construction_seconds = median_seconds([&](idx) {
        auto fresh = make_subnetwork(rates, states);
        (void)fresh;
    });
    real factorization_seconds = median_seconds([&](idx) {
        auto fresh = num::lu(D.matrix(), num::no_pivot);
        (void)fresh;
    });

    array<real> trajectory_values, entrance_values, standard_seconds, factor_seconds;
    array<real> standard_complete_seconds, factor_complete_seconds;
    array<idx> last_count;
    for (idx trajectories : {idx{4}, idx{8}, idx{16}, idx{32}, idx{64}, idx{128}, idx{256}}) {
        view<const state<3>> current(ensemble.data(), trajectories);
        array<idx> entrance = entrance_population(D, current, reference_population);
        idx occupied = static_cast<idx>(
            std::count_if(entrance.begin(), entrance.end(), [](idx count) { return count > 0; }));

        real standard = median_seconds([&](idx repeat) {
            num::rng random(200 + static_cast<unsigned>(repeat));
            last_count = standard_subsweep(LU, w, entrance, random);
        });
        real factor = median_seconds([&](idx repeat) {
            num::rng random(200 + static_cast<unsigned>(repeat));
            factor_sampler sampler(LU, w);
            last_count = sampler.sample_last_interior_counts(entrance, random);
        });

        trajectory_values.push_back(static_cast<real>(trajectories));
        entrance_values.push_back(static_cast<real>(occupied));
        standard_seconds.push_back(standard);
        factor_seconds.push_back(factor);
        standard_complete_seconds.push_back(construction_seconds + factorization_seconds +
                                            standard);
        factor_complete_seconds.push_back(construction_seconds + factorization_seconds + factor);
        std::cout << trajectories << " trajectories, " << occupied << " entrances: standard "
                  << standard << " s, LU " << factor << " s\n";
    }

    array<idx> entrance = entrance_population(D, ensemble, reference_population);
    num::vec<real> reference = exact_population_law(LU, w, entrance, reference_population);
    factor_sampler sampler(LU, w);
    num::rng random(500);
    real error = total_variation(sampler.sample_last_interior_counts(entrance, random), reference,
                                 reference_population);

    std::cout << D.size() << " states, " << distinct.size() << " distinct entrances\n"
              << "subnetwork construction: " << construction_seconds << " s\n"
              << "LU factorization: " << factorization_seconds << " s\n"
              << "LU subsweep total-variation error: " << error << '\n'
              << "post-factor speedup at " << entrance_values.back()
              << " entrances: " << standard_seconds.back() / factor_seconds.back() << "x\n"
              << "complete speedup at " << entrance_values.back()
              << " entrances: " << standard_complete_seconds.back() / factor_complete_seconds.back()
              << "x\n";

    num::plt::subplot(1, 3);
    num::plt::subplot_spacing(0.12);
    num::plt::figure(1680, 480, 18);
    num::plt::plot(trajectory_values, entrance_values, "Oregonator ensemble",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#2a9d8f'");
    num::plt::panel_label("(a)");
    num::plt::xlabel("Trajectories");
    num::plt::ylabel("Distinct entrance states");
    num::plt::xlim(0.0, 270.0);
    num::plt::ylim(0.0, 150.0);
    num::plt::legend("top left", 14);
    num::plt::next();

    num::plt::plot(entrance_values, standard_seconds, "Standard subsweep",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(entrance_values, factor_seconds, "LU subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::panel_label("(b)");
    num::plt::xlabel("Distinct entrance states");
    num::plt::ylabel("Time for 10^6 trajectories (s)");
    num::plt::xlim(0.0, 145.0);
    num::plt::ylim(0.0, 0.0065);
    num::plt::legend("top left", 14);
    num::plt::next();

    num::plt::plot(entrance_values, standard_complete_seconds, "Standard subsweep",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(entrance_values, factor_complete_seconds, "LU subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::panel_label("(c)");
    num::plt::xlabel("Distinct entrance states");
    num::plt::ylabel("Subnetwork + factor + sample (s)");
    num::plt::xlim(0.0, 145.0);
    num::plt::legend("top left", 14);
    num::plt::savefig("factor_population_scaling.png");
}
