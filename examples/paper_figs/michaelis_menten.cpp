#include "paper_figs/common/models.hpp"
#include "plot/plot.hpp"
#include <map>
#include <numerics.hpp>
#include <string>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

distribution<state<4>> reference_density(const reaction_network<4> &rates, real final_time) {
    // S + C + P = 50 and E + C = 10 keep the reachable space small enough for FSP
    array<state<4>> states;
    for (int complex = 0; complex <= 10; ++complex) {
        for (int product = 0; product <= 50 - complex; ++product) {
            states.push_back({50 - complex - product, 10 - complex, complex, product});
        }
    }

    unordered_map<state<4>, idx> row;
    for (idx i = 0; i < states.size(); ++i) {
        row.emplace(states[i], i);
    }
    num::mat<real> Q(states.size(), states.size(), 0.0);
    for (idx i = 0; i < states.size(); ++i) {
        for (const auto &[destination, rate] : rates.transitions(states[i])) {
            Q(row.at(destination), i) += rate;
            Q(i, i) -= rate;
        }
    }

    num::vec<real> p0(states.size(), 0.0);
    p0[row.at(michaelis_menten_initial)] = 1.0;
    num::vec<real> p = num::expv(final_time, num::operators::dense_op(Q), p0, 50, 1e-13);
    num::clip_and_normalize_nonnegative(p);
    return {std::move(states), std::move(p)};
}

std::map<int, real> marginal(const distribution<state<4>> &density, idx species) {
    std::map<int, real> result;
    for (idx i = 0; i < density.states.size(); ++i) {
        result[density.states[i][species]] += density.probability[i];
    }
    return result;
}

void plot_marginals(const distribution<state<4>> &density,
                    const distribution<state<4>> &reference) {
    const char *names[] = {"S", "E", "C", "P"};
    num::plt::subplot(1, 4);
    num::plt::figure(1560, 400, 19);
    for (idx species = 0; species < 4; ++species) {
        array<real> reference_x, reference_y, sweep_x, sweep_y;
        for (const auto &[count, value] : marginal(reference, species)) {
            reference_x.push_back(count);
            reference_y.push_back(value);
        }
        for (const auto &[count, value] : marginal(density, species)) {
            sweep_x.push_back(count);
            sweep_y.push_back(value);
        }
        num::plt::plot(reference_x, reference_y, species == 0 ? "Matrix exponential" : "",
                       "linespoints pt 7 ps 0.8 lw 2.5 lc rgb '#355f8a'");
        num::plt::plot(sweep_x, sweep_y, species == 0 ? "Subsweep" : "",
                       "linespoints dt 2 pt 13 ps 1.0 lw 2 lc rgb '#d45d3f'");
        num::plt::panel_label(std::string("(") + char('a' + species) + ")");
        num::plt::title(names[species]);
        num::plt::xlabel("Molecule count");
        if (species == 0) {
            num::plt::ylabel("Probability");
            num::plt::legend("top left", 14);
        }
        num::plt::square();
        real left = std::min(reference_x.front(), sweep_x.front()) - 0.5;
        real right = std::max(reference_x.back(), sweep_x.back()) + 0.5;
        num::plt::xlim(left, right);
        if (species < 3) {
            num::plt::next();
        }
    }
    num::plt::savefig("michaelis_menten_row.png");
}

int main() {
    auto rate_oracle = michaelis_menten();
    constexpr real final_time = 10.0;
    constexpr int sweeps = 30;
    sweep_settings settings{
        .capacity = 60, .depth = 1, .regime = regime::dense, .negligible_mass = 1e-6};
    auto sequence = subsweep_population(rate_oracle, michaelis_menten_initial, sweeps, settings);
    distribution<state<4>> density =
        reconstruct_density(sequence, num::talbot_contour(final_time, 24));

    plot_marginals(density, reference_density(rate_oracle, final_time));
}
