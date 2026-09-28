// Michaelis--Menten density from unordered subsweep, compared with FSP
#include "paper_figs/common/models.hpp"
#include "paper_figs/common/unordered_sweeps.hpp"
#include "plot/plot.hpp"
#include <map>
#include <numerics.hpp>

using namespace subsweep;
using namespace subsweep::examples;

// the support and one layer of products around it
template <typename Rates>
array<state> expanded_support(const Rates &rates, const array<state> &support) {
    unordered_set<state> seen;
    array<state> states;
    for (const state &x : support) {
        if (seen.insert(x).second) {
            num::append(states, x);
        }
    }
    for (const state &x : support) {
        for (const auto &[y, rate] : rates.transitions(x)) {
            if (seen.insert(y).second) {
                num::append(states, y);
            }
        }
    }
    return states;
}

distribution<state> reference_density(const reaction_network<> &rates, real final_time) {
    // S + C + P = 50 and E + C = 10. These two conservation laws make the
    // complete reachable state space small enough for a direct FSP reference
    array<state> states;
    for (int complex = 0; complex <= 10; ++complex) {
        for (int product = 0; product <= 50 - complex; ++product) {
            states.push_back({50 - complex - product, 10 - complex, complex, product});
        }
    }

    unordered_map<state, idx> row;
    for (idx i = 0; i < states.size(); ++i) {
        row.emplace(states[i], i);
    }
    num::mat Q(states.size(), states.size(), 0.0);
    for (idx i = 0; i < states.size(); ++i) {
        for (const auto &[destination, rate] : rates.transitions(states[i])) {
            Q(row.at(destination), i) += rate;
            Q(i, i) -= rate;
        }
    }

    num::vec p0(states.size(), 0.0);
    p0[row.at(michaelis_menten_initial)] = 1.0;
    num::vec p = num::expv(final_time, num::operators::dense_op(Q), p0, 50, 1e-13);
    num::clip_and_normalize_nonnegative(p);
    return {std::move(states), std::move(p)};
}

std::map<int, real> marginal(const distribution<state> &density, idx species) {
    std::map<int, real> result;
    for (idx i = 0; i < density.states.size(); ++i) {
        result[density.states[i][species]] += density.probability[i];
    }
    return result;
}

void plot_marginals(const distribution<state> &density, const distribution<state> &reference) {
    const char *names[] = {"S", "E", "C", "P"};
    num::plt::subplot(2, 2);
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
        num::plt::plot(reference_x, reference_y, "FSP", "lines lw 2");
        num::plt::plot(sweep_x, sweep_y, "Unordered subsweep", "boxes");
        num::plt::xlabel(names[species]);
        num::plt::ylabel("probability");
        num::plt::legend();
        if (species < 3) {
            num::plt::next();
        }
    }
    num::plt::savefig("michaelis_menten.png");
}

int main() {
    auto rates = michaelis_menten();
    constexpr real final_time = 10.0;
    constexpr int sweeps = 30;
    sweep_settings settings{.capacity = 60};
    auto choose_states = [&](const array<std::pair<state, real>> &entrances) {
        array<state> support;
        for (const auto &[x, weight] : entrances) {
            support.push_back(x);
        }
        return expanded_support(rates, support);
    };
    auto compute_Z = [](const auto &D, auto) { return num::lu(D.matrix(), num::no_pivot); };
    auto sequence =
        run_unordered_sweeps(rates, michaelis_menten_initial, sweeps, choose_states, compute_Z,
                             settings, 42);
    distribution<state> density =
        reconstruct_density(sequence, num::talbot_contour(final_time, 24));

    plot_marginals(density, reference_density(rates, final_time));
}
