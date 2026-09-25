// Michaelis--Menten density from unordered subsweep, compared with FSP.
#include "paper_figs/common/models.hpp"
#include "paper_figs/common/rate_matrix.hpp"
#include "paper_figs/common/unordered_sweeps.hpp"
#include "plot/plot.hpp"
#include "subsweep/subsweep.hpp"
#include <map>
#include <numerics.hpp>

using namespace subsweep;
using namespace subsweep::examples;

// The support and one layer of products around it.
template <typename Rates>
array<state> expanded_support(const Rates &rates, const array<state> &support) {
    key_set<state> seen;
    array<state> states;
    for (const state &x : support) {
        if (seen.insert(x).second) {
            num::append(states, x);
        }
    }
    for (const state &x : support) {
        rates(x, [&](const state &y, real) {
            if (seen.insert(y).second) {
                num::append(states, y);
            }
        });
    }
    return states;
}

distribution<state> reference_density(const reaction_problem &model, real final_time) {
    // S + C + P = 50 and E + C = 10. These two conservation laws make the
    // complete reachable state space small enough for a direct FSP reference.
    array<state> states;
    for (int complex = 0; complex <= 10; ++complex) {
        for (int product = 0; product <= 50 - complex; ++product) {
            states.push_back({50 - complex - product, 10 - complex, complex, product});
        }
    }

    table<state, idx> row;
    for (idx i = 0; i < states.size(); ++i) {
        row.emplace(states[i], i);
    }
    num::mat Q(states.size(), states.size(), 0.0);
    const auto rates = reaction_rate_matrix(model);
    for (idx i = 0; i < states.size(); ++i) {
        rates(states[i], [&](const state &destination, real rate) {
            Q(row.at(destination), i) += rate;
            Q(i, i) -= rate;
        });
    }

    num::vec p0(states.size(), 0.0);
    p0[row.at(model.initial)] = 1.0;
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
    const reaction_problem model = michaelis_menten();
    const auto rates = reaction_rate_matrix(model);
    constexpr real final_time = 10.0;
    constexpr int sweeps = 30;
    const sweep_settings settings{.capacity = 60};
    const auto choose_states = [&](const array<weighted_state<state>> &entrances) {
        array<state> support;
        for (const auto &entrance : entrances) {
            support.push_back(entrance.state);
        }
        return expanded_support(rates, support);
    };
    auto compute_Z = [](const auto &D) { return num::lu(D.matrix(), num::no_pivot); };
    auto sequence =
        run_unordered_sweeps(rates, model.initial, sweeps, choose_states, compute_Z, settings, 42);
    const distribution<state> density = talbot(sequence, final_time);

    plot_marginals(density, reference_density(model, final_time));
}
