// Michaelis-Menten by a hand-written unordered loop: a distribution is swept
// through successive subnetworks (Algorithm 2), and p(t) comes from the
// Talbot inversion of the chain. The density routine is keyed by states
// rather than by walkers, so it carries no walkers and needs only the rows
// of the network; it expands the support, sheds it to capacity, and records
// one link per sweep. FSP is the reference.
#include "common/models.hpp"
#include "fsp/fsp.hpp"
#include "markovkit/statistics.hpp"
#include "plot/plot.hpp"
#include "subsweep/subsweep.hpp"

using namespace subsweep;
using namespace subsweep::examples;

// The support and one layer of products around it.
template <typename Rates>
array<state> expanded_support(const Rates &rates, const array<state> &support) {
    key_set<state> seen;
    array<state> states;
    for (const state &x : support)
        if (seen.insert(x).second)
            num::append(states, x);
    for (const state &x : support)
        rates(x, [&](const state &y, real) {
            if (seen.insert(y).second)
                num::append(states, y);
        });
    return states;
}

int main() {
    const reaction_problem model = michaelis_menten();
    const auto rates = outgoing_rates(reactions_of(model));
    constexpr real time = 10.0;
    constexpr int sweeps = 30;
    const sweep_options options{.capacity = 60};

    // The chain of subnetworks, with one label per state ever visited.
    array<chain_link> chain;
    array<state> labelled;
    table<state, idx> label_of;
    const auto label = [&](const state &x) {
        const auto [entry, added] = label_of.emplace(x, labelled.size());
        if (added)
            num::append(labelled, x);
        return entry->second;
    };

    table<state, real> arrival{{model.initial, 1.0}};
    array<state> previous;
    table<state, idx> previous_slot;
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        real mass = 0.0;
        array<state> support;
        for (const auto &[x, weight] : arrival) {
            mass += weight;
            num::append(support, x);
        }
        if (!(mass > options.tolerance))
            break;

        // Expand the support by one layer, then shed the expanded states of
        // lowest score until the subnetwork is at capacity. The support
        // itself is protected: the arriving mass sits on it.
        array<state> states = expanded_support(rates, support);
        const auto positions = [&](const array<state> &of) {
            table<state, idx> slot;
            for (idx i = 0; i < of.size(); ++i)
                slot.emplace(of[i], i);
            return slot;
        };
        const auto distribution = [&](const table<state, idx> &slot, idx n) {
            num::vec rho(n, 0.0);
            for (const auto &[x, weight] : arrival)
                if (const auto found = slot.find(x); found != slot.end())
                    rho[found->second] = weight / mass;
            return rho;
        };
        if (states.size() > options.capacity) {
            table<state, idx> slot = positions(states);
            subnetwork expanded = restriction(rates, states, options);
            array<idx> keep;
            for (const state &x : support)
                num::append(keep, slot.at(x));
            const array<idx> shed =
                lowest_scores(expanded.scores(distribution(slot, states.size())), keep,
                              states.size() - options.capacity);
            array<bool> drop(states.size(), false);
            for (idx j : shed)
                drop[j] = true;
            array<state> kept;
            for (idx j = 0; j < states.size(); ++j)
                if (!drop[j])
                    num::append(kept, states[j]);
            states = std::move(kept);
        }

        // R_bar on those states, and the labels its slots carry.
        const table<state, idx> slot = positions(states);
        subnetwork sn = restriction(rates, states, options);
        chain_link link{sn.matrix(), {}, {}, {}};
        for (const state &x : states)
            num::append(link.label, label(x));

        // The coupling B of the previous link: its exits that land here.
        if (!chain.empty())
            for (idx i = 0; i < previous.size(); ++i)
                rates(previous[i], [&](const state &y, real rate) {
                    if (previous_slot.contains(y))
                        return;
                    if (const auto found = slot.find(y); found != slot.end())
                        num::append(chain.back().exits, i, found->second, rate);
                });
        num::append(chain, std::move(link));
        previous = states;
        previous_slot = slot;

        // Sweep the arriving mass: u = Z^T rho, then b = B^T u is the mass
        // arriving on the exterior states, which is the next support.
        const num::vec u = sn.factor().solve_transpose(distribution(slot, states.size()));
        table<state, real> next;
        for (idx i = 0; i < states.size(); ++i)
            rates(states[i], [&](const state &y, real rate) {
                if (!slot.contains(y))
                    next[y] += rate * u[i];
            });
        if (next.empty())
            break;
        arrival = std::move(next);
    }

    // p(t) by Talbot inversion over the chain, from the initial state's slot.
    array<state> states;
    array<real> probability;
    for (const auto &[which, value] : reconstruct(chain, 0, time)) {
        num::append(states, labelled[which]);
        num::append(probability, value);
    }

    // FSP over the same horizon as the reference.
    const fsp::fsp_problem problem{.model = model.system,
                                   .u0 = model.initial,
                                   .t0 = 0.0,
                                   .tf = time,
                                   .rates = model.rates,
                                   .bc = fsp::rect_boundary({50, 50, 50, 50})};
    const auto [reference, diagnostics] =
        fsp::solve_adaptive_fsp(problem, {.eps_dt = 0.1, .flux_tolerance = 1e-10});

    const char *names[] = {"S", "E", "C", "P"};
    num::plt::subplot(2, 2);
    for (idx species = 0; species < 4; ++species) {
        array<real> fsp_x, fsp_y, sweep_x, sweep_y;
        for (const auto &[count, value] :
             reference.marginal(reference.n_snapshots() - 1, species)) {
            num::append(fsp_x, count);
            num::append(fsp_y, value);
        }
        for (const auto &[count, value] :
             markovkit::marginal_distribution(states, probability, species)) {
            num::append(sweep_x, count);
            num::append(sweep_y, value);
        }
        num::plt::plot(fsp_x, fsp_y, "FSP", "lines lw 2");
        num::plt::plot(sweep_x, sweep_y, "Unordered subsweep", "boxes");
        num::plt::xlabel(names[species]);
        num::plt::ylabel("probability");
        num::plt::legend();
        if (species < 3)
            num::plt::next();
    }
    num::plt::savefig("michaelis_menten.png");
}
