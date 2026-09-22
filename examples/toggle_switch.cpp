// The genetic toggle switch with a hand-written ensemble loop: m walkers
// share one subnetwork per sweep, which is Algorithm 1 of the paper. The
// system is the library's reaction_ensemble over the network; the loop is
// what this example is about.
// The same number of independent SSA paths is drawn alongside, unfiltered,
// with the escape counts and the event counts of both printed: at this
// barrier both methods leave the U basin at the same rate, and the sweep
// does it with orders of magnitude fewer events.
#include "common/models.hpp"
#include "common/rate_matrix.hpp"
#include "common/summary.hpp"
#include "ssa/ssa.hpp"
#include "subsweep/subsweep.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

// The level for the block regime: the U count.
struct by_u_count {
    idx operator()(const state &x) const { return static_cast<idx>(x[0]); }
};
// Algorithm 1. The library computes the first-exit laws, while the returned
// trajectories retain walker identity and the conditional-mean sweep times.
std::pair<array<conditional_expected_time_trajectory<state>>, real>
run_ensemble(const reaction_problem &m, idx walkers, const options &settings, real final_time,
             unsigned seed) {
    const auto rates = reaction_rate_matrix(m.system, m.rates);
    auto paths =
        ordered_expected_time_trajectories(rates, m.initial, walkers, final_time, settings,
                                           matrix_structure<state>{.level = by_u_count{}}, seed);

    idx total_distinct = 0, sweep_count = 0, most_sweeps = 0;
    for (const auto &path : paths) {
        most_sweeps = std::max(most_sweeps, path.sweeps());
    }
    for (idx sweep = 0; sweep < most_sweeps; ++sweep) {
        key_set<state> current_states;
        for (const auto &path : paths) {
            if (sweep < path.sweeps()) {
                current_states.insert(path.states[sweep]);
            }
        }
        if (!current_states.empty()) {
            total_distinct += current_states.size();
            ++sweep_count;
        }
    }
    return {std::move(paths),
            static_cast<real>(total_distinct) / static_cast<real>(std::max<idx>(sweep_count, 1))};
}

namespace {

constexpr real final_time = 500.0;
constexpr int basin = 30; // V count that counts as having left the U basin

array<markovkit::trajectory> ssa_paths(const reaction_problem &m, idx paths, unsigned first_seed,
                                       idx events = 10000000) {
    array<markovkit::trajectory> result;
    for (idx p = 0; p < paths; ++p)
        num::append(result, ssa::gillespie(m.system, m.rates, m.initial, 0.0, final_time,
                                           static_cast<int>(first_seed + p), events));
    return result;
}

// The physical time the paths of an ensemble have reached, on average.
template <typename Paths>
real mean_time_reached(const Paths &paths) {
    real total = 0.0;
    for (const auto &path : paths)
        total += path.times.back() / static_cast<real>(paths.size());
    return total;
}

// How many paths left the U basin, and what they cost.
template <typename Paths>
idx escaped(const Paths &paths) {
    idx count = 0;
    for (const auto &path : paths) {
        int highest = 0;
        for (const state &x : path.states)
            highest = std::max(highest, x[1]);
        count += highest >= basin ? 1 : 0;
    }
    return count;
}

template <typename Paths>
idx transitions(const Paths &paths) {
    idx total = 0;
    for (const auto &path : paths)
        total += path.states.size() - 1;
    return total;
}

} // namespace

int main() {
    const reaction_problem high = toggle_switch(0.20, {17, 1}), low = toggle_switch(0.08, {7, 1});
    options coarse{.capacity = 600, .regime = computational_regime::block_tridiagonal};
    coarse.tuning.negligible_rate = 1e-12;
    coarse.tuning.sweep_limit = 100000;
    options fine{.capacity = 250, .regime = computational_regime::block_tridiagonal};
    fine.tuning.negligible_rate = 1e-12;
    fine.tuning.sweep_limit = 100000;

    // Every path is drawn, so the panels of a row are the same ensemble size
    // sampled two ways.
    constexpr idx walkers = 50;
    const auto high_ssa = ssa_paths(high, walkers, 1);
    const auto high_sweep = run_ensemble(high, walkers, coarse, final_time, 8).first;
    const auto low_ssa = ssa_paths(low, walkers, 10);
    const auto low_sweep = run_ensemble(low, walkers, fine, final_time, 42).first;

    num::plt::subplot(2, 2);
    phase_panel(high_ssa, walkers, "SSA trajectories", "#e67e22", high.initial, 76.0, 83.0, 105.0,
                "High barrier (s=0.20): SSA");
    num::plt::next();
    phase_panel(high_sweep, walkers, "Ordered subsweep trajectories", "#2980b9", high.initial, 76.0,
                83.0, 105.0, "High barrier (s=0.20): ordered subsweep");
    num::plt::next();
    phase_panel(low_ssa, walkers, "SSA trajectories", "#e67e22", low.initial, 30.5, 33.5, 45.0,
                "Low barrier (s=0.08): SSA");
    num::plt::next();
    phase_panel(low_sweep, walkers, "Ordered subsweep trajectories", "#2980b9", low.initial, 30.5,
                33.5, 45.0, "Low barrier (s=0.08): ordered subsweep");
    num::plt::savefig("toggle_trajectories.png");

    for (const auto &[label, ssa_paths_of, sweep_paths_of] :
         {std::tuple{"high barrier", &high_ssa, &high_sweep},
          std::tuple{"low barrier", &low_ssa, &low_sweep}})
        std::cout << label << ": left the U basin, SSA " << escaped(*ssa_paths_of) << "/" << walkers
                  << " in " << transitions(*ssa_paths_of) << " reaction events, subsweep "
                  << escaped(*sweep_paths_of) << "/" << walkers << " in "
                  << transitions(*sweep_paths_of) << " exits\n";

    // What a sweep costs as the ensemble grows: the distinct current slots,
    // which is the number of rows one solve produces for all m walkers.
    array<real> counts, fractions;
    for (idx m : {10, 20, 50, 100, 250, 500, 1000}) {
        options settings = fine;
        settings.capacity = std::max<idx>(300, m + 100);
        settings.tuning.sweep_limit = 15;
        const real distinct = run_ensemble(low, m, settings, 15.0, 42).second;
        num::append(counts, static_cast<real>(m));
        num::append(fractions, distinct / static_cast<real>(m));
        std::cout << "walkers " << m
                  << ": distinct current slots per sweep / walkers = " << fractions.back() << '\n';
    }
    num::plt::subplot(1, 1);
    num::plt::plot(counts, fractions, "Distinct current slots / walkers",
                   "linespoints pt 7 lw 2 lc rgb '#2980b9'");
    num::plt::xlabel("walkers (m)");
    num::plt::ylabel("distinct current slots / walkers");
    num::plt::semilogx();
    num::plt::ylim(0.0, 1.05);
    num::plt::savefig("toggle_sharing.png");

    // The same ensembles at a fixed budget of events per path. Over the whole
    // horizon the two methods agree on the dynamics, so what separates them is
    // how much physical time an event buys: at 300 events per path the SSA
    // ensemble is still in the initial transient and the swept ensemble has
    // covered the horizon.
    constexpr idx budget = 300;
    options capped = coarse;
    capped.tuning.sweep_limit = budget;
    const auto ssa_capped = ssa_paths(high, walkers, 1, budget);
    const auto sweep_capped = run_ensemble(high, walkers, capped, final_time, 8).first;
    num::plt::subplot(1, 3);
    phase_panel(ssa_capped, walkers, "SSA trajectories", "#e67e22", high.initial, 76.0, 83.0, 105.0,
                "SSA after 300 reaction events");
    num::plt::next();
    phase_panel(sweep_capped, walkers, "Ordered subsweep trajectories", "#2980b9", high.initial,
                76.0, 83.0, 105.0, "Ordered subsweep after 300 exits");
    num::plt::next();
    array<real> budgets, ssa_reached, sweep_reached;
    for (const idx events : {idx(100), idx(300), idx(1000), idx(3000), idx(10000), idx(30000)}) {
        options at_budget = coarse;
        at_budget.tuning.sweep_limit = events;
        num::append(budgets, static_cast<real>(events));
        num::append(ssa_reached, mean_time_reached(ssa_paths(high, walkers, 1, events)));
        num::append(sweep_reached,
                    mean_time_reached(run_ensemble(high, walkers, at_budget, final_time, 8).first));
    }
    num::plt::plot(budgets, ssa_reached, "SSA", "linespoints pt 5 lw 2 lc rgb '#e67e22'");
    num::plt::plot(budgets, sweep_reached, "Ordered subsweep",
                   "linespoints pt 7 lw 2 lc rgb '#2980b9'");
    num::plt::title("Physical time reached per path");
    num::plt::xlabel("events per path (reactions, or exits)");
    num::plt::ylabel("time reached");
    num::plt::loglog();
    num::plt::legend("bottom right");
    num::plt::savefig("toggle_budget.png");
    for (idx k = 0; k < budgets.size(); ++k)
        std::cout << "budget " << budgets[k] << ": SSA reached t = " << ssa_reached[k]
                  << ", subsweep reached t = " << sweep_reached[k] << '\n';
}
