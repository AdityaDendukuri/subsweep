#include "paper_figs/common/models.hpp"
#include "paper_figs/common/ssa.hpp"
#include "paper_figs/common/summary.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

real mean_distinct_entrances(const array<trajectory<state<2>>> &trajectories) {
    idx total_distinct = 0, sweep_count = 0, most_sweeps = 0;
    for (const auto &trajectory : trajectories) {
        most_sweeps = std::max(most_sweeps, trajectory.sweeps());
    }
    for (idx sweep = 0; sweep < most_sweeps; ++sweep) {
        unordered_set<state<2>> current_states;
        for (const auto &trajectory : trajectories) {
            if (sweep < trajectory.sweeps()) {
                current_states.insert(trajectory.states[sweep]);
            }
        }
        if (!current_states.empty()) {
            total_distinct += current_states.size();
            ++sweep_count;
        }
    }
    return static_cast<real>(total_distinct) / static_cast<real>(std::max<idx>(sweep_count, 1));
}

namespace {

constexpr real final_time = 500.0;
constexpr int basin = 30; // V count that counts as having left the U basin
constexpr std::array<const char *, 5> orange_shades{"#8c3b13", "#b54f18", "#d96b26", "#ec8d4a",
                                                    "#f2b27b"};
constexpr std::array<const char *, 5> blue_shades{"#174a6e", "#236b94", "#2980b9", "#519dcc",
                                                  "#83b7d9"};

array<trajectory<state<2>>>
simulate_ssa_ensemble(const reaction_network<2, level_function<2>> &rates, const state<2> &initial,
                      idx walkers, unsigned first_seed, idx events = 10000000) {
    array<trajectory<state<2>>> result;
    for (idx walker = 0; walker < walkers; ++walker) {
        result.push_back(simulate_ssa(rates, initial, final_time, first_seed + walker, events));
    }
    return result;
}

real mean_time_reached(const array<trajectory<state<2>>> &trajectories) {
    real total = 0.0;
    for (const auto &trajectory : trajectories) {
        total += trajectory.times.back() / static_cast<real>(trajectories.size());
    }
    return total;
}

idx escaped(const array<trajectory<state<2>>> &trajectories) {
    idx count = 0;
    for (const auto &trajectory : trajectories) {
        int highest = 0;
        for (const state<2> &x : trajectory.states) {
            highest = std::max(highest, x[1]);
        }
        if (highest >= basin) {
            ++count;
        }
    }
    return count;
}

idx transitions(const array<trajectory<state<2>>> &trajectories) {
    idx total = 0;
    for (const auto &trajectory : trajectories) {
        total += trajectory.states.size() - 1;
    }
    return total;
}

idx reaction_events(const array<trajectory<state<2>>> &trajectories) {
    idx total = 0;
    for (const auto &trajectory : trajectories) {
        total += trajectory.sweeps();
    }
    return total;
}

const state<2> high_initial{17, 1}, low_initial{7, 1};

void plot_trajectory_comparison(const reaction_network<2, level_function<2>> &high,
                                const sweep_settings &settings) {
    constexpr idx walkers = 50;
    auto high_ssa = simulate_ssa_ensemble(high, high_initial, walkers, 1);
    sweep_settings sweep = settings;
    sweep.seed = 8;
    auto high_sweep = subsweep_walkers(high, high_initial, walkers, final_time, sweep).trajectories;
    const real ssa_events = static_cast<real>(reaction_events(high_ssa));
    const real sweep_exits = static_cast<real>(transitions(high_sweep));
    num::plt::subplot(1, 3);
    num::plt::figure(1800, 600, 21);
    phase_panel(high_ssa, walkers, "SSA trajectories", orange_shades, high_initial, 76.0, 83.0,
                105.0, "(a)", 18, true);
    num::plt::next();
    phase_panel(high_sweep, walkers, "Subsweep trajectories", blue_shades, high_initial, 76.0, 83.0,
                105.0, "(b)", 18, false);
    num::plt::next();
    num::plt::plot(array<real>{1.0}, array<real>{ssa_events}, "SSA reaction events",
                   "impulses lw 28 lc rgb '#e67e22'");
    num::plt::plot(array<real>{2.0}, array<real>{sweep_exits}, "Subnetwork exits",
                   "impulses lw 28 lc rgb '#2980b9'");
    num::plt::panel_label("(c)");
    num::plt::ylabel("Recorded transitions");
    num::plt::xlim(0.5, 2.5);
    num::plt::ylim(1.0e4, 1.0e7);
    num::plt::semilogy();
    num::plt::legend("top right", 15);
    num::plt::square();
    num::plt::savefig("toggle_trajectories.png");

    std::cout << "high barrier: left the U basin, SSA " << escaped(high_ssa) << '/' << walkers
              << " in " << reaction_events(high_ssa) << " reaction events, subsweep "
              << escaped(high_sweep) << '/' << walkers << " in " << transitions(high_sweep)
              << " exits\n";
}

void plot_shared_entrances(const reaction_network<2, level_function<2>> &low,
                           const sweep_settings &base_settings) {
    array<real> walkers, fractions;
    for (idx count : {10, 20, 50, 100, 250, 500, 1000}) {
        sweep_settings settings = base_settings;
        settings.capacity = std::max<idx>(300, count + 100);
        settings.sweep_limit = 15;
        settings.seed = 42;
        auto trajectories = subsweep_walkers(low, low_initial, count, 15.0, settings).trajectories;
        real distinct = mean_distinct_entrances(trajectories);
        walkers.push_back(static_cast<real>(count));
        fractions.push_back(distinct / static_cast<real>(count));
        std::cout << "walkers " << count
                  << ": distinct entrance states per sweep / walkers = " << fractions.back()
                  << '\n';
    }

    num::plt::subplot(1, 1);
    num::plt::plot(walkers, fractions, "Distinct entrance states / walkers",
                   "linespoints pt 7 lw 2 lc rgb '#2980b9'");
    num::plt::xlabel("walkers (m)");
    num::plt::ylabel("distinct entrance states / walkers");
    num::plt::semilogx();
    num::plt::ylim(0.0, 1.05);
    num::plt::savefig("toggle_sharing.png");
}

void plot_fixed_event_budget(const reaction_network<2, level_function<2>> &high,
                             const sweep_settings &base_settings) {
    constexpr idx walkers = 50;
    constexpr idx budget = 300;
    sweep_settings capped = base_settings;
    capped.sweep_limit = budget;
    capped.seed = 8;
    auto ssa_capped = simulate_ssa_ensemble(high, high_initial, walkers, 1, budget);
    auto sweep_capped =
        subsweep_walkers(high, high_initial, walkers, final_time, capped).trajectories;

    num::plt::subplot(1, 3);
    phase_panel(ssa_capped, walkers, "SSA trajectories", orange_shades, high_initial, 76.0, 83.0,
                105.0, "SSA after 300 reaction events");
    num::plt::next();
    phase_panel(sweep_capped, walkers, "Ordered subsweep trajectories", blue_shades, high_initial,
                76.0, 83.0, 105.0, "Ordered subsweep after 300 exits");
    num::plt::next();

    array<real> budgets, ssa_reached, sweep_reached;
    for (idx events : {idx(100), idx(300), idx(1000), idx(3000), idx(10000), idx(30000)}) {
        sweep_settings settings = base_settings;
        settings.sweep_limit = events;
        settings.seed = 8;
        budgets.push_back(static_cast<real>(events));
        ssa_reached.push_back(
            mean_time_reached(simulate_ssa_ensemble(high, high_initial, walkers, 1, events)));
        auto trajectories =
            subsweep_walkers(high, high_initial, walkers, final_time, settings).trajectories;
        sweep_reached.push_back(mean_time_reached(trajectories));
    }
    num::plt::plot(budgets, ssa_reached, "SSA", "linespoints pt 5 lw 2 lc rgb '#e67e22'");
    num::plt::plot(budgets, sweep_reached, "Ordered subsweep",
                   "linespoints pt 7 lw 2 lc rgb '#2980b9'");
    num::plt::title("Physical time reached per trajectory");
    num::plt::xlabel("events per trajectory (reactions, or exits)");
    num::plt::ylabel("time reached");
    num::plt::loglog();
    num::plt::legend("bottom right");
    num::plt::savefig("toggle_budget.png");

    for (idx k = 0; k < budgets.size(); ++k) {
        std::cout << "budget " << budgets[k] << ": SSA reached t = " << ssa_reached[k]
                  << ", subsweep reached t = " << sweep_reached[k] << '\n';
    }
}

} // namespace

int main() {
    auto high = toggle_switch(0.20);
    auto low = toggle_switch(0.08);
    sweep_settings coarse{.capacity = 600,
                          .depth = 1,
                          .negligible_rate = 1e-12,
                          .regime = regime::block,
                          .sweep_limit = 100000};
    sweep_settings fine{.capacity = 250,
                        .depth = 1,
                        .negligible_rate = 1e-12,
                        .regime = regime::block,
                        .sweep_limit = 100000};

    plot_trajectory_comparison(high, coarse);
    plot_shared_entrances(low, fine);
    plot_fixed_event_budget(high, coarse);
}
