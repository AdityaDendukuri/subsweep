// three toggle-switch experiments from the paper: trajectory comparison,
// shared entrances, and physical time reached under a fixed event budget
#include "paper_figs/common/models.hpp"
#include "paper_figs/common/ordered_sweeps.hpp"
#include "paper_figs/common/ssa.hpp"
#include "paper_figs/common/summary.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

// the block regime, from the U count the toggle-switch network carries as its level
array<trajectory<state>> run_ordered_ensemble(const reaction_network<level_function> &rates,
                                              const state &initial, idx walkers,
                                              const sweep_settings &settings, real final_time,
                                              unsigned seed) {
    auto compute_Z = [](const auto &D, auto previous) {
        return num::lu(D.matrix(), num::blocks(D.levels()), previous, D.changed());
    };
    return run_ordered_sweeps(rates, initial, walkers, final_time, settings, compute_Z, seed);
}

// the mean number of distinct current states per sweep
real mean_distinct_entrances(const array<trajectory<state>> &trajectories) {
    idx total_distinct = 0, sweep_count = 0, most_sweeps = 0;
    for (const auto &trajectory : trajectories) {
        most_sweeps = std::max(most_sweeps, trajectory.sweeps());
    }
    for (idx sweep = 0; sweep < most_sweeps; ++sweep) {
        unordered_set<state> current_states;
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

array<trajectory<state>> simulate_ssa_ensemble(const reaction_network<level_function> &rates,
                                               const state &initial, idx walkers,
                                               unsigned first_seed, idx events = 10000000) {
    array<trajectory<state>> result;
    for (idx walker = 0; walker < walkers; ++walker) {
        result.push_back(simulate_ssa(rates, initial, final_time, first_seed + walker, events));
    }
    return result;
}

// the physical time the trajectories of an ensemble have reached, on average
real mean_time_reached(const array<trajectory<state>> &trajectories) {
    real total = 0.0;
    for (const auto &trajectory : trajectories) {
        total += trajectory.times.back() / static_cast<real>(trajectories.size());
    }
    return total;
}

// how many trajectories left the U basin, and what they cost
idx escaped(const array<trajectory<state>> &trajectories) {
    idx count = 0;
    for (const auto &trajectory : trajectories) {
        int highest = 0;
        for (const state &x : trajectory.states) {
            highest = std::max(highest, x[1]);
        }
        if (highest >= basin) {
            ++count;
        }
    }
    return count;
}

idx transitions(const array<trajectory<state>> &trajectories) {
    idx total = 0;
    for (const auto &trajectory : trajectories) {
        total += trajectory.states.size() - 1;
    }
    return total;
}

idx reaction_events(const array<trajectory<state>> &trajectories) {
    idx total = 0;
    for (const auto &trajectory : trajectories) {
        total += trajectory.sweeps();
    }
    return total;
}

// the high barrier at s = 0.20 from (17, 1), and the low barrier at s = 0.08 from (7, 1)
const state high_initial{17, 1}, low_initial{7, 1};

void plot_trajectory_comparison(const reaction_network<level_function> &high,
                                const reaction_network<level_function> &low,
                                const sweep_settings &coarse, const sweep_settings &fine) {
    constexpr idx walkers = 50;
    auto high_ssa = simulate_ssa_ensemble(high, high_initial, walkers, 1);
    auto high_sweep = run_ordered_ensemble(high, high_initial, walkers, coarse, final_time, 8);
    auto low_ssa = simulate_ssa_ensemble(low, low_initial, walkers, 10);
    auto low_sweep = run_ordered_ensemble(low, low_initial, walkers, fine, final_time, 42);

    num::plt::subplot(2, 2);
    phase_panel(high_ssa, walkers, "SSA trajectories", "#e67e22", high_initial, 76.0, 83.0, 105.0,
                "High barrier (s=0.20): SSA");
    num::plt::next();
    phase_panel(high_sweep, walkers, "Ordered subsweep trajectories", "#2980b9", high_initial, 76.0,
                83.0, 105.0, "High barrier (s=0.20): ordered subsweep");
    num::plt::next();
    phase_panel(low_ssa, walkers, "SSA trajectories", "#e67e22", low_initial, 30.5, 33.5, 45.0,
                "Low barrier (s=0.08): SSA");
    num::plt::next();
    phase_panel(low_sweep, walkers, "Ordered subsweep trajectories", "#2980b9", low_initial, 30.5,
                33.5, 45.0, "Low barrier (s=0.08): ordered subsweep");
    num::plt::savefig("toggle_trajectories.png");

    std::cout << "high barrier: left the U basin, SSA " << escaped(high_ssa) << '/' << walkers
              << " in " << reaction_events(high_ssa) << " reaction events, subsweep "
              << escaped(high_sweep) << '/' << walkers << " in " << transitions(high_sweep)
              << " exits\n";
    std::cout << "low barrier: left the U basin, SSA " << escaped(low_ssa) << '/' << walkers
              << " in " << reaction_events(low_ssa) << " reaction events, subsweep "
              << escaped(low_sweep) << '/' << walkers << " in " << transitions(low_sweep)
              << " exits\n";
}

void plot_shared_entrances(const reaction_network<level_function> &low,
                           const sweep_settings &base_settings) {
    array<real> walkers, fractions;
    for (idx count : {10, 20, 50, 100, 250, 500, 1000}) {
        sweep_settings settings = base_settings;
        settings.capacity = std::max<idx>(300, count + 100);
        settings.sweep_limit = 15;
        real distinct = mean_distinct_entrances(
            run_ordered_ensemble(low, low_initial, count, settings, 15.0, 42));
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

void plot_fixed_event_budget(const reaction_network<level_function> &high,
                             const sweep_settings &base_settings) {
    constexpr idx walkers = 50;
    constexpr idx budget = 300;
    sweep_settings capped = base_settings;
    capped.sweep_limit = budget;
    auto ssa_capped = simulate_ssa_ensemble(high, high_initial, walkers, 1, budget);
    auto sweep_capped = run_ordered_ensemble(high, high_initial, walkers, capped, final_time, 8);

    num::plt::subplot(1, 3);
    phase_panel(ssa_capped, walkers, "SSA trajectories", "#e67e22", high_initial, 76.0, 83.0,
                105.0, "SSA after 300 reaction events");
    num::plt::next();
    phase_panel(sweep_capped, walkers, "Ordered subsweep trajectories", "#2980b9", high_initial,
                76.0, 83.0, 105.0, "Ordered subsweep after 300 exits");
    num::plt::next();

    array<real> budgets, ssa_reached, sweep_reached;
    for (idx events : {idx(100), idx(300), idx(1000), idx(3000), idx(10000), idx(30000)}) {
        sweep_settings settings = base_settings;
        settings.sweep_limit = events;
        budgets.push_back(static_cast<real>(events));
        ssa_reached.push_back(
            mean_time_reached(simulate_ssa_ensemble(high, high_initial, walkers, 1, events)));
        sweep_reached.push_back(mean_time_reached(
            run_ordered_ensemble(high, high_initial, walkers, settings, final_time, 8)));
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
    auto high = toggle_switch(0.20), low = toggle_switch(0.08);
    sweep_settings coarse{.capacity = 600};
    coarse.negligible_rate = 1e-12;
    coarse.sweep_limit = 100000;
    sweep_settings fine{.capacity = 250};
    fine.negligible_rate = 1e-12;
    fine.sweep_limit = 100000;

    plot_trajectory_comparison(high, low, coarse, fine);
    plot_shared_entrances(low, fine);
    plot_fixed_event_budget(high, coarse);
}
