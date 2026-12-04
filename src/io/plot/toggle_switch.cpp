#include "models/toggle_switch.hpp"
#include "paper_figs/common/ssa.hpp"
#include "plot/plot.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr real final_time = 500.0;
constexpr int basin = 30; // V count that counts as having left the U basin
constexpr std::array<const char *, 5> orange_shades{"#8c3b13", "#b54f18", "#d96b26", "#ec8d4a",
                                                    "#f2b27b"};
constexpr std::array<const char *, 5> blue_shades{"#174a6e", "#236b94", "#2980b9", "#519dcc",
                                                  "#83b7d9"};

array<trajectory<state<2>>>
simulate_ssa_ensemble(const decltype(toggle_switch(1.0)) &rates, const state<2> &initial,
                      idx walkers, unsigned first_seed, idx events = 10000000) {
    array<trajectory<state<2>>> result;
    for (idx walker = 0; walker < walkers; ++walker) {
        result.push_back(simulate_ssa(rates, initial, final_time, first_seed + walker, events));
    }
    return result;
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

const state<2> high_initial{17, 1};

// one phase-plane panel of (u, v) trajectories with the start and basin markers
template <int Species>
inline void phase_panel(const array<trajectory<state<Species>>> &trajectories, idx count,
                        const char *label, const std::array<const char *, 5> &colors,
                        const state<Species> &start, real u_basin, real v_basin, real plot_max,
                        const char *title, int legend_font_size = 15, bool show_legend = true) {
    for (idx i = 0; i < count && i < trajectories.size(); ++i) {
        array<real> u, v;
        for (const auto &x : trajectories[i].states) {
            num::append(u, static_cast<real>(x[0]));
            num::append(v, static_cast<real>(x[1]));
        }
        num::plt::plot(u, v, i == 0 ? label : "",
                       std::string("lines lw 0.8 lc rgb '") + colors[i % colors.size()] + "'");
    }
    num::plt::plot(array<real>{real(start[0])}, array<real>{real(start[1])}, "Start",
                   "points pt 9 ps 1.8 lc rgb '#000000'");
    num::plt::plot(array<real>{u_basin}, array<real>{0.06 * v_basin}, "U-high basin",
                   "points pt 9 ps 2.3 lc rgb '#7b2cbf'");
    num::plt::plot(array<real>{0.06 * u_basin}, array<real>{v_basin}, "V-high basin",
                   "points pt 11 ps 2.3 lc rgb '#2a9d8f'");
    num::plt::panel_label(title);
    num::plt::xlabel("U");
    num::plt::ylabel("V");
    num::plt::xlim(0.0, plot_max);
    num::plt::ylim(0.0, plot_max);
    num::plt::equal_axes();
    if (show_legend) {
        num::plt::legend("top right", legend_font_size);
    }
}

void plot_trajectory_comparison(const decltype(toggle_switch(1.0)) &high,
                                const sweep_settings &settings) {
    constexpr idx walkers = 50;
    auto high_ssa = simulate_ssa_ensemble(high, high_initial, walkers, 1);
    sweep_settings sweep = settings;
    sweep.seed = 8;
    auto high_sweep = subsweep_walkers(high, high_initial, walkers, final_time, sweep).trajectories;
    num::plt::subplot(1, 2);
    num::plt::figure(1200, 500, 20);
    phase_panel(high_ssa, walkers, "SSA trajectories", orange_shades, high_initial, 76.0, 83.0,
                105.0, "(a)", 18, true);
    num::plt::title("SSA");
    num::plt::next();
    phase_panel(high_sweep, walkers, "Subsweep trajectories", blue_shades, high_initial, 76.0, 83.0,
                105.0, "(b)", 18, false);
    num::plt::title("Subsweep");
    num::plt::savefig("toggle_trajectories.png");

    std::cout << "high barrier: left the U basin, SSA " << escaped(high_ssa) << '/' << walkers
              << " in " << reaction_events(high_ssa) << " reaction events, subsweep "
              << escaped(high_sweep) << '/' << walkers << " in " << transitions(high_sweep)
              << " exits\n";
}

} // namespace

int main() {
    auto high = toggle_switch(0.20);
    sweep_settings coarse{.capacity = 600,
                          .depth = 1,
                          .negligible_rate = 1e-12,
                          .regime = regime::block,
                          .sweep_limit = 100000};
    plot_trajectory_comparison(high, coarse);
}
