// ordered subsweep versus SSA on the Oregonator: ensemble means of the
// three species through the final time, with 95% bands
#include "paper_figs/common/models.hpp"
#include "paper_figs/common/ordered_sweeps.hpp"
#include "paper_figs/common/ssa.hpp"
#include "paper_figs/common/summary.hpp"
#include <fstream>
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

// the block regime, from the levels the Oregonator network carries
array<trajectory<state>> simulate_ordered(const reaction_network<level_function> &rates,
                                          idx walkers, real final_time,
                                          const sweep_settings &settings) {
    auto compute_Z = [](const auto &D, auto previous) {
        return num::lu(D.matrix(), num::blocks(D.levels()), previous, D.changed());
    };
    return run_ordered_sweeps(rates, oregonator_initial, walkers, final_time, settings, compute_Z,
                              42);
}

array<trajectory<state>> simulate_ssa_ensemble(const reaction_network<level_function> &rates,
                                               idx walkers, real final_time, idx event_limit) {
    array<trajectory<state>> trajectories(walkers);
#pragma omp parallel for schedule(dynamic)
    for (int walker = 0; walker < static_cast<int>(walkers); ++walker) {
        trajectories[walker] =
            simulate_ssa(rates, oregonator_initial, final_time, 42 + walker, event_limit);
    }
    return trajectories;
}

// the exits of subsweep trajectories, or the reaction events of SSA ones
idx count_transitions(const array<trajectory<state>> &trajectories) {
    idx total = 0;
    for (const auto &trajectory : trajectories) {
        total += trajectory.sweeps();
    }
    return total;
}

void plot_species_means(const array<trajectory<state>> &sweep_trajectories,
                        const array<trajectory<state>> &ssa_trajectories, real final_time,
                        idx samples) {
    array<real> times(samples);
    for (idx k = 0; k < samples; ++k) {
        times[k] = final_time * static_cast<real>(k) / static_cast<real>(samples - 1);
    }

    const char *labels[] = {"X", "Y", "Z"};
    std::ofstream accuracy("oregonator_accuracy.csv");
    accuracy << "species,subsweep_vs_ssa_relative_rmse,ssa_split_relative_rmse,standardized_rms\n";
    num::plt::subplot(1, 3);
    for (idx component = 0; component < 3; ++component) {
        trajectory_summary sweep = summarize(sweep_trajectories, times, component);
        trajectory_summary reference = summarize(ssa_trajectories, times, component);
        idx half = ssa_trajectories.size() / 2;
        accuracy << labels[component] << ',' << relative_rmse(sweep.mean, reference.mean) << ','
                 << relative_rmse(
                        summarize(ssa_trajectories, times, component, 0, half).mean,
                        summarize(ssa_trajectories, times, component, half, 2 * half).mean)
                 << ',' << standardized_rms(sweep, reference) << '\n';

        plot_confidence_band(times, sweep, "#1f77b4");
        plot_confidence_band(times, reference, "#ff7f0e");
        num::plt::plot(times, sweep.mean, "Ordered subsweep mean", "lines lw 2 lc rgb '#1f77b4'");
        num::plt::plot(times, reference.mean, "SSA mean", "lines lw 2 lc rgb '#ff7f0e'");
        num::plt::title(labels[component]);
        num::plt::xlabel("physical time");
        num::plt::ylabel("molecule count");
        num::plt::xlim(0.0, final_time);
        num::plt::legend();
        if (component + 1 < 3) {
            num::plt::next();
        }
    }
    num::plt::savefig("oregonator_mean_time.png");
}

} // namespace

int main() {
    constexpr idx walkers = 100, ssa_walkers = 200, samples = 601;
    constexpr real final_time = 1.5;
    auto rates = oregonator();
    sweep_settings settings{.capacity = 120, .sweep_limit = 600000};

    auto sweep_trajectories = simulate_ordered(rates, walkers, final_time, settings);
    auto ssa_trajectories =
        simulate_ssa_ensemble(rates, ssa_walkers, final_time, settings.sweep_limit);

    idx ssa_event_count = count_transitions(ssa_trajectories);
    idx sweep_exits = count_transitions(sweep_trajectories);
    plot_species_means(sweep_trajectories, ssa_trajectories, final_time, samples);
    std::cout << "Oregonator: subsweep exits=" << sweep_exits
              << ", SSA reaction events=" << ssa_event_count
              << ", event reduction=" << real(ssa_event_count) / real(sweep_exits) << "x\n";
}
