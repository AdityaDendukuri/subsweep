#include "io/json.hpp"
#include "paper_figs/common/models.hpp"
#include "paper_figs/common/ssa.hpp"
#include "paper_figs/common/summary.hpp"
#include <stdexcept>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

array<trajectory<state<3>>>
simulate_ssa_ensemble(const reaction_network<3, level_function<3>> &rates, idx walkers,
                      real final_time, idx event_limit) {
    array<trajectory<state<3>>> trajectories(walkers);
#pragma omp parallel for schedule(dynamic)
    for (int walker = 0; walker < static_cast<int>(walkers); ++walker) {
        trajectories[walker] =
            simulate_ssa(rates, oregonator_initial, final_time, 42 + walker, event_limit);
    }
    return trajectories;
}

} // namespace

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    const idx walkers = config.value("oregonator_validation_trajectories", 100);
    const idx ssa_walkers = 2 * walkers;
    const idx samples = config.value("oregonator_time_samples", 601);
    constexpr real final_time = 1.5;
    auto rate_oracle = oregonator();
    sweep_settings settings{.capacity = 120,
                            .depth = 1,
                            .negligible_rate = 1e-6,
                            .regime = regime::block,
                            .sweep_limit = 600000};

    auto sweep_trajectories =
        subsweep_walkers(rate_oracle, oregonator_initial, walkers, final_time, settings)
            .trajectories;
    auto ssa_trajectories =
        simulate_ssa_ensemble(rate_oracle, ssa_walkers, final_time, settings.sweep_limit);

    array<real> times(samples);
    for (idx k = 0; k < samples; ++k)
        times[k] = final_time * static_cast<real>(k) / static_cast<real>(samples - 1);

    num::io::json data;
    data["times"] = times;
    real maximum_error = 0.0;
    for (idx component = 0; component < 3; ++component) {
        trajectory_summary sweep = summarize(sweep_trajectories, times, component);
        trajectory_summary ssa = summarize(ssa_trajectories, times, component);
        maximum_error = std::max(maximum_error, relative_rmse(sweep.mean, ssa.mean));
        data["species"][component]["subsweep"] = {
            {"mean", sweep.mean}, {"lower", sweep.lower}, {"upper", sweep.upper}};
        data["species"][component]["ssa"] = {
            {"mean", ssa.mean}, {"lower", ssa.lower}, {"upper", ssa.upper}};
    }
    data["maximum_relative_rmse"] = maximum_error;
    num::io::write_json(data, "oregonator_trajectories.json");
    if (maximum_error > 0.20)
        throw std::runtime_error("Oregonator relative RMSE exceeds 0.20");
}
