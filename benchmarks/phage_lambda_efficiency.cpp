#include "benchmark_metadata.hpp"
#include "io/json.hpp"
#include "models/phage_lambda.hpp"
#include "paper_figs/common/ssa.hpp"
#include <chrono>
#include <numeric>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

int ci_total(const state<11> &x) { return x[CI] + x[ROR1] + x[ROR2] + x[ROR3]; }
int cro_total(const state<11> &x) { return x[CRO] + x[COR1] + x[COR2] + x[COR3]; }
bool lytic(const state<11> &x) { return ci_total(x) <= 5 && cro_total(x) >= 4; }

template <class Function>
real elapsed(Function function) {
    auto start = std::chrono::steady_clock::now();
    function();
    return std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count();
}

struct estimate {
    real probability = 0.0;
    real mass = 1.0;
    real seconds = 0.0;
    real work = 0.0;
};

estimate ssa_estimate(const decltype(phage_lambda()) &network, idx walkers, real final_time,
                      unsigned seed) {
    estimate result;
    result.seconds = elapsed([&] {
        for (idx walker = 0; walker < walkers; ++walker) {
            auto trajectory =
                simulate_ssa(network, phage_lambda_lysogenic, final_time, seed + walker);
            result.probability += lytic(trajectory.states.back());
            result.work += trajectory.sweeps();
        }
    });
    result.probability /= walkers;
    result.work /= walkers;
    return result;
}

estimate sweep_estimate(const decltype(phage_lambda()) &network, idx walkers, real final_time,
                        unsigned seed, idx capacity, idx sweeps, idx talbot_nodes,
                        shedding_rule shedding) {
    estimate result;
    sweep_settings settings{.capacity = capacity,
                            .depth = 2,
                            .regime = regime::sparse,
                            .sampling = boundary_sampling::standard,
                            .shedding = shedding,
                            .seed = seed,
                            .walkers = walkers,
                            .negligible_mass = 1e-12};
    result.seconds = elapsed([&] {
        auto sequence = subsweep_population(network, phage_lambda_lysogenic, sweeps, settings);
        auto density = reconstruct_density(
            sequence, num::real_talbot_contour(final_time, talbot_nodes), false);
        result.mass = std::accumulate(density.probability.begin(), density.probability.end(), 0.0);
        for (idx i = 0; i < density.states.size(); ++i)
            if (lytic(density.states[i]))
                result.probability += density.probability[i];
        result.work = sequence.sweeps();
    });
    return result;
}

num::io::json row(const char *method, idx walkers, idx repeat, const estimate &x) {
    return {{"method", method},
            {"walkers", walkers},
            {"repeat", repeat},
            {"seconds", x.seconds},
            {"lytic_probability", x.probability},
            {"mass", x.mass},
            {"work", x.work}};
}

} // namespace

int main(int argc, char **argv) {
    auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    auto walker_counts =
        config.value("phage_lambda_walkers",
                     array<idx>{100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000});
    real final_time = config.value("phage_lambda_final_time", 1000.0);
    idx capacity = config.value("phage_lambda_capacity", idx{2000});
    idx sweeps = config.value("phage_lambda_sweeps", idx{25});
    idx talbot_nodes = config.value("phage_lambda_talbot_nodes", idx{14});
    idx repeats = config.value("phage_lambda_repeats", idx{20});
    bool randomized_shedding = config.value("phage_lambda_randomized_shedding", true);
    real ci_degradation_scale = config.value("phage_lambda_ci_degradation_scale", 1.0);
    real reference_probability =
        config.value("phage_lambda_reference_probability", 0.00364953255664);
    real reference_first_passage =
        config.value("phage_lambda_reference_first_passage", 0.00588609533003);
    idx reference_states = config.value("phage_lambda_reference_states", idx{82071});
    auto network = phage_lambda(ci_degradation_scale);
    idx maximum_walkers = 0;
    for (idx walkers : walker_counts)
        maximum_walkers = std::max(maximum_walkers, walkers);
    unsigned seed_stride = static_cast<unsigned>(maximum_walkers + 7919);

    num::io::json rows = num::io::json::array();
    for (idx walkers : walker_counts) {
        for (idx repeat = 0; repeat < repeats; ++repeat) {
            unsigned seed = 3011 + seed_stride * repeat;
            rows.push_back(
                row("SSA", walkers, repeat, ssa_estimate(network, walkers, final_time, seed)));
            rows.push_back(row("Sweep", walkers, repeat,
                               sweep_estimate(network, walkers, final_time, seed, capacity, sweeps,
                                              talbot_nodes,
                                              randomized_shedding ? shedding_rule::randomized
                                                                  : shedding_rule::exact)));
        }
    }
    num::io::write_json({{"metadata", benchmarks::metadata()},
                         {"reference_states", reference_states},
                         {"reference_lytic_probability", reference_probability},
                         {"reference_first_passage_probability", reference_first_passage},
                         {"ci_degradation_scale", ci_degradation_scale},
                         {"randomized_shedding", randomized_shedding},
                         {"rows", rows}},
                        "phage_lambda_efficiency.json");
}
