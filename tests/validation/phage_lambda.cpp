#include "io/json.hpp"
#include "models/phage_lambda.hpp"
#include <cstdio>
#include <map>
#include <numerics.hpp>
#include <numeric>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

int ci_total(const state<11> &x) { return x[CI] + x[ROR1] + x[ROR2] + x[ROR3]; }
int cro_total(const state<11> &x) { return x[CRO] + x[COR1] + x[COR2] + x[COR3]; }

bool lytic(const state<11> &x) { return ci_total(x) <= 5 && cro_total(x) >= 4; }

bool inside(const state<11> &x, int maximum_ci, int maximum_cro) {
    return ci_total(x) <= maximum_ci && cro_total(x) <= maximum_cro;
}

array<state<11>> reachable_states(const decltype(phage_lambda()) &network, int maximum_ci,
                                  int maximum_cro) {
    array<state<11>> states{phage_lambda_lysogenic};
    unordered_set<state<11>> included{phage_lambda_lysogenic};
    for (idx i = 0; i < states.size(); ++i) {
        for (const auto &[destination, rate] : network.transitions(states[i])) {
            if (rate > 0.0 && inside(destination, maximum_ci, maximum_cro) &&
                included.insert(destination).second)
                states.push_back(destination);
        }
    }
    return states;
}

num::spmat generator(const decltype(phage_lambda()) &network, const array<state<11>> &states,
                     const unordered_map<state<11>, idx> &row, bool absorbing) {
    array<idx> rows, columns;
    array<real> values;
    for (idx i = 0; i < states.size(); ++i) {
        if (absorbing && lytic(states[i]))
            continue;
        real total = 0.0;
        for (const auto &[destination, rate] : network.transitions(states[i])) {
            total += rate;
            if (auto j = row.find(destination); j != row.end()) {
                rows.push_back(j->second);
                columns.push_back(i);
                values.push_back(rate);
            }
        }
        rows.push_back(i);
        columns.push_back(i);
        values.push_back(-total);
    }
    return num::spmat::from_triplets(states.size(), states.size(), rows, columns, values);
}

real basin_probability(const array<state<11>> &states, const num::vec<real> &probability) {
    real result = 0.0;
    for (idx i = 0; i < states.size(); ++i)
        if (lytic(states[i]))
            result += probability[i];
    return result;
}

real total_mass(const num::vec<real> &probability) {
    real result = 0.0;
    for (real value : probability)
        result += value;
    return result;
}

template <typename States, typename Probability, typename Observable>
std::map<int, real> marginal(const States &states, const Probability &probability,
                             Observable observable) {
    std::map<int, real> result;
    for (idx i = 0; i < states.size(); ++i)
        result[observable(states[i])] += probability[i];
    return result;
}

num::io::json points(const std::map<int, real> &marginal) {
    num::io::json result = num::io::json::array();
    for (const auto &[count, probability] : marginal)
        result.push_back({count, probability});
    return result;
}

real maximum_error(const std::map<int, real> &left, const std::map<int, real> &right) {
    real error = 0.0;
    for (const auto &[count, probability] : left) {
        auto it = right.find(count);
        error = std::max(error, std::abs(probability - (it == right.end() ? 0.0 : it->second)));
    }
    for (const auto &[count, probability] : right)
        if (!left.contains(count))
            error = std::max(error, std::abs(probability));
    return error;
}

} // namespace

int main(int argc, char **argv) {
    int maximum_ci = argc > 1 ? std::stoi(argv[1]) : 80;
    int maximum_cro = argc > 2 ? std::stoi(argv[2]) : 38;
    real final_time = argc > 3 ? std::stod(argv[3]) : 10000.0;
    real ci_degradation_scale = argc > 4 ? std::stod(argv[4]) : 1.0;

    auto network = phage_lambda(ci_degradation_scale);
    auto states = reachable_states(network, maximum_ci, maximum_cro);
    std::printf("lambda truncation CI <= %d, Cro <= %d: %zu reachable states\n", maximum_ci,
                maximum_cro, states.size());
    if (argc > 5 && std::string(argv[5]) == "count")
        return 0;
    idx walkers = argc > 5 ? std::stoull(argv[5]) : 0;

    unordered_map<state<11>, idx> row;
    for (idx i = 0; i < states.size(); ++i)
        row.emplace(states[i], i);
    num::vec<real> initial(states.size(), 0.0);
    initial[row.at(phage_lambda_lysogenic)] = 1.0;

    auto transient = num::restarted_expv(
        final_time, generator(network, states, row, false), initial,
        {.krylov_dimension = 50, .tolerance = 1e-11});
    auto first_passage = num::restarted_expv(
        final_time, generator(network, states, row, true), initial,
        {.krylov_dimension = 50, .tolerance = 1e-11});

    real transient_probability = basin_probability(states, transient);
    real first_passage_probability = basin_probability(states, first_passage);
    real mass = total_mass(transient);
    std::printf("t %.6g: retained mass %.12g, P(lytic) %.12g, P(T_lytic <= t) %.12g\n",
                final_time, mass, transient_probability, first_passage_probability);

    auto fsp_ci = marginal(states, transient, ci_total);
    auto fsp_cro = marginal(states, transient, cro_total);
    num::io::json output{{"time", final_time},
                         {"ci_degradation_scale", ci_degradation_scale},
                         {"reference_states", states.size()},
                         {"maximum_ci", maximum_ci},
                         {"maximum_cro", maximum_cro},
                         {"retained_mass", mass},
                         {"lytic_probability", transient_probability},
                         {"first_passage_probability", first_passage_probability},
                         {"marginals", {{"fsp", {{"ci", points(fsp_ci)},
                                                   {"cro", points(fsp_cro)}}}}}};
    if (walkers > 0) {
        sweep_settings settings{.capacity = 2000,
                                .depth = 2,
                                .regime = regime::sparse,
                                .sampling = boundary_sampling::standard,
                                .shedding = shedding_rule::randomized,
                                .seed = 3011,
                                .walkers = walkers,
                                .negligible_mass = 1e-12};
        auto sequence = subsweep_population(network, phage_lambda_lysogenic, 25, settings);
        auto density =
            reconstruct_density(sequence, num::real_talbot_contour(final_time, 14), false);
        auto sweep_ci = marginal(density.states, density.probability, ci_total);
        auto sweep_cro = marginal(density.states, density.probability, cro_total);
        output["walkers"] = walkers;
        output["reconstructed_mass"] = std::accumulate(density.probability.begin(), density.probability.end(), 0.0);
        output["marginals"]["subsweep"] =
            {{"ci", points(sweep_ci)}, {"cro", points(sweep_cro)}};
        output["maximum_displayed_marginal_error"] =
            std::max(maximum_error(fsp_ci, sweep_ci), maximum_error(fsp_cro, sweep_cro));
        real species_error = 0.0;
        for (idx species = 0; species < 11; ++species) {
            auto coordinate = [species](const state<11> &x) { return x[species]; };
            species_error =
                std::max(species_error,
                         maximum_error(marginal(states, transient, coordinate),
                                       marginal(density.states, density.probability, coordinate)));
        }
        output["maximum_species_marginal_error"] = species_error;
    }
    num::io::write_json(output, "phage_lambda_validation.json");
}
