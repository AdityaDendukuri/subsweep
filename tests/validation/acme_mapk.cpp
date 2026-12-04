#include "models/acme_mapk.hpp"
#include "io/json.hpp"
#include <cmath>
#include <cstdio>
#include <map>
#include <numerics.hpp>
#include <stdexcept>
#include <numeric>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

int mek_count(const state<16> &x) {
    return x[MEK] + x[K_MEK_Y] + x[K_MEK_T] + x[KpY_MEK] + x[KpT_MEK];
}

bool inside(const state<16> &x, int maximum_erk, int maximum_mek) {
    return int(acme_mapk_erk_count(x)) <= maximum_erk && mek_count(x) <= maximum_mek;
}

int phosphorylation_state(const state<16> &x, int group) {
    switch (group) {
    case 0:
        return x[K] + x[K_MEK_Y] + x[K_MEK_T] + x[K_MKP3_T] + x[K_MKP3_Y];
    case 1:
        return x[KpY] + x[KpY_MEK] + x[KpY_MKP3];
    case 2:
        return x[KpT] + x[KpT_MEK] + x[KpT_MKP3_Y] + x[KpT_MKP3_T];
    default:
        return x[Kpp] + x[Kpp_MKP3];
    }
}

template <class States, class Probability>
num::io::json marginal(const States &states, const Probability &probability, int group) {
    std::map<int, real> values;
    for (idx i = 0; i < states.size(); ++i)
        values[phosphorylation_state(states[i], group)] += probability[i];
    num::io::json result = num::io::json::array();
    for (const auto &[count, value] : values)
        result.push_back({count, value});
    return result;
}

array<state<16>> reachable_states(const reaction_network<16, acme_mapk_level_function> &network,
                                  int maximum_erk, int maximum_mek) {
    array<state<16>> states{acme_mapk_initial};
    unordered_set<state<16>> included{acme_mapk_initial};
    for (idx i = 0; i < states.size(); ++i) {
        if (states[i] == acme_mapk_target)
            continue;
        for (const auto &[destination, rate] : network.transitions(states[i])) {
            if (rate > 0.0 && inside(destination, maximum_erk, maximum_mek) &&
                included.insert(destination).second)
                states.push_back(destination);
        }
    }
    return states;
}

} // namespace

int main(int argc, char **argv) {
    int maximum_erk = argc > 1 ? std::stoi(argv[1]) : 6;
    int maximum_mek = argc > 2 ? std::stoi(argv[2]) : 3;
    constexpr real published_probability = 6.047e-9;

    auto network = acme_mapk();
    auto states = reachable_states(network, maximum_erk, maximum_mek);
    unordered_map<state<16>, idx> row;
    for (idx i = 0; i < states.size(); ++i)
        row.emplace(states[i], i);
    if (argc > 3 && std::string(argv[3]) == "count") {
        std::printf("maximum ERK %d, maximum MEK %d: %zu reachable states\n", maximum_erk,
                    maximum_mek, states.size());
        return 0;
    }

    array<idx> rows, columns;
    array<real> values;
    for (idx i = 0; i < states.size(); ++i) {
        if (states[i] == acme_mapk_target)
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

    num::spmat generator =
        num::spmat::from_triplets(states.size(), states.size(), rows, columns, values);
    num::vec<real> probability(states.size(), 0.0);
    probability[row.at(acme_mapk_initial)] = 1.0;
    probability = num::restarted_expv(10.0, generator, probability,
                                      {.krylov_dimension = 50, .tolerance = 1e-12});
    real computed = probability[row.at(acme_mapk_target)];
    real relative_error = std::abs(computed - published_probability) / published_probability;
    std::printf("states %zu, P(T <= 10 s) %.12e, published %.12e, relative error %.3e\n",
                states.size(), computed, published_probability, relative_error);
    if (relative_error > 0.05)
        throw std::runtime_error("ACME MAPK first-passage probability does not match the paper");

    rows.clear();
    columns.clear();
    values.clear();
    for (idx i = 0; i < states.size(); ++i) {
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
    generator = num::spmat::from_triplets(states.size(), states.size(), rows, columns, values);
    probability = num::vec<real>(states.size(), 0.0);
    probability[row.at(acme_mapk_initial)] = 1.0;
    auto at_ten = num::restarted_expv(10.0, generator, probability,
                                      {.krylov_dimension = 50, .tolerance = 1e-12});
    std::printf("t=10 s: transient target probability %.12e\n", at_ten[row.at(acme_mapk_target)]);
    probability = num::restarted_expv(100.0, generator, probability,
                                      {.krylov_dimension = 50, .tolerance = 1e-12});
    real mass = 0.0, mean = 0.0, active = 0.0;
    for (idx i = 0; i < states.size(); ++i) {
        real value = states[i][Kpp] + states[i][Kpp_MKP3];
        mass += probability[i];
        mean += probability[i] * value;
        active += probability[i] * (value > 0.0);
    }
    std::printf("t=100 s: mass %.12g, mean active ERK %.12g, P(active) %.12g\n", mass, mean,
                active);

    probability = num::vec<real>(states.size(), 0.0);
    probability[row.at(acme_mapk_initial)] = 1.0;
    probability = num::restarted_expv(2000.0, generator, probability,
                                      {.krylov_dimension = 50, .tolerance = 1e-12});
    mass = 0.0;
    for (real value : probability)
        mass += value;
    std::printf("t=2000 s: retained mass %.12g\n", mass);

    sweep_settings settings{.capacity = 300,
                            .depth = 2,
                            .regime = regime::sparse,
                            .sampling = boundary_sampling::standard,
                            .shedding = shedding_rule::exact,
                            .seed = 42,
                            .walkers = 2000,
                            .negligible_mass = 1e-12};
    auto sequence = subsweep_population(network, acme_mapk_initial, 80, settings);
    auto sweep = reconstruct_density(sequence, num::real_talbot_contour(2000.0, 24), false);
    real sweep_mass = std::accumulate(sweep.probability.begin(), sweep.probability.end(), 0.0);
    std::printf("t=2000 s: sweep mass %.12g\n", sweep_mass);
    if (std::abs(sweep_mass - mass) > 0.04)
        throw std::runtime_error("ACME MAPK sweep reconstruction has incomplete mass");

    num::io::json output{{"time", 2000.0},
                         {"reference_states", states.size()},
                         {"fsp_mass", mass},
                         {"subsweep_mass", sweep_mass},
                         {"published_first_passage_probability", published_probability},
                         {"computed_first_passage_probability", computed}};
    for (int group = 0; group < 4; ++group) {
        output["marginals"]["fsp"].push_back(marginal(states, probability, group));
        output["marginals"]["subsweep"].push_back(marginal(sweep.states, sweep.probability, group));
    }
    num::io::write_json(output, "acme_mapk_validation.json");
}
