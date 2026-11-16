#include "io/json.hpp"
#include "paper_figs/common/models.hpp"
#include <map>
#include <numerics.hpp>
#include <stdexcept>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr int enzyme_total = 10;
constexpr real final_time = 10.0;

array<state<4>> reachable_states(int substrate_total) {
    array<state<4>> states;
    for (int complex = 0; complex <= enzyme_total; ++complex) {
        for (int product = 0; product <= substrate_total - complex; ++product) {
            states.push_back(
                {substrate_total - complex - product, enzyme_total - complex, complex, product});
        }
    }
    return states;
}

distribution<state<4>> reference_density(const reaction_network<4> &rates, int substrate_total) {
    auto states = reachable_states(substrate_total);

    unordered_map<state<4>, idx> row;
    for (idx i = 0; i < states.size(); ++i) {
        row.emplace(states[i], i);
    }
    num::mat<real> Q(states.size(), states.size(), 0.0);
    for (idx i = 0; i < states.size(); ++i) {
        for (const auto &[destination, rate] : rates.transitions(states[i])) {
            Q(row.at(destination), i) += rate;
            Q(i, i) -= rate;
        }
    }

    num::vec<real> p0(states.size(), 0.0);
    p0[row.at(state<4>{substrate_total, enzyme_total, 0, 0})] = 1.0;
    num::vec<real> p = num::expv(final_time, num::operators::dense_op(Q), p0, 50, 1e-13);
    num::clip_and_normalize_nonnegative(p);
    return {std::move(states), std::move(p)};
}

num::io::json marginals(const distribution<state<4>> &density) {
    num::io::json result = num::io::json::array();
    for (idx species = 0; species < 4; ++species) {
        std::map<int, real> values;
        for (idx i = 0; i < density.states.size(); ++i) {
            values[density.states[i][species]] += density.probability[i];
        }
        num::io::json points = num::io::json::array();
        for (const auto &[count, probability] : values) {
            points.push_back({count, probability});
        }
        result.push_back(std::move(points));
    }
    return result;
}

real maximum_marginal_error(const distribution<state<4>> &left,
                            const distribution<state<4>> &right) {
    real maximum = 0.0;
    for (idx species = 0; species < 4; ++species) {
        std::map<int, real> difference;
        for (idx i = 0; i < left.states.size(); ++i)
            difference[left.states[i][species]] += left.probability[i];
        for (idx i = 0; i < right.states.size(); ++i)
            difference[right.states[i][species]] -= right.probability[i];
        for (const auto &[count, error] : difference)
            maximum = std::max(maximum, std::abs(error));
    }
    return maximum;
}

} // namespace

int main() {
    auto rate_oracle = michaelis_menten();
    sweep_settings settings{
        .capacity = 60, .depth = 1, .regime = regime::dense, .negligible_mass = 1e-6};
    auto sequence = subsweep_population(rate_oracle, michaelis_menten_initial, 30, settings);
    distribution<state<4>> density =
        reconstruct_density(sequence, num::real_talbot_contour(final_time, 24));

    auto reference = reference_density(rate_oracle, 50);
    real error = maximum_marginal_error(reference, density);

    num::io::json data;
    data["marginals"]["fsp"] = marginals(reference);
    data["marginals"]["subsweep"] = marginals(density);
    data["maximum_marginal_error"] = error;
    num::io::write_json(data, "michaelis_menten_validation.json");
    if (error > 0.04)
        throw std::runtime_error("Michaelis-Menten marginal error exceeds 0.04");
}
