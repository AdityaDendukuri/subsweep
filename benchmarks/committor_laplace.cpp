#include "io/json.hpp"
#include "paper_figs/common/laplacian.hpp"
#include <stdexcept>

using namespace subsweep;
using namespace subsweep::examples;

constexpr idx initial_size = 500;
constexpr idx subnetwork_target = 6000;
constexpr idx sweep_count = 6;
constexpr idx talbot_nodes = 14;

static num::io::json laplace_committor_means(const laplacian_problem &problem, idx initial,
                                             const array<array<num::contour_node>> &contours) {
    laplacian_chain rates{problem.laplacian, problem.h};
    array<state<1>> states;
    for (idx i : laplacian_neighborhood(problem, initial, initial_size)) {
        states.push_back(state<1>{static_cast<int>(i)});
    }

    subnetwork<state<1>> D;
    update_subnetwork(D, states, rates);
    const idx initial_row = *D.find(state<1>{static_cast<int>(initial)});
    array<sweep_transform> transforms;
    array<array<state<1>>> sweep_states;
    array<idx> sizes;
    for (idx sweep = 0; sweep < sweep_count; ++sweep) {
        transforms.push_back({D.matrix()});
        sweep_states.emplace_back(D.states().begin(), D.states().end());
        sizes.push_back(D.size());
        if (sweep + 1 == sweep_count) {
            break;
        }

        array<state<1>> next;
        unordered_map<state<1>, idx> boundary;
        array<idx> rows, columns;
        array<real> values;
        for (const auto &source : states) {
            for (const auto &[destination, rate] : rates.transitions(source)) {
                if (D.find(destination)) {
                    continue;
                }
                auto [entry, added] = boundary.try_emplace(destination, next.size());
                if (added) {
                    next.push_back(destination);
                }
                rows.push_back(entry->second);
                columns.push_back(*D.find(source));
                values.push_back(rate);
            }
        }
        if (next.empty()) {
            break;
        }

        // Keep every entrance and fill the remaining space with old states of
        // highest weight.
        std::stable_sort(states.begin(), states.end(), [&](const auto &a, const auto &b) {
            return problem.h[a[0]] > problem.h[b[0]];
        });
        if (next.size() < subnetwork_target) {
            const idx retain = std::min(states.size(), subnetwork_target - next.size());
            next.insert(next.end(), states.begin(), states.begin() + retain);
        }
        update_subnetwork(D, next, rates);
        for (idx &row : rows) {
            row = *D.find(next[row]);
        }
        transforms.back().T =
            num::spmat::from_triplets(D.size(), sizes.back(), rows, columns, values);
        states = std::move(next);
    }

    const auto local = inverse_laplace_batch(transforms, initial_row, contours, {.dense_limit = 0});
    curves means;
    array<real> retained_mass, negative_mass;
    for (const auto &sweeps : local) {
        num::vec<real> density(problem.laplacian.n_rows(), 0.0);
        for (idx r = 0; r < sweeps.size(); ++r) {
            for (idx i = 0; i < sweeps[r].size(); ++i) {
                density[sweep_states[r][i][0]] += sweeps[r][i];
            }
        }
        real mass = 0.0, negative = 0.0;
        std::array<real, committor_count> mean{};
        for (idx i = 0; i < density.size(); ++i) {
            mass += density[i];
            negative += std::max(0.0, -density[i]);
            for (idx j = 0; j < committor_count; ++j) {
                mean[j] += density[i] * problem.committors[i][j];
            }
        }
        if (!(mass > 0.0) || !std::isfinite(mass) || !std::isfinite(negative)) {
            throw std::runtime_error("committor reconstruction has invalid retained mass");
        }
        retained_mass.push_back(mass);
        negative_mass.push_back(negative);
        for (idx j = 0; j < committor_count; ++j) {
            means[j].push_back(mean[j]);
        }
    }

    const real doubled_mass = retained_mass.back();
    retained_mass.pop_back();
    negative_mass.pop_back();
    real node_difference = std::abs(doubled_mass - retained_mass.back());
    for (auto &curve : means) {
        const real doubled_mean = curve.back();
        curve.pop_back();
        node_difference = std::max(node_difference, std::abs(doubled_mean - curve.back()));
    }
    return {{"subnetwork_sizes", sizes},
            {"subsweep", means},
            {"retained_mass", retained_mass},
            {"negative_mass", negative_mass},
            {"endpoint_node_difference", node_difference}};
}

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    const auto problem =
        load_laplacian(config.value("laplacian_file", "laplacians/cs-medium.json"));
    const auto grid = num::logspace(-12.0, -5.0, 29);
    array<real> times(grid.begin(), grid.end());
    const auto reference_file = config.value("committor_ssa_reference", std::string{});
    num::io::json reference;
    if (!reference_file.empty()) {
        reference = num::io::read_json(reference_file);
        const auto reference_times = num::io::json_vector<real>(reference.at("times"));
        if (reference_times.size() != times.size() ||
            !std::equal(times.begin(), times.end(), reference_times.begin(),
                        [](real a, real b) { return std::abs(a - b) <= 1e-12 * a; })) {
            throw std::invalid_argument("committor SSA reference has a different time grid");
        }
        times = reference_times;
    }
    array<array<num::contour_node>> contours;
    for (real time : times) {
        contours.push_back(num::real_talbot_contour(time, talbot_nodes));
    }
    contours.push_back(num::real_talbot_contour(times.back(), 2 * talbot_nodes));

    num::io::json data;
    data["times"] = times;
    data["talbot_nodes"] = talbot_nodes;
    data["subnetwork_target"] = subnetwork_target;
    real maximum_error = 0.0;
    for (idx basin = 0; basin < committor_count; ++basin) {
        auto result = laplace_committor_means(problem, problem.starts[basin], contours);
        curves ssa, means;
        if (reference.is_null()) {
            ssa = ssa_committor_means(problem, problem.starts[basin], times,
                                      5 * config.value("trajectories", 1000),
                                      30000 + static_cast<unsigned>(basin));
        } else {
            const auto &ssa_ref = reference.at("basins").at(basin).at("ssa");
            for (idx j = 0; j < committor_count; ++j) {
                ssa[j] = num::io::json_vector<real>(ssa_ref.at(j));
                if (ssa[j].size() != times.size()) {
                    throw std::invalid_argument("committor SSA reference has an incomplete curve");
                }
            }
        }
        for (idx j = 0; j < committor_count; ++j) {
            means[j] = num::io::json_vector<real>(result["subsweep"][j]);
        }
        maximum_error = std::max(maximum_error, maximum_discrepancy(means, ssa));
        result["ssa"] = ssa;
        data["basins"].push_back(std::move(result));
    }
    data["maximum_absolute_error"] = maximum_error;
    num::io::write_json(data, "committor_laplace.json");
    if (maximum_error > 0.08) {
        throw std::runtime_error("committor error exceeds 0.08");
    }
}
