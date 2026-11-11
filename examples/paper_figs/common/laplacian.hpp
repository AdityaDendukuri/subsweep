// the reversible chain of a graph Laplacian, R = H^-1 L H with H = diag(sqrt pi),
// observed through its committors: SSA, walker, and population subsweep
// estimates of E[C(X_t)] from each basin, and the panels that show them
#pragma once

#include "container/util/math.hpp"
#include "io/json.hpp"
#include "io/sparse_json.hpp"
#include "paper_figs/common/laplacian_chain.hpp"
#include "plot/plot.hpp"
#include "structures/containers/indexed_priority_queue.hpp"
#include <random>
#include <string>
#include <subsweep.hpp>

namespace subsweep::examples {

constexpr idx committor_count = 5;
using curves = std::array<array<real>, committor_count>;

struct laplacian_problem {
    num::spmat laplacian;
    array<real> h;
    array<array<real>> committors;
    std::array<idx, committor_count> starts; // the state of largest committor per basin
};

inline laplacian_problem load_laplacian(const std::string &path) {
    auto data = num::io::read_json(path);
    laplacian_problem problem{num::io::sparse_matrix(data.at("L")),
                              num::io::json_vector<real>(data.at("h")),
                              num::io::json_matrix<real>(data.at("C")),
                              {}};
    for (idx basin = 0; basin < committor_count; ++basin) {
        problem.starts[basin] = num::argmax(problem.laplacian.n_rows(), [&](idx state) {
            return problem.committors[state][basin];
        });
    }
    return problem;
}

inline array<idx> laplacian_neighborhood(const laplacian_problem &problem, idx origin,
                                         idx capacity) {
    array<bool> selected(problem.laplacian.n_rows(), false);
    num::indexed_priority_queue<real, idx, std::greater<real>> frontier(problem.laplacian.n_rows());
    array<idx> states;
    auto expose = [&](idx state) {
        for (auto entry = problem.laplacian.row_ptr()[state];
             entry < problem.laplacian.row_ptr()[state + 1]; ++entry) {
            idx neighbor = static_cast<idx>(problem.laplacian.col_idx()[entry]);
            if (neighbor != state && !selected[neighbor] && !frontier.contains(neighbor)) {
                frontier.push(neighbor, problem.h[neighbor]);
            }
        }
    };
    selected[origin] = true;
    states.push_back(origin);
    expose(origin);
    while (states.size() < capacity && !frontier.empty()) {
        idx state = frontier.top_index();
        frontier.pop();
        selected[state] = true;
        states.push_back(state);
        expose(state);
    }
    return states;
}

// the mean over per-sample curves
inline curves reduce(const array<curves> &samples, idx grid) {
    curves mean;
    for (idx j = 0; j < committor_count; ++j) {
        mean[j].assign(grid, 0.0);
        for (idx k = 0; k < grid; ++k) {
            for (const curves &sample : samples) {
                mean[j][k] += sample[j][k];
            }
            mean[j][k] /= static_cast<real>(samples.size());
        }
    }
    return mean;
}

// one direct SSA trajectory per sample, observed at `times`
inline curves ssa_committor_means(const laplacian_problem &problem, idx initial,
                                  const array<real> &times, idx samples, unsigned seed) {
    laplacian_chain rates{problem.laplacian, problem.h};
    array<curves> per_sample(samples);
#pragma omp parallel for schedule(static)
    for (idx sample = 0; sample < samples; ++sample) {
        num::rng random(seed + static_cast<unsigned>(sample));
        state<1> x{static_cast<int>(initial)};
        real time = 0.0;
        for (idx k = 0; k < times.size();) {
            array<state<1>> destinations;
            array<real> jump_rates;
            real total = 0.0;
            for (const auto &[destination, rate] : rates.transitions(x)) {
                num::append(destinations, destination);
                num::append(jump_rates, rate);
                total += rate;
            }
            real next = time + std::exponential_distribution<real>(total)(random);
            for (; k < times.size() && times[k] < next; ++k) {
                for (idx j = 0; j < committor_count; ++j) {
                    num::append(per_sample[sample][j], problem.committors[x[0]][j]);
                }
            }
            x = destinations[num::sample_categorical(view<const real>(jump_rates), random)];
            time = next;
        }
    }
    return reduce(per_sample, times.size());
}

inline curves walker_committor_means(const laplacian_problem &problem, idx initial,
                                     const array<real> &times, idx samples, unsigned seed,
                                     idx capacity) {
    laplacian_chain rate_oracle{problem.laplacian, problem.h};
    array<curves> per_sample(samples);
#pragma omp parallel for schedule(dynamic)
    for (idx sample = 0; sample < samples; ++sample) {
        num::rng random(seed + static_cast<unsigned>(sample));
        state<1> current{static_cast<int>(initial)};
        real time = 0.0;
        for (idx k = 0; k < times.size();) {
            array<state<1>> states;
            for (idx i : laplacian_neighborhood(problem, static_cast<idx>(current[0]), capacity)) {
                states.push_back(state<1>{static_cast<int>(i)});
            }
            array<real> observation_times;
            for (idx observation = k; observation < times.size(); ++observation) {
                observation_times.push_back(times[observation] - time);
            }
            auto sweep = sample_reversible_sweep(
                rate_oracle, std::move(states), current, observation_times,
                [&](const state<1> &x) { return problem.h[static_cast<idx>(x[0])]; }, random);
            for (const state<1> &x : sweep.interior_states) {
                for (idx j = 0; j < committor_count; ++j) {
                    per_sample[sample][j].push_back(problem.committors[x[0]][j]);
                }
                ++k;
            }
            current = sweep.first_exterior;
            time += sweep.exit_time;
        }
    }
    return reduce(per_sample, times.size());
}

inline curves population_committor_means(const laplacian_problem &problem, idx initial,
                                         const array<real> &times, int count,
                                         const sweep_settings &settings) {
    laplacian_chain rate_oracle{problem.laplacian, problem.h};
    array<state<1>> initial_subnetwork;
    for (idx i : laplacian_neighborhood(problem, initial, settings.capacity)) {
        initial_subnetwork.push_back(state<1>{static_cast<int>(i)});
    }
    auto sequence = subsweep_population(rate_oracle, state<1>{static_cast<int>(initial)}, count,
                                        std::move(initial_subnetwork), settings);
    curves result;
    for (real time : times) {
        auto density = reconstruct_density(sequence, num::talbot_contour(time, 14));
        for (idx j = 0; j < committor_count; ++j) {
            real mean = 0.0;
            for (idx k = 0; k < density.states.size(); ++k) {
                mean += density.probability[k] * problem.committors[density.states[k][0]][j];
            }
            result[j].push_back(mean);
        }
    }
    return result;
}

inline void plot_curves(const array<real> &times, const curves &c, const std::string &style,
                        bool label) {
    array<real> log_times(times.size());
    std::ranges::transform(times, log_times.begin(), [](real time) { return std::log10(time); });
    for (idx j = 0; j < committor_count; ++j) {
        num::plt::plot(log_times, c[j], label ? "C" + std::to_string(j + 1) : "",
                       style + " lc " + std::to_string(j + 1));
    }
}

inline void finish_panel(idx panel, idx panel_count, idx basin) {
    std::string label = "(";
    label.push_back(static_cast<char>('a' + panel));
    label += ")";
    num::plt::panel_label(label);
    num::plt::title("Initial basin " + std::to_string(basin + 1));
    num::plt::xlabel("log_{10}(time)");
    if (panel == 0) {
        num::plt::ylabel("Committor expectation");
    }
    num::plt::xlim(-12.0, -5.0);
    num::plt::ylim(-0.02, 1.02);
    num::plt::square();
    if (panel == 0) {
        num::plt::legend("top right", 13);
        num::plt::legend_rows(1);
    }
    if (panel + 1 < panel_count) {
        num::plt::next();
    }
}

inline real maximum_discrepancy(const curves &a, const curves &b) {
    real worst = 0.0;
    for (idx j = 0; j < committor_count; ++j) {
        for (idx k = 0; k < a[j].size(); ++k) {
            worst = std::max(worst, std::abs(a[j][k] - b[j][k]));
        }
    }
    return worst;
}

} // namespace subsweep::examples
