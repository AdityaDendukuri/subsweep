// the reversible chain of a graph Laplacian, R = H^-1 L H with H = diag(sqrt pi),
// observed through its committors: SSA, walker, and population subsweep
// estimates of E[C(X_t)] from each basin, and the panels that show them
#pragma once

#include "container/util/math.hpp"
#include "io/json.hpp"
#include "io/sparse_json.hpp"
#include "linear/expv/expv.hpp"
#include "paper_figs/common/laplacian_chain.hpp"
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

inline curves conditional_mean_committor_means(const laplacian_problem &problem, idx initial,
                                               const array<real> &times, idx samples, unsigned seed,
                                               idx capacity, boundary_sampling sampling) {
    laplacian_chain rates{problem.laplacian, problem.h};
    array<curves> per_sample(samples);
#pragma omp parallel for schedule(dynamic)
    for (idx sample = 0; sample < samples; ++sample) {
        auto select_D = [&](const array<std::pair<state<1>, real>> &entrances, const auto *,
                            const auto *) {
            array<state<1>> states;
            idx entrance = static_cast<idx>(entrances.front().first[0]);
            for (idx i : laplacian_neighborhood(problem, entrance, capacity))
                states.push_back(state<1>{static_cast<int>(i)});
            return states;
        };
        auto factorize = [](const subnetwork<state<1>> &D, auto) {
            return num::lu(D.matrix(), num::no_pivot);
        };
        auto score = [](const auto &, const auto &, const auto &, const auto &) {
            return num::vec<real>{};
        };
        auto result = sweep_walkers(rates, state<1>{static_cast<int>(initial)}, 1, times.back(),
                                    select_D, factorize, score, 1000000,
                                    seed + static_cast<unsigned>(sample), false, sampling);
        const auto &trajectory = result.trajectories.front();
        idx state_index = 0;
        for (real time : times) {
            while (state_index + 1 < trajectory.times.size() &&
                   trajectory.times[state_index + 1] <= time)
                ++state_index;
            idx state = static_cast<idx>(trajectory.states[state_index][0]);
            for (idx j = 0; j < committor_count; ++j)
                per_sample[sample][j].push_back(problem.committors[state][j]);
        }
    }
    return reduce(per_sample, times.size());
}

inline num::spmat negative_laplacian(const laplacian_problem &problem) {
    const num::spmat &L = problem.laplacian;
    array<real> values(L.nnz());
    array<idx> columns(L.col_idx(), L.col_idx() + L.nnz());
    array<idx> rows(L.row_ptr(), L.row_ptr() + L.n_rows() + 1);
    for (idx entry = 0; entry < L.nnz(); ++entry)
        values[entry] = -L.values()[entry];
    return num::spmat(L.n_rows(), L.n_cols(), std::move(values), std::move(columns),
                      std::move(rows));
}

inline curves fsp_committor_means(const laplacian_problem &problem, idx initial,
                                  const array<real> &times) {
    num::spmat A = negative_laplacian(problem);
    num::vec<real> weighted_density(A.n_rows(), 0.0);
    weighted_density[initial] = 1.0 / problem.h[initial];
    curves result;
    real previous_time = 0.0;
    for (real time : times) {
        weighted_density = num::restarted_expv(
            time - previous_time, A, weighted_density,
            {.krylov_dimension = 50, .tolerance = 1e-6, .maximum_steps = 10000});
        previous_time = time;
        for (idx j = 0; j < committor_count; ++j) {
            real mean = 0.0;
            for (idx i = 0; i < A.n_rows(); ++i)
                mean += problem.h[i] * weighted_density[i] * problem.committors[i][j];
            result[j].push_back(mean);
        }
    }
    return result;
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
        auto density = reconstruct_density(sequence, num::real_talbot_contour(time, 14));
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
