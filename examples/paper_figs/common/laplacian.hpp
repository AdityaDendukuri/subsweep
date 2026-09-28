// the reversible chain of a graph Laplacian, R = H^-1 L H with H = diag(sqrt pi),
// observed through its committors: SSA, ordered, and unordered subsweep
// estimates of E[C(X_t)] from each basin, and the panels that show them
#pragma once

#include "container/util/math.hpp"
#include "io/json.hpp"
#include "io/sparse_json.hpp"
#include "linear/eigen/jacobi_eig.hpp"
#include "paper_figs/common/laplacian_chain.hpp"
#include "paper_figs/common/unordered_sweeps.hpp"
#include "plot/plot.hpp"
#include "stats/selection.hpp"
#include "structures/containers/indexed_priority_queue.hpp"
#include <cmath>
#include <random>
#include <string>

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

// the `capacity` states nearest `origin` by stationary weight, grown from
// the origin one neighbor at a time
[[nodiscard]] inline array<idx>
laplacian_neighborhood(const num::spmat &laplacian, view<const real> h, idx origin, idx capacity) {
    idx n = laplacian.n_rows();
    array<bool> selected(n, false);
    num::indexed_priority_queue<real, idx, std::greater<real>> frontier(n);
    array<idx> states;
    auto expose = [&](idx state) {
        for (auto k = laplacian.row_ptr()[state]; k < laplacian.row_ptr()[state + 1]; ++k) {
            idx neighbor = static_cast<idx>(laplacian.col_idx()[k]);
            if (neighbor != state && !selected[neighbor] && !frontier.contains(neighbor)) {
                frontier.push(neighbor, h[neighbor]);
            }
        }
    };
    selected[origin] = true;
    num::append(states, origin);
    expose(origin);
    while (states.size() < capacity && !frontier.empty()) {
        idx state = frontier.top_index();
        frontier.pop();
        selected[state] = true;
        num::append(states, state);
        expose(state);
    }
    return states;
}

namespace detail {

// row `row` of exp(-t L) from the eigendecomposition of L
inline num::vec semigroup_row(const num::eigen_result &eigen, real time, idx row) {
    idx n = eigen.values.size();
    num::vec result(n, 0.0);
    for (idx mode = 0; mode < n; ++mode) {
        real coefficient = eigen.vectors(row, mode) * std::exp(-time * eigen.values[mode]);
        for (idx column = 0; column < n; ++column) {
            result[column] += coefficient * eigen.vectors(column, mode);
        }
    }
    return result;
}

// P(tau > t | X_0 = origin, X_tau- = exit) from the modes of L
inline real conditional_survival(const num::eigen_result &eigen, idx origin, idx exit, real time) {
    real numerator = 0.0, denominator = 0.0;
    for (idx mode = 0; mode < eigen.values.size(); ++mode) {
        real c = eigen.vectors(origin, mode) * eigen.vectors(exit, mode) / eigen.values[mode];
        denominator += c;
        numerator += c * std::exp(-time * eigen.values[mode]);
    }
    return std::clamp(numerator / denominator, 0.0, 1.0);
}

inline real sample_exit_time(const num::eigen_result &eigen, idx origin, idx exit,
                             num::rng &random) {
    real target = 1.0 - std::uniform_real_distribution<real>(0.0, 1.0)(random);
    real lower = 0.0, upper = 1e-16;
    while (conditional_survival(eigen, origin, exit, upper) > target) {
        upper *= 2.0;
    }
    for (int iteration = 0; iteration < 56; ++iteration) {
        real midpoint = 0.5 * (lower + upper);
        (conditional_survival(eigen, origin, exit, midpoint) > target ? lower : upper) = midpoint;
    }
    return 0.5 * (lower + upper);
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

} // namespace detail

// one direct SSA trajectory per sample, observed at `times`
inline curves ssa_committor_means(const laplacian_problem &problem, idx initial,
                                         const array<real> &times, idx samples, unsigned seed) {
    laplacian_chain rates{problem.laplacian, problem.h};
    array<curves> per_sample(samples);
#pragma omp parallel for schedule(static)
    for (idx sample = 0; sample < samples; ++sample) {
        num::rng random(seed + static_cast<unsigned>(sample));
        num::multi_index state{static_cast<int>(initial)};
        real time = 0.0;
        for (idx k = 0; k < times.size();) {
            array<num::multi_index> destinations;
            array<real> jump_rates;
            real total = 0.0;
            for (const auto &[destination, rate] : rates.transitions(state)) {
                num::append(destinations, destination);
                num::append(jump_rates, rate);
                total += rate;
            }
            real next = time + std::exponential_distribution<real>(total)(random);
            for (; k < times.size() && times[k] < next; ++k) {
                for (idx j = 0; j < committor_count; ++j) {
                    num::append(per_sample[sample][j], problem.committors[state[0]][j]);
                }
            }
            state = destinations[num::sample_categorical(view<const real>(jump_rates), random)];
            time = next;
        }
    }
    return detail::reduce(per_sample, times.size());
}

// one ordered walker per sample on windows of `capacity` states around its
// current state; within a sweep the state at an observation time is drawn
// from the bridge between entry and sampled exit
inline curves ordered_committor_means(const laplacian_problem &problem, idx initial,
                                             const array<real> &times, idx samples, unsigned seed,
                                             idx capacity) {
    laplacian_chain rates{problem.laplacian, problem.h};
    array<curves> per_sample(samples);
#pragma omp parallel for schedule(dynamic)
    for (idx sample = 0; sample < samples; ++sample) {
        num::rng random(seed + static_cast<unsigned>(sample));
        idx current = initial;
        real time = 0.0;
        for (idx k = 0; k < times.size();) {
            array<idx> window =
                laplacian_neighborhood(problem.laplacian, problem.h, current, capacity);
            array<num::multi_index> states;
            for (idx state : window) {
                num::append(states, num::multi_index{static_cast<int>(state)});
            }
            num::vec h(window.size());
            for (idx i = 0; i < window.size(); ++i) {
                h[i] = problem.h[window[i]];
            }
            subnetwork D = make_subnetwork(rates, std::move(states));
            idx initial_row = *D.find(num::multi_index{static_cast<int>(current)});
            auto Z = num::cholesky(D.matrix(), h);
            num::vec e_i(D.size(), 0.0);
            e_i[initial_row] = 1.0;
            num::vec Z_i = num::solve(num::transpose(Z), e_i);
            num::vec w = exit_rates(D.matrix());
            num::vec p_pre_exit = pre_exit_law(Z_i, w);
            idx pre_exit = num::sample_categorical(p_pre_exit, random);
            num::mat symmetric = num::dense(D.matrix());
            for (idx i = 0; i < D.size(); ++i) {
                for (idx j = 0; j < D.size(); ++j) {
                    symmetric(i, j) *= problem.h[window[i]] / problem.h[window[j]];
                }
            }
            num::eigen_result eigen = num::eig_sym(num::assume_symmetric(symmetric));
            real waiting = detail::sample_exit_time(eigen, initial_row, pre_exit, random);
            for (; k < times.size() && times[k] < time + waiting; ++k) {
                num::vec left = detail::semigroup_row(eigen, times[k] - time, initial_row);
                num::vec right = detail::semigroup_row(eigen, time + waiting - times[k], pre_exit);
                num::vec bridge(D.size(), 0.0);
                for (idx s = 0; s < D.size(); ++s) {
                    bridge[s] = std::max(0.0, left[s] * right[s]);
                }
                idx at = window[num::sample_categorical(view<const real>(bridge), random)];
                for (idx j = 0; j < committor_count; ++j) {
                    num::append(per_sample[sample][j], problem.committors[at][j]);
                }
            }
            current = static_cast<idx>(rates.sample_exit(D.state(pre_exit), D, random)[0]);
            time += waiting;
        }
    }
    return detail::reduce(per_sample, times.size());
}

// the unordered chain from `initial` on a first window of `capacity` states
// nearest by stationary weight, with multinomial particle resampling, and
// its reconstructed committor means at `times`
inline curves unordered_committor_means(const laplacian_problem &problem, idx initial,
                                        const array<real> &times, int count, idx capacity,
                                        unsigned seed) {
    sweep_settings settings{
        .capacity = capacity,
        .samples = capacity,
    };
    laplacian_chain rates{problem.laplacian, problem.h};
    bool first_subnetwork = true;
    auto choose_states = [&](const array<std::pair<num::multi_index, real>> &rho) {
        array<num::multi_index> states;
        if (first_subnetwork) {
            first_subnetwork = false;
            for (idx state :
                 laplacian_neighborhood(problem.laplacian, problem.h, initial, capacity)) {
                states.push_back(num::multi_index{static_cast<int>(state)});
            }
            return states;
        }
        for (const auto &[x, weight] : rho) {
            states.push_back(x);
        }
        return states;
    };
    auto compute_Z = [](const auto &D, auto) { return num::lu(D.matrix(), num::sparse); };
    auto chain = run_unordered_sweeps(rates, num::multi_index{static_cast<int>(initial)}, count,
                                      choose_states, compute_Z, settings, seed);
    curves result;
    for (real time : times) {
        auto density = reconstruct_density(chain, num::talbot_contour(time, 14));
        for (idx j = 0; j < committor_count; ++j) {
            real mean = 0.0;
            for (idx k = 0; k < density.states.size(); ++k) {
                mean += density.probability[k] * problem.committors[density.states[k][0]][j];
            }
            num::append(result[j], mean);
        }
    }
    return result;
}

inline void plot_curves(const array<real> &times, const curves &c, const std::string &style,
                        bool ordered) {
    for (idx j = 0; j < committor_count; ++j) {
        num::plt::plot(times, c[j], ordered ? "C" + std::to_string(j + 1) : std::string{},
                       style + " lc " + std::to_string(j + 1));
    }
}

inline void finish_panel(idx basin) {
    num::plt::title("start in basin " + std::to_string(basin + 1));
    num::plt::xlabel("time");
    num::plt::ylabel("committor expectation");
    num::plt::semilogx();
    num::plt::ylim(-0.02, 1.02);
    if (basin == 0) {
        num::plt::legend("bottom left");
    }
    if (basin + 1 < committor_count) {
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
