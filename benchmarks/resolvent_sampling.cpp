#include "benchmark_linear.hpp"
#include "benchmark_metadata.hpp"
#include "models/oregonator.hpp"
#include "io/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr real laplace_parameter = 10000.0;

idx path_count = 50000;
idx error_repeats = 20;
idx timing_repeats = 7;

template <class Function>
real median_seconds(Function &&function) {
    array<real> times;
    for (idx repeat = 0; repeat < timing_repeats; ++repeat) {
        auto start = std::chrono::steady_clock::now();
        function(repeat);
        times.push_back(
            std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count());
    }
    std::ranges::sort(times);
    return times[times.size() / 2];
}

template <class Rates>
state<3> sample_entrance(const Rates &rates, unsigned seed) {
    num::rng random(seed);
    state<3> x = oregonator_initial_state();
    for (idx step = 0; step < 20; ++step) {
        auto transitions = rates.transitions(x);
        array<real> weights;
        for (const auto &[next, rate] : transitions)
            weights.push_back(rate);
        x = transitions[num::sample_categorical(weights, random)].first;
    }
    return x;
}

struct entrance_data {
    array<idx> state;
    array<idx> column_of_state;
    num::mat<real> right_hand_sides;
};

entrance_data prepare_entrances(const subnetwork<state<3>> &D, view<const state<3>> trajectories) {
    entrance_data data;
    for (const auto &x : trajectories)
        data.state.push_back(*D.find(x));
    std::ranges::sort(data.state);
    data.state.erase(std::unique(data.state.begin(), data.state.end()), data.state.end());

    data.column_of_state = array<idx>(D.size(), std::numeric_limits<idx>::max());
    data.right_hand_sides = num::mat<real>(D.size(), data.state.size(), 0.0);
    for (idx column = 0; column < data.state.size(); ++column) {
        idx i = data.state[column];
        data.column_of_state[i] = column;
        data.right_hand_sides(i, column) = 1.0;
    }
    return data;
}

num::vec<real> column(const num::mat<real> &A, idx k) {
    num::vec<real> x(A.rows(), 0.0);
    for (idx i = 0; i < A.rows(); ++i)
        x[i] = A(i, k);
    return x;
}

// Probability of one sampled LU path at Laplace parameter s.
class path_probability {
  public:
    path_probability(const num::lu_result<real> &LU, view<const real> w)
        : F_(LU.LU), w_(w), z_(LU.size(), 0.0) {
        if (LU.singular || !LU.swaps.empty() || w.size() != LU.size())
            throw std::invalid_argument("path probabilities require an unpivoted LU factor");
        for (idx i = 0; i < LU.size(); ++i)
            for (idx j = i; j < LU.size(); ++j)
                z_[i] += F_(i, j);
    }

    real operator()(const lu_chain_path &path) const {
        real probability = 1.0;
        for (idx k = 0; k + 1 < path.increasing.size(); ++k) {
            idx i = path.increasing[k], j = path.increasing[k + 1];
            probability *= -F_(i, j) / F_(i, i);
        }
        probability *= z_[path.highest_index()] / F_(path.highest_index(), path.highest_index());
        for (idx k = 0; k + 1 < path.decreasing.size(); ++k) {
            idx i = path.decreasing[k], j = path.decreasing[k + 1];
            probability *= -F_(i, j) * z_[j] / z_[i];
        }
        return probability * w_[path.last_interior()] / z_[path.last_interior()];
    }

  private:
    const num::mat<real> &F_;
    view<const real> w_;
    num::vec<real> z_;
};

} // namespace

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    path_count = config.value("resolvent_paths", 50000);
    error_repeats = std::max<idx>(2, config.value("resolvent_error_repeats", 20));
    timing_repeats = config.value("resolvent_repeats", 7);
    auto rates = oregonator_inline_level();
    array<state<3>> seed_ensemble;
    idx seed_trajectories = config.value("resolvent_trajectories", 512);
    for (idx walker = 0; walker < seed_trajectories; ++walker) {
        seed_ensemble.push_back(sample_entrance(rates, 1000 + static_cast<unsigned>(walker)));
    }

    array<state<3>> distinct = seed_ensemble;
    std::ranges::sort(distinct);
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());

    auto D = make_subnetwork(rates, enumerate_states(rates, distinct, 1));
    array<state<3>> ensemble(D.states().begin(), D.states().end());
    num::vec<real> w = D.exit_rates();
    num::mat<real> R = D.dense_matrix(), R_s = R;
    for (idx i = 0; i < R_s.rows(); ++i)
        R_s(i, i) += laplace_parameter;

    auto LU = num::lu(R, num::no_pivot);
    auto LU_s = num::lu(R_s, num::no_pivot);
    factor_sampler path_sampler(LU, w);
    path_probability p0(LU, w);

    array<real> entrance_values;
    array<real> sampling_time;
    array<real> direct_time;
    array<real> direct_blas_time;
    array<real> mean_relative_error;
    array<real> relative_error_ci;
    real checksum = 0.0;

    array<idx> ensemble_sizes;
    for (idx count = 32; count < ensemble.size(); count += 32)
        ensemble_sizes.push_back(count);
    if (ensemble.size() - ensemble_sizes.back() >= 16)
        ensemble_sizes.push_back(ensemble.size());

    for (idx trajectory_count : ensemble_sizes) {
        view<const state<3>> trajectories(ensemble.data(), trajectory_count);
        entrance_data entrances = prepare_entrances(D, trajectories);

        array<idx> trajectory_entrance(path_count);
        for (idx sample = 0; sample < path_count; ++sample) {
            trajectory_entrance[sample] = *D.find(trajectories[sample % trajectory_count]);
        }

        real factor_complete = median_seconds([&](idx repeat) {
            auto fresh_LU = num::lu(R, num::no_pivot);
            auto fresh_LU_s = num::lu(R_s, num::no_pivot);
            factor_sampler sampler(fresh_LU, w);
            path_probability fresh_p0(fresh_LU, w), ps(fresh_LU_s, w);
            num::rng random(100 + static_cast<unsigned>(repeat));
            real total = 0.0;
            for (idx i : trajectory_entrance) {
                auto path = sampler.sample_path(i, random);
                total += ps(path) / fresh_p0(path);
            }
            checksum += total;
        });

        real resolvent_complete = median_seconds([&](idx repeat) {
            auto fresh_LU = num::lu(R, num::no_pivot);
            auto fresh_LU_s = num::lu(R_s, num::no_pivot);
            num::mat<real> fresh_base_rows =
                num::solve(num::transpose(fresh_LU), entrances.right_hand_sides);
            num::mat<real> resolvent_rows =
                num::solve(num::transpose(fresh_LU_s), entrances.right_hand_sides);

            array<num::categorical_sampler> exit_distrs;
            for (idx k = 0; k < entrances.state.size(); ++k) {
                exit_distrs.emplace_back(last_interior_distr(column(fresh_base_rows, k), w));
            }

            num::rng random(100 + static_cast<unsigned>(repeat));
            real total = 0.0;
            for (idx i : trajectory_entrance) {
                idx k = entrances.column_of_state[i];
                idx j = exit_distrs[k](random);
                total += resolvent_rows(j, k) / fresh_base_rows(j, k);
            }
            checksum += total;
        });

        real blas_complete = 0.0;
        if constexpr (num::has_blas) {
            blas_complete = median_seconds([&](idx repeat) {
                auto fresh_LU = num::lu(R, num::no_pivot);
                auto fresh_LU_s = num::lu(R_s, num::no_pivot);
                num::mat<real> fresh_base_rows =
                    benchmarks::external_blas_transpose_solve(fresh_LU, entrances.right_hand_sides);
                num::mat<real> resolvent_rows = benchmarks::external_blas_transpose_solve(
                    fresh_LU_s, entrances.right_hand_sides);

                array<num::categorical_sampler> exit_distrs;
                for (idx k = 0; k < entrances.state.size(); ++k)
                    exit_distrs.emplace_back(last_interior_distr(column(fresh_base_rows, k), w));

                num::rng random(100 + static_cast<unsigned>(repeat));
                real total = 0.0;
                for (idx i : trajectory_entrance) {
                    idx k = entrances.column_of_state[i];
                    idx j = exit_distrs[k](random);
                    total += resolvent_rows(j, k) / fresh_base_rows(j, k);
                }
                checksum += total;
            });
        }

        num::mat<real> resolvent_rows =
            num::solve(num::transpose(LU_s), entrances.right_hand_sides);
        array<idx> entrance_count(entrances.state.size(), 0);
        for (idx i : trajectory_entrance)
            ++entrance_count[entrances.column_of_state[i]];
        real exact = 0.0;
        for (idx k = 0; k < entrances.state.size(); ++k) {
            real transform = 0.0;
            for (idx j = 0; j < D.size(); ++j)
                transform += resolvent_rows(j, k) * w[j];
            exact += entrance_count[k] * transform;
        }
        exact /= static_cast<real>(path_count);

        path_probability ps(LU_s, w);
        array<real> errors;
        for (idx repeat = 0; repeat < error_repeats; ++repeat) {
            num::rng random(1000 + static_cast<unsigned>(repeat));
            real estimate = 0.0;
            for (idx i : trajectory_entrance) {
                auto path = path_sampler.sample_path(i, random);
                estimate += ps(path) / p0(path);
            }
            estimate /= static_cast<real>(path_count);
            errors.push_back(std::abs(estimate - exact) / std::abs(exact));
        }
        real mean_error = 0.0;
        for (real error : errors)
            mean_error += error;
        mean_error /= static_cast<real>(errors.size());
        real variance = 0.0;
        for (real error : errors)
            variance += (error - mean_error) * (error - mean_error);
        variance /= static_cast<real>(errors.size() - 1);

        entrance_values.push_back(static_cast<real>(entrances.state.size()));
        sampling_time.push_back(1e3 * factor_complete);
        direct_time.push_back(1e3 * resolvent_complete);
        if constexpr (num::has_blas)
            direct_blas_time.push_back(1e3 * blas_complete);
        mean_relative_error.push_back(mean_error);
        relative_error_ci.push_back(1.96 * std::sqrt(variance / errors.size()));
    }

    auto run_metadata = benchmarks::metadata();
    run_metadata["subnetwork_states"] = D.size();
    run_metadata["sampled_paths"] = path_count;
    run_metadata["seed_trajectories"] = seed_trajectories;
    run_metadata["timing_repeats"] = timing_repeats;
    run_metadata["laplace_parameter"] = laplace_parameter;
    run_metadata["direct_internal_kernel"] = "parallel no-pivot multi-RHS triangular solve";
    run_metadata["direct_external_alternative"] = "CBLAS triangular solve";

    num::io::write_json({{"metadata", run_metadata},
                         {"entrance_states", entrance_values},
                         {"sampling_milliseconds", sampling_time},
                         {"direct_milliseconds", direct_time},
                         {"direct_blas_milliseconds", direct_blas_time},
                         {"mean_relative_error", mean_relative_error},
                         {"relative_error_ci", relative_error_ci}},
                        "resolvent_sampling.json");

    return checksum == -1.0;
}
