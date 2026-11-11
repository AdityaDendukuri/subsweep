#include "plot/plot.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <subsweep.hpp>

using namespace subsweep;

namespace {

// Benchmark settings.
const array<idx> sizes{512, 729,  1000, 1331, 1728, 2197, 2744, 3375,
                       4096, 4913, 5832, 6859, 8000, 10000, 12000, 14000};
constexpr idx probes = 80;
constexpr idx accuracy_size = 4096;
const array<idx> probe_counts{10, 12, 16, 20, 25, 32, 40, 50,
                              64, 80, 100, 128, 160, 200, 256, 320};
constexpr idx lanczos_steps = 32;
constexpr real lanczos_tolerance = 1e-2;
constexpr idx random_seed = 7;
constexpr real exit_rate = 0.05;
constexpr idx average_degree = 8;

class random_laplacian_oracle {
  public:
    random_laplacian_oracle(idx n, unsigned seed) : n_(n), edges_(random_edges(n, seed)) {}

    [[nodiscard]] auto add_to_subnetwork(idx i, const subnetwork<idx> &D) const {
        real total = exit_rate;
        array<std::pair<idx, real>> outgoing, incoming;
        for (auto [j, rate] : edges_[i]) {
            total += rate;
            if (auto row = D.find(j)) {
                outgoing.push_back({*row, rate});
                incoming.push_back({*row, rate});
            }
        }
        return std::tuple{total, std::move(outgoing), std::move(incoming)};
    }

    [[nodiscard]] idx sample_exterior(idx, idx, const subnetwork<idx> &, num::rng &) const {
        return n_;
    }

  private:
    [[nodiscard]] static array<array<std::pair<idx, real>>> random_edges(idx n, unsigned seed) {
        array<array<std::pair<idx, real>>> edges(n);
        auto add_edge = [&](idx i, idx j, real rate) {
            if (std::any_of(edges[i].begin(), edges[i].end(),
                            [j](auto edge) { return edge.first == j; })) {
                return false;
            }
            edges[i].push_back({j, rate});
            edges[j].push_back({i, rate});
            return true;
        };

        for (idx i = 0; i < n; ++i) {
            add_edge(i, (i + 1) % n, 1.0);
        }
        std::mt19937 random(seed);
        std::uniform_int_distribution<idx> vertex(0, n - 1);
        std::uniform_real_distribution<real> weight(0.5, 1.5);
        for (idx edge_count = n; edge_count < average_degree * n / 2;) {
            idx i = vertex(random), j = vertex(random);
            edge_count += i != j && add_edge(i, j, weight(random));
        }
        return edges;
    }

    idx n_;
    array<array<std::pair<idx, real>>> edges_;
};

static_assert(rate_oracle<random_laplacian_oracle, idx>);

template <class Function>
real median_seconds(Function &&function) {
    array<real> times;
    for (idx repeat = 0; repeat < 3; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        function();
        const auto stop = std::chrono::steady_clock::now();
        const real elapsed_seconds = std::chrono::duration<real>(stop - start).count();
        times.push_back(elapsed_seconds);
    }
    std::sort(times.begin(), times.end());
    return times[1];
}

real compute_slope(const array<real> &n, const array<real> &seconds) {
    real mean_log_n = 0.0;
    real mean_log_seconds = 0.0;
    for (idx i = 0; i < n.size(); ++i) {
        mean_log_n += std::log(n[i]);
        mean_log_seconds += std::log(seconds[i]);
    }
    mean_log_n /= static_cast<real>(n.size());
    mean_log_seconds /= static_cast<real>(n.size());
    real covariance = 0.0;
    real variance = 0.0;
    for (idx i = 0; i < n.size(); ++i) {
        const real centered_n = std::log(n[i]) - mean_log_n;
        covariance += centered_n * (std::log(seconds[i]) - mean_log_seconds);
        variance += centered_n * centered_n;
    }
    return covariance / variance;
}

std::string label(const std::string &method, real exponent) {
    std::ostringstream text;
    text << method << ", n^{" << std::fixed << std::setprecision(2) << exponent << '}';
    return text.str();
}

std::string probe_fit_label(real exponent) {
    std::ostringstream text;
    text << "Power-law fit, p^{" << std::fixed << std::setprecision(2) << exponent << '}';
    return text.str();
}

real maximum_score_error(view<const real> estimate, view<const real> exact) {
    real exact_max = *std::max_element(exact.begin(), exact.end());
    real estimate_max = *std::max_element(estimate.begin(), estimate.end());
    return std::abs(estimate_max - exact_max) / exact_max;
}

} // namespace

int main() {
    array<real> n_values;
    array<real> dense_update_times;
    array<real> sparse_approximation_times;
    array<real> probe_values, median_errors;
    num::series error_band;
    for (idx n : sizes) {
        // D initially contains every graph vertex except exterior_vertex.
        idx exterior_vertex = n;
        unsigned seed = random_seed + static_cast<unsigned>(n);
        array<idx> initial_states(n);
        std::iota(initial_states.begin(), initial_states.end(), 0);
        random_laplacian_oracle rate_oracle(exterior_vertex + 1, seed);
        auto D = make_subnetwork(rate_oracle, initial_states);

        // Retain the exact dense factor and inverse diagonal before updating D.
        auto previous_D = D;
        auto dense_factor = num::cholesky(num::assume_spd(num::dense(D.matrix())));
        auto dense_diagonal = num::inverse_diagonal(dense_factor, D.size());

        // Replace one state through the public update path.
        auto next_states = initial_states;
        // Replace the middle state with the graph vertex that was initially outside D.
        next_states[n / 2] = exterior_vertex;
        update_subnetwork(D, std::move(next_states), rate_oracle);

        // All entrance mass starts at state 0.
        num::vec<real> rho(n, 0.0);
        rho[0] = 1.0;

        // Rebuild one shared AC2 factor for the solves and randomized inverse diagonal.
        num::vec<real> estimated_scores;
        real sparse_approximation_seconds = median_seconds([&] {
            estimated_scores = approximate_cut_time_scores(D, rho,
                                                           {.preconditioner = num::ac2,
                                                            .probes = probes,
                                                            .lanczos_steps = lanczos_steps,
                                                            .tolerance = lanczos_tolerance,
                                                            .seed = random_seed});
        });

        // Update the retained dense calculation with Woodbury.
        num::vec<real> exact_scores;
        real dense_update_seconds = median_seconds([&] {
            num::woodbury_solver Z(dense_factor, num::low_rank_difference(previous_D.matrix(),
                                                                          D.matrix(), D.changed()));
            exact_scores = exact_cut_time_scores(D, rho, Z, Z.inverse_diagonal(dense_diagonal));
        });

        // Record the two timed score calculations for the scaling plot.
        n_values.push_back(static_cast<real>(n));
        dense_update_times.push_back(dense_update_seconds);
        sparse_approximation_times.push_back(sparse_approximation_seconds);
        if (n == accuracy_size) {
            array<real> lower_errors, upper_errors;
            for (idx probe_count : probe_counts) {
                array<real> errors;
                for (idx repeat = 0; repeat < 9; ++repeat) {
                    auto estimate = approximate_cut_time_scores(
                        D, rho,
                        {.preconditioner = num::ac2,
                         .probes = probe_count,
                         .lanczos_steps = lanczos_steps,
                         .tolerance = lanczos_tolerance,
                         .seed = static_cast<unsigned>(random_seed + repeat)});
                    errors.push_back(maximum_score_error(estimate, exact_scores));
                }
                std::sort(errors.begin(), errors.end());
                probe_values.push_back(static_cast<real>(probe_count));
                lower_errors.push_back(errors[2]);
                median_errors.push_back(errors[4]);
                upper_errors.push_back(errors[6]);
            }
            for (idx i = 0; i < probe_values.size(); ++i) {
                error_band.emplace_back(probe_values[i], upper_errors[i]);
            }
            for (idx i = probe_values.size(); i-- > 0;) {
                error_band.emplace_back(probe_values[i], lower_errors[i]);
            }
        }
    }
    if (n_values.size() > 1) {
        const real dense_update_exponent = compute_slope(n_values, dense_update_times);
        const real sparse_approximation_exponent =
            compute_slope(n_values, sparse_approximation_times);
        const real probe_exponent = compute_slope(probe_values, median_errors);
        real log_scale = 0.0;
        for (idx i = 0; i < probe_values.size(); ++i) {
            log_scale += std::log(median_errors[i]) - probe_exponent * std::log(probe_values[i]);
        }
        log_scale /= static_cast<real>(probe_values.size());
        array<real> fitted_errors;
        for (real probe_count : probe_values) {
            fitted_errors.push_back(std::exp(log_scale) * std::pow(probe_count, probe_exponent));
        }
        num::plt::subplot(1, 2);
        num::plt::subplot_spacing(0.16);
        num::plt::figure(1300, 480, 18);
        num::plt::plot(n_values, dense_update_times,
                       label("Retained dense Cholesky + Woodbury", dense_update_exponent),
                       "linespoints lw 3 pt 7 ps 1.2 lc rgb '#355f8a'");
        num::plt::plot(
            n_values, sparse_approximation_times,
            label("Shared AC2: PCG + 80 probes + Lanczos", sparse_approximation_exponent),
            "linespoints lw 3 pt 5 ps 1.3 lc rgb '#d45d3f'");
        num::plt::xlabel("Subnetwork states");
        num::plt::ylabel("Time for all cut-time scores (s)");
        num::plt::loglog();
        num::plt::legend("top left", 13);
        num::plt::panel_label("(a)");
        num::plt::next();
        num::plt::plot(error_band, std::string{},
                       "filledcurves closed fs transparent solid 0.16 noborder lc rgb '#2a9d8f'");
        num::plt::plot(probe_values, fitted_errors, probe_fit_label(probe_exponent),
                       "lines dt 2 lw 2.5 lc rgb '#355f8a'");
        num::plt::plot(probe_values, median_errors, "Median of nine",
                       "points pt 5 ps 1.2 lc rgb '#2a9d8f'");
        num::plt::xlabel("Gaussian probes");
        num::plt::ylabel("Relative error in maximum score");
        num::plt::loglog();
        num::plt::legend("top right", 13);
        num::plt::panel_label("(b)");
        num::plt::savefig("cut_time_scaling.png");
    }
}
