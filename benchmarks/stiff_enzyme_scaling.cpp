#include "paper_figs/common/models.hpp"
#include "plot/plot.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr int substrate_total = 50;
constexpr int enzyme_total = 10;
constexpr idx trajectories = 1000;
constexpr real final_time = 10.0;
constexpr real binding_rate = 0.01;
constexpr real unbinding_rate = 0.1;
constexpr unsigned seed = 83;

using enzyme_state = state<4>;

array<enzyme_state> binding_class(const enzyme_state &x) {
    int product = x[3];
    int available_substrate = substrate_total - product;
    int largest_complex = std::min(enzyme_total, available_substrate);
    array<enzyme_state> states;
    for (int complex = 0; complex <= largest_complex; ++complex) {
        states.push_back({available_substrate - complex, enzyme_total - complex, complex, product});
    }
    return states;
}

real binding_symmetrizer(const enzyme_state &x) {
    int available_substrate = substrate_total - x[3];
    real log_weight = 0.0;
    for (int complex = 0; complex < x[2]; ++complex) {
        real binding = binding_rate * (available_substrate - complex) * (enzyme_total - complex);
        real unbinding = unbinding_rate * (complex + 1);
        log_weight += std::log(binding / unbinding);
    }
    return std::exp(0.5 * log_weight);
}

struct estimate {
    real seconds;
    real mean_product;
    real standard_error;
};

template <typename Sample>
estimate
run_trajectories(Sample sample,
                 std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now()) {
    real sum = 0.0, sum_square = 0.0;
    for (idx trajectory = 0; trajectory < trajectories; ++trajectory) {
        real product = sample(seed + static_cast<unsigned>(trajectory));
        sum += product;
        sum_square += product * product;
    }
    real mean = sum / trajectories;
    real variance = (sum_square - trajectories * mean * mean) / (trajectories - 1);
    real seconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - start).count();
    return {seconds, mean, std::sqrt(std::max(variance, 0.0) / trajectories)};
}

estimate run_ssa(const reaction_network<4> &rates) {
    return run_trajectories([&](unsigned trajectory_seed) {
        num::rng random(trajectory_seed);
        enzyme_state x{substrate_total, enzyme_total, 0, 0};
        real time = 0.0;
        while (time < final_time && x[3] < substrate_total) {
            auto transitions = rates.transitions(x);
            array<real> weights;
            real total = 0.0;
            for (const auto &[destination, rate] : transitions) {
                weights.push_back(rate);
                total += rate;
            }
            real next = time + std::exponential_distribution<real>(total)(random);
            if (next >= final_time) {
                break;
            }
            x = transitions[num::sample_categorical(weights, random)].first;
            time = next;
        }
        return real(x[3]);
    });
}

class binding_sweep {
  public:
    binding_sweep(const reaction_network<4> &rates, int product)
        : rates_(rates),
          D_(make_subnetwork(
              rates, binding_class({substrate_total - product, enzyme_total, 0, product}))) {
        num::vec<real> scale(D_.size());
        for (idx i = 0; i < D_.size(); ++i) {
            scale[i] = binding_symmetrizer(D_.state(i));
        }

        auto Z = num::cholesky(D_.matrix(), scale);
        auto w = D_.exit_rates();
        for (idx i = 0; i < D_.size(); ++i) {
            num::vec<real> e_i(D_.size(), 0.0);
            e_i[i] = 1.0;
            laws_.push_back(last_interior_law(num::solve(num::transpose(Z), e_i), w));
        }

        auto symmetric = D_.dense_matrix();
        for (idx i = 0; i < D_.size(); ++i) {
            for (idx j = 0; j < D_.size(); ++j) {
                symmetric(i, j) *= scale[i] / scale[j];
            }
        }
        eigen_ = num::eig_sym(num::assume_symmetric(symmetric));
    }

    enzyme_state sample(const enzyme_state &entrance, real remaining, real &elapsed,
                        num::rng &random) {
        idx i = *D_.find(entrance);
        idx j = sample_last_interior_state(laws_[i], random);
        real exit_time = detail::sample_conditional_exit_time(eigen_, i, j, random);
        if (exit_time < remaining) {
            elapsed += exit_time;
            return sample_first_exterior_state(rates_, D_, j, random);
        }

        auto left = detail::semigroup_row(eigen_, remaining, i);
        auto right = detail::semigroup_row(eigen_, exit_time - remaining, j);
        num::vec<real> bridge(D_.size(), 0.0);
        for (idx k = 0; k < D_.size(); ++k) {
            bridge[k] = std::max(real{0.0}, left[k] * right[k]);
        }
        elapsed += remaining;
        return D_.state(num::sample_categorical(bridge, random));
    }

  private:
    const reaction_network<4> &rates_;
    subnetwork<enzyme_state> D_;
    array<num::vec<real>> laws_;
    num::eigen_result eigen_;
};

estimate run_subsweep(const reaction_network<4> &rates) {
    auto start = std::chrono::steady_clock::now();
    array<binding_sweep> sweeps;
    for (int product = 0; product < substrate_total; ++product) {
        sweeps.emplace_back(rates, product);
    }

    return run_trajectories(
        [&](unsigned trajectory_seed) {
            num::rng random(trajectory_seed);
            enzyme_state x{substrate_total, enzyme_total, 0, 0};
            real time = 0.0;
            while (time < final_time && x[3] < substrate_total) {
                x = sweeps[x[3]].sample(x, final_time - time, time, random);
            }
            return real(x[3]);
        },
        start);
}

num::series uncertainty_band(const array<real> &x, const array<real> &mean,
                             const array<real> &standard_error) {
    num::series band;
    for (idx i = 0; i < x.size(); ++i) {
        band.emplace_back(x[i], mean[i] + 2.0 * standard_error[i]);
    }
    for (idx i = x.size(); i-- > 0;) {
        band.emplace_back(x[i], mean[i] - 2.0 * standard_error[i]);
    }
    return band;
}

} // namespace

int main() {
    const array<real> scales{0.2, 1.0, 5.0, 25.0, 125.0, 625.0, 2500.0};
    array<real> ssa_seconds, sweep_seconds, ssa_mean, sweep_mean, ssa_error, sweep_error;

    for (real scale : scales) {
        auto rates = michaelis_menten(scale);
        estimate ssa = run_ssa(rates);
        estimate sweep = run_subsweep(rates);
        ssa_seconds.push_back(ssa.seconds);
        sweep_seconds.push_back(sweep.seconds);
        ssa_mean.push_back(ssa.mean_product);
        sweep_mean.push_back(sweep.mean_product);
        ssa_error.push_back(ssa.standard_error);
        sweep_error.push_back(sweep.standard_error);
        std::cout << scale << ": SSA " << ssa.seconds << " s, subsweep " << sweep.seconds
                  << " s, speedup " << ssa.seconds / sweep.seconds << "x\n";
    }

    num::plt::subplot(1, 2);
    num::plt::subplot_spacing(0.14);
    num::plt::figure(1120, 460, 18);
    num::plt::plot(scales, ssa_seconds, "SSA", "linespoints lw 3 pt 7 ps 1.1 lc rgb '#6c757d'");
    num::plt::plot(scales, sweep_seconds, "Subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#355f8a'");
    num::plt::title("(e)");
    num::plt::xlabel("Binding and unbinding rate multiplier");
    num::plt::ylabel("Wall time (s)");
    num::plt::loglog();
    num::plt::legend("top left", 14);
    num::plt::next();

    num::plt::plot(uncertainty_band(scales, ssa_mean, ssa_error), std::string{},
                   "filledcurves closed fs transparent solid 0.14 noborder lc rgb '#6c757d'");
    num::plt::plot(uncertainty_band(scales, sweep_mean, sweep_error), std::string{},
                   "filledcurves closed fs transparent solid 0.14 noborder lc rgb '#355f8a'");
    num::plt::plot(scales, ssa_mean, "SSA", "linespoints lw 2 pt 7 lc rgb '#6c757d'");
    num::plt::plot(scales, sweep_mean, "Subsweep", "linespoints lw 2 pt 5 lc rgb '#355f8a'");
    num::plt::title("(f)");
    num::plt::xlabel("Binding and unbinding rate multiplier");
    num::plt::ylabel("Mean product count at t = 10");
    num::plt::semilogx();
    num::plt::legend("bottom right", 14);
    num::plt::savefig("michaelis_menten_scaling.png");
}
