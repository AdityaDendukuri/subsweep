// A rate oracle written by hand: a walker drifting in a double well, checked against SSA.
#include "stochastic/categorical.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <subsweep.hpp>

using namespace subsweep;

// moves to each neighboring cell y of x at rate exp(-(U(y) - U(x)) / 2) in an
// n-by-n box, with wells at i = n/4 and i = 3n/4
class grid_drift {
  public:
    grid_drift(int n, real barrier) : n_(n), barrier_(barrier) {}

    [[nodiscard]] auto add_to_subnetwork(const state<2> &x, const subnetwork<state<2>> &D) const {
        real total = 0.0;
        array<std::pair<idx, real>> outgoing, incoming;
        for (auto y : neighbors(x)) {
            auto x_to_y = rate(x, y);
            total += x_to_y;
            if (auto j = D.find(y)) {
                outgoing.push_back({*j, x_to_y});
                incoming.push_back({*j, rate(y, x)});
            }
        }
        return std::tuple{total, std::move(outgoing), std::move(incoming)};
    }

    // a cell exterior to D that x moves to
    [[nodiscard]] state<2> sample_exterior(const state<2> &x, idx, const subnetwork<state<2>> &D,
                                           num::rng &random) const {
        array<state<2>> outside;
        array<real> weight;
        for (auto y : neighbors(x)) {
            if (!D.find(y)) {
                outside.push_back(y);
                weight.push_back(rate(x, y));
            }
        }
        return outside[num::sample_categorical(view<const real>(weight), random)];
    }

    // optional: every move changes i + j by one
    [[nodiscard]] idx level(const state<2> &x) const { return static_cast<idx>(x[0] + x[1]); }

    // optional: every move out of x
    [[nodiscard]] array<std::pair<state<2>, real>> transitions(const state<2> &x) const {
        array<std::pair<state<2>, real>> result;
        for (auto y : neighbors(x)) {
            result.push_back({y, rate(x, y)});
        }
        return result;
    }

  private:
    [[nodiscard]] real potential(const state<2> &x) const {
        real u = (x[0] - 0.5 * n_) / (0.25 * n_);
        real v = (x[1] - 0.5 * n_) / (0.25 * n_);
        return barrier_ * (u * u - 1.0) * (u * u - 1.0) + v * v;
    }

    [[nodiscard]] real rate(const state<2> &from, const state<2> &to) const {
        return std::exp(-(potential(to) - potential(from)) / 2.0);
    }

    // the four neighbors of x that lie in the box
    [[nodiscard]] array<state<2>> neighbors(const state<2> &x) const {
        array<state<2>> result;
        for (auto [di, dj] :
             {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
            state<2> y{x[0] + di, x[1] + dj};
            if (y[0] >= 0 && y[0] < n_ && y[1] >= 0 && y[1] < n_) {
                result.push_back(y);
            }
        }
        return result;
    }

    int n_;
    real barrier_;
};

static_assert(leveled_oracle<grid_drift, state<2>> && listed_oracle<grid_drift, state<2>>);

// the fraction of trajectories in the right well, i >= n/2
real right_well(const array<state<2>> &states, int n) {
    auto count = std::count_if(states.begin(), states.end(), [n](auto x) { return x[0] >= n / 2; });
    return static_cast<real>(count) / states.size();
}

int main() {
    constexpr idx walkers = 1000;
    constexpr real final_time = 200.0;
    constexpr int n = 40;
    grid_drift rates(n, 4.0);
    state<2> initial{n / 4, n / 2};

    // at most 400 cells, grown by four moves
    sweep_settings settings{.capacity = 400, .depth = 4};
    auto trajectories =
        subsweep_walkers(rates, initial, walkers, final_time, settings).trajectories;
    array<state<2>> subsweep_final;
    idx exits = 0;
    for (auto &trajectory : trajectories) {
        subsweep_final.push_back(trajectory.states.back());
        exits += trajectory.sweeps();
    }

    // SSA from the same transition list
    array<state<2>> ssa_final;
    idx jumps = 0;
    for (idx walker = 0; walker < walkers; ++walker) {
        num::rng random(1000 + static_cast<unsigned>(walker));
        state<2> x = initial;
        real time = 0.0;
        while (true) {
            auto moves = rates.transitions(x);
            array<real> weights;
            real total_rate = 0.0;
            for (auto [y, rate] : moves) {
                weights.push_back(rate);
                total_rate += rate;
            }
            time += std::exponential_distribution<real>(total_rate)(random);
            if (time >= final_time) {
                break;
            }
            x = moves[num::sample_categorical(view<const real>(weights), random)].first;
            ++jumps;
        }
        ssa_final.push_back(x);
    }

    std::cout << "right well at t = " << final_time << ": subsweep "
              << right_well(subsweep_final, n) << " in " << exits << " exits, SSA "
              << right_well(ssa_final, n) << " in " << jumps << " jumps\n";
}
