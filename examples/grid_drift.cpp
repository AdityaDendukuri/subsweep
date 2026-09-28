// a chain written directly as a rate oracle: a particle drifting on a grid in
// a double-well potential, run by ordered subsweep and checked against SSA
#include "stochastic/categorical.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <subsweep.hpp>

using namespace subsweep;

using state = counts; // the cell (i, j)

// The particle moves to each neighboring cell y of x at rate
// exp(-(U(y) - U(x)) / 2), inside an n-by-n box. U has two wells, at i = n/4
// and i = 3n/4, separated by a barrier of height `barrier`.
//
// The public members are the rate oracle, which is all a chain implements
class grid_drift {
  public:
    grid_drift(int n, real barrier) : n_(n), barrier_(barrier) {}

    // the moves into x from cells of D, as (slot of the cell in D, rate)
    [[nodiscard]] array<std::pair<idx, real>> incoming(const state &x,
                                                       const subnetwork<state> &D) const {
        array<std::pair<idx, real>> result;
        for (const state &w : neighbors(x)) {
            if (const auto j = D.find(w)) {
                result.push_back({*j, rate(w, x)});
            }
        }
        return result;
    }

    // the moves from x into cells of D, as (slot of the cell in D, rate)
    [[nodiscard]] array<std::pair<idx, real>> outgoing(const state &x,
                                                       const subnetwork<state> &D) const {
        array<std::pair<idx, real>> result;
        for (const state &y : neighbors(x)) {
            if (const auto j = D.find(y)) {
                result.push_back({*j, rate(x, y)});
            }
        }
        return result;
    }

    // the rate of leaving x, to any cell
    [[nodiscard]] real total_rate(const state &x) const {
        real total = 0.0;
        for (const state &y : neighbors(x)) {
            total += rate(x, y);
        }
        return total;
    }

    // a cell outside D that x moves to, drawn in proportion to its rate
    [[nodiscard]] state sample_exit(const state &x, const subnetwork<state> &D,
                                    num::rng &random) const {
        array<state> outside;
        array<real> weight;
        for (const state &y : neighbors(x)) {
            if (!D.find(y)) {
                outside.push_back(y);
                weight.push_back(rate(x, y));
            }
        }
        return outside[num::sample_categorical(view<const real>(weight), random)];
    }

    // optional: every move changes i + j by one, so R is block tridiagonal in i + j
    [[nodiscard]] idx level(const state &x) const { return static_cast<idx>(x[0] + x[1]); }

    // optional: every move out of x, which lets the sweeps grow D around the walkers
    [[nodiscard]] array<std::pair<state, real>> transitions(const state &x) const {
        array<std::pair<state, real>> result;
        for (const state &y : neighbors(x)) {
            result.push_back({y, rate(x, y)});
        }
        return result;
    }

  private:
    [[nodiscard]] real potential(const state &x) const {
        real u = (x[0] - 0.5 * n_) / (0.25 * n_);
        real v = (x[1] - 0.5 * n_) / (0.25 * n_);
        return barrier_ * (u * u - 1.0) * (u * u - 1.0) + v * v;
    }

    [[nodiscard]] real rate(const state &from, const state &to) const {
        return std::exp(-(potential(to) - potential(from)) / 2.0);
    }

    // the four neighbors of x that lie in the box
    [[nodiscard]] array<state> neighbors(const state &x) const {
        array<state> result;
        for (auto [di, dj] :
             {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
            state y{x[0] + di, x[1] + dj};
            if (y[0] >= 0 && y[0] < n_ && y[1] >= 0 && y[1] < n_) {
                result.push_back(y);
            }
        }
        return result;
    }

    int n_;
    real barrier_;
};

static_assert(leveled_oracle<grid_drift, state> && listed_oracle<grid_drift, state>);

// the fraction of trajectories in the right well, i >= n/2
real right_well(const array<state> &states, int n) {
    real count = 0.0;
    for (const state &x : states) {
        count += x[0] >= n / 2 ? 1.0 : 0.0;
    }
    return count / static_cast<real>(states.size());
}

int main() {
    constexpr idx walkers = 1000;
    constexpr real final_time = 200.0;
    constexpr int n = 40;
    const grid_drift rates(n, 4.0);
    const state initial{n / 4, n / 2};

    // D holds at most 400 cells and grows by four moves around the walkers. The
    // chain has levels, so the block regime factors R
    sweep_settings settings{.capacity = 400, .depth = 4};
    array<trajectory<state>> trajectories =
        ordered_subsweep(rates, initial, walkers, final_time, settings);
    array<state> subsweep_final;
    idx exits = 0;
    for (const auto &trajectory : trajectories) {
        subsweep_final.push_back(trajectory.states.back());
        exits += trajectory.sweeps();
    }

    // direct simulation with the same oracle: every move leaves an empty D
    const subnetwork<state> empty;
    array<state> ssa_final;
    idx jumps = 0;
    for (idx walker = 0; walker < walkers; ++walker) {
        num::rng random(1000 + static_cast<unsigned>(walker));
        state x = initial;
        real time = 0.0;
        while (true) {
            time += std::exponential_distribution<real>(rates.total_rate(x))(random);
            if (time >= final_time) {
                break;
            }
            x = rates.sample_exit(x, empty, random);
            ++jumps;
        }
        ssa_final.push_back(x);
    }

    std::cout << "right well at t = " << final_time << ": subsweep "
              << right_well(subsweep_final, n) << " in " << exits << " exits, SSA "
              << right_well(ssa_final, n) << " in " << jumps << " jumps\n";
}
