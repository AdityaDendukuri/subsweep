// A simulation loop of one's own on the lattice system: the mean absorption
// time from the origin, checked against q = Z 1 on the whole interior.
#include "common/lattice.hpp"
#include <iostream>
#include <limits>

using namespace subsweep;
using namespace subsweep::examples;

// One walker from the origin to absorption. The subnetwork is the states the
// walker has visited, so it grows by one state per sweep and one state leaves
// when it is over capacity. There is no expansion step.
real absorption_time(lattice_system &sys, const sweep_options &options) {
    subnetwork sn(options);
    idx at = admit(sn, sys.place({0, 0}));
    sweep_solution solution;
    real time = 0.0;
    while (sn.total_rate(at) > 0.0) {
        sn.solve(array<idx>{at}, array<idx>{1}, solution);
        const auto [pre_exit, mean_duration] = solution.sample_pre_exit_from(at, sys.random);
        time += mean_duration;
        at = admit(sn, sys.enter(0, pre_exit, solution.subnetwork_size()));

        // The expected-visits rule: a walker distributed as rho jumps into
        // slot j about R_jj u_j - rho_j times before it leaves, for
        // u = Z^T rho. Drop the slot that is visited least, never the
        // walker's own and never one added after the solve.
        if (sn.size() > options.capacity) {
            const num::vec u = solution.mean_occupation();
            idx lowest = solution.subnetwork_size();
            real least_visits = std::numeric_limits<real>::infinity();
            for (idx j = 0; j < solution.subnetwork_size(); ++j) {
                const real visits = sn.total_rate(j) * u[j] - solution.rho[j];
                if (j != at && visits < least_visits) {
                    least_visits = visits;
                    lowest = j;
                }
            }
            sys.discard(lowest);
            sn.discard(lowest);
            if (at == sn.size()) // the last slot moved into the hole
                at = lowest;
        }
    }
    return time;
}
int main() {
    constexpr int radius = 10, walkers = 1000;
    const sweep_options options{.capacity = 40, .regime = solve_regime::block};
    real mean = 0.0, square = 0.0;
    for (int w = 0; w < walkers; ++w) {
        lattice_system sys{radius, 0.4, num::rng(7 + w)};
        const real time = absorption_time(sys, options);
        mean += time / walkers, square += time * time / walkers;
    }
    // Exact mean: the whole interior as one subnetwork, q = Z 1 at the origin.
    lattice_system all{radius, 0.4};
    subnetwork interior(options);
    for (int x = -radius; x < radius; ++x)
        for (int y = -radius; y < radius; ++y)
            if (norm({x, y}) < radius)
                admit(interior, all.place({x, y}));
    const num::vec q = interior.factor().solve(num::vec(interior.size(), 1.0));
    std::cout << "mean absorption time: " << mean << " +- " << std::sqrt((square - mean * mean) / walkers)
              << " (subsweep), " << q[all.slot_of.at({0, 0})] << " (exact)\n";
}
