
#include "plot/plot.hpp"
#include "subsweep/subsweep.hpp"
#include <limits>

using namespace subsweep;
using state = num::multi_index; // (X, Y, Z)

struct oregonator_system {
    // The model: five reactions, destination x + change[r] at rate propensity(x, r).
    real k1, k2, k3, k4, k5;
    static constexpr int change[5][3] = {{1, -1, 0}, {-1, -1, 0}, {1, 0, 1}, {-2, 0, 0}, {0, 1, -1}};

    [[nodiscard]] real propensity(const state &x, int r) const {
        if (x[0] < 0 || x[1] < 0 || x[2] < 0)
            return 0.0;
        const real a[] = {k1 * x[1], k2 * x[0] * x[1], k3 * x[0],
                          x[0] < 2 ? 0.0 : 0.5 * k4 * x[0] * (x[0] - 1), k5 * x[2]};
        return a[r];
    }

    [[nodiscard]] static state successor(const state &x, int r) {
        return {x[0] + change[r][0], x[1] + change[r][1], x[2] + change[r][2]};
    }

    [[nodiscard]] static state predecessor(const state &x, int r) {
        return {x[0] - change[r][0], x[1] - change[r][1], x[2] - change[r][2]};
    }

    // The states behind the slots [0, n) of the subnetwork, both ways.
    array<state> states;
    table<state, idx> slot_of;
    num::rng random{42};

    grown_state place(const state &x) {
        grown_state g;
        if (const auto found = slot_of.find(x); found != slot_of.end()) {
            g.slot = found->second;
            return g;
        }
        g.slot = states.size();
        g.fresh = true;
        g.level = (x[0] + x[1] + x[2]) / 2; // block regime: half the total copy number
        for (int r = 0; r < 5; ++r) {
            const real rate = propensity(x, r);
            g.total_rate += rate;
            if (const auto found = slot_of.find(successor(x, r)); rate > 0.0 && found != slot_of.end())
                num::append(g.outgoing, found->second, rate);
            if (const auto found = slot_of.find(predecessor(x, r)); found != slot_of.end())
                num::append(g.incoming, found->second, propensity(predecessor(x, r), r));
        }
        slot_of.emplace(x, g.slot);
        num::append(states, x);
        return g;
    }


    // enter: the walker leaves through slot `from`. Sample one of its
    // reactions whose product lies outside the slots [0, n), the subnetwork
    // the sweep was solved on, and place that product.
    grown_state enter(idx, idx from, idx n) {
        array<int> reactions;
        array<real> weights;
        for (int r = 0; r < 5; ++r) {
            const auto found = slot_of.find(successor(states[from], r));
            if (propensity(states[from], r) > 0.0 && (found == slot_of.end() || found->second >= n)) {
                num::append(reactions, r);
                num::append(weights, propensity(states[from], r));
            }
        }
        const int r = reactions[num::sample_categorical(view<const real>(weights), random)];
        return place(successor(states[from], r));
    }

    // expand: every product of `from` not yet in the subnetwork, placed.
    template <typename Visit> void expand(idx from, Visit &&visit) {
        const state x = states[from];
        for (int r = 0; r < 5; ++r)
            if (propensity(x, r) > 0.0 && !slot_of.contains(successor(x, r)))
                visit(place(successor(x, r)));
    }

    // discard: forget slot j; the last slot moves into it.
    void discard(idx j) {
        slot_of.erase(states[j]);
        if (j + 1 != states.size()) {
            states[j] = states.back();
            slot_of[states[j]] = j;
        }
        states.pop_back();
    }
};
static_assert(expandable_system<oregonator_system>);

int main() {
    constexpr real final_time = 1.5;
    const sweep_options options{
        .capacity = 120, .rule = shedding_rule::cut_time, .regime = solve_regime::block};
    oregonator_system sys{2.0, 0.1, 104.0, 0.016, 26.0};

    // The subnetwork starts as the initial state alone, in slot 0.
    subnetwork sn(options);
    idx at = admit(sn, sys.place({500, 1000, 2000}));

    sweep_solution solution;
    array<real> times{0.0};
    array<state> path{sys.states[at]};
    while (times.back() < final_time) {
        // Solve for the current slot: the rows U = EZ and V = EZ^2.
        sn.solve(array<idx>{at}, array<idx>{1}, solution);

        // Sample the slot the walker leaves from, with the mean duration of
        // a sweep that leaves from there.
        const auto [pre_exit, mean_duration] = solution.sample_pre_exit_from(at, sys.random);
        num::append(times, times.back() + mean_duration);

        // The system samples the product outside the subnetwork; the
        // subnetwork takes it in, and the walker is there now.
        at = admit(sn, sys.enter(0, pre_exit, solution.subnetwork_size()));
        num::append(path, sys.states[at]);

        // Shed when over capacity. The cut-time rule asked the solve for
        // q = Z 1 and diag Z, so the exact loss of removing slot j on its
        // own is u_j q_j / Z_jj for u = Z^T rho, and the slot to drop is the
        // one whose loss is least. The walker's own slot is never a
        // candidate, nor is a slot added after the solve.
        if (sn.size() > options.capacity) {
            const num::vec u = solution.mean_occupation();
            const num::vec &q = *solution.exit_time, &diagonal = *solution.diagonal;
            idx lowest = solution.subnetwork_size();
            real least_loss = std::numeric_limits<real>::infinity();
            for (idx j = 0; j < solution.subnetwork_size(); ++j) {
                const real loss = u[j] * q[j] / diagonal[j];
                if (j != at && loss < least_loss) {
                    least_loss = loss;
                    lowest = j;
                }
            }
            sys.discard(lowest);
            sn.discard(lowest);
            if (at == sn.size()) // the last slot moved into the hole
                at = lowest;
        }
    }

    num::plt::subplot(3, 1);
    for (const int c : {0, 1, 2}) {
        array<real> counts;
        for (const state &x : path)
            num::append(counts, static_cast<real>(x[c]));
        num::plt::plot(times, counts, "", "steps lw 1.2");
        num::plt::ylabel(c == 0 ? "X" : c == 1 ? "Y" : "Z");
        num::plt::xlim(0.0, final_time);
        if (c < 2)
            num::plt::next();
    }
    num::plt::xlabel("time");
    num::plt::savefig("oregonator_trajectory.png");
}
