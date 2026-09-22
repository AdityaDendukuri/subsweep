// The genetic toggle switch with a hand-written ensemble loop: m walkers
// share one subnetwork per sweep, which is Algorithm 1 of the paper. The
// system below implements the concept of system.hpp over a reaction model.
// The same number of independent SSA paths is drawn alongside, unfiltered,
// with the escape counts and the event counts of both printed: at this
// barrier both methods leave the U basin at the same rate, and the sweep
// does it with orders of magnitude fewer events.
#include "common/models.hpp"
#include "common/summary.hpp"
#include "ssa/ssa.hpp"
#include "subsweep/subsweep.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

struct reaction_walkers {
    const markovkit::reaction_system &model;
    const array<real> &rates;
    array<num::rng> random; // one stream per walker
    array<state> states;    // slot -> state
    table<state, idx> slot_of;

    reaction_walkers(const reaction_model &m, idx walkers, unsigned seed)
        : model(m.system), rates(m.rates) {
        for (idx w = 0; w < walkers; ++w)
            random.emplace_back(seed + static_cast<unsigned>(w));
    }

    [[nodiscard]] real propensity(const state &x, idx r) const {
        for (idx i = 0; i < model.changes[r].size(); ++i)
            if (x[i] + model.changes[r][i] < 0)
                return 0.0;
        return static_cast<real>(model.propensities[r](x, rates, real(0)));
    }

    [[nodiscard]] state product(const state &x, idx r) const {
        state y = x;
        for (idx i = 0; i < model.changes[r].size(); ++i)
            y[i] += model.changes[r][i];
        return y;
    }

    // A state as the next slot: its total rate, its rates to the slots
    // present, and their rates to it. A state already present is not fresh.
    grown_state place(const state &x) {
        grown_state g;
        if (const auto found = slot_of.find(x); found != slot_of.end()) {
            g.slot = found->second;
            return g;
        }
        g.slot = states.size();
        g.fresh = true;
        g.level = static_cast<idx>(x[0]); // block regime: the U count
        for (idx r = 0; r < model.changes.size(); ++r) {
            const real rate = propensity(x, r);
            g.total_rate += rate;
            if (const auto found = slot_of.find(product(x, r));
                rate > 0.0 && found != slot_of.end())
                num::append(g.row, found->second, rate);
        }
        // The rates into x come from the slots that react into it.
        for (idx slot = 0; slot < states.size(); ++slot)
            for (idx r = 0; r < model.changes.size(); ++r)
                if (propensity(states[slot], r) > 0.0 && product(states[slot], r) == x)
                    num::append(g.column, slot, propensity(states[slot], r));
        slot_of.emplace(x, g.slot);
        num::append(states, x);
        return g;
    }

    // Walker `walker` leaves through slot `from`: sample one reaction whose
    // product lies outside the slots [0, n) and place that product.
    grown_state enter(idx walker, idx from, idx n) {
        array<idx> reactions;
        array<real> weights;
        for (idx r = 0; r < model.changes.size(); ++r) {
            const real rate = propensity(states[from], r);
            const auto found = slot_of.find(product(states[from], r));
            if (rate > 0.0 && (found == slot_of.end() || found->second >= n)) {
                num::append(reactions, r);
                num::append(weights, rate);
            }
        }
        const idx r = reactions[num::sample_categorical(view<const real>(weights), random[walker])];
        return place(product(states[from], r));
    }

    template <typename Visit> void expand(idx from, Visit &&visit) {
        array<state> products;
        for (idx r = 0; r < model.changes.size(); ++r)
            if (propensity(states[from], r) > 0.0)
                num::append(products, product(states[from], r));
        for (const state &y : products)
            if (!slot_of.contains(y))
                visit(place(y));
    }

    void discard(idx j) { // the last slot moves into j
        slot_of.erase(states[j]);
        if (j + 1 != states.size()) {
            states[j] = states.back();
            slot_of[states[j]] = j;
        }
        states.pop_back();
    }
};
static_assert(expandable_system<reaction_walkers>);

// Algorithm 1: each sweep solves one subnetwork for all the distinct slots
// the walkers occupy, and every walker samples its own exit from the row it
// shares. Returns the paths and the mean number of distinct slots per sweep.
std::pair<array<trajectory<state>>, real> run_ensemble(const reaction_model &m, idx walkers,
                                                       const sweep_options &options,
                                                       real final_time, unsigned seed) {
    reaction_walkers sys(m, walkers, seed);
    subnetwork sn(options);
    const idx start = admit(sn, sys.place(m.initial));

    array<idx> at(walkers, start);
    array<real> time(walkers, 0.0);
    array<trajectory<state>> paths(walkers);
    for (trajectory<state> &path : paths) {
        num::append(path.times, 0.0);
        num::append(path.states, m.initial);
    }

    sweep_solution solution;
    real distinct = 0.0;
    idx sweeps = 0;
    while (sweeps < options.maximum_sweeps) {
        // The distinct slots the unfinished walkers occupy, with how many
        // walkers sit at each: the current states of this sweep.
        array<idx> current, counts;
        table<idx, idx> row_of;
        for (idx w = 0; w < walkers; ++w) {
            if (time[w] >= final_time || sn.total_rate(at[w]) <= 0.0)
                continue;
            const auto [entry, added] = row_of.emplace(at[w], current.size());
            if (added) {
                num::append(current, at[w]);
                num::append(counts, idx(0));
            }
            ++counts[entry->second];
        }
        if (current.empty())
            break;
        distinct += static_cast<real>(current.size());
        ++sweeps;

        // Grow one layer around the current states.
        for (idx slot : current)
            sys.expand(slot, [&](const grown_state &g) { admit(sn, g); });

        // One solve for the whole ensemble: the rows U = EZ and V = EZ^2 of
        // the distinct current slots, weighted by the walker counts.
        sn.solve(current, counts, solution);

        // Each walker draws its own pre-exit slot and mean duration from the
        // row it shares, then enters a state outside this subnetwork.
        for (idx w = 0; w < walkers; ++w) {
            if (!row_of.contains(at[w]) || time[w] >= final_time)
                continue;
            const auto [pre_exit, mean_duration] =
                solution.sample_pre_exit_from(at[w], sys.random[w]);
            if (!(mean_duration > 0.0) || time[w] + mean_duration >= final_time) {
                time[w] = final_time;
                continue;
            }
            time[w] += mean_duration;
            at[w] = admit(sn, sys.enter(w, pre_exit, solution.subnetwork_size()));
            num::append(paths[w].times, time[w]);
            num::append(paths[w].states, sys.states[at[w]]);
        }

        // Shed back to capacity with the scores of the sweep just solved.
        // The expected-visits rule scores slot j by the number of jumps into
        // it before the ensemble leaves, R_jj u_j - rho_j for u = Z^T rho;
        // many slots go at once here, so lowest_scores picks them, keeping
        // every slot a walker occupies and breaking ties toward the highest
        // level so that the block prefix survives. The last slot moves into
        // each hole, so the walkers' slot numbers follow.
        if (sn.size() > options.capacity) {
            const num::vec u = solution.mean_occupation();
            num::vec visits(solution.subnetwork_size(), 0.0);
            for (idx j = 0; j < visits.size(); ++j)
                visits[j] = sn.total_rate(j) * u[j] - solution.rho[j];
            array<idx> occupied;
            for (idx w = 0; w < walkers; ++w)
                num::append(occupied, at[w]);
            array<idx> shed = lowest_scores(visits.span(), occupied,
                                            sn.size() - options.capacity, sn.levels());
            std::sort(shed.rbegin(), shed.rend());
            for (idx j : shed) {
                const idx last = sn.size() - 1;
                sys.discard(j);
                sn.discard(j);
                for (idx &slot : at)
                    if (slot == last)
                        slot = j;
            }
        }
    }
    // A walker that reached the horizon is drawn to it; one stopped by the
    // sweep cap ends where it stands.
    for (idx w = 0; w < walkers; ++w)
        if (time[w] >= final_time) {
            num::append(paths[w].times, final_time);
            num::append(paths[w].states, paths[w].states.back());
        }
    return {paths, distinct / static_cast<real>(std::max<idx>(sweeps, 1))};
}

namespace {

constexpr real final_time = 500.0;
constexpr int basin = 30; // V count that counts as having left the U basin

array<markovkit::trajectory> ssa_paths(const reaction_model &m, idx paths, unsigned first_seed,
                                       idx events = 10000000) {
    array<markovkit::trajectory> result;
    for (idx p = 0; p < paths; ++p)
        num::append(result, ssa::gillespie(m.system, m.rates, m.initial, 0.0, final_time,
                                           static_cast<int>(first_seed + p), events));
    return result;
}

// The physical time the paths of an ensemble have reached, on average.
template <typename Paths> real mean_time_reached(const Paths &paths) {
    real total = 0.0;
    for (const auto &path : paths)
        total += path.times.back() / static_cast<real>(paths.size());
    return total;
}

// How many paths left the U basin, and what they cost.
template <typename Paths> idx escaped(const Paths &paths) {
    idx count = 0;
    for (const auto &path : paths) {
        int highest = 0;
        for (const state &x : path.states)
            highest = std::max(highest, x[1]);
        count += highest >= basin ? 1 : 0;
    }
    return count;
}

template <typename Paths> idx transitions(const Paths &paths) {
    idx total = 0;
    for (const auto &path : paths)
        total += path.states.size() - 1;
    return total;
}

} // namespace

int main() {
    const reaction_model high = toggle_switch(0.20, {17, 1}), low = toggle_switch(0.08, {7, 1});
    const sweep_options coarse{.capacity = 600,
                               .tolerance = 1e-12,
                               .maximum_sweeps = 100000,
                               .regime = solve_regime::block};
    const sweep_options fine{.capacity = 250,
                             .tolerance = 1e-12,
                             .maximum_sweeps = 100000,
                             .regime = solve_regime::block};

    // Every path is drawn, so the panels of a row are the same ensemble size
    // sampled two ways.
    constexpr idx walkers = 50;
    const auto high_ssa = ssa_paths(high, walkers, 1);
    const auto high_sweep = run_ensemble(high, walkers, coarse, final_time, 8).first;
    const auto low_ssa = ssa_paths(low, walkers, 10);
    const auto low_sweep = run_ensemble(low, walkers, fine, final_time, 42).first;

    num::plt::subplot(2, 2);
    phase_panel(high_ssa, walkers, "SSA trajectories", "#e67e22", high.initial, 76.0, 83.0, 105.0,
                "High barrier (s=0.20): SSA");
    num::plt::next();
    phase_panel(high_sweep, walkers, "Ordered subsweep trajectories", "#2980b9", high.initial,
                76.0, 83.0, 105.0, "High barrier (s=0.20): ordered subsweep");
    num::plt::next();
    phase_panel(low_ssa, walkers, "SSA trajectories", "#e67e22", low.initial, 30.5, 33.5, 45.0,
                "Low barrier (s=0.08): SSA");
    num::plt::next();
    phase_panel(low_sweep, walkers, "Ordered subsweep trajectories", "#2980b9", low.initial, 30.5,
                33.5, 45.0, "Low barrier (s=0.08): ordered subsweep");
    num::plt::savefig("toggle_trajectories.png");

    for (const auto &[label, ssa_paths_of, sweep_paths_of] :
         {std::tuple{"high barrier", &high_ssa, &high_sweep},
          std::tuple{"low barrier", &low_ssa, &low_sweep}})
        std::cout << label << ": left the U basin, SSA " << escaped(*ssa_paths_of) << "/" << walkers
                  << " in " << transitions(*ssa_paths_of) << " reaction events, subsweep "
                  << escaped(*sweep_paths_of) << "/" << walkers << " in "
                  << transitions(*sweep_paths_of) << " exits\n";

    // What a sweep costs as the ensemble grows: the distinct current slots,
    // which is the number of rows one solve produces for all m walkers.
    array<real> counts, fractions;
    for (idx m : {10, 20, 50, 100, 250, 500, 1000}) {
        sweep_options options = fine;
        options.capacity = std::max<idx>(300, m + 100);
        options.maximum_sweeps = 15;
        const real distinct = run_ensemble(low, m, options, 15.0, 42).second;
        num::append(counts, static_cast<real>(m));
        num::append(fractions, distinct / static_cast<real>(m));
        std::cout << "walkers " << m << ": distinct current slots per sweep / walkers = "
                  << fractions.back() << '\n';
    }
    num::plt::subplot(1, 1);
    num::plt::plot(counts, fractions, "Distinct current slots / walkers",
                   "linespoints pt 7 lw 2 lc rgb '#2980b9'");
    num::plt::xlabel("walkers (m)");
    num::plt::ylabel("distinct current slots / walkers");
    num::plt::semilogx();
    num::plt::ylim(0.0, 1.05);
    num::plt::savefig("toggle_sharing.png");

    // The same ensembles at a fixed budget of events per path. Over the whole
    // horizon the two methods agree on the dynamics, so what separates them is
    // how much physical time an event buys: at 300 events per path the SSA
    // ensemble is still in the initial transient and the swept ensemble has
    // covered the horizon.
    constexpr idx budget = 300;
    sweep_options capped = coarse;
    capped.maximum_sweeps = budget;
    const auto ssa_capped = ssa_paths(high, walkers, 1, budget);
    const auto sweep_capped = run_ensemble(high, walkers, capped, final_time, 8).first;
    num::plt::subplot(1, 3);
    phase_panel(ssa_capped, walkers, "SSA trajectories", "#e67e22", high.initial, 76.0, 83.0,
                105.0, "SSA after 300 reaction events");
    num::plt::next();
    phase_panel(sweep_capped, walkers, "Ordered subsweep trajectories", "#2980b9", high.initial,
                76.0, 83.0, 105.0, "Ordered subsweep after 300 exits");
    num::plt::next();
    array<real> budgets, ssa_reached, sweep_reached;
    for (const idx events : {idx(100), idx(300), idx(1000), idx(3000), idx(10000), idx(30000)}) {
        sweep_options at_budget = coarse;
        at_budget.maximum_sweeps = events;
        num::append(budgets, static_cast<real>(events));
        num::append(ssa_reached, mean_time_reached(ssa_paths(high, walkers, 1, events)));
        num::append(sweep_reached,
                    mean_time_reached(run_ensemble(high, walkers, at_budget, final_time, 8).first));
    }
    num::plt::plot(budgets, ssa_reached, "SSA", "linespoints pt 5 lw 2 lc rgb '#e67e22'");
    num::plt::plot(budgets, sweep_reached, "Ordered subsweep",
                   "linespoints pt 7 lw 2 lc rgb '#2980b9'");
    num::plt::title("Physical time reached per path");
    num::plt::xlabel("events per path (reactions, or exits)");
    num::plt::ylabel("time reached");
    num::plt::loglog();
    num::plt::legend("bottom right");
    num::plt::savefig("toggle_budget.png");
    for (idx k = 0; k < budgets.size(); ++k)
        std::cout << "budget " << budgets[k] << ": SSA reached t = " << ssa_reached[k]
                  << ", subsweep reached t = " << sweep_reached[k] << '\n';
}
