/// @file tests/test_unordered.cpp
/// @brief Unordered subsweeping: Algorithm 2 and the reconstruction.
///
/// The reconstruction is checked against a direct matrix exponential of the
/// forward equation on a region wide enough that no probability reaches its
/// edge by the reconstruction time. Over one subnetwork the two are the same
/// calculation reached by different routes, so they must agree closely; over
/// several, the sequence has discarded mass at each boundary and the claim is
/// weaker.

#include "check.hpp"
#include "models.hpp"
#include <linear/expv/expv.hpp>

using namespace subsweep;
using namespace fixtures;

namespace {

/// @brief p(t) by a direct matrix exponential on a wide truncation.
///
/// The forward generator is -R^T, so p(t) = exp(-R^T t) p(0). Taking `width`
/// well beyond the support at time t makes the truncation error negligible, and
/// the result is normalized to match what the reconstruction reports.
table<int, real> exact_distribution(real up, real down, int from, real time, int width) {
    const auto rates = birth_death(up, down);
    array<counts> states;
    states.reserve(static_cast<idx>(width + 1));
    for (int x = 0; x <= width; ++x) {
        states.push_back(counts{x});
    }
    const auto network = restrict_to(rates, std::move(states));
    num::vec p0(network.size(), 0.0);
    p0[*network.find(counts{from})] = 1.0;

    const num::vec p = num::expv(time, num::scaled(num::transpose(network.matrix()), -1.0), p0);
    table<int, real> density;
    real total = 0.0;
    for (idx i = 0; i < p.size(); ++i) {
        const real mass = std::max(0.0, p[i]);
        density[network.state(i)[0]] = mass;
        total += mass;
    }
    for (auto &[state, mass] : density) {
        mass /= total;
    }
    return density;
}

/// The largest disagreement between two densities, over the states either names.
real worst_gap(const table<int, real> &a, const table<int, real> &b) {
    real worst = 0.0;
    for (const auto &[state, mass] : a) {
        worst = std::max(worst, std::abs(mass - (b.count(state) != 0 ? b.at(state) : 0.0)));
    }
    for (const auto &[state, mass] : b) {
        worst = std::max(worst, std::abs(mass - (a.count(state) != 0 ? a.at(state) : 0.0)));
    }
    return worst;
}

table<int, real> as_density(const distribution<counts> &d) {
    table<int, real> density;
    for (idx k = 0; k < d.states.size(); ++k) {
        if (d.probability[k] > 0.0) {
            density[d.states[k][0]] = d.probability[k];
        }
    }
    return density;
}

} // namespace

void test_direct_matrix_input_accepts_a_boundary_transfer() {
    const array<idx> rows{0, 0, 1};
    const array<idx> columns{0, 1, 1};
    const array<real> values{3.0, -3.0, 3.0};
    restriction<counts> subnetwork(array<counts>{{0}, {1}},
                                   num::spmat::from_triplets(2, 2, rows, columns, values));
    num::vec rho{1.0, 0.0};
    dense_solver solver;
    const first_exit_law law = solve_first_exit(subnetwork, std::move(rho), solver);

    const auto exterior_rates = [](const counts &from, auto add_transition) {
        if (from == counts{1}) {
            add_transition(counts{2}, 3.0);
        }
    };
    const table<counts, real> boundary = sweep_distribution(subnetwork, law, exterior_rates);
    check::close(boundary.at(counts{2}), 1.0,
                 "direct boundary: transfer produces the first-exit distribution", 1e-12);
    check::done("direct matrix input accepts a boundary transfer");
}

/// The sequence records one subnetwork per sweep, each within capacity, and
/// labels every state it ever held.
void test_the_sequence_is_well_formed() {
    const options settings{.capacity = 20};
    const auto sequence = unordered_subsweep(birth_death(1.5, 0.5), counts{4}, 6, settings);

    check::that(sequence.sweeps() > 1, "shape: more than one subnetwork");
    check::that(sequence.sweeps() <= 6, "shape: no more subnetworks than sweeps asked for");
    check::that(!sequence.states.empty(), "shape: states were labelled");
    for (idx k = 0; k < sequence.sweeps(); ++k) {
        const swept_subnetwork &subnetwork = sequence.subnetworks[k];
        const std::string which = " of subnetwork " + std::to_string(k);
        check::that(subnetwork.matrix.n_rows() <= settings.capacity,
                    "shape: within capacity" + which);
        check::that(subnetwork.global_state_index.size() == subnetwork.matrix.n_rows(),
                    "shape: one global index per state" + which);
        for (idx global_index : subnetwork.global_state_index) {
            check::that(global_index < sequence.states.size(),
                        "shape: global state index is in range" + which);
        }
        // Every crossing must land inside the next subnetwork.
        if (k + 1 < sequence.sweeps()) {
            for (const transition_to_next_subnetwork &transition : subnetwork.transitions_to_next) {
                check::that(transition.source_row < subnetwork.matrix.n_rows(),
                            "shape: transition starts at a valid row" + which);
                check::that(transition.destination_row <
                                sequence.subnetworks[k + 1].matrix.n_rows(),
                            "shape: transition reaches a valid row in the next subnetwork" + which);
                check::that(transition.rate > 0.0, "shape: transition has a positive rate" + which);
            }
        }
    }
    check::done("the sequence is well formed");
}

/// Over a single subnetwork the reconstruction is the same resolvent the direct
/// exponential integrates, so the two must agree closely.
void test_one_subnetwork_reconstructs_the_exponential() {
    // Expansion, not capacity, is what makes a subnetwork wide: capacity only
    // caps it. Twenty layers around the initial state cover the support at this
    // horizon, and the capacity is set high enough that nothing is shed.
    const real up = 2.0, down = 1.0, time = 0.3;
    const options settings{.capacity = 60, .enumeration_depth = 20};
    const auto sequence = unordered_subsweep(birth_death(up, down), counts{6}, 1, settings);
    check::that(sequence.sweeps() == 1, "single: one subnetwork");

    const table<int, real> reconstructed = as_density(sequence.at(time, 24));
    const table<int, real> exact = exact_distribution(up, down, 6, time, 80);
    const real gap = worst_gap(reconstructed, exact);
    check::that(gap < 5e-3,
                "single: reconstruction within " + std::to_string(gap) + " of the exponential");
    check::done("one subnetwork reconstructs the exponential");
}

/// Across several subnetworks the recursion passes the exact outgoing transform
/// on, so the reconstruction still tracks the exponential, with the mass that
/// left the sequence accounting for the difference.
void test_several_subnetworks_track_the_exponential() {
    const real up = 2.0, down = 1.0, time = 0.6;
    const options settings{.capacity = 18};
    const auto sequence = unordered_subsweep(birth_death(up, down), counts{6}, 8, settings, {}, 4);
    check::that(sequence.sweeps() > 1, "several: more than one subnetwork");

    const table<int, real> reconstructed = as_density(sequence.at(time, 24));
    const table<int, real> exact = exact_distribution(up, down, 6, time, 80);

    // Compare where the mass sits rather than entry by entry: the sequence has
    // dropped probability at every boundary it crossed.
    real reconstructed_mean = 0.0, exact_mean = 0.0;
    for (const auto &[state, mass] : reconstructed) {
        reconstructed_mean += static_cast<real>(state) * mass;
    }
    for (const auto &[state, mass] : exact) {
        exact_mean += static_cast<real>(state) * mass;
    }
    const real error = std::abs(reconstructed_mean - exact_mean) / exact_mean;
    check::that(error < 0.05, "several: mean count " + std::to_string(reconstructed_mean) +
                                  " against " + std::to_string(exact_mean));
    check::done("several subnetworks track the exponential");
}

/// The reconstruction reports a probability distribution.
void test_the_reconstruction_is_a_distribution() {
    const options settings{.capacity = 24};
    const auto sequence = unordered_subsweep(birth_death(1.4, 0.7), counts{5}, 5, settings);
    const distribution<counts> density = sequence.at(0.4);

    real total = 0.0;
    for (idx k = 0; k < density.probability.size(); ++k) {
        check::that(density.probability[k] >= 0.0, "distribution: no negative mass");
        total += density.probability[k];
    }
    check::close(total, 1.0, "distribution: sums to one", 1e-12);
    check::that(density.states.size() == density.probability.size(),
                "distribution: one probability per state");
    check::done("the reconstruction is a distribution");
}

/// The marginal of a multi-species network sums to one and covers its counts.
void test_marginals_of_a_reaction_network() {
    const options settings{.capacity = 40};
    const auto sequence =
        unordered_subsweep(michaelis_menten(0.01, 0.1, 0.1), counts{20, 8, 0, 0}, 6, settings);
    const distribution<counts> density = sequence.at(2.0);

    for (const idx species : {idx{0}, idx{1}, idx{2}, idx{3}}) {
        const table<int, real> marginal = density.marginal(species);
        real total = 0.0;
        for (const auto &[count, mass] : marginal) {
            check::that(count >= 0, "marginal: counts stay non-negative");
            total += mass;
        }
        check::close(total, 1.0, "marginal: species " + std::to_string(species) + " sums to one",
                     1e-12);
    }
    check::done("marginals of a reaction network");
}

/// The same seed gives the same sequence of subnetworks.
void test_the_sequence_is_reproducible() {
    const options settings{.capacity = 14};
    const auto first = unordered_subsweep(birth_death(1.3, 0.8), counts{4}, 6, settings, {}, 17);
    const auto again = unordered_subsweep(birth_death(1.3, 0.8), counts{4}, 6, settings, {}, 17);

    check::that(first.sweeps() == again.sweeps(), "reproducible: same number of subnetworks");
    for (idx k = 0; k < std::min(first.sweeps(), again.sweeps()); ++k) {
        check::that(first.subnetworks[k].global_state_index ==
                        again.subnetworks[k].global_state_index,
                    "reproducible: same states in subnetwork " + std::to_string(k));
    }
    check::done("the sequence is reproducible");
}

/// Reconstructing at a non-positive time, or from nothing, is a mistake.
void test_impossible_reconstructions_are_rejected() {
    const auto sequence = unordered_subsweep(birth_death(1.0, 1.0), counts{3}, 3);
    idx rejected = 0;
    try {
        (void)sequence.at(0.0);
    } catch (const std::invalid_argument &) {
        ++rejected;
    }
    try {
        (void)sweep_sequence<counts>{}.at(1.0);
    } catch (const std::invalid_argument &) {
        ++rejected;
    }
    check::that(rejected == 2, "rejected: both impossible reconstructions");
    check::done("impossible reconstructions are rejected");
}

int main() {
    std::printf("unordered subsweeping\n");
    test_direct_matrix_input_accepts_a_boundary_transfer();
    test_the_sequence_is_well_formed();
    test_one_subnetwork_reconstructs_the_exponential();
    test_several_subnetworks_track_the_exponential();
    test_the_reconstruction_is_a_distribution();
    test_marginals_of_a_reaction_network();
    test_the_sequence_is_reproducible();
    test_impossible_reconstructions_are_rejected();
    return check::report("unordered subsweeping");
}
