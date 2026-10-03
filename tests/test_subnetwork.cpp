// construction and indexing of a finite subnetwork

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

// a chain that answers every question about D without enumerating the exterior
struct direct_matrix_rates {
    mutable idx exterior_enumerations = 0;
    mutable idx diagonal_evaluations = 0;
    mutable idx outgoing_evaluations = 0;
    mutable idx incoming_evaluations = 0;

    array<std::pair<counts, real>> transitions(const counts &x) const {
        ++exterior_enumerations;
        return {{counts{x[0] + 1}, 2.0}, {counts{x[0] + 100}, 1.0}};
    }

    real total_rate(const counts &) const {
        ++diagonal_evaluations;
        return 3.0;
    }

    array<std::pair<idx, real>> outgoing(const counts &x, const subnetwork<counts> &D) const {
        ++outgoing_evaluations;
        if (const auto j = D.find(counts{x[0] + 1})) {
            return {{*j, 2.0}};
        }
        return {};
    }

    array<std::pair<idx, real>> incoming(const counts &x, const subnetwork<counts> &D) const {
        ++incoming_evaluations;
        if (const auto j = D.find(counts{x[0] - 1})) {
            return {{*j, 2.0}};
        }
        return {};
    }

    counts sample_exit(const counts &x, const subnetwork<counts> &, num::rng &) const {
        return counts{x[0] + 100};
    }
};

static_assert(listed_oracle<direct_matrix_rates, counts>);

// births whose level is the count, and a variant whose births jump two levels
struct leveled_walk {
    int step = 1;

    array<std::pair<idx, real>> incoming(const counts &x, const subnetwork<counts> &D) const {
        if (const auto j = D.find(counts{x[0] - step})) {
            return {{*j, 1.0}};
        }
        return {};
    }
    array<std::pair<idx, real>> outgoing(const counts &x, const subnetwork<counts> &D) const {
        if (const auto j = D.find(counts{x[0] + step})) {
            return {{*j, 1.0}};
        }
        return {};
    }
    real total_rate(const counts &) const { return 1.0; }
    counts sample_exit(const counts &x, const subnetwork<counts> &, num::rng &) const {
        return counts{x[0] + step};
    }
    idx level(const counts &x) const { return static_cast<idx>(x[0]); }
};

static_assert(leveled_oracle<leveled_walk, counts>);

// a chain whose incoming transitions name a slot that D does not have
struct bad_slot_walk {
    array<std::pair<idx, real>> incoming(const counts &, const subnetwork<counts> &) const {
        return {{99, 1.0}};
    }
    array<std::pair<idx, real>> outgoing(const counts &, const subnetwork<counts> &) const {
        return {};
    }
    real total_rate(const counts &) const { return 1.0; }
    counts sample_exit(const counts &x, const subnetwork<counts> &, num::rng &) const {
        return counts{x[0] + 1};
    }
};

// whether building D for `states` throws std::invalid_argument
template <typename Rates>
bool rejects(const Rates &rates, array<counts> states) {
    try {
        (void)make_subnetwork(rates, std::move(states));
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// R assembled from the full transition list, the reference for incoming and outgoing
template <typename Rates>
num::mat<real> reference_matrix(const Rates &rates, const subnetwork<counts> &D) {
    num::mat<real> R(D.size(), D.size(), 0.0);
    for (idx i = 0; i < D.size(); ++i) {
        for (const auto &[y, rate] : rates.transitions(D.state(i))) {
            R(i, i) += rate;
            if (const auto j = D.find(y)) {
                R(i, *j) -= rate;
            }
        }
    }
    return R;
}

real largest_difference(const num::mat<real> &a, const num::mat<real> &b) {
    real worst = 0.0;
    for (idx i = 0; i < a.rows(); ++i) {
        for (idx j = 0; j < a.cols(); ++j) {
            worst = std::max(worst, std::abs(a(i, j) - b(i, j)));
        }
    }
    return worst;
}

int main() {
    auto D = make_subnetwork(pure_birth(2.0), array<counts>{{0}, {1}, {2}, {2}});

    check::that(D.size() == 3, "subnetwork: duplicate states are removed");
    check::that(D.find(counts{0}) == 0, "subnetwork: first state is indexed");
    check::that(D.find(counts{2}) == 2, "subnetwork: last state is indexed");
    check::that(!D.find(counts{3}), "subnetwork: boundary state is absent");

    num::vec<real> diagonal = total_rates(D.matrix());
    num::vec<real> w = exit_rates(D.matrix());
    for (real value : diagonal) {
        check::close(value, 2.0, "subnetwork: diagonal stores the total rate");
    }
    check::close(w[0], 0.0, "subnetwork: first row has no boundary rate");
    check::close(w[1], 0.0, "subnetwork: middle row has no boundary rate");
    check::close(w[2], 2.0, "subnetwork: final row has the boundary rate");

    check::that(D.changed().size() == 3, "subnetwork: without a predecessor every slot changes");

    auto next = D;
    update_subnetwork(next, array<counts>{{3}, {2}, {1}}, pure_birth(2.0));
    check::that(next.find(counts{1}) == 1 && next.find(counts{2}) == 2,
                "update: retained states keep their slots");
    check::that(next.find(counts{3}) == 0, "update: a new state fills the freed slot");
    check::that(next.changed().size() == 1 && next.changed()[0] == 0,
                "update: only the replaced slot changes");

    auto grown = next;
    update_subnetwork(grown, array<counts>{{4}, {1}, {2}, {3}}, pure_birth(2.0));
    check::that(grown.find(counts{3}) == 0 && grown.find(counts{4}) == 3,
                "update: extra states are appended");
    check::that(grown.changed().size() == 1 && grown.changed()[0] == 3,
                "update: growth changes only the appended slot");

    auto shrunk = grown;
    update_subnetwork(shrunk, array<counts>{{4}, {1}}, pure_birth(2.0));
    check::that(shrunk.find(counts{1}) == 1 && shrunk.find(counts{4}) == 0,
                "update: the last state moves into a freed slot");
    check::that(shrunk.changed().size() == 1 && shrunk.changed()[0] == 0,
                "update: the moved state's slot changes");

    // updating R in place must give the matrix assembled from scratch
    auto walk = birth_death(1.4, 0.7);
    auto moving = make_subnetwork(walk, array<counts>{{0}, {1}, {2}, {3}, {4}});
    array<array<counts>> windows{{{1}, {2}, {3}, {4}, {5}},
                                       {{2}, {3}, {5}, {6}},
                                       {{9}, {2}, {3}, {5}, {6}, {7}, {8}},
                                       {{7}, {8}, {9}}};
    for (const auto &window : windows) {
        update_subnetwork(moving, window, walk);
        array<counts> order(moving.states().begin(), moving.states().end());
        auto fresh = make_subnetwork(walk, order);
        check::close(largest_difference(num::dense(moving.matrix()), num::dense(fresh.matrix())),
                     0.0, "update: the updated R equals a fresh assembly", 1e-14);
        check::close(
            largest_difference(num::dense(moving.matrix()), reference_matrix(walk, moving)), 0.0,
            "update: incoming and outgoing give the R of the transitions", 1e-14);
    }

    // incoming, outgoing and the total rate of a reaction network give the R of its transitions
    auto network = michaelis_menten(0.01, 0.1, 0.1);
    auto mm = make_subnetwork(network, enumerate_states(network, array<counts>{{5, 3, 0, 0}}, 3));
    check::close(largest_difference(num::dense(mm.matrix()), reference_matrix(network, mm)), 0.0,
                 "reaction network: R from its oracle equals R from its transitions", 1e-12);

    direct_matrix_rates direct_rates;
    auto direct_D = make_subnetwork(direct_rates, array<counts>{{0}, {1}});
    check::that(direct_rates.exterior_enumerations == 0,
                "subnetwork: assembly does not enumerate the exterior");
    check::that(direct_rates.diagonal_evaluations == 2,
                "subnetwork: total rates supply the diagonal");
    check::that(direct_rates.outgoing_evaluations == 2 && direct_rates.incoming_evaluations == 2,
                "subnetwork: each entering state supplies its row and its column");
    check::close(total_rates(direct_D.matrix())[0], 3.0,
                 "subnetwork: direct diagonal stores the total rate");
    check::close(exit_rates(direct_D.matrix())[0], 1.0,
                 "subnetwork: direct row retains the exterior rate");


    auto levels = make_subnetwork(leveled_walk{}, array<counts>{{3}, {4}, {5}});
    check::that(levels.levels().size() == 3 && levels.levels()[2] == 5,
                "levels: each slot records the level of its state");
    check::that(rejects(leveled_walk{2}, {{3}, {5}}),
                "levels: a transition across two levels is rejected");

    check::that(rejects(bad_slot_walk{}, {{0}, {1}}),
                "oracle: a slot outside the subnetwork is rejected");
    auto negative = reaction_network{{reaction{{1}, [](const counts &) { return -1.0; }}}};
    check::that(rejects(negative, {{0}, {1}}), "reaction network: a negative rate is rejected");
    auto not_a_number =
        reaction_network{{reaction{{1}, [](const counts &) { return std::nan(""); }}}};
    check::that(rejects(not_a_number, {{0}, {1}}),
                "reaction network: a rate that is not a number is rejected");
    auto wrong_size = reaction_network{{reaction{{1, 0}, [](const counts &) { return 1.0; }}}};
    check::that(rejects(wrong_size, {{0}, {1}}),
                "reaction network: a change with the wrong number of species is rejected");

    return check::report("subnetwork");
}
