// construction and indexing of a finite subnetwork

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

// a chain that answers every question about D without enumerating the exterior
struct direct_matrix_rates {
    mutable idx exterior_enumerations = 0;
    mutable idx evaluations = 0;

    array<std::pair<state<1>, real>> transitions(const state<1> &x) const {
        ++exterior_enumerations;
        return {{state<1>{x[0] + 1}, 2.0}, {state<1>{x[0] + 100}, 1.0}};
    }

    real total_rate(const state<1> &) const {
        ++evaluations;
        return 3.0;
    }

    array<std::pair<idx, real>> outgoing(const state<1> &x, const subnetwork<state<1>> &D) const {
        ++evaluations;
        array<std::pair<idx, real>> rates;
        if (const auto j = D.find(state<1>{x[0] + 1})) {
            rates.push_back({*j, 2.0});
        }
        return rates;
    }

    array<std::pair<idx, real>> incoming(const state<1> &x, const subnetwork<state<1>> &D) const {
        ++evaluations;
        array<std::pair<idx, real>> rates;
        if (const auto j = D.find(state<1>{x[0] - 1})) {
            rates.push_back({*j, 2.0});
        }
        return rates;
    }

    state<1> sample_exterior(const state<1> &x, idx, const subnetwork<state<1>> &,
                             num::rng &) const {
        return state<1>{x[0] + 100};
    }
};

static_assert(listed_oracle<direct_matrix_rates, state<1>>);

struct combined_matrix_rates {
    mutable idx evaluations = 0;

    std::tuple<real, array<std::pair<idx, real>>, array<std::pair<idx, real>>>
    add_to_subnetwork(const state<1> &x, const subnetwork<state<1>> &D) const {
        ++evaluations;
        array<std::pair<idx, real>> outgoing;
        array<std::pair<idx, real>> incoming;
        if (const auto j = D.find(state<1>{x[0] + 1})) {
            outgoing.push_back({*j, 2.0});
        }
        if (const auto j = D.find(state<1>{x[0] - 1})) {
            incoming.push_back({*j, 2.0});
        }
        return std::tuple{real{3.0}, std::move(outgoing), std::move(incoming)};
    }

    state<1> sample_exterior(const state<1> &x, idx, const subnetwork<state<1>> &,
                             num::rng &) const {
        return state<1>{x[0] + 100};
    }
};

static_assert(rate_oracle<combined_matrix_rates, state<1>>);
static_assert(!split_rate_oracle<combined_matrix_rates, state<1>>);

// births whose level is the count, and a variant whose births jump two levels
struct leveled_walk {
    int step = 1;

    real total_rate(const state<1> &) const { return 1.0; }
    array<std::pair<idx, real>> incoming(const state<1> &x, const subnetwork<state<1>> &D) const {
        array<std::pair<idx, real>> rates;
        if (const auto j = D.find(state<1>{x[0] - step})) {
            rates.push_back({*j, 1.0});
        }
        return rates;
    }
    array<std::pair<idx, real>> outgoing(const state<1> &x, const subnetwork<state<1>> &D) const {
        array<std::pair<idx, real>> rates;
        if (const auto j = D.find(state<1>{x[0] + step})) {
            rates.push_back({*j, 1.0});
        }
        return rates;
    }
    state<1> sample_exterior(const state<1> &x, idx, const subnetwork<state<1>> &,
                             num::rng &) const {
        return state<1>{x[0] + step};
    }
    idx level(const state<1> &x) const { return static_cast<idx>(x[0]); }
};

static_assert(leveled_oracle<leveled_walk, state<1>>);

// A chain whose incoming transitions name a row that D does not have.
struct bad_row_walk {
    real total_rate(const state<1> &) const { return 1.0; }
    array<std::pair<idx, real>> outgoing(const state<1> &, const subnetwork<state<1>> &) const {
        return {};
    }
    array<std::pair<idx, real>> incoming(const state<1> &, const subnetwork<state<1>> &) const {
        return {{99, 1.0}};
    }
    state<1> sample_exterior(const state<1> &x, idx, const subnetwork<state<1>> &,
                             num::rng &) const {
        return state<1>{x[0] + 1};
    }
};

// whether building D for `states` throws std::invalid_argument
template <typename Rates>
bool rejects(const Rates &rates, array<state<1>> states) {
    try {
        (void)make_subnetwork(rates, std::move(states));
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// R assembled from the full transition list, the reference for incoming and outgoing
template <typename Rates, int Species>
num::mat<real> reference_matrix(const Rates &rates, const subnetwork<state<Species>> &D) {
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
    auto D = make_subnetwork(pure_birth(2.0), array<state<1>>{{0}, {1}, {2}, {2}});

    check::that(D.size() == 3, "subnetwork: duplicate states are removed");
    check::that(D.find(state<1>{0}) == 0, "subnetwork: first state is indexed");
    check::that(D.find(state<1>{2}) == 2, "subnetwork: last state is indexed");
    check::that(!D.find(state<1>{3}), "subnetwork: boundary state is absent");

    num::vec<real> diagonal = total_rates(D.matrix());
    num::vec<real> w = exit_rates(D.matrix());
    for (real value : diagonal) {
        check::close(value, 2.0, "subnetwork: diagonal stores the total rate");
    }
    check::close(w[0], 0.0, "subnetwork: first row has no boundary rate");
    check::close(w[1], 0.0, "subnetwork: middle row has no boundary rate");
    check::close(w[2], 2.0, "subnetwork: final row has the boundary rate");

    check::that(D.changed().size() == 3, "subnetwork: without a predecessor every row changes");

    auto next = D;
    update_subnetwork(next, array<state<1>>{{3}, {2}, {1}}, pure_birth(2.0));
    check::that(next.find(state<1>{1}) == 1 && next.find(state<1>{2}) == 2,
                "update: retained states keep their rows");
    check::that(next.find(state<1>{3}) == 0, "update: a new state fills the freed row");
    check::that(next.changed().size() == 1 && next.changed()[0] == 0,
                "update: only the replaced row changes");

    auto grown = next;
    update_subnetwork(grown, array<state<1>>{{4}, {1}, {2}, {3}}, pure_birth(2.0));
    check::that(grown.find(state<1>{3}) == 0 && grown.find(state<1>{4}) == 3,
                "update: extra states are appended");
    check::that(grown.changed().size() == 1 && grown.changed()[0] == 3,
                "update: growth changes only the appended row");

    auto shrunk = grown;
    update_subnetwork(shrunk, array<state<1>>{{4}, {1}}, pure_birth(2.0));
    check::that(shrunk.find(state<1>{1}) == 1 && shrunk.find(state<1>{4}) == 0,
                "update: the last state moves into a freed row");
    check::that(shrunk.changed().size() == 1 && shrunk.changed()[0] == 0,
                "update: the moved state's row changes");

    // updating R in place must give the matrix assembled from scratch
    auto walk = birth_death(1.4, 0.7);
    auto moving = make_subnetwork(walk, array<state<1>>{{0}, {1}, {2}, {3}, {4}});
    array<array<state<1>>> windows{{{1}, {2}, {3}, {4}, {5}},
                                   {{2}, {3}, {5}, {6}},
                                   {{9}, {2}, {3}, {5}, {6}, {7}, {8}},
                                   {{7}, {8}, {9}}};
    for (const auto &window : windows) {
        update_subnetwork(moving, window, walk);
        array<state<1>> order(moving.states().begin(), moving.states().end());
        auto fresh = make_subnetwork(walk, order);
        check::close(largest_difference(num::dense(moving.matrix()), num::dense(fresh.matrix())),
                     0.0, "update: the updated R equals a fresh assembly", 1e-14);
        check::close(
            largest_difference(num::dense(moving.matrix()), reference_matrix(walk, moving)), 0.0,
            "update: incoming and outgoing give the R of the transitions", 1e-14);
    }

    // incoming, outgoing and the total rate of a reaction network give the R of its transitions
    auto network = michaelis_menten(0.01, 0.1, 0.1);
    auto mm = make_subnetwork(network, enumerate_states(network, array<state<4>>{{5, 3, 0, 0}}, 3));
    check::close(largest_difference(num::dense(mm.matrix()), reference_matrix(network, mm)), 0.0,
                 "reaction network: R from its oracle equals R from its transitions", 1e-12);

    direct_matrix_rates direct_rates;
    auto direct_D = make_subnetwork(direct_rates, array<state<1>>{{0}, {1}});
    check::that(direct_rates.exterior_enumerations == 0,
                "subnetwork: assembly does not enumerate the exterior");
    check::that(direct_rates.evaluations == 6,
                "subnetwork: each rate function is called once per entering state");
    check::close(total_rates(direct_D.matrix())[0], 3.0,
                 "subnetwork: direct diagonal stores the total rate");
    check::close(exit_rates(direct_D.matrix())[0], 1.0,
                 "subnetwork: direct row retains the exterior rate");

    check::close(direct_rates.total_rate(state<1>{0}), 3.0,
                 "oracle: total_rate supplies the diagonal rate");
    check::that(direct_rates.outgoing(state<1>{0}, direct_D).size() == 1,
                "oracle: outgoing supplies row entries");
    check::that(direct_rates.incoming(state<1>{1}, direct_D).size() == 1,
                "oracle: incoming supplies column entries");

    combined_matrix_rates combined_rates;
    auto combined_D = make_subnetwork(combined_rates, array<state<1>>{{0}, {1}});
    check::that(combined_rates.evaluations == 2,
                "oracle: the combined form is called once per entering state");
    check::close(largest_difference(num::dense(combined_D.matrix()), num::dense(direct_D.matrix())),
                 0.0, "oracle: named and combined forms assemble the same matrix", 1e-14);

    auto levels = make_subnetwork(leveled_walk{}, array<state<1>>{{3}, {4}, {5}});
    check::that(levels.levels().size() == 3 && levels.levels()[2] == 5,
                "levels: each row records the level of its state");
    check::that(rejects(leveled_walk{2}, {{3}, {5}}),
                "levels: a transition across two levels is rejected");

    check::that(rejects(bad_row_walk{}, {{0}, {1}}),
                "oracle: a row outside the subnetwork is rejected");
    auto negative = reaction_network<1>{{reaction<1>{{1}, [](const state<1> &) { return -1.0; }}}};
    check::that(rejects(negative, {{0}, {1}}), "reaction network: a negative rate is rejected");
    auto not_a_number =
        reaction_network<1>{{reaction<1>{{1}, [](const state<1> &) { return std::nan(""); }}}};
    check::that(rejects(not_a_number, {{0}, {1}}),
                "reaction network: a rate that is not a number is rejected");

    return check::report("subnetwork");
}
