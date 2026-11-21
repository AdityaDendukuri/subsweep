// the paper's subnetwork selection and support sparsification

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

int main() {
    auto walk = birth_death(1.0, 1.0);
    array<std::pair<state<1>, real>> entrance{{state<1>{5}, 1.0}};

    // one layer around 5 admits its two neighbors, and a full D grows no further
    array<state<1>> states;
    check::that(grow(walk, states, entrance, 1, 10, 0.0) && states.size() == 3,
                "grow: one layer admits both neighbors");
    array<state<1>> full{{5}, {6}, {7}};
    check::that(!grow(walk, full, entrance, 1, 3, 0.0) && full.size() == 3,
                "grow: nothing is added at capacity");

    // shedding removes the lowest scores but never an entrance
    array<state<1>> candidates{{5}, {6}, {7}, {8}};
    shed(candidates, num::vec<real>{0.0, 3.0, 1.0, 2.0}, entrance, 2, {});
    check::that(candidates.size() == 2 && candidates[0] == state<1>{5},
                "shed: the entrance survives its lowest score");
    check::that(std::ranges::find(candidates, state<1>{6}) != candidates.end(),
                "shed: the highest score survives");

    // the rule keeps every entrance and at most `capacity` states
    auto select_D = capacity_selection<state<1>>(walk, sweep_settings{.capacity = 4, .depth = 3});
    array<std::pair<state<1>, real>> entrances{{state<1>{5}, 0.5}, {state<1>{9}, 0.5}};
    array<state<1>> chosen = select_D(entrances, nullptr, nullptr);
    check::that(chosen.size() == 4, "selection: D is shed back to capacity");
    for (const auto &[x, weight] : entrances) {
        check::that(std::ranges::find(chosen, x) != chosen.end(),
                    "selection: every entrance is kept");
    }

    check::that(resolved_shedding_rule<state<1>>(walk, {}) == shedding_rule::exact,
                "selection: exact shedding is the general default");
    reversible_leveled_walk reversible{{0.3}};
    check::that(
        resolved_shedding_rule<state<1>>(reversible, sweep_settings{.regime = regime::sparse}) ==
            shedding_rule::randomized,
        "selection: sparse reversible chains use randomized cut-time scores");
    check::that(resolved_shedding_rule<state<1>>(
                    reversible, sweep_settings{.regime = regime::dense}) == shedding_rule::exact,
                "selection: dense reversible chains use exact cut-time scores");

    return check::report("selection");
}
