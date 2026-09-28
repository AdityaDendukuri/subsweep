// the paper's subnetwork selection and support sparsification, which both sweeps run

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

int main() {
    auto walk = birth_death(1.0, 1.0);
    array<std::pair<counts, real>> entrance{{counts{5}, 1.0}};

    // one layer around 5 admits its two neighbors, and a full D grows no further
    array<counts> states;
    check::that(detail::grow(walk, states, entrance, 1, 10, 0.0) && states.size() == 3,
                "grow: one layer admits both neighbors");
    array<counts> full{{5}, {6}, {7}};
    check::that(!detail::grow(walk, full, entrance, 1, 3, 0.0) && full.size() == 3,
                "grow: nothing is added at capacity");

    // shedding removes the lowest scores but never an entrance
    array<counts> candidates{{5}, {6}, {7}, {8}};
    detail::shed(candidates, num::vec{0.0, 3.0, 1.0, 2.0}, entrance, 2, {});
    check::that(candidates.size() == 2 && candidates[0] == counts{5},
                "shed: the entrance survives its lowest score");
    check::that(std::ranges::find(candidates, counts{6}) != candidates.end(),
                "shed: the highest score survives");

    // the rule keeps every entrance and at most `capacity` states
    auto choose_D = detail::capacity_selection<counts>(walk, sweep_settings{.capacity = 4, .depth = 3});
    array<std::pair<counts, real>> entrances{{counts{5}, 0.5}, {counts{9}, 0.5}};
    array<counts> chosen = choose_D(entrances, nullptr, nullptr);
    check::that(chosen.size() == 4, "selection: D is shed back to capacity");
    for (const auto &[x, weight] : entrances) {
        check::that(std::ranges::find(chosen, x) != chosen.end(),
                    "selection: every entrance is kept");
    }

    // resampling keeps the mass of q on at most `samples` states
    unordered_map<counts, real> q{{counts{1}, 0.2}, {counts{2}, 0.3}, {counts{3}, 0.1}};
    num::rng random(7);
    auto rho = detail::multinomial_resampling{2}(q, random);
    real mass = 0.0;
    for (const auto &[x, weight] : rho) {
        mass += weight;
    }
    check::that(rho.size() <= 2, "resampling: at most one state per sample");
    check::close(mass, 0.6, "resampling: the mass of q is kept", 1e-14);

    return check::report("selection");
}
