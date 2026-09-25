/// @file tests/models.hpp
/// @brief Chains with known answers, shared by the suites.
///
/// Every model here is one whose first-exit quantities can be written down, so
/// the tests compare against arithmetic rather than against a previous run.
#pragma once

#include <cmath>
#include <subsweep.hpp>

namespace fixtures {

using namespace subsweep;

/// @brief Pure birth at rate `lambda`: x goes to x+1 and never back.
///
/// Every state has one exit, so a subnetwork of k consecutive states is
/// traversed end to end and its expected exit time from the lowest is exactly
/// k / lambda.
inline auto pure_birth(real lambda) {
    return [lambda](const counts &x, auto visit) { visit(counts{x[0] + 1}, lambda); };
}

/// @brief Birth at `up`, death at `down` per unit, on the non-negative integers.
///
/// Reversible with pi_i proportional to (up/down)^i / i!, which makes it the
/// model for the symmetrized factorizations.
inline auto birth_death(real up, real down) {
    return [up, down](const counts &x, auto visit) {
        visit(counts{x[0] + 1}, up);
        if (x[0] > 0) {
            visit(counts{x[0] - 1}, down * static_cast<real>(x[0]));
        }
    };
}

/// pi(x) for `birth_death`, unnormalized.
inline real birth_death_measure(const counts &x, real up, real down) {
    real weight = 1.0;
    for (int i = 1; i <= x[0]; ++i) {
        weight *= up / (down * static_cast<real>(i));
    }
    return weight;
}

/// @brief A random walk on the integers, biased by `drift`.
///
/// Symmetric when `drift` is zero, in which case the expected exit time from
/// {-r, ..., r} started at the origin is r^2 divided by the step rate.
inline auto random_walk(real drift) {
    return [drift](const counts &x, auto visit) {
        visit(counts{x[0] + 1}, 1.0 + drift);
        visit(counts{x[0] - 1}, 1.0);
    };
}

/// @brief Two species binding: S + E -> C -> S + E, and C -> P + E.
///
/// Small enough to reconstruct exactly and non-reversible, so it exercises the
/// behavior the birth-death models do not.
inline auto michaelis_menten(real bind, real unbind, real catalyse) {
    return reaction_rates({{-1, -1, 1, 0}, {1, 1, -1, 0}, {0, 1, -1, 1}},
                          [bind, unbind, catalyse](const counts &x, idx r) -> real {
                              switch (r) {
                              case 0:
                                  return bind * static_cast<real>(x[0]) * static_cast<real>(x[1]);
                              case 1:
                                  return unbind * static_cast<real>(x[2]);
                              default:
                                  return catalyse * static_cast<real>(x[2]);
                              }
                          });
}

} // namespace fixtures
