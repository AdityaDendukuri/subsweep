// Reaction systems used by the paper's experiments.
#pragma once

#include "subsweep/chain.hpp"
#include <functional>

namespace subsweep::examples {

using state = num::multi_index;

struct reaction {
    state change;
    std::function<real(const state &)> rate;
};

struct reaction_problem {
    array<reaction> reactions;
    state initial;
};

// Oregonator at y1 = 500, y2 = 1000, y3 = 2000; the level is half the total count.
inline reaction_problem oregonator() {
    const real y1 = 500.0, y2 = 1000.0, y3 = 2000.0, mu1 = 2000.0, mu2 = 50000.0;
    const real k1 = mu1 / y2;
    const real k2 = mu2 / (y1 * y2);
    const real k3 = (mu1 + mu2) / y1;
    const real k4 = 2.0 * mu1 / (y1 * y1);
    const real k5 = (mu1 + mu2) / y3;
    return {{{{1, -1, 0}, [=](const state &x) { return k1 * x[1]; }},
             {{-1, -1, 0}, [=](const state &x) { return k2 * x[0] * x[1]; }},
             {{1, 0, 1}, [=](const state &x) { return k3 * x[0]; }},
             {{-2, 0, 0},
              [=](const state &x) { return x[0] < 2 ? 0.0 : 0.5 * k4 * x[0] * (x[0] - 1); }},
             {{0, 1, -1}, [=](const state &x) { return k5 * x[2]; }}},
            {500, 1000, 2000}};
}

inline idx oregonator_level(const state &x) {
    return static_cast<idx>((x[0] + x[1] + x[2]) / 2);
}

// Genetic toggle switch with Hill repression at `scale`; the level is the U count.
inline reaction_problem toggle_switch(real scale, state initial) {
    const real alpha = 20.0 * scale, beta = 400.0 * scale, K3 = std::pow(100.0 * scale, 3);
    return {{{{1, 0},
              [=](const state &x) { return alpha + beta * K3 / (K3 + std::pow(real(x[1]), 3)); }},
             {{-1, 0}, [=](const state &x) { return (1.0 + 0.1 / 1.1) * x[0]; }},
             {{0, 1},
              [=](const state &x) { return alpha + beta * K3 / (K3 + std::pow(real(x[0]), 3)); }},
             {{0, -1}, [](const state &x) { return real(x[1]); }}},
            std::move(initial)};
}

// Substrate and enzyme bind, unbind, and form product.
inline reaction_problem michaelis_menten() {
    return {{{{-1, -1, 1, 0}, [](const state &x) { return 0.01 * x[0] * x[1]; }},
             {{1, 1, -1, 0}, [](const state &x) { return 0.1 * x[2]; }},
             {{0, 1, -1, 1}, [](const state &x) { return 0.1 * x[2]; }}},
            {50, 10, 0, 0}};
}

} // namespace subsweep::examples
