// reaction systems used by the paper's experiments
#pragma once

#include "subsweep/reaction_network.hpp"
#include <cmath>

namespace subsweep::examples {

template <int Species>
using level_function = idx (*)(const state<Species> &);

// half the total count, which every Oregonator reaction changes by at most one
inline idx oregonator_level(const state<3> &x) {
    return static_cast<idx>((x[0] + x[1] + x[2]) / 2);
}

// Oregonator at y1 = 500, y2 = 1000, y3 = 2000
inline reaction_network<3, level_function<3>> oregonator() {
    real y1 = 500.0, y2 = 1000.0, y3 = 2000.0, mu1 = 2000.0, mu2 = 50000.0;
    real k1 = mu1 / y2;
    real k2 = mu2 / (y1 * y2);
    real k3 = (mu1 + mu2) / y1;
    real k4 = 2.0 * mu1 / (y1 * y1);
    real k5 = (mu1 + mu2) / y3;
    return {{reaction<3>{{1, -1, 0}, [=](const state<3> &x) { return k1 * x[1]; }},
             reaction<3>{{-1, -1, 0}, [=](const state<3> &x) { return k2 * x[0] * x[1]; }},
             reaction<3>{{1, 0, 1}, [=](const state<3> &x) { return k3 * x[0]; }},
             reaction<3>{
                 {-2, 0, 0},
                 [=](const state<3> &x) { return x[0] < 2 ? 0.0 : 0.5 * k4 * x[0] * (x[0] - 1); }},
             reaction<3>{{0, 1, -1}, [=](const state<3> &x) { return k5 * x[2]; }}},
            oregonator_level};
}

inline const state<3> oregonator_initial{500, 1000, 2000};

// the U count, which every toggle-switch reaction changes by at most one
inline idx u_count(const state<2> &x) {
    return static_cast<idx>(x[0]);
}

// genetic toggle switch with Hill repression at `scale`
inline reaction_network<2, level_function<2>> toggle_switch(real scale) {
    real alpha = 20.0 * scale, beta = 400.0 * scale, K3 = std::pow(100.0 * scale, 3);
    return {{reaction<2>{{1, 0},
                         [=](const state<2> &x) {
                             return alpha + beta * K3 / (K3 + std::pow(real(x[1]), 3));
                         }},
             reaction<2>{{-1, 0}, [=](const state<2> &x) { return (1.0 + 0.1 / 1.1) * x[0]; }},
             reaction<2>{{0, 1},
                         [=](const state<2> &x) {
                             return alpha + beta * K3 / (K3 + std::pow(real(x[0]), 3));
                         }},
             reaction<2>{{0, -1}, [](const state<2> &x) { return real(x[1]); }}},
            u_count};
}

// substrate and enzyme bind, unbind, and form product
inline reaction_network<4> michaelis_menten(real fast_scale = 1.0) {
    return {{reaction<4>{{-1, -1, 1, 0},
                         [=](const state<4> &x) { return fast_scale * 0.01 * x[0] * x[1]; }},
             reaction<4>{{1, 1, -1, 0},
                         [=](const state<4> &x) { return fast_scale * 0.1 * x[2]; }},
             reaction<4>{{0, 1, -1, 1}, [](const state<4> &x) { return 0.1 * x[2]; }}}};
}

inline const state<4> michaelis_menten_initial{50, 10, 0, 0};

} // namespace subsweep::examples
