#pragma once

#include "subsweep/cme/reaction_network.hpp"

namespace subsweep::examples {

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
