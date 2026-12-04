#pragma once

#include "subsweep/cme/reaction_network.hpp"

namespace subsweep::examples {

enum acme_mapk_species : idx {
    MEK,
    MKP3,
    K,
    KpY,
    KpT,
    Kpp,
    K_MEK_Y,
    K_MEK_T,
    KpY_MEK,
    KpT_MEK,
    Kpp_MKP3,
    KpY_MKP3,
    KpT_MKP3_Y,
    KpT_MKP3_T,
    K_MKP3_T,
    K_MKP3_Y,
};

using acme_mapk_level_function = idx (*)(const state<16> &);

inline idx acme_mapk_erk_count(const state<16> &x) {
    idx total = 0;
    for (idx species = K; species <= K_MKP3_Y; ++species)
        total += static_cast<idx>(x[species]);
    return total;
}

// The 16-species, 35-reaction MAPK network of Cao, Terebus, and Liang (2016).
inline reaction_network<16, acme_mapk_level_function> acme_mapk() {
    auto first_order = [](real rate, acme_mapk_species species) {
        return [=](const state<16> &x) { return rate * x[species]; };
    };
    auto association = [](real rate, acme_mapk_species a, acme_mapk_species b) {
        return [=](const state<16> &x) { return rate * x[a] * x[b]; };
    };
    auto zero_order = [](real rate) { return [=](const state<16> &) { return rate; }; };

    return {
        {
            // MEK and ERK synthesis and degradation (R1--R4)
            reaction<16>{{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, zero_order(0.001)},
            reaction<16>{{-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, first_order(0.15, MEK)},
            reaction<16>{{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, first_order(0.005, Kpp)},
            reaction<16>{{0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, zero_order(0.00024)},
            reaction<16>{{0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, first_order(0.0001, K)},
            reaction<16>{{0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                         first_order(0.0001, KpY)},
            reaction<16>{{0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                         first_order(0.0001, KpT)},
            reaction<16>{{0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                         first_order(0.0001, Kpp)},

            // ERK phosphorylation by MEK (R5--R12)
            reaction<16>{{-1, 0, -1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                         association(0.375, K, MEK)},
            reaction<16>{{1, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                         first_order(1.0, K_MEK_Y)},
            reaction<16>{{1, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                         first_order(0.06, K_MEK_Y)},
            reaction<16>{{-1, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
                         association(0.375, KpY, MEK)},
            reaction<16>{{1, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0},
                         first_order(1.0, KpY_MEK)},
            reaction<16>{{1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0},
                         first_order(4.5, KpY_MEK)},
            reaction<16>{{-1, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                         association(0.375, K, MEK)},
            reaction<16>{{1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0},
                         first_order(1.0, K_MEK_T)},
            reaction<16>{{1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0},
                         first_order(0.06, K_MEK_T)},
            reaction<16>{{-1, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0},
                         association(0.375, KpT, MEK)},
            reaction<16>{{1, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0},
                         first_order(1.0, KpT_MEK)},
            reaction<16>{{1, 0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0},
                         first_order(4.5, KpT_MEK)},

            // ERK dephosphorylation by MKP3 (R13--R21)
            reaction<16>{{0, -1, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0},
                         association(0.015, Kpp, MKP3)},
            reaction<16>{{0, 1, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0},
                         first_order(1.0, Kpp_MKP3)},
            reaction<16>{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0},
                         first_order(0.032, Kpp_MKP3)},
            reaction<16>{{0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0},
                         first_order(0.31, KpT_MKP3_Y)},
            reaction<16>{{0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0},
                         association(0.01, KpT, MKP3)},
            reaction<16>{{0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0},
                         association(0.01, KpT, MKP3)},
            reaction<16>{{0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0},
                         first_order(1.0, KpT_MKP3_T)},
            reaction<16>{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 0},
                         first_order(0.5, KpT_MKP3_T)},
            reaction<16>{{0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0},
                         first_order(0.086, K_MKP3_T)},
            reaction<16>{{0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0},
                         association(0.0011, K, MKP3)},
            reaction<16>{{0, -1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
                         association(0.01, KpY, MKP3)},
            reaction<16>{{0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0},
                         first_order(1.0, KpY_MKP3)},
            reaction<16>{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 1},
                         first_order(0.47, KpY_MKP3)},
            reaction<16>{{0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1},
                         first_order(0.14, K_MKP3_Y)},
            reaction<16>{{0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
                         association(0.0018, K, MKP3)},
        },
        acme_mapk_erk_count};
}

inline const state<16> acme_mapk_initial{0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
inline const state<16> acme_mapk_target{0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

} // namespace subsweep::examples
