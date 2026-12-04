#pragma once

#include "subsweep/cme/reaction_network.hpp"

namespace subsweep::examples {

enum phage_lambda_species : idx {
    CI,
    CRO,
    OR1,
    OR2,
    OR3,
    ROR1,
    ROR2,
    ROR3,
    COR1,
    COR2,
    COR3,
};

using phage_lambda_level_function = idx (*)(const state<11> &);

inline idx phage_lambda_protein_count(const state<11> &x) {
    return static_cast<idx>(x[CI] + x[CRO] + x[ROR1] + x[ROR2] + x[ROR3] + x[COR1] +
                            x[COR2] + x[COR3]);
}

// The 11-species, 50-reaction lambda epigenetic switch of Cao et al. (2016).
inline reaction_network<11, phage_lambda_level_function>
phage_lambda(real ci_degradation_scale = 1.0) {
    array<reaction<11>> reactions;

    auto guarded = [](real rate, phage_lambda_species active,
                      std::initializer_list<phage_lambda_species> required) {
        array<phage_lambda_species> guard(required);
        return [=](const state<11> &x) {
            for (auto species : guard)
                if (x[species] == 0)
                    return 0.0;
            return rate * x[active];
        };
    };
    auto synthesis = [&](phage_lambda_species product, real rate,
                         std::initializer_list<phage_lambda_species> required) {
        state<11> change{};
        change[product] = 1;
        array<phage_lambda_species> guard(required);
        reactions.push_back({change, [=](const state<11> &x) {
                                 for (auto species : guard)
                                     if (x[species] == 0)
                                         return 0.0;
                                 return rate;
                             }});
    };
    auto degradation = [&](phage_lambda_species species, real rate) {
        state<11> change{};
        change[species] = -1;
        reactions.push_back({change, [=](const state<11> &x) { return rate * x[species]; }});
    };
    auto binding = [&](phage_lambda_species protein, phage_lambda_species free_site,
                       phage_lambda_species complex) {
        state<11> change{};
        change[protein] = -1;
        change[free_site] = -1;
        change[complex] = 1;
        reactions.push_back({change, [=](const state<11> &x) {
                                 return 0.021 * x[protein] * x[free_site];
                             }});
    };
    auto dissociation = [&](phage_lambda_species protein, phage_lambda_species free_site,
                            phage_lambda_species complex, real rate,
                            std::initializer_list<phage_lambda_species> required) {
        state<11> change{};
        change[protein] = 1;
        change[free_site] = 1;
        change[complex] = -1;
        reactions.push_back({change, guarded(rate, complex, required)});
    };

    synthesis(CI, 0.0069, {OR3, OR2});
    synthesis(CI, 0.0069, {OR3, COR2});
    synthesis(CI, 0.069, {OR3, ROR2});
    synthesis(CRO, 0.0929, {OR1, OR2});
    degradation(CI, 0.0026 * ci_degradation_scale);
    degradation(CRO, 0.0025);

    binding(CI, OR1, ROR1);
    binding(CI, OR2, ROR2);
    binding(CI, OR3, ROR3);
    binding(CRO, OR1, COR1);
    binding(CRO, OR2, COR2);
    binding(CRO, OR3, COR3);

    dissociation(CI, OR1, ROR1, 0.00898, {OR2});
    dissociation(CI, OR1, ROR1, 0.00011, {ROR2, OR3});
    dissociation(CI, OR1, ROR1, 0.01242, {ROR2, ROR3});
    dissociation(CI, OR1, ROR1, 0.00011, {ROR2, COR3});
    dissociation(CI, OR1, ROR1, 0.00898, {COR2});

    dissociation(CI, OR2, ROR2, 0.2297, {OR1, OR3});
    dissociation(CI, OR2, ROR2, 0.0029, {ROR1, OR3});
    dissociation(CI, OR2, ROR2, 0.0021, {OR1, ROR3});
    dissociation(CI, OR2, ROR2, 0.0029, {ROR1, ROR3});
    dissociation(CI, OR2, ROR2, 0.2297, {COR1, OR3});
    dissociation(CI, OR2, ROR2, 0.2297, {OR1, COR3});
    dissociation(CI, OR2, ROR2, 0.2297, {COR1, COR3});
    dissociation(CI, OR2, ROR2, 0.0029, {ROR1, COR3});
    dissociation(CI, OR2, ROR2, 0.0021, {COR1, ROR3});

    dissociation(CI, OR3, ROR3, 1.13, {OR2});
    dissociation(CI, OR3, ROR3, 0.0106, {ROR2, OR1});
    dissociation(CI, OR3, ROR3, 0.0106, {ROR2, ROR1});
    dissociation(CI, OR3, ROR3, 0.0106, {ROR2, COR1});
    dissociation(CI, OR3, ROR3, 1.13, {COR2});

    dissociation(CRO, OR1, COR1, 0.0202, {OR2});
    dissociation(CRO, OR1, COR1, 0.0202, {ROR2});
    dissociation(CRO, OR1, COR1, 0.0040, {COR2, OR3});
    dissociation(CRO, OR1, COR1, 0.0040, {COR2, ROR3});
    dissociation(CRO, OR1, COR1, 0.0040, {COR2, COR3});

    dissociation(CRO, OR2, COR2, 0.1413, {OR1, OR3});
    dissociation(CRO, OR2, COR2, 0.1413, {ROR1, OR3});
    dissociation(CRO, OR2, COR2, 0.1413, {OR1, ROR3});
    dissociation(CRO, OR2, COR2, 0.1413, {ROR1, ROR3});
    dissociation(CRO, OR2, COR2, 0.0279, {COR1, OR3});
    dissociation(CRO, OR2, COR2, 0.053, {OR1, COR3});
    dissociation(CRO, OR2, COR2, 0.0328, {COR1, COR3});
    dissociation(CRO, OR2, COR2, 0.053, {ROR1, COR3});
    dissociation(CRO, OR2, COR2, 0.0279, {COR1, ROR3});

    dissociation(CRO, OR3, COR3, 0.0022, {OR2});
    dissociation(CRO, OR3, COR3, 0.0022, {ROR2});
    dissociation(CRO, OR3, COR3, 0.0008, {COR2, OR1});
    dissociation(CRO, OR3, COR3, 0.0008, {COR2, ROR1});
    dissociation(CRO, OR3, COR3, 0.003, {COR2, COR1});

    return {std::move(reactions), phage_lambda_protein_count};
}

inline const state<11> phage_lambda_lysogenic{21, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0};
inline const state<11> phage_lambda_lytic{0, 5, 0, 0, 0, 0, 0, 0, 1, 1, 1};

} // namespace subsweep::examples
