// The first-exit quantities of one sweep for the current slots i_1..i_d:
// U = EZ, V = EZ^2, the exit rates w, and what follows from them. A row k
// of U and V belongs to current slot i_k; `row_of` maps the slot back.
#pragma once

#include "subsweep/types.hpp"
#include "container/matrix.hpp"
#include "stochastic/categorical.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>

namespace subsweep {

// The pre-exit slot a walker leaves through and the mean time it takes.
struct sampled_pre_exit {
    idx pre_exit_slot = 0;
    real mean_duration = 0.0;
};

struct sweep_solution {
    array<idx> current; // i_k
    num::vec rho;       // current distribution over [0, n)
    num::mat occupation;        // U = EZ, one row per current slot
    num::mat second_occupation; // V = EZ^2
    num::vec exit_rates;        // w = R_bar 1
    std::optional<num::vec> exit_time; // q = Z 1, cut-time rule
    std::optional<num::vec> diagonal;  // diag Z, cut-time rule
    sweep_diagnostics diagnostics;

    // Slots of the subnetwork this sweep was solved on.
    [[nodiscard]] idx subnetwork_size() const { return exit_rates.size(); }

    // The row of U and V belonging to current slot i.
    [[nodiscard]] idx row_of(idx slot) const {
        for (idx k = 0; k < current.size(); ++k)
            if (current[k] == slot)
                return k;
        throw std::invalid_argument("that slot is not one of this sweep's current slots");
    }

    // beta_k(j) = w_j U(k,j), normalized: the distribution of the slot the
    // walker leaves the subnetwork from, not of its destination.
    [[nodiscard]] num::vec pre_exit_distribution(idx row) const {
        num::vec beta(subnetwork_size(), 0.0);
        real mass = 0.0;
        for (idx j = 0; j < subnetwork_size(); ++j) {
            beta[j] = std::max(0.0, exit_rates[j] * occupation(row, j));
            mass += beta[j];
        }
        if (!(mass > 0.0))
            throw std::runtime_error("no exit is reachable from this current slot");
        for (real &value : beta)
            value /= mass;
        return beta;
    }

    // E[tau | X_0 = i_k, X_{tau-} = j] = V(k,j) / U(k,j): the mean duration
    // of a sweep that starts at i_k and leaves from j.
    [[nodiscard]] real conditional_mean_duration(idx row, idx pre_exit_slot) const {
        const real u = occupation(row, pre_exit_slot);
        return u > 0.0 ? second_occupation(row, pre_exit_slot) / u : 0.0;
    }

    // One draw from beta for the walker at `slot`, with the mean duration
    // that goes with it. This is the pair an ordered sweep advances by.
    template <typename RNG>
    [[nodiscard]] sampled_pre_exit sample_pre_exit_from(idx slot, RNG &random) const {
        const idx row = row_of(slot);
        const num::vec beta = pre_exit_distribution(row);
        const idx pre_exit_slot = num::sample_categorical(beta.span(), random);
        return {pre_exit_slot, conditional_mean_duration(row, pre_exit_slot)};
    }

    // u = Z^T rho = sum_k rho_k U(k, .).
    [[nodiscard]] num::vec mean_occupation() const {
        num::vec u(subnetwork_size(), 0.0);
        for (idx k = 0; k < current.size(); ++k)
            for (idx j = 0; j < subnetwork_size(); ++j)
                u[j] += rho[current[k]] * occupation(k, j);
        return u;
    }

    // w_j u_j: the exit flux through each pre-exit slot under rho.
    [[nodiscard]] num::vec exit_flux() const {
        num::vec flux(subnetwork_size(), 0.0);
        const num::vec u = mean_occupation();
        for (idx j = 0; j < subnetwork_size(); ++j)
            flux[j] = std::max(0.0, exit_rates[j] * u[j]);
        return flux;
    }
};

} // namespace subsweep
