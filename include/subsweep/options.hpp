// What a sweep is allowed to do, and what it reports having done.
#pragma once

#include "container/vector.hpp"
#include "core/types.hpp"
#include "linear/factorization/probed_inverse_diagonal.hpp"

namespace subsweep {

using num::array;
using num::idx;
using num::key_set;
using num::real;
using num::table;
using num::view;

// Which score ranks a state for removal, from section 3.3 of the paper.
enum class shedding : std::uint8_t {
    // v_j = R_jj u_j - rho_j, the expected number of jumps into j before exit.
    // One transpose solve, so it costs nothing beyond the sweep itself.
    expected_visits,
    // l_j = u_j q_j / Z_jj, the exact expected residence time lost by removing
    // j alone. Needs q = Z 1 and diag(Z) as well.
    cut_time,
};

// Which structure the truncated rate matrix is factored with, from section 4.3.
// These are the paper's three regimes, and they name a cost rather than a
// result: every one of them computes the same first-exit law.
enum class computational_regime : std::uint8_t {
    dense,             // small and unstructured: one dense factorization, Woodbury-corrected
    block_tridiagonal, // narrow graph levels: block tridiagonal, refactored by suffix
    sparse,            // large and unstructured: a sparse solver, with a probed diagonal
};

// Knobs the paper's experiments turn and nobody else needs to. Every default
// here is one the experiments in section 5 use unless they say otherwise.
struct tuning {
    // Reuse a factorization across sweeps instead of rebuilding it.
    bool reuse_factors = true;
    // Rebuild rather than correct once more than this many states changed.
    idx woodbury_limit = 3;
    // Reject a reused solve whose relative residual exceeds this.
    real reuse_residual = 1e-8;
    // Probe count and depth for diag(Z) under the sparse solver.
    num::inverse_diagonal_probe_options probes;
    // A state whose total outgoing rate is below this is not worth admitting.
    real negligible_rate = 1e-6;
    // Stop a walker that has swept this many times without reaching the horizon.
    idx sweep_limit = 100000;
};

// The four decisions a sweep actually turns on.
struct options {
    // The largest subnetwork to factor, the n of the paper's capacity constraint.
    idx capacity = 30;
    // How many outgoing-transition steps to enumerate from the seed states.
    int enumeration_depth = 1;
    shedding rule = shedding::expected_visits;
    computational_regime regime = computational_regime::dense;
    // The m of Algorithm 2: how many exits are drawn from each boundary law to
    // form the next support. Zero means `capacity`. Unused by Algorithm 1.
    idx samples = 0;
    struct tuning tuning;

    [[nodiscard]] idx sample_count() const { return samples == 0 ? capacity : samples; }
};

// What one sweep did, for the scaling experiments in section 5.2.
struct sweep_report {
    idx walkers = 0;         // unfinished walkers this sweep served
    idx current_states = 0;  // the d distinct states they occupied
    idx subnetwork_size = 0; // |I|
    idx changed_states = 0;  // states replaced since the retained factorization
    bool reused = false;     // the retained factorization was corrected, not rebuilt
    idx blocks = 0;          // levels in the block ordering
    idx reused_blocks = 0;   // leading levels whose factors were copied
    idx reused_rows = 0;     // rows those levels cover
    double select_seconds = 0.0;
    double factor_seconds = 0.0;
    double solve_seconds = 0.0;
    double sample_seconds = 0.0;
};

// One entry per sweep, in order.
struct run_report {
    array<sweep_report> sweeps;
};

} // namespace subsweep
