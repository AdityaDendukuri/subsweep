# subsweep

Subnetwork sweeping: first-exit simulation of a continuous-time Markov chain through a sequence of finite subnetworks.
Each sweep restricts the chain to a subnetwork holding the current states, solves with the truncated rate matrix `R̄ = R_{S,S}` for the first-exit law, and samples the next exterior state.
This is the code behind the paper.

The library never sees a state: it works on slots `[0, n)` of the subnetwork, and you keep the states behind them.
Write a system, then write your own loop.

## The system

```cpp
#include "subsweep/subsweep.hpp"
using namespace subsweep;
using state = num::multi_index; // any hashable, equality-comparable type

struct my_system {
    // your model's parameters go here
    num::rng random;           // one stream per walker if you carry several
    array<state> states;       // slot -> state
    table<state, idx> slot_of; // state -> slot

    // the transitions out of x: call visit(destination, rate) for each
    template <typename Visit> void rates(const state &x, Visit &&visit) const;

    grown_state place(const state &x) {
        grown_state g;
        // present already? set g.slot to its slot and return, leaving g.fresh false
        // otherwise: g.slot = states.size(), g.fresh = true
        // g.total_rate  = the sum of the rates out of x
        // g.outgoing    = its rates to the slots present, as {slot, rate}
        // g.incoming    = their rates to x
        // g.level       = its level, for the block regime
        // g.stationary  = pi(x), for the reversible factor
        // then record x in states and slot_of
        return g;
    }

    // sample one transition out of slot `from` whose destination lies outside
    // slots [0, n), the subnetwork the sweep was solved on, and place it
    grown_state enter(idx walker, idx from, idx n);

    // optional: place every destination of `from` not yet present and visit it
    template <typename Visit> void expand(idx from, Visit &&visit);

    // forget slot j; the last slot moves into it, so the slots stay [0, n-1)
    void discard(idx j);
};
static_assert(system<my_system>);
```

## The loop

```cpp
const sweep_options options{
    .capacity = 120,                    // largest subnetwork to factor
    .rule = shedding_rule::cut_time,    // or expected_visits
    .regime = solve_regime::block,      // dense, block, or sparse
};
my_system sys{/* ... */};

subnetwork sn(options);
idx at = admit(sn, sys.place(initial)); // the initial state alone, in slot 0
sweep_solution solution;
real time = 0.0;

while (time < horizon) {
    // the occupations U = EZ and V = EZ^2 of the current slot
    sn.solve(array<idx>{at}, array<idx>{1}, solution);

    // the slot the walker leaves from, drawn from beta(j) = w_j U(j), and the
    // mean duration V(j) / U(j) of a sweep that leaves from there
    const auto [pre_exit, mean_duration] = solution.sample_pre_exit_from(at, sys.random);
    time += mean_duration;

    // your system samples the destination outside the subnetwork
    at = admit(sn, sys.enter(0, pre_exit, solution.subnetwork_size()));

    if (sn.size() > options.capacity) {
        // score the slots of the sweep just solved and drop the least:
        //   cut_time        u_j q_j / Z_jj      from mean_occupation, exit_time, diagonal
        //   expected_visits R_jj u_j - rho_j    from mean_occupation and total_rate
        // never the walker's own slot, never one added after the solve, and
        // if the last slot moved into the hole then `at` follows it
    }
}
```

`examples/oregonator_trajectory.cpp` is this filled in, `examples/toggle_switch.cpp` the same loop over an ensemble sharing one subnetwork per sweep, and `examples/michaelis_menten.cpp` the unordered algorithm, which is keyed by states and needs only `rates`.
A reaction network needs no system of its own: `reaction_ensemble` builds one from `reactions`, `propensity`, `product` and `reactant`, and `ensemble` builds one from a `rates` callback alone.

## Layout

```
include/subsweep/
  types.hpp     options and diagnostics
  linear/       one R̄: factorization in the three regimes, reversible similarity, probe, Woodbury
  sweep/        one sweep on slots: subnetwork, solution, shedding, reuse
  algorithm/    system, ensemble, reaction, ordered, unordered, reconstruct
examples/       one routine each, with its own loop; common/ holds the paper's models
benchmarks/     regime_scaling, computational_scaling, block_law_reuse
```

## Build

```bash
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build
```

Header-only on the adjacent numerics repository (`../numerics`).
Examples and benchmarks also use the adjacent markovkit repository (`../markovkit`).
