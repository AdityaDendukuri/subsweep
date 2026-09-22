# subsweep

Subnetwork sweeping advances a continuous-time Markov chain through finite state sets. Build the truncated rate matrix on each chosen set, then solve its first-exit problem.

## Direct sweep loop

The primary interface takes the states in `I` and the truncated rate matrix `R_I,I`. Build that matrix by any method suited to the model. The diagonal supplies the total rates and the row sums supply the exit rates.

```cpp
#include <subsweep.hpp>

using namespace subsweep;
using state = counts;

dense_solver solver; // or block_tridiagonal_solver, sparse_solver
num::rng random(42);

state current{10};
real time = 0.0;

while (time < final_time) {
    array<state> states = choose_states(current);
    num::spmat R = build_truncated_rate_matrix(states);
    restriction<state> subnetwork(std::move(states), std::move(R));

    const array<idx> initial_rows{*subnetwork.find(current)};
    const array<idx> walker_counts{1};
    auto law = solve_first_exit(
        subnetwork, initial_rows, walker_counts, solver,
        /* cut-time quantities = */ true);

    const auto sample_outside = [&](const state &last_inside, num::rng &rng) {
        return sample_exterior_transition(last_inside, subnetwork.states(), rng);
    };
    auto step = sample_exit_with_expected_duration(
        subnetwork, law, current, sample_outside, random);
    time += step.expected_duration;
    current = step.first_outside;
}
```

Only the exterior destination selected by a labeled sweep must be generated. The full exterior boundary need not be enumerated.

## Transition-list convenience adapter

For locally finite chains, write `rates(x, add_transition)` to enumerate transitions out of one state. `restrict_to` then builds the matrix and stores its exterior transitions.

```cpp
const auto rates = [](const state &x, auto add_transition) {
    add_transition(state{x[0] + 1}, 2.0);
    if (x[0] > 0) {
        add_transition(state{x[0] - 1}, 0.5 * x[0]);
    }
};

array<state> states = enumerate_states(rates, array<state>{current}, 3);
auto subnetwork = restrict_to(rates, std::move(states));
```

Use `reaction_rates` for reaction changes and propensities. This adapter is optional; it is not required by the solvers.

## Sweeping a distribution

```cpp
array<state> states = choose_states(entrance_states, capacity);
num::spmat R = build_truncated_rate_matrix(states);
restriction<state> subnetwork(std::move(states), std::move(R));

num::vec rho(subnetwork.size(), 0.0);
for (const auto &[state, mass] : entrances) {
    rho[*subnetwork.find(state)] += mass;
}

sparse_solver solver;
auto law = solve_first_exit(subnetwork, std::move(rho), solver);
const auto exterior_rates = [&](const state &from, auto add_transition) {
    add_exterior_transitions(from, subnetwork.states(), add_transition);
};
auto boundary_distribution =
    sweep_distribution(subnetwork, law, exterior_rates);
```

An unlabeled sweep needs the whole boundary distribution, so its callback must apply the exterior part of the generator. Choose states independently of the entrance weights. Use the weights only to form `rho` and any shedding scores.

## Examples

- `examples/oregonator_trajectory.cpp` writes an ordered sweep loop explicitly.
- `examples/custom_system.cpp` uses the block-tridiagonal regime on a lattice.
- `examples/toggle_switch.cpp` compares labeled trajectories with SSA trajectories.
- `examples/michaelis_menten.cpp` reconstructs an unlabeled transient distribution.
- `examples/density_laplacian.cpp` compares labeled and unlabeled committor estimates.

## Build

```bash
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build
```

The library is header-only and uses the adjacent numerics repository (`../numerics`). Some examples also use the adjacent markovkit repository (`../markovkit`).
