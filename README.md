# subsweep

`subsweep` implements ordered and unordered subnetwork sweeping for locally finite
continuous-time Markov chains. The user supplies the chain, the finite subnetworks, and the
linear algebra used on each subnetwork.

## Chain

A chain must provide the transitions out of one state.

```cpp
auto rates = [](const state &x, auto add_transition) {
    add_transition(state{x[0] + 1}, 2.0);
    if (x[0] > 0) {
        add_transition(state{x[0] - 1}, 0.5 * x[0]);
    }
};
```

If generating every exterior destination is expensive, the chain may also provide the total
rate and the rates between states already in `D`.

```cpp
struct rates {
    void operator()(const state &x, auto add_transition) const;
    real total_rate(const state &x) const;
    void internal_rates(const state &x, view<const state> D, auto add_transition) const;
};

static_assert(rate_matrix_source<rates, state>);
```

`operator()` is still used when an exit destination is needed. `total_rate` and
`internal_rates` let `make_subnetwork` assemble the truncated rate matrix without enumerating
the exterior.

## Subnetwork and linear algebra

Both sweep methods receive two user callbacks. `choose_D` constructs the next finite subnetwork
from its entrance states, and `compute_Z` represents `Z = R^{-1}` by factoring its truncated
rate matrix.

```cpp
auto choose_D = [&](const array<weighted_state<state>> &entrances) {
    array<state> seeds;
    for (const auto &entrance : entrances) {
        seeds.push_back(entrance.state);
    }
    return make_subnetwork(rates, enumerate_states(rates, seeds, 2));
};
```

Choose the factorization that matches the subnetwork. This example selects the sparse regime.

```cpp
auto compute_Z = [](const auto &D) {
    return num::lu(D.matrix(), num::sparse);
};
```

The other regimes use `num::no_pivot` for an unstructured dense matrix or
`num::blocks(levels)` for a block-tridiagonal matrix, where the user supplies one level for each
state in `D`.

`enumerate_states` is optional. A model with its own exploration procedure can return
`subnetwork(states, R)` directly from `choose_D`.

## Ordered sweeping

Ordered sweeping retains each trajectory separately.

```cpp
auto trajectories = ordered_subsweep(rates, initial, walkers, final_time,
                                     choose_D, compute_Z);
```

## Unordered sweeping

Unordered sweeping propagates an entrance distribution. The user supplies one additional
callback that sparsifies the exit distribution for the next sweep.

```cpp
table<state, real> sparsify(const table<state, real> &exit_distribution,
                            num::rng &random);

auto sequence = unordered_subsweep(rates, initial, sweeps,
                                   choose_D, compute_Z, sparsify);
```

Density reconstruction also accepts a user-selected inverse-Laplace contour. The library passes
the contour an `accumulate_node` callback, which the contour calls with each complex shift and
quadrature weight.

```cpp
auto contour = [](real time, auto accumulate_node) {
    num::inverse_laplace_accumulate(time, 14, std::move(accumulate_node));
};

auto density = reconstruct_density(sequence, time, contour);
```

## Examples

- `examples/oregonator_trajectory.cpp` writes one ordered trajectory loop explicitly.
- `examples/oregonator_ordered.cpp` runs several ordered trajectories through shared sweeps.
- `examples/oregonator_unordered.cpp` propagates an unordered particle representation.
- `examples/paper_figs/` contains manuscript-specific experiments and plotting code.

## Build

```bash
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build
```

Add `-DSUBSWEEP_BUILD_PAPER_FIGS=ON` to build the manuscript programs.
