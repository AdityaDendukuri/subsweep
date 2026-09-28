# subsweep

`subsweep` implements ordered and unordered subnetwork sweeping for locally finite
continuous-time Markov chains. The user supplies the chain, the choice of each subnetwork, and
the factorization of its truncated rate matrix.

## Chain

A chain is a rate oracle. When a state x enters the subnetwork D, the oracle supplies x's
column, row, and diagonal of R. It never enumerates the states outside D. It only draws one of
them when a walker leaves D.

- `rates.incoming(x, D)` returns the transitions from D into x, as pairs (j, rate) with j the
  slot of the source in D.
- `rates.outgoing(x, D)` returns the transitions from x into D, as pairs (j, rate).
- `rates.total_rate(x)` is the rate of leaving x, to any state. It is the diagonal entry R_xx.
- `rates.sample_exit(x, D, random)` draws a state outside D that x jumps to, with probability
  proportional to its rate.

An oracle may provide `rates.level(x)`, a level that every transition changes by at most one.
R is then block tridiagonal in level order, and D checks the promise as states enter. An oracle
may also provide `rates.transitions(x)`, every transition out of x as pairs (y, rate). The
unordered sweep and `enumerate_states` need it.

A reaction network is a rate oracle that lists its transitions. It is a list of reactions, each a change and its rate, and
an optional level. A reaction moves x to x + change, and the reactions into x come from
x - change.

```cpp
auto rates = reaction_network{
    {reaction{{1}, [](const state &) { return 2.0; }},
     reaction{{-1}, [](const state &x) { return 0.5 * x[0]; }}},
    [](const state &x) { return x[0]; }};  // the level, optional
```

## Subnetwork

`choose_D(entrances, D, u)` returns the states of the next subnetwork. Each entrance is a
`std::pair` of a state and its weight. `D` is the last subnetwork and `u` holds the occupation
times of its entrances. Both are null before the first sweep.

```cpp
auto choose_D = [&](const auto &entrances, const auto *D, const auto *u) {
    array<state> seeds;
    for (const auto &[x, weight] : entrances) {
        seeds.push_back(x);
    }
    return enumerate_states(rates, seeds, 2);
};
```

`update_subnetwork(D, next, rates)` makes the states of D exactly `next`. It removes the
leaving states first, which leaves their slots empty. The entering states then fill the empty
slots in order, and any left over take new slots at the end. Finally the states past the new
size move into the slots that are still empty. A retained state keeps its slot and its entries
of R whenever it can. `D.changed()` lists the slots whose state changed in the last update, and
the factorization uses it to reuse the last factor. The sweeps call `update_subnetwork`
themselves. `make_subnetwork(rates, states)` builds a fresh D.

## Factorization

`compute_Z(D, previous)` represents Z = R^{-1}. `previous` is the last factor, or null.

```cpp
auto compute_Z = [](const auto &D, auto previous) {
    return num::lu(D.matrix(), num::no_pivot, previous, D.changed());
};
```

The structure selects the regime.

- `num::no_pivot` suits a small unstructured D. The last factorization is corrected by Woodbury
  while at most three slots differ from it.
- `num::blocks(D.levels())` suits narrow graph levels, when the chain has levels. The unchanged
  block prefix is kept.
- `num::sparse` suits a large unstructured D. It is called as `num::lu(D.matrix(), num::sparse)`
  and factors every sweep.

## Ordered sweeping

```cpp
auto trajectories = ordered_subsweep(rates, initial, walkers, final_time, choose_D, compute_Z);
```

Each sweep advances time by its conditional expected duration.

## Unordered sweeping

```cpp
auto sequence = unordered_subsweep(rates, initial, sweeps, choose_D, compute_Z, sparsify);
auto density = reconstruct_density(sequence, num::talbot_contour(time, 24));
```

`sparsify(q, random)` returns the next entrance measure from the exit distribution `q`.
The density at `time` comes from the nodes of an inverse-Laplace contour, and any contour
works. `num::talbot_contour(time, modes)` gives the Weideman–Talbot contour.

## Examples

- `examples/oregonator_trajectory.cpp` writes one ordered trajectory loop explicitly.
- `examples/oregonator_ordered.cpp` runs several ordered trajectories through shared sweeps.
- `examples/oregonator_unordered.cpp` propagates an unordered particle representation.
- `examples/grid_drift.cpp` writes a chain directly as a rate oracle, with levels, and checks
  ordered subsweep against SSA.
- `examples/paper_figs/` contains the manuscript experiments.

## Build

`numerics` supplies the linear algebra. It comes with the repository as the `ext/numerics`
submodule.

```bash
git clone --recursive https://github.com/AdityaDendukuri/markov_chain_subsweeping.git
cd markov_chain_subsweeping
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build
```

In an existing clone, `git submodule update --init` fetches `numerics`. To build against
another `numerics` checkout, pass `-DSUBSWEEP_NUMERICS_DIR=/path/to/numerics`.

A C++20 compiler is the only requirement. BLAS, LAPACK, OpenMP, and SuiteSparse (KLU and
UMFPACK, for the sparse regime) are used when they are found.

Add `-DSUBSWEEP_BUILD_PAPER_FIGS=ON` for the manuscript programs. The Laplacian programs read
their inputs as JSON, and `numerics` downloads `nlohmann_json` for them at configure time.
