# subsweep

`subsweep` implements ordered and unordered subnetwork sweeping for locally finite
continuous-time Markov chains. The user supplies the chain. The sweeps choose each subnetwork,
factor its truncated rate matrix, and sparsify the unordered support as the paper does, with
the sizes and the regime given as settings.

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
unordered sweep needs it, and both sweeps use it to grow each subnetwork.

A reaction network is a rate oracle that lists its transitions. It is a list of reactions, each a change and its rate, and
an optional level. A reaction moves x to x + change, and the reactions into x come from
x - change.

```cpp
auto rates = reaction_network{
    {reaction{{1}, [](const state &) { return 2.0; }},
     reaction{{-1}, [](const state &x) { return 0.5 * x[0]; }}},
    [](const state &x) { return x[0]; }};  // the level, optional
```

## Settings

`sweep_settings` holds everything a sweep needs besides the chain.

```cpp
sweep_settings settings{.capacity = 120, .depth = 1, .regime = regime::block};
```

- `capacity` is the largest number of states in one subnetwork.
- `depth` is the number of neighbor layers grown around the entrances. Growth needs the chain's
  optional `transitions`. Without it, D gains only the states that walkers exit to.
- `negligible_rate` keeps states that cannot leave out of D and stops walkers there.
- `shed_by_level` breaks ties in shedding by level, highest first.
- `regime` selects the factorization of R. It is `automatic` by default: `block` when the
  chain has levels, and `sparse` otherwise.
- `seed` seeds the random draws.
- `sweep_limit` caps the sweeps of one ordered walker.
- `samples` is the number of draws from each unordered boundary distribution. Zero means the
  capacity.
- `negligible_mass` stops the unordered sweeps once the entrance mass falls below it.

## Subnetwork

Each sweep chooses its subnetwork by the paper's rule. D keeps the last subnetwork and admits the
entrances. It grows by `depth` layers of neighbors while below `capacity`. It then sheds the
states with the lowest expected-visit scores until it is back at capacity. An entrance is never
shed.

The sweep then makes D exactly the chosen states. It removes the leaving states first, which
leaves their slots empty. The entering states fill the empty slots in order, and any left over
take new slots at the end. The states past the new size then move into the slots that are
still empty. A retained state keeps its slot and its entries of R whenever it can.
`D.changed()` lists the slots whose state changed, and the factorization uses it to reuse the
last factor. `make_subnetwork(rates, states)` builds a D directly.

## Factorization

The regime selects how Z = R^{-1} is represented.

- `regime::dense` suits a small unstructured D. A no-pivot LU is corrected by Woodbury while at
  most three slots differ from the last factorization.
- `regime::block` suits narrow levels, when the chain has them. The unchanged block prefix is
  kept.
- `regime::sparse` suits a large unstructured D. It factors every sweep.

## Ordered sweeping

```cpp
auto trajectories = ordered_subsweep(rates, initial, walkers, final_time, settings);
```

Each sweep advances time by its conditional expected duration.

## Unordered sweeping

```cpp
auto sequence = unordered_subsweep(rates, initial, sweeps, settings);
auto density = reconstruct_density(sequence, num::talbot_contour(time, 24));
```

Each boundary distribution is resampled into `samples` equal-weight draws, and repeated draws
combine into one support point. The density at `time` comes from the nodes of an
inverse-Laplace contour, and any contour works. `num::talbot_contour(time, modes)` gives the
Weideman–Talbot contour. Probability sent to a state outside the next subnetwork is lost, so
the density can sum to less than one.

## Examples

- `examples/oregonator_trajectory.cpp` writes one ordered trajectory loop explicitly.
- `examples/oregonator_ordered.cpp` runs several ordered trajectories through shared sweeps.
- `examples/oregonator_unordered.cpp` propagates an unordered particle representation.
- `examples/grid_drift.cpp` writes a chain directly as a rate oracle, with levels and
  transitions, and checks ordered subsweep against SSA.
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
