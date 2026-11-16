# subsweep

```cpp
#include <subsweep.hpp>
using namespace subsweep;
```

## Rate oracle

A state must be regular and hashable. `subsweep::state<N>` provides an integer-lattice state.
When a physical state is expensive to copy or hash, pass a stable `num::idx` instead. Keep the
physical states and their ID map in the oracle; `D.states()` then contains only those IDs, which
the oracle resolves while constructing rates or sampling an exterior state.

The rate oracle adds one state to a subnetwork and samples its first exterior state:

```cpp
std::tuple<
    num::real, // total rate
    num::array<std::pair<num::idx, num::real>>, // outgoing rates
    num::array<std::pair<num::idx, num::real>>> // incoming rates
add_to_subnetwork(State x, const subnetwork<State>& D) const;

State sample_exterior(State x, num::idx i,
                      const subnetwork<State>& D, num::rng& random) const;
```

`add_to_subnetwork` returns the total rate out of `x`, the rates from `x` to rows of `D`, and
the rates from rows of `D` to `x`. Each interior rate is represented by `(row, rate)`. The
argument `i` is the row of `x` in `D`.

The equivalent split interface is also accepted:

```cpp
num::real total_rate(State x) const;
num::array<std::pair<num::idx, num::real>>
outgoing(State x, const subnetwork<State>& D) const;
num::array<std::pair<num::idx, num::real>>
incoming(State x, const subnetwork<State>& D) const;
State sample_exterior(State x, num::idx i,
                      const subnetwork<State>& D, num::rng& random) const;
```

A reaction network supplies this interface directly:

```cpp
auto rate_oracle = reaction_network{
    {reaction{{1}, [](const state &) { return 2.0; }},
     reaction{{-1}, [](const state &x) { return 0.5 * x[0]; }}},
    [](const state &x) { return x[0]; }};
```

## Sweeps

```cpp
sweep_settings settings{
    .capacity = 120,
    .depth = 1,
    .regime = regime::block,
};

auto walkers =
    subsweep_walkers(rate_oracle, initial, walker_count, final_time, settings);

auto population =
    subsweep_population(rate_oracle, initial, sweep_count, settings);

auto density =
    reconstruct_density(population, num::real_talbot_contour(time, 24));
```

`capacity` is the largest subnetwork size. `depth` requests reaction-layer growth when the
oracle supplies `transitions(x)`.

## Computational regimes

Select the linear algebra through `sweep_settings::regime`:

```cpp
settings.regime = regime::dense;
settings.regime = regime::block;
settings.regime = regime::block_cholesky;
settings.regime = regime::sparse;
settings.regime = regime::automatic;
```

- `dense` retains the inverse, initialized by Cholesky for reversible chains and LU otherwise.
- `block` uses block-tridiagonal LU and prefix reuse. The oracle must supply `level(x)`.
- `block_cholesky` uses block Cholesky and prefix reuse. The oracle must also supply a positive
  `stationary_weight(x)`. Its normalization does not matter.
- `sparse` uses sparse LU and refactorizes each subnetwork.

`automatic` selects `block` when `level(x)` is available and `sparse` otherwise.

## Factor sampling

Select the two-stage LU construction in a complete sweep with:

```cpp
settings.sampling = boundary_sampling::lu;
```

For a user-written loop, pass a `factor_sampler` directly to the boundary operation:

```cpp
auto LU = num::lu(D.matrix(), num::no_pivot);
factor_sampler factors(LU, exit_rates(D));

auto first_exterior_counts =
    sample_boundary_counts(rate_oracle, D, rho_D, walker_count, factors, random);
```

## Cut-time scores

Select AC2 for the solves and randomized inverse-diagonal estimate:

```cpp
auto scores = approximate_cut_time_scores(
    D, rho_D,
    {.preconditioner = num::ac2,
     .probes = 80,
     .lanczos_steps = 32,
     .tolerance = 1e-8});
```

## Build

```bash
git submodule update --init
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

Benchmarks and the longer statistical validations are opt-in:

```bash
cmake -S . -B build -DSUBSWEEP_BUILD_BENCHMARKS=ON \
                         -DSUBSWEEP_BUILD_VALIDATION=ON
```

These programs write JSON data. Figure renderers live in `plot/`, which is a separate CMake
project. The library, test, example, and benchmark builds therefore do not require gnuplot.
