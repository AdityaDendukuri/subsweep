# Subsweep

Subsweep is a C++ library for simulating continuous-time Markov chains, including
stochastic chemical reaction networks. In each sweep, it selects a small
subnetwork around the walkers’ current states and samples where they first
exit. This skips the internal jumps that a simulator would otherwise follow
one at a time.

**Paper** · Aditya Dendukuri and Mark Fornace, *Subnetwork sweeping of continuous-time Markov chains*. arXiv link forthcoming.

## Quick start

You’ll need a C++20 compiler, CMake 3.20 or newer, and an installed SuiteSparse KLU.
OpenMP and BLAS/LAPACK support the corresponding solver and benchmark paths.
From the repository root, build and run the
[Oregonator example](examples/cme/oregonator_walkers.cpp), a model of an oscillating chemical reaction.

```bash
git submodule update --init ext/numerics
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build --parallel
./build/examples/oregonator_walkers
ctest --test-dir build --output-on-failure
```

The example follows eight walkers for up to five sweeps and prints each walker’s
elapsed time and final molecule counts. It advances the clock by the conditional
mean duration of each sweep.

Find more [model definitions](examples/models/), [paper benchmarks](benchmarks/README.md),
and [plotting instructions](plot/README.md).

## C++ interface

Include `<subsweep.hpp>` and work in the `subsweep` namespace.

1. **Define the model.** Use `reaction_network` for chemical reactions or supply a
   rate oracle that describes transitions for your own state type.
2. **Configure the sweep.** Set the maximum subnetwork size in `sweep_settings`.
   The settings also control how the subnetwork grows and which solver to use.
3. **Choose an output.** Use `subsweep_walkers` to follow individual trajectories.
   Use `subsweep_population` to advance a population together, then
   `reconstruct_density` to estimate its state distribution at a specified time.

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
auto level = [](const state<1>& x) { return x[0]; };
auto rate_oracle = reaction_network<1, decltype(level)>{
    {reaction<1>{{1}, [](const state<1>&) { return 2.0; }},
     reaction<1>{{-1}, [](const state<1>& x) { return 0.5 * x[0]; }}},
    level};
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

- `dense` uses Cholesky for reversible chains and LU otherwise. Low-rank updates reuse the base factorization when few indices change.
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

## Residence-time loss

Select AC2 for the solves and randomized inverse-diagonal estimate:

```cpp
auto scores = approximate_cut_time_scores(
    D, rho_D,
    {.preconditioner = num::ac2,
     .probes = 80,
     .lanczos_steps = 32,
     .tolerance = 1e-8});
```

## Julia prototypes

The standalone Julia scripts in [prototypes/](prototypes/) explore exit sampling and Laplace transforms. Some scripts use the Julia package `Distributions`.
