# subsweep

`subsweep` implements ordered and unordered subnetwork sweeping for locally finite
continuous-time Markov chains.

## Rate oracle

A `rate_oracle` supplies the entries of the truncated rate matrix on a chosen subnetwork
`D` and samples one transition out of `D`.

- `rate_oracle.incoming(x, D)`: transitions `D[j] -> x` as `(j, rate)`.
- `rate_oracle.outgoing(x, D)`: transitions `x -> D[j]` as `(j, rate)`.
- `rate_oracle.total_rate(x)`: total rate leaving `x`.
- `rate_oracle.sample_exit(x, D, random)`: one state outside `D`, sampled by rate.

The optional `level(x)` enables the block regime. The optional `transitions(x)` enables
automatic growth by reaction layers. Neither sweep requires `transitions(x)` to sample an
exit.

A reaction network provides this interface directly:

```cpp
auto rate_oracle = reaction_network{
    {reaction{{1}, [](const state &) { return 2.0; }},
     reaction{{-1}, [](const state &x) { return 0.5 * x[0]; }}},
    [](const state &x) { return x[0]; }};
```

## Sweeps

```cpp
sweep_settings settings{.capacity = 120, .depth = 1, .regime = regime::block};

auto ordered =
    ordered_subsweep(rate_oracle, initial, walkers, final_time, settings);

auto unordered =
    unordered_subsweep(rate_oracle, initial, sweeps, settings);

auto density =
    reconstruct_density(unordered, num::talbot_contour(time, 24));
```

`capacity` bounds the subnetwork size, `depth` controls optional reaction-layer growth, and
`regime` selects the linear algebra. Ordered settings also include `sweep_limit`; unordered
settings include `samples` and `negligible_mass`.

The three computational regimes are:

- `dense`: no-pivot LU/Cholesky with Woodbury reuse.
- `block`: block LU/Cholesky with prefix reuse for a leveled `rate_oracle`.
- `sparse`: sparse LU/Cholesky, refactored each sweep.

## User-written loops

The public operations follow the equations in the paper. An ordered sweep samples one last
internal state and then one exterior state:

```cpp
auto p_pre_exit = pre_exit_law(Z_i, exit_rates(D.matrix()));
idx j = sample_last_internal_state(p_pre_exit, random);
auto next = sample_exterior_state(rate_oracle, D, j, random);
```

An unordered sweep applies the same law to a population:

```cpp
auto u = occupation_times(Z, rho_D);
auto p_pre_exit = pre_exit_law(u, exit_rates(D.matrix()));
auto last_internal = sample_last_internal_counts(p_pre_exit, particles, random);
auto exterior = sample_exterior_counts(rate_oracle, D, last_internal, random);
```

`make_subnetwork(rate_oracle, states)` constructs `D`. The examples show complete ordered
and unordered loops.

## Sampling from factors

The experimental `two_stage_sampler(LU, w)` samples the last internal state directly from a
no-pivot LU or Cholesky factor. It exposes `first_stage`, `second_stage`, and
`sample_counts`. The first-moment functions are `first_stage_time`,
`second_stage_time`, and `conditional_expected_exit_time`.

## Examples

- `oregonator_trajectory.cpp`: explicit ordered loop.
- `oregonator_unordered.cpp`: explicit unordered population loop.
- `oregonator_ordered.cpp`: several ordered trajectories sharing subnetworks.
- `grid_drift.cpp`: a custom `rate_oracle`.
- `paper_figs/`: manuscript experiments.

## Build

```bash
git clone --recursive https://github.com/AdityaDendukuri/markov_chain_subsweeping.git
cd markov_chain_subsweeping
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build
```

A C++20 compiler is required. Pass
`-DSUBSWEEP_NUMERICS_DIR=/path/to/numerics` to use another `numerics` checkout and
`-DSUBSWEEP_BUILD_PAPER_FIGS=ON` to build the manuscript programs.
