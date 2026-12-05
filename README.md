# Subsweep

Subsweep is a C++ library for simulating continuous-time Markov chains,
including stochastic chemical reaction networks. It advances walkers through
small, adaptive subnetworks by sampling where they first exit. A sweep can
skip many internal jumps while preserving the exact first-exit distribution.

## Contents

- [How sweeping works](#how-sweeping-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [C++ interface](#c-interface)
- [Examples and models](#examples-and-models)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation and license](#citation-and-license)

## How sweeping works

Walkers share a subnetwork and its factorization. Each sweep samples their
first exits using linear algebra on that subnetwork. The next sweep includes
the states where the walkers landed and may remove unoccupied states to stay
within capacity.

![Two iterations of subnetwork sweeping](docs/assets/subnetwork_sweep_operator.png)

*Blue nodes belong to the active subnetwork, orange markers show walkers, and gray nodes are removed before the next sweep.*

For individual trajectories, the simulation advances the clock by the
conditional mean duration of each sweep. To estimate the state distribution
at a specified physical time, compose the local Laplace transforms and invert
them numerically.

## Installation

- A C++20 compiler.
- CMake 3.20 or newer.
- SuiteSparse KLU, for sparse LU.
- OpenMP and BLAS/LAPACK, optionally, for the corresponding solver and benchmark paths.

The linear algebra comes from [numerics](https://adityadendukuri.github.io/numerics/), included as the `ext/numerics` submodule.
Set `SUBSWEEP_NUMERICS_DIR` to use another numerics checkout.

On Ubuntu the system packages are:

```sh
sudo apt-get install libsuitesparse-dev libopenblas-dev liblapacke-dev
```

On macOS with Homebrew:

```sh
brew install suite-sparse
```

## Quick start

From the repository root, build and run the [Oregonator example](examples/cme/oregonator_walkers.cpp), a model of an oscillating chemical reaction.

```sh
git submodule update --init ext/numerics
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build --parallel
./build/examples/oregonator_walkers
ctest --test-dir build --output-on-failure
```

The example follows eight walkers for up to five sweeps and prints each walker's elapsed time and final molecule counts.
It advances the clock by the conditional mean duration of each sweep.

## C++ interface

The CMake target is `subsweep::subsweep`.
Add the repository as a subdirectory and link against it.

```cmake
add_subdirectory(subsweep)
target_link_libraries(my_program PRIVATE subsweep::subsweep)
```

A program includes the whole library with `#include <subsweep.hpp>` and works in the `subsweep` namespace.

Use `reaction_network` to specify reactions as stoichiometric changes and
propensities, or supply a rate oracle for a custom state type. The oracle
provides rates into and out of the active subnetwork and samples the jump
from the last interior state to the exterior.

Choose `sweep_settings::capacity` to bound the active subnetwork. Use
`subsweep_walkers` to follow individual trajectories, or
`subsweep_population` and `reconstruct_density` to estimate a distribution at
a specified time. In the example below, `rate_oracle` and `initial` specify
the model and its starting state.

```cpp
sweep_settings settings{
    .capacity = 120,
};

auto walkers =
    subsweep_walkers(rate_oracle, initial, walker_count, final_time, settings);

auto population =
    subsweep_population(rate_oracle, initial, sweep_count, settings);

auto density =
    reconstruct_density(population, num::real_talbot_contour(time, 24));
```

The [library index](https://adityadendukuri.github.io/subsweep/)
links API symbols and mathematical operations to their source headers.

### Build options

| Option | Default | Builds |
| --- | --- | --- |
| `SUBSWEEP_BUILD_EXAMPLES` | `OFF` | the small user examples in `examples/` |
| `SUBSWEEP_BUILD_BENCHMARKS` | `OFF` | the paper benchmarks in `benchmarks/` |
| `SUBSWEEP_BUILD_VALIDATION` | `OFF` | the statistical validation programs in `tests/validation/` |
| `SUBSWEEP_BUILD_DOCS` | `OFF` | the API reference, with `cmake --build build --target docs` |
| `SUBSWEEP_NUMERICS_DIR` | `ext/numerics` | the numerics source tree to use |

## Examples and models

Build these programs with `-DSUBSWEEP_BUILD_EXAMPLES=ON`.

| Program | Shows |
| --- | --- |
| [`cme/oregonator_walkers.cpp`](examples/cme/oregonator_walkers.cpp) | several Oregonator walkers sharing each subnetwork and its factorization |
| [`cme/oregonator_trajectory.cpp`](examples/cme/oregonator_trajectory.cpp) | one Oregonator walker, written as an explicit sweep loop |
| [`cme/oregonator_population.cpp`](examples/cme/oregonator_population.cpp) | one Oregonator population, written as an explicit sweep loop |
| [`grid_drift.cpp`](examples/grid_drift.cpp) | a hand-written rate oracle for a walker drifting in a double well, checked against SSA |

Model definitions are in [`examples/models/`](examples/models/).

| Model | File |
| --- | --- |
| Oregonator | [`oregonator.hpp`](examples/models/oregonator.hpp) |
| Michaelis–Menten | [`michaelis_menten.hpp`](examples/models/michaelis_menten.hpp) |
| toggle switch | [`toggle_switch.hpp`](examples/models/toggle_switch.hpp) |
| MAPK cascade | [`acme_mapk.hpp`](examples/models/acme_mapk.hpp) |
| phage lambda | [`phage_lambda.hpp`](examples/models/phage_lambda.hpp) |
| reversible graph Laplacian | [`committor.hpp`](examples/models/committor.hpp) |
| drift in a double well | [`grid_drift.hpp`](examples/models/grid_drift.hpp) |

The [Julia prototypes](prototypes/) explore exit sampling and Laplace transforms.

## Reproducing the paper

The benchmark and validation programs generate the numerical data. See
[benchmark instructions](benchmarks/README.md) for the build, inputs, and run
commands, and [plotting instructions](plot/README.md) for rendering figures
from the archived data. To render the supplementary factor-reuse figure
with the finalized paper scripts, copy `block_distr_reuse.csv` to
`siamart/figures/block_law_reuse.csv` in the paper checkout.

## Citation and license

If you use Subsweep in your work, please cite the paper.

> Aditya Dendukuri and Mark Fornace.
> *Subnetwork sweeping of continuous-time Markov chains.*
> arXiv link forthcoming.

```bibtex
@misc{dendukuri2026subsweep,
  author = {Dendukuri, Aditya and Fornace, Mark},
  title  = {Subnetwork sweeping of continuous-time {Markov} chains},
  year   = {2026},
  note   = {Software at \url{https://github.com/AdityaDendukuri/subsweep}}
}
```

See [LICENSE.txt](LICENSE.txt) for the software license.

### Acknowledgments

This work was supported in part by the Applied Mathematics Competitive Portfolios program and the Luis W. Alvarez Fellowship in Computing Sciences, both funded by the U.S. Department of Energy's Office of Advanced Scientific Computing Research under Contract No. DE-AC02-05CH11231.
This research used resources of the National Energy Research Scientific Computing Center (NERSC), a Department of Energy User Facility using NERSC award ASCR-ERCAP 0033070.
