# Subsweep

Subsweep is a C++20 library for simulating continuous-time Markov chains,
including stochastic reaction networks. It is designed for systems where fast
reactions or metastable trapping make a trajectory take many jumps before
leaving a small part of the state space. Subsweep computes the first-exit
distribution on that part of the state space and samples the exit directly.

[Run an example](#quick-start) · [Library index](https://adityadendukuri.github.io/subsweep/)

## Contents

- [How sweeping works](#how-sweeping-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [C++ interface](#c-interface)
- [Examples and models](#examples-and-models)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation and license](#citation-and-license)

## How sweeping works

In a standard stochastic simulation, we sample many independent trajectories,
one jump at a time. We call each simulated copy of the chain a *walker*.
Each walker starts at a state and moves according to the chain's transition
rates.

In Subsweep, we choose a subnetwork containing the walkers' current states
and factor its rate matrix once. The walkers share that factorization, which
lets us sample where each walker first exits the subnetwork without simulating
the jumps it makes inside. For the next sweep, we include the states where
the walkers landed and can drop unoccupied states to keep the subnetwork
small. We repeat this process until we reach the requested time horizon or
sweep limit.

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

Install KLU and optional BLAS/LAPACK support on Ubuntu.

```sh
sudo apt-get install libsuitesparse-dev libopenblas-dev liblapacke-dev
```

Install KLU on macOS with Homebrew.

```sh
brew install suite-sparse
```

## Quick start

Build and run the [Oregonator example](examples/cme/oregonator_walkers.cpp),
a model of an oscillating chemical reaction. Start from your existing
checkout or clone the repository first.

```sh
git clone https://github.com/AdityaDendukuri/subsweep.git
cd subsweep
```

Configure and build from the repository root.

```sh
git submodule update --init ext/numerics
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build --target oregonator_walkers --parallel
./build/examples/oregonator_walkers
```

The program prints one line per walker with the sweep count, the time on
the conditional-mean clock, and the final molecule counts.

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

The Oregonator example uses the two model helpers from
[`examples/models/oregonator.hpp`](examples/models/oregonator.hpp). The example configures the subnetwork and starts eight walkers.

```cpp
auto rates = oregonator_inline_level();
auto initial = oregonator_initial_state();
sweep_settings settings{.capacity = 120, .depth = 2, .sweep_limit = 5};
auto result = subsweep_walkers(rates, initial, 8, 1.0, settings);
```

`capacity` sets the subnetwork size limit. Here the call starts eight
walkers from the same state, with a time horizon of 1.0 and a limit of five
sweeps per walker.

| If you need | Use |
| --- | --- |
| Individual state sequences and their conditional-mean clocks | `subsweep_walkers`; read `result.trajectories`. |
| The distribution across states at physical time `t` | Run `subsweep_population(rates, initial, sweep_count, settings)`, then pass the result and `num::real_talbot_contour(t, 24)` to `reconstruct_density`. |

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
