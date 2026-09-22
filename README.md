# subsweep

Subnetwork sweeping: first-exit simulation of a continuous-time Markov chain through a sequence of finite subnetworks.
Each sweep restricts the chain to a subnetwork holding the current states, solves with the truncated rate matrix `R̄ = R_{S,S}` for the first-exit law, and samples the next exterior state.
This is the code behind the paper.

## Computational regimes

`sweep_options::regime` picks one. All three sample the same walkers from the same seed; they differ only in cost.

| regime | factor of `R̄` | reversible variant | reuse across sweeps | `diag Z` | slope in capacity |
| --- | --- | --- | --- | --- | --- |
| `dense` | no-pivot LU | Cholesky of `H R̄ H⁻¹` | Woodbury, rank `2k` for `k` replaced states | exact, basis solves | 1.95 |
| `block` | block LU by level | block Cholesky | refactor from the first changed level, plus the cached occupations by Woodbury | exact, basis solves | 1.03 |
| `sparse` | KLU or UMFPACK (`num::auto_linear_solver`) | same | none | Gaussian probing, ApproxChol preconditioner, Lanczos square root | 1.16 |

Slopes are fitted from `benchmarks/regime_scaling`, one Oregonator walker, 1,000 sweeps, capacity 60 to 600.
At capacity 600 block and sparse are both about 12 times faster than dense there; the ordering of block against sparse depends on how sparse `R̄` is and on whether the cut-time rule forces the probe.

The reversible variant is selected by supplying stationary weights, not by an option.
A factorization is reversible exactly when `stationary` is nonzero on the states, in which case `R̄ = H⁻¹ L H` with `H = diag(√π)` and the symmetric factor applies `Z` through `h`.

## Shedding rules

`sweep_options::rule` picks one. Both score the slots of a solved sweep, and `lowest_scores` selects the least, breaking ties toward the highest level so the block prefix survives.

| rule | score of slot `j` | needs | exact |
| --- | --- | --- | --- |
| `expected_visits` | `R_jj u_j − ρ_j`, the jumps into `j` before exit | `u = Zᵀρ` | no, a proxy |
| `cut_time` | `u_j q_j / Z_jj`, the loss in mean exit time | `u`, `q = Z1`, `diag Z` | yes, for removing `j` alone |

## Algorithms

| algorithm | what it produces | interface |
| --- | --- | --- |
| ordered, Algorithm 1 | labeled trajectories; walkers at the same slot share one solve | `ordered_subsweep`, `ordered_paths` |
| unordered, Algorithm 2 | `p(t)` on the visited states, by Talbot inversion of the chain | `unordered_subsweep`, `reconstruct` |

The ordered algorithm addresses states by slot and needs a `system`; the unordered one is keyed by states and needs only their outgoing rates.

## Systems

The library never sees a state. A `system` answers `enter(walker, from, n)`, `discard(j)`, and optionally `expand(slot, visit)`; `admit(sn, entered)` appends what it hands back.

| system | built from | column of a new slot |
| --- | --- | --- |
| `ensemble` | a callback over the outgoing rates of a state | a scan over the states present |
| `reaction_ensemble` | a `reaction_model`: `reactions`, `propensity`, `product`, `reactant` | one propensity per reaction, from the predecessors |
| your own | `grown_state` by hand | yours |

## Layout

```
include/subsweep/
  types.hpp              options and diagnostics
  linear/                one R̄: factorization, reversible similarity, probe, Woodbury
  sweep/                 one sweep on slots: subnetwork, solution, shedding, reuse
  algorithm/             system, ensemble, reaction, ordered, unordered, reconstruct
examples/
  common/                the paper's models, the Laplacian problem, plotting
  *.cpp                  one routine each, with its own loop
benchmarks/              regime_scaling, computational_scaling, block_law_reuse
```

## Build

```bash
cmake -S . -B build -DSUBSWEEP_BUILD_EXAMPLES=ON
cmake --build build
ctest --test-dir build
```

Header-only on the adjacent numerics repository (`../numerics`).
Examples and benchmarks also use the adjacent markovkit repository (`../markovkit`).
