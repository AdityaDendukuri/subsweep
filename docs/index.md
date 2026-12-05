---
hide:
  - navigation
  - toc
---

# Library index

[`<subsweep.hpp>`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep.hpp) · `subsweep` · [README](https://github.com/AdityaDendukuri/subsweep#readme)

## API

| Symbol | Signature or members |
| --- | --- |
| [`state<N>`, `reaction<N>`, `reaction_network<N, LevelFn>`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/cme/reaction_network.hpp) | Integer state, reaction, and rate oracle |
| [`subnetwork<State>`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/subnetwork.hpp) | `states()`, `matrix()`, `total_rates()`, `exit_rates()` |
| [`sweep_settings`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweep.hpp) | `capacity`, `regime`, `sampling`, `shedding`, `seed` |
| [`regime`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweep.hpp) | `automatic`, `dense`, `block`, `block_cholesky`, `sparse` |
| [`subsweep_walkers`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/walkers.hpp) | `(rates, initial, walkers, final_time, settings = {}) → walker_sweep_result<State>` |
| [`subsweep_population`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/population.hpp) | `(rates, initial, sweeps, settings = {}) → population_sweep_result<State>` |
| `reconstruct_density` ([walker](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/walkers.hpp), [population](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/population.hpp)) | `(sequence, nodes, normalize = true) → distribution<State>` |

## Operations

\(D\): active subnetwork · \(R\): rate matrix restricted to \(D\) · \(Z=R^{-1}\) · \(\rho\): entrance distribution

| Symbol | Formula or operation | Paper |
| --- | --- | --- |
| [`occupation_times`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/first_exit.hpp) | \(R^{\mathsf T}u=\rho\) | §2.1 |
| [`last_interior_distr`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/first_exit.hpp) | \(\Pr(X_{\tau^-}=j)=u_j(R\mathbf 1)_j\) | §2.1 |
| [`boundary_distr`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/first_exit.hpp) | \(-\mathcal R_{D,D^c}^{\mathsf T}u\) | §2.1 |
| [`conditional_expected_sweep_duration`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/first_exit.hpp) | \(\mathbb E[\tau\mid X_0=i,X_{\tau^-}=j]=(Z^2)_{ij}/Z_{ij}\) | §2.2 |
| [`factor_sampler`, `sample_boundary_counts`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/sweeping/lu_chain.hpp) | Upper pass → lower pass → exterior jump | §§2.3, 3.1 |
| [`exact_cut_time_scores`, `approximate_cut_time_scores`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/subnetwork/residence_time_loss.hpp) | Residence-time loss \(u_j(Z\mathbf 1)_j/Z_{jj}\) | §3.2 |
| [`inverse_laplace`](https://github.com/AdityaDendukuri/subsweep/blob/main/include/subsweep/laplace/reconstruction.hpp) | Local resolvents \((sI+R^{\mathsf T})^{-1}\) and contour quadrature | §3.3 |
