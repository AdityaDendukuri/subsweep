# Paper benchmarks

Build the benchmark and validation executables from the repository root.

```sh
git submodule update --init ext/numerics ext/json
cmake -S . -B build -DSUBSWEEP_BUILD_BENCHMARKS=ON -DSUBSWEEP_BUILD_VALIDATION=ON
cmake --build build --parallel
```

The benchmarks and validation programs use the pinned JSON submodule. The programs in the cluster script accept a JSON configuration and write their results to the working directory. For example, run the Oregonator walker-count benchmark from the repository root.

```sh
./build/benchmarks/factor_sampling benchmarks/config_cluster.json
```

The DNA experiments use `laplacians/cs-medium.json`, the 10,250-state graph from System 2 of [Fornace and Lindsey](https://arxiv.org/abs/2506.22918). The `laplacian_file` setting is relative to the working directory unless it is an absolute path.

## Supplement and committor reconstruction

```sh
./build/benchmarks/computational_scaling
./build/benchmarks/block_distr_reuse
./build/benchmarks/committor_laplace
```

The first two programs write `computational_scaling.csv` and `block_distr_reuse.csv` for the supplementary factor-reuse figure. The last writes `committor_laplace.json` for the committor comparisons. It accepts a JSON configuration with an optional `committor_ssa_reference` path, which can point to the archived `data/subsweep-v3/run/7/committor_trajectories.json` in the paper repository.

## MAPK and phage lambda

Run from the repository root after building the benchmarks and validation targets.

```sh
./build/tests/validation/validate_acme_mapk 6 3
OMP_NUM_THREADS=8 ./build/tests/validation/validate_phage_lambda 80 38 1000 1.0 100000
mv phage_lambda_validation.json phage_lambda_published_validation.json
OMP_NUM_THREADS=8 ./build/tests/validation/validate_phage_lambda 80 38 1000 0.6 100000
mv phage_lambda_validation.json phage_lambda_intermediate_validation.json
OMP_NUM_THREADS=8 ./build/benchmarks/phage_lambda_efficiency benchmarks/config_phage_lambda.json
mv phage_lambda_efficiency.json phage_lambda_intermediate_ac2_efficiency.json
```

The MAPK validator writes `acme_mapk_validation.json`. The arguments `6 3` reproduce the archived 18,516-state truncation. Use `8 5` for the 144,650-state truncation described in the paper. The three phage JSON files are the inputs to the phage figure. See [plot/README.md](../plot/README.md) to render it from archived data.

## Perlmutter

From the repository root, with `VCPKG_ROOT` set and KLU installed for the selected vcpkg triplet, run the one-node job.

```sh
mkdir -p cluster-data/laplacians
cp laplacians/cs-medium.json cluster-data/laplacians/
sbatch benchmarks/perlmutter.sbatch
```

The job reads `benchmarks/config_cluster.json` and writes JSON results under `cluster-data/`.
