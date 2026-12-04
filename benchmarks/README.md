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

## Perlmutter

From the repository root, with `VCPKG_ROOT` set and KLU installed for the selected vcpkg triplet, run the one-node job.

```sh
mkdir -p cluster-data/laplacians
cp laplacians/cs-medium.json cluster-data/laplacians/
sbatch benchmarks/perlmutter.sbatch
```

The job reads `benchmarks/config_cluster.json` and writes JSON results under `cluster-data/`.
