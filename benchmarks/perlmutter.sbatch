#!/bin/bash
#SBATCH --job-name=subsweep-data
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=08:00:00

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Running with $OMP_NUM_THREADS OpenMP threads"

cmake -S . -B build-cluster -G Ninja \
  -DSUBSWEEP_BUILD_BENCHMARKS=ON \
  -DSUBSWEEP_BUILD_VALIDATION=ON \
  -DBUILD_TESTING=ON \
  -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build build-cluster -j "$SLURM_CPUS_PER_TASK"

mkdir -p cluster-data
cd cluster-data
config=../benchmarks/config_cluster.json

../build-cluster/tests/validation/validate_michaelis_menten "$config"
../build-cluster/benchmarks/enzyme_rate_scaling "$config"
../build-cluster/benchmarks/michaelis_menten_population_scaling "$config"
../build-cluster/tests/validation/validate_oregonator "$config"
OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" \
  ../build-cluster/benchmarks/resolvent_sampling "$config"
OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" \
  ../build-cluster/benchmarks/factor_sampling "$config"
OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" \
  ../build-cluster/benchmarks/factorization_scaling "$config"
../build-cluster/tests/validation/validate_committor "$config"
../build-cluster/benchmarks/cut_time_scaling "$config"
../build-cluster/benchmarks/committor_parallelism "$config"
