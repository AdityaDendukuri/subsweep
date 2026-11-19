#pragma once

#include "core/policy.hpp"
#include "io/json.hpp"
#include <cstdlib>
#include <string>
#include <thread>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace subsweep::benchmarks {

inline std::string environment(const char *name) {
    const char *value = std::getenv(name);
    return value ? value : "unset";
}

inline std::string compiler() {
#if defined(__clang__)
    return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("gcc ") + __VERSION__;
#else
    return "unknown";
#endif
}

inline num::io::json metadata() {
#if defined(_OPENMP)
    const int openmp_threads = omp_get_max_threads();
#else
    const int openmp_threads = 1;
#endif
    return {{"compiler", compiler()},
            {"hardware_threads", std::thread::hardware_concurrency()},
            {"openmp_available", num::has_omp},
            {"openmp_max_threads", openmp_threads},
            {"blas_available", num::has_blas},
            {"lapack_available", num::has_lapack},
            {"OMP_NUM_THREADS", environment("OMP_NUM_THREADS")},
            {"OMP_PROC_BIND", environment("OMP_PROC_BIND")},
            {"OMP_PLACES", environment("OMP_PLACES")},
            {"OPENBLAS_NUM_THREADS", environment("OPENBLAS_NUM_THREADS")},
            {"MKL_NUM_THREADS", environment("MKL_NUM_THREADS")}};
}

} // namespace subsweep::benchmarks
