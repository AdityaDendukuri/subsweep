#include "io/json.hpp"
#include "paper_figs/common/laplacian.hpp"
#include <stdexcept>

using namespace subsweep;
using namespace subsweep::examples;

int main(int argc, char **argv) {
    const auto config = argc > 1 ? num::io::read_json(argv[1]) : num::io::json::object();
    laplacian_problem problem =
        load_laplacian(config.value("laplacian_file", "laplacians/cs-medium.json"));
    const idx samples = config.value("trajectories", 1000);
    const idx reference_samples = 5 * samples;
    constexpr idx capacity = 60;
    num::vec<real> grid = num::logspace(-12.0, -5.0, 29);
    array<real> times(grid.begin(), grid.end());
    std::array<curves, committor_count> walker, ssa;
#pragma omp parallel for schedule(dynamic)
    for (idx basin = 0; basin < committor_count; ++basin) {
        walker[basin] = walker_committor_means(problem, problem.starts[basin], times, samples,
                                               20000 + static_cast<unsigned>(basin), capacity);
        ssa[basin] = ssa_committor_means(problem, problem.starts[basin], times, reference_samples,
                                         30000 + static_cast<unsigned>(basin));
    }

    num::io::json data;
    data["times"] = times;
    real maximum_error = 0.0;
    for (idx basin = 0; basin < committor_count; ++basin) {
        maximum_error = std::max(maximum_error, maximum_discrepancy(walker[basin], ssa[basin]));
        data["basins"][basin]["subsweep"] = walker[basin];
        data["basins"][basin]["ssa"] = ssa[basin];
    }
    data["maximum_absolute_error"] = maximum_error;
    num::io::write_json(data, "committor_trajectories.json");
    if (maximum_error > 0.08)
        throw std::runtime_error("committor error exceeds 0.08");
}
