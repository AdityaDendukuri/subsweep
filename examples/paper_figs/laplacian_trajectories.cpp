#include "paper_figs/common/laplacian.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    laplacian_problem problem = load_laplacian("laplacians/cs-medium.json");
    constexpr idx samples = 1000, reference_samples = 5000, capacity = 60;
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

    num::plt::subplot(1, committor_count);
    num::plt::figure(2200, 470, 16);
    for (idx basin = 0; basin < committor_count; ++basin) {
        plot_curves(times, walker[basin], "lines lw 2", true);
        plot_curves(times, ssa[basin], "lines dt 2 lw 1.2", false);
        finish_panel(basin, committor_count);
        std::cout << "basin " << basin + 1
                  << " maximum discrepancy = " << maximum_discrepancy(walker[basin], ssa[basin])
                  << '\n';
    }
    num::plt::savefig("laplacian_trajectories.png");
}
