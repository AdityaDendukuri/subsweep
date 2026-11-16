#include "paper_figs/common/laplacian.hpp"
#include <iostream>
#include <string>

using namespace subsweep;
using namespace subsweep::examples;

int main(int argc, char **argv) {
    laplacian_problem problem = load_laplacian("laplacians/cs-medium.json");
    int subnetworks = argc > 1 ? std::stoi(argv[1]) : 64;
    idx capacity = argc > 2 ? std::stoul(argv[2]) : 4000;
    constexpr idx displayed_basins = 4, reference_samples = 5000;
    num::vec<real> grid = num::logspace(-12.0, -5.0, 29);
    array<real> times(grid.begin(), grid.end());

    sweep_settings density_settings{.capacity = capacity,
                                    .regime = regime::sparse,
                                    .walkers = capacity,
                                    .negligible_mass = 1e-6};

    std::array<curves, displayed_basins> population, ssa;
#pragma omp parallel for schedule(dynamic)
    for (idx basin = 0; basin < displayed_basins; ++basin) {
        auto density = density_settings;
        density.seed = 100 + static_cast<unsigned>(basin);
        population[basin] =
            population_committor_means(problem, problem.starts[basin], times, subnetworks, density);
        ssa[basin] = ssa_committor_means(problem, problem.starts[basin], times, reference_samples,
                                         10000 + static_cast<unsigned>(basin));
    }

    num::plt::subplot(2, 2);
    num::plt::subplot_spacing(0.04);
    num::plt::figure(650, 650, 13);
    for (idx basin = 0; basin < displayed_basins; ++basin) {
        plot_curves(times, population[basin], "lines lw 2.5", true);
        plot_curves(times, ssa[basin], "points pt 7 ps 0.4", false);
        finish_panel(basin, displayed_basins, basin, false);
    }
    num::plt::savefig("committor_grid.png");

    real worst = 0.0;
    for (idx basin = 0; basin < displayed_basins; ++basin)
        worst = std::max(worst, maximum_discrepancy(population[basin], ssa[basin]));
    std::cout << "maximum discrepancy against SSA = " << worst << '\n';
}
