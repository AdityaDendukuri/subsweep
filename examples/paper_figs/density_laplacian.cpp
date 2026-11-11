#include "paper_figs/common/laplacian.hpp"
#include <fstream>
#include <iostream>
#include <string>

using namespace subsweep;
using namespace subsweep::examples;

int main(int argc, char **argv) {
    laplacian_problem problem = load_laplacian("laplacians/cs-medium.json");
    int subnetworks = argc > 1 ? std::stoi(argv[1]) : 64;
    idx capacity = argc > 2 ? std::stoul(argv[2]) : 4000;
    idx walkers = argc > 3 ? std::stoul(argv[3]) : 1000;
    constexpr idx reference_samples = 5000, walker_capacity = 60;
    num::vec<real> grid = num::logspace(-12.0, -5.0, 29);
    array<real> times(grid.begin(), grid.end());

    sweep_settings density_settings{.capacity = capacity,
                                    .regime = regime::sparse,
                                    .walkers = capacity,
                                    .negligible_mass = 1e-6};

    std::array<curves, committor_count> population, walker, ssa;
#pragma omp parallel for schedule(dynamic)
    for (idx basin = 0; basin < committor_count; ++basin) {
        auto density = density_settings;
        density.seed = 100 + static_cast<unsigned>(basin);
        population[basin] =
            population_committor_means(problem, problem.starts[basin], times, subnetworks, density);
        ssa[basin] = ssa_committor_means(problem, problem.starts[basin], times, reference_samples,
                                         10000 + static_cast<unsigned>(basin));
        walker[basin] =
            walker_committor_means(problem, problem.starts[basin], times, walkers,
                                   20000 + static_cast<unsigned>(basin), walker_capacity);
    }

    real ordered_worst = 0.0, unordered_worst = 0.0;
    for (idx basin = 0; basin < committor_count; ++basin) {
        ordered_worst = std::max(ordered_worst, maximum_discrepancy(walker[basin], ssa[basin]));
        unordered_worst =
            std::max(unordered_worst, maximum_discrepancy(population[basin], ssa[basin]));
    }

    auto error_by_time = [&](const curves &estimate, const curves &reference) {
        array<real> error(times.size(), 1e-14);
        for (idx k = 0; k < times.size(); ++k) {
            for (idx committor = 0; committor < committor_count; ++committor) {
                error[k] = std::max(error[k],
                                    std::abs(estimate[committor][k] - reference[committor][k]));
            }
        }
        return error;
    };

    auto plot_basin_set = [&](const auto &basins, const std::string &output, int width,
                              int font_size) {
        num::plt::subplot(1, static_cast<int>(basins.size()));
        num::plt::figure(width, 440, font_size);
        for (idx panel = 0; panel < basins.size(); ++panel) {
            idx basin = basins[panel];
            plot_curves(times, ssa[basin], "lines dt 2 lw 1.2", false);
            plot_curves(times, population[basin], "linespoints pt 7 ps 0.45 lw 3", true);
            plot_curves(times, walker[basin], "linespoints dt 3 pt 5 ps 0.35 lw 1.8", false);
            finish_panel(panel, basins.size(), basin);
        }
        num::plt::savefig(output);
    };
    plot_basin_set(std::array<idx, 5>{0, 1, 2, 3, 4}, "committor_comparison.png", 2400, 16);

    num::plt::subplot(1, 2);
    num::plt::subplot_spacing(0.14);
    num::plt::figure(1200, 480, 18);
    plot_curves(times, ssa[0], "lines dt 2 lw 1.2", false);
    plot_curves(times, population[0], "linespoints pt 7 ps 0.45 lw 3", true);
    plot_curves(times, walker[0], "linespoints dt 3 pt 5 ps 0.35 lw 1.8", false);
    finish_panel(0, 2, 0);

    array<real> log_times(times.size());
    std::ranges::transform(times, log_times.begin(), [](real time) { return std::log10(time); });
    num::plt::plot(log_times, error_by_time(population[0], ssa[0]), "Laplace reconstruction",
                   "linespoints pt 7 ps 0.65 lw 2.5 lc rgb '#355f8a'");
    num::plt::plot(log_times, error_by_time(walker[0], ssa[0]), "Conditional-mean trajectories",
                   "linespoints dt 2 pt 5 ps 0.65 lw 2.5 lc rgb '#d45d3f'");
    num::plt::panel_label("(b)");
    num::plt::title("Error against SSA");
    num::plt::xlabel("log_{10}(time)");
    num::plt::ylabel("Maximum committor error");
    num::plt::xlim(-12.0, -5.0);
    num::plt::semilogy();
    num::plt::legend("top right", 13);
    num::plt::savefig("committor_representative.png");

    std::ofstream summary("laplacian_accuracy.csv");
    summary << "comparison,samples,max_abs_difference\n"
            << "walker," << walkers << ',' << ordered_worst << '\n'
            << "population,1," << unordered_worst << '\n';
    std::cout << "walker: max = " << ordered_worst << ", population: max = " << unordered_worst
              << '\n';
}
