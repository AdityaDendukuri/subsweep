#include "paper_figs/common/laplacian.hpp"
#include <iostream>

using namespace subsweep;
using namespace subsweep::examples;

int main() {
    laplacian_problem problem = load_laplacian("laplacians/cs-medium.json");
    constexpr idx samples = 1000, capacity = 60, initial_basin = 0;
    num::vec<real> grid = num::logspace(-12.0, -5.0, 29);
    array<real> times(grid.begin(), grid.end());

    std::cerr << "starting FSP\n";
    curves exact = fsp_committor_means(problem, problem.starts[initial_basin], times);
    std::cerr << "finished FSP\n";
    curves triangular = conditional_mean_committor_means(
        problem, problem.starts[initial_basin], times, samples, 20000, capacity,
        boundary_sampling::standard);
    curves factors = conditional_mean_committor_means(
        problem, problem.starts[initial_basin], times, samples, 30000, capacity,
        boundary_sampling::lu);

    array<real> log_times(times.size());
    std::ranges::transform(times, log_times.begin(), [](real time) { return std::log10(time); });

    constexpr std::array<idx, 3> components{0, 2, 4};
    num::plt::subplot(1, components.size());
    num::plt::subplot_spacing(0.12);
    num::plt::figure(1320, 430, 18);
    for (idx panel = 0; panel < components.size(); ++panel) {
        idx j = components[panel];
        num::plt::plot(log_times, exact[j], "FSP", "lines lw 3 lc rgb '#263238'");
        num::plt::plot(log_times, triangular[j], "Triangular solves",
                       "linespoints lw 2 pt 7 ps 0.65 lc rgb '#2a9d8f'");
        num::plt::plot(log_times, factors[j], "LU sampling",
                       "linespoints lw 2 pt 5 ps 0.65 lc rgb '#e76f51'");
        num::plt::panel_label(std::string("(") + static_cast<char>('a' + panel) + ")");
        num::plt::title("Committor C" + std::to_string(j + 1));
        num::plt::xlabel("log_{10}(time)");
        if (panel == 0)
            num::plt::ylabel("Committor expectation");
        num::plt::xlim(-12.0, -5.0);
        num::plt::ylim(-0.02, 1.02);
        if (panel == 0)
            num::plt::legend("top right", 12);
        if (panel + 1 < components.size())
            num::plt::next();
    }
    num::plt::savefig("committor_factor_validation.png");

    std::cout << "triangular maximum error = " << maximum_discrepancy(triangular, exact) << '\n'
              << "LU maximum error = " << maximum_discrepancy(factors, exact) << '\n';
}
