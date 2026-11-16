#include "io/json.hpp"
#include "plot/plot.hpp"
#include <numerics.hpp>

using num::array;

namespace {

array<double> values(const num::io::json &data, const char *name) {
    return num::io::json_vector<double>(data.at(name));
}

void band(const array<double> &x, const num::io::json &summary, const char *color) {
    auto lower = values(summary, "lower");
    auto upper = values(summary, "upper");
    num::series polygon;
    for (num::idx i = 0; i < x.size(); ++i)
        polygon.emplace_back(x[i], upper[i]);
    for (num::idx i = x.size(); i-- > 0;)
        polygon.emplace_back(x[i], lower[i]);
    num::plt::plot(polygon, std::string{},
                   std::string("filledcurves closed fs transparent solid 0.16 "
                               "noborder lc rgb '") +
                       color + "'");
}

} // namespace

int main() {
    auto trajectories = num::io::read_json("oregonator_trajectories.json");
    auto crossover = num::io::read_json("factor_laplace_crossover.json");
    auto sampling = num::io::read_json("factor_sampling.json");
    auto times = values(trajectories, "times");
    const char *names[] = {"X", "Y", "Z"};

    num::plt::subplot(2, 3);
    num::plt::subplot_spacing(0.11);
    num::plt::figure(1320, 760, 16);
    for (int species = 0; species < 3; ++species) {
        const auto &subsweep = trajectories.at("species").at(species).at("subsweep");
        const auto &ssa = trajectories.at("species").at(species).at("ssa");
        band(times, subsweep, "#1f77b4");
        band(times, ssa, "#ff7f0e");
        num::plt::plot(times, values(subsweep, "mean"), species == 0 ? "Subsweep" : "",
                       "lines lw 3 lc rgb '#1f77b4'");
        num::plt::plot(times, values(ssa, "mean"), species == 0 ? "SSA" : "",
                       "lines lw 3 lc rgb '#ff7f0e'");
        num::plt::panel_label(std::string("(") + char('a' + species) + ")");
        num::plt::title(names[species]);
        num::plt::xlabel("Time");
        num::plt::ylabel("Molecule count");
        num::plt::xlim(times.front(), times.back());
        if (species == 0)
            num::plt::legend("top right", 13);
        num::plt::next();
    }

    auto entrances = values(crossover, "entrance_states");
    num::plt::plot(entrances, values(crossover, "lu_milliseconds"), "LU shifted sampling",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#2474b5'");
    num::plt::plot(entrances, values(crossover, "resolvent_milliseconds"), "Standard resolvent",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#e36a2e'");
    num::plt::panel_label("(d)");
    num::plt::title("Runtime");
    num::plt::xlabel("Distinct entrance states");
    num::plt::ylabel("Complete time (ms)");
    num::plt::xlim(0.0, 1.04 * entrances.back());
    num::plt::legend("top left", 12);
    num::plt::next();

    num::plt::errorbar(entrances, values(crossover, "mean_relative_error"),
                       values(crossover, "relative_error_ci"), "",
                       "yerrorbars lw 1.8 pt 5 ps 0.9 lc rgb '#2474b5'");
    num::plt::panel_label("(e)");
    num::plt::title("Accuracy");
    num::plt::xlabel("Distinct entrance states");
    num::plt::ylabel("Mean relative transform error (%)");
    num::plt::xlim(0.0, 1.04 * entrances.back());
    num::plt::ylim(0.0, 0.09);
    num::plt::next();

    auto threads = values(sampling, "threads");
    num::plt::plot(threads, threads, "Ideal", "lines dt 2 lw 2 lc rgb '#6c757d'");
    num::plt::plot(threads, values(sampling, "factor_speedup"), "Dense LU factorization",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(threads, values(sampling, "solve_speedup"), "Batched entrance solves",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::panel_label("(f)");
    num::plt::title("Dense parallel speedup");
    num::plt::xlabel("Threads");
    num::plt::ylabel("Speedup");
    num::plt::square();
    num::plt::legend("top left", 11);
    num::plt::savefig("oregonator_summary.png");

    auto sampling_entrances = values(sampling, "entrance_states");
    num::plt::subplot(1, 2);
    num::plt::figure(1120, 500, 18);
    num::plt::plot(sampling_entrances, values(sampling, "standard_seconds"), "Standard subsweep",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(sampling_entrances, values(sampling, "lu_seconds"), "LU subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::title("Post-factor work");
    num::plt::xlabel("Distinct entrance states");
    num::plt::ylabel("Time for 10^6 trajectories (s)");
    num::plt::legend("top left", 13);
    num::plt::next();
    num::plt::plot(sampling_entrances, values(sampling, "standard_complete_seconds"),
                   "Standard subsweep", "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(sampling_entrances, values(sampling, "lu_complete_seconds"), "LU subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::title("Complete sweep");
    num::plt::xlabel("Distinct entrance states");
    num::plt::ylabel("Subnetwork + factor + sample (s)");
    num::plt::legend("top left", 13);
    num::plt::savefig("factor_population_scaling.png");
}
