#include "io/json.hpp"
#include "plot/plot.hpp"
#include <algorithm>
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
    auto resolvent = num::io::read_json("resolvent_sampling.json");
    auto sampling = num::io::read_json("factor_sampling.json");
    auto regimes = num::io::read_json("factorization_scaling.json");
    auto times = values(trajectories, "times");
    const char *names[] = {"X", "Y", "Z"};

    num::plt::subplot(4, 60);
    num::plt::figure(1500, 900, 15);
    for (int species = 0; species < 3; ++species) {
        num::plt::subplot_position(0, 20 * species, 2, 20);
        const auto &subsweep = trajectories.at("species").at(species).at("subsweep");
        const auto &ssa = trajectories.at("species").at(species).at("ssa");
        band(times, subsweep, "#1f77b4");
        band(times, ssa, "#ff7f0e");
        num::plt::plot(times, values(subsweep, "mean"), species == 0 ? "Subsweep" : "",
                       "lines lw 3 lc rgb '#1f77b4'");
        num::plt::plot(times, values(ssa, "mean"), species == 0 ? "SSA" : "",
                       "lines lw 3 lc rgb '#ff7f0e'");
        num::plt::panel_label(std::string("(") + char('a' + species) + ")");
        num::plt::title(species == 0 ? "Correctness: X" : names[species]);
        num::plt::xlabel("Time");
        num::plt::ylabel("Molecule count");
        num::plt::xlim(times.front(), times.back());
        if (species == 0)
            num::plt::legend("top right", 13);
        num::plt::next();
    }

    auto walkers = values(sampling, "walkers");
    auto shared_per_walker = values(sampling, "shared_end_to_end_seconds_per_walker");
    array<double> ideal_per_walker;
    for (num::idx i = 0; i < walkers.size(); ++i) {
        ideal_per_walker.push_back(shared_per_walker.front() / walkers[i]);
    }
    num::plt::subplot_position(2, 0, 2, 20);
    num::plt::plot(walkers, shared_per_walker, "Subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::plot(walkers, ideal_per_walker, "Ideal inverse scaling",
                   "lines dt 2 lw 1.5 lc rgb '#6b7785'");
    num::plt::panel_label("(d)");
    num::plt::title("Runtime versus walker count");
    num::plt::xlabel("Walkers");
    num::plt::ylabel("Time per walker (s)");
    num::plt::loglog();
    num::plt::legend("top right", 11);
    num::plt::next();

    auto entrances = values(resolvent, "entrance_states");
    auto direct = values(resolvent, "direct_milliseconds");
    if (resolvent.contains("direct_blas_milliseconds") &&
        !resolvent["direct_blas_milliseconds"].empty()) {
        auto external = values(resolvent, "direct_blas_milliseconds");
        for (num::idx i = 0; i < direct.size(); ++i)
            direct[i] = std::min(direct[i], external[i]);
    }
    num::plt::subplot_position(2, 21, 1, 18);
    num::plt::plot(entrances, values(resolvent, "sampling_milliseconds"), "Resolvent sampling",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#2474b5'");
    num::plt::plot(entrances, direct, "Direct resolvent",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#e36a2e'");
    num::plt::panel_label("(e)");
    num::plt::title("Fixed-sample resolvent runtime");
    num::plt::ylabel("Complete time (ms)");
    num::plt::xlim(0.0, 1.04 * entrances.back());
    num::plt::legend("top left", 10);
    num::plt::next();

    num::plt::subplot_position(3, 21, 1, 18);
    num::plt::errorbar(entrances, values(resolvent, "mean_relative_error"),
                       values(resolvent, "relative_error_ci"), "",
                       "yerrorbars lw 1.8 pt 5 ps 0.9 lc rgb '#2474b5'");
    num::plt::title("Transform error");
    num::plt::xlabel("Distinct entrances (fixed subnetwork)");
    num::plt::ylabel("Mean relative error");
    num::plt::xlim(0.0, 1.04 * entrances.back());
    num::plt::ylim(0.0, 0.00065);
    num::plt::ytics("('0' 0, '1e-4' 0.0001, '2e-4' 0.0002, '3e-4' 0.0003, "
                    "'4e-4' 0.0004, '5e-4' 0.0005, '6e-4' 0.0006)");
    num::plt::next();

    auto regime_states = values(regimes, "states");
    auto dense_seconds = values(regimes, "dense_seconds");
    auto block_seconds = values(regimes, "block_seconds");
    num::plt::subplot_position(2, 40, 2, 20);
    num::plt::plot(regime_states, dense_seconds, "Dense LU",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(regime_states, block_seconds, "Block-tridiagonal LU",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    if (regimes.contains("lapack_seconds") && !regimes["lapack_seconds"].empty())
        num::plt::plot(regime_states, values(regimes, "lapack_seconds"), "Pivoted LAPACK LU",
                       "linespoints lw 2 pt 9 ps 1.0 lc rgb '#6b7280'");
    array<double> cubic_guide, quadratic_guide;
    for (double n : regime_states) {
        double ratio = n / regime_states.back();
        cubic_guide.push_back(dense_seconds.back() * ratio * ratio * ratio);
        quadratic_guide.push_back(block_seconds.back() * ratio * ratio);
    }
    num::plt::plot(regime_states, cubic_guide, "n^3 reference",
                   "lines dt 2 lw 1.5 lc rgb '#355f8a'");
    num::plt::plot(regime_states, quadratic_guide, "n^2 reference",
                   "lines dt 2 lw 1.5 lc rgb '#d45d3f'");
    num::plt::panel_label("(f)");
    num::plt::title("Structured factorization");
    num::plt::xlabel("Subnetwork states");
    num::plt::ylabel("Time (s)");
    num::plt::loglog();
    num::plt::xtics("('100' 100, '1000' 1000, '4000' 4000)");
    num::plt::legend("top left", 11);
    num::plt::savefig("oregonator_summary.png");
}
