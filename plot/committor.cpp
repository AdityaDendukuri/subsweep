#include "io/json.hpp"
#include "plot/plot.hpp"
#include <iomanip>
#include <numerics.hpp>
#include <sstream>

using num::array;

namespace {

array<double> values(const num::io::json &data, const char *name) {
    return num::io::json_vector<double>(data.at(name));
}

std::string exponent_label(const std::string &name, double exponent) {
    std::ostringstream text;
    text << name << " (p=" << std::fixed << std::setprecision(2) << exponent << ')';
    return text.str();
}

void scaling_axis(const array<double> &states) {
    num::plt::xlim(0.9 * states.front(), 1.1 * states.back());
    if (states.back() <= 3000.0) {
        num::plt::xtics("('500' 500, '750' 750, '1k' 1000, '1.5k' 1500, '2k' 2000, '2.5k' 2500)");
    } else {
        num::plt::xtics(
            "('500' 500, '1k' 1000, '2k' 2000, '4k' 4000, '6k' 6000, '8k' 8000, '10k' 10000)");
    }
}

array<double> fixed_power_fit(const array<double> &x, const array<double> &y, double power) {
    const std::size_t first = x.size() / 2;
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = first; i < x.size(); ++i) {
        const double basis = std::pow(x[i], power);
        numerator += basis * y[i];
        denominator += basis * basis;
    }
    const double scale = numerator / denominator;
    array<double> fit(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        fit[i] = scale * std::pow(x[i], power);
    return fit;
}

void basin_panel(const num::io::json &data, const array<double> &log_times, int basin,
                 const char *label) {
    const auto &subsweep = data.at("basins").at(basin).at("subsweep");
    const auto &ssa = data.at("basins").at(basin).at("ssa");
    for (int component = 0; component < 5; ++component) {
        num::plt::plot(log_times, num::io::json_vector<double>(subsweep.at(component)),
                       basin == 0 ? "C" + std::to_string(component + 1) : "",
                       "lines lw 2 lc " + std::to_string(component + 1));
        num::plt::plot(log_times, num::io::json_vector<double>(ssa.at(component)), "",
                       "lines dt 2 lw 1.2 lc " + std::to_string(component + 1));
    }
    num::plt::panel_label(label);
    num::plt::title("Initial basin " + std::to_string(basin + 1));
    num::plt::xlabel("log_{10}(time)");
    if (basin == 0)
        num::plt::ylabel("Committor expectation");
    num::plt::xlim(-12.0, -5.0);
    num::plt::ylim(-0.02, 1.02);
    num::plt::square();
    if (basin == 0) {
        num::plt::legend("top right", 9);
        num::plt::legend_rows(2);
    }
}

} // namespace

int main() {
    auto trajectories = num::io::read_json("committor_trajectories.json");
    auto scaling = num::io::read_json("committor_cut_time_scaling.json");
    auto times = values(trajectories, "times");
    array<double> log_times(times.size());
    std::ranges::transform(times, log_times.begin(), [](double time) { return std::log10(time); });

    num::plt::subplot(2, 3);
    num::plt::figure(1650, 1050, 16);
    basin_panel(trajectories, log_times, 0, "(a)");
    num::plt::next();
    basin_panel(trajectories, log_times, 1, "(b)");
    num::plt::next();

    auto states = values(scaling, "states");
    auto dense_states = values(scaling, "dense_states");
    num::plt::plot(dense_states, values(scaling, "dense_rebuild_seconds"),
                   exponent_label("Dense", scaling.at("dense_rebuild_slope")),
                   "linespoints lw 3 pt 7 ps 1.2 lc rgb '#355f8a'");
    num::plt::errorbar(dense_states, values(scaling, "dense_rebuild_seconds"),
                       values(scaling, "dense_rebuild_error"), "",
                       "yerrorbars lw 1.2 pt 0 lc rgb '#355f8a'");
    num::plt::plot(dense_states,
                   fixed_power_fit(dense_states, values(scaling, "dense_rebuild_seconds"), 3.0),
                   "n^3 guide", "lines dt 3 lw 1.4 lc rgb '#777777'");

    num::plt::plot(dense_states, values(scaling, "woodbury_one_seconds"),
                   exponent_label("Woodbury 1", scaling.at("woodbury_one_slope")),
                   "linespoints dt 2 lw 2.5 pt 13 ps 1.0 lc rgb '#b47cc7'");
    num::plt::errorbar(dense_states, values(scaling, "woodbury_one_seconds"),
                       values(scaling, "woodbury_one_error"), "",
                       "yerrorbars lw 1.2 pt 0 lc rgb '#b47cc7'");
    num::plt::plot(dense_states,
                   fixed_power_fit(dense_states, values(scaling, "woodbury_one_seconds"), 2.0),
                   "n^2 guide", "lines dt 2 lw 1.4 lc rgb '#aaaaaa'");

    num::plt::plot(dense_states, values(scaling, "woodbury_walker_seconds"),
                   exponent_label("Woodbury " + std::to_string(scaling.value("walkers", 1)),
                                  scaling.at("woodbury_walker_slope")),
                   "linespoints lw 3 pt 11 ps 1.2 lc rgb '#7d3c98'");
    num::plt::errorbar(dense_states, values(scaling, "woodbury_walker_seconds"),
                       values(scaling, "woodbury_walker_error"), "",
                       "yerrorbars lw 1.2 pt 0 lc rgb '#7d3c98'");
    num::plt::plot(states, values(scaling, "sparse_serial_seconds"),
                   exponent_label("AC2 1t", scaling.at("sparse_serial_slope")),
                   "linespoints lw 3 pt 5 ps 1.3 lc rgb '#d45d3f'");
    num::plt::plot(
        states, values(scaling, "sparse_parallel_seconds"),
        exponent_label("AC2 " + std::to_string(scaling.at("parallel_threads").get<int>()) + "t",
                       scaling.at("sparse_parallel_slope")),
        "linespoints lw 3 pt 9 ps 1.2 lc rgb '#2a9d62'");
    num::plt::panel_label("(e)");
    num::plt::title("Cut-time scaling");
    num::plt::xlabel("Subnetwork states");
    num::plt::ylabel("Wall time (s)");
    num::plt::loglog();
    scaling_axis(states);
    num::plt::square();
    num::plt::legend("top left", 9);
    num::plt::legend_rows(4);
    num::plt::next();

    basin_panel(trajectories, log_times, 2, "(c)");
    num::plt::next();
    basin_panel(trajectories, log_times, 3, "(d)");
    num::plt::next();

    num::plt::plot(dense_states, values(scaling, "simulation_dense_rebuild_seconds"),
                   exponent_label("Dense", scaling.at("simulation_dense_rebuild_slope")),
                   "linespoints lw 3 pt 7 ps 1.2 lc rgb '#355f8a'");
    num::plt::plot(dense_states, values(scaling, "simulation_woodbury_one_seconds"),
                   exponent_label("Woodbury 1", scaling.at("simulation_woodbury_one_slope")),
                   "linespoints dt 2 lw 2.5 pt 13 ps 1.0 lc rgb '#b47cc7'");
    num::plt::plot(dense_states, values(scaling, "simulation_woodbury_walker_seconds"),
                   exponent_label("Woodbury " + std::to_string(scaling.value("walkers", 1)),
                                  scaling.at("simulation_woodbury_walker_slope")),
                   "linespoints lw 3 pt 11 ps 1.2 lc rgb '#7d3c98'");
    num::plt::plot(states, values(scaling, "simulation_sparse_serial_seconds"),
                   exponent_label("AC2 1t", scaling.at("simulation_sparse_serial_slope")),
                   "linespoints lw 3 pt 5 ps 1.3 lc rgb '#d45d3f'");
    num::plt::plot(
        states, values(scaling, "simulation_sparse_parallel_seconds"),
        exponent_label("AC2 " + std::to_string(scaling.at("parallel_threads").get<int>()) + "t",
                       scaling.at("simulation_sparse_parallel_slope")),
        "linespoints lw 3 pt 9 ps 1.2 lc rgb '#2a9d62'");
    num::plt::plot(
        dense_states,
        fixed_power_fit(dense_states, values(scaling, "simulation_dense_rebuild_seconds"), 3.0),
        "n^3 guide", "lines dt 3 lw 1.4 lc rgb '#777777'");
    num::plt::panel_label("(f)");
    num::plt::title("End-to-end incl. setup (" +
                    std::to_string(scaling.value("simulation_sweeps", 1)) + " sweeps)");
    num::plt::xlabel("Subnetwork states");
    num::plt::ylabel("Wall time (s)");
    num::plt::loglog();
    scaling_axis(states);
    num::plt::ylim(1e-2, 3.0);
    num::plt::square();
    num::plt::legend("top left", 9);
    num::plt::legend_rows(3);
    num::plt::savefig("committor_sparse_summary.png");
}
