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

std::string slope_label(const std::string &name, double slope) {
    std::ostringstream text;
    text << name << ", n^{" << std::fixed << std::setprecision(2) << slope << '}';
    return text.str();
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
    auto parallel = num::io::read_json("committor_parallel_runtime.json");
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
    num::plt::plot(values(scaling, "dense_states"), values(scaling, "dense_seconds"),
                   slope_label("Dense rebuild", scaling.at("dense_slope")),
                   "linespoints lw 3 pt 7 ps 1.2 lc rgb '#355f8a'");
    const std::string update_label =
        "Dense update, " + std::to_string(scaling.value("walkers", 1)) + " entrances";
    num::plt::plot(values(scaling, "dense_states"), values(scaling, "dense_update_seconds"),
                   slope_label(update_label, scaling.at("dense_update_slope")),
                   "linespoints lw 3 pt 11 ps 1.2 lc rgb '#8c4f9e'");
    num::plt::plot(states, values(scaling, "sparse_serial_seconds"),
                   slope_label("Sparse AC2, 1 thread", scaling.at("sparse_serial_slope")),
                   "linespoints lw 3 pt 5 ps 1.3 lc rgb '#d45d3f'");
    num::plt::plot(states, values(scaling, "sparse_parallel_seconds"),
                   slope_label("Sparse AC2, " +
                                   std::to_string(scaling.at("parallel_threads").get<int>()) +
                                   " threads",
                               scaling.at("sparse_parallel_slope")),
                   "linespoints lw 3 pt 9 ps 1.2 lc rgb '#2a9d62'");
    num::plt::panel_label("(e)");
    num::plt::title("Subnetwork scaling");
    num::plt::xlabel("Subnetwork states");
    num::plt::ylabel("Wall time (s)");
    num::plt::loglog();
    num::plt::xtics("('500' 500, '1k' 1000, '2k' 2000, '4k' 4000, '6k' 6000, '8k' 8000, '10k' 10000)");
    num::plt::square();
    num::plt::legend("top left", 10);
    num::plt::next();

    basin_panel(trajectories, log_times, 2, "(c)");
    num::plt::next();
    basin_panel(trajectories, log_times, 3, "(d)");
    num::plt::next();

    auto threads = values(parallel, "threads");
    num::plt::plot(threads, values(parallel, "probe_seconds"), "Lanczos probes",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(threads, values(parallel, "talbot_seconds"), "Talbot time grid",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::panel_label("(f)");
    num::plt::title("Parallel wall time");
    num::plt::xlabel("Threads");
    num::plt::ylabel("Time (s)");
    num::plt::loglog();
    num::plt::xtics("('1' 1, '2' 2, '4' 4, '8' 8, '16' 16, '32' 32, '64' 64, '128' 128)");
    num::plt::square();
    num::plt::legend("top right", 11);
    num::plt::savefig("committor_sparse_summary.png");
}
