#include "io/json.hpp"
#include "plot/plot.hpp"
#include <algorithm>
#include <numerics.hpp>

using num::array;

namespace {

array<double> values(const num::io::json &data, const char *name) {
    return num::io::json_vector<double>(data.at(name));
}

} // namespace

int main() {
    auto data = num::io::read_json("factor_sampling.json");
    auto entrances = values(data, "entrance_states");
    auto standard = values(data, "standard_seconds");
    auto standard_complete = values(data, "standard_complete_seconds");
    if (data.contains("external_blas_seconds") && !data["external_blas_seconds"].empty()) {
        auto external = values(data, "external_blas_seconds");
        for (num::idx i = 0; i < standard.size(); ++i) {
            const double shared = standard_complete[i] - standard[i];
            standard[i] = std::min(standard[i], external[i]);
            standard_complete[i] = shared + standard[i];
        }
    }

    num::plt::subplot(1, 3);
    num::plt::subplot_spacing(0.12);
    num::plt::figure(1480, 470, 16);
    num::plt::plot(entrances, standard, "Standard subsweep",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(entrances, values(data, "lu_seconds"), "LU subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::panel_label("(a)");
    num::plt::title("Post-factor work");
    num::plt::xlabel("Distinct entrances (fixed subnetwork)");
    num::plt::ylabel("Time for 10^6 trajectories (s)");
    num::plt::legend("top left", 12);
    num::plt::next();

    num::plt::plot(entrances, standard_complete, "Standard subsweep",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#355f8a'");
    num::plt::plot(entrances, values(data, "lu_complete_seconds"), "LU subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::panel_label("(b)");
    num::plt::title("Complete sweep");
    num::plt::xlabel("Distinct entrances (fixed subnetwork)");
    num::plt::ylabel("Subnetwork + factor + sample (s)");
    num::plt::legend("top left", 12);
    num::plt::next();

    auto walkers = values(data, "walkers");
    auto shared_per_walker = values(data, "shared_end_to_end_seconds_per_walker");
    array<double> ideal_per_walker;
    for (num::idx i = 0; i < walkers.size(); ++i) {
        ideal_per_walker.push_back(shared_per_walker.front() / walkers[i]);
    }
    num::plt::plot(walkers, shared_per_walker, "Subsweep",
                   "linespoints lw 3 pt 5 ps 1.2 lc rgb '#d45d3f'");
    num::plt::plot(walkers, ideal_per_walker, "Ideal inverse scaling",
                   "lines dt 2 lw 1.5 lc rgb '#6b7785'");
    num::plt::panel_label("(c)");
    num::plt::title("Runtime versus walker count");
    num::plt::xlabel("Walkers");
    num::plt::ylabel("Time per walker (s)");
    num::plt::loglog();
    num::plt::legend("top right", 12);
    num::plt::savefig("factor_population_scaling.png");
}
