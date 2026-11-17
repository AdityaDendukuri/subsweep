#include "io/json.hpp"
#include "plot/plot.hpp"
#include <numerics.hpp>

using num::array;

namespace {

struct points {
    array<double> x, y;
};

points read_points(const num::io::json &values) {
    points result;
    for (const auto &value : values) {
        result.x.push_back(value.at(0).get<double>());
        result.y.push_back(value.at(1).get<double>());
    }
    return result;
}

void marginal(const num::io::json &data, int species, const char *label) {
    static const char *names[] = {"S", "E", "C", "P"};
    points fsp = read_points(data.at("marginals").at("fsp").at(species));
    points sweep = read_points(data.at("marginals").at("subsweep").at(species));
    num::plt::plot(fsp.x, fsp.y, species == 0 ? "FSP" : "",
                   "linespoints pt 7 ps 0.8 lw 2.5 lc rgb '#355f8a'");
    num::plt::plot(sweep.x, sweep.y, species == 0 ? "Subsweep" : "",
                   "linespoints dt 2 pt 13 ps 1.0 lw 2 lc rgb '#d45d3f'");
    num::plt::panel_label(label);
    num::plt::title(names[species]);
    num::plt::xlabel("Molecule count");
    if (species == 0 || species == 2) {
        num::plt::ylabel("Probability");
    }
    if (species == 0) {
        num::plt::legend("top left", 10);
    }
    num::plt::square();
    num::plt::xlim(std::min(fsp.x.front(), sweep.x.front()) - 0.5,
                   std::max(fsp.x.back(), sweep.x.back()) + 0.5);
}

} // namespace

int main() {
    auto data = num::io::read_json("michaelis_menten_validation.json");
    auto scaling = num::io::read_json("michaelis_menten_population_scaling.json");
    auto rates = num::io::read_json("michaelis_menten_rate_scaling.json");
    auto population = num::io::json_vector<double>(scaling.at("population"));
    auto fsp_seconds = num::io::json_vector<double>(scaling.at("fsp_seconds"));
    auto sweep_seconds = num::io::json_vector<double>(scaling.at("subsweep_seconds"));
    auto rate_multiplier = num::io::json_vector<double>(rates.at("rate_multiplier"));

    num::plt::subplot(2, 6);
    num::plt::figure(1650, 590, 13);
    num::plt::subplot_position(0, 0);
    marginal(data, 0, "(a)");
    num::plt::next();
    num::plt::subplot_position(0, 1);
    marginal(data, 1, "(b)");
    num::plt::next();

    num::plt::subplot_position(1, 0);
    marginal(data, 2, "(c)");
    num::plt::next();
    num::plt::subplot_position(1, 1);
    marginal(data, 3, "(d)");
    num::plt::next();

    num::plt::subplot_position(0, 2, 2, 2);
    num::plt::plot(rate_multiplier, num::io::json_vector<double>(rates.at("ssa_seconds")), "SSA",
                   "linespoints lw 3 pt 7 ps 1.1 lc rgb '#6c757d'");
    num::plt::plot(rate_multiplier, num::io::json_vector<double>(rates.at("fsp_seconds")), "FSP",
                   "linespoints lw 3 pt 9 ps 1.1 lc rgb '#d45d3f'");
    num::plt::plot(rate_multiplier, num::io::json_vector<double>(rates.at("subsweep_seconds")),
                   "Subsweep", "linespoints lw 3 pt 5 ps 1.2 lc rgb '#355f8a'");
    num::plt::panel_label("(e)");
    num::plt::title("Reaction-rate scaling");
    num::plt::xlabel("Binding and unbinding rate multiplier");
    num::plt::ylabel("Time (s)");
    num::plt::loglog();
    num::plt::square();
    num::plt::legend("top left", 11);
    num::plt::next();

    num::plt::subplot_position(0, 4, 2, 2);
    num::plt::plot(population, num::io::json_vector<double>(scaling.at("ssa_seconds")), "SSA",
                   "linespoints lw 3 pt 7 lc rgb '#6c757d'");
    num::plt::plot(population, fsp_seconds, "FSP", "linespoints lw 3 pt 9 lc rgb '#d45d3f'");
    num::plt::plot(population, sweep_seconds, "Subsweep", "linespoints lw 3 pt 5 lc rgb '#355f8a'");
    num::plt::panel_label("(f)");
    num::plt::title("State-space scaling");
    num::plt::xlabel("Conserved substrate count");
    num::plt::ylabel("Time (s)");
    num::plt::loglog();
    num::plt::square();
    num::plt::legend("top left", 11);
    num::plt::savefig("michaelis_menten.png");
}
