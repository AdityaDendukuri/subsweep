#include "io/json.hpp"
#include "plot/plot.hpp"
#include <cmath>
#include <map>
#include <numerics.hpp>

using num::array;

namespace {

struct points {
    array<double> x, y;
};

points read_points(const num::io::json &data) {
    points result;
    for (const auto &point : data) {
        result.x.push_back(point.at(0).get<double>());
        result.y.push_back(point.at(1).get<double>());
    }
    return result;
}

struct summary {
    double walkers = 0.0;
    double mean = 0.0;
    double deviation = 0.0;
    double seconds = 0.0;
    double relative_rmse = 0.0;
    double zero_fraction = 0.0;
};

array<summary> summarize(const num::io::json &rows, const std::string &method, double reference) {
    std::map<std::size_t, array<std::pair<double, double>>> grouped;
    for (const auto &row : rows) {
        if (row.at("method") == method) {
            grouped[row.at("walkers").get<std::size_t>()].push_back(
                {row.at("lytic_probability").get<double>(), row.at("seconds").get<double>()});
        }
    }
    array<summary> result;
    for (const auto &[walkers, values] : grouped) {
        double mean = 0.0, seconds = 0.0, zero_count = 0.0;
        for (const auto &[value, time] : values) {
            mean += value;
            seconds += time;
            zero_count += value == 0.0;
        }
        mean /= values.size();
        seconds /= values.size();
        double variance = 0.0, squared_error = 0.0;
        for (const auto &[value, time] : values) {
            variance += (value - mean) * (value - mean);
            squared_error += (value - reference) * (value - reference);
        }
        result.push_back({static_cast<double>(walkers), mean,
                          std::sqrt(variance / (values.size() - 1)), seconds,
                          std::sqrt(squared_error / values.size()) / reference,
                          zero_count / values.size()});
    }
    return result;
}

array<double> values(const array<summary> &data, auto member, double scale = 1.0) {
    array<double> result;
    for (const auto &value : data)
        result.push_back(scale * value.*member);
    return result;
}

array<double> absolute_rmse(const array<summary> &data, double reference) {
    array<double> result;
    for (const auto &value : data)
        result.push_back(reference * value.relative_rmse);
    return result;
}

void marginal_panel(const num::io::json &data, const char *observable, const char *label,
                    bool show_legend, bool show_ylabel) {
    bool ci = std::string(observable) == "ci";
    points fsp = read_points(data.at("marginals").at("fsp").at(observable));
    points sweep = read_points(data.at("marginals").at("subsweep").at(observable));
    num::plt::plot(fsp.x, fsp.y, show_legend ? "FSP" : "",
                   "lines dt 2 lw 5 lc rgb '#d45d3f'");
    num::plt::plot(sweep.x, sweep.y, show_legend ? "Sweep" : "",
                   "points pt 5 ps 1.25 lw 5.5 lc rgb '#355f8a'");
    num::plt::panel_label(label);
    num::plt::xlabel(std::string(ci ? "CI" : "Cro") + " count");
    if (show_ylabel)
        num::plt::ylabel("Probability");
    if (show_legend)
        num::plt::legend("top right", 17);
    if (ci) {
        num::plt::xlim(0.0, 25.0);
        num::plt::ylim(0.0, 0.25);
        num::plt::xtics("('0' 0, '10' 10, '20' 20)");
        num::plt::ytics("0.05");
    } else {
        num::plt::xlim(0.0, 12.0);
        num::plt::ylim(1e-7, 1.2);
        num::plt::xtics("('0' 0, '5' 5, '10' 10)");
        num::plt::semilogy();
    }
    num::plt::square();
}

void variance_panel(const array<summary> &ssa, const array<summary> &sweep,
                    const std::string &label) {
    auto walkers = values(ssa, &summary::walkers);
    num::plt::plot(walkers, values(ssa, &summary::deviation), "SSA",
                   "linespoints dt 2 pt 7 ps 1.3 lw 4.5 lc rgb '#d45d3f'");
    num::plt::plot(walkers, values(sweep, &summary::deviation), "Sweep",
                   "linespoints pt 5 ps 1.3 lw 4.5 lc rgb '#355f8a'");
    num::plt::panel_label(label);
    num::plt::xlabel("Walkers");
    num::plt::ylabel("Estimator standard deviation");
    num::plt::loglog();
    num::plt::xlim(70.0, 2.0e5);
    num::plt::ylim(7e-6, 5e-3);
    num::plt::legend("top right", 15);
    num::plt::square();
}

void accuracy_panel(const array<summary> &ssa, const array<summary> &sweep, double reference,
                    const std::string &label) {
    num::plt::plot(values(ssa, &summary::seconds), absolute_rmse(ssa, reference), "SSA",
                   "linespoints dt 2 pt 7 ps 1.3 lw 4.5 lc rgb '#d45d3f'");
    num::plt::plot(values(sweep, &summary::seconds), absolute_rmse(sweep, reference), "Sweep",
                   "linespoints pt 5 ps 1.4 lw 4.5 lc rgb '#355f8a'");
    num::plt::panel_label(label);
    num::plt::xlabel("Wall time (s)");
    num::plt::ylabel("RMSE against FSP");
    num::plt::loglog();
    num::plt::xlim(3e-3, 10.0);
    num::plt::ylim(7e-6, 5e-3);
    num::plt::legend("top right", 15);
    num::plt::square();
}

} // namespace

int main() {
    auto published_validation = num::io::read_json("phage_lambda_published_validation.json");
    auto intermediate_validation = num::io::read_json("phage_lambda_intermediate_validation.json");
    auto intermediate = num::io::read_json("phage_lambda_intermediate_ac2_efficiency.json");
    double intermediate_reference = intermediate.at("reference_lytic_probability");
    auto intermediate_ssa = summarize(intermediate.at("rows"), "SSA", intermediate_reference);
    auto intermediate_sweep = summarize(intermediate.at("rows"), "Sweep", intermediate_reference);

    num::plt::subplot(2, 6);
    num::plt::figure(2400, 860, 26);
    num::plt::subplot_position(0, 0);
    marginal_panel(published_validation, "ci", "(a)", true, true);
    num::plt::next();
    num::plt::subplot_position(0, 1);
    marginal_panel(published_validation, "cro", "(b)", false, false);
    num::plt::next();
    num::plt::subplot_position(1, 0);
    marginal_panel(intermediate_validation, "ci", "(c)", false, true);
    num::plt::next();
    num::plt::subplot_position(1, 1);
    marginal_panel(intermediate_validation, "cro", "(d)", false, false);
    num::plt::next();

    num::plt::subplot_position(0, 2, 2, 2);
    variance_panel(intermediate_ssa, intermediate_sweep, "(e)");
    num::plt::next();
    num::plt::subplot_position(0, 4, 2, 2);
    accuracy_panel(intermediate_ssa, intermediate_sweep, intermediate_reference, "(f)");
    num::plt::savefig("phage_lambda.png");
}
