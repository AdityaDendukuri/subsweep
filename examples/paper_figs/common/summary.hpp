// ensemble means with 95% bands on a time grid, for trajectories of
// molecule counts, and the plot helpers the figures share
#pragma once

#include "paper_figs/common/models.hpp"
#include "plot/plot.hpp"
#include "subsweep/subsweep.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

namespace subsweep::examples {

struct trajectory_summary {
    array<real> mean, lower, upper, standard_error;
};

// the mean of component `component` over trajectories [first, last) at `times`
template <int Species>
inline trajectory_summary summarize(const array<trajectory<state<Species>>> &trajectories,
                                    const array<real> &times, idx component, idx first = 0,
                                    idx last = static_cast<idx>(-1)) {
    last = std::min(last, static_cast<idx>(trajectories.size()));
    trajectory_summary result{array<real>(times.size()), array<real>(times.size()),
                              array<real>(times.size()), array<real>(times.size())};
    array<real> values(last - first);
    for (idx k = 0; k < times.size(); ++k) {
        for (idx p = first; p < last; ++p) {
            const auto &trajectory = trajectories[p];
            auto next =
                std::upper_bound(trajectory.times.begin(), trajectory.times.end(), times[k]);
            idx at =
                next == trajectory.times.begin() ? 0 : idx(next - trajectory.times.begin() - 1);
            values[p - first] = static_cast<real>(trajectory.states[at][component]);
        }
        result.mean[k] = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
        real centered = 0.0;
        for (real value : values) {
            centered += std::pow(value - result.mean[k], 2);
        }
        result.standard_error[k] = std::sqrt(centered / real(values.size() * (values.size() - 1)));
        result.lower[k] = result.mean[k] - 1.96 * result.standard_error[k];
        result.upper[k] = result.mean[k] + 1.96 * result.standard_error[k];
    }
    return result;
}

inline void plot_confidence_band(const array<real> &times, const trajectory_summary &summary,
                                 const std::string &color) {
    num::series polygon;
    for (idx k = 0; k < times.size(); ++k) {
        num::append(polygon, times[k], summary.upper[k]);
    }
    for (idx k = times.size(); k-- > 0;) {
        num::append(polygon, times[k], summary.lower[k]);
    }
    num::plt::plot(polygon, std::string{},
                   "filledcurves closed fs transparent solid 0.16 noborder lc rgb '" + color + "'");
}

inline real relative_rmse(const array<real> &estimate, const array<real> &reference) {
    real error = 0.0, scale = 0.0;
    for (idx k = 0; k < estimate.size(); ++k) {
        error += std::pow(estimate[k] - reference[k], 2);
        scale += std::pow(reference[k], 2);
    }
    return std::sqrt(error / std::max(scale, 1.0));
}

// RMS of the mean differences in units of their combined standard error
inline real standardized_rms(const trajectory_summary &left, const trajectory_summary &right) {
    real square_sum = 0.0;
    idx count = 0;
    for (idx k = 0; k < left.mean.size(); ++k) {
        real se = std::hypot(left.standard_error[k], right.standard_error[k]);
        if (se > 1e-14) {
            square_sum += std::pow((left.mean[k] - right.mean[k]) / se, 2);
            ++count;
        }
    }
    return std::sqrt(square_sum / static_cast<real>(count));
}

// one phase-plane panel of (u, v) trajectories with the start and basin markers
template <int Species>
inline void phase_panel(const array<trajectory<state<Species>>> &trajectories, idx count,
                        const char *label, const std::array<const char *, 5> &colors,
                        const state<Species> &start, real u_basin, real v_basin, real plot_max,
                        const char *title, int legend_font_size = 15, bool show_legend = true) {
    for (idx i = 0; i < count && i < trajectories.size(); ++i) {
        array<real> u, v;
        for (const auto &x : trajectories[i].states) {
            num::append(u, static_cast<real>(x[0]));
            num::append(v, static_cast<real>(x[1]));
        }
        num::plt::plot(u, v, i == 0 ? label : "",
                       std::string("lines lw 0.8 lc rgb '") + colors[i % colors.size()] + "'");
    }
    num::plt::plot(array<real>{real(start[0])}, array<real>{real(start[1])}, "Start",
                   "points pt 9 ps 1.8 lc rgb '#000000'");
    num::plt::plot(array<real>{u_basin}, array<real>{0.06 * v_basin}, "U-high basin",
                   "points pt 9 ps 2.3 lc rgb '#7b2cbf'");
    num::plt::plot(array<real>{0.06 * u_basin}, array<real>{v_basin}, "V-high basin",
                   "points pt 11 ps 2.3 lc rgb '#2a9d8f'");
    num::plt::panel_label(title);
    num::plt::xlabel("U");
    num::plt::ylabel("V");
    num::plt::xlim(0.0, plot_max);
    num::plt::ylim(0.0, plot_max);
    num::plt::equal_axes();
    if (show_legend) {
        num::plt::legend("top right", legend_font_size);
    }
}

} // namespace subsweep::examples
