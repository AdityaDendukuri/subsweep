// ensemble means with 95% bands on a time grid
#pragma once

#include "paper_figs/common/models.hpp"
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

} // namespace subsweep::examples
