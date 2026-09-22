// Scores for removing states from a candidate subnetwork.
#pragma once

#include "subsweep/first_exit.hpp"
#include <stdexcept>

namespace subsweep {

[[nodiscard]] inline num::vec expected_visit_scores(view<const real> total_rates,
                                                    const first_exit_law &law) {
    const num::vec &occupation = law.expected_occupation_times;
    num::vec score(occupation.size(), 0.0);
    for (idx j = 0; j < occupation.size(); ++j) {
        score[j] = total_rates[j] * occupation[j] - law.initial_distribution[j];
    }
    return score;
}

[[nodiscard]] inline num::vec cut_time_scores(const first_exit_law &law) {
    if (!law.expected_exit_times || !law.inverse_diagonal) {
        throw std::logic_error("cut-time shedding needs Z1 and diag(Z)");
    }
    const num::vec &occupation = law.expected_occupation_times;
    num::vec score(occupation.size(), 0.0);
    for (idx j = 0; j < occupation.size(); ++j) {
        const real diagonal = (*law.inverse_diagonal)[j];
        score[j] = diagonal > 0.0 ? occupation[j] * (*law.expected_exit_times)[j] / diagonal : 0.0;
    }
    return score;
}

} // namespace subsweep
