// The first-exit calculation on one finite restriction.
#pragma once

#include "linear/factorization/reusable_factor.hpp"
#include "linear/graph/levels.hpp"
#include "stochastic/categorical.hpp"
#include "subsweep/restriction.hpp"
#include <algorithm>
#include <concepts>
#include <functional>
#include <optional>
#include <stdexcept>
#include <variant>

namespace subsweep {

struct sampled_last_state {
    idx last_inside = 0;
    real expected_duration = 0.0;
};

// All arrays use the restriction's natural row order. Only the leading index
// of `occupation` and `squared_occupation` uses `current` order.
struct first_exit_law {
    array<idx> current;
    num::vec initial_distribution;
    num::vec expected_occupation_times;          // rho^T Z
    num::mat occupation;                         // Z_{i,j}
    num::mat squared_occupation;                 // (Z^2)_{i,j}
    num::vec exit_rates;                         // (R 1)_j
    std::optional<num::vec> expected_exit_times; // Z 1
    std::optional<num::vec> inverse_diagonal;

    [[nodiscard]] idx size() const { return exit_rates.size(); }

    [[nodiscard]] idx row_for(idx initial) const {
        for (idx row = 0; row < current.size(); ++row) {
            if (current[row] == initial) {
                return row;
            }
        }
        throw std::invalid_argument("the first-exit law was not solved from that state");
    }

    // Pr(X_{tau-}=j | X_0=i).
    [[nodiscard]] num::vec last_inside_distribution(idx initial) const {
        const idx row = row_for(initial);
        num::vec probability(size(), 0.0);
        real total = 0.0;
        for (idx j = 0; j < size(); ++j) {
            probability[j] = std::max(0.0, exit_rates[j] * occupation(row, j));
            total += probability[j];
        }
        if (!(total > 0.0)) {
            throw std::runtime_error("no exterior state is reachable from the initial state");
        }
        for (real &mass : probability) {
            mass /= total;
        }
        return probability;
    }

    // E[tau | X_0=i, X_{tau-}=j].
    [[nodiscard]] real conditional_expected_exit_time(idx initial, idx last_inside) const {
        const idx row = row_for(initial);
        const real denominator = occupation(row, last_inside);
        return denominator > 0.0 ? squared_occupation(row, last_inside) / denominator : 0.0;
    }

    template <typename RNG>
    [[nodiscard]] sampled_last_state sample_last_inside(idx initial, RNG &random) const {
        const num::vec probability = last_inside_distribution(initial);
        const idx last = num::sample_categorical(probability.span(), random);
        return {last, conditional_expected_exit_time(initial, last)};
    }
};

namespace detail {

struct first_exit_buffers {
    num::mat basis, columns;
    array<idx> derived_levels;
};

inline void occupation_rows(const num::reusable_factor &factor, view<const idx> current,
                            first_exit_law &law, first_exit_buffers &buffers) {
    const idx n = factor.size(), count = current.size();
    buffers.basis = num::mat(n, count, 0.0);
    for (idx row = 0; row < count; ++row) {
        buffers.basis(current[row], row) = 1.0;
    }
    factor.solve_transpose(buffers.basis, buffers.columns);
    law.occupation = num::transpose(buffers.columns);
    factor.solve_transpose(buffers.columns, buffers.columns);
    law.squared_occupation = num::transpose(buffers.columns);

    law.expected_occupation_times = num::vec(n, 0.0);
    for (idx row = 0; row < count; ++row) {
        const real weight = law.initial_distribution[current[row]];
        for (idx column = 0; column < n; ++column) {
            law.expected_occupation_times[column] += weight * law.occupation(row, column);
        }
    }
}

template <typename State>
void solve(const restriction<State> &local, view<const idx> current, num::vec rho,
           num::factor_structure structure, num::inverse_diagonal_probe_options probes,
           bool cut_time, first_exit_buffers &buffers, first_exit_law &law) {
    if (current.empty()) {
        throw std::invalid_argument("a first-exit solve needs an initial state");
    }
    law.current.assign(current.begin(), current.end());
    law.initial_distribution = std::move(rho);
    law.exit_rates = num::vec(local.exit_rates());
    law.expected_exit_times.reset();
    law.inverse_diagonal.reset();

    num::reusable_factor_options options;
    options.structure = structure;
    options.probes = probes;
    options.symmetrizer = local.symmetrizer();
    if (structure == num::factor_structure::levels) {
        if (local.levels().empty()) {
            buffers.derived_levels = num::graph_distance_levels(local.matrix(), current.front());
            options.levels = buffers.derived_levels;
        } else {
            options.levels = local.levels();
        }
    }
    const num::reusable_factor factor(local.matrix(), options);
    occupation_rows(factor, current, law, buffers);
    if (cut_time) {
        law.expected_exit_times = factor.solve(num::vec(local.size(), 1.0));
        law.inverse_diagonal = factor.inverse_diagonal();
    }
}

template <typename State>
void solve_distribution(const restriction<State> &local, num::vec rho,
                        num::factor_structure structure, num::inverse_diagonal_probe_options probes,
                        bool cut_time, first_exit_buffers &buffers, first_exit_law &law) {
    law.current.clear();
    law.initial_distribution = std::move(rho);
    law.exit_rates = num::vec(local.exit_rates());
    law.expected_exit_times.reset();
    law.inverse_diagonal.reset();
    law.occupation = {};
    law.squared_occupation = {};

    num::reusable_factor_options options;
    options.structure = structure;
    options.probes = probes;
    options.symmetrizer = local.symmetrizer();
    if (structure == num::factor_structure::levels) {
        if (local.levels().empty()) {
            buffers.derived_levels = num::graph_distance_levels(local.matrix(), idx{0});
            options.levels = buffers.derived_levels;
        } else {
            options.levels = local.levels();
        }
    }
    const num::reusable_factor factor(local.matrix(), options);
    law.expected_occupation_times = factor.solve_transpose(law.initial_distribution);
    if (cut_time) {
        law.expected_exit_times = factor.solve(num::vec(local.size(), 1.0));
        law.inverse_diagonal = factor.inverse_diagonal();
    }
}

template <typename State, typename Workspace>
void solve_counts(const restriction<State> &local, view<const idx> current, view<const idx> counts,
                  Workspace &workspace, bool cut_time, first_exit_law &law) {
    if (current.size() != counts.size()) {
        throw std::invalid_argument("one multiplicity is required per initial state");
    }
    idx total = 0;
    for (idx count : counts) {
        total += count;
    }
    if (total == 0) {
        throw std::invalid_argument("at least one walker is required");
    }
    num::vec rho(local.size(), 0.0);
    for (idx row = 0; row < current.size(); ++row) {
        rho[current[row]] = static_cast<real>(counts[row]) / static_cast<real>(total);
    }
    workspace.solve(local, current, std::move(rho), cut_time, law);
}

} // namespace detail

// The paper's three computational regimes. They share the mathematical input
// and output; only the factorization strategy differs.
class dense_solver {
  public:
    template <typename State>
    void solve(const restriction<State> &local, view<const idx> current, num::vec rho,
               bool cut_time, first_exit_law &law) {
        detail::solve(local, current, std::move(rho), num::factor_structure::dense, {}, cut_time,
                      buffers_, law);
    }

    template <typename State>
    void solve_distribution(const restriction<State> &local, num::vec rho, bool cut_time,
                            first_exit_law &law) {
        detail::solve_distribution(local, std::move(rho), num::factor_structure::dense, {},
                                   cut_time, buffers_, law);
    }

  private:
    detail::first_exit_buffers buffers_;
};

class block_tridiagonal_solver {
  public:
    template <typename State>
    void solve(const restriction<State> &local, view<const idx> current, num::vec rho,
               bool cut_time, first_exit_law &law) {
        detail::solve(local, current, std::move(rho), num::factor_structure::levels, {}, cut_time,
                      buffers_, law);
    }

    template <typename State>
    void solve_distribution(const restriction<State> &local, num::vec rho, bool cut_time,
                            first_exit_law &law) {
        detail::solve_distribution(local, std::move(rho), num::factor_structure::levels, {},
                                   cut_time, buffers_, law);
    }

  private:
    detail::first_exit_buffers buffers_;
};

class sparse_solver {
  public:
    explicit sparse_solver(num::inverse_diagonal_probe_options probes = {}) : probes_(probes) {}

    template <typename State>
    void solve(const restriction<State> &local, view<const idx> current, num::vec rho,
               bool cut_time, first_exit_law &law) {
        detail::solve(local, current, std::move(rho), num::factor_structure::sparse, probes_,
                      cut_time, buffers_, law);
    }

    template <typename State>
    void solve_distribution(const restriction<State> &local, num::vec rho, bool cut_time,
                            first_exit_law &law) {
        detail::solve_distribution(local, std::move(rho), num::factor_structure::sparse, probes_,
                                   cut_time, buffers_, law);
    }

  private:
    num::inverse_diagonal_probe_options probes_;
    detail::first_exit_buffers buffers_;
};

// Runtime choice for high-level drivers. User-written loops may instead name
// one of the three concrete workspaces and keep the regime visible in the type.
class first_exit_solver {
  public:
    explicit first_exit_solver(computational_regime regime = computational_regime::dense,
                               num::inverse_diagonal_probe_options probes = {}) {
        switch (regime) {
        case computational_regime::dense:
            solver_.emplace<dense_solver>();
            break;
        case computational_regime::block_tridiagonal:
            solver_.emplace<block_tridiagonal_solver>();
            break;
        case computational_regime::sparse:
            solver_.emplace<sparse_solver>(probes);
            break;
        }
    }

    template <typename State>
    void solve(const restriction<State> &local, view<const idx> current, num::vec rho,
               bool cut_time, first_exit_law &law) {
        std::visit(
            [&](auto &solver) { solver.solve(local, current, std::move(rho), cut_time, law); },
            solver_);
    }

    template <typename State>
    void solve_distribution(const restriction<State> &local, num::vec rho, bool cut_time,
                            first_exit_law &law) {
        std::visit(
            [&](auto &solver) { solver.solve_distribution(local, std::move(rho), cut_time, law); },
            solver_);
    }

  private:
    std::variant<dense_solver, block_tridiagonal_solver, sparse_solver> solver_;
};

template <typename Solver, typename State>
concept first_exit_solver_for =
    requires(Solver & solver, const restriction<State> &subnetwork, view<const idx> initial_rows,
             num::vec rho, first_exit_law &law) {
    {solver.solve(subnetwork, initial_rows, std::move(rho), false, law)}->std::same_as<void>;
    {solver.solve_distribution(subnetwork, std::move(rho), false, law)}->std::same_as<void>;
};

template <typename State, typename Workspace>
requires first_exit_solver_for<Workspace, State> [[nodiscard]] first_exit_law
solve_first_exit(const restriction<State> &local, view<const idx> current, view<const idx> counts,
                 Workspace &workspace, bool cut_time = false) {
    first_exit_law law;
    detail::solve_counts(local, current, counts, workspace, cut_time, law);
    return law;
}

template <typename State, typename Workspace>
requires first_exit_solver_for<Workspace, State> [[nodiscard]] first_exit_law
solve_first_exit(const restriction<State> &local, num::vec rho, Workspace &workspace,
                 bool cut_time = false) {
    first_exit_law law;
    workspace.solve_distribution(local, std::move(rho), cut_time, law);
    return law;
}

// -R_{I,I^c}^T Z^T rho, keyed by exterior states.
template <typename State>
[[nodiscard]] table<State, real> sweep_distribution(const restriction<State> &local,
                                                    const first_exit_law &law) {
    const num::vec &occupation = law.expected_occupation_times;
    table<State, real> boundary;
    for (idx row = 0; row < local.size(); ++row) {
        for (const auto &edge : local.boundary(row)) {
            boundary[edge.destination] += occupation[row] * edge.rate;
        }
    }
    return boundary;
}

// Use this overload when R_{I,I} was assembled directly. The callback lists
// the exterior transitions from a state, just as -R_{I,I^c} does.
template <typename State, typename ExteriorRates>
requires requires(ExteriorRates &exterior_rates, const State &state,
                  const std::function<void(State, real)> &add_transition) {
    exterior_rates(state, add_transition);
}
[[nodiscard]] table<State, real> sweep_distribution(const restriction<State> &local,
                                                    const first_exit_law &law,
                                                    ExteriorRates &&exterior_rates) {
    table<State, real> boundary;
    for (idx row = 0; row < local.size(); ++row) {
        const real occupation = law.expected_occupation_times[row];
        exterior_rates(local.state(row), [&](State destination, real rate) {
            if (rate < 0.0) {
                throw std::invalid_argument("exterior transition rates must be nonnegative");
            }
            boundary[std::move(destination)] += occupation * rate;
        });
    }
    return boundary;
}

} // namespace subsweep
