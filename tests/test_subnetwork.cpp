/// @file tests/test_subnetwork.cpp
/// @brief Immutable restrictions, arbitrary selectors, and the three regimes.

#include "check.hpp"
#include "models.hpp"
#include "stats/selection.hpp"
#include <limits>

using namespace subsweep;
using namespace fixtures;

namespace {

template <typename Rates>
auto on_states(const Rates &rates, array<counts> states,
               matrix_structure<counts> structure = {}) {
    return restrict_to(rates, std::move(states), std::move(structure));
}

table<std::string, real> entries_of(const restriction<counts> &local) {
    const num::spmat &R = local.matrix();
    table<std::string, real> result;
    for (idx row = 0; row < local.size(); ++row) {
        for (idx entry = R.row_ptr()[row]; entry < R.row_ptr()[row + 1]; ++entry) {
            const idx column = R.col_idx()[entry];
            const std::string key = std::to_string(local.state(row)[0]) + "->" +
                                    std::to_string(local.state(column)[0]);
            result[key] += R.values()[entry];
        }
    }
    return result;
}

real worst_difference(const num::mat &a, const num::mat &b) {
    real worst = 0.0;
    for (idx row = 0; row < a.rows(); ++row) {
        for (idx column = 0; column < a.cols(); ++column) {
            const real scale = std::max({1.0, std::abs(a(row, column)), std::abs(b(row, column))});
            worst = std::max(worst, std::abs(a(row, column) - b(row, column)) / scale);
        }
    }
    return worst;
}

} // namespace

void test_restriction_is_independent_of_selection_order() {
    const auto rates = birth_death(1.5, 0.5);
    const auto forward = entries_of(on_states(rates, {counts{0}, counts{1}, counts{2}}));
    const auto reverse = entries_of(on_states(rates, {counts{2}, counts{1}, counts{0}}));
    check::that(forward.size() == reverse.size(), "order: same number of entries");
    for (const auto &[entry, value] : forward) {
        check::close(reverse.at(entry), value, "order: entry " + entry);
    }
    check::done("restriction is independent of selection order");
}

void test_restriction_records_the_exterior_boundary() {
    const auto local = on_states(pure_birth(3.0), {counts{0}, counts{1}});
    check::that(local.boundary(0).empty(), "boundary: the first row stays inside");
    check::that(local.boundary(1).size() == 1, "boundary: the last row has one exit");
    check::that(local.boundary(1).front().destination == counts{2},
                "boundary: the exit reaches state 2");
    check::close(local.boundary(1).front().rate, 3.0, "boundary: the exit rate is retained");
    check::done("restriction records the exterior boundary");
}

void test_duplicate_selected_states_are_combined() {
    const auto local = on_states(pure_birth(1.0), {counts{0}, counts{1}, counts{0}});
    check::that(local.size() == 2, "duplicates: one row per distinct state");
    check::that(*local.find(counts{0}) == 0, "duplicates: first occurrence determines order");
    check::done("duplicate selected states are combined");
}

void test_three_regimes_compute_the_same_law() {
    const auto rates = birth_death(1.4, 0.7);
    array<counts> states;
    for (int x = 0; x < 10; ++x) {
        states.push_back(counts{x});
    }
    matrix_structure<counts> structure{
        .level = [](const counts &x) { return static_cast<idx>(x[0]); }};
    const auto local = on_states(rates, states, structure);
    const idx start = *local.find(counts{4});
    const array<idx> current{start}, one{1};

    dense_solver dense;
    block_tridiagonal_solver block;
    sparse_solver sparse;
    const auto reference = solve_first_exit(local, current, one, dense);
    const auto by_block = solve_first_exit(local, current, one, block);
    const auto by_sparse = solve_first_exit(local, current, one, sparse);
    check::close(worst_difference(by_block.occupation, reference.occupation), 0.0,
                 "regimes: block equals dense", 1e-10);
    check::close(worst_difference(by_sparse.occupation, reference.occupation), 0.0,
                 "regimes: sparse equals dense", 1e-10);
    check::done("three regimes compute the same law");
}

void test_block_solver_owns_the_permutation() {
    const auto rates = birth_death(1.2, 0.8);
    matrix_structure<counts> structure{
        .level = [](const counts &x) { return static_cast<idx>(x[0]); }};
    const auto local = on_states(
        rates, {counts{3}, counts{0}, counts{5}, counts{2}, counts{1}, counts{4}}, structure);
    const idx start = *local.find(counts{2});
    const array<idx> current{start}, one{1};
    dense_solver dense;
    block_tridiagonal_solver block;
    const auto expected = solve_first_exit(local, current, one, dense);
    const auto permuted = solve_first_exit(local, current, one, block);
    check::close(worst_difference(permuted.occupation, expected.occupation), 0.0,
                 "permutation: answers return in natural state order", 1e-10);
    check::done("block workspace owns the permutation");
}

void test_reversible_annotation_changes_only_the_factorization() {
    const real up = 1.3, down = 0.8;
    const auto rates = birth_death(up, down);
    array<counts> states;
    for (int x = 0; x < 9; ++x) {
        states.push_back(counts{x});
    }
    const auto plain = on_states(rates, states);
    const auto reversible = on_states(
        rates, states,
        matrix_structure<counts>{.reversible_weight = [=](const counts &x) {
                                return birth_death_measure(x, up, down);
                            }});
    const array<idx> current{3}, one{1};
    dense_solver first, second;
    const auto without = solve_first_exit(plain, current, one, first);
    const auto with = solve_first_exit(reversible, current, one, second);
    check::close(worst_difference(with.occupation, without.occupation), 0.0,
                 "reversible: the first-exit law is unchanged", 1e-10);
    check::done("reversible annotation changes only the factorization");
}

void test_scores_can_be_filtered_by_the_caller() {
    const auto rates = random_walk(0.0);
    const auto subnetwork = on_states(
        rates, {counts{0}, counts{-1}, counts{1}, counts{-2}, counts{2}});
    num::vec rho(subnetwork.size(), 0.0);
    const idx current = *subnetwork.find(counts{0});
    rho[current] = 1.0;
    dense_solver solver;
    const first_exit_law exit = solve_first_exit(subnetwork, std::move(rho), solver);
    num::vec scores = expected_visit_scores(subnetwork.total_rates(), exit);
    scores[current] = std::numeric_limits<real>::infinity();
    const array<idx> removed = num::smallest_indices(view<const real>(scores), 2);
    check::that(removed.size() == 2, "filtering: caller selected two rows");
    check::that(std::find(removed.begin(), removed.end(), current) == removed.end(),
                "filtering: caller protected the current row");
    check::done("scores can be filtered by the caller");
}

int main() {
    std::printf("subnetwork\n");
    test_restriction_is_independent_of_selection_order();
    test_restriction_records_the_exterior_boundary();
    test_duplicate_selected_states_are_combined();
    test_three_regimes_compute_the_same_law();
    test_block_solver_owns_the_permutation();
    test_reversible_annotation_changes_only_the_factorization();
    test_scores_can_be_filtered_by_the_caller();
    return check::report("subnetwork");
}
