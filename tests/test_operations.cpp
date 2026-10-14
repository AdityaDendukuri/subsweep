// the equation-sized public operations used by user-written sweeps

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

void test_walker_exit_operations() {
    auto D = make_subnetwork(pure_birth(2.0), array<state<1>>{{0}, {1}, {2}});
    auto Z = num::lu(D.matrix(), num::no_pivot);

    num::vec<real> e_i(D.size(), 0.0);
    e_i[*D.find(state<1>{0})] = 1.0;
    num::vec<real> Z_i = num::solve(num::transpose(Z), e_i);
    num::vec<real> Z2_i = num::solve(num::transpose(Z), Z_i);

    num::vec<real> last_interior_probability = last_interior_law(Z_i, exit_rates(D.matrix()));
    check::close(last_interior_probability[0], 0.0, "walker: first state cannot exit");
    check::close(last_interior_probability[1], 0.0, "walker: middle state cannot exit");
    check::close(last_interior_probability[2], 1.0,
                 "walker: final state is the last interior state");
    check::close(conditional_expected_sweep_duration(Z_i, Z2_i, 2), 1.5,
                 "walker: conditional expected sweep duration", 1e-12);
    check::done("walker exit operations");
}

void test_population_boundary_operation() {
    auto D = make_subnetwork(pure_birth(2.0), array<state<1>>{{0}, {1}, {2}});
    auto Z = num::lu(D.matrix(), num::no_pivot);
    num::vec<real> rho(D.size(), 0.0);
    rho[*D.find(state<1>{0})] = 1.0;

    num::vec<real> u = occupation_times(Z, rho);
    unordered_map<state<1>, real> q = boundary_law(pure_birth(2.0), D, u);
    check::that(q.size() == 1 && q.contains(state<1>{3}), "population: one exterior state");
    check::close(q.at(state<1>{3}), 1.0, "population: boundary law has unit mass", 1e-12);

    num::vec<real> last_interior_probability = last_interior_law(u, exit_rates(D.matrix()));
    num::rng random(7);
    array<idx> last_interior = sample_last_interior_counts(last_interior_probability, 20, random);
    auto exterior = sample_first_exterior_counts(pure_birth(2.0), D, last_interior, random);
    check::that(last_interior[2] == 20, "population: population reaches the final interior state");
    check::that(exterior.size() == 1 && exterior.at(state<1>{3}) == 20,
                "population: repeated exterior states are merged");

    num::rng public_random(7);
    auto public_exterior =
        sample_boundary_counts(pure_birth(2.0), D, rho, 20, regime::sparse, public_random);
    check::that(public_exterior.size() == 1 && public_exterior.at(state<1>{3}) == 20,
                "population: the public sweep operation acts on D");

    auto LU = num::lu(D.matrix(), num::no_pivot);
    factor_sampler factors(LU, exit_rates(D));
    num::rng factor_random(7);
    auto factor_exterior =
        sample_boundary_counts(pure_birth(2.0), D, rho, 20, factors, factor_random);
    check::that(factor_exterior.size() == 1 && factor_exterior.at(state<1>{3}) == 20,
                "population: factor sampling is a boundary-sampling option");

    num::vec<real> score = expected_visit_scores(total_rates(D.matrix()), u, rho);
    check::close(score[0], 0.0, "scores: initial-state correction");
    check::close(score[1], 1.0, "scores: one expected entrance into state 1");
    check::close(score[2], 1.0, "scores: one expected entrance into state 2");
    check::done("population boundary operation");
}

void test_three_factorizations_have_the_same_rows() {
    auto D = make_subnetwork(birth_death(1.4, 0.7), array<state<1>>{{0}, {1}, {2}, {3}, {4}, {5}});
    num::vec<real> e_i(D.size(), 0.0);
    e_i[*D.find(state<1>{3})] = 1.0;

    auto dense = num::lu(D.matrix(), num::no_pivot);
    array<idx> levels;
    for (const state<1> &x : D.states()) {
        levels.push_back(idx(x[0]));
    }
    auto block = num::lu(D.matrix(), num::blocks(levels));
    auto sparse = num::lu(D.matrix(), num::sparse);
    num::vec<real> expected = num::solve(num::transpose(dense), e_i);
    num::vec<real> by_block = num::solve(num::transpose(block), e_i);
    num::vec<real> by_sparse = num::solve(num::transpose(sparse), e_i);
    for (idx j = 0; j < D.size(); ++j) {
        check::close(by_block[j], expected[j], "regimes: block row", 1e-11);
        check::close(by_sparse[j], expected[j], "regimes: sparse row", 1e-11);
    }
    check::done("three factorizations have the same rows");
}

void test_dense_inverse_updates_multiple_rows() {
    num::mat<real> R0(4, 4, 0.0);
    for (idx i = 0; i < 4; ++i) {
        R0(i, i) = 4.0 + i;
    }
    R0(0, 1) = R0(1, 0) = -0.5;
    R0(1, 2) = R0(2, 1) = -0.4;
    R0(2, 3) = R0(3, 2) = -0.3;

    array<idx> unchanged;
    dense_inverse previous(R0, nullptr, unchanged);

    num::mat<real> R = R0;
    R(0, 0) = 4.5;
    R(0, 1) = R(1, 0) = -0.25;
    R(0, 2) = R(2, 0) = -0.15;
    R(2, 2) = 6.5;
    R(2, 3) = R(3, 2) = -0.1;

    array<idx> changed{0, 2};
    dense_inverse updated(R, &previous, changed);
    num::mat<real> expected = num::solve(num::lu(R, num::no_pivot), num::identity(4));
    for (idx i = 0; i < 4; ++i) {
        for (idx j = 0; j < 4; ++j) {
            check::close(updated.matrix()(i, j), expected(i, j),
                         "dense inverse: multi-row Woodbury update", 1e-12);
        }
    }
    check::that(updated.reused(), "dense inverse: retained inverse was reused");
    check::done("dense inverse updates multiple rows");
}

void test_sparse_cut_time_scores_use_probes() {
    auto D = make_subnetwork(random_walk{0.0}, array<state<1>>{{-1}, {0}, {1}});
    num::vec<real> rho(D.size(), 0.0);
    rho[0] = 1.0;

    auto dense = num::cholesky(num::assume_spd(num::dense(D.matrix())));
    num::vec<real> exact =
        exact_cut_time_scores(D, rho, dense, num::inverse_diagonal(dense, D.size()));
    check::that(exact.size() == D.size(), "cut time: exact operation returns one score per state");

    num::vec<real> score = approximate_cut_time_scores(D, rho,
                                                       {.preconditioner = num::ac2,
                                                        .probes = 80,
                                                        .lanczos_steps = 24,
                                                        .tolerance = 1e-10,
                                                        .seed = 7});
    check::that(score.size() == D.size(), "cut time: one score per state");
    for (real value : score) {
        check::that(value > 0.0, "cut time: Gaussian-probe estimate stays positive");
    }
    check::done("sparse cut-time scores");
}

int main() {
    std::printf("public operations\n");
    test_walker_exit_operations();
    test_population_boundary_operation();
    test_three_factorizations_have_the_same_rows();
    test_dense_inverse_updates_multiple_rows();
    test_sparse_cut_time_scores_use_probes();
    return check::report("public operations");
}
