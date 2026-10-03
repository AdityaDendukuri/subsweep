// the equation-sized public operations used by user-written sweeps

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

void test_ordered_exit_operations() {
    auto D = make_subnetwork(pure_birth(2.0), array<counts>{{0}, {1}, {2}});
    auto Z = num::lu(D.matrix(), num::no_pivot);

    num::vec<real> e_i(D.size(), 0.0);
    e_i[*D.find(counts{0})] = 1.0;
    num::vec<real> Z_i = num::solve(num::transpose(Z), e_i);
    num::vec<real> Z2_i = num::solve(num::transpose(Z), Z_i);

    num::vec<real> p_pre_exit = pre_exit_law(Z_i, exit_rates(D.matrix()));
    check::close(p_pre_exit[0], 0.0, "ordered: first state cannot exit");
    check::close(p_pre_exit[1], 0.0, "ordered: middle state cannot exit");
    check::close(p_pre_exit[2], 1.0, "ordered: final state is the pre-exit state");
    check::close(conditional_expected_exit_time(Z_i, Z2_i, 2), 1.5,
                 "ordered: conditional expected exit time", 1e-12);
    check::done("ordered exit operations");
}

void test_unordered_boundary_operation() {
    auto D = make_subnetwork(pure_birth(2.0), array<counts>{{0}, {1}, {2}});
    auto Z = num::lu(D.matrix(), num::no_pivot);
    num::vec<real> rho(D.size(), 0.0);
    rho[*D.find(counts{0})] = 1.0;

    num::vec<real> u = occupation_times(Z, rho);
    unordered_map<counts, real> q = exit_distribution(pure_birth(2.0), D, u);
    check::that(q.size() == 1 && q.contains(counts{3}), "unordered: one exterior state");
    check::close(q.at(counts{3}), 1.0, "unordered: boundary distribution has unit mass", 1e-12);

    num::vec<real> p_pre_exit = pre_exit_law(u, exit_rates(D.matrix()));
    num::rng random(7);
    array<idx> last_internal = sample_last_internal_counts(p_pre_exit, 20, random);
    auto exterior = sample_exterior_counts(pure_birth(2.0), D, last_internal, random);
    check::that(last_internal[2] == 20, "unordered: population reaches the final internal state");
    check::that(exterior.size() == 1 && exterior.at(counts{3}) == 20,
                "unordered: repeated exterior states are merged");

    num::vec<real> score = expected_visit_scores(total_rates(D.matrix()), u, rho);
    check::close(score[0], 0.0, "scores: initial-state correction");
    check::close(score[1], 1.0, "scores: one expected entrance into state 1");
    check::close(score[2], 1.0, "scores: one expected entrance into state 2");
    check::done("unordered boundary operation");
}

void test_three_factorizations_have_the_same_rows() {
    auto D = make_subnetwork(birth_death(1.4, 0.7), array<counts>{{0}, {1}, {2}, {3}, {4}, {5}});
    num::vec<real> e_i(D.size(), 0.0);
    e_i[*D.find(counts{3})] = 1.0;

    auto dense = num::lu(D.matrix(), num::no_pivot);
    array<idx> levels;
    for (const counts &x : D.states()) {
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

void test_sparse_cut_time_scores_use_probes() {
    auto D = make_subnetwork(pure_birth(2.0), array<counts>{{0}, {1}, {2}});
    auto Z = num::lu(D.matrix(), num::sparse);
    num::vec<real> rho(D.size(), 0.0);
    rho[0] = 1.0;

    num::vec<real> score = approximate_cut_time_scores(
        Z, D.matrix(), rho,
        num::inverse_diagonal_options{
            .probes = 80, .lanczos_steps = 24, .tolerance = 1e-10, .seed = 7});
    check::that(score.size() == D.size(), "cut time: one score per state");
    for (real value : score) {
        check::that(value > 0.0, "cut time: Gaussian-probe estimate stays positive");
    }
    check::done("sparse cut-time scores");
}

int main() {
    std::printf("public operations\n");
    test_ordered_exit_operations();
    test_unordered_boundary_operation();
    test_three_factorizations_have_the_same_rows();
    test_sparse_cut_time_scores_use_probes();
    return check::report("public operations");
}
