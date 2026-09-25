// Talbot inversion of the resolvent against a Krylov reference on a random
// Markov generator: error in the node count and in time, and the ranked density.
#include <numerics.hpp>

namespace {

num::vec reference(const num::mat &Q, const num::vec &p0, double t) {
    return num::expv(t, num::operators::dense_op(Q), p0, 50, 1e-15);
}

num::vec talbot(const num::hessenberg_resolvent_solver &solver, const num::vec &p0, double t,
                num::idx nodes) {
    num::array<num::cplx> density(solver.size(), num::cplx(0.0, 0.0));
    num::inverse_laplace_accumulate(t, nodes, [&](num::cplx shift, num::cplx weight) {
        auto solution = solver.solve(shift, p0);
        for (num::idx i = 0; i < density.size(); ++i) {
            density[i] += weight * solution[i];
        }
    });
    num::vec p(solver.size(), 0.0);
    for (num::idx i = 0; i < p.size(); ++i) {
        p[i] = std::max(0.0, density[i].real());
    }
    num::clip_and_normalize_nonnegative(p);
    return p;
}

double max_error(const num::vec &p, const num::vec &q) {
    double worst = 1e-16;
    for (num::idx i = 0; i < p.size(); ++i) {
        worst = std::max(worst, std::abs(p[i] - q[i]));
    }
    return worst;
}

double l1_error(const num::vec &p, const num::vec &q) {
    double total = 0.0;
    for (num::idx i = 0; i < p.size(); ++i) {
        total += std::abs(p[i] - q[i]);
    }
    return std::max(1e-16, total);
}

void plot_error_by_node_count(const num::hessenberg_resolvent_solver &solver, const num::vec &p0,
                              const num::vec &exact) {
    num::array<double> nodes, error_inf, error_1;
    for (num::idx m : {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32}) {
        const num::vec p = talbot(solver, p0, 1.0, m);
        nodes.push_back(static_cast<double>(m));
        error_inf.push_back(max_error(p, exact));
        error_1.push_back(l1_error(p, exact));
    }

    num::plt::plot(nodes, error_inf, "L_inf error", "linespoints pt 7 lw 2 lc rgb '#1f77b4'");
    num::plt::plot(nodes, error_1, "L_1 error", "linespoints pt 5 lw 2 lc rgb '#ff7f0e'");
    num::plt::title("Talbot convergence in the node count (t = 1)");
    num::plt::xlabel("nodes");
    num::plt::ylabel("error against the Krylov reference");
    num::plt::semilogy();
    num::plt::legend();
}

void plot_error_by_time(const num::mat &Q, const num::hessenberg_resolvent_solver &solver,
                        const num::vec &p0) {
    const num::vec times = num::logspace(-2.0, 1.0, 25);
    num::array<double> error_8, error_14, error_24;
    for (double t : times) {
        const num::vec exact = reference(Q, p0, t);
        error_8.push_back(max_error(talbot(solver, p0, t, 8), exact));
        error_14.push_back(max_error(talbot(solver, p0, t, 14), exact));
        error_24.push_back(max_error(talbot(solver, p0, t, 24), exact));
    }

    num::plt::plot(times, error_8, "M = 8", "lines lw 2 lc rgb '#d62728'");
    num::plt::plot(times, error_14, "M = 14", "lines lw 2 lc rgb '#2ca02c'");
    num::plt::plot(times, error_24, "M = 24", "lines lw 2 lc rgb '#9467bd'");
    num::plt::title("Error against time");
    num::plt::xlabel("time");
    num::plt::ylabel("L_inf error");
    num::plt::loglog();
    num::plt::legend();
}

void plot_ranked_density(const num::hessenberg_resolvent_solver &solver, const num::vec &p0,
                         const num::vec &exact) {
    num::array<num::idx> order(exact.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](num::idx i, num::idx j) { return exact[i] > exact[j]; });

    const num::vec p14 = talbot(solver, p0, 1.0, 14);
    num::array<double> rank(exact.size()), exact_sorted(exact.size()), talbot_sorted(exact.size());
    for (num::idx k = 0; k < exact.size(); ++k) {
        rank[k] = static_cast<double>(k + 1);
        exact_sorted[k] = exact[order[k]];
        talbot_sorted[k] = p14[order[k]];
    }

    num::plt::plot(rank, exact_sorted, "Krylov reference", "lines lw 3 lc rgb '#000000'");
    num::plt::plot(rank, talbot_sorted, "Talbot (M = 14)", "points pt 6 ps 0.8 lc rgb '#1f77b4'");
    num::plt::title("Rank-ordered density at t = 1");
    num::plt::xlabel("state rank");
    num::plt::ylabel("probability");
    num::plt::legend();
}

} // namespace

int main() {
    constexpr num::idx n = 120;
    num::rng64 random(12345);
    const num::mat Q = num::linear::dense_markov_generator(
        num::structures::erdos_renyi(n, 0.08, random, true, 0.5, 2.0), true);
    const num::vec p0 = num::unit_vector(n, 0);
    const num::hessenberg_resolvent_solver solver(Q);
    const num::vec exact = reference(Q, p0, 1.0);

    num::plt::subplot(1, 3);
    plot_error_by_node_count(solver, p0, exact);
    num::plt::next();
    plot_error_by_time(Q, solver, p0);
    num::plt::next();
    plot_ranked_density(solver, p0, exact);
    num::plt::savefig("talbot_vs_fsp_laplacian.png");
}
