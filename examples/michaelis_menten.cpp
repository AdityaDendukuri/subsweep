// Michaelis-Menten by a hand-written unordered loop: a distribution is swept
// through successive subnetworks (Algorithm 2), and p(t) comes from the
// Talbot inversion of the chain. The density routine is keyed by states
// rather than by walkers, so it carries no walkers and needs only the rows
// of the network; it expands the support, sheds it to capacity, and records
// one link per sweep. FSP is the reference.
#include "common/models.hpp"
#include "common/rate_matrix.hpp"
#include "fsp/fsp.hpp"
#include "markovkit/statistics.hpp"
#include "plot/plot.hpp"
#include "subsweep/subsweep.hpp"

using namespace subsweep;
using namespace subsweep::examples;

// The support and one layer of products around it.
template <typename Rates>
array<state> expanded_support(const Rates &rates, const array<state> &support) {
    key_set<state> seen;
    array<state> states;
    for (const state &x : support)
        if (seen.insert(x).second)
            num::append(states, x);
    for (const state &x : support)
        rates(x, [&](const state &y, real) {
            if (seen.insert(y).second)
                num::append(states, y);
        });
    return states;
}

int main() {
    const reaction_problem model = michaelis_menten();
    const auto rates = reaction_rate_matrix(model.system, model.rates);
    constexpr real time = 10.0;
    constexpr int sweeps = 30;
    const options settings{.capacity = 60};
    const sweep_sequence sequence =
        unordered_subsweep(rates, model.initial, sweeps, settings, {}, 42);
    const distribution density = sequence.at(time);
    const array<state> &states = density.states;
    const num::vec &probability = density.probability;

    // FSP over the same horizon as the reference.
    const fsp::fsp_problem problem{.model = model.system,
                                   .u0 = model.initial,
                                   .t0 = 0.0,
                                   .tf = time,
                                   .rates = model.rates,
                                   .bc = fsp::rect_boundary({50, 50, 50, 50})};
    const auto [reference, diagnostics] =
        fsp::solve_adaptive_fsp(problem, {.eps_dt = 0.1, .flux_tolerance = 1e-10});

    const char *names[] = {"S", "E", "C", "P"};
    num::plt::subplot(2, 2);
    for (idx species = 0; species < 4; ++species) {
        array<real> fsp_x, fsp_y, sweep_x, sweep_y;
        for (const auto &[count, value] :
             reference.marginal(reference.n_snapshots() - 1, species)) {
            num::append(fsp_x, count);
            num::append(fsp_y, value);
        }
        for (const auto &[count, value] :
             markovkit::marginal_distribution(states, probability, species)) {
            num::append(sweep_x, count);
            num::append(sweep_y, value);
        }
        num::plt::plot(fsp_x, fsp_y, "FSP", "lines lw 2");
        num::plt::plot(sweep_x, sweep_y, "Unordered subsweep", "boxes");
        num::plt::xlabel(names[species]);
        num::plt::ylabel("probability");
        num::plt::legend();
        if (species < 3)
            num::plt::next();
    }
    num::plt::savefig("michaelis_menten.png");
}
