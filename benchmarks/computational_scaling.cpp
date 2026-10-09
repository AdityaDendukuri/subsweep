// Wall time of 1,000 walker Oregonator sweeps in the block regime, with and
// without retaining the unchanged prefix of the block factorization.
#include "paper_figs/common/models.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <subsweep.hpp>

using namespace subsweep;
using namespace subsweep::examples;

namespace {

constexpr idx sweeps = 1000;
constexpr unsigned seed = 42;
using clock_type = std::chrono::steady_clock;

struct result {
    double wall = 0.0;
    double selection = 0.0;
    double factor = 0.0;
    double solves = 0.0;
    double other = 0.0;
    idx reused = 0;
    idx fresh = 0;
    double block_prefix = 0.0;
    double state_prefix = 0.0;
};

template <typename Work>
double seconds(Work &&work) {
    const auto start = clock_type::now();
    work();
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

result run(idx capacity, bool reuse) {
    auto rates = oregonator();
    sweep_settings settings{.capacity = capacity,
                            .depth = 1,
                            .negligible_rate = 1e-6,
                            .shed_by_level = true,
                            .seed = seed,
                            .sweep_limit = sweeps};
    auto select_D = capacity_selection<state<3>>(rates, settings);
    subnetwork<state<3>> D;
    std::optional<num::suffix_block_lu> Z;
    num::vec<real> u;
    state<3> current = oregonator_initial;
    num::rng random(seed);
    result measured;
    const auto start = clock_type::now();

    for (idx step = 0; step < sweeps; ++step) {
        array<std::pair<state<3>, real>> entrance{{current, 1.0}};
        measured.selection += seconds([&] {
            const subnetwork<state<3>> *previous_D = D.size() ? &D : nullptr;
            const num::vec<real> *previous_u = u.size() ? &u : nullptr;
            update_subnetwork(D, select_D(entrance, previous_D, previous_u), rates);
        });

        measured.factor += seconds([&] {
            const auto *previous = reuse && Z ? &*Z : nullptr;
            Z = num::lu(D.matrix(), num::blocks(D.levels()), previous, D.changed());
        });
        if (Z->reused()) {
            ++measured.reused;
            measured.block_prefix +=
                static_cast<double>(Z->reused_blocks) / static_cast<double>(Z->factor.blocks());
            measured.state_prefix += static_cast<double>(Z->factor.offsets[Z->reused_blocks]) /
                                     static_cast<double>(D.size());
        } else {
            ++measured.fresh;
        }

        num::mat<real> E(D.size(), 1, 0.0), U, V;
        const idx i = *D.find(current);
        E(i, 0) = 1.0;
        measured.solves += seconds([&] {
            U = num::solve(num::transpose(*Z), E);
            V = num::solve(num::transpose(*Z), U);
        });

        measured.other += seconds([&] {
            u = num::vec<real>(D.size(), 0.0);
            for (idx j = 0; j < D.size(); ++j) {
                u[j] = U(j, 0);
            }
            num::vec<real> w = exit_rates(D.matrix());
            num::vec<real> p = last_interior_law(u, w);
            const idx j = sample_last_interior_state(p, random);
            [[maybe_unused]] const real duration = V(j, 0) / U(j, 0);
            current = sample_first_exterior_state(rates, D, j, random);
        });
    }
    measured.wall = std::chrono::duration<double>(clock_type::now() - start).count();
    if (measured.reused) {
        measured.block_prefix /= static_cast<double>(measured.reused);
        measured.state_prefix /= static_cast<double>(measured.reused);
    }
    return measured;
}

result median(idx capacity, bool reuse) {
    std::array<result, 3> runs{run(capacity, reuse), run(capacity, reuse), run(capacity, reuse)};
    std::sort(runs.begin(), runs.end(),
              [](const result &a, const result &b) { return a.wall < b.wall; });
    return runs[1];
}

void fields(std::ofstream &csv, const result &r) {
    csv << ',' << r.selection << ',' << r.factor << ',' << r.solves << ',' << r.other;
}

} // namespace

int main(int argc, char **argv) {
    std::ofstream csv(argc > 1 ? argv[1] : "computational_scaling.csv");
    csv << "capacity,scratch_wall,reuse_wall,reuse_updates,fresh_factorizations,"
           "mean_block_prefix,mean_state_prefix,scratch_selection,scratch_factor,"
           "scratch_solves,scratch_other,reuse_selection,reuse_factor,reuse_solves,reuse_other\n";
    std::cout << "capacity  scratch (s)  reuse (s)  updates  fresh  block prefix  state prefix\n";
    for (idx capacity : {idx{60}, idx{120}, idx{240}, idx{360}, idx{480}, idx{600}}) {
        const result scratch = median(capacity, false);
        const result reuse = median(capacity, true);
        csv << capacity << ',' << std::setprecision(10) << scratch.wall << ',' << reuse.wall << ','
            << reuse.reused << ',' << reuse.fresh << ',' << reuse.block_prefix << ','
            << reuse.state_prefix;
        fields(csv, scratch);
        fields(csv, reuse);
        csv << '\n';
        std::cout << std::setw(8) << capacity << std::fixed << std::setprecision(4) << std::setw(13)
                  << scratch.wall << std::setw(11) << reuse.wall << std::setw(9) << reuse.reused
                  << std::setw(7) << reuse.fresh << std::setw(14) << reuse.block_prefix
                  << std::setw(14) << reuse.state_prefix << '\n';
    }
}
