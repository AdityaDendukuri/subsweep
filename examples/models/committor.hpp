// the chain of a reversible graph Laplacian, written as a rate oracle by hand
#pragma once

#include "container/util/math.hpp"
#include "io/json.hpp"
#include "io/sparse_json.hpp"
#include "stochastic/categorical.hpp"
#include "subsweep/subnetwork.hpp"
#include <array>
#include <string>

namespace subsweep::examples {

// L is a symmetric graph Laplacian and h = sqrt(pi). The chain moves from a
// to b at rate -L(a,b) h_b / h_a. A state is a vertex, held as a one-count state.
//
// The public members are the rate oracle, which is all a chain implements
class laplacian_chain {
  public:
    laplacian_chain(const num::spmat &laplacian, view<const real> h) : L_(laplacian), h_(h) {}

    [[nodiscard]] auto add_to_subnetwork(const state<1> &x, const subnetwork<state<1>> &D) const {
        return std::tuple{total_rate(x), outgoing(x, D), incoming(x, D)};
    }

    // a vertex exterior to D that a jumps to
    [[nodiscard]] state<1> sample_exterior(const state<1> &x, idx, const subnetwork<state<1>> &D,
                                           num::rng &random) const {
        array<state<1>> boundary;
        array<real> weight;
        for (const auto &[y, rate] : transitions(x)) {
            if (!D.find(y)) {
                boundary.push_back(y);
                weight.push_back(rate);
            }
        }
        return boundary[num::sample_categorical(view<const real>(weight), random)];
    }

    // every transition out of a: the off-diagonal entries of row a of L
    [[nodiscard]] array<std::pair<state<1>, real>> transitions(const state<1> &x) const {
        idx a = static_cast<idx>(x[0]);
        array<std::pair<state<1>, real>> result;
        for (auto k = L_.row_ptr()[a]; k < L_.row_ptr()[a + 1]; ++k) {
            idx b = static_cast<idx>(L_.col_idx()[k]);
            real rate = -static_cast<real>(L_.values()[k]) * h_[b] / h_[a];
            if (b != a && rate > 0.0) {
                result.push_back({state<1>{static_cast<int>(b)}, rate});
            }
        }
        return result;
    }

    [[nodiscard]] real stationary_weight(const state<1> &x) const {
        const real h = h_[static_cast<idx>(x[0])];
        return h * h;
    }

  private:
    [[nodiscard]] num::real total_rate(const state<1> &x) const {
        real total = 0.0;
        for (const auto &transition : transitions(x)) {
            total += transition.second;
        }
        return total;
    }

    [[nodiscard]] num::array<std::pair<num::idx, num::real>>
    outgoing(const state<1> &x, const subnetwork<state<1>> &D) const {
        array<std::pair<idx, real>> rates;
        for (const auto &[y, rate] : transitions(x)) {
            if (const auto j = D.find(y)) {
                rates.push_back({*j, rate});
            }
        }
        return rates;
    }

    [[nodiscard]] num::array<std::pair<num::idx, num::real>>
    incoming(const state<1> &x, const subnetwork<state<1>> &D) const {
        idx b = static_cast<idx>(x[0]);
        array<std::pair<idx, real>> rates;
        for (auto k = L_.row_ptr()[b]; k < L_.row_ptr()[b + 1]; ++k) {
            idx a = static_cast<idx>(L_.col_idx()[k]);
            if (a == b) {
                continue;
            }
            if (const auto j = D.find(state<1>{static_cast<int>(a)})) {
                real rate = -static_cast<real>(L_.values()[k]) * h_[b] / h_[a];
                if (rate > 0.0) {
                    rates.push_back({*j, rate});
                }
            }
        }
        return rates;
    }

    const num::spmat &L_;
    view<const real> h_;
};

static_assert(listed_oracle<laplacian_chain, state<1>>);

constexpr idx committor_count = 5;

struct laplacian_problem {
    num::spmat laplacian;
    array<real> h;
    array<array<real>> committors;
    std::array<idx, committor_count> starts; // the state of largest committor per basin
};

inline laplacian_problem load_laplacian(const std::string &path) {
    auto data = num::io::read_json(path);
    laplacian_problem problem{num::io::sparse_matrix(data.at("L")),
                              num::io::json_vector<real>(data.at("h")),
                              num::io::json_matrix<real>(data.at("C")),
                              {}};
    for (idx basin = 0; basin < committor_count; ++basin) {
        problem.starts[basin] = num::argmax(problem.laplacian.n_rows(), [&](idx state) {
            return problem.committors[state][basin];
        });
    }
    return problem;
}

} // namespace subsweep::examples
