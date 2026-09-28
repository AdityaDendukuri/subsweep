// the chain of a reversible graph Laplacian, written as a rate oracle by hand
#pragma once

#include "paper_figs/common/models.hpp"
#include "stochastic/categorical.hpp"
#include "subsweep/subnetwork.hpp"

namespace subsweep::examples {

// L is a symmetric graph Laplacian and h = sqrt(pi). The chain moves from a
// to b at rate -L(a,b) h_b / h_a. A state is a vertex, held as a one-count state.
//
// The public members are the rate oracle, which is all a chain implements
class laplacian_chain {
  public:
    laplacian_chain(const num::spmat &laplacian, view<const real> h) : L_(laplacian), h_(h) {}

    // the transitions a -> b into D, from the off-diagonal entries of row a of L
    [[nodiscard]] array<std::pair<idx, real>> outgoing(const state &x,
                                                       const subnetwork<state> &D) const {
        array<std::pair<idx, real>> result;
        for (const auto &[y, rate] : transitions(x)) {
            if (const auto j = D.find(y)) {
                result.push_back({*j, rate});
            }
        }
        return result;
    }

    // the transitions a -> b from D. L is symmetric, so row b lists b's
    // neighbors a, and L(b,a) = L(a,b)
    [[nodiscard]] array<std::pair<idx, real>> incoming(const state &x,
                                                       const subnetwork<state> &D) const {
        idx b = static_cast<idx>(x[0]);
        array<std::pair<idx, real>> result;
        for (auto k = L_.row_ptr()[b]; k < L_.row_ptr()[b + 1]; ++k) {
            idx a = static_cast<idx>(L_.col_idx()[k]);
            if (a == b) {
                continue;
            }
            if (const auto j = D.find(state{static_cast<int>(a)})) {
                real rate = -static_cast<real>(L_.values()[k]) * h_[b] / h_[a];
                if (rate > 0.0) {
                    result.push_back({*j, rate});
                }
            }
        }
        return result;
    }

    // the rate of leaving a, to any vertex
    [[nodiscard]] real total_rate(const state &x) const {
        real total = 0.0;
        for (const auto &[y, rate] : transitions(x)) {
            total += rate;
        }
        return total;
    }

    // a vertex outside D that a jumps to
    [[nodiscard]] state sample_exit(const state &x, const subnetwork<state> &D,
                                    num::rng &random) const {
        array<state> boundary;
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
    [[nodiscard]] array<std::pair<state, real>> transitions(const state &x) const {
        idx a = static_cast<idx>(x[0]);
        array<std::pair<state, real>> result;
        for (auto k = L_.row_ptr()[a]; k < L_.row_ptr()[a + 1]; ++k) {
            idx b = static_cast<idx>(L_.col_idx()[k]);
            real rate = -static_cast<real>(L_.values()[k]) * h_[b] / h_[a];
            if (b != a && rate > 0.0) {
                result.push_back({state{static_cast<int>(b)}, rate});
            }
        }
        return result;
    }

  private:
    const num::spmat &L_;
    view<const real> h_;
};

static_assert(listed_oracle<laplacian_chain, state>);

} // namespace subsweep::examples
