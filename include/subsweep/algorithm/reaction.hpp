// A system from a reaction network. A network knows its predecessors: the
// states that react into x are x - change[r], so the rates into a new slot
// cost one propensity per reaction instead of a scan over every state
// present, which is what row_system must do for a model given only by its
// rows.
//
// A reaction_model supplies the network and nothing else. `level(x)` and
// `stationary(x)` are optional; the block regime needs the first and the
// reversible factor the second.
#pragma once

#include "subsweep/algorithm/system.hpp"
#include "stochastic/categorical.hpp"
#include "stochastic/rng.hpp"
#include <concepts>
#include <stdexcept>
#include <utility>

namespace subsweep {

template <typename M>
concept reaction_model = requires(const M &m, const typename M::state_type &x, idx r) {
    typename M::state_type;
    { m.reactions() } -> std::convertible_to<idx>;
    { m.propensity(x, r) } -> std::convertible_to<real>;
    { m.product(x, r) } -> std::same_as<typename M::state_type>;  // x + change[r]
    { m.reactant(x, r) } -> std::same_as<typename M::state_type>; // x - change[r]
};

// A system carrying its walkers over a reaction network.
template <reaction_model M> class reaction_walkers {
  public:
    using model_type = M;
    using state_type = typename M::state_type;

    reaction_walkers(M model, idx walkers, unsigned seed = 42) : model_(std::move(model)) {
        for (idx w = 0; w < walkers; ++w)
            random_.emplace_back(seed + static_cast<unsigned>(w));
    }

    [[nodiscard]] const M &model() const { return model_; }
    [[nodiscard]] idx size() const { return states_.size(); }
    [[nodiscard]] const state_type &state(idx slot) const { return states_[slot]; }
    [[nodiscard]] num::rng &random(idx walker) { return random_[walker]; }

    // The slot for x, new unless present, with its total rate, its rates to
    // the slots present, and their rates to it.
    grown_state place(const state_type &x) {
        grown_state g;
        if (const auto found = slot_of_.find(x); found != slot_of_.end()) {
            g.slot = found->second;
            return g;
        }
        g.slot = states_.size();
        g.fresh = true;
        if constexpr (requires { model_.level(x); })
            g.level = static_cast<idx>(model_.level(x));
        if constexpr (requires { model_.stationary(x); })
            g.stationary = model_.stationary(x);
        for (idx r = 0; r < model_.reactions(); ++r) {
            const real rate = model_.propensity(x, r);
            g.total_rate += rate;
            if (const auto found = slot_of_.find(model_.product(x, r));
                rate > 0.0 && found != slot_of_.end())
                num::append(g.row, found->second, rate);
            const state_type from = model_.reactant(x, r);
            if (const auto found = slot_of_.find(from); found != slot_of_.end())
                if (const real into = model_.propensity(from, r); into > 0.0)
                    num::append(g.column, found->second, into);
        }
        slot_of_.emplace(x, g.slot);
        num::append(states_, x);
        return g;
    }

    // One reaction of slot `from` whose product lies outside the slots
    // [0, n), sampled with the walker's own stream and placed.
    grown_state enter(idx walker, idx from, idx n) {
        array<idx> reactions;
        array<real> weights;
        for (idx r = 0; r < model_.reactions(); ++r) {
            const real rate = model_.propensity(states_[from], r);
            const auto found = slot_of_.find(model_.product(states_[from], r));
            if (rate > 0.0 && (found == slot_of_.end() || found->second >= n)) {
                num::append(reactions, r);
                num::append(weights, rate);
            }
        }
        if (reactions.empty())
            throw std::runtime_error("enter was asked for an exit of a state that has none");
        const idx r =
            reactions[num::sample_categorical(view<const real>(weights), random_[walker])];
        return place(model_.product(states_[from], r));
    }

    // Every product of `from` not yet present, placed and handed to `visit`.
    template <typename Visit> void expand(idx from, Visit &&visit) {
        array<state_type> products;
        for (idx r = 0; r < model_.reactions(); ++r)
            if (model_.propensity(states_[from], r) > 0.0)
                num::append(products, model_.product(states_[from], r));
        for (const state_type &y : products)
            if (!slot_of_.contains(y))
                visit(place(y));
    }

    void discard(idx j) { // the last slot moves into j
        slot_of_.erase(states_[j]);
        if (j + 1 != states_.size()) {
            states_[j] = states_.back();
            slot_of_[states_[j]] = j;
        }
        states_.pop_back();
    }

  private:
    M model_;
    array<num::rng> random_;
    array<state_type> states_;
    table<state_type, idx> slot_of_;
};

// The rows of a reaction model as a callback r(x, visit), which is what
// `restriction` takes when a whole subnetwork is built at once. The model is
// copied into the callback, since a model is a description rather than a
// store and callers build it in the argument.
template <reaction_model M> [[nodiscard]] auto rows_of(M model) {
    return [model = std::move(model)](const typename M::state_type &x, auto &&visit) {
        for (idx r = 0; r < model.reactions(); ++r)
            if (const real rate = model.propensity(x, r); rate > 0.0)
                visit(model.product(x, r), rate);
    };
}

// A system that also exposes the network behind it, for an algorithm that
// wants the reactions and not only the slots.
template <typename S>
concept reaction_system = system<S> && requires(S &s) {
    typename S::state_type;
    { s.model() } -> std::convertible_to<const typename S::model_type &>;
} && reaction_model<typename S::model_type>;

} // namespace subsweep
