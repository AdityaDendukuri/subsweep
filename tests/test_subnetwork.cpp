/// @file tests/test_subnetwork.cpp
/// @brief Construction and indexing of a finite subnetwork.

#include "check.hpp"
#include "models.hpp"

using namespace subsweep;
using namespace fixtures;

struct direct_matrix_rates {
    mutable idx exterior_enumerations = 0;
    mutable idx diagonal_evaluations = 0;
    mutable idx internal_evaluations = 0;

    template <typename Visit>
    void operator()(const counts &x, Visit &&visit) const {
        ++exterior_enumerations;
        visit(counts{x[0] + 1}, 2.0);
        visit(counts{x[0] + 100}, 1.0);
    }

    real total_rate(const counts &) const {
        ++diagonal_evaluations;
        return 3.0;
    }

    template <typename Visit>
    void internal_rates(const counts &x, view<const counts> states, Visit &&visit) const {
        ++internal_evaluations;
        counts destination{x[0] + 1};
        if (std::find(states.begin(), states.end(), destination) != states.end()) {
            visit(std::move(destination), 2.0);
        }
    }
};

static_assert(rate_matrix_source<direct_matrix_rates, counts>);

int main() {
    auto D = make_subnetwork(pure_birth(2.0), array<counts>{{0}, {1}, {2}, {2}});

    check::that(D.size() == 3, "subnetwork: duplicate states are removed");
    check::that(D.find(counts{0}) == 0, "subnetwork: first state is indexed");
    check::that(D.find(counts{2}) == 2, "subnetwork: last state is indexed");
    check::that(!D.find(counts{3}), "subnetwork: boundary state is absent");

    num::vec diagonal = total_rates(D.matrix());
    num::vec w = exit_rates(D.matrix());
    for (real value : diagonal) {
        check::close(value, 2.0, "subnetwork: diagonal stores the total rate");
    }
    check::close(w[0], 0.0, "subnetwork: first row has no boundary rate");
    check::close(w[1], 0.0, "subnetwork: middle row has no boundary rate");
    check::close(w[2], 2.0, "subnetwork: final row has the boundary rate");

    num::mat R(2, 2, 0.0);
    R(0, 0) = 2.0;
    R(0, 1) = -1.0;
    R(1, 1) = 3.0;
    subnetwork dense_D(array<counts>{{0}, {1}}, std::move(R));
    auto dense_Z = num::lu(dense_D.matrix(), num::no_pivot);
    num::vec dense_w = exit_rates(dense_D.matrix());
    check::close(dense_w[0], 1.0, "dense subnetwork: first exit rate");
    check::close(dense_w[1], 3.0, "dense subnetwork: second exit rate");
    check::close(num::solve(dense_Z, num::vec{1.0, 1.0})[0], 2.0 / 3.0,
                 "dense subnetwork: direct solve");

    direct_matrix_rates direct_rates;
    auto direct_D = make_subnetwork(direct_rates, array<counts>{{0}, {1}});
    check::that(direct_rates.exterior_enumerations == 0,
                "subnetwork: direct matrix assembly does not enumerate the exterior");
    check::that(direct_rates.diagonal_evaluations == 2,
                "subnetwork: total rates supply the diagonal");
    check::that(direct_rates.internal_evaluations == 2,
                "subnetwork: only internal connections are requested");
    check::close(total_rates(direct_D.matrix())[0], 3.0,
                 "subnetwork: direct diagonal stores the total rate");
    check::close(exit_rates(direct_D.matrix())[0], 1.0,
                 "subnetwork: direct row retains the exterior rate");

    return check::report("subnetwork");
}
