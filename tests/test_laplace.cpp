// contour-independent composition of local Laplace transforms

#include "check.hpp"
#include "quadrature/talbot.hpp"
#include <cmath>
#include <subsweep.hpp>

using namespace subsweep;

int main() {
    constexpr real time = 0.7;
    const auto nodes = num::real_talbot_contour(time, 24);
    const array<sweep_transform> nonsymmetric{
        {num::spmat::from_triplets(2, 2, array<idx>{0, 0, 1}, array<idx>{0, 1, 1},
                                  array<real>{2.0, -1.0, 5.0})}};
    const real first_state = std::exp(-2.0 * time);
    const real second_state = (first_state - std::exp(-5.0 * time)) / 3.0;
    for (auto options : {resolvent_options{}, resolvent_options{.dense_limit = 0}}) {
        const auto p = inverse_laplace(nonsymmetric, 0, nodes, options);
        check::close(p[0][0], first_state, "Laplace reconstruction: initial state", 1e-10);
        check::close(p[0][1], second_state, "Laplace reconstruction: downstream state", 1e-10);
    }

    array<idx> row{0}, column{0};
    array<real> value{2.0};
    array<sweep_transform> composed;
    num::spmat R0 = num::spmat::from_triplets(1, 1, row, column, value);
    value[0] = 3.0;
    num::spmat T = num::spmat::from_triplets(1, 1, row, column, value);
    value[0] = 5.0;
    num::spmat R1 = num::spmat::from_triplets(1, 1, row, column, value);
    composed.push_back({std::move(R0), std::move(T)});
    composed.push_back({std::move(R1)});

    const auto p = inverse_laplace(composed, 0, nodes);
    check::close(p[0][0], std::exp(-2.0 * time), "Laplace composition: first sweep", 1e-10);
    check::close(p[1][0], std::exp(-2.0 * time) - std::exp(-5.0 * time),
                 "Laplace composition: transferred second sweep", 1e-10);

    const array<real> times{0.2, 0.7, 1.3};
    array<array<num::contour_node>> contours;
    for (real t : times)
        contours.push_back(num::real_talbot_contour(t, 24));
    const auto batch = inverse_laplace_batch(composed, 0, contours);
    const auto sparse = inverse_laplace_batch(composed, 0, contours, {.dense_limit = 0});
    for (idx i = 0; i < times.size(); ++i) {
        check::close(batch[i][0][0], std::exp(-2.0 * times[i]),
                     "Batched Laplace reconstruction: first sweep", 1e-10);
        check::close(batch[i][1][0], std::exp(-2.0 * times[i]) - std::exp(-5.0 * times[i]),
                     "Batched Laplace reconstruction: transferred second sweep", 1e-10);
        for (idx sweep = 0; sweep < composed.size(); ++sweep)
            check::close(sparse[i][sweep][0], batch[i][sweep][0],
                         "KLU and Hessenberg agree across contours", 1e-10);
    }

    return check::report("Laplace reconstruction");
}
