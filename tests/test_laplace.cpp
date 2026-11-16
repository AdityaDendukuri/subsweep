// contour-independent composition of local Laplace transforms

#include "check.hpp"
#include "quadrature/talbot.hpp"
#include <cmath>
#include <subsweep.hpp>

using namespace subsweep;

int main() {
    array<idx> row{0}, column{0};
    array<real> value{2.0};
    array<sweep_transform> transforms;
    transforms.push_back({num::spmat::from_triplets(1, 1, row, column, value)});

    constexpr real time = 0.7;
    const auto nodes = num::real_talbot_contour(time, 24);
    array<num::vec<real>> p = inverse_laplace(transforms, 0, nodes);
    check::close(p[0][0], std::exp(-2.0 * time),
                 "Laplace reconstruction: one-state survival probability", 1e-10);

    array<sweep_transform> composed;
    value[0] = 2.0;
    num::spmat R0 = num::spmat::from_triplets(1, 1, row, column, value);
    value[0] = 3.0;
    num::spmat T = num::spmat::from_triplets(1, 1, row, column, value);
    value[0] = 5.0;
    num::spmat R1 = num::spmat::from_triplets(1, 1, row, column, value);
    composed.push_back({std::move(R0), std::move(T)});
    composed.push_back({std::move(R1)});

    p = inverse_laplace(composed, 0, nodes);
    check::close(p[0][0], std::exp(-2.0 * time), "Laplace composition: first sweep", 1e-10);
    check::close(p[1][0], std::exp(-2.0 * time) - std::exp(-5.0 * time),
                 "Laplace composition: transferred second sweep", 1e-10);

    return check::report("Laplace reconstruction");
}
