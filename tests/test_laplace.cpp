/// @file tests/test_laplace.cpp
/// @brief Contour-independent composition of local Laplace transforms.

#include "check.hpp"
#include "quadrature/talbot.hpp"
#include <cmath>
#include <subsweep.hpp>

using namespace subsweep;

int main() {
    array<idx> row{0}, column{0};
    array<real> value{2.0};
    laplace_stage stage(num::spmat::from_triplets(1, 1, row, column, value));
    array<laplace_stage> stages;
    stages.push_back(std::move(stage));

    auto talbot = [](real time, auto visit) {
        num::inverse_laplace_accumulate(time, 24, std::move(visit));
    };
    constexpr real time = 0.7;
    array<num::vec> p = reconstruct_laplace(stages, 0, time, talbot);
    check::close(p[0][0], std::exp(-2.0 * time),
                 "Laplace reconstruction: one-state survival probability", 1e-10);

    array<laplace_stage> composed;
    value[0] = 2.0;
    num::spmat R0 = num::spmat::from_triplets(1, 1, row, column, value);
    value[0] = 3.0;
    num::spmat T = num::spmat::from_triplets(1, 1, row, column, value);
    value[0] = 5.0;
    num::spmat R1 = num::spmat::from_triplets(1, 1, row, column, value);
    composed.emplace_back(std::move(R0), std::move(T));
    composed.emplace_back(std::move(R1));

    p = reconstruct_laplace(composed, 0, time, talbot);
    check::close(p[0][0], std::exp(-2.0 * time), "Laplace composition: first stage", 1e-10);
    check::close(p[1][0], std::exp(-2.0 * time) - std::exp(-5.0 * time),
                 "Laplace composition: transferred second stage", 1e-10);

    return check::report("Laplace reconstruction");
}
