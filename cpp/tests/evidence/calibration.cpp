#include <array>
#include <cassert>
#include <cmath>
#include <proofline/calibration.hpp>
#include <proofline/decimal.hpp>

int
main() {
    using namespace proofline::calibration;
    using proofline::decimal::round_scaled;
    assert(round_scaled(2.675, 100.) == 2.67);
    assert(round_scaled(0.125, 100.) == 0.12);
    assert(round_scaled(-0.375, 100.) == -0.38);
    assert(round_scaled(1e308, 1e6) == 1e308);
    constexpr Constraints policy{0.1, 20.0, 0.05, 20.0};
    const std::array<Sample, 4> affine{{{10, 15}, {20, 28}, {30, 41}, {40, 54}}};
    const Scores scores = cross_validate(affine, policy);
    assert(scores.affine.scale == 1.3);
    assert(scores.affine.offset == 2.0);
    assert(scores.affine.loo_mape < 1e-11);
    assert(scores.median.loo_mape > scores.affine.loo_mape);
    const std::array<Sample, 4> extreme{{{1e-200, 1e200}, {2e-200, 2e200}, {1e308, 1e308}, {1, 1}}};
    const Scores bounded = cross_validate(extreme, policy);
    assert(std::isfinite(bounded.affine.loo_mape));
    const std::array<Candidate, 5> partial{
        {{0, 1.0, 0.0},
         {0, 1.0, std::nullopt},
         {0, 2.0, std::nullopt},
         {1, 1.0, 1.0},
         {1, 1.0, std::nullopt}}
    };
    const Frontier frontier = classify(partial);
    assert(frontier.optimal == std::vector<std::size_t>{0});
    assert(frontier.dominated == std::vector<std::size_t>{2});
}
