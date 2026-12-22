#include "proofline/kernels/timing_features.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using Pair = std::array<double, 2>;
using Triple = std::array<double, 3>;
using Quad = std::array<double, 4>;
using Five = std::array<double, 5>;
using Six = std::array<double, 6>;
using Count = occupancy::Count;
using TileRow = std::tuple<double, double, double, Count, Count, Count, Count, bool>;

std::tuple<double, double, double, double>
pack(const launch::Factors& features) {
    return {features[0], features[1], features[2], features[3]};
}
} // namespace

void
bind_timing_features(py::module_& m) {
    namespace cost = kernels::timing;
    m.def("normalize", [](const Quad& raw, double wall) {
        return pack(cost::normalize(raw, wall));
    });
    m.def(
        "generic",
        [](const Pair& time, double launch_cap, double compute_ratio, double cache_ratio) {
            return pack(
                cost::generic(
                    std::make_from_tuple<cost::Budget>(time),
                    launch_cap,
                    compute_ratio,
                    cache_ratio
                )
            );
        }
    );
    m.def(
        "matrix",
        [](const Pair& time, const Six& problem, const Five& machine, const Quad& traffic) {
            return pack(
                cost::matrix(
                    std::make_from_tuple<cost::Budget>(time),
                    std::make_from_tuple<launch::Problem>(problem),
                    std::make_from_tuple<launch::Machine>(machine),
                    std::make_from_tuple<cost::MatrixTraffic>(traffic)
                )
            );
        }
    );
    m.def(
        "attention",
        [](const Pair& time,
           const Triple& rates,
           const Six& shape,
           const Triple& estimate,
           const Pair& cache,
           double capacity) {
            return pack(
                cost::attention(
                    std::make_from_tuple<cost::Budget>(time),
                    std::make_from_tuple<cost::Rates>(rates),
                    std::make_from_tuple<cost::Attention>(shape),
                    std::make_from_tuple<cost::AttentionTiming>(estimate),
                    std::make_from_tuple<cost::Cache>(cache),
                    capacity
                )
            );
        }
    );
    m.def("experts", [](const Pair& time, const Triple& rates, const Five& shape, double fraction) {
        return pack(
            cost::experts(
                std::make_from_tuple<cost::Budget>(time),
                std::make_from_tuple<cost::Rates>(rates),
                std::make_from_tuple<cost::Experts>(shape),
                fraction
            )
        );
    });
    m.def(
        "reduction",
        [](const Pair& time, const Triple& rates, const Quad& shape, double fraction) {
            return pack(
                cost::reduction(
                    std::make_from_tuple<cost::Budget>(time),
                    std::make_from_tuple<cost::Rates>(rates),
                    std::make_from_tuple<cost::Reduction>(shape),
                    fraction
                )
            );
        }
    );
    m.def(
        "neighbor",
        [](const Six& problem,
           const Five& machine,
           const occupancy::Limits& limits,
           double sms,
           double launch_us,
           const TileRow& tile,
           const std::array<double, 7>& penalties,
           const std::vector<double>& depth) {
            const auto [overhead, allowance, spill, floor, recovered, hit, bonus] = penalties;
            const cost::Estimate estimate = cost::neighbor(
                std::make_from_tuple<launch::Problem>(problem),
                std::make_from_tuple<launch::Machine>(machine),
                limits,
                sms,
                launch_us,
                std::make_from_tuple<cost::Tile>(tile),
                {overhead, allowance, spill, floor, recovered, hit, bonus, depth}
            );
            return std::make_tuple(
                estimate.predicted_us(),
                estimate.shared_kib,
                estimate.registers,
                pack(estimate.features)
            );
        }
    );
}
} // namespace proofline::bindings
