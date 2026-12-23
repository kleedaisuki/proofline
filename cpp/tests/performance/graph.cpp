#include "proofline/graph.hpp"

#include <array>
#include <stdexcept>

namespace {
using namespace proofline::graph;

void
check(bool condition) {
    if (!condition) {
        throw std::runtime_error("graph cost invariant failed");
    }
}

void
malformed(std::vector<Node> nodes) {
    try {
        const Plan plan(nodes, {});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("malformed graph accepted");
}
} // namespace

int
main() {
    using namespace proofline::graph;
    const Machine device{1., 1., 1., 0.};
    const std::vector<Node> diamond{
        {0, {}, {}},
        {1, {.steps = 3., .gradient_steps = 1.}, {0}},
        {2, {.steps = 1., .gradient_steps = 6.}, {0}},
        {3, {}, {1, 2}},
    };
    const Plan model(diamond, {});
    const Estimate train = model.evaluate(device, Phase::TrainStore);
    check(train.forward_steps == 5. && train.backward_steps == 8. && train.steps == 13.);
    check(train.floor == 13. && train.stages == 15.);
    const std::vector<Node> reordered{
        {50, diamond[3].costs, {20, 40}},
        {10, diamond[0].costs, {}},
        {40, diamond[2].costs, {10}},
        {20, diamond[1].costs, {10}},
    };
    check(Plan(reordered, {}).evaluate(device, Phase::TrainStore).floor == train.floor);
    const std::array<Machine, 2> sweep{device, Machine{1., 1., 0.5, 0.}};
    const auto results = model.sweep(sweep, Phase::Forward);
    check(results[0].floor == 5. && results[1].floor == 2.5);
    check(model.evaluate(device, Phase::PersistentForward).floor == 1.);
    check(model.evaluate(device, Phase::PersistentTrain).floor == 2.);
    check(Plan({}, {}).evaluate(device, Phase::Forward).floor == 0.);

    const std::array<Node, 1> checkpoint{
        {{0, {.work = 4., .saved_bytes = 4., .recompute_work = 4.}, {}}}
    };
    const Plan plan(checkpoint, {});
    check(plan.evaluate(device, Phase::TrainRemat).work == 8.);
    check(plan.evaluate({1., 4., 1., 0.}, Phase::TrainRemat).work == 4.);
    malformed({{0, {}, {1}}, {1, {}, {0}}});
    malformed({{2, {}, {99}}});
    malformed({{1, {}, {}}, {1, {}, {}}});
    malformed({{0, {.work = -1.}, {}}});
}
