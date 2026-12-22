#include "proofline/program.hpp"

#include <array>
#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::program;
using proofline::expression::Instruction;

Expression
literal(double value) {
    return Expression(std::to_string(value), {}, std::array{Instruction{"literal", value}});
}

Expression
load(std::string name, std::size_t index) {
    std::vector<std::string> symbols{"bandwidth", "bytes"};
    return Expression(
        std::move(name),
        std::move(symbols),
        std::array{Instruction{"load", static_cast<double>(index)}}
    );
}
} // namespace

int
main() {
    using namespace proofline::program;
    // Two independent DMA users feed a latency-only join. A resource and a
    // dependency can each be the active constraint at different batch sizes.
    Model model{
        .parameters = 2,
        .requirements = {{"active", load("bytes", 1)}},
        .rates = {{"dma", load("bandwidth", 0)}},
        .stages =
            {{.name = "host", .demand = {{0, load("bytes", 1)}}},
             {.name = "peer", .demand = {{0, load("bytes", 1)}}},
             {.name = "join", .after = {0, 1}, .latency = literal(1.0)}},
        .objectives = {{2, false}}
    };
    const Plan plan(model);
    const std::array<Axis, 2> links{Axis{2.0}, Axis{8.0}};
    const std::array<Axis, 1> batches{Axis{4.0, 0.0, 1.0}};
    const Solution all = plan.run(links, batches);
    assert(all.evaluated == 6 && all.feasible == 4 && all.rejected[0] == 2);
    assert(all.rows[0].binding_resource == 0 && all.rows[0].frame[2] == 4.0);
    assert(all.rows[1].frame.size() == 2 && all.rows[1].critical_path.empty());
    assert(!all.rows[2].binding_resource && all.rows[2].frame[2] == 1.5);
    const Solution best = plan.run(links, batches, true);
    assert(best.rows.size() == 1 && best.rows[0].id == 5 && best.frontier == all.frontier);
    assert(best.rows[0].frame == all.rows[5].frame && best.rows[0].frame[2] == 1.125);
    model.stages[0].after = {2};
    try {
        const Plan invalid(model);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
