#include "proofline/program.hpp"
#include "proofline/formula.hpp"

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
    // Two contexts, a slow axis and a fast axis. Only the direct inputs
    // of "page" are stable within each run of three rows. The last row
    // fails its precondition and must not overwrite any cached value.
    using proofline::expression::input;
    const std::array<std::string, 3> parameters{"context", "page_size", "copies"};
    const std::array<std::string, 4> extended{"context", "page_size", "copies", "page"};
    const auto copies = input("copies");
    const auto bytes = input("page") * copies;
    const Plan pages(
        {.parameters = 3,
         .definitions =
             {{"page", (input("context") * input("page_size")).compile().bind(parameters)},
              {"batch_bytes", bytes.compile().bind(extended)}},
         .requirements = {{"active", copies.compile().bind(extended)}},
         .stages = {{.name = "copy", .latency = bytes.compile().bind(extended)}},
         .objectives = {{3, false}}}
    );
    const std::array<Axis, 2> sizes{Axis{7., 2., 2.}, Axis{1., 4., 0.}};
    const Solution grid = pages.run(links, sizes);
    assert(grid.evaluated == 18 && grid.rejected[0] == 6);
    for (const Record& row : grid.rows) {
        const double page = links[row.id / 9][0] * sizes[0][row.id / 3 % 3];
        assert(row.frame[3] == page);
        assert(row.frame[4] == page * sizes[1][row.id % 3]);
    }
    const Solution ties = pages.run(links, sizes, true);
    assert((ties.frontier == std::vector<Index>{3, 4, 6, 7}));
    for (const Record& row : ties.rows)
        assert(row.frame == grid.rows[row.id].frame);

    // Empty axes still advance the context, and an error in a later
    // iteration must name the exact candidate and formula.
    const std::array<Axis, 2> contexts{Axis{1., 5., 1.}, Axis{2., 5., 1.}};
    const Solution fixed = pages.run(contexts, {});
    assert(fixed.rows[0].frame[3] == 5 && fixed.rows[1].frame[3] == 10);
    const Plan failing(
        {.parameters = 3,
         .definitions = {{"inverse", (1. / copies).compile().bind(parameters)}},
         .stages = {{.name = "work", .latency = literal(1.)}},
         .objectives = {{3, false}}}
    );
    try {
        (void)failing.run(links, sizes, true);
        return 1;
    } catch (const std::invalid_argument& error) {
        assert(std::string(error.what()).starts_with("candidate 2: inverse"));
    }
    model.stages[0].after = {2};
    try {
        const Plan invalid(model);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
