#include "proofline/performance/resource_study.hpp"
#include "proofline/formula.hpp"

#include <array>
#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::performance;
using proofline::expression::input;

ResourceProgram
study() {
    return {
        .name = "transfer",
        .machine_fields = {"links"},
        .machines = {{"dual", "fp32", {2}}, {"single", "fp32", {1}}},
        .case_fields = {"rate", "delay"},
        .cases = {{"slow", {8, 0.5}}, {"fast", {16, 0.25}}},
        .inputs = {{"bytes", {0, 16, 32}}},
        .definitions =
            {{"effective", input("lanes").compile()},
             {"lanes", (input("links") * input("rate")).compile()}},
        .requirements = {{"nonzero", input("bytes").compile()}},
        .resources = {{"channel", input("effective").compile()}},
        .stages =
            {{.name = "finish", .after = {"copy"}, .latency = input("delay").compile()},
             {.name = "copy", .demand = {{"channel", input("bytes").compile()}}}},
        .metrics = {{"total", input("latency_s").compile()}},
        .objectives = {{"total", Goal::Minimize}}
    };
}
} // namespace

int
main() {
    using namespace proofline::performance;
    const ResourceStudy compiled(study());
    const StudyResult all = compiled.solve();
    const StudyLayout& layout = all.layout();
    assert(layout.stages == StudyNames({"copy", "finish"}));
    assert(layout.definitions == StudyNames({"lanes", "effective"}));
    assert(all.points().evaluated == 12 && all.points().feasible == 8);
    assert(all.points().frontier == std::vector<std::size_t>{4});
    const std::size_t latency = layout.slot("latency_s").value();
    assert(all.points().rows[4].frame.at(latency) == 0.75);
    assert(all.points().rows[4].frame.at(layout.slot("links").value()) == 2);
    assert(!layout.slot("unregistered"));
    assert(all.points().rows[0].frame.size() <= latency);
    assert(all.points().rows[0].frame.size() == 6);
    assert(all.scenario(4).case_name == "fast" && all.scenario(4).device == "dual");
    assert(all.scenario(6).case_name == "slow" && all.scenario(6).device == "single");
    const StudyResult subset = compiled.solve({{"bytes", {8}}}, true);
    assert(subset.points().rows.size() == 1 && subset.points().rows[0].id == 1);
    assert(subset.points().rows[0].frame.back() == 0.5);
    assert(subset.scenario(1).case_name == "fast");
    const StudyResult held = ResourceStudy(study()).solve();
    assert(held.layout().name == "transfer" && held.scenario(1).case_name == "slow");
    ResourceProgram cycle = study();
    cycle.stages[1].after = {"finish"};
    try {
        const ResourceStudy invalid(std::move(cycle));
        return 1;
    } catch (const std::invalid_argument& error) {
        assert(
            std::string(error.what()).find("cycle: finish -> copy -> finish") != std::string::npos
        );
    }
}
