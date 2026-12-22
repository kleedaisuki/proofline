#include "proofline/performance/silicon.hpp"

#include <array>
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline;
    using namespace proofline::performance;
    StagePolicy fusion{};
    fusion.pointwise = {"add", "relu"};
    fusion.nonlinear = {"relu"};
    fusion.pure_sfu = {"exp"};
    const std::array<Operation, 4> ops{
        {{.node = {20, {.work = 40}, {}}, .name = "mm", .kind = "gemm", .output = 12},
         {.node = {21, {.work = 40}, {}}, .name = "mm", .kind = "gemm", .output = 16},
         {.node = {25, {.work = 2}, {20, 21}},
          .name = "add",
          .kind = "pointwise",
          .activation_input = 28,
          .output = 16},
         {.node = {26, {.work = 2}, {25}}, .name = "exp", .kind = "pointwise", .output = 16}}
    };
    const auto model = model_stages(ops, fusion);
    assert(model.stages.size() == 2);
    const auto& merged = model.stages.back();
    assert(merged.node.parents == std::vector<graph::Id>{0});
    assert(merged.node.costs.traffic == 12);
    assert(merged.units == UnitMix({40, 2, 2}));
    assert(model.stage_of.at(26) == 1);
    const std::array<graph::Node, 2> costs{model.stages.front().node, merged.node};
    const graph::Boundary boundary{32, 128, 16};
    const graph::Plan plan(costs, boundary);
    resources::Device device{
        .architecture = "old",
        .channels = {{"F", 1e12}, {"F_sfu", 1e12}},
        .bandwidth = 1e12,
        .vram_bytes = 1024,
        .host_bandwidth = 1e9,
        .shared_bytes = 64 * 1024,
    };
    const resources::ResourceProfile original(device, {});
    device.channels.emplace("supports_bf16", 1.);
    const resources::ResourceProfile accelerated(device, {});
    const SiliconPolicy
        policy{{"old"}, {"fp8"}, {"fp4"}, .9, 7e9, 3, 2, 4, 2, 16384, 3, 16, 128, 8192, .5};
    const std::array<SiliconRequest, 2> batch{
        {{plan, model.demand, boundary, original, .125, "bf16"},
         {plan, model.demand, boundary, accelerated, .125, "bf16"}}
    };
    const auto results = compare_hardware(batch, policy, graph::Phase::TrainStore, "fp8", 2048);
    assert(results[0].effective_format == "fp16" && results[1].effective_format == "bf16");
    assert(results[0].cost.tensor == 240);
    assert(results[0].cost.spill > 0 && results[0].dominant_wall == "pcie_offload");
    assert(results[0].floor_us == results[0].cost.spill_us);
}
