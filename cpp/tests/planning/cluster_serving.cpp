#include <cassert>
#include <cmath>
#include <proofline/planning/cluster_serving.hpp>

int
main() {
    using namespace proofline::planning;
    using namespace proofline::planning::serving;
    Request r{};
    r.model.layers = r.model.attention_layers = 1;
    r.model.active_params = 1e6;
    r.model.width = 512;
    r.model.activation_bytes = 2;
    r.device = {80, 100e12, 1e12, 1e-6, 64e9, 100};
    r.fabric.scale_up_size = r.fabric.ranks_per_node = 8;
    r.fabric.leaf_size = 16;
    r.fabric.scale_up = {900, 1, 0};
    r.fabric.leaf = {100, 3, 1};
    r.fabric.spine = {50, 12, 1};
    r.fabric.ecmp = r.fabric.oversubscription = 1;
    r.backbone_bytes = 1e9;
    r.kv_per_token = 65536;
    r.pool_fraction = 0.8;
    r.world_size = 8;
    r.hourly_usd_per_rank = 2;
    r.skew = 1;
    r.prefill_ep = 1;
    r.chunked = true;
    r.prefix_hit = .5;
    r.demand.histogram = {{3, 128, 64}, {1, 512, 128}};
    r.demand.arrival_cv = 1;
    r.demand.ttft_slo_ms = 1000;
    r.demand.tpot_slo_ms = 10;
    r.demand.depth = {{1, .9}, {8, .1}};
    r.policy.decode_growth = r.policy.colocated_growth = 1.5;
    r.policy.target_utilization = .7;
    r.policy.max_utilization = .95;
    r.policy.prefix_floor = .9;
    r.policy.kv_congestion_cap = .95;
    r.policy.kv_saturation = .99;
    r.policy.pd_threshold = 1.05;
    r.policy.split_limit = 4;
    r.policy.split_fractions = {.75, .9};
    const Plan plan = plan_cluster_serving(r);
    assert(plan.traffic.prompts.mean == 224 && plan.traffic.prompts.p99 == 512);
    assert(plan.traffic.generation == 80 && plan.kv_per_request == 304 * 65536);
    assert(plan.colocated && plan.disaggregated);
    assert(plan.colocated->limit == Limit::none);
    const Disaggregated& split = *plan.disaggregated;
    assert(split.depth && split.depth->batch == split.batch && split.depth->speedup >= 1);
    assert(split.limit == Limit::none && split.kv.path == TransferPath::scale_up);
    assert(split.prefill_replicas + split.decode_replicas == 8);
    assert(std::abs(split.throughput.utilization - .7) < 1e-10);
    assert(
        std::abs(split.throughput.usd_per_million * split.throughput.output_tps - 16e6 / 3600)
        < 1e-8
    );
    r.demand.arrival_qps = 1e9;
    r.mode = Mode::disaggregated;
    const Plan saturated = plan_cluster_serving(r);
    assert(!saturated.colocated && saturated.disaggregated->kv.saturated);
    assert(!saturated.disaggregated->throughput.meets_slo);
    r.world_size = 1;
    r.backbone_bytes = 1e12;
    r.mode = Mode::automatic;
    const Plan failed = plan_cluster_serving(r);
    assert(failed.diagnostic_depth && failed.diagnostic_depth->batch == 32);
    assert(failed.colocated->limit == Limit::memory && failed.disaggregated->limit == Limit::ranks);
}
