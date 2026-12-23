#include "proofline/planning/saturation.hpp"

#include <cassert>

int
main() {
    using namespace proofline::planning::saturation;
    using namespace proofline::training;
    const Resources device{100, 100, 100, 128, 512, 16, 100, 500, 60, .01, .05};
    const Job seed{20, 1, 0, 0, 0, 0, 0, 0, 160, 0, 1, 2};
    const PackingPlan runs = pack(device, seed, 4, false, {6, 0.});
    assert(runs.independent.jobs == 2 && runs.packed.jobs == 3);
    assert(runs.independent.samples_per_second == 8.);
    assert(runs.curve[2].independent.spill && !runs.curve[2].packed.spill);
    assert(pack(device, seed, 4, false, {6, 1.}).independent.jobs == 1);
    Job shared_seed = seed;
    shared_seed.shared_static = 100;
    std::array<Workload, 2> streams{
        Workload{"model-a", true, 2, shared_seed},
        Workload{"model-a", true, 3, shared_seed}
    };
    const CoSchedule shared = co_schedule(device, streams, true, .01);
    assert(shared.shared_weights && shared.bound.peak == 220);
    streams[1].inference = false;
    const CoSchedule mixed = co_schedule(device, streams, true, .01);
    assert(!mixed.shared_weights && mixed.bound.peak == 320 && mixed.summary.throughput == 5.);
    streams[1] = {"model-b", true, 3, shared_seed};
    assert(!co_schedule(device, streams, true, .01).shared_weights);
    const Update update = optimizer_update(6, 12, true, 2, true);
    assert(update.state == 10 && update.traffic == 24);
    Request request{
        device,
        100,
        false,
        {20, 10, 4, 2, 1},
        update,
        {2, 1, 2, 2},
        {4, 100, 32, 4, .25, .75, 4},
        {2, true, false, false, false, true, false, 0},
        {8, 4, 104},
        {16, 5, 204},
        1,
        {{1, 2, 4, 8}, .9, 2, 2, .5, .5, 1.5, .1, .1},
        {.005, 2, 2, .5, .01, .01, .01, 100},
        seed,
        {6, .05}
    };
    const Plan open = analyze(request);
    assert(open.static_bytes == 164 && open.total_bytes == 568 && !open.fits);
    assert(open.fit.store_limit == 3 && open.fit.remat_limit == 6);
    assert(open.recommend_remat && open.actions.checkpoint);
    assert(open.actions.compile == 3. && open.actions.fuse_optimizer && open.actions.remove_sync);
    assert(open.timing.pinned == 2 && open.timing.compiled >= 2.);
    request.loop.locked_batch = true;
    request.unified = true;
    const Plan locked = analyze(request);
    assert(locked.timing.pinned == 0.);
    assert(locked.recommend_remat && !locked.actions.checkpoint);
    assert(!locked.actions.target_batch && locked.actions.pack_seeds);
}
