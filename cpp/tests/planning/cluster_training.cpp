#include <cassert>
#include <cmath>
#include <proofline/planning/cluster_training.hpp>

int
main() {
    using namespace proofline::planning;
    using namespace proofline::fleet;
    Training run{};
    run.ranks = 24;
    run.batch = 8;
    run.sequence = 1024;
    run.micro_batch = run.chunks = 1;
    run.efficiency = run.skew = 1;
    run.activation = {3, 16, 18, 3};
    run.gradient_bytes = 2;
    run.optimizer_bytes = 12;
    run.duplicate_weights = 1.15;
    run.max_ep_share = 0.8;
    run.min_compute_fraction = 0.5;
    run.overlap_divisor = 8;
    run.dual_short_factor = 1.5;
    ClusterTraining study{
        {8, 0, 8, 512, 8, 8, 128, 32000, 0, 0, 0, 0, 4e6, 16e6, 48e6, 48e6, 2, 2},
        {96, 1e14, 1e12, 1e-6, 32e9, 30},
        {4,
         8,
         4,
         {100, 1, 0},
         {50, 2, 1},
         {50, 3, 2},
         true,
         true,
         false,
         2,
         8,
         2,
         1,
         0,
         0.25,
         0.5,
         0.5,
         1.5,
         0.25,
         1.05,
         0.15},
        run,
        {{0, 0, 0},
         0,
         0,
         0,
         {},
         1,
         1440,
         {1, 4, 0.01, 1, 1, 0.1, 2, 0.1},
         CheckpointPath::synchronous_fs},
        2.5
    };
    const TrainingChanges policy{1.1, 1, 1, 0.8, 1, 0, 0, 0.5, 10, 3};
    // Only TP2-PP2-CP1 is legal: TP=1 overflows batch, TP=3 fails head divisibility.
    TrainingSearch axes{{1, 2, 3}, {2}, {1}, {8}, {Pipeline::simple}, {0}, {true}, {false}};
    const TrainingRanking ranking = study.recommend(axes, 5, policy);
    assert(ranking.evaluated == 1 && ranking.fitting == 1);
    const TrainingEstimate& best = ranking.top.front();
    assert(best.layout.dp == 6 && best.layout.ep == 1 && !best.layout.overlap);
    assert(best.fleet_hourly_usd == 60);
    assert(std::abs(best.step.reliability.stall_seconds - 0.178) < 1e-12);
    const TrainingEstimate direct =
        study.analyze({0, 2, 2, 1, 1, 0, Pipeline::simple, false, false});
    assert(direct.step.goodput() == best.step.goodput());
    const auto [replay, changes] = study.analyze(best.layout, policy);
    assert(replay.usd_per_trillion == best.usd_per_trillion);
    assert(ranking.impacts.size() == 4 && changes.size() == 4);
    for (std::size_t i = 0; i < changes.size(); ++i) {
        assert(changes[i].change == ranking.impacts[i].change);
        assert(changes[i].saved_usd == ranking.impacts[i].saved_usd);
    }
    // Duplicate alternatives spanning multiple evaluation batches retain stable order.
    axes.schedules.assign(260, Pipeline::simple);
    axes.schedules.front() = Pipeline::interleaved;
    const TrainingRanking tied = study.recommend(axes, 2, policy);
    assert(tied.fitting == 260 && tied.top.size() == 2);
    assert(tied.top.front().layout.pipeline == Pipeline::interleaved);
    study.device.vram_bytes = 0;
    const TrainingRanking rejected = study.recommend(axes, 2, policy);
    assert(rejected.top.empty() && rejected.impacts.empty() && rejected.fitting == 0);
}
