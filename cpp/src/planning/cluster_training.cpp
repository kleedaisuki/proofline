#include <proofline/decimal.hpp>
#include <proofline/planning/cluster_training.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace proofline::planning {
using decimal::round_scaled;
using fleet::Count;
using fleet::Layout;
using fleet::Pipeline;
using fleet::Step;

fleet::Recovery
ClusterTraining::checkpoint() const {
    const TrainingRecovery& r = reliability;
    const CheckpointStorage& s = r.storage;
    if (run.ranks <= 0 || network.ranks_per_node <= 0)
        throw std::invalid_argument("training: positive world size and ranks per node required");
    double rate = std::min(run.ranks * s.fs_per_rank_gbs, s.fs_cap_gbs);
    double pause = s.snapshot_seconds;
    bool async = true;
    switch (r.path) {
    case CheckpointPath::synchronous_object:
        rate = std::min(run.ranks * s.object_per_rank_gbs, s.object_cap_gbs);
        pause = s.object_open_seconds;
        async = false;
        break;
    case CheckpointPath::synchronous_fs:
        pause = s.fs_open_seconds;
        async = false;
        break;
    case CheckpointPath::async_nvme:
        rate = std::min(rate, ((run.ranks - 1) / network.ranks_per_node + 1) * s.nvme_per_node_gbs);
        break;
    case CheckpointPath::async_fs:
        break;
    }
    return {
        r.stragglers,
        r.gpu_afr,
        r.node_afr,
        r.restart_min,
        rate,
        pause,
        async,
        r.interval_min,
        r.min_interval,
        r.max_interval
    };
}

TrainingEstimate
ClusterTraining::estimate(const Layout& l, const Step& s) const {
    const double days = 1e12 / std::max(s.goodput(), 1e-9) / 86400;
    const double hourly = run.ranks * hourly_usd;
    const double batches = static_cast<double>(s.micro_batches);
    std::array<double, 9> breakdown{
        s.compute_us * batches / 1e3,
        (s.hbm_us * batches + s.optimizer_us) / 1e3,
        s.tp_us * batches / 1e3,
        s.ep_us * batches / 1e3,
        s.cp_us * batches / 1e3,
        (s.bubble_us + s.pp_us * batches) / 1e3,
        s.dp_us / 1e3,
        s.elapsed_ms - s.ideal_ms,
        s.elapsed_ms * (1.0 / std::max(s.reliability.ettr, 1e-6) - 1.0)
    };
    for (double& value : breakdown)
        value = round_scaled(value, 1000);
    const auto dominant = std::max_element(breakdown.begin(), breakdown.end()) - breakdown.begin();
    return {
        l,
        s,
        s.vram() <= device.vram_bytes,
        days,
        hourly,
        days * 24 * hourly,
        breakdown,
        static_cast<std::size_t>(dominant)
    };
}

TrainingEstimate
ClusterTraining::analyze(Layout l) const {
    const fleet::Recovery r = checkpoint();
    Count width = 1;
    for (const Count degree : {l.tp, l.pp, l.cp}) {
        if (degree <= 0 || degree > std::numeric_limits<Count>::max() / width)
            throw std::invalid_argument("training: inconsistent parallel degrees");
        width *= degree;
    }
    if (l.dp == 0) {
        if (run.ranks % width != 0)
            throw std::invalid_argument(
                "world_size="
                + std::to_string(run.ranks)
                + " must be divisible by tp*pp*cp="
                + std::to_string(width)
            );
        l.dp = run.ranks / width;
    } else {
        if (l.dp < 0 || l.dp > std::numeric_limits<Count>::max() / width)
            throw std::invalid_argument("training: inconsistent parallel degrees");
        if (l.dp * width != run.ranks)
            throw std::invalid_argument(
                "dp*tp*pp*cp ("
                + std::to_string(l.dp * width)
                + ") must equal world_size ("
                + std::to_string(run.ranks)
                + ")"
            );
    }
    l.sequence_parallel = l.tp > 1 && l.sequence_parallel;
    if (l.ep > 1) {
        if (model.experts <= 0 || model.top_k <= 0)
            throw std::invalid_argument("ep > 1 requires an MoE LLMConfig");
        if ((run.ranks / l.pp) % l.ep)
            throw std::invalid_argument(
                "ep="
                + std::to_string(l.ep)
                + " must divide dp*tp*cp="
                + std::to_string(run.ranks / l.pp)
            );
        if (std::fmod(model.experts, static_cast<double>(l.ep)))
            throw std::invalid_argument(
                "ep="
                + std::to_string(l.ep)
                + " must divide n_routed_experts="
                + std::to_string(static_cast<Count>(model.experts))
            );
    }
    return estimate(l, fleet::train(model, device, network, run, r, {&l, 1}).front());
}

std::pair<TrainingEstimate, std::vector<TrainingImpact>>
ClusterTraining::analyze(Layout layout, const std::optional<TrainingChanges>& changes) const {
    const TrainingEstimate result = analyze(layout);
    return {result, changes ? compare_changes(result, *changes) : std::vector<TrainingImpact>{}};
}

std::vector<TrainingImpact>
ClusterTraining::compare_changes(const TrainingEstimate& base, const TrainingChanges& p) const {
    std::vector<TrainingImpact> impacts;
    const Layout& l = base.layout;
    const auto assess =
        [&](TrainingChange change, const ClusterTraining& scenario, const Layout& layout) {
            const TrainingEstimate candidate = scenario.analyze(layout);
            const double ratio = round_scaled(candidate.step.goodput(), 10)
                                 / std::max(round_scaled(base.step.goodput(), 10), 1e-9);
            const double saved = round_scaled(base.usd_per_trillion, 100)
                                 - round_scaled(candidate.usd_per_trillion, 100);
            impacts.push_back(
                {change,
                 round_scaled((ratio - 1) * 100, 100),
                 candidate.step.mfu * candidate.step.reliability.ettr,
                 saved,
                 candidate.fits}
            );
        };

    // Each intervention starts from exactly the unmodified study.
    ClusterTraining faster = *this;
    faster.run.efficiency = p.compute_scale;
    assess(TrainingChange::compute, faster, l);
    if (l.pipeline != Pipeline::bidirectional && l.pp >= 2) {
        Layout dual = l;
        dual.pipeline = Pipeline::bidirectional;
        assess(TrainingChange::dual_pipeline, *this, dual);
    }
    if (l.ep > 1 && !l.overlap) {
        Layout overlap = l;
        overlap.overlap = true;
        assess(TrainingChange::overlap, *this, overlap);
    }
    if (l.ep > 1 && run.skew > p.target_skew) {
        ClusterTraining balanced = *this;
        balanced.run.skew = p.target_skew;
        assess(TrainingChange::router, balanced, l);
    }
    if (network.oversubscription > p.upgrade_above || network.ecmp < p.upgrade_below) {
        ClusterTraining upgraded = *this;
        upgraded.network.oversubscription = 1;
        upgraded.network.ecmp = p.target_derate;
        upgraded.network.congestion = p.target_penalty;
        assess(TrainingChange::spine, upgraded, l);
    }
    if (reliability.stragglers.jitter_cv > p.jitter_threshold) {
        ClusterTraining stable = *this;
        stable.reliability.stragglers.jitter_cv *= p.jitter_scale;
        stable.reliability.stragglers.tail_probability *= p.jitter_scale;
        assess(TrainingChange::jitter, stable, l);
    }
    if (reliability.path == CheckpointPath::synchronous_fs
        || reliability.path == CheckpointPath::synchronous_object) {
        ClusterTraining staged = *this;
        staged.reliability.path = CheckpointPath::async_nvme;
        assess(TrainingChange::checkpoint, staged, l);
    }
    if (reliability.restart_min > p.recovery_threshold_min) {
        ClusterTraining spare = *this;
        spare.reliability.restart_min = p.target_recovery_min;
        assess(TrainingChange::recovery, spare, l);
    }
    std::stable_sort(
        impacts.begin(),
        impacts.end(),
        [](const TrainingImpact& a, const TrainingImpact& b) { return a.gain_pct > b.gain_pct; }
    );
    return impacts;
}

namespace {
// Search only distinct settings: e.g. DP=1 has a single ZeRO choice.
template <typename T>
const std::vector<T>&
axis(bool enabled, const std::vector<T>& values, const std::vector<T>& inactive) {
    return enabled ? values : inactive;
}

template <typename Emit>
void
placements(
    const TrainingSearch& axes,
    const fleet::Model& model,
    const fleet::Training& run,
    Emit emit
) {
    const std::vector<Count> dense{1};
    const std::vector<int> local{0};
    const std::vector<Pipeline> simple{Pipeline::simple};
    const std::vector<bool> off{false};
    const bool moe = model.experts > 0 && model.top_k > 0;
    for (const Count tp : axes.tp) {
        if (tp <= 0 || run.ranks % tp || std::fmod(model.query_heads, static_cast<double>(tp)))
            continue;
        for (const Count pp : axes.pp) {
            if (pp <= 0 || pp > model.layers || (run.ranks / tp) % pp)
                continue;
            const Count ranks = run.ranks / tp / pp;
            for (const Count cp : axes.cp) {
                if (cp <= 0 || ranks % cp || ranks / cp > run.batch)
                    continue;
                const Count dp = ranks / cp;
                for (const Count ep : axis(moe, axes.ep, dense)) {
                    if (ep <= 0
                        || (run.ranks / pp) % ep
                        || std::fmod(model.experts, static_cast<double>(ep)))
                        continue;
                    for (const Pipeline schedule : axis(pp > 1, axes.schedules, simple))
                        for (const int zero : axis(dp > 1, axes.zero, local))
                            for (const bool overlap : axis(ep > 1, axes.overlap, off))
                                for (const bool sp : axis(tp > 1, axes.sequence_parallel, off))
                                    emit(Layout{dp, tp, pp, cp, ep, zero, schedule, overlap, sp});
                }
            }
        }
    }
}
} // namespace

TrainingRanking
ClusterTraining::recommend(
    const TrainingSearch& search,
    std::size_t limit,
    const TrainingChanges& changes
) const {
    const fleet::Recovery recovery = checkpoint();
    TrainingRanking result;
    std::vector<Layout> pending;
    // Keep only the best layouts across batches. Equal displayed costs preserve
    // configured axis order, including ties that cross a batch boundary.
    using Score = std::pair<double, double>;
    std::vector<Score> scores;
    const auto flush = [&] {
        const std::vector<Step> steps =
            fleet::train(model, device, network, run, recovery, pending);
        result.evaluated += steps.size();
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const Step& s = steps[i];
            if (!(s.vram() <= device.vram_bytes))
                continue;
            ++result.fitting;
            const Score score{
                -round_scaled(s.goodput(), 10),
                round_scaled(s.vram() / 0x1p30, 1000)
            };
            const auto at = std::upper_bound(scores.begin(), scores.end(), score);
            const auto index = at - scores.begin();
            if (static_cast<std::size_t>(index) >= limit)
                continue;
            scores.insert(at, score);
            result.top.insert(result.top.begin() + index, estimate(pending[i], s));
            if (result.top.size() > limit) {
                result.top.pop_back();
                scores.pop_back();
            }
        }
        pending.clear();
    };
    constexpr std::size_t batch_size = 128;
    pending.reserve(batch_size);
    placements(search, model, run, [&](Layout l) {
        pending.push_back(l);
        if (pending.size() == batch_size)
            flush();
    });
    if (!pending.empty())
        flush();
    if (!result.top.empty())
        result.impacts = compare_changes(result.top.front(), changes);
    return result;
}
} // namespace proofline::planning
