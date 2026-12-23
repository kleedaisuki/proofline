#include "proofline/planning/saturation.hpp"
#include "proofline/decimal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::planning::saturation {
namespace {

double
static_bytes(Load load, Update update) {
    return load.parameters * load.element_bytes
           + load.buffers
           + load.trainable * (std::max(2., load.element_bytes) + update.state);
}

PackingPoint
consider(
    const training::Bound& bound,
    double batch,
    std::size_t count,
    double min_gain,
    PackingChoice& choice
) {
    const ConcurrentSummary summary = summarize(bound, batch * static_cast<double>(count), 0.);
    // The historical packing policy compares rates at the displayed cent,
    // preserving the smallest concurrency until a material improvement.
    const double rate = decimal::round_scaled(summary.throughput, 100.);
    if (bound.spill <= 0. && rate > choice.samples_per_second * (1. + min_gain)) {
        choice = {count, rate};
    }
    return {summary.seconds, summary.bottleneck, bound.peak, bound.spill > 0., bound.evicted, rate};
}

training::BatchFit
fit_curve(const Request& r, double storage, const Timing& time) {
    const Scaling& s = r.scaling;
    if (s.batches.empty()) {
        throw std::invalid_argument("training saturation requires candidate batches");
    }
    const double keep =
        std::max(s.keep_min, std::min(s.keep_max, 1. / std::sqrt(std::max(2., r.step.stages))));
    return training::fit_batches(
        r.one,
        r.two,
        r.compute_rate,
        r.capacity.hbm_rate,
        r.critical_steps * r.capacity.graph_step,
        time.clip,
        time.optimizer,
        r.capacity.vram_budget - storage,
        keep,
        s.remat_work_ratio,
        s.remat_extra_traffic,
        s.batches,
        std::max(s.batches.back(), r.step.batch * s.reference_ratio),
        s.target_fraction,
        r.step.batch,
        s.probe_ratio
    );
}

Timing
account_step(const Request& r, Actions& actions) {
    const training::Resources& device = r.capacity;
    const StepProfile& step = r.step;
    const Loop& loop = r.loop;
    const Overheads& overhead = r.overheads;
    const double accumulation = std::max(1., loop.accumulation);
    const double tensors = std::max(1., r.load.update_tensors);
    const double clip_bytes = 3. * r.load.trainable * std::max(2., r.load.element_bytes);
    const double clip =
        loop.clip ? (clip_bytes / device.hbm_rate + 2. * device.graph_step) / accumulation : 0.;
    const double eager_clip = loop.clip
                                  ? (clip_bytes * overhead.clip_traffic_ratio / device.hbm_rate
                                     + tensors * device.eager_step
                                     + (loop.sync_free_clip ? 0. : overhead.sync))
                                        / accumulation
                                  : 0.;
    const double update_bytes = r.load.trainable * r.update.traffic;
    const double alu = r.load.trainable * r.update.work / device.alu_rate;
    const double optimizer = std::max(
                                 {update_bytes / device.hbm_rate,
                                  alu,
                                  r.update_policy.fused_launches * device.graph_step}
                             )
                             / accumulation;
    const double eager_update =
        (std::max(overhead.optimizer_traffic_ratio * update_bytes / device.hbm_rate, alu)
         + r.update_policy.eager_launches * tensors * device.eager_step)
        / accumulation;
    const double pinned = r.unified ? 0. : step.input_bytes / device.host_rate;
    const double pageable =
        r.unified ? 0.
                  : step.input_bytes / (overhead.pageable_bandwidth_fraction * device.host_rate)
                        + overhead.pageable_overhead;
    const double cpu = step.batch * std::max(0., loop.cpu_per_sample);
    const double sync = loop.sync_item ? overhead.sync : 0.;
    const double compute = step.eager
                           + (loop.sync_free_clip ? clip : eager_clip)
                           + (loop.fused_update ? optimizer : eager_update);
    const double current = (loop.pinned || r.unified) && !loop.sync_item
                               ? std::max({compute, pinned, cpu})
                               : compute + sync + std::max(pageable, cpu);
    const double ideal = step.forward + step.backward + clip + optimizer;
    const double compiled = std::max({ideal, pinned, cpu});
    const auto mfu = [&](double seconds) {
        return 100. * (step.work / std::max(seconds, 1e-12)) / std::max(r.compute_rate, 1e-12);
    };
    const double compile_gain = std::max(0., step.eager - (step.forward + step.backward));
    if (compile_gain > overhead.compile_threshold)
        actions.compile = compile_gain;
    if (!loop.fused_update && eager_update - optimizer > overhead.optimizer_threshold)
        actions.fuse_optimizer = eager_update - optimizer;
    if ((loop.clip && !loop.sync_free_clip) || loop.sync_item)
        actions.remove_sync = (eager_clip - clip) + sync;
    const double micro_budget = std::max(.05 * (step.forward + step.backward), 1e-12);
    return {
        clip,
        optimizer,
        pinned,
        current,
        compiled,
        mfu(current),
        mfu(ideal),
        std::max(1., std::ceil((clip + optimizer) * accumulation / micro_budget)),
        step.batch / std::max(ideal, 1e-12)
    };
}

} // namespace

ConcurrentSummary
summarize(const training::Bound& bound, double samples, double serial_tolerance) {
    const auto peak = std::max_element(bound.ceilings.begin(), bound.ceilings.end());
    const double current = *peak * 1e6;
    const double eager = current + bound.launch * 1e6;
    const double serial = bound.serial * 1e6;
    return {
        static_cast<std::size_t>(peak - bound.ceilings.begin()),
        *peak,
        eager * 1e-6,
        serial / std::max(current, 1e-12),
        current > serial * (1. + serial_tolerance),
        1e6 * samples / std::max(current, 1e-9),
        1e6 * samples / std::max(eager, 1e-9)
    };
}

CoSchedule
co_schedule(
    const training::Resources& capacity,
    std::span<const Workload> workloads,
    bool packed,
    double serial_tolerance
) {
    if (workloads.empty())
        throw std::invalid_argument("workloads must be non-empty");
    // Sharing requires every stream to read the same immutable weights.
    bool share = packed;
    double samples = 0.;
    std::vector<training::Job> jobs;
    jobs.reserve(workloads.size());
    for (const Workload& workload : workloads) {
        share = share && workload.inference && workload.weights == workloads.front().weights;
        samples += workload.samples;
        jobs.push_back(workload.demand);
    }
    const training::Bound bound = training::concurrent(capacity, jobs, packed, share);
    return {bound, summarize(bound, samples, serial_tolerance), share};
}

Work
aggregate(std::span<const Operator> ops, bool train, bool ieee, double gemm_tile, double sms) {
    Work work{};
    double products = 0.;
    for (const Operator& op : ops) {
        const double ratio =
            train && op.forward > 0. ? 1. + op.backward / std::max(op.forward, 1e-12) : 1.;
        // IEEE matrix operations consume the ALU roof in this accounting convention.
        if (!ieee)
            work.tensor_work += op.tensor * ratio;
        work.alu_work += (ieee ? op.tensor + op.alu : op.alu) * ratio;
        work.sfu_work += op.sfu * ratio;
        if (op.gemm) {
            const auto& [rows, cols, batch] = *op.gemm;
            const double blocks = std::ceil(rows / gemm_tile) * std::ceil(cols / gemm_tile) * batch;
            work.mean_occupancy += std::min(1., blocks / std::max(1., sms));
            ++products;
        }
    }
    work.mean_occupancy = products > 0. ? work.mean_occupancy / products : 1.;
    return work;
}

Update
optimizer_update(
    double state_bytes,
    double flops,
    bool enabled,
    double element_bytes,
    bool master_fp32
) {
    if (!enabled)
        return {};
    const bool master = master_fp32 && element_bytes < 4.;
    const double state = state_bytes + (master ? 4. : 0.);
    // Master copy updates in place; only the downcast compute parameter is written.
    return {
        state,
        2. * state + std::max(2., element_bytes) + (master ? element_bytes : 2. * element_bytes),
        flops
    };
}

ModuleJob
project(
    const training::Resources& capacity,
    const ModuleProfile& profile,
    Load load,
    double activation_fraction,
    bool training,
    Update update,
    UpdatePolicy policy,
    double accumulation,
    bool fused
) {
    const double cold = std::max(0., profile.forward_bytes - profile.resident_bytes);
    const double weights = load.parameters * load.element_bytes;
    training::Job job{
        profile.work.tensor_work,
        profile.work.alu_work,
        profile.work.sfu_work,
        cold,
        profile.resident_bytes,
        weights,
        profile.input_transfer,
        weights + std::max(0., cold * activation_fraction),
        weights + load.buffers + profile.activation_bytes,
        weights + load.buffers,
        profile.execution,
        profile.kernels
    };
    double eager = profile.eager;
    if (training) {
        const double steps = std::max(1., accumulation);
        const double grad = std::max(2., load.element_bytes);
        double traffic = load.trainable * (update.traffic + 2. * grad) / steps;
        if (!fused)
            traffic *= policy.unfused_traffic_ratio;
        const double launches = fused ? policy.fused_launches + 1.
                                      : policy.eager_launches * std::max(1., load.update_tensors);
        const double step = fused ? capacity.graph_step : capacity.eager_step;
        const double overhead = traffic / capacity.hbm_rate + step * launches / steps;
        job.alu += load.trainable * (update.work + policy.clip_work) / steps;
        job.cold = cold + std::max(0., profile.backward_bytes - profile.resident_bytes) + traffic;
        job.reused *= 2.;
        job.shared = 0.;
        job.shared_static = 0.;
        job.peak = static_bytes(load, update) + profile.activation_bytes;
        job.critical += overhead;
        job.kernels = job.kernels * 3. + launches;
        eager += overhead;
    }
    job.kernels = std::max(1., job.kernels);
    return {job, eager};
}

PackingPlan
pack(
    const training::Resources& capacity,
    const training::Job& job,
    double batch,
    bool share_weights,
    PackingPolicy policy
) {
    PackingPlan plan;
    const training::Curve bounds =
        training::sweep(capacity, job, std::max<std::size_t>(1, policy.max_jobs), share_weights);
    plan.curve.reserve(bounds.size());
    for (const auto& [independent, packed] : bounds) {
        const std::size_t count = plan.curve.size() + 1;
        plan.curve.push_back(
            {consider(independent, batch, count, policy.min_gain, plan.independent),
             consider(packed, batch, count, policy.min_gain, plan.packed)}
        );
    }
    return plan;
}

Plan
analyze(const Request& r) {
    Actions actions{};
    const Timing timing = account_step(r, actions);
    const double storage = static_bytes(r.load, r.update);
    const training::BatchFit fit = fit_curve(r, storage, timing);
    const double total = storage + fit.activation_intercept + r.step.batch * fit.activation_slope;
    const bool remat = r.step.batch > fit.store_limit
                       || (fit.store_limit < fit.saturation
                           && fit.remat_rate > fit.store_rate * (1. + r.scaling.remat_min_gain));
    PackingPlan packing = pack(r.capacity, r.seed, r.step.batch, false, r.packing);
    if (!r.loop.locked_batch && r.step.batch < fit.saturation && fit.store_limit > r.step.batch)
        actions.target_batch = std::min(fit.store_limit, fit.saturation);
    actions.checkpoint = remat && !r.loop.locked_batch;
    actions.pack_seeds =
        packing.packed.jobs > 1
        && (r.loop.locked_batch || timing.compiled_mfu_pct < r.overheads.packing_threshold_pct);
    return {
        timing,
        fit,
        storage,
        total,
        total <= r.capacity.vram_budget,
        remat,
        std::move(packing),
        actions
    };
}
} // namespace proofline::planning::saturation
