#include "proofline/kernels/refinement.hpp"
#include "proofline/kernels/tuning.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::kernels::refinement {
namespace {
void
apply(
    Plan& plan,
    Step& step,
    Schedule& schedule,
    const Policy& policy,
    const LaunchReview& launch,
    const Evidence& evidence
) {
    step.before = schedule;
    switch (step.action) {
    case Action::Numerics:
        if (evidence.nondeterministic) {
            plan.deterministic_reduction = true;
            schedule.split_k = 1;
        }
        break;
    case Action::Launch:
        plan.persistent = launch.persistent;
        break;
    case Action::CompiledSpill:
    case Action::LocalSpill:
        schedule.stages = std::max(2, schedule.stages.value_or(3)) - 1;
        if (schedule.rows && *schedule.rows > 32)
            schedule.rows = std::max(32, *schedule.rows / 2);
        [[fallthrough]];
    case Action::Occupancy:
        schedule.registers =
            tuning::lower_registers(schedule.registers.value_or(128), policy.register_cliffs);
        break;
    case Action::Pipeline:
        schedule.stages = std::min(4, schedule.stages.value_or(2)) + 1;
        break;
    case Action::Split:
        schedule.split_k = 2 * std::clamp(schedule.split_k.value_or(1), 1, 4);
        break;
    default:
        break;
    }
    step.after = schedule;
}
} // namespace

Plan
refine(const Evidence& e, const LaunchReview& launch, const Policy& policy, Schedule seed) {
    if (e.measured_us && (!std::isfinite(*e.measured_us) || *e.measured_us <= 0))
        throw std::invalid_argument("Refinement timing must be finite and positive");
    Plan plan{};
    const auto add = [&](Action action, int priority, std::size_t source = 0, double saved = 0.) {
        plan.steps.push_back({action, priority, source, saved, {}, {}});
    };
    for (std::size_t i = 0; i < e.ptx_errors; ++i)
        add(Action::Ptx, 1, i);
    if (e.verifier_failed && !e.ptx_errors)
        add(Action::Parse, 1);
    plan.blocked_by_ptx = e.verifier_failed || e.ptx_errors > 0;
    if (e.diagnosed_error)
        add(Action::Numerics, 1);
    else if (e.benchmark_failed)
        add(Action::Locate, 1);
    if (launch.switch_regime && launch.current_us > launch.recommended_us * policy.upgrade_ratio)
        add(Action::Launch,
            launch.current_tax_pct >= policy.launch_tax_pct ? 2 : 3,
            0,
            launch.current_us - launch.recommended_us);
    for (std::size_t i = 0; i < e.compiled.size(); ++i) {
        const CompiledKernel& k = e.compiled[i];
        if (k.spills)
            add(Action::CompiledSpill, 2, i);
        else if (k.registers >= 128 && policy.register_limit >= 128)
            add(Action::Occupancy, 3, i);
    }
    if (e.local_memory)
        add(Action::LocalSpill, 2);
    if (e.vector_share_pct && *e.vector_share_pct < 50.)
        add(Action::Vectorize, 2);
    if (e.bank_conflicts)
        add(Action::Swizzle, 2);
    if (e.sectors && *e.sectors > 4.5)
        add(Action::Coalesce, 2);
    if (e.long_scoreboard_pct && *e.long_scoreboard_pct > 25.)
        add(Action::Pipeline, 3);
    if (e.mio_throttle_pct && *e.mio_throttle_pct > 15.)
        add(Action::FastMath, 3);
    // A lower-priority speed suggestion must not re-enable the very
    // atomics disabled by the diagnostic for nondeterministic reductions.
    if (e.wave_efficiency && *e.wave_efficiency < 0.8 && !(e.diagnosed_error && e.nondeterministic))
        add(Action::Split, 3);
    std::stable_sort(plan.steps.begin(), plan.steps.end(), [](const Step& a, const Step& b) {
        return a.priority == b.priority ? a.saved_us > b.saved_us : a.priority < b.priority;
    });
    for (Step& step : plan.steps)
        apply(plan, step, seed, policy, launch, e);
    if (e.measured_us) {
        plan.efficiency = launch.recommended_us / *e.measured_us;
        if (launch.recommended_us > 0.)
            plan.headroom = *e.measured_us / launch.recommended_us;
    }
    if (plan.blocked_by_ptx || e.diagnosed_error || e.benchmark_failed)
        plan.goal = Goal::Correctness;
    else if (
        plan.efficiency
        && *plan.efficiency >= policy.target_efficiency
        && (plan.steps.empty() || plan.steps.front().priority > 2)
    )
        plan.goal = Goal::Converged;
    else
        plan.goal = plan.steps.empty() ? Goal::Measure : Goal::Apply;
    return plan;
}
} // namespace proofline::kernels::refinement
