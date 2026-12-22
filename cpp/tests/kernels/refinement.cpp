#include <cassert>
#include <proofline/kernels/refinement.hpp>

using namespace proofline::kernels::refinement;

int
main() {
    const Policy policy{.9, 1.1, 10, 255, {160, 128, 96, 64}};
    const LaunchReview launch{15., 30., 10., true, true};
    Evidence evidence{};
    evidence.measured_us = 10.4;
    evidence.compiled = {{true, 192}, {false, 150}};
    evidence.local_memory = true;
    evidence.long_scoreboard_pct = 40.;
    const Plan plan = refine(evidence, launch, policy, {128, 192, 3, 1});
    assert(plan.goal == Goal::Apply && plan.persistent);
    assert(plan.steps.size() == 5 && plan.steps.front().action == Action::Launch);
    assert(plan.steps[1].action == Action::CompiledSpill);
    assert(plan.steps[2].action == Action::LocalSpill);
    assert(plan.steps[3].source == 1 && plan.steps[3].action == Action::Occupancy);
    assert(plan.steps.back().after.rows == 32 && plan.steps.back().after.registers == 96);
    assert(plan.steps.back().after.stages == 2);

    const LaunchReview same{10., 3., 10., false, false};
    Evidence clean{};
    assert(refine(clean, same, policy).goal == Goal::Measure);
    clean.measured_us = 10.1;
    assert(refine(clean, same, policy).goal == Goal::Converged);
    clean.benchmark_failed = true;
    assert(refine(clean, same, policy).steps.front().action == Action::Locate);
    clean.ptx_errors = 2;
    clean.diagnosed_error = true;
    clean.nondeterministic = true;
    clean.wave_efficiency = 0.4;
    const Plan blocked = refine(clean, same, policy);
    assert(blocked.goal == Goal::Correctness && blocked.blocked_by_ptx);
    assert(blocked.steps.size() == 3 && blocked.steps.back().action == Action::Numerics);
    assert(blocked.deterministic_reduction && blocked.steps.back().after.split_k == 1);
}
