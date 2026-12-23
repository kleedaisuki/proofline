#include "proofline/transformation/machine_plan.hpp"
#include "machine_gemm_cases.hpp"
#include "machine_memory_cases.hpp"
#include "proofline/resources/catalog.hpp"
#include "proofline/transformation/tensor_ir.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>

namespace {
using namespace proofline;
using namespace transformation;
using namespace transformation::machine;
using compiler::Dimension;
using compiler::Edge;
using Steps = std::vector<Edge>;

void
recompute() {
    Target target = from_profile(resources::builtin_target("h100"), "float32");
    // A, B consume P. Rematerialization computes P twice and removes
    // the intermediate store and two reloads, at the cost of one extra P read.
    constexpr double edge = 1024 * 1024;
    const auto price = [&](double work) {
        const Cost node = estimate(target, {.work = edge / 4, .bytes = 2 * edge, .launches = 1});
        const Cost producer = estimate(target, {.work = work, .bytes = 2 * edge, .launches = 1});
        const Cost fused =
            estimate(target, {.work = work + node.work, .bytes = 2 * edge, .launches = 1});
        return choose(
            target,
            "example",
            {{"materialize", sequence(producer, sequence(node, node))},
             {"recompute", sequence(fused, fused)}}
        );
    };
    Decision choice = price(edge / 4);
    assert(choice.selected == 1);
    const Cost stored = choice.variants[0].cost;
    const Cost remat = choice.variants[1].cost;
    assert(stored.launches == 3 && remat.launches == 2);
    assert(stored.bytes == 6 * edge && remat.bytes == 4 * edge);
    assert(stored.work < remat.work && stored.us > remat.us);
    choice = price(1e11);
    assert(choice.selected == 0 && choice.variants[0].cost.us < choice.variants[1].cost.us);
    target.choices["example"] = "oversized";
    Cost oversized = remat;
    oversized.scratch = target.limits.smem_per_cta * 2.;
    choice = choose(target, "example", {{"original", stored}, {"oversized", oversized}});
    assert(choice.requested && !choice.selected && !choice.variants[1].legal);
}

void
calibration() {
    Target target;
    target.dispatch_us = 1.;
    target.measurements["local"] = {{"source", 15.}, {"packed", 10.}};
    const auto select = [&] {
        return choose(
            target,
            "local",
            {{"source", {}}, {"packed", {.setup_us = 5.}}, {"unobserved", {.us = .1}}}
        );
    };
    auto plan = select();
    assert(plan.selected == 0 && plan.variants[1].score_us == 16.);
    target.reuse = 10;
    plan = select();
    assert(plan.selected == 1 && plan.variants[1].score_us == 11.5);
    assert(!plan.variants[2].score_us);
    target.measurements["local"].erase("source");
    assert(!select().variants[0].score_us);

    target = from_profile(resources::builtin_target("h100"), "bf16");
    assert(target.element_bytes == 2 && target.sms > 1 && target.limits.supported);
    std::vector<Variant> close{{"source", {.us = 1.}}, {"other", {.us = .99}}};
    assert(choose(target, "local", close).selected == 1);
    target.minimum_gain = .02;
    assert(choose(target, "local", close).selected == 0);
    target.measurements["local"] = {{"source", 1.}, {"other", .99}};
    assert(choose(target, "local", close).selected == 1);
}

semantics::Term
matrix(semantics::Id id, Dimension m, Dimension n, std::vector<semantics::Id> inputs = {}) {
    semantics::Term term{id, inputs.empty() ? "argument" : "matmul", std::move(inputs)};
    term.type.shape = semantics::Shape{std::to_string(m), std::to_string(n)};
    term.type.dtype = "fp32";
    return term;
}

tensor_ir::Function
layer(const Target& target, Dimension m, Dimension k, Dimension n, Dimension p) {
    semantics::Function fn;
    fn.symbol = "Layer.forward";
    fn.terms = {
        matrix(1, m, k),
        matrix(2, k, n),
        matrix(3, m, n, {1, 2}),
        matrix(4, n, p),
        matrix(5, m, p, {3, 4})
    };
    fn.outputs = {5};
    assert(tensor_ir::optimize_function(fn, {}, &target).edits.empty());
    rewrites::RewritePolicy policy;
    policy.numerics = rewrites::Numerics::Algebraic;
    return tensor_ir::optimize_function(fn, policy, &target);
}

void
select_order() {
    Target target = from_profile(resources::builtin_target("h100"), "fp32");
    // The ordered result is unchanged but the machine selects a *larger*
    // arithmetic tree to escape the first product's poor output geometry.
    const auto more = layer(target, 32, 4096, 1024, 32);
    const auto& edit = more.edits.at(0);
    assert(edit.action == tensor_ir::Action::Reassociate);
    assert(edit.replacement_work > edit.original_work);
    const Decision& decision = more.decisions.at(0);
    assert(decision.variants.at(decision.selected).name == "tiled");
    assert(decision.variants[decision.selected].cost.us < decision.variants[0].cost.us);
    assert((more.blocks[0].instructions[3].term.inputs == std::vector<semantics::Id>{2, 4}));

    // Same definition, same matrix, different contraction widths.
    assert(layer(target, 2708, 2708, 1433, 16).edits.size() == 1);
    const auto narrow = layer(target, 2708, 2708, 16, 7);
    assert(narrow.edits.empty());
    assert(narrow.decisions[0].variants[1].cost.work < narrow.decisions[0].variants[0].cost.work);

    const std::string site = "Layer.forward:5";
    target.measurements[site] = {{"original", 10.}, {"work", 14.}};
    assert(layer(target, 2708, 2708, 1433, 16).edits.empty());
    const std::string narrow_key = site + "@2708,2708,16,7";
    target.measurements[narrow_key] = {{"original", 10.}, {"work", 7.}};
    auto changed = layer(target, 2708, 2708, 16, 7);
    assert(changed.edits.size() == 1 && changed.decisions.at(0).site == narrow_key);
    target.measurements[site] = {{"original", 10.}, {"tiled", 11.}};
    assert(layer(target, 32, 4096, 1024, 32).edits.empty());

    Target observed;
    observed.measurements[narrow_key] = {{"original", 10.}, {"work", 14.}};
    assert(layer(observed, 2708, 2708, 16, 7).edits.empty());
    assert(layer(observed, 2708, 2708, 1433, 16).edits.size() == 1);
    observed.measurements[site] = {{"original", 10.}, {"alternate", 6.}};
    assert(layer(observed, 32, 4096, 1024, 32).edits.size() == 1);
}

void
all_splits() {
    const Target target = from_profile(resources::builtin_target("rtx4090"), "bf16");
    const std::array<Dimension, 5> dims{16, 4096, 512, 16, 1536};
    const auto product = [&](int i, int j, int k) {
        return gemm(target, dims[i], dims[j], dims[k]).us;
    };
    const double abc = product(0, 1, 2) + product(0, 2, 3);
    const double bcd = product(1, 2, 3) + product(1, 3, 4);
    const std::array costs{
        abc + product(0, 3, 4),
        product(1, 2, 3) + product(0, 1, 3) + product(0, 3, 4),
        product(0, 1, 2) + product(2, 3, 4) + product(0, 2, 4),
        bcd + product(0, 1, 4),
        product(2, 3, 4) + product(1, 2, 4) + product(0, 1, 4)
    };
    const Steps original{{0, 1}, {2, 3}, {4, 5}};
    const ChainChoice choice =
        plan_chain(target, "four", dims, original, compiler::matrix_chain(dims));
    const auto& decision = choice.decision;
    assert(std::abs(decision.variants[decision.selected].cost.us - std::ranges::min(costs)) < 1e-8);
    assert(choice.plan.steps.size() == 3 && choice.plan.work > 0.);
    assert(choice.plan.work == decision.variants[decision.selected].cost.work);
}

void
peak_policy() {
    const Cost cache_a{.peak_bytes = 700., .retained_bytes = 300.};
    const Cost cache_b{.peak_bytes = 200., .retained_bytes = 100.};
    const auto combined = sequence(cache_a, cache_b);
    assert(combined.peak_bytes == 800. && combined.retained_bytes == 400.);
    assert(sequence(cache_b, cache_a).peak_bytes == combined.peak_bytes);
    assert(!sequence(cache_b, Cost{.launches = 1}).peak_bytes);

    Target target;
    target.measurements["Layer.forward:5"] = {{"original", 10.}, {"reassociate", 14.}};
    target.peak_measurements["Layer.forward:5"] = {{"original", 327680.}, {"reassociate", 8192.}};
    const auto decide = [&]() { return layer(target, 256, 16, 256, 16).decisions.at(0); };
    auto plan = decide();
    assert(plan.selected == 0 && plan.variants[0].pareto && plan.variants[1].pareto);
    assert(plan.variants[0].cost.peak_bytes == 262144. && peak(plan.variants[0]) == 327680.);
    assert(plan.variants[1].cost.peak_bytes == 1024. && peak(plan.variants[1]) == 8192.);
    target.memory_budget = 8192.;
    plan = decide();
    assert(plan.selected == 1 && !*plan.variants[0].feasible && *plan.variants[1].feasible);
    target.memory_budget = 10.;
    plan = decide();
    assert(
        plan.selected == 1 && !*plan.variants[1].feasible && plan.reason.contains("unsatisfied")
    );
    target.memory_budget = 1e6;
    assert(decide().selected == 0);
    target.objective = Objective::Memory;
    assert(decide().selected == 1);
    target.choices["Layer.forward:5"] = "original";
    assert(decide().selected == 0 && decide().requested);

    Target priced = from_profile(resources::builtin_target("h100"), "fp32");
    Variant unknown{"unknown", {.peak_bytes = 0.}};
    unknown.modeled = false;
    const Variant reference{"reference", {.us = 10., .peak_bytes = 512.}};
    const auto partial = choose(priced, "mixed", {reference, unknown});
    assert(!partial.variants.at(1).score_us && partial.selected == 0);
    const auto eliminated = choose(priced, "mixed", {reference, {"identity", {}}});
    assert(eliminated.variants.at(1).score_us == 0. && eliminated.selected == 1);
    priced.memory_budget = 256.;
    assert(choose(priced, "mixed", {reference, unknown}).selected == 1);
}

void
source_liveness() {
    semantics::Function fn;
    fn.symbol = "Layer.forward";
    fn.terms = {
        matrix(1, 8, 64),
        matrix(2, 64, 512),
        matrix(3, 512, 2),
        matrix(4, 2, 64),
        matrix(5, 64, 128),
        matrix(6, 2, 128, {4, 5}),
        matrix(7, 8, 512, {1, 2}),
        matrix(8, 8, 2, {7, 3}),
        matrix(9, 8, 128, {8, 6})
    };
    fn.outputs = {9};
    Target target;
    target.objective = Objective::Memory;
    rewrites::RewritePolicy policy;
    policy.numerics = rewrites::Numerics::Algebraic;
    const auto body = tensor_ir::optimize_function(fn, policy, &target);
    // d@e was assigned first; its output remains live across both left
    // products. The final matrix is common and thus not a temporary.
    const auto& original = body.decisions.at(0).variants.front();
    assert(peak(original) == (2 * 128 + 8 * 512 + 8 * 2) * 4);
}

void
frontier() {
    const std::array<Dimension, 7> dims{128, 8, 64, 2, 4, 128, 8};
    const Steps original{{0, 1}, {6, 2}, {7, 3}, {8, 4}, {9, 5}};
    const auto work = compiler::matrix_chain(dims);
    Target target;
    target.objective = Objective::Memory;
    const auto pick = [&] {
        const auto choice = plan_chain(target, "six", dims, original, work);
        const auto& d = choice.decision;
        const auto& winner = d.variants[d.selected];
        assert(winner.pareto && !winner.score_us);
        return std::pair{*peak(winner), choice.plan.work};
    };
    assert((pick() == std::pair{384., 27008.}));
    target.objective = Objective::Latency;
    for (const auto& [budget, bytes, flops] : std::array{
             std::array{1200., 1152., 24832.},
             std::array{1216., 1216., 18560.},
             std::array{2112., 2112., 16384.}
         }) {
        target.memory_budget = budget;
        assert((pick() == std::pair{bytes, flops}));
    }
    target.memory_budget.reset();
    target.choices["six"] = "frontier_1";
    assert((pick() == std::pair{1152., 24832.}));
    target.choices.clear();
    target.measurements["six"] = {{"original", 7.}, {"frontier_1", 3.}};
    const auto observed = plan_chain(target, "six", dims, original, work).decision;
    assert(observed.variants[observed.selected].name == "frontier_1");
}
} // namespace

int
main() {
    test_machine_gemm();
    test_machine_memory();
    recompute();
    calibration();
    select_order();
    all_splits();
    peak_policy();
    source_liveness();
    frontier();
}
