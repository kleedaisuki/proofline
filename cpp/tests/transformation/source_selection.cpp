#include "proofline/transformation/deployment.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {
using namespace proofline::transformation;
using namespace proofline::semantics;
using namespace proofline::semantics::python;

SourceFile
file(std::size_t id, const std::string& module) {
    SourceFile source;
    source.module = module;
    source.path = module + ".py";
    source.text = "a=0\nb=0\nc=0\nd=0\ne=0\n";
    source.tree.add("Module", {id, 0, source.text.size()});
    return source;
}

machine::Cost
cost(double time, double workspace, double snapshot = 0.) {
    machine::Cost result;
    result.us = time;
    result.peak_bytes = workspace + snapshot;
    result.retained_bytes = snapshot;
    return result;
}

deploy::Family
region(std::size_t id, machine::Cost original, machine::Cost implementation) {
    const SourceSpan span{0, 4 * id + 2, 4 * id + 3};
    return {
        "layer" + std::to_string(id),
        "model.run",
        span,
        {{"derived", {{span, "1"}}, {}, 1., implementation}},
        original
    };
}

struct Project {
    const std::array<SourceFile, 2> files{file(0, "model"), file(1, "weights")};
    const Index index = index_project(files);
    Program program;
    Linkage linked;
    tensor_ir::Module module;
    rewrites::RewritePolicy policy;
    deploy::Settings settings;

    deploy::Plan
    apply(deploy::Families choices, const machine::Target& target = {}) const {
        const deploy::Context
            context(files, index, program, linked, module, policy, settings, &target);
        return deploy::select(context, std::move(choices));
    }
};

void
bundles(const Project& project) {
    // The pair of disjoint edits collectively saves 7 us. Picking it
    // greedily would preclude two independent improvements worth 8 us.
    auto pair = region(0, cost(10, 32), cost(3, 8));
    pair.alternatives.front().edits.push_back({{1, 2, 3}, "2"});
    auto left = region(0, cost(10, 32), cost(6, 16));
    left.rule = "left";
    left.alternatives.front().edits.front().replacement = "3";
    auto right = region(0, cost(10, 32), cost(6, 16));
    right.rule = "right";
    right.anchor.file = 1;
    right.alternatives.front().edits = {{{1, 2, 3}, "4"}};
    const auto middle = region(1, cost(10, 32), cost(9, 8));
    const deploy::Families graph{pair, left, right, middle};
    const auto result = project.apply(graph);
    assert(result.changes.size() == 3 && result.revisions.size() == 2);
    assert(result.revisions.front().text.starts_with("a=3\nb=1\n"));
    assert(result.revisions.back().text.starts_with("a=4\n"));
    machine::Target target;
    target.choices["layer0"] = "derived";
    const auto pinned = project.apply(graph, target);
    assert(pinned.revisions.front().text.starts_with("a=1\nb=1\n"));
    assert(pinned.revisions.back().text.starts_with("a=2\n"));
    target.choices["right"] = "derived";
    try {
        (void)project.apply(graph, target);
        assert(false);
    } catch (const std::invalid_argument& error) {
        assert(std::string_view(error.what()).contains("Incompatible source choices"));
    }
}

void
same_producer(const Project& project) {
    // Both rewrites emit the same output. In a pure time query the
    // slower streaming implementation is pruned before building edges.
    auto fusion = region(0, cost(10, 48), cost(4, 16, 8));
    auto stream = region(0, cost(10, 72), cost(15, 8));
    stream.rule = "stream";
    stream.alternatives.front().edits.front().replacement = "2";
    const deploy::Families graph{fusion, stream};
    const auto fast = project.apply(graph);
    machine::Target roomy;
    roomy.memory_budget = 256.;
    const auto budgeted = project.apply(graph, roomy);
    assert(fast.revisions.front().text == budgeted.revisions.front().text);
    assert(fast.storage.peak_bytes() == 24.);
    assert(fast.storage.peak_bytes() == budgeted.storage.peak_bytes());
    assert(fast.storage.priced_regions == 1);
    roomy.memory_budget = 8.;
    const auto small = project.apply(graph, roomy);
    assert(small.storage.peak_bytes() == 8.);
    assert(small.revisions.front().text.starts_with("a=2\n"));
}

void
budget(const Project& project) {
    // Prepared snapshots and a training tape have distinct lifetimes:
    // a prefix's tape remains live while its suffix replays, not vice versa.
    auto a = cost(2, 15, 2);
    auto b = cost(4, 20, 3);
    a.saved_activation_bytes = 12.;
    b.saved_activation_bytes = 7.;
    assert(machine::sequence(a, b).peak_bytes == 37.);
    assert(machine::sequence(b, a).peak_bytes == 27.);
    assert(machine::sequence(a, b).saved_activation_bytes == 19.);
    // A faster cache needs 12 bytes for *every* call. It becomes usable at
    // 22 bytes only if we also choose a slower, smaller workspace upstream.
    const auto up = region(0, cost(10, 20), cost(14, 10));
    const auto down = region(1, cost(10, 0), cost(1, 0, 12));
    const deploy::Families stack{up, down};
    machine::Target target;
    auto run = [&](double budget) {
        target.memory_budget = budget;
        return project.apply(stack, target);
    };
    assert(project.apply(stack).storage.peak_bytes() == 32);
    assert(run(21).changes.empty());
    const auto joint = run(22);
    assert(joint.changes.size() == 2);
    assert(joint.storage.peak_bytes() == 22 && joint.storage.retained_bytes == 12);
    assert(run(32).changes.size() == 1);
    const auto smallest = run(9);
    assert(smallest.storage.peak_bytes() == 10);
    assert(smallest.decisions[0].decision.selected == 1);
    target.objective = machine::Objective::Memory;
    assert(run(64).storage.peak_bytes() == 10);
    target.choices["layer1"] = "derived";
    assert(run(10).storage.peak_bytes() == 22);
    target.choices.clear();
    target.peak_measurements["layer0"] = {{"original", 2.}, {"derived", 4.}};
    assert(run(64).changes.empty());

    // Measurements alone suffice for a physical choice at an untyped site.
    auto untyped = up;
    untyped.original.reset();
    untyped.alternatives[0].cost.reset();
    target.measurements["layer0"] = {{"original", 100.}, {"derived", 2.}};
    assert(project.apply({untyped}, target).changes.empty());
    target.peak_measurements["model.run:layer0"] = {{"original", 8.}, {"derived", 0.}};
    assert(project.apply({untyped}, target).changes.size() == 1);
    target.peak_measurements.clear();
    target.peak_measurements["layer0"] = {{"derived", 64.}};
    assert(project.apply({untyped}, target).storage.peak_bytes() == 64.);
}

void
replay(const Project& project) {
    // Independent enumeration of complete deployments, including plans
    // that install no snapshots. Local feasibility alone is insufficient.
    std::mt19937 rng(62741);
    for (int example = 0; example < 200; ++example) {
        deploy::Families stack;
        for (std::size_t i = 0; i < 5; ++i) {
            auto f = region(i, cost(10, rng() % 100), cost(1 + rng() % 18, rng() % 80, rng() % 15));
            f.alternatives.push_back(
                {"replay", {{f.anchor, "2"}}, {}, 1., cost(1 + rng() % 18, rng() % 20, rng() % 15)}
            );
            stack.push_back(std::move(f));
        }
        machine::Target target;
        const double budget = rng() % 120;
        target.memory_budget = budget;
        if (example % 4 == 0)
            target.objective = machine::Objective::Memory;
        const auto rank = [&](const auto& selected) {
            double us = 0., snapshots = 0., work = 0.;
            for (std::size_t i = 0; i < stack.size(); ++i) {
                const auto& f = stack[i];
                const std::size_t id = selected(i);
                const auto& value = id ? *f.alternatives[id - 1].cost : *f.original;
                us += value.us;
                snapshots += value.retained_bytes;
                work = std::max(work, *value.peak_bytes - value.retained_bytes);
            }
            const double peak = snapshots + work;
            const double pressure =
                target.objective == machine::Objective::Memory ? peak : std::max(0., peak - budget);
            return std::tuple{pressure, us, peak};
        };
        const auto result = project.apply(stack, target);
        const auto actual =
            rank([&](std::size_t i) { return result.decisions[i].decision.selected; });
        assert(result.storage.peak_bytes() == std::get<2>(actual));
        for (std::size_t n = 0; n < 243; ++n) {
            const auto candidate = rank([&](std::size_t i) {
                constexpr std::array<std::size_t, 5> weights{1, 3, 9, 27, 81};
                return (n / weights[i]) % 3;
            });
            assert(actual <= candidate);
        }
    }
}

void
training_frontiers(const Project& project) {
    // Visit the regions in a different order than the source solver.
    // A lower peak with a larger saved tape need not dominate a prefix;
    // a later operation can bring the earlier saves onto the critical path.
    constexpr std::array<std::size_t, 5> order{3, 0, 4, 1, 2};
    std::mt19937 rng(91452);
    for (std::size_t trial = 0; trial < 240; ++trial) {
        deploy::Families regions;
        const auto memory = [&](double time, double peak) {
            machine::Cost result = cost(time, peak);
            result.saved_activation_bytes = double(rng() % (1 + static_cast<unsigned int>(peak)));
            return result;
        };
        for (std::size_t i = 0; i < order.size(); ++i) {
            auto f = region(i, memory(10, 20 + rng() % 80), memory(13, 5 + rng() % 60));
            f.rule = "activation_checkpoint";
            f.origins = {static_cast<Id>(std::ranges::find(order, i) - order.begin())};
            auto whole = cost(14 + rng() % 10, *f.original->peak_bytes);
            whole.saved_activation_bytes = 0.;
            f.alternatives.push_back({"whole", {{f.anchor, "2"}}, {}, 0., whole});
            regions.push_back(std::move(f));
        }
        machine::Target target;
        const double budget = rng() % 240;
        target.memory_budget = budget;
        if (trial % 3 == 0)
            target.objective = machine::Objective::Memory;
        const auto rank = [&](const auto& selected) {
            double us = 0., saved = 0., peak = 0.;
            for (std::size_t i : order) {
                const auto& f = regions[i];
                const auto id = selected(i);
                const auto& c = id ? *f.alternatives[id - 1].cost : *f.original;
                us += c.us;
                peak = std::max(peak, saved + *c.peak_bytes);
                saved += *c.saved_activation_bytes;
            }
            const double pressure =
                target.objective == machine::Objective::Memory ? peak : std::max(0., peak - budget);
            return std::tuple{pressure, us, peak};
        };
        const auto result = project.apply(regions, target);
        const auto actual =
            rank([&](std::size_t i) { return result.decisions[i].decision.selected; });
        assert(result.storage.peak_bytes() == std::get<2>(actual));
        assert(result.storage.checkpoint_peak_bytes == std::get<2>(actual));
        for (std::size_t n = 0; n < 243; ++n) {
            const auto candidate = rank([&](std::size_t i) {
                constexpr std::array<std::size_t, 5> weights{1, 3, 9, 27, 81};
                return (n / weights[i]) % 3;
            });
            assert(actual <= candidate);
        }
    }
}

void
absorbed_helpers() {
    Project project;
    auto& link = project.linked;
    link.roots = {"model.run"};
    for (const char* symbol : {"weights.leaf", "model.helper", "model.run"}) {
        link.program.functions.emplace_back(symbol);
        link.functions.emplace_back(symbol);
    }
    link.calls = {
        {"model.run", 1, "model.helper"},
        {"model.helper", 1, "weights.leaf"},
        {"weights.leaf", 1, "model.helper", {}, {}, true}
    };
    auto outer = region(0, cost(10, 4), cost(1, 2));
    outer.alternatives.front().absorbed_calls = {1};
    auto helper = region(1, cost(10, 64), cost(1, 16));
    helper.symbol = "model.helper";
    auto leaf = region(2, cost(10, 256), cost(1, 24, 8));
    leaf.symbol = "weights.leaf";
    leaf.alternatives.front().helpers = {{1, "kernel", "launch = 1", "gpu.py"}};
    const deploy::Families graph{outer, helper, leaf};
    const auto fused = project.apply(graph);
    assert(fused.revisions.size() == 1 && fused.changes.size() == 1);
    assert(fused.storage.peak_bytes() == 2 && fused.storage.priced_regions == 1);
    assert(fused.retained_state().model_bytes == 0.);
    for (const auto i : {1, 2}) {
        const auto& site = fused.decisions[i];
        assert(!site.calls && !site.decision.selected && !site.decision.requested);
    }

    // A second use revives the complete chain, including the sidecar.
    // The local term ID in helper is unrelated to the absorbed ID in run.
    link.calls.push_back({"model.run", 2, "model.helper"});
    const auto shared = project.apply(graph);
    assert(shared.revisions.size() == 2 && shared.revisions.back().sidecar == "gpu.py");
    assert(shared.storage.peak_bytes() == 32 && shared.storage.priced_regions == 3);
    assert(shared.retained_state().model_bytes == 8.);
    assert(shared.decisions[1].calls == 1 && shared.decisions[2].calls == 1);
    machine::Target pinned;
    pinned.choices["model.run:layer0"] = "original";
    const auto ordinary = project.apply(graph, pinned);
    assert(ordinary.decisions[1].calls == 2 && ordinary.decisions[2].calls == 2);
}

void
repeated_windows() {
    // A sliding fusion opportunity over adjacent lines forms a long path
    // rather than a clique. Preserve the earlier finishing solution on ties.
    constexpr std::size_t n = 2048;
    std::array<SourceFile, 1> files;
    auto& file = files.front();
    file.path = "long.py";
    file.module = "long";
    deploy::Families regions;
    for (std::size_t i = 0; i < n; ++i) {
        file.text += "x=f(x)\n";
        if (!i)
            continue;
        const SourceSpan span{0, (i - 1) * 7, (i + 1) * 7};
        regions.push_back({"pair", "run", span, {{"merged", {{span, "x=g(x)\n"}}}}});
    }
    file.tree.add("Module", {0, 0, file.text.size()});
    const Index index = index_project(files);
    const Program source;
    const Linkage graph;
    const tensor_ir::Module module;
    const rewrites::RewritePolicy policy;
    const deploy::Settings settings;
    const deploy::Context context(files, index, source, graph, module, policy, settings);
    const auto plan = deploy::select(context, std::move(regions));
    assert(plan.changes.size() == n / 2);
    assert(plan.revisions.front().text.size() == n * 7 / 2);
    assert(plan.revisions.front().text.find('f') == std::string::npos);
}

} // namespace

int
main() {
    const Project project;
    bundles(project);
    same_producer(project);
    budget(project);
    replay(project);
    training_frontiers(project);
    absorbed_helpers();
    repeated_windows();
}
