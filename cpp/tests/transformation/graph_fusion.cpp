#include "proofline/transformation/graph_fusion.hpp"

#include <algorithm>
#include <cassert>

namespace {

using namespace proofline;
namespace fusion = transformation::graph_fusion;
namespace ir = transformation::tensor_ir;
namespace machine = transformation::machine;
using semantics::Id;
using semantics::Term;
using Ids = std::vector<Id>;
using Policy = transformation::rewrites::Numerics;

Term
op(Id id, std::string name, Ids inputs = {}, semantics::Shape shape = {"128", "64"}) {
    Term result;
    result.id = id;
    result.op = std::move(name);
    result.inputs = std::move(inputs);
    result.type = {std::move(shape), "fp32", "cuda", "strided"};
    return result;
}

std::vector<fusion::Choice>
plan(std::vector<Term> ops, Ids outputs, const fusion::Options& settings) {
    semantics::Function fn;
    fn.symbol = "test.forward";
    fn.terms = std::move(ops);
    fn.outputs = std::move(outputs);
    transformation::rewrites::RewritePolicy policy;
    policy.numerics = settings.numerics;
    return fusion::plan(ir::optimize_function(fn, policy), settings);
}

const fusion::Choice&
find(const std::vector<fusion::Choice>& choices, fusion::Strategy strategy) {
    const auto found = std::ranges::find_if(choices, [&](const auto& choice) {
        return std::ranges::find(choice.alternatives, strategy, &fusion::Candidate::strategy)
               != choice.alternatives.end();
    });
    assert(found != choices.end());
    return *found;
}

void
branched(fusion::Options settings) {
    Term row = op(70, "softmax", {32});
    row.attributes.emplace("dim", "-1");
    const std::vector<Term> body{
        op(4, "argument"),
        op(8, "argument"),
        op(19, "add", {4, 8}),
        op(32, "relu", {19}),
        row,
        op(23, "sigmoid", {32})
    };
    const auto choices = plan(body, {70, 23}, settings);
    const auto& group = find(choices, fusion::Strategy::Recompute);
    assert(group.root == 32 && group.alternatives.size() == 3);
    const auto& material = group.alternatives.front();
    const auto& fused = group.alternatives.back();
    assert(material.strategy == fusion::Strategy::Materialize);
    assert(material.launches.size() == 3 && fused.launches.size() == 2);
    assert(material.cost && fused.cost && group.original);
    assert(fused.cost->bytes < material.cost->bytes);
    assert(fused.cost->work > material.cost->work);
    assert(fused.cost->us < material.cost->us);
    constexpr double tensor = 128. * 64 * 4;
    assert(group.original->peak_bytes == 2 * tensor);
    assert(material.cost->peak_bytes == tensor);
    const auto& mixed = group.alternatives[1];
    assert(mixed.strategy == fusion::Strategy::LibraryConsumers);
    assert(mixed.library.size() == 2 && mixed.launches.size() == 1);
    assert(mixed.cost->peak_bytes == tensor);
    assert(fused.cost->peak_bytes == 0.);
    for (const auto& launch : fused.launches) {
        assert(launch.kernel.inputs == Ids({4, 8}));
        assert(std::ranges::count(launch.kernel.members, 32) == 1);
    }
    // Exposing the shared value or ordering its users around a host effect
    // keeps the producer materialized.
    const auto keep = [](const auto& plans) {
        for (const auto& choice : plans)
            for (const auto& candidate : choice.alternatives)
                assert(candidate.strategy != fusion::Strategy::Recompute);
    };
    keep(plan(body, {32, 70, 23}, settings));
    auto barrier = body;
    Term call = op(42, "call");
    call.effect = semantics::Effect::Opaque;
    barrier.insert(barrier.begin() + 5, call);
    keep(plan(barrier, {70, 23}, settings));

    // On a scarce arithmetic path evaluate once even though it costs another
    // launch. Both alternatives still refer to the same graph.
    auto compute = *settings.target;
    compute.scalar_flops = 1e8;
    settings.target = &compute;
    const auto other = plan(body, {70, 23}, settings);
    const auto& priced = find(other, fusion::Strategy::Recompute);
    assert(priced.alternatives.front().cost->us < priced.alternatives.back().cost->us);
    settings.target = nullptr;
    settings.dtype = "bf16";
    const auto nominal = plan(body, {70, 23}, settings);
    const auto& unpriced = find(nominal, fusion::Strategy::Recompute);
    assert(unpriced.original && unpriced.original->us == 0.);
    assert(unpriced.original->peak_bytes == tensor);
    assert(unpriced.alternatives.front().cost->peak_bytes == tensor / 2);
    assert(unpriced.alternatives.back().cost->peak_bytes == 0.);
    const auto unknown = fusion::assess(unpriced, compute, "cut");
    assert(!unknown.selected && !unknown.variants.front().score_us);
    compute.measurements["cut"] = {{"original", 20.}, {"materialize", 8.}, {"recompute", 12.}};
    const auto fast = fusion::assess(unpriced, compute, "cut");
    assert(fast.variants[fast.selected].name == "materialize");
    compute.objective = machine::Objective::Memory;
    const auto small = fusion::assess(unpriced, compute, "cut");
    assert(small.variants[small.selected].name == "recompute");
    assert(small.variants[small.selected].score_us == 12.);
}

void
tile_work(fusion::Options settings, int columns, int prefix_passes) {
    const std::string n = std::to_string(columns);
    const auto body = std::vector<Term>{
        op(0, "argument"),
        op(1, "argument"),
        op(2, "parameter", {}, {"64", n}),
        op(3, "relu", {0}),
        op(4, "mul", {3, 1}),
        op(5, "matmul", {4, 2}, {"128", n}),
        op(6, "relu", {5}, {"128", n})
    };
    const auto choices = plan(body, {6}, settings);
    const auto& group = find(choices, fusion::Strategy::TileRecompute);
    const auto& tile = group.alternatives.back();
    assert(tile.launches.size() == 1 && tile.launches.front().prelude);
    const auto& kernel = tile.launches.front().kernel;
    assert(kernel.inputs == Ids({0, 1, 2}));
    assert(kernel.program.family == kernels::KernelFamily::Gemm);
    assert(kernel.program.program.size() == 1);
    assert(tile.launches.front().prelude->program.size() == 2);
    assert(tile.cost && tile.cost->launches == 1 && group.original);
    // Only the two pointwise operations on the LHS repeat across column tiles.
    constexpr double prefix = 2. * 128 * 64;
    const double product_and_relu = (2. * 64 + 1.) * 128 * columns;
    assert(group.original->work == prefix + product_and_relu);
    assert(tile.cost->work == prefix_passes * prefix + product_and_relu);
    assert(group.alternatives.size() == 3);
    const auto& library = group.alternatives[1];
    assert(library.strategy == fusion::Strategy::LibraryGemm);
    assert(library.library == Ids({5, 6}));
    assert(library.launches.size() == 1 && library.cost && library.cost->launches == 3);
    assert(library.cost->peak_bytes == 128. * (64 + columns) * 4);
    assert(group.alternatives.front().cost->peak_bytes == 128. * 64 * 4);
    assert(tile.cost->peak_bytes == 0.);
    auto limited = *settings.target;
    limited.shared_bytes = 1024;
    settings.target = &limited;
    const auto scarce = plan(body, {6}, settings);
    const auto& library_only = find(scarce, fusion::Strategy::LibraryGemm);
    assert(library_only.alternatives.size() == 1);
    assert(fusion::assess(library_only, limited, "narrow").variants.size() == 2);
    settings.backend = kernels::Backend::Cuda;
    for (const auto& choice : plan(body, {6}, settings))
        for (const auto& variant : choice.alternatives)
            assert(variant.strategy != fusion::Strategy::TileRecompute);
}

void
tiles(fusion::Options settings) {
    // The launcher selects its tile from the LHS. Probe both sides of
    // actual tile boundaries rather than assuming a fixed width for Triton.
    constexpr std::int64_t lhs[] = {128, 64};
    const kernels::Guard guard =
        kernels::plan_kernel({"gemm", "triton", settings.dtype, "numerical", {"relu"}}, lhs);
    assert(guard.supported && guard.block > 0);
    tile_work(settings, guard.block, 1);
    tile_work(settings, guard.block + 1, 2);
    tile_work(settings, 2 * guard.block, 2);
    tile_work(settings, 2 * guard.block + 1, 3);
}

void
staging(fusion::Options settings) {
    // Stories260K prefill: eight prompts of length 448, a two-input gate
    // and a 172 -> 64 down projection. K spans three 64-wide panels.
    const semantics::Shape lhs{"3584", "172"};
    const semantics::Shape output{"3584", "64"};
    const auto body = std::vector<Term>{
        op(0, "argument", {}, lhs),
        op(1, "argument", {}, lhs),
        op(2, "parameter", {}, {"172", "64"}),
        op(3, "silu", {0}, lhs),
        op(4, "mul", {3, 1}, lhs),
        op(5, "matmul", {4, 2}, output),
        op(6, "relu", {5}, output)
    };
    auto device = *settings.target;
    settings.target = &device;
    for (const std::string dtype : {"fp32", "fp16", "bf16"}) {
        settings.dtype = dtype;
        device.element_bytes = dtype == "fp32" ? 4 : 2;
        const double panels = 2. * 64 * 64 * device.element_bytes;
        device.shared_bytes = panels;
        const auto plans = plan(body, {6}, settings);
        const auto& group = find(plans, fusion::Strategy::TileRecompute);
        const auto& fused = group.alternatives.back();
        assert(fused.cost && fused.cost->scratch == panels);
        assert(fused.launches.front().prelude->input_count == 2);
        device.shared_bytes = panels - 1;
        const auto constrained = plan(body, {6}, settings);
        const auto& reduced = find(constrained, fusion::Strategy::LibraryGemm);
        assert(reduced.alternatives.size() == 1);
    }
}

void
contract(fusion::Options settings) {
    // Two branches sharing one sink should compute the common prefix once
    // inside one kernel. The operand list must preserve repeated uses.
    const std::vector<Term> diamond{
        op(0, "argument"),
        op(1, "relu", {0}),
        op(2, "square", {1}),
        op(3, "add", {1, 1}),
        op(4, "mul", {2, 3})
    };
    settings.numerics = Policy::Exact;
    const auto choices = plan(diamond, {4}, settings);
    const auto& candidate = find(choices, fusion::Strategy::Fuse).alternatives.front();
    const auto& program = candidate.launches.front().kernel.program;
    assert(program.program.size() == 4 && program.input_count == 1);
    assert(program.program[2].inputs == std::vector<std::size_t>({1, 1}));
    const auto& original = find(choices, fusion::Strategy::Fuse).original;
    assert(original && original->peak_bytes == 3. * 128 * 64 * 4);
    const std::vector<Term>
        gated{op(0, "argument"), op(1, "argument"), op(2, "silu", {0}), op(3, "mul", {2, 1})};
    assert(plan(gated, {3}, settings).empty());
    settings.numerics = Policy::Numerical;
    assert(!plan(gated, {3}, settings).empty());
    auto host = gated;
    for (auto& term : host)
        term.type.device = "cpu";
    assert(plan(host, {3}, settings).empty());
    // An unsupported row direction ends the launch, but leaves the
    // elementwise region before it available for independent fusion.
    auto other_axis = gated;
    other_axis.push_back(op(4, "softmax", {3}));
    other_axis.back().attributes.emplace("dim", "0");
    const auto split = plan(other_axis, {4}, settings);
    assert(find(split, fusion::Strategy::Fuse).root == 3);
}

} // namespace

int
main() {
    machine::Target hardware;
    hardware.peak_flops = 1e13;
    hardware.bandwidth = 4e11;
    hardware.launch_us = 2.;
    hardware.sms = 48;
    fusion::Options settings;
    settings.target = &hardware;
    settings.numerics = Policy::Numerical;
    branched(settings);
    tiles(settings);
    staging(settings);
    contract(settings);
}
