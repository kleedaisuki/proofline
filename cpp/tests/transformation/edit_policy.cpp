#include "proofline/transformation/edit_policy.hpp"

#include <array>
#include <cassert>

int
main() {
    using namespace proofline::transformation::rewrites;
    using proofline::compiler::Edge;
    RewritePolicy policy;
    const std::array<Edge, 3> shapes{{{256, 16}, {16, 256}, {256, 16}}};
    const std::array<Edge, 2> steps{{{0, 1}, {3, 2}}};
    assert(!plan_chain(shapes, steps, policy).verdict.apply);
    assert(reuse(true, false, false, policy).apply);
    assert(!reuse(true, true, false, policy).apply);
    policy.numerics = Numerics::Algebraic;
    const ProductChoice choice = plan_chain(shapes, steps, policy);
    assert(choice.verdict.apply && choice.candidate.work == 262144);
    const std::array<std::optional<Shape>, 3> profiled{
        {std::nullopt, Shape{16, 256}, Shape{256, 16}}
    };
    const std::array<ChainSample, 5> examples{
        {{{1, 16}, 10}, {{256, 16}, 1}, {{128, 16}, 1.5}, {{128, 16}, 1.5}, {{512, 16}, 0}}
    };
    const auto variants = plan_chains(profiled, steps, examples, 1, policy);
    assert(variants.size() == 4 && variants[0].choice.verdict.apply);
    assert(variants[0].shape.front() == 128 && variants[0].weight == 3.);
    assert(
        variants[0].weighted_gain
        == 3. * (variants[0].choice.original_score - variants[0].choice.candidate_score)
    );
    for (std::size_t i = 1; i < variants.size(); ++i)
        assert(!variants[i].choice.verdict.apply);
    for (const ChainVariant& item : plan_chains(profiled, steps, examples, 0, policy))
        assert(!item.choice.verdict.apply);
    assert(!plan_chain(shapes, choice.candidate.steps, policy).verdict.apply);
    assert(!fold(true, policy).apply);
    const proofline::graph::Machine target{1e14, 1e12, 1e-6, 5e-6};
    Projection qkv{{32, 16, 16}, 64, 8, 2, false, false, true, true};
    assert(plan_projection(qkv, target, policy).verdict.apply);
    qkv.copy_outputs = true;
    const ProjectionChoice copied = plan_projection(qkv, target, policy);
    assert(!copied.verdict.apply && copied.copy_bytes == 2048);
    assert(copied.packing_bytes == 16384);
    const std::array<Site, 4> sites{{{0, 100, 8}, {1, 90, 7}, {90, 100, 2}, {1, 100, 6}}};
    const std::vector<std::size_t> chosen{1, 2};
    assert(select_edits(sites) == chosen);
}
