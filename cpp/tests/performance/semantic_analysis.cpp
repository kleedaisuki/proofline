#include "proofline/performance/semantic_analysis.hpp"

#include <array>
#include <cassert>

int
main() {
    using namespace proofline::semantics;
    using proofline::performance::analyze_semantics;
    Program program;
    auto& fn = program.functions.emplace_back();
    fn.symbol = "net.project";
    fn.blocks = {{0, 0, "entry"}, {1, 0, "if", 3}, {2, 0, "else", 3}};
    fn.terms = {
        {.id = 1, .op = "argument", .type = {Shape{"B", "M", "K"}}},
        {.id = 2, .op = "parameter", .type = {Shape{"128", "32"}}},
        {.id = 3, .op = "predicate", .effect = Effect::Host},
        {.id = 4, .op = "matmul", .inputs = {1, 2}, .block = 1},
        {.id = 5, .op = "custom", .inputs = {1}, .effect = Effect::Opaque, .block = 2},
    };
    fn.outputs = {4, 5};
    const auto linked = link_program(program);
    const auto symbolic = analyze_semantics(linked);
    const auto& product = symbolic.at(3);
    assert(product.function == fn.symbol && product.block == 1 && product.id == 4);
    assert(product.status == "symbolic" && !product.flops->value);
    assert(product.constraints.size() == 1);
    const std::array<std::string, 3> names{"K", "M", "B"};
    const auto work = product.flops->tape->bind(names);
    assert(work.evaluate(std::array{128., 256., 8.}) == 16777216);
    const auto known = analyze_semantics(linked, {{"B", 8}, {"M", 256}, {"K", 128}});
    assert(known.at(3).flops->value == 16777216);
    assert(known.at(3).constraints.front().value == 1);
    assert(known.at(4).status == "unknown" && known.at(4).block == 2 && !known.at(4).flops);
    const auto invalid = analyze_semantics(linked, {{"B", 8}, {"M", 256}, {"K", 16}});
    assert(invalid.at(3).status == "invalid" && !invalid.at(3).flops->value);
    assert(invalid.at(3).constraints.front().value == 0);

    auto alternative = linked;
    auto& facts = alternative.functions.front().facts.at(4);
    facts.flops = "2 * (M // stride)";
    facts.constraints.clear();
    const auto zero = analyze_semantics(alternative, {{"M", 128}, {"stride", 0}});
    assert(zero.at(3).status == "invalid" && !zero.at(3).flops->error.empty());
    facts.constraints.push_back("external_check(M)");
    const auto opaque = analyze_semantics(alternative, {{"M", 128}, {"stride", 2}});
    assert(opaque.at(3).status == "unsupported" && !opaque.at(3).flops->value);
    assert(opaque.at(3).constraints.front().source == "external_check(M)");
}
