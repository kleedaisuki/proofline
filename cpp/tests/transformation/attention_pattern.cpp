#include "proofline/transformation/attention_pattern.hpp"

#include <cassert>
#include <cmath>

using namespace proofline::transformation::attention;

int
main() {
    const std::vector<proofline::semantics::Instruction> input{
        {1, "query", {}},
        {2, "key", {}},
        {3, "value", {}},
        {4, "mul", {1}},
        {5, "bmm", {4, 2}},
        {6, "div", {5}},
        {7, "tanh", {6}},
        {8, "mul", {7}},
        {9, "add", {8}},
        {10, "_softmax", {9}},
        {11, "bmm", {10, 3}},
    };
    const proofline::semantics::Region region(input, {11});
    std::unordered_map<Id, Facts> facts;
    Ids active;
    for (const auto& instruction : input) {
        active.push_back(instruction.id);
        facts[instruction.id].traffic = 2048;
    }
    facts[4].scalar = 0.25;
    facts[4].operands = {{1, {2, 4, 8, 16}}};
    facts[5].gemm = true;
    facts[5].operands = {{4, {2, 4, 8, 16}}, {2, {2, 4, 16, 12}}};
    facts[6].scalar = 30.;
    facts[8].scalar = 30.;
    facts[9].operands = {{8, {2, 4, 8, 12}}, {{}, {1, 1, 1, 12}, false, true}};
    facts[9].parameter_bytes = 48;
    facts[10].last_dim = true;
    facts[11].gemm = true;
    facts[11].operands = {{10, {2, 4, 8, 12}}, {3, {2, 4, 12, 32}}};
    const auto matches = recognize(region, facts, active, 2.);
    assert(matches.size() == 1);
    const auto& pattern = matches.front();
    assert(pattern.scale == 0.25 && pattern.cap == 30.);
    assert(pattern.score_bytes == 1536);
    assert(pattern.bias && pattern.mask_gradient && pattern.mask_bytes == 48.);
    assert(
        (pattern.query_inputs == Ids{1}
         && pattern.key_inputs == Ids{2}
         && pattern.value_inputs == Ids{3})
    );
    assert((pattern.key == Shape{2, 4, 12, 16}));
    assert(recognize(proofline::semantics::Region(input, {10, 11}), facts, active, 2.).empty());
    auto logarithmic = input;
    logarithmic[9].name = "_log_softmax";
    assert(recognize(proofline::semantics::Region(logarithmic, {11}), facts, active, 2.).empty());
    facts[11].operands.front().view_changed = true;
    assert(recognize(region, facts, active, 2.).empty());
    facts[11].operands.front().view_changed = false;
    facts[6].scalar.reset();
    assert(recognize(region, facts, active, 2.).empty());
    facts[6].scalar = 30.;
    facts[5].inferred_heads = facts[11].inferred_heads = 2;
    facts[5].expansions = {2};
    facts[11].expansions = {3};
    const auto alternatives = recognize(region, facts, active, 2.);
    assert(
        alternatives.size() == 2 && alternatives[0].kv_heads == 4 && alternatives[1].kv_heads == 8
    );
}
