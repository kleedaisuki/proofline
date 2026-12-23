#include "proofline/transformation/tensor_ir.hpp"

#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::transformation::tensor_ir;
using proofline::semantics::Effect;
using proofline::semantics::Program;
using proofline::semantics::Shape;
using proofline::semantics::Term;
using proofline::transformation::rewrites::Numerics;
using proofline::transformation::rewrites::RewritePolicy;
using Ids = std::vector<Id>;

Function
lower(std::vector<Term> terms, Ids outputs) {
    Program program;
    program.functions.push_back({"Net.forward", "Net", {}, {}, {}, std::move(terms), outputs});
    return optimize(program).functions.at(0);
}

Term
matrix(Id id, std::string op, Ids inputs, Shape shape) {
    Term term{id, std::move(op), std::move(inputs)};
    term.type.shape = std::move(shape);
    term.type.dtype = "float32";
    term.type.device = "cuda:0";
    term.location = {1, static_cast<std::size_t>(id), static_cast<std::size_t>(id + 1)};
    return term;
}

void
reassociate() {
    // The second weight is read after the first product. Replacing the
    // earlier product in situ would create an invalid forward reference.
    Program program;
    program.functions.push_back(
        {"Chain.forward",
         "Chain",
         {},
         {"x"},
         {},
         {matrix(0, "argument", {}, {"256", "16"}),
          matrix(1, "parameter", {}, {"16", "256"}),
          matrix(2, "matmul", {0, 1}, {"256", "256"}),
          matrix(3, "parameter", {}, {"256", "16"}),
          matrix(4, "matmul", {2, 3}, {"256", "16"})},
         {4}}
    );
    assert(optimize(program).functions.front().edits.empty());
    RewritePolicy algebraic;
    algebraic.numerics = Numerics::Algebraic;
    const Module optimized = optimize(program, algebraic);
    const Function& chain = optimized.functions.at(0);
    const Edit& edit = chain.edits.at(0);
    assert(edit.action == Action::Reassociate && edit.before == Ids({4, 2}));
    assert(edit.original_work == 4194304 && edit.replacement_work == 262144);
    const Block& block = chain.blocks.at(0);
    const Instruction& inner = block.instructions.at(3);
    const Instruction& outer = block.instructions.at(4);
    assert(inner.term.id == 5 && inner.term.inputs == Ids({1, 3}));
    assert(inner.term.type.shape == Shape({"16", "16"}));
    assert(inner.origins == Ids({4, 2}) && outer.origins == inner.origins);
    assert(outer.term.id == 4 && outer.term.inputs == Ids({0, 5}));
    assert(outer.term.location == program.functions.front().terms.back().location);
    assert(block.launches.size() == 2 && block.launches[1].dependencies == Ids{5});
    auto& function = program.functions.front();
    assert(function.terms[2].inputs == Ids({0, 1}) && function.terms[4].inputs == Ids({2, 3}));
    function.outputs.push_back(2);
    assert(optimize(program, algebraic).functions.front().edits.empty());
    function.outputs.pop_back();
    function.terms[3].type.shape = Shape{"257", "16"};
    assert(optimize(program, algebraic).functions.front().edits.empty());
    function.terms[3].type.shape = Shape{"N", "16"};
    assert(optimize(program, algebraic).functions.front().edits.empty());
}

void
reuse() {
    const Function reused = lower(
        {{0, "argument"},
         {1, "relu", {0}},
         {2, "neg", {0}},
         {3, "relu", {0}},
         {4, "add", {1, 3}},
         {5, "return", {4}, Effect::Host}},
        {4}
    );
    assert(reused.edits.at(0).action == Action::Erase && reused.edits.at(0).before == Ids{2});
    assert(reused.edits.at(1).action == Action::Reuse && reused.edits.at(1).after == Ids{1});
    const auto& block = reused.blocks.at(0);
    assert(block.instructions.at(1).origins == Ids({1, 3}));
    assert(block.instructions.at(2).term.inputs == Ids({1, 1}));
    assert(block.launches.at(0).members == Ids({1, 4}));

    Term first{1, "gelu", {0}};
    first.attributes["approximate"] = "none";
    Term second{2, "gelu", {0}};
    second.attributes["approximate"] = "tanh";
    assert(lower({{0, "argument"}, first, second, {3, "add", {1, 2}}}, {3}).edits.empty());
    const auto visible =
        lower({{0, "argument"}, {1, "relu", {0}}, {2, "relu", {0}}, {3, "tuple", {1, 2}}}, {3});
    assert(visible.edits.empty());
}

void
order() {
    Term view{1, "view", {0}};
    view.alias = 0;
    Term write{3, "add_", {1}, Effect::Write};
    write.alias = 1;
    const auto mutation = lower(
        {{0, "argument"}, view, {2, "relu", {0}}, write, {4, "relu", {0}}, {5, "add", {2, 4}}},
        {5}
    );
    assert(mutation.edits.empty());
    const auto& ops = mutation.blocks.front().instructions;
    assert(ops[2].input_versions == std::vector<std::size_t>{0});
    assert(ops[3].storage == 0 && ops[3].version == 1);
    assert(ops[4].input_versions == std::vector<std::size_t>{1});
    assert(ops[4].fences == Ids{3});

    Term later{3, "relu", {0}};
    later.dependencies = {2};
    const auto ordered = lower({{0, "argument"}, {2, "relu", {0}}, later}, {3});
    assert(ordered.edits.empty() && ordered.blocks.size() == 2);
    assert(ordered.blocks.front().outputs == Ids({0, 2}));
    const auto& guarded = ordered.blocks.back();
    assert(guarded.arguments == Ids({0, 2}));
    assert(guarded.instructions.front().fences == Ids{2});
    assert(guarded.instructions.front().term.inputs == Ids{0});
    assert(guarded.launches.front().inputs == Ids{0});
    assert(guarded.launches.front().dependencies == Ids{2});

    Term store{4, "gpu.store", {0, 3}, Effect::Write};
    store.writes = {0};
    const auto device = lower(
        {{0, "argument"},
         {1, "gpu.load", {0}, Effect::State},
         {2, "constant"},
         {3, "add", {1, 2}},
         store},
        {}
    );
    assert(device.blocks.at(0).launches.empty());
    assert(device.blocks.at(0).instructions.back().term.writes == Ids{0});
}

void
branches() {
    Program program;
    program.functions.push_back(
        {"Branch.forward",
         "Branch",
         {},
         {"x"},
         {{0, 0, "entry"}, {1, 0, "then", 1}, {2, 0, "else", 1}},
         {{0, "argument"},
          {1, "gt", {0, 0}},
          {2, "relu", {0}, Effect::Pure, {}, 1},
          {3, "relu", {0}, Effect::Pure, {}, 2},
          {4, "phi", {1, 2, 3}}},
         {4}}
    );
    const auto optimized = optimize(program);
    const auto& branch = optimized.functions.at(0);
    assert(branch.edits.empty());
    assert(branch.blocks.size() == 4);
    assert(branch.blocks[1].scope == 1 && branch.blocks[1].arguments == Ids{0});
    assert(branch.blocks[2].scope == 2 && branch.blocks[2].outputs == Ids{3});
    assert(branch.blocks[3].scope == 0 && branch.blocks[3].arguments == Ids({1, 2, 3}));
}

void
inline_helpers() {
    Program program;
    program.functions.push_back(
        {"layers.activation",
         {},
         {1, 0, 40},
         {"x"},
         {},
         {{0, "argument"},
          {1, "relu", {0}, Effect::Pure, {1, 6, 12}},
          {2, "mul", {1, 0}, Effect::Pure, {1, 6, 16}},
          {3, "return", {2}, Effect::Host}},
         {2}}
    );
    Term call{20, "call", {10}, Effect::Opaque, {0, 100, 116}};
    call.target = "layers.activation";
    program.functions.push_back(
        {"model.Net.forward",
         "model.Net",
         {},
         {"x"},
         {},
         {{10, "argument"}, call, {30, "neg", {20}}},
         {30}}
    );
    const Module joint = optimize(program);
    const Function& caller = joint.functions.at(1);
    const auto& site = caller.inlines.at(0);
    assert(site.target == "layers.activation" && site.call == 20);
    assert(site.arguments.at(0).first == 0 && site.arguments.at(0).second == 10);
    assert(site.results.at(1).first == 2 && site.results.at(1).second == 20);
    const Block& block = caller.blocks.at(0);
    assert(block.instructions.at(1).term.location.file == 1);
    assert(block.instructions.at(3).term.op == "neg");
    assert(block.launches.at(0).members == Ids({site.results.at(0).second, 20, 30}));
    assert(joint.functions.size() == 2 && program.functions.at(1).terms.at(1).op == "call");

    Term& source = program.functions.at(1).terms.at(1);
    source.attributes["decorated"] = "true";
    assert(optimize(program).functions.at(1).inlines.empty());
    source.attributes.clear();
    source.op = "call_module";
    assert(optimize(program).functions.at(1).inlines.empty());
    source.op = "call";
    program.functions[0].terms[1].effect = Effect::Random;
    assert(optimize(program).functions.at(1).inlines.empty());
    program.functions[0].terms[1].effect = Effect::Pure;
    program.functions.at(1).terms.pop_back();
    program.functions.at(1).outputs = {20};
    assert(optimize(program).functions.at(1).inlines.empty());
}
} // namespace

int
main() {
    reassociate();
    reuse();
    order();
    branches();
    inline_helpers();
    try {
        (void)lower({{1, "add", {0, 0}}}, {1});
        assert(false);
    } catch (const std::invalid_argument&) {}
}
