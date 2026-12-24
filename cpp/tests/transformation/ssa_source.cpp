#include "proofline/semantics/python_lowering.hpp"
#include "proofline/transformation/deployment.hpp"

#include <array>
#include <cassert>

namespace {
using namespace proofline::semantics;
using namespace proofline::semantics::python;
using namespace proofline::transformation;

// A compact front-end snapshot for a standalone C++ consumer. The source
// operands here are uses, distinct from the spans of the formal arguments.
SourceFile
chain() {
    SourceFile file;
    file.path = "ops.py";
    file.module = "ops";
    file.text = "def apply(x, u, d):\r\n    return (x @ u) @ d  # keep\r\n";
    auto& tree = file.tree;
    auto& root = tree.add("Module", {0, 0, file.text.size()});
    const auto expr = file.text.find("(x @");
    const auto end = file.text.find("  #");
    auto& fn = tree.add("FunctionDef", {0, 0, end});
    auto& args = tree.add("arguments", {});
    Field::Children formals, operands;
    const auto& load = tree.add("Load", {});
    for (const std::string name : {"x", "u", "d"}) {
        const auto first = file.text.find(name, file.text.find('('));
        auto& arg = tree.add("arg", {0, first, first + 1});
        arg.fields = {{"arg", name}};
        formals.push_back(&arg);
        const auto use = file.text.find(name, expr);
        auto& node = tree.add("Name", {0, use, use + 1});
        node.fields = {{"id", name}, {"ctx", &load}};
        operands.push_back(&node);
    }
    args.fields = {{"args", formals}};
    const auto& mm = tree.add("MatMult", {});
    auto& inner = tree.add("BinOp", {0, expr + 1, file.text.find(')', expr)});
    inner.fields = {{"left", operands[0]}, {"op", &mm}, {"right", operands[1]}};
    auto& outer = tree.add("BinOp", {0, expr, end});
    outer.fields = {{"left", &inner}, {"op", &mm}, {"right", operands[2]}};
    auto& ret = tree.add("Return", {0, file.text.find("return"), end});
    ret.fields = {{"value", &outer}};
    fn.fields = {{"name", "apply"}, {"args", &args}, {"body", &ret}};
    root.fields = {{"body", &fn}};
    return file;
}

} // namespace

int
main() {
    const std::array<SourceFile, 1> files{chain()};
    const Index index = index_project(files);
    const Program source = lower(files, index, Exports::Library);
    LinkRequest request;
    request.entry = "ops.apply";
    request.inputs["u"].shape = Shape{"8", "64"};
    request.inputs["d"].shape = Shape{"64", "8"};
    rewrites::RewritePolicy policy;
    const deploy::Settings settings;
    const auto transform = [&](const machine::Target* target = nullptr) {
        const Linkage linked = link_program(source, request);
        const auto module = tensor_ir::optimize(linked.program, policy, target);
        const deploy::Context
            context(files, index, source, linked, module, policy, settings, target);
        auto offers = deploy::ssa_source(context);
        for (const auto& family : offers) {
            if (family.rule != "reassociate")
                continue;
            assert(family.product && family.product->left == "x");
            assert(family.product->right == "(u @ d)");
            assert(family.alternatives.front().gain > 1);
        }
        return deploy::select(context, std::move(offers));
    };

    request.inputs["x"].shape = Shape{"128", "8"};
    assert(transform().changes.empty());
    policy.numerics = rewrites::Numerics::Algebraic;
    const auto plan = transform();
    assert(plan.decisions.size() == 1 && plan.decisions.front().rule == "reassociate");
    assert(
        plan.revisions.at(0).text == "def apply(x, u, d):\r\n    return (x @ (u @ d))  # keep\r\n"
    );
    assert(files[0].slice(plan.changes.at(0).edit.span) == "(x @ u) @ d");
    request.inputs["x"].shape = Shape{"2", "8"};
    assert(transform().changes.empty());
    request.inputs["x"].shape = Shape{"B", "8"};
    const auto dynamic = transform();
    assert(dynamic.decisions.at(0).rule == "dynamic_reassociate");
    const auto& code = dynamic.revisions.at(0).text;
    assert(code.contains("(a @ (b @ c))") && code.contains("((a @ b) @ c)"));
    assert(code.contains("  # keep\r\n"));

    // The left tree uses 48 temporary elements and less arithmetic. The
    // right tree needs 36 and deliberately loses on measured latency.
    request.inputs["x"].shape = Shape{"2", "6"};
    request.inputs["u"].shape = Shape{"6", "24"};
    request.inputs["d"].shape = Shape{"24", "6"};
    const auto site = "ops.apply:" + std::to_string(plan.decisions.front().origins.front());
    machine::Target target;
    target.measurements[site] = {{"original", 1.}, {"reassociate", 5.}};
    assert(transform(&target).changes.empty());
    target.objective = machine::Objective::Memory;
    const auto compact = transform(&target);
    const auto& decision = compact.decisions.at(0).decision;
    assert(decision.selected == 1);
    assert(machine::peak(decision.variants.front()) == 48 * 4);
    assert(machine::peak(decision.variants.back()) == 36 * 4);
    assert(compact.revisions.at(0).text == plan.revisions.at(0).text);

    target.objective = machine::Objective::Latency;
    target.measurements[site] = {{"original", 5.}, {"reassociate", 1.}};
    target.peak_measurements[site] = {{"original", 512.}, {"reassociate", 256.}};
    const auto measured = transform(&target);
    assert(measured.revisions.at(0).text == plan.revisions.at(0).text);
    assert(machine::peak(measured.decisions.at(0).decision.variants.front()) == 512.);
    assert(machine::peak(measured.decisions.at(0).decision.variants.back()) == 256.);
}
