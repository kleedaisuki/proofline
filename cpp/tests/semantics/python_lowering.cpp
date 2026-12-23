#include "proofline/semantics/python_lowering.hpp"
#include "proofline/semantics/python/operators.hpp"

#include <array>
#include <cassert>

int
main() {
    using namespace proofline::semantics;
    using namespace proofline::semantics::python;

    // The standalone C++ consumer can lower directly from a syntax snapshot.
    // Repeated occurrences of an operand are preserved independently of its
    // spelling, and a return is both a control effect and an observable exit.
    std::array<SourceFile, 1> files;
    auto& file = files[0];
    file.module = "net";
    file.text =
        "from torch.nn import Module\nclass Net(Module):\n def forward(self, x): return x @ x";
    auto& tree = file.tree;
    auto& root = tree.add("Module", {0, 0, file.text.size()});
    auto& imported = tree.add("ImportFrom", {0, 0, 27});
    auto& alias = tree.add("alias", {0, 21, 27});
    alias.fields = {{"name", "Module"}};
    imported.fields = {{"module", "torch.nn"}, {"names", &alias}};

    auto& cls = tree.add("ClassDef", {0, 28, file.text.size()});
    auto& base = tree.add("Name", {0, 38, 44});
    base.fields = {{"id", "Module"}};
    auto& fn = tree.add("FunctionDef", {0, file.text.find("def"), file.text.size()});
    auto& args = tree.add("arguments", {});
    auto& self = tree.add("arg", {0, 60, 64});
    auto& x = tree.add("arg", {0, 66, 67});
    self.fields = {{"arg", "self"}};
    x.fields = {{"arg", "x"}};
    args.fields = {{"args", Field::Children{&self, &x}}};

    auto& ret = tree.add("Return", {0, file.text.find("return"), file.text.size()});
    auto& product = tree.add("BinOp", {0, file.text.find("x @"), file.text.size()});
    auto& op = tree.add("MatMult", {});
    auto& lhs = tree.add("Name", {0, product.location.begin, product.location.begin + 1});
    auto& rhs = tree.add("Name", {0, product.location.end - 1, product.location.end});
    lhs.fields = rhs.fields = {{"id", "x"}};
    product.fields = {{"op", &op}, {"left", &lhs}, {"right", &rhs}};
    ret.fields = {{"value", &product}};
    fn.fields = {{"name", "forward"}, {"args", &args}, {"body", &ret}};
    cls.fields = {{"name", "Net"}, {"bases", &base}, {"body", &fn}};
    root.fields = {{"body", Field::Children{&imported, &cls}}};

    const Program program = lower(files, index_project(files));
    assert(program.models.size() == 1 && program.functions.size() == 1);
    const auto& forward = program.functions.at(0);
    assert(forward.symbol == "net.Net.forward");
    assert(forward.terms.size() == 4);
    const auto& term = forward.terms.at(2);
    assert(term.op == "matmul" && file.slice(term.location) == "x @ x");
    assert((term.inputs == std::vector<Id>{1, 1}));
    assert(forward.outputs == std::vector<Id>{term.id});
    assert(forward.terms.back().effect == Effect::Host);
    assert(torch_operator("torch.mm", false)->name == term.op);
    assert(torch_operator("torch.nn.functional.dropout", false)->effect == Effect::Random);
    assert(torch_operator("view", true)->view);
    assert(torch_operator("copy_", true)->effect == Effect::Write);
    assert(!torch_operator("project.mm", false));
}
