#include <proofline/proofline.hpp>

#include <iostream>
#include <utility>

int
main() {
    using namespace proofline;
    namespace source = application::source;
    namespace machine = transformation::machine;

    // A non-Python frontend owns its semantic program. Its argument shapes
    // are a workload query, not part of the definition.
    source::Image image;
    semantics::Function& fn = image.program.emplace().functions.emplace_back();
    fn.symbol = "project";
    fn.parameters = {"x", "y", "w"};
    fn.blocks.push_back({0, 0, "entry"});
    for (const std::string& name : fn.parameters) {
        semantics::Term& input = fn.terms.emplace_back();
        input.id = fn.terms.size() - 1;
        input.op = "argument";
        input.attributes["name"] = name;
    }
    fn.terms.push_back({3, "add", {0, 1}});
    fn.terms.push_back({4, "relu", {3}});
    fn.terms.push_back({5, "matmul", {4, 2}});
    fn.outputs = {5};

    source::Request request;
    request.view = source::View::Optimize;
    request.policy.numerics = transformation::rewrites::Numerics::Numerical;
    request.link.entry = fn.symbol;
    request.link.inputs["x"] = {semantics::Shape{"256", "1024"}, "fp32", "cuda", "strided"};
    request.link.inputs["y"] = request.link.inputs.at("x");
    request.link.inputs["w"] = {semantics::Shape{"1024", "64"}, "fp32", "cuda", "strided"};
    request.target.emplace().objective = machine::Objective::Memory;
    const source::Study result = source::study(std::move(image), request);
    for (const auto& cut : result.graph_plans.at("project")) {
        if (!cut.decision)
            continue;
        const machine::Decision& plan = *cut.decision;
        const machine::Variant& selected = plan.variants.at(plan.selected);
        if (selected.name == "tile_recompute" && machine::peak(selected) == 0.) {
            std::cout << plan.site << ": " << selected.name << '\n';
            return 0;
        }
    }
    return 1;
}
