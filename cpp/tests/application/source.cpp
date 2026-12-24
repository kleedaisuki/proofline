#include "proofline/application/source.hpp"

#include <cassert>

int
main() {
    using namespace proofline;
    using namespace proofline::application::source;
    using namespace proofline::semantics;
    const auto map = SourceMap::index("模型.py", "模型", false, "类\r\n测试\n");
    assert(map.offset({2, 0}) == 5);
    assert(map.position(11).line == 2);
    assert(map.position(11).column == 6);
    Program graph;
    auto& fn = graph.functions.emplace_back();
    fn.symbol = "branch";
    fn.parameters = {"x"};
    fn.blocks.push_back({0, 0, "entry"});
    Term& x = fn.terms.emplace_back();
    x.id = 0;
    x.op = "argument";
    x.attributes["name"] = "x";
    fn.terms.push_back({1, "relu", {0}});
    fn.terms.push_back({2, "relu", {0}});
    fn.terms.push_back({3, "mul", {1, 2}});
    fn.outputs = {3};
    Request request;
    request.view = View::Optimize;
    request.link.inputs["x"].shape = Shape{"batch", "16"};
    Image image;
    image.program = std::move(graph);
    const auto result = study(std::move(image), request);
    assert(result.image.program->functions.front().terms.size() == 4);
    const auto& body = result.optimized->functions.front();
    assert(body.blocks.front().instructions.size() == 3);
    assert(body.blocks.front().instructions.back().term.inputs == std::vector<Id>({1, 1}));
}
