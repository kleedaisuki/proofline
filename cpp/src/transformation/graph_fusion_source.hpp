#pragma once

#include "proofline/transformation/deployment.hpp"

#include <unordered_map>

namespace proofline::transformation::graph_fusion {

using LocalBindings = std::unordered_map<semantics::Id, std::string_view>;

struct Invocation {
    semantics::Id root;
    std::vector<semantics::Id> members, inputs;
    std::string callable;
    // When present, the first two ABI slots belong to the new product,
    // not to the children of the original Python expression.
    std::optional<deploy::Product> product{};
};

// A set of invocations is one graph cut. A private local can disappear
// only when the cut accounts for every one of its original consumers.
class Source {
public:
    Source(const deploy::Context&, const semantics::Function&, const tensor_ir::Function&);

    [[nodiscard]] const LocalBindings& locals() const;

    [[nodiscard]] std::optional<std::vector<deploy::TextEdit>>
    render(std::span<const Invocation>, std::vector<semantics::Id>& absorbed_calls) const;

private:
    struct Index;
    std::shared_ptr<const Index> index_;
};

} // namespace proofline::transformation::graph_fusion
