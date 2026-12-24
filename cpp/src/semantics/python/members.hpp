#pragma once

#include "proofline/semantics/python_index.hpp"
#include "proofline/semantics/semantic_program.hpp"

#include <unordered_map>
#include <unordered_set>

namespace proofline::semantics::python {

struct Formal {
    const Node& parameter;
    std::string kind;
    const Node* default_value;
};

[[nodiscard]] std::vector<Formal> formals(const Node& signature);
[[nodiscard]] std::string receiver_name(const Node& method);
[[nodiscard]] std::string member_name(const Node& expression, std::string_view receiver);
[[nodiscard]] std::string slot_key(const Node& key);

using Definitions = std::unordered_map<std::string, const FunctionDecl*>;

[[nodiscard]] std::vector<Member> discover_members(
    std::span<const SourceFile> files,
    const Definitions& definitions,
    const Index& index,
    const ClassDecl& model,
    const std::unordered_set<std::string>& model_names
);

} // namespace proofline::semantics::python
