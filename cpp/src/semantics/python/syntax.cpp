#include "proofline/semantics/python/syntax.hpp"

#include <stdexcept>
#include <utility>

namespace proofline::semantics::python {

bool
declaration_field(std::string_view kind, std::string_view field) {
    if (kind == "ClassDef" || kind == "FunctionDef" || kind == "AsyncFunctionDef")
        return field == "name"
               || field == "bases"
               || field == "args"
               || field == "body"
               || field == "decorator_list";
    if (kind == "arg")
        return field == "arg";
    if (kind == "arguments")
        return field != "defaults" && field != "kw_defaults";
    if (kind == "Name" || kind == "Attribute" || kind == "Tuple" || kind == "List")
        return field != "ctx";
    if (kind == "alias" || kind == "Import" || kind == "ImportFrom")
        return true;
    if (kind == "Assign"
        || kind == "AnnAssign"
        || kind == "AugAssign"
        || kind == "Delete"
        || kind == "Constant")
        return field == "target" || field == "targets" || field == "value";
    if (kind == "If" || kind == "While" || kind == "For" || kind == "AsyncFor")
        return field == "body" || field == "orelse" || field == "target";
    if (kind == "Try" || kind == "TryStar")
        return true;
    if (kind == "With" || kind == "AsyncWith")
        return field == "body" || field == "items";
    if (kind == "withitem")
        return field == "optional_vars";
    if (kind == "Match")
        return field == "cases";
    return field == "body" && (kind == "Module" || kind == "match_case" || kind == "ExceptHandler");
}

std::span<const Node* const>
Field::children() const {
    if (const auto* child = std::get_if<const Node*>(&value))
        return {child, 1};
    if (const auto* list = std::get_if<Children>(&value))
        return *list;
    return {};
}

const Node*
Node::child(std::string_view name) const {
    return first(name);
}

const Node*
Node::first(std::string_view name) const {
    const auto list = children(name);
    return list.empty() ? nullptr : list.front();
}

std::span<const Node* const>
Node::children(std::string_view name) const {
    for (const Field& field : fields)
        if (field.name == name)
            return field.children();
    return {};
}

std::string_view
Node::text(std::string_view name) const {
    for (const Field& field : fields)
        if (field.name == name && std::holds_alternative<std::string>(field.value))
            return std::get<std::string>(field.value);
    return {};
}

std::span<const std::string>
Node::strings(std::string_view name) const {
    for (const Field& field : fields)
        if (field.name == name && std::holds_alternative<Field::Names>(field.value))
            return std::get<Field::Names>(field.value);
    return {};
}

std::string
Node::dotted() const {
    const Node* base = this;
    std::vector<std::string_view> names;
    while (base && base->kind == "Attribute") {
        names.push_back(base->text("attr"));
        base = base->child("value");
    }
    if (!base || base->kind != "Name")
        return {};
    std::string result(base->text("id"));
    for (auto it = names.rbegin(); it != names.rend(); ++it) {
        result += '.';
        result += *it;
    }
    return result;
}

SourceSpan
Node::decorated() const {
    return {location.file, location.begin - decorator_prefix, location.end};
}

Node&
SyntaxTree::add(std::string kind, SourceSpan location) {
    return nodes_.emplace_back(Node{std::move(kind), location, {}});
}

const Node&
SyntaxTree::root() const {
    if (nodes_.empty())
        throw std::invalid_argument("source unit requires a syntax tree");
    return nodes_.front();
}

std::string_view
SourceFile::slice(SourceSpan span) const {
    if (span.begin > span.end || span.end > text.size())
        throw std::invalid_argument(path + ": invalid source interval");
    return std::string_view(text).substr(span.begin, span.end - span.begin);
}

} // namespace proofline::semantics::python
