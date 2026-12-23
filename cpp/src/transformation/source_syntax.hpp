#pragma once

#include "proofline/semantics/python/arguments.hpp"
#include "proofline/transformation/deployment.hpp"

#include <algorithm>

namespace proofline::transformation::deploy::syntax {
using semantics::Term;

inline bool
contains(SourceSpan outer, SourceSpan inner) {
    return outer.file == inner.file && outer.begin <= inner.begin && inner.end <= outer.end;
}

// Source locations on SSA values identify definitions. In Python the use
// can be a different name, a repeated reference, or a keyword argument.
// Retain the syntax of each occurrence rather than replaying its producer.
inline std::vector<const Node*>
operands(const Node* n, const Term& t) {
    if (!n)
        return {};
    if (n->kind == "BinOp")
        return {n->child("left"), n->child("right")};
    if (n->kind == "UnaryOp")
        return {n->child("operand")};
    if (n->kind == "Compare")
        return {n->child("left"), n->child("comparators")};
    if (n->kind == "Attribute")
        return {n->child("value")};
    if (n->kind == "Subscript")
        return {n->child("value"), n->child("slice")};
    if (n->kind == "Tuple" || n->kind == "List" || n->kind == "Set") {
        const auto elements = n->children("elts");
        return {elements.begin(), elements.end()};
    }
    if (n->kind == "Slice") {
        std::vector<const Node*> bounds;
        for (auto key : {"lower", "upper", "step"})
            if (const Node* value = n->child(key))
                bounds.push_back(value);
        return bounds;
    }
    if (n->kind == "Return" || n->kind == "Expr" || n->kind == "Assign" || n->kind == "AnnAssign")
        return {n->child("value")};
    if (n->kind != "Call")
        return {};
    const auto args = n->children("args"), keys = n->children("keywords");
    std::vector<const Node*> result;
    if (t.inputs.size() == args.size() + keys.size() + 1)
        result.push_back(n->child("func")->child("value"));
    result.insert(result.end(), args.begin(), args.end());
    // The frontend binds named PyTorch operands in mathematical order.
    // Recover the corresponding use sites even for mm(mat2=b, input=a).
    for (const Node* kw : keys)
        result.push_back(kw->child("value"));
    if (keys.empty() || t.attributes.contains("starred"))
        return result;
    std::vector<std::string_view> names;
    names.reserve(keys.size());
    for (const Node* kw : keys)
        names.push_back(kw->text("arg"));
    if (!semantics::python::bind_tensor_inputs(t.op, result, names))
        return {};
    return result;
}

inline const Node*
assigned(const Node* stmt) {
    if (!stmt)
        return nullptr;
    if (stmt->kind == "AnnAssign")
        return stmt->child("target");
    if (stmt->kind == "Assign" && stmt->children("targets").size() == 1)
        return stmt->child("targets");
    return nullptr;
}

inline std::string
expression(const Context& ctx, const Node* n) {
    if (!n || !n->location.known())
        return {};
    std::string text(ctx.text(n->location));
    if (n->kind == "Name"
        || n->kind == "Attribute"
        || n->kind == "Call"
        || n->kind == "Subscript"
        || n->kind == "Constant")
        return text;
    return "(" + text + ")";
}

inline std::string
splice(const Context& ctx, SourceSpan outer, std::vector<TextEdit> edits) {
    std::ranges::sort(edits, {}, [](const TextEdit& edit) { return edit.span.begin; });
    std::string text;
    std::size_t next = outer.begin;
    for (const auto& [span, replacement] : edits) {
        if (!contains(outer, span) || span.begin < next || replacement.empty())
            return {};
        text.append(ctx.text({outer.file, next, span.begin}));
        text.append(replacement);
        next = span.end;
    }
    text.append(ctx.text({outer.file, next, outer.end}));
    return text;
}

inline TextEdit
remove(const Context& ctx, const Node& statement) {
    // Keep trailing comments outside the AST span. A one-line suite or an
    // otherwise empty branch still needs a statement after dead code removal.
    SourceSpan span = statement.location;
    const auto& text = ctx.files[span.file].text;
    const auto begin = text.find_last_of("\n\r", span.begin);
    const auto start = begin == std::string::npos ? 0 : begin + 1;
    const auto rest = text.find_first_not_of(" \t", span.end);
    if (text.find_first_not_of(" \t", start) != span.begin
        || (rest != std::string::npos && text[rest] == ';'))
        return {span, "pass"};
    const auto* parent = ctx.parent(&statement);
    if (!parent || std::ranges::none_of(parent->fields, [&](const auto& field) {
            const auto siblings = field.children();
            return siblings.size() > 1
                   && std::ranges::find(siblings, &statement) != siblings.end()
                   && std::ranges::any_of(siblings, [](const auto* item) {
                          return item
                                 && item->kind != "Assign"
                                 && item->kind != "Expr"
                                 && item->kind != "AnnAssign";
                      });
        }))
        return {span, "pass"};
    if (rest != std::string::npos && text[rest] == '#')
        return {{span.file, span.begin, rest}, ""};
    span.begin = start;
    span.end = rest == std::string::npos ? text.size() : rest + 1;
    if (rest != std::string::npos
        && text[rest] == '\r'
        && span.end < text.size()
        && text[span.end] == '\n')
        ++span.end;
    return {span, ""};
}

// AST locations end before a trailing comment but include comments inside
// a parenthesized expression. Retain the latter in the replacement, treating
// Python string tokens as opaque (a # in a literal is not a comment).
inline void
preserve_comments(const Context& ctx, TextEdit& edit) {
    const auto text = ctx.text(edit.span);
    if (!text.contains('#'))
        return;
    std::vector<std::string_view> comments;
    std::string_view retained(edit.replacement);
    for (std::size_t i = 0; i < text.size();) {
        const char ch = text[i++];
        if (ch == '#') {
            std::size_t end = text.find_first_of("\r\n", i);
            if (end == text.npos)
                end = text.size();
            const auto comment = text.substr(i - 1, end - i + 1);
            if (const auto found = retained.find(comment); found != retained.npos)
                retained.remove_prefix(found + comment.size());
            else
                comments.push_back(comment);
            i = end;
        } else if (ch == '\'' || ch == '"') {
            const bool triple = i + 1 < text.size() && text[i] == ch && text[i + 1] == ch;
            const auto quote = text.substr(i - 1, triple ? 3 : 1);
            i += triple ? 2 : 0;
            while (i < text.size() && !text.substr(i).starts_with(quote))
                i += text[i] == '\\' ? 2 : 1;
            i += quote.size();
        }
    }
    if (comments.empty())
        return;
    const std::string indent = ctx.indent(edit.span);
    const auto before = std::string_view(ctx.files[edit.span.file].text).substr(0, edit.span.begin);
    const bool standalone = before.size() - (before.find_last_of("\r\n") + 1) == indent.size();
    const auto leading = text.substr(0, text.find_first_not_of(" \t\f"));
    std::string result;
    if (!standalone && !edit.replacement.empty() && edit.replacement != "pass") {
        result = "(\n";
        for (auto comment : comments)
            result += indent + "    " + std::string(comment) + "\n";
        result += indent + "    " + edit.replacement + "\n" + indent + ")";
    } else {
        if (!standalone && edit.replacement == "pass") {
            result = "pass  ";
            edit.replacement.clear();
        }
        for (auto comment : comments) {
            result.append(leading);
            result.append(comment);
            result += "\n" + indent;
        }
        result += edit.replacement;
    }
    edit.replacement = std::move(result);
}

} // namespace proofline::transformation::deploy::syntax
