#pragma once

#include "proofline/semantics/source_span.hpp"

#include <deque>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace proofline::semantics::python {

enum class Detail { Declarations, Bodies };

// Field selection for parsers that can build a declaration-only snapshot.
// Class bases, rebinding, imports and nested suites are sufficient to
// answer inheritance queries; the other syntax belongs to body lowering.
[[nodiscard]] bool declaration_field(std::string_view kind, std::string_view field);

struct Node;

// Field order is the parser's order. Null list entries matter for
// dictionaries with **unpacking and optional keyword defaults.
struct Field {
    using Children = std::vector<const Node*>;
    using Names = std::vector<std::string>;

    std::string name;
    // Store a direct operand inline. A binary operation has three such
    // fields; allocating separate lists for each dominates large projects.
    std::variant<std::string, const Node*, Children, Names> value;
    [[nodiscard]] std::span<const Node* const> children() const;
};

struct Node {
    std::string kind;
    SourceSpan location;
    std::vector<Field> fields;
    std::size_t decorator_prefix{};

    [[nodiscard]] const Node* child(std::string_view name) const;
    [[nodiscard]] const Node* first(std::string_view name) const;
    [[nodiscard]] std::span<const Node* const> children(std::string_view name) const;
    [[nodiscard]] std::string_view text(std::string_view name) const;
    [[nodiscard]] std::span<const std::string> strings(std::string_view name) const;
    [[nodiscard]] std::string dotted() const;
    [[nodiscard]] SourceSpan decorated() const;
};

// Nodes are stable across insertions and moves. A tree owns every node
// exactly once, including parser singletons such as Load and Add.
class SyntaxTree {
public:
    SyntaxTree() = default;
    SyntaxTree(const SyntaxTree&) = delete;
    SyntaxTree& operator=(const SyntaxTree&) = delete;
    SyntaxTree(SyntaxTree&&) = default;
    SyntaxTree& operator=(SyntaxTree&&) = default;

    Node& add(std::string kind, SourceSpan location);
    [[nodiscard]] const Node& root() const;

    // A project edit can insert a file before this tree. Relocate only
    // after releasing every index borrowing the preceding file order.
    void
    relocate(std::size_t file) {
        for (auto& node : nodes_)
            if (node.location.known())
                node.location.file = file;
    }

    [[nodiscard]] std::size_t
    size() const noexcept {
        return nodes_.size();
    }

private:
    std::deque<Node> nodes_;
};

struct SourceFile {
    std::string path, module, text;
    bool package{};
    SyntaxTree tree;

    [[nodiscard]] std::string_view slice(SourceSpan span) const;
};

} // namespace proofline::semantics::python
