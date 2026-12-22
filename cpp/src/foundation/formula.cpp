#include "proofline/formula.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace proofline::expression {
namespace {
constexpr std::array comparisons{"<", "<=", ">", ">=", "==", "!="};

void
arity(const std::string& op, std::size_t count, std::size_t expected) {
    if (count != expected)
        throw std::invalid_argument(
            op + " expects " + std::to_string(expected) + " arguments, got " + std::to_string(count)
        );
}
} // namespace

struct Formula::Node {
    enum class Kind { Literal, Input, Operation, Call, Compare };
    Kind kind;
    double literal{};
    std::string name;
    std::vector<Formula> children;
    std::vector<std::string> relations;
};

Formula::Formula(Node node)
    : root_(std::make_shared<Node>(std::move(node))) {}

Formula::Formula(double value)
    : Formula(Node{Node::Kind::Literal, value, {}, {}, {}}) {
    if (!std::isfinite(value))
        throw std::invalid_argument("expected a finite number");
}

Formula
Formula::variable(std::string name) {
    if (name.empty())
        throw std::invalid_argument("empty expression input");
    return Formula(Node{Node::Kind::Input, 0, std::move(name), {}, {}});
}

Formula
Formula::apply(std::string op, std::vector<Formula> operands) {
    constexpr std::array binary{"+", "-", "*", "/", "//", "%"};
    if (op == "and" || op == "or") {
        if (operands.size() < 2)
            throw std::invalid_argument(op + " requires at least two operands");
    } else if (op == "if")
        arity(op, operands.size(), 3);
    else if (op == "neg" || op == "not")
        arity(op, operands.size(), 1);
    else if (
        std::ranges::find(binary, op) != binary.end()
        || std::ranges::find(comparisons, op) != comparisons.end()
    )
        arity(op, operands.size(), 2);
    else
        throw std::invalid_argument("unsupported operation: " + op);
    return Formula(Node{Node::Kind::Operation, 0, std::move(op), std::move(operands), {}});
}

Formula
Formula::call(std::string name, std::vector<Formula> arguments) {
    constexpr std::array unary{"sqrt", "log", "log2", "exp", "ceil", "floor", "round", "abs"};
    if (name == "min" || name == "max") {
        if (arguments.empty())
            throw std::invalid_argument(name + " requires at least one operand");
    } else if (name == "pow" || name == "ceildiv")
        arity(name, arguments.size(), 2);
    else if (std::ranges::find(unary, name) != unary.end())
        arity(name, arguments.size(), 1);
    else
        throw std::invalid_argument("unknown function '" + name + "'");
    return Formula(Node{Node::Kind::Call, 0, std::move(name), std::move(arguments), {}});
}

Formula
Formula::compare(std::vector<std::string> relations, std::vector<Formula> operands) {
    if (relations.empty() || relations.size() + 1 != operands.size())
        throw std::invalid_argument("each comparison needs adjacent operands");
    for (const std::string& op : relations)
        if (std::ranges::find(comparisons, op) == comparisons.end())
            throw std::invalid_argument("unsupported comparison: " + op);
    return Formula(Node{Node::Kind::Compare, 0, {}, std::move(operands), std::move(relations)});
}

struct Formula::Compiler {
    std::vector<Instruction> code;
    std::unordered_map<std::string_view, std::size_t> slots;
    std::vector<std::string> names;

    // Native callers get an expression in the same spelling as the source
    // adapter. Python already supplies the original, including whitespace.
    static void
    describe(std::string& text, const Formula& value) {
        const Node& n = *value.root_;
        if (n.kind == Node::Kind::Literal) {
            char buffer[64];
            const auto out = std::to_chars(buffer, buffer + sizeof(buffer), n.literal);
            text.append(buffer, out.ptr);
            return;
        }
        if (n.kind == Node::Kind::Input) {
            text += n.name;
            return;
        }
        const auto& args = n.children;
        if (n.kind == Node::Kind::Call)
            text += n.name;
        text += '(';
        if (n.name == "if") {
            describe(text, args[1]);
            text += " if ";
            describe(text, args[0]);
            text += " else ";
            describe(text, args[2]);
        } else {
            if (n.kind == Node::Kind::Operation && args.size() == 1)
                text += n.name == "neg" ? "-" : "not ";
            describe(text, args.front());
            for (std::size_t i = 1; i < args.size(); ++i) {
                if (n.kind == Node::Kind::Call)
                    text += ", ";
                else
                    text +=
                        " " + (n.kind == Node::Kind::Compare ? n.relations[i - 1] : n.name) + " ";
                describe(text, args[i]);
            }
        }
        text += ')';
    }

    std::size_t
    emit(const std::string& op, double operand = 0) {
        code.emplace_back(op, operand);
        return code.size() - 1;
    }

    void
    patch(std::size_t index) {
        code[index].second = static_cast<double>(code.size());
    }

    void
    visit(const Formula& value) {
        const Node& n = *value.root_;
        const auto& args = n.children;
        if (n.kind == Node::Kind::Literal) {
            emit("literal", n.literal);
            return;
        }
        if (n.kind == Node::Kind::Input) {
            const auto [it, inserted] = slots.emplace(n.name, names.size());
            if (inserted)
                names.push_back(n.name);
            emit("load", static_cast<double>(it->second));
            return;
        }

        visit(args.front());
        if (n.name == "if") {
            const std::size_t otherwise = emit("false");
            visit(args[1]);
            const std::size_t done = emit("jump");
            patch(otherwise);
            visit(args[2]);
            patch(done);
        } else if (n.name == "and" || n.name == "or" || n.kind == Node::Kind::Compare) {
            // Short-circuiting operators return a value. A comparison chain
            // also saves its middle operand for the next comparison.
            std::vector<std::size_t> exits;
            for (std::size_t i = 1; i < args.size(); ++i) {
                if (n.kind != Node::Kind::Compare) {
                    exits.push_back(emit(n.name));
                    visit(args[i]);
                } else {
                    visit(args[i]);
                    const bool chained = i + 1 < args.size();
                    if (chained)
                        emit("preserve");
                    emit(n.relations[i - 1]);
                    if (chained)
                        exits.push_back(emit("chain"));
                }
            }
            for (std::size_t slot : exits)
                patch(slot);
        } else if (args.size() == 1) {
            if (n.name != "min" && n.name != "max")
                emit(n.name);
        } else {
            // min and max reduce left-to-right; other binary operations
            // always have exactly two operands.
            for (std::size_t i = 1; i < args.size(); ++i) {
                visit(args[i]);
                emit(n.name);
            }
        }
    }
};

Expression
Formula::compile(std::string source) const {
    if (source.empty())
        Compiler::describe(source, *this);
    Compiler compiler;
    compiler.visit(*this);
    return Expression(std::move(source), std::move(compiler.names), compiler.code);
}
} // namespace proofline::expression
