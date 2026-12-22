#pragma once

#include "proofline/expression.hpp"

namespace proofline::expression {

// A formula uses symbolic operands rather than VM slots. Subformulas are
// immutable and shareable; compile resolves inputs and all branch targets.
class Formula {
public:
    Formula(double value);
    [[nodiscard]] static Formula variable(std::string name);
    [[nodiscard]] static Formula apply(std::string op, std::vector<Formula> operands);
    [[nodiscard]] static Formula call(std::string name, std::vector<Formula> arguments);
    [[nodiscard]] static Formula
    compare(std::vector<std::string> comparisons, std::vector<Formula> operands);
    [[nodiscard]] Expression compile(std::string source = {}) const;

private:
    struct Node;
    struct Compiler;
    std::shared_ptr<const Node> root_;
    explicit Formula(Node node);
};

[[nodiscard]] inline Formula
input(std::string name) {
    return Formula::variable(std::move(name));
}

[[nodiscard]] inline Formula
choose(const Formula& test, const Formula& yes, const Formula& no) {
    return Formula::apply("if", {test, yes, no});
}

[[nodiscard]] inline Formula
operator-(const Formula& value) {
    return Formula::apply("neg", {value});
}

[[nodiscard]] inline Formula
operator!(const Formula& value) {
    return Formula::apply("not", {value});
}

#define PROOFLINE_BINARY(symbol, name)                                                             \
    [[nodiscard]] inline Formula operator symbol(const Formula& a, const Formula& b) {             \
        return Formula::apply(name, {a, b});                                                       \
    }
PROOFLINE_BINARY(+, "+")
PROOFLINE_BINARY(-, "-")
PROOFLINE_BINARY(*, "*")
PROOFLINE_BINARY(/, "/")
PROOFLINE_BINARY(%, "%")
PROOFLINE_BINARY(<, "<")
PROOFLINE_BINARY(<=, "<=")
PROOFLINE_BINARY(>, ">")
PROOFLINE_BINARY(>=, ">=")
PROOFLINE_BINARY(==, "==")
PROOFLINE_BINARY(!=, "!=")
PROOFLINE_BINARY(&&, "and")
PROOFLINE_BINARY(||, "or")
#undef PROOFLINE_BINARY

[[nodiscard]] inline Formula
floor_divide(const Formula& a, const Formula& b) {
    return Formula::apply("//", {a, b});
}

[[nodiscard]] inline Formula
ceildiv(const Formula& a, const Formula& b) {
    return Formula::call("ceildiv", {a, b});
}

} // namespace proofline::expression
