#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace proofline::expression {

// A forward-only arithmetic tape. Branch operands are absolute instruction offsets.
// The assembler validates all control-flow joins before publishing a program.
using Instruction = std::pair<std::string, double>;

class Expression {
public:
    Expression(
        std::string source,
        std::vector<std::string> names,
        std::span<const Instruction> instructions
    );

    [[nodiscard]] std::size_t arity() const noexcept;
    [[nodiscard]] std::span<const std::string> names() const noexcept;
    [[nodiscard]] const std::string& source() const noexcept;

    // Programs sharing a frame may append slots after this expression was compiled.
    [[nodiscard]] double evaluate(std::span<const double> inputs) const;

    [[nodiscard]] std::vector<double>
    evaluate_many(std::span<const double> inputs, std::size_t rows) const;

private:
    struct Tape;
    std::shared_ptr<const Tape> tape_;
};

} // namespace proofline::expression
