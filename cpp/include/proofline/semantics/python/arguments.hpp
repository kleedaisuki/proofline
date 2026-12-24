#pragma once

#include <algorithm>
#include <string_view>
#include <vector>

namespace proofline::semantics::python {

// Evaluation order is already fixed. Apply the same formal-slot permutation
// to semantic IDs on the way in and AST use sites on the way out. Remaining
// keyword options stay at the tail in their original order.
template <typename Operand, typename Name>
[[nodiscard]] bool
bind_tensor_inputs(std::string_view op, std::vector<Operand>& inputs, std::vector<Name>& names) {
    const bool matrix = op == "matmul" || op == "mm";
    const auto bind = [&](std::size_t position, std::string_view key) {
        const auto positional = inputs.size() - names.size();
        if (position < positional)
            return true;
        auto it = std::ranges::find(names, key);
        if (it == names.end() && matrix && position == 1)
            it = std::ranges::find(names, "mat2");
        if (it == names.end())
            return false;
        const auto start = inputs.begin() + positional;
        const auto found = start + (it - names.begin());
        std::rotate(start, found, found + 1);
        names.erase(it);
        return true;
    };
    if (op == "linear")
        return bind(0, "input") && bind(1, "weight");
    if (op == "addmm")
        return bind(0, "input") && bind(1, "mat1") && bind(2, "mat2");
    if (op == "baddbmm")
        return bind(0, "input") && bind(1, "batch1") && bind(2, "batch2");
    if (matrix || op == "add" || op == "sub" || op == "mul" || op == "div")
        return bind(0, "input") && bind(1, "other");
    return true;
}

} // namespace proofline::semantics::python
