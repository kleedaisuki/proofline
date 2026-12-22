#pragma once

namespace proofline::transformation {

enum class AlgebraOp { Other, Add, Subtract, Multiply, Divide, ZeroPreserving, Product, Affine };
enum class Constant { Unknown, Zero, One };
enum class Identity { Keep, Left, Right, Zero, Bias };

// Facts refer to one operation on ordinary finite values. Matching an input
// requires the result's full shape and dtype, not simply the same element count.
// A scalar literal carries a constant fact but cannot replace a tensor output.
struct IdentityFacts {
    AlgebraOp op;
    Constant left{Constant::Unknown};
    Constant right{Constant::Unknown};
    bool left_matches{};
    bool right_matches{};
    bool same_value{};
    double alpha{1.0};
    bool has_nonzero_bias{};
};

// Zero denotes a constant at the result shape; Bias denotes a broadcast.
// The consumer owns the alias, gradient and effect preconditions of an edit.
[[nodiscard]] Identity simplify(const IdentityFacts& facts) noexcept;

} // namespace proofline::transformation
