#include "proofline/transformation/identities.hpp"

#include <cmath>

namespace proofline::transformation {

Identity
simplify(const IdentityFacts& f) noexcept {
    const bool left_zero = f.left == Constant::Zero;
    const bool right_zero = f.right == Constant::Zero;
    switch (f.op) {
    case AlgebraOp::Add:
    case AlgebraOp::Subtract:
        if (!std::isfinite(f.alpha)) {
            return Identity::Keep;
        }
        if (left_zero && right_zero) {
            return Identity::Zero;
        }
        if (f.alpha == 1.0) {
            if (f.op == AlgebraOp::Subtract && f.same_value) {
                return Identity::Zero;
            }
            if (f.op == AlgebraOp::Add && left_zero && f.right_matches) {
                return Identity::Right;
            }
        }
        if ((right_zero || f.alpha == 0.0) && f.left_matches) {
            return Identity::Left;
        }
        break;
    case AlgebraOp::Multiply:
        if (left_zero || right_zero) {
            return Identity::Zero;
        }
        if (f.left == Constant::One && f.right_matches) {
            return Identity::Right;
        }
        [[fallthrough]];
    case AlgebraOp::Divide:
        if (f.right == Constant::One && f.left_matches) {
            return Identity::Left;
        }
        break;
    case AlgebraOp::Product:
        if (left_zero || right_zero) {
            return Identity::Zero;
        }
        break;
    case AlgebraOp::ZeroPreserving:
        if (left_zero) {
            return Identity::Zero;
        }
        break;
    case AlgebraOp::Affine:
        if (left_zero) {
            return f.has_nonzero_bias ? Identity::Bias : Identity::Zero;
        }
        break;
    case AlgebraOp::Other:
        break;
    }
    return Identity::Keep;
}

} // namespace proofline::transformation
