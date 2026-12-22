#include "proofline/transformation/identities.hpp"

#include <cassert>
#include <limits>

int
main() {
    using namespace proofline::transformation;
    IdentityFacts add{AlgebraOp::Add, Constant::Zero};
    assert(simplify(add) == Identity::Keep); // broadcast
    add.right_matches = true;
    assert(simplify(add) == Identity::Right);
    add.alpha = 2.0;
    assert(simplify(add) == Identity::Keep);
    add.right = Constant::Zero;
    add.alpha = std::numeric_limits<double>::infinity();
    assert(simplify(add) == Identity::Keep);

    assert(simplify({.op = AlgebraOp::Subtract, .left = Constant::Unknown}) == Identity::Keep);
    assert(simplify({.op = AlgebraOp::Subtract, .same_value = true}) == Identity::Zero);
    assert(simplify({AlgebraOp::Multiply, Constant::One, Constant::Zero}) == Identity::Zero);
    assert(simplify({AlgebraOp::Divide, Constant::Zero, Constant::Unknown}) == Identity::Keep);
    assert(simplify({AlgebraOp::Divide, Constant::Unknown, Constant::One, true}) == Identity::Left);
    assert(simplify({AlgebraOp::Product, Constant::Unknown, Constant::Zero}) == Identity::Zero);
    assert(simplify({AlgebraOp::Affine, Constant::Zero}) == Identity::Zero);
    assert(
        simplify({.op = AlgebraOp::Affine, .left = Constant::Zero, .has_nonzero_bias = true})
        == Identity::Bias
    );
}
