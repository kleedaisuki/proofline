#include "proofline/transformation/identities.hpp"
#include <pybind11/pybind11.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_identities(py::module_& module) {
    using namespace proofline::transformation;
    py::enum_<AlgebraOp>(module, "AlgebraOp")
        .value("ADD", AlgebraOp::Add)
        .value("SUBTRACT", AlgebraOp::Subtract)
        .value("MULTIPLY", AlgebraOp::Multiply)
        .value("DIVIDE", AlgebraOp::Divide)
        .value("PRODUCT", AlgebraOp::Product)
        .value("AFFINE", AlgebraOp::Affine)
        .value("ZERO_PRESERVING", AlgebraOp::ZeroPreserving);
    py::enum_<Constant>(module, "Constant")
        .value("UNKNOWN", Constant::Unknown)
        .value("ZERO", Constant::Zero)
        .value("ONE", Constant::One);
    py::enum_<Identity>(module, "Identity")
        .value("KEEP", Identity::Keep)
        .value("LEFT", Identity::Left)
        .value("RIGHT", Identity::Right)
        .value("ZERO", Identity::Zero)
        .value("BIAS", Identity::Bias);

    module.def(
        "simplify",
        [](AlgebraOp op,
           Constant left,
           Constant right,
           bool left_matches,
           bool right_matches,
           bool same_value,
           double alpha,
           bool has_nonzero_bias) {
            return simplify(
                {op, left, right, left_matches, right_matches, same_value, alpha, has_nonzero_bias}
            );
        }
    );
}
} // namespace proofline::bindings
