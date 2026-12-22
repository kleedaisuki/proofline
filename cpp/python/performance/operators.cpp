#include "proofline/operators.hpp"

#include <pybind11/pybind11.h>

namespace proofline::bindings {
void
bind_operators(pybind11::module_& module) {
    using pybind11::arg;
    module.def(
        "band_size",
        &operators::band_size,
        arg("rows"),
        arg("cols"),
        arg("left"),
        arg("right"),
        arg("bottom_right")
    );
}
} // namespace proofline::bindings
