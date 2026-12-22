#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace proofline::bindings {
#define PROOFLINE_BIND(name) void bind_##name(py::module_&);
#include "registry.inc"
#undef PROOFLINE_BIND
} // namespace proofline::bindings

PYBIND11_MODULE(_native, module) {
    module.doc() = "Proofline compute kernel. Public configuration and policy live in Python.";
    module.attr("abi_version") = 1;
#define PROOFLINE_BIND(name)                                                                       \
    {                                                                                              \
        auto component = module.def_submodule(#name);                                              \
        proofline::bindings::bind_##name(component);                                               \
    }
#include "registry.inc"
#undef PROOFLINE_BIND
}
