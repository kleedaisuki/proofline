#include <pybind11/pybind11.h>

#include <array>
#include <cstddef>
#include <initializer_list>
#include <iterator>

namespace py = pybind11;

namespace proofline::bindings {
#define PROOFLINE_BIND(name, ...) void bind_##name(py::module_&);
#include "registry.inc"
#undef PROOFLINE_BIND

namespace {
constexpr std::size_t kMaxDependencies = 16;

struct Bridge {
    const char* name;
    void (*bind)(py::module_&);
    std::array<std::size_t, kMaxDependencies> dependencies;
    std::size_t dependency_count;
};

consteval Bridge
make_bridge(
    const char* name,
    void (*bind)(py::module_&),
    std::initializer_list<std::size_t> dependencies
) {
    if (dependencies.size() > kMaxDependencies)
        throw "native bridge exceeds kMaxDependencies";
    Bridge entry{name, bind, {}, dependencies.size()};
    std::size_t i = 0;
    for (const std::size_t dep : dependencies)
        entry.dependencies[i++] = dep;
    return entry;
}

constexpr Bridge registry[] = {
#define PROOFLINE_BIND(name, ...) make_bridge(#name, bind_##name, {__VA_ARGS__}),
#include "registry.inc"
#undef PROOFLINE_BIND
};

py::module_
activate(const py::object& parent, std::size_t index) {
    const Bridge& bridge = registry[index];
    auto child = parent.attr(bridge.name).cast<py::module_>();
    const py::dict members = child.attr("__dict__");
    if (members.contains("__getattr__")) {
        for (std::size_t i = 0; i < bridge.dependency_count; ++i)
            activate(parent, bridge.dependencies[i]);

        // pybind11 checks existing members during registration. Drop the
        // hooks first so these lookups have ordinary module semantics.
        py::delattr(child, "__getattr__");
        py::delattr(child, "__dir__");
        bridge.bind(child);
    }
    return child;
}
} // namespace
} // namespace proofline::bindings

PYBIND11_MODULE(_native, module) {
    using namespace proofline::bindings;
    module.doc() = "Proofline native domain models and application services.";
    module.attr("abi_version") = 1;

    // Publish real modules up front for direct imports and pickle GLOBAL
    // resolution. A request using only hardware should not pay for every
    // compiler type. Activation is scoped to this interpreter, under the GIL.
    const py::weakref parent(module);
    // CPython module_dir (and module_getattro on 3.10) calls a borrowed
    // hook. Removing it from the child while it runs must not destroy its
    // pybind11 function record before the dispatcher returns.
    py::tuple hooks(std::size(registry));
    for (std::size_t i = 0; i < std::size(registry); ++i) {
        auto child = module.def_submodule(registry[i].name);
        child.attr("__dir__") = py::cpp_function([parent, i] {
            auto component = activate(parent(), i);
            PyObject* names = PyObject_Dir(component.ptr());
            if (!names)
                throw py::error_already_set();
            return py::reinterpret_steal<py::list>(names);
        });
        child.attr("__getattr__") = py::cpp_function([parent, i](const py::str& key) {
            return py::getattr(activate(parent(), i), key);
        });
        hooks[i] = py::make_tuple(child.attr("__dir__"), child.attr("__getattr__"));
    }
    module.attr("_activation_hooks") = std::move(hooks);
}
