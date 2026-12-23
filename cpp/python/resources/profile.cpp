#include "proofline/resources/profile.hpp"
#include "../../src/infrastructure/measurements.hpp"
#include "proofline/resources/catalog.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::resources;

// GPU is a legacy Python value. Convert its units once at the adapter;
// the resource domain never needs Python object identity or pricing.
Device
physical_device(py::handle gpu, const std::string& source, hardware::Channels channels) {
    const auto number = [gpu](const char* name) { return gpu.attr(name).cast<double>(); };
    const auto optional = [gpu](const char* name) {
        return gpu.attr(name).cast<std::optional<double>>();
    };
    const auto text = [gpu](const char* name) { return gpu.attr(name).cast<std::string>(); };
    return infrastructure::read_device(
        source,
        std::move(channels),
        gpu.attr("format_rates").cast<decltype(Device::overrides)>(),
        number,
        optional,
        text
    );
}
} // namespace

void
bind_profile(py::module_& module) {
    py::class_<ResourceProfile> resource(module, "ResourceProfile");
    module.def(
        "usable_vram_bytes",
        [](double capacity_gib,
           std::optional<double> limit_gib,
           double reserve_gib,
           double fraction) {
            constexpr double gib = 1073741824.;
            if (limit_gib)
                *limit_gib *= gib;
            return available_bytes(capacity_gib * gib, limit_gib, reserve_gib, fraction);
        }
    );
    module.def("builtin_targets", &builtin_targets);
    module.def("builtin_target", &builtin_target, py::return_value_policy::reference);
    py::class_<FormatPolicy>(module, "FormatPolicy")
        .def(
            py::init([](hardware::RatePlan plan,
                        const std::map<std::string, std::pair<double, bool>>& layouts,
                        decltype(FormatPolicy::aliases) aliases) {
                FormatPolicy policy{std::move(plan), {}, std::move(aliases)};
                for (const auto& [name, layout] : layouts)
                    policy.formats.emplace(name, Format{layout.first, layout.second});
                return policy;
            })
        )
        .def(
            "resolve",
            [](const FormatPolicy& policy,
               py::handle gpu,
               const std::string& source,
               hardware::Channels channels) {
                Device device = physical_device(gpu, source, std::move(channels));
                py::gil_scoped_release release;
                return ResourceProfile(std::move(device), policy);
            }
        );
    resource.def_property_readonly("name", [](const ResourceProfile& p) { return p.device().name; })
        .def_property_readonly("source", [](const ResourceProfile& p) { return p.device().source; })
        .def_property_readonly(
            "architecture",
            [](const ResourceProfile& p) { return p.device().architecture; }
        )
        .def_property_readonly("vendor", [](const ResourceProfile& p) { return p.device().vendor; })
        .def("revision", &ResourceProfile::revision)
        .def("bandwidth", &ResourceProfile::bandwidth)
        .def("graph_seconds", &ResourceProfile::graph_seconds)
        .def("eager_seconds", &ResourceProfile::eager_seconds)
        .def("cache_capacity", &ResourceProfile::cache_capacity)
        .def("cache_bandwidth", &ResourceProfile::cache_bandwidth)
        .def("vram_bytes", &ResourceProfile::vram_bytes)
        .def(
            "usable_vram_bytes",
            &ResourceProfile::usable_vram_bytes,
            py::arg("reserve_gib") = 0.,
            py::arg("frac_cap") = 1.
        )
        .def(
            "peak_flops",
            &ResourceProfile::peak_flops,
            py::arg("format"),
            py::arg("sparse") = false
        )
        .def("storage_bytes", &ResourceProfile::storage_bytes)
        .def("sfu_flops", &ResourceProfile::sfu_flops)
        .def("spill_bandwidth", &ResourceProfile::spill_bandwidth)
        .def("supports", &ResourceProfile::supports)
        .def("rate_tables", [](const ResourceProfile& p) {
            // Copies for the Python hot path: no per-node pybind11 crossings.
            py::dict dense, sparse;
            for (const auto& [name, rate] : p.rates()) {
                const py::str key(name);
                dense[key] = rate.dense;
                sparse[key] = rate.sparse;
            }
            return py::make_tuple(dense, sparse);
        });
}
} // namespace proofline::bindings
