#include "proofline/resources/capability.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::resources;
using occupancy::Count;

InstructionSet
instructions(py::handle spec) {
    InstructionSet isa;
    for (const auto& pair : py::dict(spec.attr("mma_atoms"))) {
        const auto [family, m, n, k] =
            pair.second.cast<std::tuple<std::string, Count, Count, Count>>();
        isa.atoms.emplace(pair.first.cast<std::string>(), Atom{family, m, n, k});
    }
    isa.aliases = py::dict(spec.attr("mma_aliases")).cast<decltype(isa.aliases)>();
    isa.dequant_order = py::dict(spec.attr("dequant_order")).cast<decltype(isa.dequant_order)>();
    return isa;
}

ArchitectureTemplate
read_template(py::handle spec) {
    return {
        spec.attr("arch").cast<std::string>(),
        spec.attr("vendor").cast<std::string>(),
        {
            spec.attr("warp_size").cast<Count>(),
            spec.attr("max_warps_per_sm").cast<Count>(),
            spec.attr("max_ctas_per_sm").cast<Count>(),
            spec.attr("max_threads_per_cta").cast<Count>(),
            spec.attr("max_regs_per_thread_hw").cast<Count>(),
            spec.attr("max_regs_per_cta_hw").cast<Count>(),
            0,
            spec.attr("sm_subpartitions").cast<Count>(),
            spec.attr("reg_alloc_granularity_per_warp").cast<Count>(),
            spec.attr("smem_alloc_granularity_bytes").cast<Count>(),
            spec.attr("smem_reserved_per_cta_bytes").cast<Count>(),
            spec.attr("max_smem_per_cta_kb").cast<double>() * 1024.0,
            spec.attr("physical_smem_per_sm_kb").cast<double>() * 1024.0,
            spec.attr("occupancy_model_supported").cast<bool>(),
        },
        spec.attr("max_regfile_kb").cast<std::optional<double>>(),
        spec.attr("has_cluster_dsm").cast<bool>(),
        spec.attr("has_tmem").cast<bool>(),
        spec.attr("mxu_min_dim").cast<Count>(),
        spec.attr("sfu_fp32_ratio").cast<double>(),
        instructions(spec)
    };
}

py::dict
instruction_info(
    const InstructionSet& isa,
    const std::string& arch,
    const std::string& spelling,
    const std::string& canonical_format
) {
    const Instruction match = isa.lookup(spelling, canonical_format);
    py::dict info;
    info["dtype"] = match.dtype;
    info["atom"] = py::make_tuple(match.atom.m, match.atom.n, match.atom.k);
    info["instruction_family"] = match.atom.family;
    switch (match.eligibility) {
    case Eligibility::Native:
        info["status"] = "native";
        break;
    case Eligibility::Scalar:
        info["status"] = "native_scalar";
        break;
    case Eligibility::Dequantize:
        info["status"] = "emulated_dequant";
        break;
    case Eligibility::Unknown:
        info["status"] = "unknown";
        info["instruction_family"] = "unknown_backend_mma";
        break;
    case Eligibility::Unsupported:
        info["status"] = "unsupported";
        info["instruction_family"] = "unsupported_native_mma(" + arch + ":" + match.dtype + ")";
        break;
    }
    return info;
}
} // namespace

void
bind_capability(py::module_& module) {
    using namespace proofline::resources;
    py::class_<DeviceArchitecture> device_class(module, "DeviceArchitecture");
    py::class_<ArchitectureMatch> match_class(module, "ArchitectureMatch");
    py::class_<EffectiveArchitecture> architecture_class(module, "EffectiveArchitecture");
    device_class.def(py::init<std::string, std::string, bool, std::optional<double>, bool, Count>())
        .def("match", &match_architecture);
    match_class.def_readonly("key", &ArchitectureMatch::key)
        .def(
            "resolve",
            [](const ArchitectureMatch& match, const DeviceArchitecture& device, py::handle spec) {
                return match.resolve(device, read_template(spec));
            }
        );
    py::class_<InstructionSet>(module, "InstructionSet")
        .def(py::init(&instructions))
        .def("lookup", &instruction_info);
    architecture_class.def_readonly("arch", &EffectiveArchitecture::arch)
        .def_readonly("vendor", &EffectiveArchitecture::vendor)
        .def_readonly("has_cluster_dsm", &EffectiveArchitecture::has_cluster_dsm)
        .def_readonly("has_tmem", &EffectiveArchitecture::has_tmem)
        .def_readonly("sfu_fp32_ratio", &EffectiveArchitecture::sfu_fp32_ratio)
        .def_readonly("isa", &EffectiveArchitecture::isa)
        .def_property_readonly(
            "max_smem_per_cta_kb",
            [](const EffectiveArchitecture& cap) { return cap.carveout.smem_per_cta / 1024.0; }
        )
        .def_property_readonly(
            "smem_per_sm_kb",
            [](const EffectiveArchitecture& cap) { return cap.carveout.smem_per_sm / 1024.0; }
        )
        .def_property_readonly(
            "mma_atoms",
            [](const EffectiveArchitecture& cap) {
                py::dict atoms;
                for (const auto& [key, atom] : cap.isa.atoms)
                    atoms[py::str(key)] = py::make_tuple(atom.family, atom.m, atom.n, atom.k);
                return atoms;
            }
        )
        .def("limits", &EffectiveArchitecture::limits);
}
} // namespace proofline::bindings
