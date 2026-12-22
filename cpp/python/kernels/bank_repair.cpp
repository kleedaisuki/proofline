#include <array>
#include <proofline/kernels/bank_repair.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string_view>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
layout::Axis
axis(std::string_view mode) {
    if (mode == "col")
        return layout::Axis::column;
    if (mode == "row")
        return layout::Axis::row;
    if (mode == "diag")
        return layout::Axis::diagonal;
    throw std::invalid_argument("invalid layout access axis");
}
} // namespace

void
bind_bank_repair(py::module_& module) {
    using layout::Bytes;
    module.def("phase_lanes", &kernels::bank_phase_lanes);
    module.def(
        "repair",
        [](std::array<Bytes, 5> tile,
           std::string_view mode,
           std::array<Bytes, 4> geometry,
           const std::vector<std::array<unsigned, 3>>& choices) {
            const auto [rows, cols, element, stride, width] = tile;
            const auto [banks, word, warp, phase] = geometry;
            std::vector<layout::Swizzle> permutations;
            permutations.reserve(choices.size());
            for (const auto& [bits, base, shift] : choices)
                permutations.push_back({bits, base, shift});
            kernels::BankRepair result = kernels::repair_banks(
                {rows, cols, element, stride, width},
                axis(mode),
                {banks, word, warp, phase},
                permutations
            );
            std::optional<Bytes> degree;
            std::vector<Bytes> preview;
            if (result.baseline) {
                degree = result.baseline->degree;
                preview = std::move(result.baseline->preview);
                if (preview.size() > 16)
                    preview.resize(16);
            }
            std::optional<std::pair<Bytes, Bytes>> padding;
            std::optional<std::pair<std::size_t, Bytes>> swizzle;
            if (result.padding)
                padding.emplace(result.padding->elements, result.padding->degree);
            if (result.swizzle)
                swizzle.emplace(result.swizzle->index, result.swizzle->degree);
            return std::tuple{degree, std::move(preview), padding, swizzle};
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
